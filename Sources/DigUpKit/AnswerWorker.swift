import Foundation

/// Talks to `digup answer-worker` (the answer model as a process, JSON lines: see the CLI's Ask.swift), so the
/// model's ~2.5 GB go back to the system when it exits. `answer` streams on the calling thread; `cancel` may come
/// from any thread.
public final class AnswerWorker: @unchecked Sendable {
    /// How an answer ended.
    public struct Done: Sendable {
        public let tokens: Int
        public let promptTokens: Int
        public let seconds: Double
        public let cancelled: Bool

        public init(tokens: Int = 0, promptTokens: Int = 0, seconds: Double = 0, cancelled: Bool) {
            self.tokens = tokens
            self.promptTokens = promptTokens
            self.seconds = seconds
            self.cancelled = cancelled
        }
    }

    public private(set) var loadSeconds: Double = 0
    private let process = Process()
    private let input = Pipe()
    private let output = Pipe()
    private let writeLock = NSLock()
    private var buffer = Data()
    private var nextID = 1
    private let log: URL?

    /// `executable`: the bundled `digup`; `environment` adds to this process's (`DIGUP_MODELS`).
    public init(executable: URL, environment: [String: String] = [:], log: URL? = nil) throws {
        process.executableURL = executable
        process.arguments = ["answer-worker"]
        process.qualityOfService = .userInitiated
        process.environment = ProcessInfo.processInfo.environment.merging(environment) { $1 }
        process.standardInput = input
        process.standardOutput = output
        self.log = log
        if let log {
            FileManager.default.createFile(atPath: log.path, contents: nil)
            process.standardError = try FileHandle(forWritingTo: log)
        } else {
            process.standardError = FileHandle.nullDevice
        }
        try process.run()
        let ready = try readLine()
        guard ready["ready"] as? Bool == true else {
            close()
            throw WorkerError.failed(ready["error"] as? String ?? "didn't start\(logTail())")
        }
        loadSeconds = ready["load_seconds"] as? Double ?? 0
    }

    deinit { close() }

    /// Writes the answer to `messages`, handing out its text as it comes. `stopped` is asked once the request is
    /// out: a stop that came before it (which the worker forgets when an answer starts) is sent again.
    public func answer(_ messages: [ChatMessage], maxTokens: Int = 1024, stopped: () -> Bool = { false },
                       onText: (String) -> Void) throws -> Done {
        let id = nextID
        nextID += 1
        try write(["id": id, "op": "answer", "max_tokens": maxTokens,
                   "messages": messages.map { ["role": $0.role, "content": $0.content] }])
        if stopped() { cancel() }
        while true {
            let reply = try readLine()
            guard reply["id"] as? Int == id else { continue }
            if let text = reply["text"] as? String {
                onText(text)
                continue
            }
            guard reply["ok"] as? Bool == true else {
                throw WorkerError.failed(reply["error"] as? String ?? "no answer")
            }
            return Done(tokens: reply["tokens"] as? Int ?? 0, promptTokens: reply["prompt_tokens"] as? Int ?? 0,
                        seconds: reply["seconds"] as? Double ?? 0, cancelled: reply["cancelled"] as? Bool ?? false)
        }
    }

    /// Stops the answer under way (it ends with `cancelled`); nothing when there's none.
    public func cancel() {
        try? write(["op": "cancel"])
    }

    public var isRunning: Bool { process.isRunning }

    /// Frees the model. Safe to call twice.
    public func close() {
        guard process.isRunning else { return }
        try? write(["op": "quit"])
        writeLock.withLock { try? input.fileHandleForWriting.close() }
        let deadline = Date().addingTimeInterval(3)
        while process.isRunning, Date() < deadline { Thread.sleep(forTimeInterval: 0.02) }
        if process.isRunning { process.terminate() }
    }

    private func write(_ object: [String: Any]) throws {
        let line = try JSONSerialization.data(withJSONObject: object) + [0x0A]
        try writeLock.withLock {
            do {
                try input.fileHandleForWriting.write(contentsOf: line)
            } catch {
                throw WorkerError.died("can't write to the answer worker\(logTail())")
            }
        }
    }

    private func readLine() throws -> [String: Any] {
        while true {
            if let newline = buffer.firstIndex(of: 0x0A) {
                let line = buffer[buffer.startIndex..<newline]
                buffer.removeSubrange(buffer.startIndex...newline)
                guard !line.isEmpty,
                      let object = try? JSONSerialization.jsonObject(with: line) as? [String: Any] else { continue }
                return object
            }
            let chunk = output.fileHandleForReading.availableData
            guard !chunk.isEmpty else { throw WorkerError.died("exited\(logTail())") }
            buffer.append(chunk)
        }
    }

    private func logTail() -> String {
        guard let log, let text = try? String(contentsOf: log, encoding: .utf8) else { return "" }
        let tail = text.split(separator: "\n").suffix(6).joined(separator: "\n  ")
        return tail.isEmpty ? "" : "; answer worker log (\(log.path)):\n  \(tail)"
    }
}
