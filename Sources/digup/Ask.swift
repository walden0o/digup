import DigUpKit
import Foundation
import LlamaRuntime

/// `digup ask <question> [-n 20] [--json]`: an answer from the index, citing its passages. The hybrid search finds
/// the passages (`Answering.sources` of its best hits), the answer model (`LlamaGenerator`) writes from them alone,
/// streamed to stdout, then the passages it cited are listed. "code: <question>" asks the code index.
func ask(_ args: Arguments) throws {
    var question = args.positional.joined(separator: " ").trimmingCharacters(in: .whitespacesAndNewlines)
    guard !question.isEmpty else { throw CLIError("ask what?") }
    let code = CodeQuery.text(of: question)
    if let code { question = code }
    let json = args.flags.contains("--json")
    let modelPath = try LlamaGenerator.locate()
    let store = try IndexStore(directory: args.indexFolder, file: code == nil ? IndexStore.mainFile : IndexStore.codeFile)
    let searcher = try Searcher(store: store)
    let started = Date()
    let vector = try queryVectors([question], store: store, searcher: searcher,
                                  prompt: code == nil ? Prompts.query : Prompts.codeQuery)?.first
    let hits = try searcher.search(question, queryVector: vector, kinds: try args.kinds(),
                                   limit: max(1, args.values["-n"].flatMap(Int.init) ?? 20), zGate: args.zGate,
                                   wordWeight: args.wordWeight)
    let sources = Answering.sources(from: try searcher.answerHits(hits, query: question, queryVector: vector)) {
        try? searcher.passage(ofSegment: $0)
    }
    let retrieved = Date()
    guard !sources.isEmpty else {
        if json {
            try printJSON(["question": question, "answer": "", "sources": [], "cited": []])
        } else {
            print("nothing in the index about that")
        }
        return
    }
    let generator = try LlamaGenerator(model: modelPath,
                                       log: store.directory.appendingPathComponent("worker-answer.log"))
    defer { generator.close() }
    var answer = ""
    let stats = try generator.generate(Answering.messages(question: question, sources: sources),
                                       maxTokens: args.values["--max-tokens"].flatMap(Int.init) ?? 1024) { text in
        answer += text
        if !json {
            FileHandle.standardOutput.write(Data(text.utf8))
        }
        return true
    }
    answer = Answering.normalizingCitations(in: answer, count: sources.count)
    let cited = Answering.cited(in: answer, count: sources.count)
    if json {
        try printJSON(["question": question, "answer": answer, "sources": sources.map(sourceFields), "cited": cited,
                       "retrieve_seconds": retrieved.timeIntervalSince(started), "load_seconds": generator.loadSeconds,
                       "prompt_tokens": stats.promptTokens, "tokens": stats.tokens, "seconds": stats.seconds])
        return
    }
    print("\n")
    for source in sources where cited.isEmpty || cited.contains(source.number) {
        print("[\(source.number)] \(source.title)  \(tilde(source.path))")
    }
    print(String(format: "(%d passages · retrieval %.2f s · model load %.1f s · %d+%d tokens in %.1f s)",
                 sources.count, retrieved.timeIntervalSince(started), generator.loadSeconds, stats.promptTokens,
                 stats.tokens, stats.seconds))
}

func sourceFields(_ source: AnswerSource) -> [String: Any] {
    var row: [String: Any] = ["number": source.number, "path": source.path, "kind": source.kind.rawValue,
                              "segment": source.segment.rawValue, "segment_id": source.segmentID,
                              "title": source.title, "text": source.text]
    if let loc = source.loc { row["loc"] = loc }
    if let locEnd = source.locEnd { row["loc_end"] = locEnd }
    return row
}

private func printJSON(_ object: [String: Any]) throws {
    let data = try JSONSerialization.data(withJSONObject: object, options: [.prettyPrinted, .sortedKeys])
    print(String(data: data, encoding: .utf8) ?? "{}")
}

/// `digup answer-worker`: the answer model as a process (JSON lines), so its ~2.5 GB go back to the system when it
/// exits: the Mac app runs one while its Ask window is in use and quits it when idle.
///
///     → {"ready": true, "model": PATH, "load_seconds": S}            (or {"ready": false, "error": …})
///     ← {"id": ID, "op": "answer", "messages": [{"role", "content"}], "max_tokens": N}
///     → {"id": ID, "text": "…"} …  then {"id": ID, "ok": true, "done": true, "cancelled": B, "tokens": N,
///       "prompt_tokens": N, "seconds": S}  (or {"id": ID, "ok": false, "error": …})
///     ← {"op": "cancel"}   stops the answer under way; {"op": "quit"} ends the process
func answerService(_ args: Arguments) -> Int32 {
    let generator: LlamaGenerator
    do {
        generator = try LlamaGenerator(model: try LlamaGenerator.locate())
    } catch {
        emit(["ready": false, "error": "\(error)"])
        return 1
    }
    emit(["ready": true, "model": generator.modelPath.path, "load_seconds": generator.loadSeconds])
    let requests = AnswerRequests()
    Thread.detachNewThread { requests.read() }
    while let request = requests.next() {
        let id: Any = request["id"] ?? NSNull()
        switch request["op"] as? String {
        case "quit":
            emit(["id": id, "ok": true])
            generator.close()
            return 0
        case "answer":
            let messages = (request["messages"] as? [[String: Any]] ?? []).compactMap { message -> ChatMessage? in
                guard let role = message["role"] as? String, let content = message["content"] as? String else {
                    return nil
                }
                return ChatMessage(role: role, content: content)
            }
            requests.cancelled = false
            do {
                guard !messages.isEmpty else { throw CLIError("no messages") }
                let stats = try generator.generate(messages, maxTokens: request["max_tokens"] as? Int ?? 1024) {
                    emit(["id": id, "text": $0])
                    return !requests.cancelled
                }
                emit(["id": id, "ok": true, "done": true, "cancelled": requests.cancelled, "tokens": stats.tokens,
                      "prompt_tokens": stats.promptTokens, "seconds": stats.seconds])
            } catch {
                emit(["id": id, "ok": false, "error": String("\(error)".prefix(500))])
            }
        case let op:
            emit(["id": id, "ok": false, "error": "unknown op \(op ?? "(none)")"])
        }
    }
    generator.close()
    return 0
}

/// stdin, read on its own thread so a cancel arrives while an answer is being written.
private final class AnswerRequests: @unchecked Sendable {
    private let lock = NSCondition()
    private var queue: [[String: Any]] = []
    private var ended = false
    private var cancelFlag = false

    var cancelled: Bool {
        get { lock.lock(); defer { lock.unlock() }; return cancelFlag }
        set { lock.lock(); cancelFlag = newValue; lock.unlock() }
    }

    func read() {
        while let line = readLine() {
            guard let data = line.data(using: .utf8),
                  let request = try? JSONSerialization.jsonObject(with: data) as? [String: Any] else { continue }
            lock.lock()
            if request["op"] as? String == "cancel" {
                cancelFlag = true
            } else {
                queue.append(request)
            }
            lock.signal()
            lock.unlock()
        }
        lock.lock()
        ended = true
        cancelFlag = true
        lock.signal()
        lock.unlock()
    }

    /// The next request, or nil once stdin has closed.
    func next() -> [String: Any]? {
        lock.lock()
        defer { lock.unlock() }
        while queue.isEmpty && !ended { lock.wait() }
        return queue.isEmpty ? nil : queue.removeFirst()
    }
}
