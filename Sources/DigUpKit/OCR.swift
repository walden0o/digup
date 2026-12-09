// RapidOCR for screenshots and scanned PDF pages, shared by macOS, Linux and Windows: a PP-OCRv6 tiny detector
// and small recognizer run in the `digup-ocr` helper (ocr-helper/, a Rust/simd-paddle-ocr-rs program). Everything is local; no image leaves the
// machine. The helper and its models are normally beside `digup` in `ocr/`; development builds are found by walking
// from the built `digup` back to the repository. `DIGUP_OCR` may name the helper or its folder, `DIGUP_OCR_MODELS`
// the model folder.
import Foundation

/// The developer benchmark's narrow view of OCR, keeping the engine itself internal to DigUpKit.
public enum OCRBenchmark {
    public static var isAvailable: Bool { OCR.isAvailable }

    /// Best seconds for one batch after a warm-up batch, how many images/characters it read, and whether the resident
    /// helper really served it. An older helper's one-shot fallback starts for every image, so it is not batch throughput.
    public static func measure(url: URL, batch: Int = 8,
                               tries: Int = 2) -> (seconds: Double, images: Int, characters: Int, daemon: Bool)? {
        guard OCR.isAvailable, batch > 0, tries > 0 else { return nil }
        let urls = Array(repeating: url, count: batch)
        var daemon = OCR.textsAndMode(ofImagesAt: urls).daemon   // startup and model load don't count
        var best = Double.infinity, characters = 0
        for _ in 0..<tries {
            let started = Date()
            let read = OCR.textsAndMode(ofImagesAt: urls)
            best = min(best, Date().timeIntervalSince(started))
            characters = read.texts.reduce(0) { $0 + $1.count }
            daemon = daemon && read.daemon
        }
        return (best, batch, characters, daemon)
    }
}

extension OCR {
    struct Installation {
        let executable: String
        let models: String
    }

    static let installation: Installation? = findInstallation()
    static let isAvailable = installation != nil

    /// The text in the image at `url`, for keyword search. Callers pass the PNG/JPEG they already rendered or scaled
    /// for indexing; the helper decodes only those two formats. A failure means no OCR words, not a failed file.
    static func text(ofImageAt url: URL) -> String {
        texts(ofImagesAt: [url]).first ?? ""
    }

    /// OCR text for a batch of images. One resident helper reads them all, so a scan does not pay the model's startup
    /// cost per page; inside the helper a small fixed pool recognizes batch members in parallel.
    static func texts(ofImagesAt urls: [URL]) -> [String] {
        textsAndMode(ofImagesAt: urls).texts
    }

    /// The batch and whether the resident helper served it (`OCRBenchmark` reports the one-shot fallback separately).
    static func textsAndMode(ofImagesAt urls: [URL]) -> (texts: [String], daemon: Bool) {
        guard let installation, !urls.isEmpty else { return (urls.map { _ in "" }, false) }
        let paths = urls.map(\.path)
        if let read = Daemon.shared?.texts(at: paths, installation: installation) { return (read, true) }
        // An older helper has no daemon mode: keep the one-shot command as the compatibility fallback.
        return (paths.map { path in
            let arguments = ["--models-dir", installation.models, "--threads", "2", path]
            guard let text = try? output(installation.executable, arguments) else { return "" }
            return text.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                .trimmingCharacters(in: .whitespacesAndNewlines)
        }, false)
    }

    private static var program: String {
        #if os(Windows)
        return "digup-ocr.exe"
        #else
        return "digup-ocr"
        #endif
    }

    private static func findInstallation() -> Installation? {
        let environment = ProcessInfo.processInfo.environment
        let chosenModels = environment["DIGUP_OCR_MODELS"].flatMap { $0.isEmpty ? nil : $0 }
        if let chosen = environment["DIGUP_OCR"], !chosen.isEmpty {
            if let found = installation(executable: chosen, models: chosenModels) { return found }
            for executable in [chosen + "/" + program, chosen + "/ocr/" + program] {
                if let found = installation(executable: executable, models: chosenModels) { return found }
            }
        }
        // Normally the helper is beside `digup`. In `swift test` the main executable can be the platform's xctest
        // runner outside the repository, while the loaded test bundle is inside `.build`: look from every loaded
        // bundle's executable, not only Bundle.main's.
        var starts: [URL] = []
        if let executable = Bundle.main.executableURL { starts.append(executable.deletingLastPathComponent()) }
        for bundle in Bundle.allBundles {
            if let executable = bundle.executableURL { starts.append(executable.deletingLastPathComponent()) }
        }
        #if DEBUG
        // In a source checkout the bundles loaded by `swift test` don't always expose their executable through
        // Foundation on macOS. The compile-time path still points at this file there; release apps don't use it.
        starts.append(URL(fileURLWithPath: #filePath).deletingLastPathComponent()
            .deletingLastPathComponent().deletingLastPathComponent())
        #endif
        var seen = Set<String>()
        for beside in starts where seen.insert(beside.path).inserted {
            for candidate in [beside.appendingPathComponent("ocr/" + program), beside.appendingPathComponent(program)] {
                if let found = installation(executable: candidate.path, models: chosenModels) { return found }
            }

            // Source builds: `.build/.../digup` or a test bundle is a few folders below the repository.
            var folder = beside
            for _ in 0..<10 {
                let rootModels = folder.appendingPathComponent("Vendor/ocr-models").path
                for binary in [folder.appendingPathComponent("ocr-helper/target/release/" + program),
                               folder.appendingPathComponent("Vendor/ocr-helper/bin/" + program)] {
                    if let found = installation(executable: binary.path, models: chosenModels ?? rootModels) { return found }
                }
                let parent = folder.deletingLastPathComponent()
                if parent.path == folder.path { break }
                folder = parent
            }
        }
        return nil
    }

    private static func installation(executable: String, models explicitModels: String?) -> Installation? {
        guard FileManager.default.isExecutableFile(atPath: executable) else { return nil }
        let folder = (executable as NSString).deletingLastPathComponent
        let candidates = [explicitModels, folder + "/models", folder + "/ocr-models", folder + "/../ocr-models",
                          folder + "/../../Resources/ocr-models"]
            .compactMap { $0 }
        for models in candidates where hasModels(models) {
            return Installation(executable: executable, models: models)
        }
        return nil
    }

    private static func hasModels(_ folder: String) -> Bool {
        guard ["small_rec.onnx", "rec_keys.txt"].allSatisfy({
            FileManager.default.fileExists(atPath: folder + "/" + $0)
        }) else { return false }
        // Current packages use the cheaper tiny detector; small_det remains accepted for older installations.
        return ["tiny_det.onnx", "small_det.onnx"].contains {
            FileManager.default.fileExists(atPath: folder + "/" + $0)
        }
    }

    /// The helper's whole standard output. Its errors go nowhere here: OCR is best-effort and the indexing watchdog
    /// already bounds the file being read.
    private static func output(_ tool: String, _ arguments: [String]) throws -> String {
        let process = Process()
        process.executableURL = URL(fileURLWithPath: tool)
        process.arguments = arguments
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = FileHandle.nullDevice
        process.standardInput = FileHandle.nullDevice
        try process.run()
        let data = pipe.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else {
            throw ExtractError.unreadable("digup-ocr failed (\(process.terminationStatus))")
        }
        return String(decoding: data, as: UTF8.self)
    }

    /// The resident OCR helpers behind `texts(ofImagesAt:)`. One helper process per small slice of the machine lets
    /// screenshots from concurrent extraction batches and PDF page batches recognize in parallel; each process keeps
    /// its own requests serialized. If a helper dies or replies badly it is restarted once, then the caller falls back
    /// to the one-shot command.
    private final class Daemon: @unchecked Sendable {
        struct Item: Decodable {
            let text: String?
            let error: String?
        }
        struct Reply: Decodable {
            let id: Int?
            let results: [Item]?
            let error: String?
        }

        static let shared: Daemon? = OCR.installation.map { _ in Daemon() }

        private let channels: [Channel]
        private let selectionLock = NSLock()
        private var nextChannel = 0

        private init() {
            let cores = max(1, ProcessInfo.processInfo.activeProcessorCount)
            // Each resident helper costs roughly 65 MB RSS after its models load. Cap them by memory as well as cores:
            // 4 processes need about 260 MB and only make sense on a desktop with several gigabytes free.
            let memorySlots = max(1, Int(ProcessInfo.processInfo.physicalMemory / (2 << 30)))
            let count = max(1, min(4, cores / 2, memorySlots))
            let threads = max(1, cores / count)
            channels = (0..<count).map { _ in Channel(threads: threads) }
        }

        func texts(at paths: [String], installation: Installation) -> [String]? {
            guard !paths.isEmpty else { return [] }
            let groups = min(channels.count, paths.count)
            if groups == 1 { return selectChannel().texts(at: paths, installation: installation) }
            let collected = Collected(count: paths.count)
            DispatchQueue.concurrentPerform(iterations: groups) { group in
                var indexes: [Int] = []
                var slice: [String] = []
                var index = group
                while index < paths.count {
                    indexes.append(index)
                    slice.append(paths[index])
                    index += groups
                }
                guard let read = channels[group].texts(at: slice, installation: installation), read.count == slice.count else {
                    collected.fail()
                    return
                }
                for (position, text) in zip(indexes, read) { collected.set(text, at: position) }
            }
            return collected.results()
        }

        private func selectChannel() -> Channel {
            selectionLock.withLock {
                let channel = channels[nextChannel % channels.count]
                nextChannel += 1
                return channel
            }
        }

        /// Results written by disjoint concurrent slices. The lock keeps the array itself single-writer-at-a-time.
        private final class Collected: @unchecked Sendable {
            private var texts: [String?]
            private var failed = false
            private let lock = NSLock()

            init(count: Int) { texts = [String?](repeating: nil, count: count) }

            func set(_ text: String, at index: Int) {
                lock.withLock { texts[index] = text }
            }

            func fail() {
                lock.withLock { failed = true }
            }

            func results() -> [String]? {
                lock.withLock {
                    guard !failed else { return nil }
                    let flattened = texts.compactMap { $0 }
                    return flattened.count == texts.count ? flattened : nil
                }
            }
        }

        /// One resident helper process. Its lock serializes requests on its stdin/stdout protocol.
        private final class Channel: @unchecked Sendable {
            private let threads: Int
            private let lock = NSLock()
            private var process: Process?
            private var input: Pipe?
            private var output: Pipe?
            private var buffer = Data()
            private var nextID = 1

            init(threads: Int) { self.threads = threads }

            func texts(at paths: [String], installation: Installation) -> [String]? {
                lock.lock()
                defer { lock.unlock() }
                for _ in 0..<2 {
                    do {
                        return try ask(paths, installation: installation)
                    } catch {
                        close()
                    }
                }
                return nil
            }

            private func ask(_ paths: [String], installation: Installation) throws -> [String] {
                try start(installation: installation)
                let id = nextID
                nextID += 1
                let request: [String: Any] = ["id": id, "paths": paths]
                var line = try JSONSerialization.data(withJSONObject: request)
                line.append(0x0A)
                guard let input, let output else { throw ExtractError.unreadable("digup-ocr didn't start") }
                do {
                    try input.fileHandleForWriting.write(contentsOf: line)
                } catch {
                    throw ExtractError.unreadable("can't write to digup-ocr")
                }
                let data = try readLine(from: output)
                let reply = try JSONDecoder().decode(Reply.self, from: data)
                guard reply.id == id, reply.error == nil, let results = reply.results, results.count == paths.count else {
                    throw ExtractError.unreadable(reply.error ?? "bad digup-ocr reply")
                }
                return results.map {
                    ($0.text ?? "").replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                }
            }

            private func start(installation: Installation) throws {
                if process?.isRunning == true { return }
                close()
                let process = Process()
                process.executableURL = URL(fileURLWithPath: installation.executable)
                // One batch worker per process: parallelism comes from independent processes here, not from the
                // helper's in-batch worker pool, whose threads contend for the same ONNX runtime work.
                process.arguments = ["--daemon", "--models-dir", installation.models, "--threads", "\(threads)",
                                     "--workers", "1"]
                let input = Pipe(), output = Pipe()
                process.standardInput = input
                process.standardOutput = output
                process.standardError = FileHandle.nullDevice
                try process.run()
                (self.process, self.input, self.output) = (process, input, output)
            }

            private func readLine(from output: Pipe) throws -> Data {
                while true {
                    if let newline = buffer.firstIndex(of: 0x0A) {
                        let line = buffer[buffer.startIndex..<newline]
                        buffer.removeSubrange(buffer.startIndex...newline)
                        return Data(line)
                    }
                    let chunk = output.fileHandleForReading.availableData
                    guard !chunk.isEmpty else { throw ExtractError.unreadable("digup-ocr exited") }
                    buffer.append(chunk)
                }
            }

            private func close() {
                if let input { try? input.fileHandleForWriting.close() }
                if let process, process.isRunning {
                    let deadline = Date().addingTimeInterval(1)
                    while process.isRunning, Date() < deadline { Thread.sleep(forTimeInterval: 0.02) }
                    if process.isRunning { process.terminate() }
                }
                (process, input, output) = (nil, nil, nil)
                buffer.removeAll(keepingCapacity: true)
            }
        }
    }

}
