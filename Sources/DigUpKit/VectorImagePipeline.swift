import Foundation

/// Embeds image/PDF-page artifacts that extraction has already prepared, while extraction continues with later files.
/// The worker only hashes and infers; it never touches the index database. Results are applied by the indexing thread,
/// so SQLite keeps its one-connection/one-thread rule. Anything dropped or interrupted here remains in the persistent
/// `vector_queue` and is prepared again by the ordinary second phase.
public final class VectorImagePipeline: @unchecked Sendable {
    public struct Result: Sendable {
        public let job: VectorJob
        public let key: String
        public let vector: [Float]?
        public let error: String?
        public let seconds: Double
    }

    private let makeEmbedder: () throws -> any Embedder
    private let capacity: Int
    private let condition = NSCondition()
    private var jobs: [Indexer.PreparedVectorImage] = []
    private var results: [Result] = []
    private var started = false
    private var stopping = false
    private var working = false
    private var exited = false

    public init(capacity: Int = 64, makeEmbedder: @escaping () throws -> any Embedder) {
        self.capacity = max(1, capacity)
        self.makeEmbedder = makeEmbedder
    }

    /// Takes ownership of `image.imagePath` when true. False means the caller still owns it and the normal vector pass
    /// will prepare the input again; extraction is never blocked by vector backpressure.
    public func offer(_ image: Indexer.PreparedVectorImage) -> Bool {
        condition.lock()
        defer { condition.unlock() }
        guard !stopping, jobs.count + results.count + (working ? 1 : 0) < capacity else { return false }
        jobs.append(image)
        if !started {
            started = true
            Thread.detachNewThread { [self] in run() }
        }
        condition.signal()
        return true
    }

    /// Finished results, removed from the pipeline. The indexing thread applies these in batches.
    public func takeResults() -> [Result] {
        condition.lock()
        let taken = results
        results = []
        condition.unlock()
        return taken
    }

    /// Waits for accepted inference work to finish. Completed results stay buffered for `takeResults`.
    public func drain() {
        condition.lock()
        while working || !jobs.isEmpty { condition.wait() }
        condition.unlock()
    }

    /// Stops promptly and waits for the one inference already running to leave. Pending and finished-but-unapplied work
    /// is dropped: its persistent queue rows remain, so shutdown never blocks behind the whole backlog or loses correctness.
    public func stop() {
        condition.lock()
        stopping = true
        for image in jobs { try? FileManager.default.removeItem(atPath: image.imagePath) }
        jobs = []
        results = []
        if !started { exited = true }
        condition.signal()
        while !exited { condition.wait() }
        condition.unlock()
    }

    private func run() {
        var embedder: (any Embedder)?
        while true {
            condition.lock()
            while jobs.isEmpty && !stopping { condition.wait() }
            if jobs.isEmpty && stopping {
                exited = true
                condition.broadcast()
                condition.unlock()
                return
            }
            let image = jobs.removeFirst()
            working = true
            condition.unlock()

            process(image, embedder: &embedder)

            condition.lock()
            working = false
            condition.broadcast()
            condition.unlock()
        }
    }

    private func process(_ image: Indexer.PreparedVectorImage, embedder: inout (any Embedder)?) {
        defer { try? FileManager.default.removeItem(atPath: image.imagePath) }
        let job = VectorJob(segment: image.segment, file: image.file, modality: .image, prompt: "", token: image.token,
                            kind: image.kind, fileKind: image.fileKind, input: .image, path: image.path, loc: image.loc)
        do {
            guard FileManager.default.fileExists(atPath: image.imagePath) else { return }
            // Model startup is not per-vector work. Once the shared model is running, hash plus inference measure the
            // same input contract as the ordinary second phase.
            if embedder == nil { embedder = try makeEmbedder() }
            let started = Date()
            let key = try IndexProfiler.measure("overlap.input_hash") {
                try Vectors.inputHash(kind: image.kind.rawValue,
                                      detail: "\(Modality.image.rawValue)|\(image.budget)",
                                      data: Data(contentsOf: URL(fileURLWithPath: image.imagePath)))
            }
            let embedding = try IndexProfiler.measure(
                image.kind == .pageImage ? "overlap.page.inference" : "overlap.image.inference"
            ) {
                try embedder!.embedImages([image.imagePath], budget: image.budget)
            }
            guard let first = embedding.first else { return }
            let seconds = Date().timeIntervalSince(started)
            if let vector = first.vector {
                record(Result(job: job, key: key, vector: vector, error: nil, seconds: seconds))
            } else {
                // A per-input model error is deterministic for these exact bytes. The indexing thread marks it failed
                // rather than letting the persistent queue retry it forever.
                record(Result(job: job, key: key, vector: nil,
                              error: first.error ?? "embedded no vector", seconds: seconds))
            }
        } catch {
            // Startup and protocol failures are not evidence that the file is bad. This job is dropped here, remains in
            // the persistent queue, and the ordinary second phase either retries it or surfaces the model failure.
        }
    }

    private func record(_ result: Result) {
        condition.lock()
        results.append(result)
        condition.unlock()
    }
}
