import Foundation

/// Embeds image/PDF-page artifacts that extraction has already prepared, while extraction and OCR continue.
/// Speculative work is keyed by a local id until extraction commits the matching persistent vector-queue row and binds
/// that row's segment/token to the id. The worker only hashes and infers; it never touches the index database. Results
/// are applied by the indexing thread, so SQLite keeps its one-connection/one-thread rule. Anything unbound, dropped or
/// interrupted remains only in the persistent `vector_queue` and is prepared again by the ordinary second phase.
public final class VectorImagePipeline: @unchecked Sendable {
    public struct Result: Sendable {
        public let job: VectorJob
        public let key: String
        public let vector: [Float]?
        public let error: String?
        public let seconds: Double
    }

    private struct Inference: Sendable {
        let key: String
        let vector: [Float]?
        let error: String?
        let seconds: Double
    }

    private struct Item: Sendable {
        let imagePath: String
        let kind: SegmentKind
        let budget: Int
        let bytes: Int64
        var binding: VectorJob?
        var inference: Inference?
    }

    private let makeEmbedder: () throws -> any Embedder
    private let artifactCapacity: Int
    private let byteCapacity: Int64
    private let itemCapacity: Int
    private let condition = NSCondition()
    private var items: [String: Item] = [:]
    private var queue: [String] = []
    private var results: [Result] = []
    private var queuedBytes: Int64 = 0
    private var started = false
    private var stopping = false
    private var working = false
    private var exited = false

    public init(artifactCapacity: Int = 512, byteCapacity: Int64 = 128 * 1024 * 1024,
                itemCapacity: Int = 2048, makeEmbedder: @escaping () throws -> any Embedder) {
        self.artifactCapacity = max(1, artifactCapacity)
        self.byteCapacity = max(1, byteCapacity)
        self.itemCapacity = max(1, itemCapacity)
        self.makeEmbedder = makeEmbedder
    }

    /// Takes ownership of `image.imagePath` when it returns an id. Nil means the caller still owns it and the normal
    /// vector pass will prepare the input again; extraction is never blocked by vector backpressure. Unfinished work is
    /// bounded both by artifact count and by bytes because the copies stay on disk until inference.
    public func offer(_ image: Indexer.SpeculativeVectorImage) -> String? {
        condition.lock()
        defer { condition.unlock() }
        let artifacts = queue.count + (working ? 1 : 0)
        guard !stopping, artifacts < artifactCapacity, items.count < itemCapacity,
              queuedBytes + image.bytes <= byteCapacity else { return nil }
        let id = UUID().uuidString
        items[id] = Item(imagePath: image.imagePath, kind: image.kind, budget: image.budget, bytes: image.bytes)
        queue.append(id)
        queuedBytes += image.bytes
        if !started {
            started = true
            Thread.detachNewThread { [self] in run() }
        }
        condition.signal()
        return id
    }

    /// Binds speculative work to the exact persistent queue row extraction committed. Stale bindings are harmless:
    /// applying them later still goes through the same segment+token generation check as the ordinary second phase.
    public func bind(_ id: String, job: VectorJob) {
        condition.lock()
        if var item = items[id] {
            item.binding = job
            if let inference = item.inference {
                results.append(Result(job: job, key: inference.key, vector: inference.vector,
                                      error: inference.error, seconds: inference.seconds))
                items.removeValue(forKey: id)
            } else {
                items[id] = item
            }
        }
        condition.unlock()
    }

    /// Finished bound results, removed from the pipeline. The indexing thread applies these in batches.
    public func takeResults() -> [Result] {
        condition.lock()
        let taken = results
        results = []
        condition.unlock()
        return taken
    }

    /// Waits for accepted inference work to finish. Completed bound results stay buffered for `takeResults`.
    public func drain() {
        condition.lock()
        while working || !queue.isEmpty { condition.wait() }
        condition.unlock()
    }

    /// Stops promptly and waits for the one inference already running to leave. Pending and finished-but-unapplied work
    /// is dropped: its persistent queue rows remain, so shutdown never blocks behind the whole backlog or loses correctness.
    public func stop() {
        condition.lock()
        stopping = true
        for id in queue {
            if let item = items[id] { try? FileManager.default.removeItem(atPath: item.imagePath) }
        }
        queue = []
        items = [:]
        results = []
        queuedBytes = 0
        if !started { exited = true }
        condition.signal()
        while !exited { condition.wait() }
        condition.unlock()
    }

    private func run() {
        var embedder: (any Embedder)?
        while true {
            condition.lock()
            while queue.isEmpty && !stopping { condition.wait() }
            if queue.isEmpty && stopping {
                exited = true
                condition.broadcast()
                condition.unlock()
                return
            }
            let id = queue.removeFirst()
            guard let item = items[id] else {
                condition.unlock()
                continue
            }
            queuedBytes -= item.bytes
            working = true
            condition.unlock()

            let inference = process(item, embedder: &embedder)

            condition.lock()
            working = false
            if var current = items[id] {
                if let inference {
                    if let binding = current.binding {
                        results.append(Result(job: binding, key: inference.key, vector: inference.vector,
                                              error: inference.error, seconds: inference.seconds))
                        items.removeValue(forKey: id)
                    } else {
                        current.inference = inference
                        items[id] = current
                    }
                } else {
                    // Startup/protocol failures are retried through the persistent queue in the ordinary second phase.
                    items.removeValue(forKey: id)
                }
            }
            condition.broadcast()
            condition.unlock()
        }
    }

    private func process(_ item: Item, embedder: inout (any Embedder)?) -> Inference? {
        defer { try? FileManager.default.removeItem(atPath: item.imagePath) }
        do {
            guard FileManager.default.fileExists(atPath: item.imagePath) else { return nil }
            // Model startup is not per-vector work. Once the shared model is running, hash plus inference measure the
            // same input contract as the ordinary second phase.
            if embedder == nil { embedder = try makeEmbedder() }
            let started = Date()
            let key = try IndexProfiler.measure("overlap.input_hash") {
                try Vectors.inputHash(kind: item.kind.rawValue,
                                      detail: "\(Modality.image.rawValue)|\(item.budget)",
                                      data: Data(contentsOf: URL(fileURLWithPath: item.imagePath)))
            }
            let embedding = try IndexProfiler.measure(
                item.kind == .pageImage ? "overlap.page.inference" : "overlap.image.inference"
            ) {
                try embedder!.embedImages([item.imagePath], budget: item.budget)
            }
            guard let first = embedding.first else { return nil }
            let seconds = Date().timeIntervalSince(started)
            if let vector = first.vector {
                return Inference(key: key, vector: vector, error: nil, seconds: seconds)
            }
            // A per-input model error is deterministic for these exact bytes. The indexing thread marks it failed
            // rather than letting the persistent queue retry it forever.
            return Inference(key: key, vector: nil, error: first.error ?? "embedded no vector", seconds: seconds)
        } catch {
            // Startup and protocol failures are not evidence that the file is bad. This job is dropped here, remains in
            // the persistent queue, and the ordinary second phase either retries it or surfaces the model failure.
            return nil
        }
    }
}
