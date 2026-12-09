import Foundation

/// One model for both indexes, started when the first file needs it and closed when the helper is done. The indexers
/// get it as an `Embedder` whose `close` leaves it be, since the other may be using it.
///
/// Loading is single-flight, and every embedding call is serialized: llama.cpp contexts are explicitly one-thread
/// owners, but the main and code indexes can otherwise have overlapping extraction pipelines at the same time.
public final class SharedEmbedder: @unchecked Sendable {
    private let make: () throws -> any Embedder
    private let lock = NSCondition()
    /// Held for a whole embedding call, so the single context never sees two callers at once (or a close mid-call).
    private let use = NSLock()
    private var model: (any Embedder)?
    private var warming = false
    private var closed = false

    public init(_ make: @escaping () throws -> any Embedder) {
        self.make = make
    }

    public var isRunning: Bool {
        lock.lock()
        defer { lock.unlock() }
        return model != nil || warming
    }

    /// Starts the model on another thread if it is not running already. A later `embedder()` waits for exactly this
    /// load rather than starting a second copy of the model.
    public func prewarm() {
        lock.lock()
        guard !closed, model == nil, !warming else {
            lock.unlock()
            return
        }
        warming = true
        lock.unlock()
        Thread.detachNewThread { [self] in
            do {
                let made = try make()
                lock.lock()
                warming = false
                if closed {
                    lock.broadcast()
                    lock.unlock()
                    made.close()
                } else {
                    model = made
                    lock.broadcast()
                    lock.unlock()
                }
            } catch {
                lock.lock()
                warming = false
                lock.broadcast()
                lock.unlock()
            }
        }
    }

    public func embedder() throws -> any Embedder {
        lock.lock()
        while warming {
            lock.wait()
        }
        guard !closed else {
            lock.unlock()
            throw WorkerError.failed("the indexing helper is closing")
        }
        if let model {
            lock.unlock()
            return Kept(owner: self, model: model)
        }
        warming = true
        lock.unlock()
        let made: any Embedder
        do {
            made = try make()
        } catch {
            lock.lock()
            warming = false
            lock.broadcast()
            lock.unlock()
            throw error
        }
        lock.lock()
        warming = false
        if closed {
            lock.broadcast()
            lock.unlock()
            made.close()
            throw WorkerError.failed("the indexing helper is closing")
        }
        model = made
        lock.broadcast()
        lock.unlock()
        return Kept(owner: self, model: made)
    }

    public func close() {
        lock.lock()
        closed = true
        while warming {
            lock.wait()
        }
        let current = model
        model = nil
        lock.broadcast()
        lock.unlock()

        // A call already in progress finishes first. Calls that arrive after `closed` fail before touching the model.
        use.lock()
        current?.close()
        use.unlock()
    }

    private func withModel<T>(_ body: (any Embedder) throws -> T) throws -> T {
        use.lock()
        defer { use.unlock() }
        lock.lock()
        let current = closed ? nil : model
        lock.unlock()
        guard let current else { throw WorkerError.failed("the indexing helper is closing") }
        return try body(current)
    }

    private final class Kept: Embedder {
        let owner: SharedEmbedder
        let model: any Embedder

        init(owner: SharedEmbedder, model: any Embedder) {
            self.owner = owner
            self.model = model
        }

        var info: WorkerInfo { model.info }
        func embedTexts(_ texts: [String]) throws -> [[Float]] {
            try owner.withModel { try $0.embedTexts(texts) }
        }
        func embedImages(_ paths: [String], budget: Int) throws -> [Embedding] {
            try owner.withModel { try $0.embedImages(paths, budget: budget) }
        }
        func embedAudio(_ paths: [String]) throws -> [Embedding] {
            try owner.withModel { try $0.embedAudio(paths) }
        }
        func close() {}
    }
}
