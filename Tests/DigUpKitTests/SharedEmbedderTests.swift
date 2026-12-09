import Foundation
import Testing
@testable import DigUpKit

private struct SendableBox<T>: @unchecked Sendable {
    let value: T
}

private final class CountingEmbedder: Embedder, @unchecked Sendable {
    let info = WorkerInfo(model: "counting", revision: "0000000", runtime: "test", dtype: "f32",
                          dim: Vectors.dimension, textOnly: false, loadSeconds: nil)
    private let lock = NSLock()
    private var active = 0
    private(set) var calls = 0
    private(set) var mostActive = 0

    private func enter() {
        lock.lock()
        active += 1
        calls += 1
        mostActive = max(mostActive, active)
        lock.unlock()
        Thread.sleep(forTimeInterval: 0.01)
    }

    private func leave() {
        lock.lock()
        active -= 1
        lock.unlock()
    }

    func embedTexts(_ texts: [String]) throws -> [[Float]] {
        enter()
        defer { leave() }
        return texts.map { _ in [Float](repeating: 0, count: Vectors.dimension) }
    }

    func embedImages(_ paths: [String], budget: Int) throws -> [Embedding] {
        enter()
        defer { leave() }
        return paths.map { _ in Embedding(vector: [Float](repeating: 0, count: Vectors.dimension), error: nil) }
    }

    func embedAudio(_ paths: [String]) throws -> [Embedding] {
        enter()
        defer { leave() }
        return paths.map { _ in Embedding(vector: [Float](repeating: 0, count: Vectors.dimension), error: nil) }
    }

    func close() {}
}

private final class BlockingEmbedder: Embedder, @unchecked Sendable {
    let info = WorkerInfo(model: "blocking", revision: "0000000", runtime: "test", dtype: "f32",
                          dim: Vectors.dimension, textOnly: false, loadSeconds: nil)
    let entered = DispatchSemaphore(value: 0)
    let release = DispatchSemaphore(value: 0)
    private let lock = NSLock()
    private(set) var closes = 0

    func embedTexts(_ texts: [String]) throws -> [[Float]] {
        entered.signal()
        release.wait()
        return texts.map { _ in [Float](repeating: 0, count: Vectors.dimension) }
    }

    func embedImages(_ paths: [String], budget: Int) throws -> [Embedding] { [] }
    func embedAudio(_ paths: [String]) throws -> [Embedding] { [] }

    func close() {
        lock.lock()
        closes += 1
        lock.unlock()
    }
}

@Suite final class SharedEmbedderTests {
    @Test func concurrentStartupsMakeOneModel() throws {
        let lock = NSLock()
        var makes = 0
        let shared = SharedEmbedder {
            Thread.sleep(forTimeInterval: 0.05)
            lock.lock()
            makes += 1
            lock.unlock()
            return CountingEmbedder()
        }

        for _ in 0..<4 { shared.prewarm() }
        _ = try shared.embedder()
        _ = try shared.embedder()
        lock.lock()
        let made = makes
        lock.unlock()
        #expect(made == 1)
        shared.close()
    }

    @Test func callsAreSerializedAcrossIndexWrappers() async throws {
        let fake = CountingEmbedder()
        let shared = SharedEmbedder { fake }
        let first = SendableBox(value: try shared.embedder())
        let second = SendableBox(value: try shared.embedder())

        DispatchQueue.concurrentPerform(iterations: 8) { index in
            let embedder = index.isMultiple(of: 2) ? first.value : second.value
            _ = try? embedder.embedTexts(["text \(index)"])
        }

        #expect(fake.calls == 8)
        #expect(fake.mostActive == 1)
    }

    @Test func closeWaitsForACallAndRejectsLaterCalls() throws {
        let fake = BlockingEmbedder()
        let shared = SharedEmbedder { fake }
        let kept = SendableBox(value: try shared.embedder())
        let embeddingDone = DispatchSemaphore(value: 0)
        Thread.detachNewThread {
            _ = try? kept.value.embedTexts(["in progress"])
            embeddingDone.signal()
        }
        #expect(fake.entered.wait(timeout: .now() + 1) == .success)

        let closeDone = DispatchSemaphore(value: 0)
        Thread.detachNewThread {
            shared.close()
            closeDone.signal()
        }
        #expect(closeDone.wait(timeout: .now() + 0.1) == .timedOut)

        fake.release.signal()
        #expect(embeddingDone.wait(timeout: .now() + 1) == .success)
        #expect(closeDone.wait(timeout: .now() + 1) == .success)
        #expect(fake.closes == 1)
        #expect(throws: WorkerError.self) { try kept.value.embedTexts(["too late"]) }
    }
}
