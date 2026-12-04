import DigUpKit
import Foundation

/// The answer model for the Ask window: `digup answer-worker`, started for the first question and stopped after
/// `idleSeconds` without one, so its ~2.5 GB go back to the system. Its clock is its own: asking keeps the query
/// encoder only as long as its own idle exit says, and searching never keeps this one.
nonisolated final class Answerer: @unchecked Sendable {
    let modelsDirectory: URL
    let indexDirectory: URL
    let idleSeconds: Double
    private let queue = DispatchQueue(label: "DigUp.answer", qos: .userInitiated)

    // queue only
    private var idleExit: DispatchWorkItem?

    // Any thread, under `lock`: the worker (also for `cancel`, which mustn't wait for the queue)
    private let lock = NSLock()
    private var worker: AnswerWorker?
    private var stopped = false   // Stop came for the answer asked for last (while its model was loading, say)

    init(settings: AppSettings) {
        modelsDirectory = settings.modelsDirectory
        indexDirectory = settings.indexDirectory
        idleSeconds = settings.encoderIdleSeconds
    }

    /// The answer model is on disk (or `$DIGUP_ANSWER_MODEL` names one).
    var modelReady: Bool {
        if let chosen = ProcessInfo.processInfo.environment["DIGUP_ANSWER_MODEL"], !chosen.isEmpty {
            return FileManager.default.fileExists(atPath: chosen)
        }
        return ModelFiles.missing([ModelFiles.answer], in: modelsDirectory).isEmpty
    }

    var isRunning: Bool { lock.withLock { worker != nil } }

    /// Answers `messages`, `onText` getting the text as it comes (on the answer queue).
    func answer(_ messages: [ChatMessage], onText: @escaping @Sendable (String) -> Void) async throws -> AnswerWorker.Done {
        lock.withLock { stopped = false }
        return try await withCheckedThrowingContinuation { continuation in
            queue.async { [self] in
                idleExit?.cancel()
                defer { scheduleIdleExit() }
                do {
                    let worker = try runningWorker()
                    let stopped = { self.lock.withLock { self.stopped } }
                    guard !stopped() else { return continuation.resume(returning: AnswerWorker.Done(cancelled: true)) }
                    continuation.resume(returning: try worker.answer(messages, stopped: stopped, onText: onText))
                } catch {
                    log("answerer: \(error)")
                    stopWorker()   // the next question starts a new one
                    continuation.resume(throwing: error)
                }
            }
        }
    }

    /// Stops the answer being written, or about to be (its model still loading).
    func cancel() {
        lock.withLock { () -> AnswerWorker? in
            stopped = true
            return self.worker
        }?.cancel()
    }

    /// Quits the worker now (the app is quitting).
    func stop() {
        cancel()
        queue.sync { stopWorker() }
    }

    private func runningWorker() throws -> AnswerWorker {
        if let running = lock.withLock({ self.worker }), running.isRunning { return running }
        let started = Date()
        var environment = ["DIGUP_MODELS": modelsDirectory.path]
        if let chosen = ProcessInfo.processInfo.environment["DIGUP_ANSWER_MODEL"] { environment["DIGUP_ANSWER_MODEL"] = chosen }
        let worker = try AnswerWorker(executable: Bundle.main.bundleURL.appendingPathComponent("Contents/Helpers/digup"),
                                      environment: environment,
                                      log: indexDirectory.appendingPathComponent("worker-answer.log"))
        lock.withLock { self.worker = worker }
        log("answerer: ready in \(ms(since: started)) (model load \(worker.loadSeconds) s)")
        return worker
    }

    private func scheduleIdleExit() {
        idleExit?.cancel()
        let exit = DispatchWorkItem { [self] in
            guard lock.withLock({ self.worker }) != nil else { return }
            log("answerer: idle for \(Int(idleSeconds)) s, stopping")
            stopWorker()
        }
        idleExit = exit
        queue.asyncAfter(deadline: .now() + idleSeconds, execute: exit)
    }

    private func stopWorker() {
        let worker = lock.withLock { () -> AnswerWorker? in
            defer { self.worker = nil }
            return self.worker
        }
        worker?.close()
        idleExit?.cancel()
        idleExit = nil
    }
}
