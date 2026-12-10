import DigUpKit
import Foundation
import LlamaRuntime

/// `digup ask-service`: retrieval plus the answer model as one long-lived process, for shells that can't link
/// DigUpKit. The process keeps the answer model loaded once it has been used, so follow-up questions don't load the
/// 2.1 GB model again; a shell ends the process when its Ask window closes or when it wants the memory back.
///
/// Protocol: one JSON request per line on stdin, JSON responses/events on stdout carrying the request's `id`.
///   → {"ready": true}
///   ← {"id": ID, "op": "ask", "question": "…", "code": bool, "max_tokens": N}
///   → {"id": ID, "event": "retrieving"}
///   → {"id": ID, "event": "sources", "sources": […]}
///   → {"id": ID, "text": "…"} …
///   → {"id": ID, "ok": true, "done": true, "cancelled": B, "answer": "…", "sources": […], "cited": […],
///      "retrieve_seconds": S, "load_seconds": S, "prompt_tokens": N, "tokens": N, "seconds": S}
///   ← {"op": "cancel"} stops the answer under way; {"op": "quit"} ends the process.
/// Retrieval uses the same hybrid search and `Answering` source extraction as `digup ask`; generation is streamed.
func askService(_ args: Arguments) -> Int32 {
    emit(["ready": true])
    let requests = AskServiceRequests()
    Thread.detachNewThread { requests.read() }

    var generator: LlamaGenerator?
    var queryEmbedder: (any Embedder)?
    var mainStore: IndexStore?
    var mainSearcher: Searcher?
    var codeStore: IndexStore?
    var codeSearcher: Searcher?

    func closeModels() {
        generator?.close()
        generator = nil
        queryEmbedder?.close()
        queryEmbedder = nil
    }

    func vector(for question: String, store: IndexStore, searcher: Searcher,
                prompt: (String) -> String) throws -> [Float]? {
        guard searcher.vectorCount > 0 else { return nil }
        if queryEmbedder == nil {
            queryEmbedder = try makeEmbedder(textOnly: true,
                                             log: store.directory.appendingPathComponent("worker-query.log"))
        }
        guard let embedder = queryEmbedder else { return nil }
        if let source = searcher.vectorSource, source != embedder.info.vectorSource {
            throw CLIError("index vectors come from \(source) but the query encoder is \(embedder.info.vectorSource)")
        }
        return try embedder.embedTexts([prompt(question)]).first
    }

    func index(code: Bool) throws -> (store: IndexStore, searcher: Searcher) {
        if code {
            if let codeStore, let codeSearcher { return (codeStore, codeSearcher) }
            let store = try IndexStore(directory: args.indexFolder, file: IndexStore.codeFile)
            let searcher = try Searcher(store: store)
            codeStore = store
            codeSearcher = searcher
            return (store, searcher)
        }
        if let mainStore, let mainSearcher { return (mainStore, mainSearcher) }
        let store = try IndexStore(directory: args.indexFolder, file: IndexStore.mainFile)
        let searcher = try Searcher(store: store)
        mainStore = store
        mainSearcher = searcher
        return (store, searcher)
    }

    while let request = requests.next() {
        let id: Any = request["id"] ?? NSNull()
        switch request["op"] as? String {
        case "quit":
            emit(["id": id, "ok": true])
            closeModels()
            return 0
        case "ask":
            requests.cancelled = false
            do {
                var question = (request["question"] as? String ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
                guard !question.isEmpty else { throw CLIError("ask what?") }
                let explicitCode = request["code"] as? Bool
                let prefixed = CodeQuery.text(of: question)
                if let prefixed { question = prefixed }
                let code = explicitCode ?? (prefixed != nil)
                let maxTokens = request["max_tokens"] as? Int ?? 1024

                emit(["id": id, "event": "retrieving"])
                let started = Date()
                let (store, searcher) = try index(code: code)
                let vector = try vector(for: question, store: store, searcher: searcher,
                                        prompt: code ? Prompts.codeQuery : Prompts.query)
                let hits = try searcher.search(question, queryVector: vector, limit: 20)
                let sources = Answering.sources(from: try searcher.answerHits(hits, query: question, queryVector: vector)) {
                    try? searcher.passage(ofSegment: $0)
                }
                let retrieved = Date()
                if requests.cancelled {
                    emit(["id": id, "ok": true, "done": true, "cancelled": true, "answer": "",
                          "sources": sources.map(sourceFields), "cited": [],
                          "retrieve_seconds": retrieved.timeIntervalSince(started)])
                    continue
                }
                guard !sources.isEmpty else {
                    emit(["id": id, "ok": true, "done": true, "cancelled": false, "answer": "", "sources": [],
                          "cited": [], "retrieve_seconds": retrieved.timeIntervalSince(started)])
                    continue
                }
                emit(["id": id, "event": "sources", "sources": sources.map(sourceFields)])

                if generator == nil {
                    generator = try LlamaGenerator(model: LlamaGenerator.locate(),
                                                   log: store.directory.appendingPathComponent("worker-answer.log"))
                }
                var answer = ""
                let stats = try generator!.generate(Answering.messages(question: question, sources: sources),
                                                    maxTokens: maxTokens) { text in
                    answer += text
                    emit(["id": id, "text": text])
                    return !requests.cancelled
                }
                answer = Answering.normalizingCitations(in: answer, count: sources.count)
                let cited = Answering.cited(in: answer, count: sources.count)
                emit(["id": id, "ok": true, "done": true, "cancelled": requests.cancelled, "answer": answer,
                      "sources": sources.map(sourceFields), "cited": cited,
                      "retrieve_seconds": retrieved.timeIntervalSince(started),
                      "load_seconds": generator?.loadSeconds ?? 0,
                      "prompt_tokens": stats.promptTokens, "tokens": stats.tokens, "seconds": stats.seconds])
            } catch {
                emit(["id": id, "ok": false, "error": String("\(error)".prefix(500))])
            }
        case let op:
            emit(["id": id, "ok": false, "error": "unknown op \(op ?? "(none)")"])
        }
    }
    closeModels()
    return 0
}

/// stdin, read on its own thread so a cancel arrives while an answer is being written.
private final class AskServiceRequests: @unchecked Sendable {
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
