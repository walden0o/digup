import CLlama
import DigUpKit
import Foundation

/// The answer model (`ModelFiles.answer`, or any chat GGUF in `$DIGUP_ANSWER_MODEL`) on llama.cpp, in this process:
/// the chat goes through the model's own template, then tokens are sampled one at a time and handed out as text.
///
/// One thread at a time; `close()` frees the model (about 2.5 GB with its context).
public final class LlamaGenerator {
    /// The whole chat and the answer must fit: 8k tokens hold `Answering`'s passages and a long answer.
    public static let contextTokens = 8192

    public let modelPath: URL
    public let loadSeconds: Double
    private var model: OpaquePointer?
    private var context: OpaquePointer?
    private let vocab: OpaquePointer?
    private let template: String?

    /// `$DIGUP_ANSWER_MODEL` (a GGUF file), else `ModelFiles.answer` in the first of `LlamaModels.folders` that has
    /// it, then in the Hugging Face cache.
    public static func locate() throws -> URL {
        if let chosen = ProcessInfo.processInfo.environment["DIGUP_ANSWER_MODEL"], !chosen.isEmpty {
            guard FileManager.default.fileExists(atPath: chosen) else { throw WorkerError.notFound(chosen) }
            return URL(fileURLWithPath: chosen)
        }
        let file = ModelFiles.answer
        let cache = ModelFiles.huggingFaceSnapshot(repository: file.repository, revision: file.revision)
        let folders = LlamaModels.folders + (LlamaModels.folders.contains(cache) ? [] : [cache])
        for folder in folders {
            let url = folder.appendingPathComponent(file.name)
            if FileManager.default.fileExists(atPath: url.path) { return url }
        }
        throw WorkerError.notFound("no \(file.name) in " + folders.map(\.path).joined(separator: ", ")
            + "; get it with: digup download-model --answer")
    }

    public init(model path: URL, log: URL? = nil) throws {
        let started = Date()
        LlamaLog.shared.send(to: log)
        _ = LlamaEmbedder.backend
        var modelParams = llama_model_default_params()
        // Not `LlamaEmbedder.cpuOnly`, which the speed check sets where the processor encodes faster: writing with a 3B
        // model is a GPU's job wherever there is one.
        modelParams.n_gpu_layers = ProcessInfo.processInfo.environment["DIGUP_DEVICE"] == "cpu" ? 0 : 999
        guard let model = llama_model_load_from_file(path.path, modelParams) else {
            throw WorkerError.failed("can't load \(path.path)")
        }
        var params = llama_context_default_params()
        params.n_ctx = UInt32(Self.contextTokens)
        params.n_batch = 512
        params.n_ubatch = 512
        params.n_seq_max = 1
        #if !os(macOS)
        params.n_threads = LlamaEmbedder.threads
        params.n_threads_batch = LlamaEmbedder.threads
        #endif
        guard let context = llama_init_from_model(model, params) else {
            llama_model_free(model)
            throw WorkerError.failed("can't create a llama.cpp context")
        }
        self.model = model
        self.context = context
        vocab = llama_model_get_vocab(model)
        template = llama_model_chat_template(model, nil).map { String(cString: $0) }
        modelPath = path
        loadSeconds = (Date().timeIntervalSince(started) * 100).rounded() / 100
    }

    deinit { close() }

    public func close() {
        if let context { llama_free(context) }
        if let model { llama_model_free(model) }
        context = nil
        model = nil
    }

    /// What one answer took.
    public struct Stats: Sendable {
        public let promptTokens: Int
        public let tokens: Int
        public let seconds: Double
    }

    /// Answers `messages`, handing out the text as it comes; `onText` returning false stops it (cancelled). At most
    /// `maxTokens` tokens, ending early at the model's end of turn.
    @discardableResult
    public func generate(_ messages: [ChatMessage], maxTokens: Int = 1024, temperature: Float = 0.2,
                         onText: (String) -> Bool) throws -> Stats {
        guard let context else { throw WorkerError.failed("the answer model was closed") }
        let started = Date()
        llama_memory_clear(llama_get_memory(context), true)
        var prompt = try tokenize(try format(messages))
        let room = Self.contextTokens - maxTokens
        guard prompt.count < room else {
            throw WorkerError.failed("the question and its passages take \(prompt.count) tokens, more than \(room)")
        }
        let promptTokens = prompt.count
        for start in stride(from: 0, to: prompt.count, by: 512) {
            let count = min(512, prompt.count - start)
            let status = prompt.withUnsafeMutableBufferPointer {
                llama_decode(context, llama_batch_get_one($0.baseAddress! + start, Int32(count)))
            }
            guard status == 0 else { throw WorkerError.failed("llama_decode failed on the prompt (\(status))") }
        }
        prompt = []

        let sampler = llama_sampler_chain_init(llama_sampler_chain_default_params())
        defer { llama_sampler_free(sampler) }
        llama_sampler_chain_add(sampler, llama_sampler_init_penalties(llama_vocab_n_tokens(vocab), 64, 1.1, 0, 0))
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(40))
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(0.9, 1))
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(temperature))
        llama_sampler_chain_add(sampler, llama_sampler_init_dist(UInt32.random(in: 0...UInt32.max)))

        var stream = UTF8Stream()
        var generated = 0
        var piece = [CChar](repeating: 0, count: 256)
        while generated < maxTokens {
            var token = llama_sampler_sample(sampler, context, -1)
            if llama_vocab_is_eog(vocab, token) { break }
            generated += 1
            let length = llama_token_to_piece(vocab, token, &piece, Int32(piece.count), 0, false)
            if length > 0 {
                let text = stream.push(piece[0..<Int(length)].map { UInt8(bitPattern: $0) })
                if !text.isEmpty, !onText(text) { break }
            }
            let status = llama_decode(context, llama_batch_get_one(&token, 1))
            guard status == 0 else { throw WorkerError.failed("llama_decode failed (\(status))") }
        }
        let rest = stream.finish()
        if !rest.isEmpty { _ = onText(rest) }
        return Stats(promptTokens: promptTokens, tokens: generated, seconds: Date().timeIntervalSince(started))
    }

    /// The chat as the model's template writes it, ending where the assistant's answer starts.
    private func format(_ messages: [ChatMessage]) throws -> String {
        let roles = messages.map { strdup($0.role) }, contents = messages.map { strdup($0.content) }
        defer { (roles + contents).forEach { free($0) } }
        let chat = zip(roles, contents).map { llama_chat_message(role: $0, content: $1) }
        var buffer = [CChar](repeating: 0, count: messages.reduce(0) { $0 + $1.content.utf8.count } * 2 + 1024)
        var length = llama_chat_apply_template(template, chat, chat.count, true, &buffer, Int32(buffer.count))
        if length > buffer.count {
            buffer = [CChar](repeating: 0, count: Int(length) + 1)
            length = llama_chat_apply_template(template, chat, chat.count, true, &buffer, Int32(buffer.count))
        }
        guard length > 0 else { throw WorkerError.failed("the model's chat template isn't one llama.cpp knows") }
        return String(decoding: buffer[0..<Int(length)].map { UInt8(bitPattern: $0) }, as: UTF8.self)
    }

    private func tokenize(_ text: String) throws -> [llama_token] {
        let utf8 = Array(text.utf8CString)
        var tokens = [llama_token](repeating: 0, count: utf8.count + 8)
        var count = llama_tokenize(vocab, utf8, Int32(utf8.count - 1), &tokens, Int32(tokens.count), true, true)
        if count < 0 {
            tokens = [llama_token](repeating: 0, count: Int(-count))
            count = llama_tokenize(vocab, utf8, Int32(utf8.count - 1), &tokens, Int32(tokens.count), true, true)
        }
        guard count >= 0 else { throw WorkerError.failed("can't tokenize the prompt") }
        return Array(tokens.prefix(Int(count)))
    }
}
