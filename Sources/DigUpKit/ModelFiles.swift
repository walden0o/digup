#if canImport(CryptoKit)
import CryptoKit
#endif
import Foundation

/// The EmbeddingGemma 2 files the app runs: ggml-org's Q8_0 GGUF conversion at one pinned revision of the repo (made
/// from google/embeddinggemma-2 at 914f7f8, the weights the mlx-vlm reference runs). Never the F16 files: the model's
/// activations overflow float16.
///
/// The app downloads them on first launch (`ModelDownload`) and the helper loads them (`LlamaModels`); this is what
/// both agree on.
public enum ModelFiles {
    public static let repository = "ggml-org/embeddinggemma-2-GGUF"
    public static let revision = "bfcd298762cc34d0357ece5ebdd31791a3a374d8"

    /// Where the model files come from. The `DIGUP_HF_ENDPOINT` environment variable wins, then the `hfEndpoint`
    /// default (settable with `defaults write`), then huggingface.co itself. Networks that can't reach Hugging Face
    /// can point this at a mirror that serves the same `/resolve/` URLs, e.g. `https://hf-mirror.com`. A value that
    /// doesn't make a valid URL is ignored: a typo in settings must never crash the download.
    public static var endpoint: String {
        let environment = ProcessInfo.processInfo.environment
        for value in [environment["DIGUP_HF_ENDPOINT"], UserDefaults.standard.string(forKey: "hfEndpoint")] {
            if let value, validEndpoint(value) != nil { return value }
        }
        return "https://huggingface.co"
    }

    /// `value` when a file URL can be built on it, else nil (a space or control character in the host, say).
    static func validEndpoint(_ value: String) -> String? {
        guard !value.isEmpty,
              URL(string: "\(value)/\(repository)/resolve/\(revision)/embeddinggemma-2-Q8_0.gguf") != nil else { return nil }
        return value
    }

    public struct File: Sendable, Equatable {
        public let name: String
        public let bytes: Int64
        public let sha256: String
        /// The Hugging Face repository and pinned revision it comes from (EmbeddingGemma 2's unless said otherwise).
        public let repository: String
        public let revision: String

        public init(name: String, bytes: Int64, sha256: String, repository: String = ModelFiles.repository,
                    revision: String = ModelFiles.revision) {
            self.name = name
            self.bytes = bytes
            self.sha256 = sha256
            self.repository = repository
            self.revision = revision
        }

        /// The endpoint's address for this file at the pinned revision (it redirects to a CDN that takes HTTP ranges).
        public var url: URL {
            URL(string: "\(ModelFiles.endpoint)/\(repository)/resolve/\(revision)/\(name)")!
        }
    }

    /// The text model (310 MB): all that queries need.
    public static let text = File(name: "embeddinggemma-2-Q8_0.gguf", bytes: 309_855_456,
                                  sha256: "2188ac1deca4b77dffefd603c2776a9d76d9d74ec01841392982ebb840b09135")
    /// The image and audio encoders (555 MB).
    public static let media = File(name: "mmproj-embeddinggemma-2-Q8_0.gguf", bytes: 554_821_024,
                                   sha256: "c4a8a52691ecef40618438928bdf9e68379b854e24166f292592353db0aab64f")
    /// In download order.
    public static let all = [text, media]
    public static let totalBytes = all.reduce(0) { $0 + $1.bytes }

    /// The answer model for questions about the index (`digup ask`, the Mac app's Ask window): Qwen2.5-3B-Instruct,
    /// Qwen's own Q4_K_M GGUF (2.1 GB). EmbeddingGemma only makes vectors; answering needs a model that writes, and this
    /// one answers Chinese as well as English at a size a 16 GB Mac holds beside the encoder. Downloaded only when asked
    /// for (`download-model --answer`, the Ask window), never by onboarding: search doesn't need it.
    public static let answer = File(name: "qwen2.5-3b-instruct-q4_k_m.gguf", bytes: 2_104_932_768,
                                    sha256: "626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d",
                                    repository: "Qwen/Qwen2.5-3B-Instruct-GGUF",
                                    revision: "7dabda4d13d513e3e842b20f0d435c732f172cbe")

    /// Where the app keeps them (`AppPaths`).
    public static let installed = AppPaths.applicationSupport.appendingPathComponent("Models")

    /// The pinned revision's folder in the Hugging Face cache (`hf download` puts the files there): `$HF_HUB_CACHE`,
    /// `$HF_HOME/hub`, or `~/.cache/huggingface/hub`.
    public static var huggingFaceSnapshot: URL { huggingFaceSnapshot(repository: repository, revision: revision) }

    /// A pinned revision's folder in the Hugging Face cache, for any repository.
    public static func huggingFaceSnapshot(repository: String, revision: String) -> URL {
        let environment = ProcessInfo.processInfo.environment
        let hub = environment["HF_HUB_CACHE"].map { URL(fileURLWithPath: $0) }
            ?? environment["HF_HOME"].map { URL(fileURLWithPath: $0).appendingPathComponent("hub") }
            ?? FileManager.default.homeDirectoryForCurrentUser.appendingPathComponent(".cache/huggingface/hub")
        return hub.appendingPathComponent("models--\(repository.replacingOccurrences(of: "/", with: "--"))/snapshots/\(revision)")
    }

    /// `file` in the Hugging Face cache, when it's there at the right size (its checksum is for the caller to check).
    public static func cachedCopy(of file: File) -> URL? {
        let url = huggingFaceSnapshot(repository: file.repository, revision: file.revision)
            .appendingPathComponent(file.name).resolvingSymlinksInPath()
        let size = (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? NSNumber)?.int64Value
        return size == file.bytes ? url : nil
    }

    /// The files that aren't in `folder` yet. Only verified files get their final name, so being there is enough.
    public static func missing(in folder: URL) -> [File] { missing(all, in: folder) }

    public static func missing(_ files: [File], in folder: URL) -> [File] {
        files.filter { !FileManager.default.fileExists(atPath: folder.appendingPathComponent($0.name).path) }
    }

    /// The SHA-256 of a file as lowercase hex, read in 8 MB pieces (a 555 MB file takes about half a second).
    public static func sha256(of url: URL) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        var hasher = SHA256()
        while true {
            let done = try autoreleasepool { () -> Bool in
                guard let data = try handle.read(upToCount: 8 << 20), !data.isEmpty else { return true }
                hasher.update(data: data)
                return false
            }
            if done { break }
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }
}
