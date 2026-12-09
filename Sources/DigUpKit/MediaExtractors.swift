import Foundation

private final class ResultBox<T>: @unchecked Sendable {
    var result: Result<T, Error>?
}

/// Runs async AVFoundation work from the synchronous indexer (one thread on purpose: simple and easy to reason about).
func runBlocking<T: Sendable>(_ operation: @escaping @Sendable () async throws -> T) throws -> T {
    let box = ResultBox<T>()
    let done = DispatchSemaphore(value: 0)
    Task.detached {
        do { box.result = .success(try await operation()) } catch { box.result = .failure(error) }
        done.signal()
    }
    done.wait()
    return try box.result!.get()
}

/// A stretch of audio written to a temporary WAV for the model, or a video frame written to a JPEG.
struct MediaPiece: Sendable {
    let path: String
    let start: Double
    var end: Double
}

/// Bounds temporary extraction files one decode or batch may hold. Video frames and that video's soundtrack share
/// one quota, so a long file cannot fill a small temporary volume before anyone notices. The tracker counts growth of
/// files ffmpeg is still writing; deleting a duplicate frame gives its bytes back.
final class ScratchQuota: @unchecked Sendable {
    // About 31 hours of non-silent audio at the model's 30 s/25 s window/hop: high enough not to reject ordinary
    // films, podcasts or audiobooks, while still bounding a corrupt or extreme decode.
    static let defaultMediaLimitBytes: Int64 = 4 << 30
    // Rendered pages are at most 1400 px long-side and a PDF step is at most 50 pages. Even noisy full-color pages
    // stay far below this, so the cap only stops pathological renders or codec/write bugs.
    static let defaultImageBatchLimitBytes: Int64 = 1 << 30

    let limitBytes: Int64
    private let lock = NSLock()
    private var sizes: [String: Int64] = [:]
    private var totalBytes: Int64 = 0

    init(limitBytes: Int64) {
        self.limitBytes = limitBytes
    }

    func observe(_ file: URL) throws {
        let size = (try? FileManager.default.attributesOfItem(atPath: file.path)[.size] as? Int64) ?? 0
        lock.lock()
        let old = sizes[file.path] ?? 0
        sizes[file.path] = size
        totalBytes += size - old
        let total = totalBytes
        lock.unlock()
        if total > limitBytes { throw ExtractError.temporaryScratchQuota(limitBytes) }
    }

    func scan(_ folder: URL) throws {
        for name in (try? FileManager.default.contentsOfDirectory(atPath: folder.path)) ?? [] {
            try observe(folder.appendingPathComponent(name))
        }
    }

    func remove(_ file: URL) {
        lock.lock()
        let size = sizes.removeValue(forKey: file.path)
            ?? ((try? FileManager.default.attributesOfItem(atPath: file.path)[.size] as? Int64) ?? 0)
        totalBytes = max(0, totalBytes - size)
        lock.unlock()
    }
}

/// Media extraction for the synchronous indexer. AVFoundation is async on macOS; ffmpeg is already synchronous on
/// Linux/Windows, so don't block a Swift concurrency thread there just to wait for work that never needed to be async.
func audioWindows(of url: URL, window: Double, hop: Double, to folder: URL,
                  quota: ScratchQuota? = nil) throws -> (pieces: [MediaPiece], duration: Double) {
    #if canImport(AVFoundation)
    return try runBlocking {
        try await AudioExtractor.windows(of: url, window: window, hop: hop, to: folder, quota: quota)
    }
    #else
    return try AudioExtractor.windowsSync(of: url, window: window, hop: hop, to: folder, quota: quota)
    #endif
}

func videoKeyframes(of url: URL, every interval: Double, maxPixel: Int, to folder: URL,
                    quota: ScratchQuota? = nil) throws -> (frames: [MediaPiece], duration: Double, hasAudio: Bool) {
    #if canImport(AVFoundation)
    return try runBlocking {
        try await VideoExtractor.keyframes(of: url, every: interval, maxPixel: maxPixel, to: folder, quota: quota)
    }
    #else
    return try VideoExtractor.keyframesSync(of: url, every: interval, maxPixel: maxPixel, to: folder, quota: quota)
    #endif
}

func videoFrame(at seconds: Double, of url: URL, pixels: Int, to out: URL) throws {
    #if canImport(AVFoundation)
    try runBlocking { try await VideoExtractor.frame(at: seconds, of: url, pixels: pixels, to: out) }
    #else
    try VideoExtractor.frameSync(at: seconds, of: url, pixels: pixels, to: out)
    #endif
}

/// Audio for the model: 30 s windows of 16 kHz mono (`windows`: AVFoundation on macOS, ffmpeg elsewhere), written as WAV.
enum AudioExtractor {
    static let sampleRate = 16_000.0

    static func rms(_ samples: ArraySlice<Int16>) -> Double {
        guard !samples.isEmpty else { return 0 }
        var sum = 0.0
        for sample in samples { let value = Double(sample) / 32768; sum += value * value }
        return (sum / Double(samples.count)).squareRoot()
    }

    static func writeWAV(_ samples: ArraySlice<Int16>, to url: URL) throws {
        var data = Data(capacity: 44 + samples.count * 2)
        func append(_ text: String) { data.append(contentsOf: Array(text.utf8)) }
        func append32(_ value: UInt32) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
        func append16(_ value: UInt16) { withUnsafeBytes(of: value.littleEndian) { data.append(contentsOf: $0) } }
        let rate = UInt32(sampleRate)
        append("RIFF"); append32(UInt32(36 + samples.count * 2)); append("WAVE")
        append("fmt "); append32(16); append16(1); append16(1); append32(rate); append32(rate * 2); append16(2); append16(16)
        append("data"); append32(UInt32(samples.count * 2))
        samples.withUnsafeBytes { data.append(contentsOf: $0) }   // Int16 is little-endian on Apple silicon
        try data.write(to: url)
    }
}

/// Video for the model: a keyframe per shot (`keyframes`: AVFoundation on macOS, ffmpeg elsewhere); the soundtrack goes
/// through `AudioExtractor`.
enum VideoExtractor {}

/// Durations from the files themselves (`duration`), for when the file system's metadata hasn't got them.
enum MediaInfo {}
