// RapidOCR for screenshots and scanned PDF pages, shared by macOS, Linux and Windows: the small PP-OCRv6 model runs
// in the `digup-ocr` helper (ocr-helper/, a Rust/simd-paddle-ocr-rs program). Everything is local; no image leaves the
// machine. The helper and its models are normally beside `digup` in `ocr/`; development builds are found by walking
// from the built `digup` back to the repository. `DIGUP_OCR` may name the helper or its folder, `DIGUP_OCR_MODELS`
// the model folder.
import Foundation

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
        guard let installation else { return "" }
        let arguments = ["--models-dir", installation.models, "--threads", "2", url.path]
        guard let text = try? output(installation.executable, arguments) else { return "" }
        return text.replacingOccurrences(of: "\r\n", with: "\n").replacingOccurrences(of: "\r", with: "\n")
            .trimmingCharacters(in: .whitespacesAndNewlines)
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
        ["small_det.onnx", "small_rec.onnx", "rec_keys.txt"].allSatisfy {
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
}
