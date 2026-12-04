import Foundation

/// LibreOffice as the fallback reader for the Office files nothing here reads: legacy binary .doc/.xls/.ppt,
/// and any office file the direct readers fail on. Only used when a `soffice` is installed — its absence is not
/// an error, the file stays unread as before.
enum LibreOffice {
    static let convertible: Set<String> = ["doc", "docx", "odt", "rtf", "xls", "xlsx", "ods", "ppt", "pptx", "odp"]

    /// soffice's path, or nil when LibreOffice isn't installed. Common install locations first so no PATH scan is
    /// needed on most machines; PATH itself isn't searched because indexing runs with a minimal environment.
    static var soffice: String? {
        let candidates: [String]
        #if os(macOS)
        candidates = ["/Applications/LibreOffice.app/Contents/MacOS/soffice"]
        #elseif os(Windows)
        candidates = [
            "C:\\Program Files\\LibreOffice\\program\\soffice.exe",
            "C:\\Program Files (x86)\\LibreOffice\\program\\soffice.exe",
        ]
        #else
        candidates = ["/usr/bin/soffice", "/usr/local/bin/soffice", "/snap/bin/libreoffice", "/usr/bin/libreoffice"]
        #endif
        return candidates.first { FileManager.default.isExecutableFile(atPath: $0) }
    }

    /// The file's text as LibreOffice writes it (`--convert-to txt`), nil without a soffice or when the conversion
    /// fails — the caller then reports the original error. Conversion writes next to a private temp dir, never beside
    /// the original.
    static func text(of url: URL) -> String? {
        guard convertible.contains(url.pathExtension.lowercased()), let soffice else { return nil }
        let out = FileManager.default.temporaryDirectory.appendingPathComponent("digup-soffice-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: out) }
        guard let _ = try? FileManager.default.createDirectory(at: out, withIntermediateDirectories: true) else {
            return nil
        }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: soffice)
        process.arguments = ["--headless", "--norestore", "--convert-to", "txt:Text", "--outdir", out.path, url.path]
        let pipe = Pipe()
        process.standardOutput = pipe
        process.standardError = pipe
        do {
            try process.run()
        } catch {
            return nil
        }
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { return nil }
        // The output keeps the original's base name with a .txt extension; whatever single file appeared is it.
        guard let produced = try? FileManager.default.contentsOfDirectory(atPath: out.path),
              let name = produced.first(where: { $0.hasSuffix(".txt") }) ?? produced.first else { return nil }
        var encoding = String.Encoding.utf8
        return try? String(contentsOf: out.appendingPathComponent(name), usedEncoding: &encoding)
    }
}
