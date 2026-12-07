import Foundation
import Testing
@testable import DigUpKit
#if canImport(ImageIO)
import CoreGraphics
import ImageIO
#endif

/// Pictures in the formats stb doesn't read, and a JPEG (Pictures/, from scripts/testbed/make_test_pictures.swift): a
/// 400×240 pattern of four colored quadrants (red, green above blue, yellow) with a DateTimeOriginal, stored turned
/// (orientation 6) except the AVIF. ImageIO reads them on macOS, stb or ffmpeg elsewhere: each must hand the model the
/// picture as it's shown, and the date.
@Suite struct ImageTests {
    static let pictures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Pictures")
    let folder: URL = {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpTests-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()

    @Test(arguments: ["pattern-o6.jpg", "pattern-o6.heic", "pattern-o6.webp", "pattern-o6.tiff", "pattern.avif"])
    func preparedAsShown(_ name: String) throws {
        let prepared = try ImageExtractor.prepare(Self.pictures.appendingPathComponent(name), maxPixel: 1024,
                                                  minSide: 256, to: folder, png: true)
        #expect(Set([prepared.width, prepared.height]) == [400, 240])
        #expect(prepared.taken == "2024:05:17 10:30:00")
        let shown = try Self.decode(prepared.path)
        if name.contains("-o6") {   // turned 90° clockwise: blue and red on top, yellow and green below
            #expect(shown.width == 240 && shown.height == 400)
            #expect(shown.quadrants == ["B", "R", "Y", "G"])
        } else {
            #expect(shown.width == 400 && shown.height == 240)
            #expect(shown.quadrants == ["R", "G", "B", "Y"])
        }
    }

    /// The shared local OCR helper, wherever it is installed: this exact text is a keyword-searchable OCR result.
    /// Source checkouts without scripts/build-ocr-helper.sh + scripts/fetch-ocr-models.sh simply skip it.
    @Test func rapidOCRReadsASample() throws {
        guard OCR.isAvailable else {
            #expect(ProcessInfo.processInfo.environment["CI"] == nil)   // CI builds the helper: it must be found there
            return
        }
        let text = OCR.text(ofImageAt: Self.pictures.appendingPathComponent("ocr-sample.png"))
        #expect(text.localizedCaseInsensitiveContains("QXTEST87231"))
        #expect(text.localizedCaseInsensitiveContains("Payment due Friday"))
    }

    @Test func rapidOCRReadsABatchInOrder() throws {
        guard OCR.isAvailable else {
            #expect(ProcessInfo.processInfo.environment["CI"] == nil)
            return
        }
        let sample = Self.pictures.appendingPathComponent("ocr-sample.png")
        let texts = OCR.texts(ofImagesAt: [sample, sample, sample])
        #expect(texts.count == 3)
        #expect(texts.allSatisfy {
            $0.localizedCaseInsensitiveContains("QXTEST87231") && $0.localizedCaseInsensitiveContains("Payment due Friday")
        })
    }


    @Test func screenshotOCRGetsSemanticVectorInItsOwnModality() throws {
        guard OCR.isAvailable else {
            #expect(ProcessInfo.processInfo.environment["CI"] == nil)
            return
        }
        let shots = folder.appendingPathComponent("shots")
        try FileManager.default.createDirectory(at: shots, withIntermediateDirectories: true)
        let shot = shots.appendingPathComponent("Screenshot 2026-01-01 at 1.00.00.png")
        try FileManager.default.copyItem(at: Self.pictures.appendingPathComponent("ocr-sample.png"), to: shot)
        let store = try IndexStore(directory: folder.appendingPathComponent("index"))
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        _ = try indexer.sync([shots])
        #expect(try indexer.run()["done"] == 1)

        var rows: [(kind: String, modality: String, vector: Bool)] = []
        try store.db.query("SELECT kind, modality, vec IS NOT NULL FROM segments WHERE kind != 'name' ORDER BY id") {
            rows.append(($0.text(0) ?? "", $0.text(1) ?? "", $0.int(2) != 0))
        }
        #expect(rows.count == 2)
        #expect(rows.contains { $0.kind == "image" && $0.modality == "image" && $0.vector })
        #expect(rows.contains { $0.kind == "ocr" && $0.modality == "ocr" && $0.vector })
        #expect(embedder.embeddedTexts.count == 1)
        #expect(embedder.embeddedTexts[0].hasPrefix("title: Screenshot 2026-01-01 at 1.00.00 | text:"))

        let searcher = try Searcher(store: store)
        let query = FakeEmbedder.vector(for: embedder.embeddedTexts[0])
        let hits = try searcher.search("invoice error", queryVector: query, limit: 1)
        #expect(hits.first?.path == FolderSelection.realPath(shot.path))
        #expect(hits.first?.segment == .ocr)   // late fusion: the better calibrated OCR vector represents the screenshot
    }


    @Test func reindexedScreenshotKeepsOldOCRWhenRecognitionReturnsEmpty() throws {
        guard OCR.isAvailable else {
            #expect(ProcessInfo.processInfo.environment["CI"] == nil)
            return
        }
        let shots = folder.appendingPathComponent("blank-shots")
        try FileManager.default.createDirectory(at: shots, withIntermediateDirectories: true)
        let shot = shots.appendingPathComponent("Screenshot 2026-01-02 at 1.00.00.png")
        try FileManager.default.copyItem(at: Self.pictures.appendingPathComponent("blank-300.png"), to: shot)
        let store = try IndexStore(directory: folder.appendingPathComponent("blank-index"))
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        _ = try indexer.sync([shots])
        #expect(try indexer.run()["done"] == 1)
        #expect(embedder.embeddedTexts.isEmpty)   // the blank screenshot genuinely has no new OCR text

        var id: Int64 = 0
        try store.db.query("SELECT id FROM files WHERE path = ?", [.text(FolderSelection.realPath(shot.path))]) {
            id = $0.int(0)
        }
        let preserved = "发票号码 QXTEST87231，付款期限是星期五。"
        try store.addSegment(file: id, kind: .ocr, modality: .none, excerpt: "发票…", text: preserved)
        try store.requeueWhenRead(id)   // as schema 11 does: the old row stays until this run commits
        #expect(try indexer.run()["done"] == 1)

        #expect(try store.indexedOCRText(of: id) == preserved)
        var ocrRows = 0
        try store.db.query("""
            SELECT COUNT(*) FROM segments WHERE file = ? AND kind = 'ocr' AND modality = 'ocr' AND vec IS NOT NULL
            """, [.int(id)]) { ocrRows = Int($0.int(0)) }
        #expect(ocrRows == 1)
        #expect(embedder.embeddedTexts.count == 1)
        #expect(embedder.embeddedTexts[0].contains(preserved))
    }

    @Test(arguments: ["pattern-o6.jpg", "pattern-o6.heic", "pattern-o6.webp"])
    func smallPicturesAreSkipped(_ name: String) {
        #expect(throws: ExtractError.self) {
            try ImageExtractor.prepare(Self.pictures.appendingPathComponent(name), maxPixel: 1024, minSide: 401,
                                       to: folder, png: true)
        }
    }

    #if !canImport(ImageIO)
    @Test func malformedHeifExtentsAreIgnored() throws {
        func bigEndian(_ value: UInt64, width: Int) -> [UInt8] {
            (0..<width).reversed().map { UInt8(truncatingIfNeeded: value >> ($0 * 8)) }
        }
        func box(_ type: String, _ body: [UInt8]) -> [UInt8] {
            bigEndian(UInt64(body.count + 8), width: 4) + Array(type.utf8) + body
        }
        let infe = box("infe", [2, 0, 0, 0] + bigEndian(1, width: 2) + [0, 0] + Array("Exif".utf8) + [0])
        let iinf = box("iinf", [0, 0, 0, 0] + bigEndian(1, width: 2) + infe)
        let ftyp = box("ftyp", Array("heic".utf8) + [0, 0, 0, 0])

        let extents: [(UInt64, UInt64, UInt64)] = [(UInt64(Int.max), 1, 4), (12, 0, UInt64(Int.max))]
        for (base, offset, length) in extents {
            let iloc = box("iloc", [0, 0, 0, 0, 0x88, 0x80] + bigEndian(1, width: 2)
                + bigEndian(1, width: 2) + [0, 0] + bigEndian(base, width: 8)
                + bigEndian(1, width: 2) + bigEndian(offset, width: 8) + bigEndian(length, width: 8))
            let file = folder.appendingPathComponent("bad-extent-\(base).heic")
            try Data(ftyp + box("meta", [0, 0, 0, 0] + iinf + iloc)).write(to: file)
            #expect(EXIF.read(file)?.orientation == nil)
        }
    }
    #endif

    #if !canImport(ImageIO)
    @Test func vectorPicturesAreDrawnByFFmpegWhenAvailable() throws {
        guard ImageExtractor.drawsVectorPictures else { return }   // ffmpeg here lacks librsvg; indexing reports it
        let chart = folder.appendingPathComponent("chart-portable.svg")
        try ##"<svg xmlns="http://www.w3.org/2000/svg" width="800" height="400"><rect width="400" height="400" fill="#f00"/><rect x="400" width="400" height="400" fill="#00f"/></svg>"##
            .write(to: chart, atomically: true, encoding: .utf8)
        let prepared = try ImageExtractor.prepare(chart, maxPixel: 1024, minSide: 256, to: folder, png: true)
        #expect(prepared.width == 800 && prepared.height == 400)
        let shown = try Self.decode(prepared.path)
        #expect(shown.width == 1024 && shown.height == 512)
        #expect(shown.quadrants == ["R", "B", "R", "B"])
    }

    @Test func svgIsClassifiedAsAnImage() {
        let file = folder.appendingPathComponent("chart.svg")
        #expect(Rules.classify(file, values: nil, options: IndexOptions()) == .index(.image))
    }
    #endif

    #if canImport(AppKit)
    @Test func vectorPicturesAreDrawn() throws {
        // An SVG, which ImageIO doesn't open: red on the left, blue on the right, 800×400 points.
        let chart = folder.appendingPathComponent("chart.svg")
        try ##"<svg xmlns="http://www.w3.org/2000/svg" width="800" height="400"><rect width="400" height="400" fill="#f00"/><rect x="400" width="400" height="400" fill="#00f"/></svg>"##
            .write(to: chart, atomically: true, encoding: .utf8)
        let prepared = try ImageExtractor.prepare(chart, maxPixel: 1024, minSide: 256, to: folder, png: true)
        #expect(prepared.width == 800 && prepared.height == 400)
        let shown = try Self.decode(prepared.path)
        #expect(shown.width == 1024 && shown.height == 512)
        #expect(shown.quadrants == ["R", "B", "R", "B"])
        // An icon is still too small to say much.
        let icon = folder.appendingPathComponent("icon.svg")
        try ##"<svg xmlns="http://www.w3.org/2000/svg" width="24" height="24"><rect width="24" height="24" fill="#0f0"/></svg>"##
            .write(to: icon, atomically: true, encoding: .utf8)
        do {
            _ = try ImageExtractor.prepare(icon, maxPixel: 1024, minSide: 256, to: folder, png: true)
            Issue.record("a 24-point icon was read")
        } catch {
            #expect("\(error)" == "small image 24×24")
        }
    }
    #endif

    /// A picture's size and the color in the middle of each quadrant (top left, top right, bottom left, bottom right),
    /// as R, G, B or Y.
    static func decode(_ path: String) throws -> (width: Int, height: Int, quadrants: [String]) {
        let (width, height, rgb) = try pixels(path)
        let quadrants = [(1, 1), (3, 1), (1, 3), (3, 3)].map { (qx, qy) -> String in
            let i = ((qy * height / 4) * width + qx * width / 4) * 3
            let high = (rgb[i] > 128, rgb[i + 1] > 128, rgb[i + 2] > 128)
            switch high {
            case (true, false, false): return "R"
            case (false, true, false): return "G"
            case (false, false, true): return "B"
            case (true, true, false): return "Y"
            default: return "(\(rgb[i]),\(rgb[i + 1]),\(rgb[i + 2]))"
            }
        }
        return (width, height, quadrants)
    }

    /// Packed 8-bit RGB, decoded by the system's own reader.
    static func pixels(_ path: String) throws -> (Int, Int, [UInt8]) {
        #if canImport(ImageIO)
        guard let source = CGImageSourceCreateWithURL(URL(fileURLWithPath: path) as CFURL, nil),
              let image = CGImageSourceCreateImageAtIndex(source, 0, nil) else { throw ExtractError.unreadable(path) }
        let (width, height) = (image.width, image.height)
        var rgba = [UInt8](repeating: 0, count: width * height * 4)
        guard let context = CGContext(data: &rgba, width: width, height: height, bitsPerComponent: 8,
                                      bytesPerRow: width * 4, space: CGColorSpace(name: CGColorSpace.sRGB)!,
                                      bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue)
        else { throw ExtractError.unreadable(path) }
        context.draw(image, in: CGRect(x: 0, y: 0, width: width, height: height))
        var rgb = [UInt8]()
        rgb.reserveCapacity(width * height * 3)
        for i in stride(from: 0, to: rgba.count, by: 4) { rgb += rgba[i..<(i + 3)] }
        return (width, height, rgb)
        #else
        guard let image = RGBImage.load(path) else { throw ExtractError.unreadable(path) }
        return (image.width, image.height, image.pixels)
        #endif
    }
}
