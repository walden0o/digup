// The extractors on macOS: ImageIO, PDFKit and the Cocoa text system. Platform/Portable has the same names for
// Linux and Windows.
#if canImport(AppKit)
import AppKit
import CoreGraphics
import Foundation
import ImageIO
import PDFKit
import UniformTypeIdentifiers

extension ImageExtractor {
    /// Writes a downscaled copy for the model. ImageIO decodes straight to the thumbnail size, so a 48 MP photo never
    /// gets decoded at full resolution. HEIC, RAW, WebP and friends all work.
    /// Pictures ImageIO can't open (SVG) are drawn with AppKit (`drawn`).
    static let drawsVectorPictures = true

    /// ImageIO reads the camera RAW formats this platform supports.
    static let readsRawPictures = true

    static func prepare(_ url: URL, maxPixel: Int, minSide: Int, to folder: URL, png: Bool) throws -> Prepared {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, [kCGImageSourceShouldCache: false] as CFDictionary),
              CGImageSourceGetType(source) != nil
        else { return try drawn(url, maxPixel: maxPixel, minSide: minSide, to: folder, png: png) }
        let properties = CGImageSourceCopyPropertiesAtIndex(source, 0, nil) as? [CFString: Any] ?? [:]
        let width = properties[kCGImagePropertyPixelWidth] as? Int ?? 0
        let height = properties[kCGImagePropertyPixelHeight] as? Int ?? 0
        guard max(width, height) >= minSide else { throw ExtractError.tooSmall(width, height) }
        let options: [CFString: Any] = [
            kCGImageSourceCreateThumbnailFromImageAlways: true,
            kCGImageSourceThumbnailMaxPixelSize: maxPixel,
            kCGImageSourceCreateThumbnailWithTransform: true,
            kCGImageSourceShouldCacheImmediately: true,
        ]
        guard let thumbnail = CGImageSourceCreateThumbnailAtIndex(source, 0, options as CFDictionary)
        else { throw ExtractError.unreadable("can't decode image") }
        let out = folder.appendingPathComponent(UUID().uuidString + (png ? ".png" : ".jpg"))
        try write(thumbnail, to: out, png: png)
        let exif = properties[kCGImagePropertyExifDictionary] as? [CFString: Any]
        return Prepared(path: out.path, width: width, height: height,
                        taken: exif?[kCGImagePropertyExifDateTimeOriginal] as? String)
    }

    /// A picture ImageIO can't read, like an SVG: AppKit draws it, straight at the size the model needs (a vector
    /// picture has no pixels of its own: its size in points stands for them). Transparent parts come out white, as
    /// they look on a page.
    private static func drawn(_ url: URL, maxPixel: Int, minSide: Int, to folder: URL, png: Bool) throws -> Prepared {
        guard let image = NSImage(contentsOf: url), image.size.width > 0, image.size.height > 0
        else { throw ExtractError.unreadable("can't read this picture") }
        let (width, height) = (Int(image.size.width.rounded()), Int(image.size.height.rounded()))
        guard max(width, height) >= minSide else { throw ExtractError.tooSmall(width, height) }
        let scale = CGFloat(maxPixel) / max(image.size.width, image.size.height)
        let side = (max(1, Int((image.size.width * scale).rounded())), max(1, Int((image.size.height * scale).rounded())))
        guard let context = CGContext(data: nil, width: side.0, height: side.1, bitsPerComponent: 8, bytesPerRow: 0,
                                      space: CGColorSpaceCreateDeviceRGB(),
                                      bitmapInfo: CGImageAlphaInfo.premultipliedLast.rawValue)
        else { throw ExtractError.unreadable("can't draw this picture") }
        context.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        context.fill(CGRect(x: 0, y: 0, width: side.0, height: side.1))
        NSGraphicsContext.saveGraphicsState()
        NSGraphicsContext.current = NSGraphicsContext(cgContext: context, flipped: false)
        image.draw(in: NSRect(x: 0, y: 0, width: side.0, height: side.1))
        NSGraphicsContext.restoreGraphicsState()
        guard let bitmap = context.makeImage() else { throw ExtractError.unreadable("can't draw this picture") }
        let out = folder.appendingPathComponent(UUID().uuidString + (png ? ".png" : ".jpg"))
        try write(bitmap, to: out, png: png)
        return Prepared(path: out.path, width: width, height: height, taken: nil)
    }

    static func fullImage(_ url: URL) -> CGImage? {
        guard let source = CGImageSourceCreateWithURL(url as CFURL, nil) else { return nil }
        return CGImageSourceCreateImageAtIndex(source, 0, nil)
    }

    static func write(_ image: CGImage, to url: URL, png: Bool) throws {
        let type = (png ? UTType.png : UTType.jpeg).identifier as CFString
        guard let destination = CGImageDestinationCreateWithURL(url as CFURL, type, 1, nil)
        else { throw ExtractError.unreadable("can't write \(url.lastPathComponent)") }
        let properties = png ? nil : [kCGImageDestinationLossyCompressionQuality: 0.9] as CFDictionary
        CGImageDestinationAddImage(destination, image, properties)
        guard CGImageDestinationFinalize(destination) else { throw ExtractError.unreadable("can't encode image") }
    }
}

extension PDFExtractor {
    /// Reads the pages in `range(pageCount)` (0-based). Pages with real text become text; scans and slides are
    /// rendered. Text layers PDFKit reads in glyph order are replaced by the rendered page (Bengali, which OCR can't read). On the multilingual
    /// eval (2026-10-08), a glyph-order page as picture + garbled-text vector beat the picture alone: R@1 0.75 vs 0.73,
    /// MRR 0.84 vs 0.81 (an English query for a Bengali page found it only through the text vector).
    static func pages(of url: URL, range: (Int) -> Range<Int>, minText: Int, renderPixels: Int, to folder: URL,
                      speculate: ((String) throws -> String?)? = nil)
        throws -> (pages: [Page], total: Int, title: String?) {
        guard let document = PDFDocument(url: url) else { throw ExtractError.unreadable("can't open PDF") }
        if document.isLocked { throw ExtractError.locked }
        var pages: [Page] = []
        for index in range(document.pageCount).clamped(to: 0..<document.pageCount) {
            guard let page = document.page(at: index) else { continue }
            var text = (page.string ?? "").trimmingCharacters(in: .whitespacesAndNewlines)
            var garbled: String?
            switch PageTextProblem.check(text) {
            case .lostLetters:
                // RapidOCR's PP-OCRv6 small model does not repair Arabic ligature loss; the text layer stays as it is.
                if text.count >= minText {
                    pages.append(Page(number: index + 1, text: text, imagePath: nil))
                    continue
                }
            case .glyphOrder:
                (text, garbled) = ("", text)
            case nil:
                if text.count >= minText {
                    pages.append(Page(number: index + 1, text: text, imagePath: nil))
                    continue
                }
            }
            guard let image = IndexProfiler.measure("extract.pdf.render", { render(page, pixels: renderPixels) })
            else { continue }
            let out = folder.appendingPathComponent(UUID().uuidString + ".png")
            try IndexProfiler.measure("extract.pdf.write") { try ImageExtractor.write(image, to: out, png: true) }
            // A scan, or a page that's mostly a picture: its words come from OCR after every page is rendered, for
            // keyword search only (an invoice number on a scan, as on a screenshot), and its meaning stays the picture's
            // vector. Not for a text layer that came out in glyph order (Bengali), which OCR can't read either.
            pages.append(Page(number: index + 1, text: text, imagePath: out.path, garbled: garbled,
                              overlap: try speculate?(out.path)))
        }
        if OCR.isAvailable {
            let targets = pages.indices.filter { pages[$0].imagePath != nil && pages[$0].garbled == nil }
            let reads = IndexProfiler.measure("extract.pdf.ocr") {
                OCR.texts(ofImagesAt: targets.map { URL(fileURLWithPath: pages[$0].imagePath!) })
            }
            for (target, read) in zip(targets, reads) where read.count > pages[target].text.count {
                pages[target].text = read
                pages[target].ocr = true
            }
        }
        let title = title(of: url)
        return (pages, document.pageCount, title)
    }

    /// Reads only the PDF's `/Title` entry. `PDFDocument.documentAttributes` converts every `/Info` entry into an
    /// NSDictionary; PDFKit can raise an uncaught NSException during that enumeration for some PDFs, which terminates
    /// the indexing helper instead of letting the file be marked failed. A typed CoreGraphics lookup avoids converting
    /// unrelated metadata and keeps that one file from stopping the queue.
    private static func title(of url: URL) -> String? {
        guard let metadataDocument = CGPDFDocument(url as CFURL), let info = metadataDocument.info else { return nil }
        var pdfTitle: CGPDFStringRef?
        guard CGPDFDictionaryGetString(info, "Title", &pdfTitle), let pdfTitle,
              let title = CGPDFStringCopyTextString(pdfTitle) else { return nil }
        return title as String
    }

    /// Page `number` (from 1) as a JPEG for a preview, fitted into a square of `pixels`.
    static func renderPage(_ number: Int, of url: URL, pixels: Int, to out: URL, png: Bool = false) throws {
        guard let document = PDFDocument(url: url) else { throw ExtractError.unreadable("can't open PDF") }
        if document.isLocked { throw ExtractError.locked }
        guard let page = document.page(at: number - 1), let image = render(page, pixels: pixels)
        else { throw ExtractError.unreadable("no page \(number)") }
        try ImageExtractor.write(image, to: out, png: png)
    }

    /// The page as a picture, fitted into a square of `pixels`.
    static func render(_ page: PDFPage, pixels: Int) -> CGImage? {
        let side = CGFloat(pixels)
        return page.thumbnail(of: NSSize(width: side, height: side), for: .mediaBox)
            .cgImage(forProposedRect: nil, context: nil, hints: nil)
    }
}

extension DocExtractor {
    /// rtf/docx/doc/odt through the Cocoa text system. (Cocoa's HTML import runs WebKit and must be on the main thread;
    /// the app indexes on a background queue, so HTML is stripped by hand in `plainText`.)
    static func richText(of url: URL, type ext: String) throws -> String {
        let type: NSAttributedString.DocumentType
        switch ext {
        case "docx": type = .officeOpenXML
        case "doc": type = .docFormat
        case "odt": type = .openDocument
        default: type = .rtf
        }
        return try NSAttributedString(url: url, options: [.documentType: type], documentAttributes: nil).string
    }
}
#endif
