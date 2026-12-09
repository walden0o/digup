import Foundation

enum ExtractError: Error, CustomStringConvertible {
    case unreadable(String)
    case tooSmall(Int, Int)
    case locked
    case empty(String)
    /// Extraction produced more temporary JPEG/WAV/PNG data than one media file or batch may use.
    case temporaryScratchQuota(Int64)
    /// Not for the index after all, once read (code that a program made, or that holds a private key).
    case leftOut(String)

    var description: String {
        switch self {
        case .unreadable(let why): "unreadable: \(why)"
        case .tooSmall(let width, let height): "small image \(width)×\(height)"
        case .locked: "password-protected"
        case .empty(let why): why
        case .temporaryScratchQuota(let limit):
            "temporary extraction files exceeded the "
                + ByteCountFormatter.string(fromByteCount: limit, countStyle: .file) + " quota"
        case .leftOut(let why): why
        }
    }
}

/// Pictures for the model: a downscaled copy of each image (`prepare`) and the camera's date. ImageIO on macOS (HEIC,
/// RAW, WebP and friends); stb_image plus optional ffmpeg/ImageMagick decoders elsewhere (Platform/).
enum ImageExtractor {
    struct Prepared: Sendable {
        let path: String
        let width: Int
        let height: Int
        let taken: String?   // EXIF DateTimeOriginal, as written by the camera
    }
}

/// Text recognition in screenshots and scan pages: local RapidOCR/PP-OCRv6 on every platform. Screenshot text can
/// also carry a semantic vector in its own OCR modality (`Indexer`); scan pages keep their picture/text-layer meaning.
enum OCR {}

/// PDF pages as text, or as pictures when they have little text (scans, slides): PDFKit on macOS, PDFium elsewhere.
enum PDFExtractor {
    struct Page: Sendable {
        let number: Int        // 1-based
        var text: String     // may be empty for scans; OCR can replace it
        let imagePath: String? // set when the page had too little text and was rendered for the vision encoder
        var ocr = false        // the text came from OCR rather than the page's usable text layer
        /// Text read in glyph order (`PageTextProblem.glyphOrder`): too garbled to show or match words against, but
        /// enough of its words survive for a meaning vector beside the page's picture.
        var garbled: String?
        /// Opportunistic vector work started as soon as the page was rendered, before OCR and extraction commit.
        var overlap: String?
    }
}

enum DocExtractor {
    /// Plain text from txt/md directly, HTML by stripping tags, rtf/docx/doc/odt through `richText` (the Cocoa text
    /// system on macOS, the files' own XML elsewhere), and spreadsheets and presentations from their XML everywhere
    /// (`OfficeText`).
    static func text(of url: URL) throws -> String {
        let ext = url.pathExtension.lowercased()
        // Legacy binary Office has no direct reader anywhere; LibreOffice is the only way in.
        if ["xls", "ppt"].contains(ext) {
            if let modern = LibreOffice.modernized(url) {
                defer { try? FileManager.default.removeItem(at: modern.deletingLastPathComponent()) }
                // A workbook whose sheet XML passes the zip readers' cap can't be read whole; the plain-text
                // conversion (first sheet only) still beats nothing.
                if let text = try? OfficeText.text(of: modern, type: modern.pathExtension.lowercased()) { return text }
                if let text = LibreOffice.text(of: url) { return text }
            }
            if LibreOffice.soffice != nil {
                // Installed but couldn't convert it: that's the file's fault, and retries won't change it.
                throw ExtractError.unreadable("legacy Office (.\(ext)) couldn't be converted")
            }
            throw ExtractError.unreadable("legacy Office (.\(ext)) needs LibreOffice installed to be read")
        }
        do {
            switch ext {
            case "docx", "doc", "odt", "rtf": return try richText(of: url, type: ext)
            case "xlsx", "pptx", "ods", "odp": return try OfficeText.text(of: url, type: ext)
            case "html", "htm": return plainText(fromHTML: try readText(url))
            default: return try readText(url)
            }
        } catch {
            // What the direct readers can't read, an installed LibreOffice often can (a damaged zip, a writer's
            // dialect of the format); without one the original error stands.
            if let text = LibreOffice.text(of: url), !text.isEmpty { return text }
            throw error
        }
    }

    static func readText(_ url: URL) throws -> String {
        var encoding = String.Encoding.utf8
        if let text = try? String(contentsOf: url, usedEncoding: &encoding) { return text }
        return try String(contentsOf: url, encoding: .isoLatin1)
    }

    /// Good enough for search: drops scripts, styles and comments, turns block ends into line breaks, strips the
    /// remaining tags, and decodes common entities.
    static func plainText(fromHTML html: String) -> String {
        var text = html
        for pattern in [#"(?is)<script\b.*?</script\s*>"#, #"(?is)<style\b.*?</style\s*>"#, #"(?s)<!--.*?-->"#,
                        #"(?is)<head\b.*?</head\s*>"#] {
            text = text.replacingOccurrences(of: pattern, with: " ", options: .regularExpression)
        }
        text = text.replacingOccurrences(of: #"(?i)<(br|/p|/div|/li|/h[1-6]|/tr|/section|/article)\b[^>]*>"#,
                                         with: "\n", options: .regularExpression)
        text = text.replacingOccurrences(of: #"<[^>]+>"#, with: " ", options: .regularExpression)
        let entities = ["&nbsp;": " ", "&amp;": "&", "&lt;": "<", "&gt;": ">", "&quot;": "\"", "&#39;": "'",
                        "&apos;": "'", "&mdash;": "—", "&ndash;": "–", "&hellip;": "…"]
        for (entity, character) in entities { text = text.replacingOccurrences(of: entity, with: character) }
        text = decodeNumericEntities(text)
        return text.replacingOccurrences(of: #"[ \t]+"#, with: " ", options: .regularExpression)
            .replacingOccurrences(of: #"\s*\n\s*"#, with: "\n", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
    }

    private static func decodeNumericEntities(_ text: String) -> String {
        guard text.contains("&#") else { return text }
        let pattern = try! NSRegularExpression(pattern: "&#(x[0-9a-fA-F]+|[0-9]+);")
        var result = ""
        var last = text.startIndex
        for match in pattern.matches(in: text, range: NSRange(text.startIndex..., in: text)) {
            guard let range = Range(match.range, in: text), let codeRange = Range(match.range(at: 1), in: text)
            else { continue }
            let code = text[codeRange]
            let value = code.hasPrefix("x") ? UInt32(code.dropFirst(), radix: 16) : UInt32(code)
            result += text[last..<range.lowerBound]
            result += value.flatMap(Unicode.Scalar.init).map { String(Character($0)) } ?? " "
            last = range.upperBound
        }
        return result + text[last...]
    }


    /// Markdown headings in document character positions. Positions let chunking and embedding agree even when
    /// one document is indexed in several steps.
    static func markdownSections(in characters: [Character]) -> [(start: Int, end: Int, title: String)] {
        var sections: [(start: Int, end: Int, title: String)] = []
        var lineStart = 0
        var fenceMarker: Character?
        var fenceLength = 0
        while lineStart < characters.count {
            var lineEnd = lineStart
            while lineEnd < characters.count, characters[lineEnd] != "\n" { lineEnd += 1 }
            let line = String(characters[lineStart..<lineEnd])
            let trimmed = line.drop(while: { $0 == " " })
            if let marker = trimmed.first, marker == "`" || marker == "~" {
                let run = trimmed.prefix(while: { $0 == marker }).count
                if run >= 3 {
                    if fenceMarker == nil {
                        fenceMarker = marker
                        fenceLength = run
                    } else if fenceMarker == marker, run >= fenceLength {
                        fenceMarker = nil
                        fenceLength = 0
                    }
                }
            }
            if fenceMarker == nil, let title = markdownTitle(in: line) {
                sections.append((lineStart, min(lineEnd + 1, characters.count), title))
            }
            lineStart = lineEnd < characters.count ? lineEnd + 1 : characters.count
        }
        return sections
    }

    /// The text of one ATX Markdown heading line (`## Heading`), nil for anything else.
    private static func markdownTitle(in line: String) -> String? {
        var scalars = Array(line.unicodeScalars)
        while scalars.last?.properties.isWhitespace == true { scalars.removeLast() }
        var hashes = 0
        while hashes < scalars.count, scalars[hashes] == "#" { hashes += 1 }
        guard hashes > 0, hashes <= 6, hashes < scalars.count, scalars[hashes].properties.isWhitespace else { return nil }
        var title = String(String.UnicodeScalarView(scalars[hashes...])).trimmingCharacters(in: .whitespaces)
        // ATX headings may close with a run of hashes after whitespace.
        var end = title.endIndex
        while end > title.startIndex, title[title.index(before: end)] == "#" { end = title.index(before: end) }
        if end < title.endIndex, title[..<end].last?.isWhitespace == true {
            var closing = title[..<end]
            while closing.last?.isWhitespace == true { closing = closing.dropLast() }
            title = String(closing)
        }
        return title.isEmpty ? nil : title
    }

    /// Splits text into sentence-aware pieces of about `tokens` estimated tokens (480 by default, inside the plan's
    /// 400–512). Chunks end at the strongest boundary available: Markdown headings and blank paragraphs first, then
    /// Chinese sentence punctuation, English sentence punctuation, commas and whitespace. About 15% of each chunk is
    /// repeated at the start of the next one, in whole sentences when the text has them.
    static func chunks(_ text: String, tokens: Int = 480, overlapTokens: Int = 72, limit: Int) -> [String] {
        chunksWithSections(text, tokens: tokens, overlapTokens: overlapTokens, limit: limit).map(\.text)
    }

    /// `chunks` with the Markdown section each piece starts in, for the embedding prompt's context title.
    static func chunksWithSections(_ text: String, tokens: Int = 480, overlapTokens: Int = 72, limit: Int)
        -> [(text: String, section: String?)] {
        let clean = text
            // Windows documents use CRLF. Boundary detection works in LF positions; the chunks already normalize
            // repeating whitespace, so the stored text doesn't need to keep the carriage returns.
            .replacingOccurrences(of: "\r\n?", with: "\n", options: .regularExpression)
            // A plain string, so Swift puts the real tab and no-break space in the class: ICU doesn't read \u{…}, and
            // an invalid pattern leaves the text as it is on macOS but empties it on Linux (found by the port).
            .replacingOccurrences(of: "[ \t\u{00A0}]+", with: " ", options: .regularExpression)
            .replacingOccurrences(of: #"\n\s*\n\s*\n+"#, with: "\n\n", options: .regularExpression)
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let characters = Array(clean)
        let count = characters.count
        guard count > 0, limit > 0 else { return [] }
        let tokenBudget = max(tokens, 1)
        let overlapBudget = min(max(overlapTokens, 0), tokenBudget / 3)
        let sections = markdownSections(in: characters)
        let headingStarts = Set(sections.map(\.start))
        let headingEnds = Set(sections.map(\.end))

        // Prefix sums of a deterministic estimate: Latin letters about four characters a token, CJK ideographs about
        // 1.5, code-like ASCII punctuation about three. It doesn't need the model's tokenizer to keep chunks bounded.
        var prefix = [Double](repeating: 0, count: count + 1)
        for index in characters.indices {
            prefix[index + 1] = prefix[index] + tokenCost(of: characters[index])
        }
        func cost(from start: Int, to end: Int) -> Double { prefix[end] - prefix[start] }

        func boundaryScore(_ cut: Int) -> Int {
            guard cut > 0, cut < count else { return 0 }
            let previous = characters[cut - 1]
            if headingStarts.contains(cut) { return 6 }   // a heading belongs with the section it opens
            if headingEnds.contains(cut) || previous == "\n"
                && ((cut > 1 && characters[cut - 2] == "\n") || characters[cut] == "\n") {
                return 5
            }
            var significant = cut - 1
            while significant > 0, "\u{201D}\u{2019}」』）)]》》".contains(characters[significant]) {
                significant -= 1
            }
            let mark = characters[significant]
            if "。！？".contains(mark) { return 4 }
            if ".?!".contains(mark) {
                // A decimal point is not the end of a sentence: overlapping from it would index the fractional
                // tail on its own ("1米" out of "2.1米") and make the shorter measurement match falsely.
                let decimal = mark == "." && significant > 0 && significant + 1 < count
                    && characters[significant - 1].isNumber && characters[significant + 1].isNumber
                return decimal ? 0 : 3
            }
            if ",，、;；：:".contains(mark) { return 2 }
            return previous.isWhitespace ? 1 : 0
        }
        func sentenceBoundary(_ cut: Int) -> Bool { boundaryScore(cut) >= 3 }
        func overlapStart(from start: Int, to end: Int) -> Int {
            var nearest: Int?
            var position = end - 1
            while position > start {
                if sentenceBoundary(position) {
                    if nearest == nil { nearest = position }
                    if cost(from: position, to: end) >= Double(overlapBudget) { return position }
                }
                position -= 1
            }
            if let nearest { return nearest }
            // Text without sentence punctuation still overlaps at a word boundary rather than losing cross-chunk
            // context entirely.
            position = end - 1
            while position > start {
                if characters[position].isWhitespace, cost(from: position, to: end) >= Double(overlapBudget) {
                    return position
                }
                position -= 1
            }
            return end
        }

        var chunks: [(text: String, section: String?)] = []
        var start = 0
        var sectionIndex = 0
        var currentSection: String?
        while start < count, chunks.count < limit {
            while sectionIndex < sections.count, sections[sectionIndex].start <= start {
                currentSection = sections[sectionIndex].title
                sectionIndex += 1
            }
            var hardEnd = start
            while hardEnd < count, cost(from: start, to: hardEnd) < Double(tokenBudget) { hardEnd += 1 }
            if hardEnd <= start { hardEnd = start + 1 }
            var end = min(hardEnd, count)
            if end < count {
                let floor = Double(tokenBudget) * 0.45
                var bestScore = 0
                var bestCut = end
                var cut = start + 1
                while cut <= end {
                    let score = boundaryScore(cut)
                    if score > 0, cost(from: start, to: cut) >= floor,
                       score > bestScore || (score == bestScore && cut > bestCut) {
                        bestScore = score
                        bestCut = cut
                    }
                    cut += 1
                }
                if bestScore > 0 {
                    end = bestCut
                } else {
                    var space = end
                    while space > start + 1, cost(from: start, to: space) > floor, !characters[space - 1].isWhitespace {
                        space -= 1
                    }
                    if space > start + 1, characters[space - 1].isWhitespace { end = space }
                }
            }
            let chunk = String(characters[start..<end]).trimmingCharacters(in: .whitespacesAndNewlines)
            if !chunk.isEmpty { chunks.append((chunk, currentSection)) }
            guard end < count else { break }
            var next = end
            if boundaryScore(end) < 6 {   // don't bleed a section back into the chunk its heading starts
                next = overlapStart(from: start, to: end)
                if next <= start || next >= end { next = end }
            }
            start = next
        }
        return chunks
    }

    /// Estimated token cost of one Character. CJK ideographs dominate Chinese text; ASCII letters dominate prose;
    /// ASCII punctuation dominates source snippets in documents.
    private static func tokenCost(of character: Character) -> Double {
        var cost = 0.0
        for scalar in character.unicodeScalars {
            if Script.ideographic(scalar.value) {
                cost += 2.0 / 3.0
            } else if scalar.value < 128, CharacterSet.alphanumerics.contains(scalar) {
                cost += 0.25
            } else if scalar.value < 128, !scalar.properties.isWhitespace {
                cost += 1.0 / 3.0
            } else if scalar.properties.isWhitespace {
                cost += 0.1
            } else {
                cost += 0.5
            }
        }
        return max(cost, 0.1)
    }
}

/// One line, at most `limit` characters: for result lists.
func excerpt(_ text: String, limit: Int = 240) -> String {
    // Only the start is shown, so only the start is cleaned up (a page or a chunk can be thousands of characters).
    let start = text.prefix(limit * 8)
    let line = String(start).replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
        .trimmingCharacters(in: .whitespaces)
    return line.count > limit || start.endIndex < text.endIndex ? String(line.prefix(limit)) + "…" : line
}
