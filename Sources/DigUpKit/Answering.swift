import Foundation

/// A passage handed to the answer model, numbered as the answer cites it ("[1]").
public struct AnswerSource: Sendable, Equatable {
    public let number: Int
    public let path: String
    public let kind: FileKind
    public let segment: SegmentKind
    public let segmentID: Int64
    public let loc: Double?
    public let locEnd: Double?
    public let text: String

    public init(number: Int, path: String, kind: FileKind, segment: SegmentKind, segmentID: Int64, loc: Double?,
                locEnd: Double?, text: String) {
        self.number = number
        self.path = path
        self.kind = kind
        self.segment = segment
        self.segmentID = segmentID
        self.loc = loc
        self.locEnd = locEnd
        self.text = text
    }

    /// "report.pdf, p. 3": how the prompt and the answer's source list name it.
    public var title: String {
        let name = (path as NSString).lastPathComponent
        switch segment {
        case .page, .pageImage: return loc.map { "\(name), p. \(Int($0))" } ?? name
        case .lines: return loc.map { "\(name), lines \(Int($0))-\(Int(locEnd ?? $0))" } ?? name
        default: return name
        }
    }
}

/// One message of a chat, as the answer model's chat template takes it.
public struct ChatMessage: Sendable, Equatable, Codable {
    public let role: String
    public let content: String

    public init(role: String, content: String) {
        self.role = role
        self.content = content
    }
}

/// Retrieval-augmented answers (gemma-genie's Q&A layer): the hybrid search's best passages go to a small chat model
/// with numbers, and it answers from them alone, citing them by number. Everything here is model-free: what to send
/// and how to read what comes back.
public enum Answering {
    /// At most this many passages, this many characters each and in all. Qwen2.5-3B reads ~1.5 characters of
    /// Chinese or ~4 of English per token: the total keeps the prompt well inside an 8k context with room to answer.
    public static let maxSources = 6
    public static let maxCharacters = 1500
    public static let totalCharacters = 6000

    /// The passages for a question, from search hits in their order: each hit's segment text (`text`, usually
    /// `Searcher.passage(ofSegment:)`, a screenshot's OCR text for its image), else its excerpt. Hits with no text (a photo, a
    /// sound) are skipped, as is a passage already taken.
    public static func sources(from hits: [SearchHit], text: (Int64) -> String?, maxSources: Int = maxSources,
                               maxCharacters: Int = maxCharacters, totalCharacters: Int = totalCharacters) -> [AnswerSource] {
        var sources: [AnswerSource] = []
        var used = 0
        var seen = Set<String>()
        for hit in hits where sources.count < maxSources && used < totalCharacters {
            guard hit.segment != .name, hit.segment != .audio, hit.segment != .frame else { continue }
            let raw = (text(hit.segmentID) ?? hit.excerpt ?? "")
                .replacingOccurrences(of: "\r\n", with: "\n")
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !raw.isEmpty else { continue }
            let room = min(maxCharacters, totalCharacters - used)
            let passage = foldingRadicals(window(of: raw, room: room, around: hit.excerpt))
            guard seen.insert(passage).inserted else { continue }
            used += passage.count
            sources.append(AnswerSource(number: sources.count + 1, path: hit.path, kind: hit.kind, segment: hit.segment,
                                        segmentID: hit.segmentID, loc: hit.loc, locEnd: hit.locEnd, text: passage))
        }
        return sources
    }

    /// PDFs often spell CJK with Kangxi radicals ("⽤" for "用"), which throws a model off: those become the
    /// ideographs, and nothing else changes ("10⁶" stays).
    static func foldingRadicals(_ text: String) -> String {
        guard text.unicodeScalars.contains(where: { (0x2F00...0x2FD5).contains($0.value) }) else { return text }
        var out = String.UnicodeScalarView()
        for scalar in text.unicodeScalars {
            if (0x2F00...0x2FD5).contains(scalar.value) {
                out.append(contentsOf: String(scalar).precomposedStringWithCompatibilityMapping.unicodeScalars)
            } else {
                out.append(scalar)
            }
        }
        return String(out)
    }

    /// `text`, or `room` characters of it: around where the excerpt's first matched word («word») is, so a long
    /// screenshot's OCR text keeps what the search found in it, else from the start. The words after the match in
    /// the excerpt find it first ("total due", not the "total" of an earlier "subtotal").
    static func window(of text: String, room: Int, around excerpt: String?) -> String {
        guard text.count > room else { return text }
        var start = text.startIndex
        if let excerpt, let open = excerpt.firstIndex(of: "«"), let close = excerpt[open...].firstIndex(of: "»"),
           case let word = String(excerpt[excerpt.index(after: open)..<close]), !word.isEmpty {
            let context = String(excerpt[excerpt.index(after: open)...].filter { $0 != "«" && $0 != "»" }
                .prefix { $0 != "…" }.prefix(24))
            let options: String.CompareOptions = [.caseInsensitive, .diacriticInsensitive]
            // The excerpt folds line breaks into spaces: any run of white space in the text matches one.
            let pattern = context.split(whereSeparator: \.isWhitespace)
                .map { NSRegularExpression.escapedPattern(for: String($0)) }.joined(separator: "\\s+")
            let wordMatches = SearchText.matches(of: word, in: text)
            // The context pattern is a plain substring search: with a short excerpt it can be just "total", which
            // is also inside an earlier "subtotal". Try it only where the marked word really starts; the wider
            // fallbacks below keep normalized and line-broken excerpts working.
            let contextual = wordMatches.first { candidate in
                text.range(of: pattern, options: [.regularExpression, .caseInsensitive],
                           range: candidate.lowerBound..<text.endIndex)?.lowerBound == candidate.lowerBound
            }
            if let found = contextual
                ?? text.range(of: pattern, options: [.regularExpression, .caseInsensitive])
                ?? text.range(of: word, options: options)
                ?? wordMatches.first {
                start = text.index(found.lowerBound, offsetBy: -room / 4, limitedBy: text.startIndex) ?? text.startIndex
            }
        }
        if text.distance(from: start, to: text.endIndex) < room { start = text.index(text.endIndex, offsetBy: -room) }
        let end = text.index(start, offsetBy: room, limitedBy: text.endIndex) ?? text.endIndex
        return (start > text.startIndex ? "…" : "") + text[start..<end] + (end < text.endIndex ? "…" : "")
    }

    static let system = """
        你是 DigUp 的本地文件问答助手。只根据用户给出的资料回答问题,不要使用资料以外的知识,不要编造。
        先用完整的句子写出答案本身(数字、名称、日期照资料原样写出),再在句末用方括号标出它来自哪条资料的编号,例如 [1] 或 [2][3]。不要只回答编号。
        引用编号只能放在句末,不能放在句首或句中;同一句话不要重复引用同一编号。
        例如,若资料写“会议在周五下午三点开始”,答案是“会议在周五下午三点开始。[1]”,而不是“周五下午三点来自[1]”。
        资料里找不到答案时,直接说明资料中没有相关信息,不要引用编号。
        用提问所用的语言回答(中文问题用中文回答,English questions in English),简洁、直接。
        """

    static let systemEnglish = """
        You are DigUp's assistant for questions about local files. Answer only from the passages the user gives: \
        no outside knowledge, nothing made up. Write the answer itself in full sentences (numbers, names and dates \
        as the passages write them), then cite the passage it comes from in square brackets at the end of the \
        sentence, e.g. [1] or [2][3]. Never answer with only a number. Put citations only at the end of a sentence, \
        never at its start or inside it, and never cite the same passage twice in one sentence. If the passages \
        don't contain the answer, say that the files don't say, without citing a passage. Answer in the question's language, briefly and directly.
        """

    /// The chat for one question: the rules, then the numbered passages and the question. In Chinese for a question
    /// with Chinese (or Japanese, Korean) in it, else in English: a small model follows the prompt's language.
    public static func messages(question: String, sources: [AnswerSource]) -> [ChatMessage] {
        let passages = sources.map { "[\($0.number)] \($0.title)\n\($0.text)" }.joined(separator: "\n\n")
        guard question.unicodeScalars.contains(where: { Script.ideographic($0.value) }) else {
            return [
                ChatMessage(role: "system", content: systemEnglish),
                ChatMessage(role: "user", content: "Passages:\n\n\(passages)\n\nQuestion: \(question)\n\n"
                            + "(Answer only from the passages above, in full sentences, citing them as [n].)"),
            ]
        }
        return [
            ChatMessage(role: "system", content: system),
            ChatMessage(role: "user", content: "资料:\n\n\(passages)\n\n问题:\(question)\n\n"
                        + "(只依据上面的资料,用完整的句子回答,并在句末用资料编号标出出处,例如 [1]。)"),
        ]
    }

    /// A piece of an answer: plain text, or a citation of passage `n`.
    public enum Part: Sendable, Equatable {
        case text(String)
        case cite(Int)
    }

    /// Phrases of a passage, longest first, for `Landmark` to find its page by: what a source quotes is on its page,
    /// whatever the question's words were (and Chinese words are too short for it).
    public static func landmarks(in text: String, limit: Int = 5) -> [String] {
        let breaks = CharacterSet.punctuationCharacters.union(.symbols).union(.newlines)
        let phrases = text.components(separatedBy: breaks)
            .map { String($0.trimmingCharacters(in: .whitespaces).prefix(12)).trimmingCharacters(in: .whitespaces) }
            .filter { $0.count >= 4 }
        var seen = Set<String>()
        return Array(phrases.filter { seen.insert($0).inserted }.sorted { $0.count > $1.count }.prefix(limit))
    }

    /// The answer with small-model citation noise cleaned up. A citation before the answer has no sentence to belong
    /// to, so it moves to the end; later repeats of a number already cited are dropped. The surviving citation text
    /// is normalized to `[n]`, which `parts` reads back. This is display cleanup only: it never drops answer text.
    public static func normalizingCitations(in answer: String, count: Int) -> String {
        let trimmed = answer.trimmingCharacters(in: .whitespacesAndNewlines)
        let lower = trimmed.lowercased()
        let noEvidence = trimmed.hasPrefix("资料中没有相关信息") || lower.hasPrefix("the files don't say")
            || lower.hasPrefix("the passages don't contain")
        if noEvidence {
            return parts(of: answer, count: count).map { part -> String in
                if case .text(let text) = part { return text }
                return ""
            }.joined().trimmingCharacters(in: .whitespacesAndNewlines)
        }
        var out = ""
        var seen = Set<Int>()
        var leading: [Int] = []
        var started = false
        for part in parts(of: answer, count: count) {
            switch part {
            case .text(let text):
                out += text
                if text.contains(where: { !$0.isWhitespace }) { started = true }
            case .cite(let number):
                guard started else {
                    leading.append(number)
                    continue
                }
                guard seen.insert(number).inserted else { continue }
                out += "[\(number)]"
            }
        }
        out = out.trimmingCharacters(in: .whitespacesAndNewlines)
        for number in leading where !seen.contains(number) {
            if !out.isEmpty { out += " " }
            out += "[\(number)]"
            seen.insert(number)
        }
        return out.trimmingCharacters(in: .whitespacesAndNewlines)
    }

    /// The answer split at its citations: "[1]", "[1, 2]", "[1][2]", "【1】", "[1、2]". Numbers outside
    /// 1...`count` (the model making one up) stay text, as does anything else in brackets.
    public static func parts(of answer: String, count: Int) -> [Part] {
        var parts: [Part] = []
        var text = ""
        var index = answer.startIndex
        func flush() {
            if !text.isEmpty { parts.append(.text(text)) }
            text = ""
        }
        while index < answer.endIndex {
            let character = answer[index]
            if character == "[" || character == "【",
               let (numbers, end) = citation(in: answer, from: index, closing: character == "[" ? "]" : "】"),
               numbers.allSatisfy({ (1...max(count, 1)).contains($0) }), count > 0 {
                flush()
                parts.append(contentsOf: numbers.map(Part.cite))
                index = end
                continue
            }
            text.append(character)
            index = answer.index(after: index)
        }
        flush()
        return parts
    }

    /// The passages an answer cites, each once, in the order first cited.
    public static func cited(in answer: String, count: Int) -> [Int] {
        var seen = Set<Int>()
        return parts(of: answer, count: count).compactMap {
            if case .cite(let number) = $0, seen.insert(number).inserted { return number }
            return nil
        }
    }

    /// The numbers of a bracket starting at `start` and where it ends, or nil when it isn't a citation.
    private static func citation(in text: String, from start: String.Index, closing: Character)
        -> ([Int], String.Index)? {
        var index = text.index(after: start)
        var numbers: [Int] = []
        var digits = ""
        while index < text.endIndex {
            let character = text[index]
            if character.isASCII, character.isNumber {
                digits.append(character)
            } else if character == "," || character == "\u{FF0C}" || character == "、" || character == " " {
                if !digits.isEmpty { numbers.append(Int(digits)!); digits = "" }
            } else if character == closing {
                if !digits.isEmpty { numbers.append(Int(digits)!) }
                return numbers.isEmpty ? nil : (numbers, text.index(after: index))
            } else {
                return nil
            }
            guard digits.count <= 3 else { return nil }
            index = text.index(after: index)
        }
        return nil
    }
}

/// Turns a model's output bytes into text as they come: a token can end halfway through a character (a Chinese
/// character is three bytes and often two tokens), so the unfinished end waits for the next piece.
public struct UTF8Stream: Sendable {
    private var pending: [UInt8] = []

    public init() {}

    /// What `bytes` completes, as text.
    public mutating func push(_ bytes: [UInt8]) -> String {
        pending += bytes
        var end = pending.count
        // Back up over an unfinished sequence at the end: at most 3 continuation bytes after its lead byte.
        var back = 0
        while back < min(4, pending.count) {
            let byte = pending[pending.count - 1 - back]
            if byte & 0xC0 == 0x80 { back += 1; continue }
            let length = byte >= 0xF0 ? 4 : byte >= 0xE0 ? 3 : byte >= 0xC0 ? 2 : 1
            if length > back + 1 { end = pending.count - 1 - back }
            break
        }
        let ready = Array(pending[0..<end])
        pending.removeFirst(end)
        return String(decoding: ready, as: UTF8.self)
    }

    /// Whatever is left (an unfinished character becomes a replacement character).
    public mutating func finish() -> String {
        defer { pending = [] }
        return String(decoding: pending, as: UTF8.self)
    }
}
