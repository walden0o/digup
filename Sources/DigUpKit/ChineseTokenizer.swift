import Foundation

/// Deterministic Chinese query segmentation. jieba's frequencies choose the most likely DAG path; consecutive
/// single Han characters (usually names and other out-of-vocabulary words) also become overlapping bigrams, because a
/// single character is too noisy to search for but the pair is exactly what FTS can verify.
enum ChineseTokenizer {
    /// `word` as retrieval terms. Latin/digit/kana/hangul runs stay whole; Han runs are segmented. The input is one
    /// alphanumeric run as `Searcher.terms` sees it, already normalized and lowercased.
    static func terms(in word: String) -> [String] {
        guard word.unicodeScalars.contains(where: { isHan($0.value) }) else { return [word] }
        // A股, B超, X光 and U盘 are compounds, not an English letter plus an unrelated Han character. Kept whole,
        // they are long enough for keyword search; split, both halves are too short to search for.
        // The decimal sentinel is internal indexing/query spelling: digupdecimal1米 is the indexed form of the
        // fractional measurement 2.1米's "1米" part, not an English word followed by an unrelated character.
        if word.hasPrefix("digupdecimal"), word.dropFirst("digupdecimal".count).first?.isNumber == true {
            return [word]
        }
        if word.unicodeScalars.count == 2,
           word.unicodeScalars.contains(where: { isHan($0.value) }),
           word.unicodeScalars.contains(where: { (0x30...0x39).contains($0.value) || (0x61...0x7a).contains($0.value) }) {
            return [word]
        }
        var terms: [String] = []
        var plain = "", han = ""
        func flushPlain() {
            if !plain.isEmpty { terms.append(plain); plain = "" }
        }
        func flushHan() {
            if !han.isEmpty { terms.append(contentsOf: retrievalTerms(inHan: han)); han = "" }
        }
        for character in word {
            if character.unicodeScalars.contains(where: { isHan($0.value) }) {
                flushPlain()
                han.append(character)
            } else {
                flushHan()
                plain.append(character)
            }
        }
        flushPlain()
        flushHan()
        return terms
    }

    /// The frequency-model segmentation of one Han run, plus bigrams where a name or other out-of-vocabulary
    /// word was split into single characters. A run of singles yields its overlapping pairs; one isolated single
    /// also bridges to its neighbors, so "考试季自习室" still has 试季 even though 考试 and 自习室 are words.
    static func retrievalTerms(inHan text: String) -> [String] {
        let characters = Array(text)
        let pieces = segmentWithPositions(text)
        var terms: [(word: String, start: Int)] = []
        var pairStarts = Set<Int>()
        var singleRun: [Int] = []
        func flushSingles() {
            guard let first = singleRun.first else { return }
            if first > 0 { pairStarts.insert(first - 1) }
            if singleRun.count == 1, first + 1 < characters.count { pairStarts.insert(first) }
            for index in 0..<singleRun.count - 1 { pairStarts.insert(singleRun[index]) }
            singleRun = []
        }
        for piece in pieces {
            if piece.word.count == 1, !functionSingles.contains(piece.word) {
                singleRun.append(piece.start)
            } else {
                flushSingles()
                if piece.word.count > 1 { terms.append((piece.word, piece.start)) }
            }
        }
        flushSingles()
        for start in pairStarts where start + 1 < characters.count {
            terms.append((String(characters[start]) + String(characters[start + 1]), start))
        }
        var seen = Set<String>()
        return terms.sorted { $0.start < $1.start }.map(\.word).filter { seen.insert($0).inserted }
    }

    private static let functionSingles: Set<String> = [
        "的", "了", "是", "在", "和", "与", "或", "及", "对", "从", "到", "被", "把", "我", "你", "他", "她", "它",
        "们", "个", "有", "不", "也", "都", "就", "吗", "呢", "啊", "哪", "谁", "什", "么", "怎", "要", "会", "能",
        "这", "那", "张", "里", "中", "上", "下", "前", "后", "内", "外",
    ]

    /// Most likely word path by the lexicon's unigram frequencies. Single characters always have a low-frequency
    /// fallback edge, so names still segment deterministically instead of failing or depending on platform IME data.
    static func segment(_ text: String) -> [String] {
        let characters = Array(text)
        let count = characters.count
        guard count > 0 else { return [] }
        let total = Double(ChineseLexicon.totalFrequency)
        var bestScore = Array(repeating: -Double.infinity, count: count + 1)
        var next = Array(repeating: 0, count: count + 1)
        bestScore[count] = 0
        for start in stride(from: count - 1, through: 0, by: -1) {
            var piece = ""
            for end in start + 1...min(count, start + 8) {
                piece.append(characters[end - 1])
                var frequency = ChineseLexicon.frequencies[piece]
                if frequency == nil, end == start + 1 { frequency = 1 }
                guard let frequency else { continue }
                let score = log(Double(frequency) / total) + bestScore[end]
                if score > bestScore[start] {
                    bestScore[start] = score
                    next[start] = end
                }
            }
        }
        var words: [String] = []
        var start = 0
        while start < count, next[start] > start {
            words.append(String(characters[start..<next[start]]))
            start = next[start]
        }
        return words
    }

    private static func segmentWithPositions(_ text: String) -> [(word: String, start: Int)] {
        var out: [(word: String, start: Int)] = []
        var position = 0
        for word in segment(text) {
            out.append((word, position))
            position += word.count
        }
        return out
    }

    private static func isHan(_ scalar: UInt32) -> Bool {
        switch scalar {
        case 0x3400...0x4DBF, 0x4E00...0x9FFF, 0xF900...0xFAFF, 0x20000...0x323AF, 0x2F800...0x2FA1F:
            return true
        default:
            return false
        }
    }
}
