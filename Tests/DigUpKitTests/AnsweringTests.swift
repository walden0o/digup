import Foundation
import Testing
@testable import DigUpKit

@Suite struct AnsweringTests {
    private func hit(_ id: Int64, _ segment: SegmentKind = .chunk, path: String = "/docs/a.txt", loc: Double? = nil,
                     locEnd: Double? = nil, excerpt: String? = nil) -> SearchHit {
        SearchHit(path: path, kind: .doc, score: 1, z: nil, gate: 2, cosine: nil, keywordRank: nil, segment: segment,
                  segmentID: id, loc: loc, locEnd: locEnd, excerpt: excerpt, modified: 0, size: 0, info: [:])
    }

    @Test func sourcesAreNumberedTextPassagesInHitOrder() {
        let texts: [Int64: String] = [1: "  押金为两个月租金。\r\n ", 3: "Offsite in Hangzhou", 4: "押金为两个月租金。",
                                      7: "OCR: invoice total 42"]
        let hits = [hit(1), hit(2, .image), hit(3, path: "/docs/b.md"), hit(4), hit(5, excerpt: "from the excerpt"),
                    hit(6), hit(7, .image), hit(8, .audio, excerpt: "x")]
        let sources = Answering.sources(from: hits) { texts[$0] }
        #expect(sources.map(\.number) == [1, 2, 3, 4])
        #expect(sources.map(\.segmentID) == [1, 3, 5, 7])
        #expect(sources[0].text == "押金为两个月租金。")
        #expect(sources[2].text == "from the excerpt")
        #expect(sources[3].text == "OCR: invoice total 42")
    }

    @Test func sourcesStayWithinTheirBudget() {
        let long = String(repeating: "字", count: 1000)
        let hits = (1...10).map { hit(Int64($0)) }
        let sources = Answering.sources(from: hits, text: { "\($0)" + long }, maxSources: 4, maxCharacters: 600,
                                        totalCharacters: 1500)
        #expect(sources.count == 3)
        #expect(sources.allSatisfy { $0.text.count <= 601 })
        #expect(sources.reduce(0) { $0 + $1.text.count } <= 1503)
        #expect(sources[0].text.hasSuffix("…"))
    }

    @Test func longPassagesKeepWhatTheSearchFound() {
        let ocr = String(repeating: "x", count: 3000) + " total due 42 " + String(repeating: "y", count: 3000)
        let passage = Answering.window(of: ocr, room: 100, around: "… «total» due 42 …")
        #expect(passage.contains("total due 42"))
        #expect(passage.hasPrefix("…") && passage.hasSuffix("…"))
        #expect(Answering.window(of: ocr, room: 100, around: nil) == String(repeating: "x", count: 100) + "…")
        #expect(Answering.window(of: "short", room: 100, around: "«total»") == "short")
        let tail = String(repeating: "x", count: 3000) + " total due 42"
        #expect(Answering.window(of: tail, room: 100, around: "«total» due").count == 101)
        let sub = "subtotal 7 " + String(repeating: "x", count: 3000) + " total due 42 " + String(repeating: "y", count: 300)
        #expect(Answering.window(of: sub, room: 100, around: "… «total» due 42 …").contains("total due 42"))
        let lines = "total\ndue 42 " + String(repeating: "x", count: 3000) + " total due 7 " + String(repeating: "y", count: 300)
        #expect(Answering.window(of: lines, room: 100, around: "«total» due 42").contains("total\ndue 42"))
        let ambiguous = "subtotal 7 " + String(repeating: "x", count: 3000) + " total due 42 "
            + String(repeating: "y", count: 300)
        #expect(Answering.window(of: ambiguous, room: 100, around: "«total»").contains("total due 42"))
    }

    @Test func titlesNameThePlace() {
        let page = Answering.sources(from: [hit(1, .page, path: "/x/report.pdf", loc: 3)]) { _ in "t" }
        #expect(page[0].title == "report.pdf, p. 3")
        let lines = Answering.sources(from: [hit(1, .lines, path: "/x/main.swift", loc: 10, locEnd: 42)]) { _ in "t" }
        #expect(lines[0].title == "main.swift, lines 10-42")
    }

    @Test func promptNumbersThePassages() {
        let sources = Answering.sources(from: [hit(1, path: "/d/租房合同.txt"), hit(2, path: "/d/b.md")]) {
            $0 == 1 ? "月租金6800元" : "Hangzhou"
        }
        let messages = Answering.messages(question: "月租金多少?", sources: sources)
        #expect(messages.map(\.role) == ["system", "user"])
        #expect(messages[1].content.contains("[1] 租房合同.txt\n月租金6800元"))
        #expect(messages[1].content.contains("[2] b.md\nHangzhou"))
        #expect(messages[1].content.contains("问题:月租金多少?"))
        // A meta-placeholder written as a literal bracketed example is one a small model can copy into the answer.
        #expect(!messages[1].content.contains("[编号]"))
    }

    @Test func radicalsFoldAfterTheMatchIsFound() {
        let page = String(repeating: "⼀般记录。", count: 400) + "备⽤电池的校准电压是 47.6 伏,10⁶ 次。"
        let hits = [hit(1, path: "/d/a.pdf", excerpt: "…备⽤«电池»的校准电压是 47.6 伏…")]
        let sources = Answering.sources(from: hits, text: { _ in page }, maxCharacters: 200)
        #expect(sources[0].text.contains("备用电池的校准电压是 47.6 伏,10⁶ 次。"))
        #expect(sources[0].text.contains("一般记录"))
        #expect(!sources[0].text.contains("⽤"))
    }

    @Test func normalizedExcerptFindsFullWidthOriginal() {
        let page = String(repeating: "ordinary text. ", count: 160)
            + "Ｇｒｏｋｉｐｅｄｉａ is hosted in Hangzhou, 10⁶ times."
        let hits = [hit(1, path: "/d/a.pdf", excerpt: "… «Grokipedia» is hosted in Hangzhou …")]
        let sources = Answering.sources(from: hits, text: { _ in page }, maxCharacters: 120)
        #expect(sources[0].text.contains("Ｇｒｏｋｉｐｅｄｉａ is hosted in Hangzhou"))
        #expect(sources[0].text.contains("10⁶"))
        #expect(!sources[0].text.hasPrefix("ordinary"))
    }

    @Test func citationNoiseIsNormalizedWithoutDroppingTheAnswer() {
        #expect(Answering.normalizingCitations(in: "47.6 伏来自[1]。 [1]", count: 1) == "47.6 伏来自[1]。")
        let english = "[1] The calibration voltage is 47.6 volts. [1] [1]"
        #expect(Answering.normalizingCitations(in: english, count: 1)
                == "The calibration voltage is 47.6 volts. [1]")
        #expect(Answering.normalizingCitations(in: "[2] The answer is ready.", count: 2)
                == "The answer is ready. [2]")
        #expect(Answering.normalizingCitations(in: "One [1] two [2][1] three", count: 2) == "One [1] two [2] three")
        #expect(Answering.normalizingCitations(in: "Unknown [9] stays", count: 2) == "Unknown [9] stays")
        #expect(Answering.normalizingCitations(in: "资料中没有相关信息。[1]", count: 1) == "资料中没有相关信息。")
    }

    @Test func citationsSplitTheAnswer() {
        let parts = Answering.parts(of: "月租金6800元[1],押金两个月【2】。See [1, 3][2] and [9] or [x].", count: 3)
        #expect(parts == [.text("月租金6800元"), .cite(1), .text(",押金两个月"), .cite(2), .text("。See "), .cite(1),
                          .cite(3), .cite(2), .text(" and [9] or [x].")])
        #expect(Answering.parts(of: "[1、2]", count: 2) == [.cite(1), .cite(2)])
        #expect(Answering.parts(of: "[1\u{FF0C}2]", count: 2) == [.cite(1), .cite(2)])
        #expect(Answering.parts(of: "unclosed [1", count: 2) == [.text("unclosed [1")])
        #expect(Answering.parts(of: "[1]", count: 0) == [.text("[1]")])
        #expect(Answering.cited(in: "a [2] b [1][2] c [7]", count: 3) == [2, 1])
    }

    @Test func landmarksArePhrasesOfThePassage() {
        let phrases = Answering.landmarks(in: "租赁合同\n押金为两个月租金，于签约时支付。乙方:张三")
        #expect(phrases.first == "押金为两个月租金")
        #expect(phrases.contains("于签约时支付"))
        #expect(!phrases.contains("乙方"))
        #expect(Answering.landmarks(in: "The deposit is two months' rent, paid at signing.").contains("The deposit"))
    }

    @Test func utf8StreamHoldsSplitCharacters() {
        let bytes = Array("租金6800元 ok".utf8)
        var stream = UTF8Stream()
        var text = ""
        for byte in bytes { text += stream.push([byte]) }
        text += stream.finish()
        #expect(text == "租金6800元 ok")
        var split = UTF8Stream()
        #expect(split.push(Array(bytes[0..<2])) == "")
        #expect(split.push(Array(bytes[2..<4])) == "租")
        #expect(split.finish() == "\u{FFFD}")
    }
}
