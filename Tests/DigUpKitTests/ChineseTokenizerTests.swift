import Foundation
import Testing
@testable import DigUpKit

@Suite struct ChineseTokenizerTests {
    @Test func frequencyPathSegmentsCommonWords() {
        #expect(ChineseTokenizer.segment("图书馆晚上几点关门") == ["图书馆", "晚上", "几点", "关门"])
        #expect(ChineseTokenizer.segment("退租要提前多久通知房东") == ["退租", "要", "提前", "多久", "通知", "房东"])
        #expect(ChineseTokenizer.terms(in: "q4预算") == ["q4", "预算"])
        #expect(ChineseTokenizer.terms(in: "a股") == ["a股"])
        #expect(ChineseTokenizer.terms(in: "x光") == ["x光"])
    }

    @Test func consecutiveSingleCharactersBecomeSearchableBigrams() {
        #expect(ChineseTokenizer.retrievalTerms(inHan: "青岚站备用电池的校准电压是多少")
                == ["青岚", "岚站", "备用", "电池", "校准", "电压", "多少"])
        #expect(ChineseTokenizer.retrievalTerms(inHan: "高筋面粉") == ["高筋", "面粉"])
    }

    @Test func otherUnspacedScriptsStayWhole() {
        #expect(ChineseTokenizer.terms(in: "회의에서") == ["회의에서"])
        #expect(ChineseTokenizer.terms(in: "ピザ") == ["ピザ"])
    }

    @Test func chineseStopwordsAndKindWordsShapeTheQuery() {
        #expect(Searcher.terms("图书馆晚上几点关门") == ["图书馆", "晚上", "关门"])
        #expect(Searcher.terms("这张截图里的发票") == ["发票"])
        #expect(Searcher.kindHints("这张截图里的发票") == [.screenshot])
    }

    @Test func minimumSpanProximitySeparatesAdjacentAndScatteredMatches() {
        let pieces = [["高", "筋"], ["面", "粉"], ["500"]]
        #expect(Searcher.proximity(of: pieces, in: "高 筋 面 粉 500 克") == 1)
        let scattered = "中 筋 面 粉 500 克 , 水 250 克 。 配 方 不 用 高 筋 面 粉"
        #expect((Searcher.proximity(of: pieces, in: scattered) ?? 1) < 0.5)
        #expect(Searcher.proximity(of: pieces, in: "高 筋 面 粉") == nil)
    }
}
