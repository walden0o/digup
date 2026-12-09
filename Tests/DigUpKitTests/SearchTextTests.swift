import Foundation
import Testing
@testable import DigUpKit

@Suite struct SearchTextTests {
    @Test func stubsHaveWordsButNoProse() {
        for stub in ["DEBUG=true", "root = true", "#separator:pipe", "id,name,value", "User-agent: *", "# Ignore logs\n*.log"] {
            #expect(SearchText.hasWords(stub), "\(stub)")
            #expect(!SearchText.hasProse(stub), "\(stub)")
        }
        #expect(SearchText.hasProse("Buy milk, eggs and bread tomorrow"))
        #expect(!SearchText.hasProse("Meeting at 3"))
        #expect(!SearchText.hasProse("12 34 56 78 90"))
        // Chinese, Japanese and Korean don't separate words with spaces: a sentence is one long whitespace-delimited
        // token, so each ideograph counts as a word of its own.
        #expect(SearchText.hasProse("租户不得在公寓内饲养宠物,包括猫和狗。"))
        #expect(SearchText.hasProse("ピザの生地は強力粉500グラム"))
        #expect(SearchText.hasProse("회의에서 예산을 논의했다"))
        #expect(!SearchText.hasProse("猫和狗"))
        #expect(SearchText.hasProse("Q4 预算增加20%"))
    }

    @Test func ideographsAreSegmentedForKeywordSearch() {
        #expect(SearchText.segmented("面团需要高筋面粉500克") == "面 团 需 要 高 筋 面 粉 500 克")
        #expect(SearchText.segmented("plain english") == "plain english")
        #expect(SearchText.segmented("Q4 预算") == "Q4 预 算")
        #expect(SearchText.ftsPieces("高筋面粉") == ["高", "筋", "面", "粉"])
        #expect(SearchText.ftsPieces("q4预算") == ["q4", "预", "算"])
        #expect(SearchText.ftsPieces("milk") == ["milk"])
        #expect(SearchText.segmented("长度2.1米") == "长 度 2.digupdecimal1 米")
    }

    let folder: URL = {
        let url = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpTests-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return url
    }()

    @Test func normalizedFoldsWhatIsTypedDifferently() {
        #expect(SearchText.normalized("الْمَكْتَبَةَ") == "المكتبة")              // harakat
        #expect(SearchText.normalized("إلى الأردن") == "الى الاردن")              // alef forms
        #expect(SearchText.normalized("مـــرحبا") == "مرحبا")                      // tatweel
        #expect(SearchText.normalized("\u{FEFB}") == "\u{0644}\u{0627}")           // the lam-alef ligature → lam, alef
        #expect(SearchText.normalized("\u{FB01}le") == "file")                     // ﬁ
        #expect(SearchText.normalized("র\u{200D}্যাব") == "র্যাব")                  // zero-width joiner
        #expect(SearchText.normalized("\u{09C7}\u{09BE}") == "\u{09CB}")           // ে + া → ো
        #expect(SearchText.normalized("a\u{200B}b") == "a b")                      // zero-width space breaks words
        #expect(SearchText.normalized("圖書館") == "图书馆")                        // OpenCC traditional → simplified
        #expect(SearchText.normalized("高筋麵粉") == "高筋面粉")
        #expect(SearchText.normalized("薴麻") == "苎麻")                            // a chained OpenCC variant
        #expect(SearchText.segmented(SearchText.normalized("圖書館")) == "图 书 馆")
        #expect(SearchText.segmented(SearchText.normalized("嗰3個檔案")) == "𠮶 3 个 档 案")
    }

    @Test func queryWordsOfLanguagesWithEndingsArePrefixes() {
        #expect(Searcher.ftsQuery("কুমির") == "\"কুমির\"*")
        #expect(Searcher.ftsQuery("مدرسة الأطفال") == "\"مدرسة\"* OR \"الاطفال\"*")
        #expect(Searcher.ftsQuery("মা") == "\"মা\"*")   // a letter and its vowel sign: two, so it counts
        #expect(Searcher.ftsQuery("payment error") == "\"payment\" OR \"error\"")
        #expect(Searcher.kindHints("জেব্রার ভিডিওতে") == [.video])
        #expect(Searcher.kindHints("صورة حمار وحشي") == [.image])
    }



    @Test func bm25IsNormalizedOnlyAmongResultCandidates() {
        let ranks: [Int64: Double] = [1: -10, 2: -9, 3: -1]   // FTS5 bm25: lower is stronger
        let normalized = Searcher.normalizedBM25(ranks, candidates: [1, 2])
        #expect(normalized[1] == 1)
        #expect(normalized[2] == 0)
        #expect(normalized[3] == nil)   // the weak non-candidate doesn't compress 1 vs 2 into a narrow range
    }

    @Test func hybridKeywordSearchStillRanksBroaderCoverageFirst() throws {
        let store = try IndexStore(directory: folder.appendingPathComponent("hybrid-unordered-\(UUID().uuidString)"))
        func vector(_ value: Float) -> [Float] {
            var vector = [Float](repeating: 0, count: Vectors.dimension)
            vector[0] = value
            return vector
        }
        let common = try store.insert(Candidate(path: "/d/common.txt", kind: .doc, size: 1, mtime: 1, inode: 1,
                                                device: 1))
        try store.addSegment(file: common, kind: .chunk, modality: .text, loc: 1, text: "commonword filler text",
                             vector: vector(1))
        let both = try store.insert(Candidate(path: "/d/both.txt", kind: .doc, size: 1, mtime: 1, inode: 2,
                                              device: 1))
        try store.addSegment(file: both, kind: .chunk, modality: .text, loc: 1,
                             text: "commonword rareword in one answer", vector: vector(1))
        let searcher = try Searcher(store: store)
        #expect(try searcher.search("commonword rareword", queryVector: vector(1)).first?.path == "/d/both.txt")
    }

    @Test func aShortChineseLookupPutsItsExactFilenameBeforeStrongerMeaning() throws {
        let store = try IndexStore(directory: folder.appendingPathComponent("chinese-name-ranking-\(UUID().uuidString)"))
        var query = [Float](repeating: 0, count: Vectors.dimension)
        query[0] = 1
        let semantic = try store.insert(Candidate(path: "/docs/割草机器人.txt", kind: .doc, size: 1, mtime: 1,
                                                  inode: 1, device: 1))
        try store.addSegment(file: semantic, kind: .chunk, modality: .text, loc: 1,
                             text: "专利 正文里反复讨论机器人控制方法和实施例", vector: query)
        let named = try store.insert(Candidate(path: "/docs/专利-自动建图功能点.txt", kind: .doc, size: 1, mtime: 1,
                                               inode: 2, device: 1))
        try store.addSegment(file: named, kind: .chunk, modality: .text, loc: 1,
                             text: "自动建图功能点", vector: [Float](repeating: 0, count: Vectors.dimension))
        let searcher = try Searcher(store: store)
        #expect(try searcher.search("专利", queryVector: query).first?.path == "/docs/专利-自动建图功能点.txt")
    }

    @Test func hybridSearchWithoutStoredVectorsKeepsBM25Ordering() throws {
        let store = try IndexStore(directory: folder.appendingPathComponent("hybrid-no-vectors-\(UUID().uuidString)"))
        for index in 0..<100 {
            let file = try store.insert(Candidate(path: "/d/common\(index).txt", kind: .doc, size: 1, mtime: 1,
                                                  inode: UInt64(index + 1), device: 1))
            try store.addSegment(file: file, kind: .chunk, modality: .text, loc: 1, text: "commonword filler")
        }
        let strongest = try store.insert(Candidate(path: "/d/strongest.txt", kind: .doc, size: 1, mtime: 1,
                                                   inode: 101, device: 1))
        try store.addSegment(file: strongest, kind: .chunk, modality: .text, loc: 1,
                             text: "commonword rareword in the strongest answer")
        var query = [Float](repeating: 0, count: Vectors.dimension)
        query[0] = 1
        let searcher = try Searcher(store: store)
        #expect(try searcher.search("commonword rareword", queryVector: query).first?.path == "/d/strongest.txt")
    }

    @Test func unorderedHybridScanKeepsTheStrongerPageAsTheKeywordLocation() throws {
        let store = try IndexStore(directory: folder.appendingPathComponent("hybrid-pages-\(UUID().uuidString)"))
        var vector = [Float](repeating: 0, count: Vectors.dimension)
        vector[0] = 1
        let file = try store.insert(Candidate(path: "/d/pages.pdf", kind: .doc, size: 1, mtime: 1, inode: 1,
                                              device: 1))
        try store.addSegment(file: file, kind: .page, modality: .text, loc: 1, text: "commonword filler",
                             vector: vector)
        let stronger = try store.addSegment(file: file, kind: .page, modality: .text, loc: 2,
                                            text: "commonword rareword in the answer", vector: vector)
        let searcher = try Searcher(store: store)
        let hit = try searcher.search("commonword rareword", queryVector: vector, zGate: 100).first
        #expect(hit?.segmentID == stronger)
        #expect(hit?.loc == 2)
    }

    @Test func coverageReadsCandidateSegmentsBeyondTheFirstMatchingRows() throws {
        let store = try IndexStore(directory: folder.appendingPathComponent("coverage-ceiling-\(UUID().uuidString)"))
        var fillers: [Int64] = []
        for index in 0..<20 {
            fillers.append(try store.insert(Candidate(path: "/d/filler\(index).txt", kind: .doc, size: 1, mtime: 1,
                                                      inode: UInt64(index + 1), device: 1)))
        }
        let target = try store.insert(Candidate(path: "/d/target.txt", kind: .doc, size: 1, mtime: 1,
                                                inode: 100, device: 1))
        try store.addSegment(file: target, kind: .chunk, modality: .text, loc: 1, text: "alphazeta filler text")
        for file in fillers {
            try store.addSegment(file: file, kind: .chunk, modality: .text, loc: 1, text: "alphazeta filler text")
        }
        // Interleaving other files before this segment keeps the target's rows non-contiguous. Coverage still has
        // to reach it: the rowid ceiling is the target file's greatest FTS row, not merely its first matching row.
        try store.addSegment(file: target, kind: .chunk, modality: .text, loc: 2, text: "betazeta filler text")
        let searcher = try Searcher(store: store, loadVectors: false)
        #expect(try searcher.search("alphazeta betazeta", queryVector: nil).first?.path == "/d/target.txt")
    }

    @Test func rareKeywordOutranksCommonKeyword() throws {
        let store = try IndexStore(directory: folder.appendingPathComponent("idf-\(UUID().uuidString)"))
        for index in 0..<8 {
            let id = try store.insert(Candidate(path: "/d/f\(index).txt", kind: .doc, size: 1, mtime: 1,
                                                inode: UInt64(index), device: 1))
            try store.addSegment(file: id, kind: .chunk, modality: .text, loc: 1, text: "commonword filler text")
        }
        let rare = try store.insert(Candidate(path: "/d/rare.txt", kind: .doc, size: 1, mtime: 1, inode: 99,
                                              device: 1))
        try store.addSegment(file: rare, kind: .chunk, modality: .text, loc: 1, text: "rareword filler text")
        let searcher = try Searcher(store: store, loadVectors: false)
        #expect(try searcher.search("commonword rareword", queryVector: nil).first?.path == "/d/rare.txt")
    }

    @Test func keywordSegmentMapSeesSegmentsAddedAfterTheFirstSearch() throws {
        let store = try IndexStore(directory: folder.appendingPathComponent("map-generation-\(UUID().uuidString)"))
        let first = try store.insert(Candidate(path: "/d/first.txt", kind: .doc, size: 1, mtime: 1, inode: 1,
                                               device: 1))
        try store.addSegment(file: first, kind: .chunk, modality: .text, loc: 1, text: "sharedkeyword first text")
        let searcher = try Searcher(store: store, loadVectors: false)
        #expect(try searcher.search("sharedkeyword", queryVector: nil).map(\.path) == ["/d/first.txt"])

        // The coverage cache is keyed by the trigger-maintained segment generation; this row is added by the same
        // index after that cache is already warm, the way an indexing helper keeps writing while the app searches.
        let second = try store.insert(Candidate(path: "/d/second.txt", kind: .doc, size: 1, mtime: 1, inode: 2,
                                                device: 1))
        try store.addSegment(file: second, kind: .chunk, modality: .text, loc: 1, text: "sharedkeyword second text")
        #expect(try searcher.search("sharedkeyword second", queryVector: nil).first?.path == "/d/second.txt")
    }

    @Test func normalizedBM25BreaksOtherwiseEqualKeywordTies() throws {
        let store = try IndexStore(directory: folder.appendingPathComponent("bm25-\(UUID().uuidString)"))
        let padding = String(repeating: "filler ", count: 80)
        let long = try store.insert(Candidate(path: "/d/a.txt", kind: .doc, size: 1, mtime: 1, inode: 1,
                                              device: 1))
        try store.addSegment(file: long, kind: .chunk, modality: .text, loc: 1, text: "alpha beta " + padding)
        let short = try store.insert(Candidate(path: "/d/b.txt", kind: .doc, size: 1, mtime: 1, inode: 2,
                                               device: 1))
        try store.addSegment(file: short, kind: .chunk, modality: .text, loc: 1, text: "alpha beta")
        let searcher = try Searcher(store: store, loadVectors: false)
        // Inserted second: without the bm25 tie-break the older long row would win the otherwise equal coverage tie.
        #expect(try searcher.search("alpha beta", queryVector: nil).map(\.path) == ["/d/b.txt", "/d/a.txt"])
    }

    @Test func bengaliAndArabicWordsStayWhole() throws {
        let store = try IndexStore(directory: folder)
        let id = try store.insert(Candidate(path: "/notes/trip.txt", kind: .doc, size: 1, mtime: 1, inode: 1, device: 1))
        try store.addSegment(file: id, kind: .chunk, modality: .text, loc: 1,
                             text: "সুন্দরবনে আমরা কুমিরও দেখেছি। قَالَ إِنَّ الْمَكْتَبَةَ تُغْلَقُ")
        let searcher = try Searcher(store: store, loadVectors: false)
        let bengali = try searcher.search("কুমির", queryVector: nil)
        #expect(bengali.map(\.path) == ["/notes/trip.txt"])
        #expect(bengali.first?.excerpt?.contains("«কুমিরও»") == true)   // the whole word, never a piece of it
        #expect(try searcher.search("المكتبة", queryVector: nil).map(\.path) == ["/notes/trip.txt"])
        #expect(try searcher.search("কলকাতা", queryVector: nil).isEmpty)
    }

    @Test func anAnswerReadsTheFileANameHitIsAbout() throws {
        let store = try IndexStore(directory: folder)
        let id = try store.insert(Candidate(path: "/docs/rent contract.txt", kind: .doc, size: 1, mtime: 1, inode: 1,
                                            device: 1))
        try store.addSegment(file: id, kind: .chunk, modality: .text, loc: 1, text: "Parking is free.")
        try store.addSegment(file: id, kind: .chunk, modality: .text, loc: 2, text: "The deposit is two months of rent.")
        let other = try store.insert(Candidate(path: "/docs/b.txt", kind: .doc, size: 1, mtime: 1, inode: 2, device: 1))
        try store.addSegment(file: other, kind: .chunk, modality: .text, loc: 1, text: "A contract for the rent of a car.")
        let searcher = try Searcher(store: store, loadVectors: false)
        // The words matched the name: the hit points at it, which has nothing to answer from.
        let named = try searcher.search("rent contract", queryVector: nil)
        #expect(named.first { $0.path == "/docs/rent contract.txt" }?.segment == .name)
        #expect(Answering.sources(from: named.filter { $0.path == "/docs/rent contract.txt" }) {
            try? searcher.passage(ofSegment: $0)
        }.isEmpty)
        // The answer reads the file's text instead: where the query's words are, else its first passage.
        let hits = try searcher.answerHits(named, query: "rent contract", queryVector: nil)
        let rent = try #require(hits.first { $0.path == "/docs/rent contract.txt" })
        #expect(rent.segment == .chunk && rent.loc == 2)
        #expect(rent.excerpt?.contains("«rent»") == true)
        let sources = Answering.sources(from: hits) { try? searcher.passage(ofSegment: $0) }
        #expect(sources.map(\.text).contains("The deposit is two months of rent."))
        #expect(hits.first { $0.path == "/docs/b.txt" }?.segmentID == named.first { $0.path == "/docs/b.txt" }?.segmentID)
        let unquoted = try searcher.answerHits(named, query: "lease", queryVector: nil)
        #expect(unquoted.first { $0.path == "/docs/rent contract.txt" }?.loc == 1)
        // The words match the text as search matched them: "grok", in no file as typed, is the start of longer words.
        let grok = try store.insert(Candidate(path: "/docs/Grok4 notes.txt", kind: .doc, size: 1, mtime: 1, inode: 3,
                                              device: 1))
        try store.addSegment(file: grok, kind: .chunk, modality: .text, loc: 1, text: "Parking is free.")
        try store.addSegment(file: grok, kind: .chunk, modality: .text, loc: 2, text: "Grokipedia has a page on rivers.")
        let prefixed = try searcher.answerHits(try searcher.search("grok", queryVector: nil), query: "grok",
                                               queryVector: nil)
        #expect(prefixed.first { $0.path == "/docs/Grok4 notes.txt" }?.loc == 2)
        // More of the query's words win over a short passage with one of them.
        let lease = try store.insert(Candidate(path: "/docs/lease terms.txt", kind: .doc, size: 1, mtime: 1, inode: 4,
                                               device: 1))
        try store.addSegment(file: lease, kind: .chunk, modality: .text, loc: 1, text: "Lease.")
        try store.addSegment(file: lease, kind: .chunk, modality: .text, loc: 2, text: "Under the lease the tenant "
            + "pays the deposit in advance; these terms run for two years from the day the keys are handed over.")
        let leaseHits = try searcher.search("lease terms", queryVector: nil)
        #expect(leaseHits.first { $0.path == "/docs/lease terms.txt" }?.segment == .name)
        let both = try searcher.answerHits(leaseHits, query: "lease terms", queryVector: nil)
        #expect(both.first { $0.path == "/docs/lease terms.txt" }?.loc == 2)
    }

    @Test func aChineseQuestionIsFoundByWordsAndOutOfVocabularyBigrams() throws {
        let store = try IndexStore(directory: folder)
        func add(_ path: String, _ text: String, inode: UInt64) throws {
            let id = try store.insert(Candidate(path: path, kind: .pdf, size: 1, mtime: 1, inode: inode, device: 1))
            try store.addSegment(file: id, kind: .page, modality: .text, loc: 3, text: text)
        }
        try add("/docs/manual.pdf", "青岚站备用电池的校准电压是 47.6 伏。", inode: 1)
        try add("/docs/rules.pdf", "租户不得在公寓内饲养宠物，包括猫和狗。", inode: 2)
        let searcher = try Searcher(store: store, loadVectors: false)
        let hits = try searcher.search("青岚站备用电池的校准电压是多少？", queryVector: nil)
        #expect(hits.map(\.path) == ["/docs/manual.pdf"])
        #expect(hits.first?.excerpt?.contains("«") == true)
        // A phrase that is in a file as typed stays one phrase.
        #expect(try searcher.search("饲养宠物", queryVector: nil).map(\.path) == ["/docs/rules.pdf"])
        // Dictionary words are ORed with the usual half-coverage recall rule; there is no invented cross-boundary
        // requirement that 校准 and 宠物 be one phrase.
        #expect(Set(try searcher.search("校准宠物", queryVector: nil).map(\.path)) == ["/docs/manual.pdf", "/docs/rules.pdf"])
    }


    @Test func aKindWordAloneStillFindsAFileNamedForIt() throws {
        let store = try IndexStore(directory: folder)
        let id = try store.insert(Candidate(path: "/docs/notes.txt", kind: .doc, size: 1, mtime: 1, inode: 1,
                                            device: 1))
        try store.addSegment(file: id, kind: .chunk, modality: .text, loc: 1, text: "ordinary content")
        let searcher = try Searcher(store: store, loadVectors: false)
        #expect(try searcher.search("notes", queryVector: nil).map(\.path) == ["/docs/notes.txt"])
    }

    @Test func aDecimalFractionIsNotTheShorterMeasurement() throws {
        let store = try IndexStore(directory: folder)
        let exact = try store.insert(Candidate(path: "/docs/exact.txt", kind: .doc, size: 1, mtime: 1, inode: 1,
                                               device: 1))
        try store.addSegment(file: exact, kind: .chunk, modality: .text, loc: 1, text: "旗杆高度是1米。")
        let fraction = try store.insert(Candidate(path: "/docs/fraction.txt", kind: .doc, size: 1, mtime: 1, inode: 2,
                                                  device: 1))
        try store.addSegment(file: fraction, kind: .chunk, modality: .text, loc: 1, text: "旗杆高度是2.1米。")
        let searcher = try Searcher(store: store, loadVectors: false)
        #expect(try searcher.search("1米", queryVector: nil).map(\.path) == ["/docs/exact.txt"])
        #expect(try searcher.search("2.1米", queryVector: nil).map(\.path) == ["/docs/fraction.txt"])
        #expect(try searcher.search("2.1米", queryVector: nil).first?.excerpt?.contains("digupdecimal") == false)
    }

    @Test func aDecimalAnswerKeepsTheHitInALongPage() throws {
        let store = try IndexStore(directory: folder)
        let filler = String(repeating: "一般记录。", count: 400)
        let id = try store.insert(Candidate(path: "/docs/measurements.txt", kind: .doc, size: 1, mtime: 1, inode: 1,
                                            device: 1))
        try store.addSegment(file: id, kind: .chunk, modality: .text, loc: 1,
                             text: filler + "旗杆高度是2.1米，顶部有警示灯。")
        let searcher = try Searcher(store: store, loadVectors: false)
        let hit = try #require(try searcher.search("2.1米", queryVector: nil).first)
        #expect(hit.excerpt?.contains("digupdecimal") == false)
        #expect(hit.excerpt?.contains("«") == true)
        let sources = Answering.sources(from: [hit], text: { try? searcher.passage(ofSegment: $0) })
        #expect(sources.first?.text.contains("旗杆高度是2.1米") == true)
    }

    @Test func schemaEightSeparatesDecimalFractionKeywords() throws {
        let directory = folder.appendingPathComponent("schema8-\(UUID().uuidString)")
        let store = try IndexStore(directory: directory)
        let id = try store.insert(Candidate(path: "/docs/height.txt", kind: .doc, size: 1, mtime: 1, inode: 1,
                                            device: 1))
        try store.addSegment(file: id, kind: .chunk, modality: .text, loc: 1, text: "旗杆高度是2.1米。")
        try store.db.run("UPDATE fts SET body = ?, original = ? WHERE rowid = 2",
                         [.text("旗 杆 高 度 是 2.1 米 。"), .text("旗杆高度是2.1米。")])
        try store.db.execute("PRAGMA user_version = 8")

        let migrated = try IndexStore(directory: directory)
        let searcher = try Searcher(store: migrated, loadVectors: false)
        #expect(try searcher.search("1米", queryVector: nil).isEmpty)
    }

    @Test func letterHanCompoundsAreSearchable() throws {
        let store = try IndexStore(directory: folder)
        let id = try store.insert(Candidate(path: "/docs/A股笔记.txt", kind: .doc, size: 1, mtime: 1, inode: 1,
                                            device: 1))
        try store.addSegment(file: id, kind: .chunk, modality: .text, loc: 1, text: "每周复盘。")
        let searcher = try Searcher(store: store, loadVectors: false)
        #expect(try searcher.search("A股", queryVector: nil).map(\.path) == ["/docs/A股笔记.txt"])
    }

    @Test func traditionalChineseIsFoundByASimplifiedQuery() throws {
        let store = try IndexStore(directory: folder)
        let id = try store.insert(Candidate(path: "/docs/library.txt", kind: .doc, size: 1, mtime: 1, inode: 1, device: 1))
        try store.addSegment(file: id, kind: .chunk, modality: .text, loc: 1, text: "市立圖書館星期四晚上八點關門。")
        let searcher = try Searcher(store: store, loadVectors: false)
        #expect(try searcher.search("图书馆晚上几点关门", queryVector: nil).map(\.path) == ["/docs/library.txt"])
        #expect(try searcher.search("圖書館晚上幾點關門", queryVector: nil).map(\.path) == ["/docs/library.txt"])
        #expect(try searcher.search("图书馆", queryVector: nil).first?.excerpt?.contains("圖書館") == true)
    }

    @Test func aChineseQuestionPointsAtTheTextNotTheName() throws {
        let store = try IndexStore(directory: folder)
        let id = try store.insert(Candidate(path: "/docs/青岚站电池校准手册.pdf", kind: .pdf, size: 1, mtime: 1, inode: 1,
                                            device: 1))
        let filler = String(repeating: "一般记录。", count: 400)
        try store.addSegment(file: id, kind: .page, modality: .text, loc: 3,
                             text: filler + "备用电池的电压是 47.6 伏。")
        let searcher = try Searcher(store: store, loadVectors: false)
        let hit = try searcher.search("青岚站备用电池的校准电压是多少", queryVector: nil).first
        #expect(hit?.segment == .page)
        #expect(hit?.loc == 3)
        #expect(hit?.excerpt?.contains("«") == true)
        let required = try #require(hit)
        let sources = Answering.sources(from: [required], text: { try? searcher.passage(ofSegment: $0) })
        #expect(sources.first?.text.contains("备用电池的电压是 47.6 伏。") == true)
    }

    @Test func aNameHitReadsTheDensestChinesePartOfALongPage() throws {
        let store = try IndexStore(directory: folder)
        let id = try store.insert(Candidate(path: "/docs/report.pdf", kind: .pdf, size: 1, mtime: 1, inode: 1, device: 1))
        let filler = String(repeating: "一般记录。", count: 90)
        let page = "青岚。" + filler + "备用电池的校准电压是 47.6 伏。" + filler
        try store.addSegment(file: id, kind: .page, modality: .text, loc: 3, text: page)
        let searcher = try Searcher(store: store, loadVectors: false)
        let question = "report 青岚站备用电池的校准电压是多少"
        let named = SearchHit(path: "/docs/report.pdf", kind: .pdf, score: 1, z: nil, gate: 0, cosine: nil,
                              keywordRank: 1, segment: .name, segmentID: 0, loc: nil, locEnd: nil, excerpt: nil,
                              modified: 1, size: 1, info: [:])
        let hits = try searcher.answerHits([named], query: question, queryVector: nil)
        let hit = try #require(hits.first)
        #expect(hit.excerpt?.contains("«") == true)
        #expect(hit.excerpt?.contains("47.6") == true)
        let sources = Answering.sources(from: hits, text: { try? searcher.passage(ofSegment: $0) }, maxCharacters: 200)
        #expect(sources.first?.text.contains("备用电池的校准电压是 47.6 伏。") == true)
    }

    @Test func halfOfAQuestionsPairsIsEnough() throws {
        let store = try IndexStore(directory: folder)
        let id = try store.insert(Candidate(path: "/docs/a.txt", kind: .doc, size: 1, mtime: 1, inode: 1, device: 1))
        try store.addSegment(file: id, kind: .chunk, modality: .text, loc: 1, text: "㐀㐁㐂㐃㐄㐅㐆")
        let searcher = try Searcher(store: store, loadVectors: false)
        // Rare characters are out of the lexicon, so retrieval falls back to overlapping bigrams: 12 pairs,
        // 6 of them in the file.
        #expect(try searcher.search("㐀㐁㐂㐃㐄㐅㐆㐇㐈㐉㐊㐋㐌", queryVector: nil).map(\.path) == ["/docs/a.txt"])
        // Across three separated runs, four of the seven independent bigram terms are in the file.
        let other = try store.insert(Candidate(path: "/docs/b.txt", kind: .doc, size: 1, mtime: 1, inode: 2, device: 1))
        try store.addSegment(file: other, kind: .chunk, modality: .text, loc: 1, text: "㐀㐁，㐃㐄㐅，㐇㐈")
        #expect(try searcher.search("㐀㐁㐋 㐃㐄㐅㐊 㐇㐈㐌㐍", queryVector: nil).map(\.path) == ["/docs/b.txt"])
    }

    @Test func aQuerySplitBetweenNameAndTextPointsAtTheText() throws {
        let store = try IndexStore(directory: folder)
        let id = try store.insert(Candidate(path: "/docs/report.pdf", kind: .pdf, size: 1, mtime: 1, inode: 1, device: 1))
        try store.addSegment(file: id, kind: .page, modality: .text, loc: 7, text: "电池")
        let searcher = try Searcher(store: store, loadVectors: false)
        let hit = try searcher.search("report 电池", queryVector: nil).first
        #expect(hit?.segment == .page)
        #expect(hit?.loc == 7)
    }

    @Test func aWordInNoFileIsFoundAtTheStartOfLongerOnes() throws {
        let store = try IndexStore(directory: folder)
        func add(_ path: String, _ text: String, kind: FileKind = .doc, segment: SegmentKind = .chunk) throws {
            let id = try store.insert(Candidate(path: path, kind: kind, size: 1, mtime: 1, inode: UInt64(path.count),
                                                device: 1))
            try store.addSegment(file: id, kind: segment, modality: .text, loc: 1, text: text)
        }
        try add("/shots/settings.png", "Model picker: Grok4 (default)", kind: .screenshot, segment: .ocr)
        try add("/notes/wiki.txt", "Read the Grokipedia page about rivers.")
        try add("/notes/pets.txt", "The cat sleeps on the sofa.")
        try add("/notes/tags.txt", "Pick a category for each photo.")
        let searcher = try Searcher(store: store, loadVectors: false)
        // "grok" is in no file as a word. While it's typed (the last word as a prefix) and once typing stops, it finds
        // the same files.
        let typing = try searcher.search("grok", queryVector: nil, prefixLast: true)
        let stopped = try searcher.search("grok", queryVector: nil)
        #expect(Set(stopped.map(\.path)) == ["/shots/settings.png", "/notes/wiki.txt"])
        #expect(Set(typing.map(\.path)) == Set(stopped.map(\.path)))
        #expect(stopped.first { $0.path == "/shots/settings.png" }?.excerpt?.contains("«Grok4»") == true)
        // Another word with it: both count.
        #expect(try searcher.search("grok rivers", queryVector: nil).map(\.path) == ["/notes/wiki.txt", "/shots/settings.png"])
        // A word that's in a file as typed stays whole: "cat" isn't "category". So do two letters.
        #expect(try searcher.search("cat", queryVector: nil).map(\.path) == ["/notes/pets.txt"])
        #expect(try searcher.search("gr", queryVector: nil).isEmpty)
    }

    @Test func garbledPageTextIsNoticed() {
        // As PDFKit reads Bengali and Arabic pages made by Quartz/WebKit (testbed/make_lang.swift).
        let glyphOrder = "বািড় ভাড়ার চিপ ধানমি ৭ নর রােডর িতন বডরেমর াট মািসক ২৫,০০০ টাকা ভাড়ায় দওয়া হেলা। ভাড়ায়া দুই মােসর"
        let bengali = "বাড়ি ভাড়ার চুক্তিপত্র। ধানমন্ডি ৭ নম্বর রোডের তিন বেডরুমের ফ্ল্যাটটি মাসিক ২৫,০০০ টাকা ভাড়ায় দেওয়া হলো।"
        let lost = "ارتفعت ا.بيعات بنسبة خمسة عشر با.ئة في الربع الثالث. زرنا مدينة البتراء ا?ثرية في جنوب ا?ردن."
        let arabic = "ارتفعت المبيعات بنسبة خمسة عشر بالمئة في الربع الثالث. زرنا مدينة البتراء الأثرية في جنوب الأردن."
        #expect(PageTextProblem.check(glyphOrder) == .glyphOrder)
        #expect(PageTextProblem.check(bengali) == nil)
        #expect(PageTextProblem.check(lost) == .lostLetters)
        #expect(PageTextProblem.check(arabic) == nil)
        #expect(PageTextProblem.check("Revenue grew 20%. See p.4?No. Done.") == nil)
    }

    @Test func schemaSevenMigratesTraditionalChineseKeywords() throws {
        let directory = folder.appendingPathComponent("schema7-\(UUID().uuidString)")
        let store = try IndexStore(directory: directory)
        let id = try store.insert(Candidate(path: "/docs/library.txt", kind: .doc, size: 1, mtime: 1, inode: 1, device: 1))
        try store.addSegment(file: id, kind: .chunk, modality: .text, loc: 1, text: "市立圖書館星期四晚上八點關門。")
        // Put the row back as schema 7 wrote it: ideographs segmented, but Traditional Chinese not folded.
        try store.db.run("UPDATE fts SET body = ?, original = NULL WHERE rowid = ?",
                         [.text("市 立 圖 書 館 星 期 四 晚 上 八 點 關 門 。"), .int(id)])
        try store.db.execute("PRAGMA user_version = 7")

        let migrated = try IndexStore(directory: directory)
        var version: Int64 = 0
        try migrated.db.query("PRAGMA user_version") { version = $0.int(0) }
        #expect(version == IndexStore.schemaVersion)
        let searcher = try Searcher(store: migrated, loadVectors: false)
        #expect(try searcher.search("图书馆晚上几点关门", queryVector: nil).map(\.path) == ["/docs/library.txt"])
    }

    @Test func schemaNineRequeuesDocumentsWithoutLosingThem() throws {
        let directory = folder.appendingPathComponent("schema9-\(UUID().uuidString)")
        let store = try IndexStore(directory: directory)
        let id = try store.insert(Candidate(path: "/docs/manual.txt", kind: .doc, size: 1, mtime: 1, inode: 1,
                                            device: 1))
        try store.addSegment(file: id, kind: .chunk, modality: .text, loc: 1, text: "备用电池的校准电压是四十七点六伏。")
        try store.db.execute("UPDATE files SET state = 'done'; PRAGMA user_version = 9")

        let migrated = try IndexStore(directory: directory)
        #expect(try migrated.pending(limit: nil).map(\.path) == ["/docs/manual.txt"])
        let searcher = try Searcher(store: migrated, loadVectors: false)
        #expect(try searcher.search("校准电压", queryVector: nil).map(\.path) == ["/docs/manual.txt"])
    }


    @Test func schemaTenScreenshotMigrationMeasuresTheOCRTextNotItsFoldedExcerpt() throws {
        let directory = folder.appendingPathComponent("schema10-shot-\(UUID().uuidString)")
        let store = try IndexStore(directory: directory)
        let id = try store.insert(Candidate(path: "/shots/screen.png", kind: .screenshot, size: 1, mtime: 1,
                                            inode: 1, device: 1))
        let text = "发票号码 QXTEST87231，付款期限是星期五。"
        try store.addSegment(file: id, kind: .ocr, modality: .none, excerpt: "发票…", text: text)
        try store.db.execute("UPDATE files SET state = 'done'; PRAGMA user_version = 10")

        let migrated = try IndexStore(directory: directory)
        #expect(try migrated.pending(limit: nil).map(\.path) == ["/shots/screen.png"])
        var reread: String?
        try migrated.db.query("""
            SELECT coalesce(fts.original, fts.body) FROM fts JOIN segments s ON s.id = fts.rowid
            WHERE s.file = ? AND s.kind = 'ocr'
            """, [.int(id)]) { reread = $0.text(0) }
        #expect(reread == text)
    }

    @Test func schemaOneMigratesToTheCurrentSchema() throws {
        // An index as schema 1 made it: SQLite's default tokenizer, text as extracted, screenshots' OCR with a vector,
        // its vectors named by the llama.cpp build.
        let built = "google/embeddinggemma-2@bfcd298 llama.cpp-b11461-metal text-q8_0+mmproj-q8_0"
        let db = try Database(path: folder.appendingPathComponent("index.sqlite").path)
        try db.execute("""
            CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE files(id INTEGER PRIMARY KEY, path TEXT NOT NULL UNIQUE, kind TEXT NOT NULL,
                size INTEGER NOT NULL, mtime REAL NOT NULL, inode INTEGER NOT NULL, device INTEGER NOT NULL,
                state TEXT NOT NULL DEFAULT 'pending', detail TEXT, info TEXT, indexed_at REAL);
            CREATE TABLE segments(id INTEGER PRIMARY KEY, file INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                kind TEXT NOT NULL, modality TEXT NOT NULL, loc REAL, loc_end REAL, excerpt TEXT, vec BLOB);
            CREATE VIRTUAL TABLE fts USING fts5(name, body, tokenize = 'porter unicode61 remove_diacritics 2');
            INSERT INTO files VALUES(1, '/d/notes.txt', 'doc', 1, 1, 1, 1, 'done', NULL, NULL, 1);
            INSERT INTO segments VALUES(1, 1, 'chunk', 'text', 1, NULL, NULL, zeroblob(1536));
            INSERT INTO fts(rowid, name, body) VALUES(1, '', 'قَالَ إِنَّ الْمَكْتَبَةَ تُغْلَقُ');
            INSERT INTO files VALUES(2, '/d/rent.pdf', 'pdf', 1, 1, 2, 1, 'done', NULL, NULL, 1);
            INSERT INTO segments VALUES(2, 2, 'page', 'text', 1, NULL, NULL, NULL);
            INSERT INTO fts(rowid, name, body) VALUES(2, '', 'বািড় ভাড়ার চিপ ধানমি ৭ নর রােডর িতন বডরেমর াট মািসক ২৫,০০০ টাকা ভাড়ায় দওয়া হেলা।');
            INSERT INTO files VALUES(4, '/d/cjk.txt', 'doc', 1, 1, 4, 1, 'done', NULL, NULL, 1);
            INSERT INTO segments VALUES(4, 4, 'chunk', 'text', 1, NULL, NULL, NULL);
            INSERT INTO fts(rowid, name, body) VALUES(4, '', '租户不得在公寓内饲养宠物,包括猫和狗。违反者将被罚款。');
            INSERT INTO files VALUES(3, '/d/shot.png', 'screenshot', 1, 1, 3, 1, 'done', NULL, NULL, 1);
            INSERT INTO segments VALUES(3, 3, 'ocr', 'text', NULL, NULL, 'Booking K7Q2LM', zeroblob(1536));
            INSERT INTO fts(rowid, name, body) VALUES(3, '', 'Booking K7Q2LM');
            INSERT INTO meta VALUES('fingerprint', '\(built) | photo140 shot280 page280 frame70/3.0s audio30.0/25.0s');
            INSERT INTO meta VALUES('vector_source', '\(built)');
            PRAGMA user_version = 1;
            """)
        let store = try IndexStore(directory: folder)
        var version: Int64 = 0
        try store.db.query("PRAGMA user_version") { version = $0.int(0) }
        #expect(version == IndexStore.schemaVersion)
        let searcher = try Searcher(store: store, loadVectors: false)
        #expect(try searcher.search("المكتبة", queryVector: nil).map(\.path) == ["/d/notes.txt"])
        // rent.pdf is read again as a picture (schema 2); cjk.txt is read again for its vector (schema 6: its prose
        // never counted before, written as it is without spaces between words). Schema 10 rechunks documents, so
        // notes.txt is pending too; schema 11 re-embeds the screenshot's OCR as its own modality. Their old rows
        // stay searchable until those passes commit.
        #expect(Set(try store.pending(limit: nil).map(\.path)) == ["/d/rent.pdf", "/d/cjk.txt", "/d/notes.txt", "/d/shot.png"])
        // Schema 3: the screenshot's words are for keyword search only.
        var vectors = -1
        try store.db.query("SELECT COUNT(vec) FROM segments WHERE kind = 'ocr'") { vectors = Int($0.int(0)) }
        #expect(vectors == 0)
        #expect(try searcher.search("K7Q2LM", queryVector: nil).map(\.path) == ["/d/shot.png"])
        // Schema 4: the vectors are named by their version, not by the llama.cpp build that made them.
        let named = "google/embeddinggemma-2@bfcd298 llama.cpp-vectors1 text-q8_0+mmproj-q8_0"
        #expect(try store.meta("vector_source") == named)
        #expect(try store.meta("fingerprint")?.hasPrefix(named + " | ") == true)
        // Schema 5 (long files finished later, `LongFilesTests`) leaves short ones as they were.
        #expect(try store.unfinishedCount() == (0, 0))
    }

    @Test func landmarkFindsThePageInPreview() {
        let pages = ["Quarterly business review\nRevenue grew in Japan and Europe.",
                     "Hiking trip to Mount Fuji\nWe took the Yoshida trail from the fifth station in Japan."]
        // A word that's on that page, preferring one that isn't on an earlier page…
        #expect(Landmark.find(page: 2, texts: pages, words: ["japan", "Yoshida"]) == "Yoshida")
        // …else any that is.
        #expect(Landmark.find(page: 2, texts: pages, words: ["japan", "bread"]) == "Japan")
        #expect(Landmark.find(page: 2, texts: pages, words: ["bread"]) == nil)
        #expect(Landmark.find(page: 1, texts: pages, words: ["japan"]) == nil)   // opens there anyway
        // Spelled as the page spells it; a word a garbled text layer lost isn't offered.
        let arabic = ["التقرير الربعي", "رحلة إلى البتراء\nزرنا مدينة البتراء الأثرية في جنوب الأردن"]
        #expect(Landmark.find(page: 2, texts: arabic, words: ["الاردن"]) == "الأردن")
        let garbled = ["التقرير الربعي", "زرنا مدينة البتراء ا?ثرية في جنوب ا?ردن"]
        #expect(Landmark.find(page: 2, texts: garbled, words: ["الاردن"]) == nil)
    }

    @Test func matchesAreFoundAsKeywordSearchFindsThemButShownAsWritten() {
        let arabic = "زرنا مدينة البتراء الأثرية في جنوب الأردن."
        let found = SearchText.matches(of: "الاردن", in: arabic).map { String(arabic[$0]) }
        #expect(found == ["الأردن"])                                     // the hamza is kept: it's how it's written
        let voweled = "إِنَّ الْمَكْتَبَةَ تُغْلَقُ"
        #expect(SearchText.matches(of: "المكتبة", in: voweled).map { String(voweled[$0]) } == ["الْمَكْتَبَةَ"])
        let bengali = "একটি বড় কুমিরের ছবি"
        #expect(SearchText.matches(of: "কুমির", in: bengali).map { String(bengali[$0]) } == ["কুমিরের"])   // never "কুমি"
        let english = "Sunday trip: day two"
        #expect(SearchText.matches(of: "day", in: english).map { String(english[$0]) } == ["day"])   // not in "Sunday"
        let turkish = String(repeating: "İ", count: 60) + " son kelime"
        #expect(SearchText.matches(of: "kelime", in: turkish).map { String(turkish[$0]) } == ["kelime"])
    }

    @Test func snippetsQuoteTheTextAsWritten() {
        let text = "قَالَ مُحَمَّدٌ إِنَّ الْمَكْتَبَةَ الْعَامَّةَ تُغْلَقُ فِي السَّاعَةِ الثَّامِنَةِ مَسَاءً يَوْمَ الْخَمِيسِ"
        let snippet = SearchText.snippet(text, terms: ["المكتبة"])
        #expect(snippet?.contains("«الْمَكْتَبَةَ»") == true)
        #expect(SearchText.snippet(text, terms: ["كلمة"]) == nil)
    }

    @Test func realArabicAbbreviationsAreNotLostLetters() {
        #expect(PageTextProblem.check("أ.د.محمد علي، أستاذ في الجامعة. د.خالد و د.سارة من شركة ذ.م.م للتجارة") == nil)
        let bullets = String(repeating: "\u{F0B7} Item one of the slide\n", count: 6)
        #expect(PageTextProblem.check(bullets) == nil)
    }
}

extension SearchTextTests {
    @Test func textSplitsIntoSentences() {
        let text = "第一句。第二句!还一句?末尾没有标点"
        let parts = SearchText.sentences(text).map { String(text[$0]) }
        #expect(parts == ["第一句。", "第二句!", "还一句?", "末尾没有标点"])
    }

    @Test func closingQuotesStayWithTheirSentence() {
        let text = "He said \u{201C}hi.\u{201D} Then left.\n\nNext para."
        let parts = SearchText.sentences(text).map { String(text[$0]) }
        #expect(parts == ["He said \u{201C}hi.\u{201D}", " Then left.\n\n", "Next para."])
    }
}

extension SearchTextTests {
    @Test func keywordSegmentRowsAreRebuiltAndCascadeWithTheirSegments() throws {
        let directory = folder.appendingPathComponent("keyword-segments-\(UUID().uuidString)")
        var fileID: Int64 = 0
        do {
            let store = try IndexStore(directory: directory)
            fileID = try store.insert(Candidate(path: "/d/answer.txt", kind: .doc, size: 1, mtime: 1, inode: 1, device: 1))
            try store.addSegment(file: fileID, kind: .chunk, modality: .none, text: "the answer words")
            var rows = 0
            try store.db.query("SELECT COUNT(*) FROM keyword_segments") { rows = Int($0.int(0)) }
            #expect(rows == 2)   // the file name row and the text chunk
            // Simulate a schema-17 index: the facts are in fts/segments, but the clustered map table does not exist yet.
            try store.db.execute("DROP TABLE keyword_segments; PRAGMA user_version = 17")
        }

        let migrated = try IndexStore(directory: directory)
        var rows = 0
        try migrated.db.query("SELECT COUNT(*) FROM keyword_segments") { rows = Int($0.int(0)) }
        #expect(rows == 2)
        #expect(try Searcher(store: migrated).search("answer words", queryVector: nil).first?.path == "/d/answer.txt")

        try migrated.delete(fileID)
        try migrated.db.query("SELECT COUNT(*) FROM keyword_segments") { rows = Int($0.int(0)) }
        #expect(rows == 0)
    }
}

extension SearchTextTests {
    @Test func aContinuousChineseSnippetStaysAroundItsMatch() {
        let text = String(repeating: "一般记录。", count: 400) + "备用电池的电压是 47.6 伏。"
        let snippet = SearchText.snippet(text, terms: ["备用", "电池", "电压"])
        #expect(snippet?.contains("«备用»") == true)
        #expect((snippet?.count ?? 1000) < 100)
    }

    @Test func ideographicWordsMatchMidSentence() {
        let text = "承租方违约时需支付违约金5000元,违约金不得抵扣租金。"
        #expect(SearchText.matches(of: "违约金", in: text).count == 2)
        #expect(SearchText.matches(of: "约金", in: text).count == 2)
        // Latin words keep their boundaries: "cat" is not in "category".
        #expect(SearchText.matches(of: "cat", in: "category cat").count == 1)
        // A digit run keeps its boundary against digits and latin letters, but not ideographs:
        // 预算20 is not in 预算2024 (the token is 2024) yet is in 预算20万 (万 is a token of its own).
        #expect(SearchText.matches(of: "预算20", in: "预算2024年").isEmpty)
        #expect(SearchText.matches(of: "预算20", in: "预算20万元").count == 1)
        // Marking tolerates inflections of mixed words the search matched by stemming: nothing strict,
        // so the word is marked as the start of the longer one -- ending before the next ideograph,
        // which is a token of its own, not part of the inflection.
        let inflected = "如何清除cookies呢"
        let marked = SearchText.matches(of: "清除cookie", in: inflected)
        #expect(marked.count == 1)
        #expect(marked.first.map { String(inflected[$0]) } == "清除cookies")
        // Inflectional endings are marked for latin words too (cookie hits cookies by stemming), but only
        // true endings: cat is neither in category nor in cattle, however the hit came about.
        #expect(SearchText.matches(of: "cookie", in: "cookies").count == 1)
        #expect(SearchText.matches(of: "play", in: "playing").count == 1)
        #expect(SearchText.matches(of: "cat", in: "category").isEmpty)
        #expect(SearchText.matches(of: "cat", in: "cattle").isEmpty)
        #expect(SearchText.matches(of: "cat", in: "cat category").count == 1)
    }
}

extension SearchTextTests {
    @Test func aPhrasePrefixGoesOutsideTheQuotes() {
        // Inside the quotes FTS5's tokenizer drops the star and the search requires the exact token.
        #expect(Searcher.patterns(["预算20"], prefixLast: true) == ["\"预 算 20\"*"])
        #expect(Searcher.patterns(["高筋面粉"], prefixLast: true) == ["\"高 筋 面 粉\"*"])
        #expect(Searcher.patterns(["milk"], prefixLast: true) == ["\"milk\"*"])
    }
}



