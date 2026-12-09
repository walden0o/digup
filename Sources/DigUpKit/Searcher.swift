import Foundation

public struct SearchHit: Sendable {
    public let path: String
    public let kind: FileKind
    public let score: Double          // fused rank score, for ordering only
    public let z: Double?             // how far the best segment stands out for this query (`Searcher.meaning`)
    public let gate: Double           // the z a hit needed this search (scaled down in small indexes: `search`)
    public let cosine: Double?
    public let keywordRank: Int?      // 1-based rank among keyword matches
    public let segment: SegmentKind
    /// The segment the hit points at (its text is `Searcher.text(ofSegment:)`).
    public let segmentID: Int64
    public let loc: Double?           // PDF page, or seconds into audio/video
    public let locEnd: Double?
    public let excerpt: String?
    /// The file's modification date (seconds since 1970), and what indexing learned about it: "width", "height",
    /// "taken", "pages", "duration"… (see `Indexer`).
    public let modified: Double
    public let size: Int64
    public let info: [String: String]
    /// Code: the line to open at, in the stretch (`loc`…`locEnd`): where the name looked up is defined, or the first
    /// line with the query's words. Nil: the stretch's first line.
    public var focus: Double? = nil
}

#if !canImport(Accelerate)
/// Raw pointers for one row-partitioned vector scan. `@unchecked` is sound here because `concurrentPerform` returns
/// before the enclosing `withUnsafeBufferPointer` scopes end, and each worker writes a disjoint range of scores.
private struct VectorScoringContext: @unchecked Sendable {
    let matrix: UnsafeMutablePointer<Float16>
    let query: UnsafePointer<Float>
    let scores: UnsafeMutablePointer<Float>
}

private struct VectorBatchScoringContext: @unchecked Sendable {
    let matrix: UnsafeMutablePointer<Float16>
    let queries: UnsafePointer<Float>
    let queryCount: Int
    let scores: UnsafeMutablePointer<Float>
}

#endif

private struct Int8BatchScoringContext: @unchecked Sendable {
    let matrix: UnsafePointer<Int8>
    let queries: UnsafePointer<Int8>
    let querySums: UnsafePointer<Int32>
    let queryScales: UnsafePointer<Float>
    let queryCount: Int
    let scores: UnsafeMutablePointer<Float>
}

private struct InitialScanComplete: Error {}

/// One vector scan running beside independent SQLite keyword work. `@unchecked` is sound here because only the
/// worker writes the results, the caller reads them after `wait()`, and the matrix/arrays are immutable meanwhile.
private final class MeaningWork: @unchecked Sendable {
    let matrix: VectorStorage?
    let quantizedMatrix: MappedBytes?
    let rows: Int
    let query: [Float]
    let modality: [Modality]
    let setsScale: [Bool]
    let workerLimit: Int
    let useInt8: Bool
    var scores: [Float] = []
    var meaning: [Double] = []
    var calibration: (meanBySlot: [Double], mean: Double, deviation: Double)?

    init(matrix: VectorStorage?, quantizedMatrix: MappedBytes?, rows: Int, query: [Float], modality: [Modality],
         setsScale: [Bool], workerLimit: Int, useInt8: Bool) {
        self.matrix = matrix
        self.quantizedMatrix = quantizedMatrix
        self.rows = rows
        self.query = query
        self.modality = modality
        self.setsScale = setsScale
        self.workerLimit = workerLimit
        self.useInt8 = useInt8
    }

    func run() {
        if useInt8, let quantizedMatrix {
            scores = [Float](repeating: -.infinity, count: rows)
            Searcher.scoreMaximumInt8(rows: rows, quantizedMatrix: quantizedMatrix,
                                      queries: query, queryCount: 1, into: &scores)
        } else {
            scores = Searcher.score(matrix: matrix, rows: rows, query: query, workerLimit: workerLimit)
        }
        let calibration = Searcher.meaningScale(scores, modality, setsScale: setsScale)
        self.calibration = calibration
        meaning = Searcher.meaning(scores, modality, scale: calibration)
    }
}

/// Hybrid search: meaning (EmbeddingGemma's vectors) + words (FTS5).
///
/// Meaning is the model's cosine similarity, put on one scale per query (`meaning`): every vector is scored anyway, so
/// the distribution comes for free, and only segments that stand out (`zGate`) count as meaning matches. That also
/// gives an honest "nothing found". Words rescue what a vector can't hold exactly: codes, IDs and names.
public final class Searcher {
    let store: IndexStore
    var matrix: VectorStorage?   // rows × 768 float16, row-major
    private var quantizedMatrix: MappedBytes?   // same rows as packed persistent SQ8, when the store has them
    var rowFile: [Int64] = []
    var rowSegment: [Int64] = []
    var rowModality: [Modality] = []
    /// False for the vectors the later pass adds (`Indexer.finishLongFiles`): scored, but they don't set the scale.
    private var rowSetsScale: [Bool] = []
    /// K-means representatives derived from the loaded matrix, cleared with it. A long document's clustering cost is
    /// paid once per loaded vector generation rather than on every repeated Find Similar.
    private var similarRepresentatives: [Int64: [Float]] = [:]
    private struct KeywordSegmentMap {
        var ids: [Int64] = []
        var files: [Int64] = []
        var kinds: [SegmentKind] = []
        var directFiles: [Int64] = []
        var directKinds: [SegmentKind?] = []

        mutating func finish() {
            guard let last = ids.last, last <= Int64(ids.count * 4 + 1024), last <= 10_000_000 else { return }
            let count = Int(last) + 1
            directFiles = [Int64](repeating: -1, count: count)
            directKinds = [SegmentKind?](repeating: nil, count: count)
            for index in ids.indices {
                let id = Int(ids[index])
                directFiles[id] = files[index]
                directKinds[id] = kinds[index]
            }
        }

        /// Greatest FTS rowid belonging to any of `files`. FTS scans can then stop at that rowid: it is an exact
        /// upper bound for every segment that can pass coverage, not an approximate cutoff.
        func maximumID(for files: Set<Int64>) -> Int64? {
            var maximum: Int64?
            for index in ids.indices where files.contains(self.files[index]) {
                maximum = max(maximum ?? 0, ids[index])
            }
            return maximum
        }

        func lookup(_ id: Int64) -> (file: Int64, kind: SegmentKind)? {
            if !directFiles.isEmpty {
                guard id >= 0, id < Int64(directFiles.count) else { return nil }
                let index = Int(id)
                guard let kind = directKinds[index] else { return nil }
                return (directFiles[index], kind)
            }
            var low = 0, high = ids.count
            while low < high {
                let middle = (low + high) / 2
                if ids[middle] == id { return (files[middle], kinds[middle]) }
                if ids[middle] < id { low = middle + 1 } else { high = middle }
            }
            return nil
        }
    }
    private var cachedKeywordSegments: (generation: Int64, map: KeywordSegmentMap)?
    private var fileKind: [Int64: FileKind]?
    /// Hidden kill switch for the approximate persistent-SQ8 path. The old similar-only name is still honored
    /// because it was useful for field comparisons while the feature was staged.
    private static var int8CoarseEnabled: Bool {
        ProcessInfo.processInfo.environment["DIGUP_VECTOR_INT8"] != "0"
            && ProcessInfo.processInfo.environment["DIGUP_SIMILAR_INT8"] != "0"
    }

    public private(set) var vectorSource: String?
    /// False after `releaseVectors()` (or `loadVectors: false`): keyword search still works, and the next search with
    /// a query vector loads them again.
    public private(set) var vectorsLoaded = false

    public var vectorCount: Int { rowFile.count }

    /// This is the code index's searcher (`IndexStore.codeFile`): names are looked up as names (`CodeLookup`).
    public var isCode: Bool { store.file.lastPathComponent == IndexStore.codeFile }

    /// With `loadVectors: false` only keyword search is ready; vectors load on the first meaning search. The app
    /// uses that to stay small while idle: 20k vectors are ~30 MB.
    public init(store: IndexStore, loadVectors: Bool = true) throws {
        self.store = store
        if loadVectors { try reload() } else { try reloadFiles() }
    }

    /// Reads the files and all vectors again (after indexing added some).
    public func reload() throws {
        releaseVectors()
        try reloadFiles()
        let generation = try store.vectorGeneration()
        if let stored = VectorFileStore.load(from: store, generation: generation) {
            matrix = stored.matrix
            quantizedMatrix = stored.quantized
            rowSegment = stored.rowSegment
            rowFile = stored.rowFile
            rowModality = stored.rowModality
            rowSetsScale = stored.rowSetsScale
            vectorsLoaded = true
            if stored.quantized == nil, (try? store.hasVectorJobs()) == false {
                try? VectorFileStore.writeSnapshot(to: store, generation: generation, matrix: stored.matrix,
                                                   rowSegment: stored.rowSegment, rowFile: stored.rowFile,
                                                   rowModality: stored.rowModality, rowSetsScale: stored.rowSetsScale)
            }
            return
        }
        if let cached = VectorCache.load(from: store, generation: generation) {
            matrix = cached.matrix
            rowSegment = cached.rowSegment
            rowFile = cached.rowFile
            rowModality = cached.rowModality
            rowSetsScale = cached.rowSetsScale
            vectorsLoaded = true
            // Version-2 caches are only a compatibility bridge now. Convert an idle one once so later vectors can
            // append to the store; while indexing is still producing vectors, wait rather than copy a soon-stale matrix.
            if (try? store.hasVectorJobs()) == false {
                try? VectorFileStore.writeSnapshot(to: store, generation: generation, matrix: cached.matrix,
                                                   rowSegment: cached.rowSegment, rowFile: cached.rowFile,
                                                   rowModality: cached.rowModality, rowSetsScale: cached.rowSetsScale)
            }
            return
        }
        var rows = 0
        try store.db.query("SELECT COUNT(*) FROM segments WHERE vec IS NOT NULL") { rows = Int($0.int(0)) }
        guard let matrix = VectorStorage(rows: rows) else {
            vectorsLoaded = true   // nothing to load
            return
        }
        let rowBytes = Vectors.dimension * MemoryLayout<Float16>.stride
        let steps = IndexOptions()
        try store.db.query("""
            SELECT s.id, s.file, s.modality, s.vec, s.kind, s.loc, f.kind, CAST(json_extract(f.info, '$.pages') AS INTEGER)
            FROM segments s JOIN files f ON f.id = s.file WHERE s.vec IS NOT NULL ORDER BY s.id
            """) { row in
            guard rowFile.count < rows,
                  row.copyBlob(3, to: matrix.halves + rowFile.count * Vectors.dimension, bytes: rowBytes)
            else { return }
            rowSegment.append(row.int(0))
            rowFile.append(row.int(1))
            rowModality.append(Modality(rawValue: row.text(2) ?? "") ?? .none)
            // Past the first step of a long PDF (its pages) or document (its chunks).
            let (kind, place) = (row.text(4), row.isNull(5) ? 0 : Int(row.double(5)))
            let later = row.text(6) == "pdf"
                ? kind != SegmentKind.chunk.rawValue && Int(row.int(7)) > steps.bigPDFPages && place > steps.pdfStep
                : kind == SegmentKind.chunk.rawValue && place > steps.docStep
            rowSetsScale.append(!later)
        }
        self.matrix = matrix
        vectorsLoaded = true
        // Indexing may have committed vectors while this scan ran. Only snapshot an unchanged, fully embedded
        // generation; the next reload then maps the file instead of copying every SQLite blob again. Writing a large
        // cache whose queued vectors are about to obsolete it would cost more than it saves.
        if rowFile.count == rows, (try? store.vectorGeneration()) == generation,
           (try? store.hasVectorJobs()) == false {
            try? VectorFileStore.writeSnapshot(to: store, generation: generation, matrix: matrix,
                                               rowSegment: rowSegment, rowFile: rowFile,
                                               rowModality: rowModality, rowSetsScale: rowSetsScale)
        }
    }

    /// Frees the vectors' memory; keyword search keeps working.
    public func releaseVectors() {
        matrix = nil
        rowFile = []
        rowSegment = []
        rowModality = []
        rowSetsScale = []
        similarRepresentatives = [:]
        quantizedMatrix = nil
        vectorsLoaded = false
    }

    private func reloadFiles() throws {
        fileKind = nil
        vectorSource = try store.meta("vector_source")
    }

    private func keywordSegmentKind(_ text: UnsafePointer<CChar>?) -> SegmentKind {
        guard let text else { return .name }
        switch text[0] {
        case 110: return .name        // name
        case 105: return .image       // image
        case 111: return .ocr         // ocr
        case 112: return text[4] == 95 ? .pageImage : .page
        case 99: return text[1] == 104 ? .chunk : .cells
        case 97: return .audio
        case 102: return .frame
        case 108: return .lines
        default: return SegmentKind(rawValue: String(cString: text)) ?? .name
        }
    }

    /// Segment IDs to their files and kinds, cached by a trigger-maintained generation. Keyword coverage has to look
    /// up every broad-term FTS hit; joining `segments` for each one costs several times more than reading the FTS
    /// posting list itself. The generation makes writes from another indexing process invalidate the map.
    private func keywordSegments() throws -> KeywordSegmentMap {
        let generation = try store.segmentGeneration()
        if let cachedKeywordSegments, cachedKeywordSegments.generation == generation {
            return cachedKeywordSegments.map
        }
        var map = KeywordSegmentMap()
        // Only segments present in FTS can ever be returned by the keyword scans. Reading those rows directly keeps
        // the first broad query fast when most chunks are vector-only.
        try store.db.query("""
            SELECT segment, file, kind FROM keyword_segments ORDER BY segment
            """) { row in
            map.ids.append(row.int(0))
            map.files.append(row.int(1))
            map.kinds.append(keywordSegmentKind(row.textCString(2)))
        }
        map.finish()
        cachedKeywordSegments = (generation, map)
        return map
    }

    /// File kinds are needed only once a search filters or scores by kind. Loading them lazily keeps a large library's
    /// vector-cache reload in the millisecond range instead of walking every file row before the first keystroke.
    private func fileKinds() throws -> [Int64: FileKind] {
        if let fileKind { return fileKind }
        var kinds: [Int64: FileKind] = [:]
        try store.db.query("SELECT id, kind FROM files") { row in
            kinds[row.int(0)] = FileKind(rawValue: row.text(1) ?? "")
        }
        fileKind = kinds
        return kinds
    }

    private struct FileDetails {
        var path = "", kind = FileKind.doc, modified = 0.0, size: Int64 = 0, info: [String: String] = [:]
    }

    private struct SegmentDetails {
        var kind = SegmentKind.name
        var loc: Double?
        var locEnd: Double?
        var excerpt: String?
    }

    /// File rows for one result page in one query. IDs are SQLite rowids already in the index, never query text.
    private func fileDetails(_ ids: [Int64]) throws -> [Int64: FileDetails] {
        guard !ids.isEmpty else { return [:] }
        var out: [Int64: FileDetails] = [:]
        let list = ids.map(String.init).joined(separator: ",")
        try store.db.query("SELECT id, path, kind, mtime, size, info FROM files WHERE id IN (\(list))") { row in
            var details = FileDetails()
            details.path = row.text(1) ?? ""
            details.kind = FileKind(rawValue: row.text(2) ?? "") ?? .doc
            details.modified = row.double(3)
            details.size = row.int(4)
            if let json = row.text(5)?.data(using: .utf8) {
                details.info = (try? JSONSerialization.jsonObject(with: json) as? [String: String]) ?? [:]
            }
            out[row.int(0)] = details
        }
        return out
    }

    /// Segment rows for one result page in one query, including keyword segments a hit may borrow its quote from.
    private func segmentDetails(_ ids: [Int64]) throws -> [Int64: SegmentDetails] {
        guard !ids.isEmpty else { return [:] }
        var out: [Int64: SegmentDetails] = [:]
        let list = ids.map(String.init).joined(separator: ",")
        try store.db.query("SELECT id, kind, loc, loc_end, excerpt FROM segments WHERE id IN (\(list))") { row in
            var details = SegmentDetails()
            details.kind = SegmentKind(rawValue: row.text(1) ?? "") ?? .name
            details.loc = row.isNull(2) ? nil : row.double(2)
            details.locEnd = row.isNull(3) ? nil : row.double(3)
            details.excerpt = row.text(4)
            out[row.int(0)] = details
        }
        return out
    }

    /// How much finding the query's words counts against meaning (`search`). Code's words count for less: they're
    /// everywhere in code ("app", "running", "location"), and a stretch that shares a few of them beat the one that
    /// does what the query says (2026-10-09, the real-code eval of 27 queries over DigUp, Sparkle and llama.cpp: 18 → 20
    /// found first, the top 5 unchanged; the synthetic code eval 40 → 41 of 41; 1.5 changed nothing, 0.5 lost the top 5).
    public static let wordWeight = 2.0
    public static let codeWordWeight = 1.0

    public func search(_ text: String, queryVector: [Float]?, kinds: Set<FileKind>? = nil, limit: Int = 20,
                       zGate: Double = 2.0, wordWeight: Double? = nil, prefixLast: Bool = false) throws -> [SearchHit] {
        let wordWeight = wordWeight ?? (isCode ? Self.codeWordWeight : Self.wordWeight)
        if queryVector != nil, !vectorsLoaded { try reload() }
        let (terms, identifier, groups, snippetTerms, paired) = try queryWords(text, prefixLast: prefixLast)
        let patterns = groups.flatMap { $0 }
        var meaningResult: (scores: [Float], meaning: [Double],
                            calibration: (meanBySlot: [Double], mean: Double, deviation: Double), coarse: Bool)?
        var meaningWork: (work: MeaningWork, item: DispatchWorkItem)?
        let useInt8 = rowFile.count >= 50_000 && quantizedMatrix != nil
            && Self.int8CoarseEnabled
        if !patterns.isEmpty, rowFile.count >= 4096, let query = queryVector, query.count == Vectors.dimension {
            let work = MeaningWork(matrix: matrix, quantizedMatrix: quantizedMatrix, rows: rowFile.count, query: query,
                                   modality: rowModality, setsScale: rowSetsScale,
                                   workerLimit: max(1, ProcessInfo.processInfo.activeProcessorCount - 1),
                                   useInt8: useInt8)
            let item = DispatchWorkItem { work.run() }
            DispatchQueue.global().async(execute: item)
            meaningWork = (work, item)
        }
        let filteredKinds = kinds == nil ? nil : try fileKinds()
        let allowed = { (file: Int64) -> Bool in kinds == nil || filteredKinds?[file].map { kinds!.contains($0) } ?? false }

        // Meaning: score every vector on this query's scale (`meaning`), keep each file's best segment. For a
        // screenshot this is also the late fusion of its picture and OCR vectors: calibrated separately by modality,
        // then the better one represents the file.
        var best: [Int64: (z: Double, cosine: Double, row: Int)] = [:]

        // Words: FTS5 with Porter stemming over file names, folder names, OCR, page and document text. A name from code
        // ("quantize_row_q8_0_ref") is matched as one phrase, as it's written.
        var words: [(file: Int64, segment: Int64, snippet: String?)] = []
        var coverage: [Int64: Double] = [:]   // IDF-weighted share for ranking
        var coverageShare: [Int64: Double] = [:]   // unweighted share for the recall gate, as before IDF weighting
        var nameCoverage: [Int64: Double] = [:]   // unweighted share of the query found in the file's own name
        var proximity: [Int64: Double] = [:]  // how tightly those words cluster in the best keyword segment
        var bm25Best: [Int64: Double] = [:]   // FTS5's bm25 is negative: lower is a stronger keyword match
        let termPieces = paired ? [] : terms.map(SearchText.ftsPieces)
        if !patterns.isEmpty {
            var seen: [Int64: Int] = [:]   // file → its place in `words`
            var namesOnly = Set<Int64>()
            let whole = groups.filter { $0.count == 1 }.map { $0[0] }
            // A name that has a word of the query as typed is a match in itself and keeps the hit.
            func nameHasWhole(_ segment: Int64) throws -> Bool {
                guard !whole.isEmpty else { return false }
                var found = false
                try store.db.query("SELECT 1 FROM fts WHERE fts MATCH ? AND rowid = ?",
                                   [.text("name : (\(whole.joined(separator: " OR ")))"), .int(segment)]) { _ in
                    found = true
                }
                return found
            }
            let initialSegmentMap = try keywordSegments()
            // With a usable meaning vector, bm25 is only a tie-break after coverage and cosine re-ranking. Scanning
            // the first rows instead of sorting every broad hit is a deliberate approximation; exact/code lookups
            // stay ordered because keyword rank is their primary signal. Keyword-only searches keep the old ordering.
            let exactLookup = Self.isLookup(terms) || identifier != nil
            var rankedInitial = queryVector?.count != Vectors.dimension || exactLookup
            if !rankedInitial {
                // While vectors are absent or still queued there is no semantic score that can recover a strong
                // keyword file crowded out of the first hundred, so those transitional indexes keep bm25 ordering.
                // Only hybrid queries pay for this existence check; pure keyword and exact lookups never need it.
                let vectorsComplete = !rowFile.isEmpty && (try? store.hasVectorJobs()) == false
                rankedInitial = !vectorsComplete
            }
            let initialSQL = """
                SELECT fts.rowid, snippet(fts, 1, '«', '»', '…', 12), fts.original, fts.body,
                       bm25(fts, 3.0, 1.0) FROM fts
                WHERE fts MATCH ?\(rankedInitial ? " ORDER BY bm25(fts, 3.0, 1.0)" : "") LIMIT 1000
                """
            var unseenAfterFull = 0
            var sawNameRow = false
            do {
                try store.db.query(initialSQL, [.text(patterns.joined(separator: " OR "))]) { row in
                    let segmentID = row.int(0)
                    guard let segment = initialSegmentMap.lookup(segmentID) else { return }
                    let file = segment.file
                    guard allowed(file) else { return }
                    let rowBM25 = row.double(4)
                    let previousBM25 = bm25Best[file] ?? .infinity
                    bm25Best[file] = min(previousBM25, rowBM25)
                    // Files past the first hundred keyword hits never enter `words`, so they can't pass coverage or use
                    // a proximity bonus. Scan only a small horizon past that point: rows for a file already in `words`
                    // can still improve its page choice. New files can't enter coverage there; skipping long runs of
                    // them only gives up their small bm25 tie-break, a deliberate unordered-hybrid approximation.
                    // Only the unordered hybrid scan stops early: an ordered scan has already paid to sort every hit.
                    if seen[file] == nil && words.count >= 100 {
                        unseenAfterFull += 1
                        if !rankedInitial && unseenAfterFull >= 50 { throw InitialScanComplete() }
                        return
                    }
                    unseenAfterFull = 0
                    if let body = row.text(3), !termPieces.isEmpty,
                       let closeness = Self.proximity(of: termPieces, in: body) {
                        proximity[file] = max(proximity[file] ?? 0, closeness)
                    }
                    let isName = segment.kind == .name
                    sawNameRow = sawNameRow || isName
                    // Pairs of characters are often in a file's name too, which then ranks first; a question is answered
                    // by the file's text, so a name matched by pairs gives way to the file's best matching text.
                    if let place = seen[file] {
                        // Unordered scans can meet a weak page of a PDF before its stronger one. Keep the strongest
                        // scanned segment as the file's keyword location even though rows no longer arrive in rank order.
                        if rowBM25 < previousBM25 {
                            let snippet = row.text(2).flatMap { SearchText.snippet($0, terms: snippetTerms) } ?? row.text(1)
                            words[place] = (file, segmentID, snippet)
                            if paired {
                                if isName {
                                    if try !nameHasWhole(segmentID) { namesOnly.insert(file) } else { namesOnly.remove(file) }
                                } else {
                                    namesOnly.remove(file)
                                }
                            }
                        }
                        guard paired, !isName, namesOnly.remove(file) != nil else { return }
                        let snippet = row.text(2).flatMap { SearchText.snippet($0, terms: snippetTerms) } ?? row.text(1)
                        words[place] = (file, segmentID, snippet)
                        return
                    }
                    guard words.count < 100 else { return }
                    // Text that normalizing changed is quoted as it's written (with its hamza, harakat, joiners).
                    let snippet = row.text(2).flatMap { SearchText.snippet($0, terms: snippetTerms) } ?? row.text(1)
                    seen[file] = words.count
                    if paired, isName, try !nameHasWhole(segmentID) { namesOnly.insert(file) }
                    words.append((file, segmentID, snippet))
                }
            } catch is InitialScanComplete {}
            if !words.isEmpty {
                // Counted, then divided once: adding 1/12 six times comes to just under the half a file needs.
                // All patterns go in one compound statement: a long Chinese question otherwise costs one FTS query
                // for every pair of characters, before a single result can be assembled.
                var patternsFlat: [(group: Int, pattern: String)] = []
                for (group, alternatives) in groups.enumerated() {
                    for pattern in alternatives { patternsFlat.append((group, pattern)) }
                }
                var matched: [Int64: Set<Int>] = [:]   // file → flat patterns it has
                var matchedSegments: [Int64: (file: Int64, kind: String, groups: Set<Int>)] = [:]
                let segmentMap = try keywordSegments()
                let candidateFiles = Set(words.map(\.file))
                // Read only the posting lists here. Filtering by file in SQL made SQLite look up every matching
                // row in `segments`; for a broad term that join costs several times more than the FTS scan. The
                // rowid ceiling is exact: every segment of every candidate file is at or below their greatest rowid.
                let coverageCeiling = segmentMap.maximumID(for: candidateFiles) ?? 0
                // SQLite caps compound SELECTs, so very long queries go in batches; a normal question is one statement.
                for batchStart in stride(from: 0, to: patternsFlat.count, by: 100) {
                    let batch = Array(patternsFlat[batchStart..<min(batchStart + 100, patternsFlat.count)])
                    let matches = batch.enumerated().map { index, _ in
                        "SELECT \(batchStart + index) AS pattern, rowid AS segment FROM fts WHERE fts MATCH ? AND rowid <= ?"
                    }.joined(separator: " UNION ALL ")
                    let bindings: [SQLValue] = batch.flatMap { [.text($0.pattern), .int(coverageCeiling)] }
                    try store.db.query("""
                        SELECT matches.pattern, matches.segment FROM (\(matches)) matches
                        """, bindings) { row in
                        let flat = Int(row.int(0))
                        let segment = row.int(1)
                        guard let details = segmentMap.lookup(segment), candidateFiles.contains(details.file) else { return }
                        matched[details.file, default: []].insert(flat)
                        var entry = matchedSegments[segment] ?? (details.file, details.kind.rawValue, [])
                        entry.groups.insert(patternsFlat[flat].group)
                        matchedSegments[segment] = entry
                    }
                }
                let groupIDF = try inverseDocumentFrequency(of: groups)
                let weightTotal = groupIDF.reduce(0, +)
                for (file, flat) in matched {
                    var counts = Array(repeating: 0, count: groups.count)
                    for index in flat { counts[patternsFlat[index].group] += 1 }
                    coverageShare[file] = zip(counts, groups).map { Double($0) / Double($1.count) }.reduce(0, +)
                        / Double(groups.count)
                    coverage[file] = zip(counts, groups.indices).map { count, group in
                        Double(count) / Double(groups[group].count) * groupIDF[group]
                    }.reduce(0, +) / max(weightTotal, .leastNonzeroMagnitude)
                }
                // Short lookups are often navigational: the word is the file's subject because it is in the file's
                // own name, not merely somewhere in the folder path or body. The unconstrained scan above cannot
                // tell those apart, so scan the name column once more. Long natural-language questions and searches
                // whose first thousand matches include no name row skip this extra posting-list scan.
                if groups.count <= 4 && sawNameRow {
                    var nameMatched: [Int64: Set<Int>] = [:]
                    for batchStart in stride(from: 0, to: patternsFlat.count, by: 100) {
                        let batch = Array(patternsFlat[batchStart..<min(batchStart + 100, patternsFlat.count)])
                        let matches = batch.enumerated().map { index, _ in
                            "SELECT \(batchStart + index) AS pattern, rowid AS segment FROM fts WHERE fts MATCH ? AND rowid <= ?"
                        }.joined(separator: " UNION ALL ")
                        let bindings: [SQLValue] = batch.flatMap {
                            [.text("name : (\($0.pattern))"), .int(coverageCeiling)]
                        }
                        try store.db.query("""
                            SELECT matches.pattern, matches.segment FROM (\(matches)) matches
                            """, bindings) { row in
                            let flat = Int(row.int(0))
                            let segment = row.int(1)
                            guard let details = segmentMap.lookup(segment), details.kind == .name,
                                  candidateFiles.contains(details.file) else { return }
                            nameMatched[details.file, default: []].insert(flat)
                        }
                    }
                    for (file, flat) in nameMatched {
                        var counts = Array(repeating: 0, count: groups.count)
                        for index in flat { counts[patternsFlat[index].group] += 1 }
                        nameCoverage[file] = zip(counts, groups).map { Double($0) / Double($1.count) }.reduce(0, +)
                            / Double(groups.count)
                    }
                }
                // A short file name often wins bm25 even when the answer is in the text. Keep a real name lookup,
                // but point broader questions at the densest non-name segment that has at least half the term groups.
                for index in words.indices
                    where matchedSegments[words[index].segment]?.kind == SegmentKind.name.rawValue {
                    if matchedSegments[words[index].segment]?.groups.count == groups.count { continue }
                    let file = words[index].file
                    let alternatives = matchedSegments.filter { _, entry in
                        entry.file == file && entry.kind != SegmentKind.name.rawValue
                            && entry.groups.count * 2 >= groups.count
                    }
                    guard let best = alternatives.max(by: {
                        $0.value.groups.count != $1.value.groups.count
                            ? $0.value.groups.count < $1.value.groups.count : $0.key > $1.key
                    }) else { continue }
                    var replacement: String?
                    try store.db.query("""
                        SELECT snippet(fts, 1, '«', '»', '…', 12), fts.original FROM fts
                        WHERE rowid = ? AND fts MATCH ?
                        """, [.int(best.key), .text(patterns.joined(separator: " OR "))]) { row in
                        replacement = row.text(1).flatMap { SearchText.snippet($0, terms: snippetTerms) } ?? row.text(0)
                    }
                    words[index] = (file, best.key, replacement)
                }
            }
        }

        if let meaningWork {
            meaningWork.item.wait()
            if let calibration = meaningWork.work.calibration {
                meaningResult = (meaningWork.work.scores, meaningWork.work.meaning, calibration, meaningWork.work.useInt8)
            }
        } else if let query = queryVector, query.count == Vectors.dimension, !rowFile.isEmpty {
            var scores: [Float]
            if useInt8, let quantizedMatrix {
                scores = [Float](repeating: -.infinity, count: rowFile.count)
                Self.scoreMaximumInt8(rows: rowFile.count, quantizedMatrix: quantizedMatrix,
                                      queries: query, queryCount: 1, into: &scores)
            } else {
                scores = Self.score(matrix: matrix, rows: rowFile.count, query: query)
            }
            let calibration = Self.meaningScale(scores, rowModality, setsScale: rowSetsScale)
            meaningResult = (scores, Self.meaning(scores, rowModality, scale: calibration), calibration, useInt8)
        }
        if let meaningResult {
            let scores = meaningResult.scores
            let meaning = meaningResult.meaning
            let unfiltered = kinds == nil
            if meaningResult.coarse, let matrix, let query = queryVector {
                // A one-query scan can be crowded by near-duplicate rows, so keep a wider candidate set than the
                // multi-centroid similar scan. The fp16 rerank is still small beside the full coarse scan.
                let candidateRows = topRowsByZ(count: max(limit * 25, 500),
                                               include: { unfiltered || allowed(rowFile[$0]) },
                                               zAt: { meaning[$0] })
                let exact = exactMaximumScores(of: candidateRows, queries: query, queryCount: 1,
                                               matrix: matrix)
                for (index, row) in candidateRows.enumerated() {
                    let value = Double(exact[index])
                        - meaningResult.calibration.meanBySlot[Self.modalitySlot(rowModality[row])]
                    let z = (value - meaningResult.calibration.mean) / meaningResult.calibration.deviation
                    let file = rowFile[row]
                    if z > (best[file]?.z ?? -.infinity)
                        || (z == best[file]?.z && row < (best[file]?.row ?? .max)) {
                        best[file] = (z, Double(exact[index]), row)
                    }
                }
            } else {
                // Rows come in segment order, so a file's vectors are usually contiguous. Carry the current file's best
                // in locals and touch the dictionary only when the file changes; non-contiguous rows still merge through it.
                var currentFile: Int64?
                var current: (z: Double, cosine: Double, row: Int)?
                func storeCurrent() {
                    if let currentFile, let current { best[currentFile] = current }
                }
                for row in 0..<scores.count {
                    let file = rowFile[row]
                    guard unfiltered || allowed(file) else { continue }
                    if file != currentFile {
                        storeCurrent()
                        currentFile = file
                        current = best[file]
                    }
                    let z = meaning[row]
                    if z > (current?.z ?? -.infinity) { current = (z, Double(scores[row]), row) }
                }
                storeCurrent()
            }
        }

        // A file qualifies by standing out in meaning, or by containing at least half of the query's words.
        // Score: meaning z + a bonus that grows with word coverage, + 1 for the kind the query asks for.
        // One common word can't beat a strong meaning match; all the words of an exact lookup usually do. The same
        // words in the file's own name count much more than in its body or folder: a short lookup is then usually a
        // navigation to that file, not a request for every document that discusses the word. Its fourth power keeps
        // one word of a multi-word query a hint; the strong signal is the whole query in the name.
        // (This beat reciprocal-rank fusion on both evals, 2026-10-07: R@1 0.88 vs 0.73 synthetic, 0.86 vs 0.82 real.)
        let lookup = Self.isLookup(terms) || identifier != nil
        let (meaningWeight, wordsWeight) = lookup ? (0.5, wordWeight * 2) : (1, wordWeight)
        let hinted = Self.kindHints(text)
        // A z-score is bounded by the sample: the most a row can stand out in n rows is (n-1)/√n, so in a small
        // index nothing can ever reach the gate (n = 3 caps z at 1.2 and the best answer to any query was hidden).
        // The gate scales down with the index, to nothing below a handful of rows; past a few dozen rows the
        // bound is above the gate and nothing changes.
        let zBound = (Double(rowFile.count) - 1) / Double(rowFile.count).squareRoot()
        let gate = min(zGate, 0.8 * max(zBound, 0))
        var candidates = Set(best.filter { $0.value.z >= gate }.keys)
        for (file, share) in coverageShare where share >= 0.5 - 1e-9 { candidates.insert(file) }   // exactly half
        // bm25 is only comparable inside one query's candidate set, so min-max normalize it there. The strongest
        // keyword match gets 1 and the weakest 0; with no spread it carries no extra information. It stays a small
        // tie-break: at 0.1× the keyword weight it put short near-duplicates ahead of traditional-language answers.
        let bm25Normalized = Self.normalizedBM25(bm25Best, candidates: candidates)
        var scored: [Int64: Double] = [:]
        for file in candidates {
            var score = meaningWeight * max(best[file]?.z ?? 0, 0) + wordsWeight * pow(coverage[file] ?? 0, 1.5)
            score += wordsWeight * 5 * pow(nameCoverage[file] ?? 0, 4)
            score += wordsWeight * 0.025 * (bm25Normalized[file] ?? 0)
            if let closeness = proximity[file] { score += wordsWeight * 0.3 * closeness * (coverage[file] ?? 0) }
            if !hinted.isEmpty, let kind = try fileKinds()[file], hinted.contains(kind) { score += 1 }
            scored[file] = score
        }

        let wordRank = Dictionary(words.enumerated().map { ($0.element.file, ($0.offset + 1, $0.element)) },
                                  uniquingKeysWith: { first, _ in first })
        var selected: [(file: Int64, score: Double,
                        semantic: (z: Double, cosine: Double, row: Int)?,
                        keyword: (Int, (file: Int64, segment: Int64, snippet: String?))?,
                        segmentID: Int64, focus: Double?)] = []
        for (file, score) in scored.sorted(by: { $0.value > $1.value || ($0.value == $1.value && $0.key < $1.key) })
            .prefix(limit) {
            let rank = selected.count
            let semantic = best[file]
            let keyword = wordRank[file]
            // Point at the best meaning segment if it stands out; else at the segment the words matched.
            let useMeaning = semantic.map { $0.z >= gate || keyword == nil } ?? false
            guard var segmentID = useMeaning ? semantic.map({ rowSegment[$0.row] }) : keyword?.1.segment else { continue }
            var focus: Double?
            if isCode {
                // Where a name is defined is looked for in the first 10 results only: a name used all over a big repo
                // (ggml_tensor) is in hundreds of stretches of every file that has it (2026-10-09, llama.cpp and two
                // more repos: 560 → 100 ms a search; the others take 10–50 ms).
                (segmentID, focus) = try codePlace(file: file, segment: segmentID,
                                                   identifier: rank < 10 ? identifier : nil, query: text, terms: terms,
                                                   wordsHere: keyword?.1.segment == segmentID || identifier != nil)
            }
            selected.append((file, score, semantic, keyword, segmentID, focus))
        }

        // Assemble the page with one files query and one segments query, not two or three per hit.
        let files = try fileDetails(selected.map(\.file))
        var segmentIDs = Set(selected.map(\.segmentID))
        segmentIDs.formUnion(selected.compactMap { $0.keyword?.1.segment })
        let segments = try segmentDetails(Array(segmentIDs))
        var hits: [SearchHit] = []
        for item in selected {
            let file = files[item.file] ?? FileDetails()
            let segment = segments[item.segmentID] ?? SegmentDetails()
            // Quote the matched words only when they come from the segment we point at, so a PDF hit on page 5
            // never shows page 2's words. A segment with no place and no text of its own (a screenshot's image
            // vector) can borrow them from its file's OCR text, which describes the same picture.
            var snippet = item.keyword.flatMap { $0.1.segment == item.segmentID ? $0.1.snippet : nil }
                .flatMap { $0.contains("«") ? excerpt($0, limit: 400) : nil }
            if snippet == nil, segment.excerpt == nil, segment.loc == nil, let match = item.keyword?.1,
               let text = match.snippet, text.contains("«") {
                let matchedKind = segments[match.segment]?.kind
                if matchedKind != SegmentKind.name { snippet = excerpt(text, limit: 400) }
            }
            hits.append(SearchHit(path: file.path, kind: file.kind, score: item.score, z: item.semantic?.z, gate: gate,
                                  cosine: item.semantic?.cosine,
                                  keywordRank: item.keyword?.0, segment: segment.kind, segmentID: item.segmentID,
                                  loc: segment.loc, locEnd: segment.locEnd,
                                  excerpt: snippet ?? segment.excerpt, modified: file.modified, size: file.size,
                                  info: file.info, focus: item.focus))
        }
        return hits
    }

    /// Each file's strongest vector row for one meaning scan. Rows are usually contiguous per file; non-contiguous
    /// rows still merge through the dictionary.
    private func bestRowsByFile(_ scores: [Float],
                                _ calibration: (meanBySlot: [Double], mean: Double, deviation: Double),
                                excluding file: Int64) -> [Int64: (z: Double, cosine: Double, row: Int)] {
        var best: [Int64: (z: Double, cosine: Double, row: Int)] = [:]
        var currentFile: Int64?
        var current: (z: Double, cosine: Double, row: Int)?
        func storeCurrent() {
            if let currentFile, let current { best[currentFile] = current }
        }
        for row in 0..<scores.count {
            let candidate = rowFile[row]
            guard candidate != file else { continue }
            if candidate != currentFile {
                storeCurrent()
                currentFile = candidate
                current = best[candidate]
            }
            let value = Double(scores[row]) - calibration.meanBySlot[Self.modalitySlot(rowModality[row])]
            let z = (value - calibration.mean) / calibration.deviation
            if z > (current?.z ?? -.infinity) { current = (z, Double(scores[row]), row) }
        }
        storeCurrent()
        return best
    }

    /// Row-parallel persistent SQ8 scan. Coarse scores only choose candidates; exact fp16 rescoring below decides
    /// the final order and reported cosine.
    fileprivate static func scoreMaximumInt8(rows: Int, quantizedMatrix: MappedBytes,
                                             queries: [Float], queryCount: Int, into scores: inout [Float]) {
        guard rows > 0, queryCount > 0 else { return }
        var quantizedQueries: [Int8] = []
        var querySums: [Int32] = []
        var queryScales: [Float] = []
        quantizedQueries.reserveCapacity(queryCount * Vectors.dimension)
        querySums.reserveCapacity(queryCount)
        queryScales.reserveCapacity(queryCount)
        for queryIndex in 0..<queryCount {
            let start = queryIndex * Vectors.dimension
            let quantized = Vectors.quantizedQuery(queries[start..<(start + Vectors.dimension)])
            quantizedQueries.append(contentsOf: quantized.values)
            querySums.append(quantized.sum)
            queryScales.append(quantized.scale)
        }
        quantizedQueries.withUnsafeBufferPointer { queries in
            querySums.withUnsafeBufferPointer { querySums in
                queryScales.withUnsafeBufferPointer { queryScales in
                    scores.withUnsafeMutableBufferPointer { scores in
                        let context = Int8BatchScoringContext(matrix: quantizedMatrix.int8s,
                                                              queries: queries.baseAddress!,
                                                              querySums: querySums.baseAddress!,
                                                              queryScales: queryScales.baseAddress!,
                                                              queryCount: queryCount,
                                                              scores: scores.baseAddress!)
                        @Sendable func scoreRows(_ first: Int, _ end: Int) {
                            guard end > first else { return }
                            Vectors.scoresMaximum(ofInt8: context.matrix + first * Vectors.quantizedRowBytes,
                                                  count: end - first,
                                                  queries: context.queries, querySums: context.querySums,
                                                  queryScales: context.queryScales,
                                                  queryCount: context.queryCount, into: context.scores + first)
                        }
                        let workers = min(8, ProcessInfo.processInfo.activeProcessorCount, max(1, rows / 2048))
                        if workers == 1 {
                            scoreRows(0, rows)
                        } else {
                            DispatchQueue.concurrentPerform(iterations: workers) { worker in
                                scoreRows(rows * worker / workers, rows * (worker + 1) / workers)
                            }
                        }
                    }
                }
            }
        }
    }

    private func scoreMaximumInt8(queries: [Float], queryCount: Int, into scores: inout [Float]) {
        guard let quantizedMatrix else { return }
        Self.scoreMaximumInt8(rows: rowFile.count, quantizedMatrix: quantizedMatrix,
                              queries: queries, queryCount: queryCount, into: &scores)
    }

    /// The best fixed-size set of rows under a coarse z-score scan. Rows rather than files are candidates:
    /// quantization may make a file's second-best exact row its best SQ8 row.
    private func topRowsByZ(count candidateCount: Int, include: (Int) -> Bool, zAt: (Int) -> Double) -> [Int] {
        var heap: [(z: Double, row: Int)] = []
        heap.reserveCapacity(candidateCount)
        func worseThan(_ first: (z: Double, row: Int), _ second: (z: Double, row: Int)) -> Bool {
            first.z < second.z || (first.z == second.z && first.row > second.row)
        }
        func betterThan(_ first: (z: Double, row: Int), _ second: (z: Double, row: Int)) -> Bool {
            first.z > second.z || (first.z == second.z && first.row < second.row)
        }
        func bubbleUp(_ start: Int) {
            var child = start
            while child > 0 {
                let parent = (child - 1) / 2
                guard worseThan(heap[child], heap[parent]) else { return }
                heap.swapAt(child, parent)
                child = parent
            }
        }
        func bubbleDown(_ start: Int) {
            var parent = start
            while true {
                let left = parent * 2 + 1, right = left + 1
                guard left < heap.count else { return }
                let child = right < heap.count && worseThan(heap[right], heap[left]) ? right : left
                guard worseThan(heap[child], heap[parent]) else { return }
                heap.swapAt(child, parent)
                parent = child
            }
        }
        for row in 0..<rowFile.count where include(row) {
            let element = (z: zAt(row), row: row)
            if heap.count < candidateCount {
                heap.append(element)
                bubbleUp(heap.count - 1)
            } else if betterThan(element, heap[0]) {
                heap[0] = element
                bubbleDown(0)
            }
        }
        return heap.map(\.row)
    }

    /// Rescore a small sparse candidate set from the exact fp16 matrix. Portable builds batch the rows because one
    /// kernel call per row repeats horizontal reduction setup; Accelerate keeps its aligned row path.
    private func exactMaximumScores(of candidateRows: [Int], queries: [Float], queryCount: Int,
                                    matrix: VectorStorage) -> [Float] {
        var exact = [Float](repeating: -.infinity, count: candidateRows.count)
        guard !candidateRows.isEmpty else { return exact }
        #if !canImport(Accelerate)
        var exactRows = [Float16](repeating: 0, count: candidateRows.count * Vectors.dimension)
        exactRows.withUnsafeMutableBufferPointer { destination in
            for (index, row) in candidateRows.enumerated() {
                UnsafeMutableRawPointer(destination.baseAddress! + index * Vectors.dimension).copyMemory(
                    from: matrix.halves + row * Vectors.dimension,
                    byteCount: Vectors.dimension * MemoryLayout<Float16>.stride)
            }
        }
        exactRows.withUnsafeBufferPointer { rows in
            queries.withUnsafeBufferPointer { queries in
                exact.withUnsafeMutableBufferPointer { exact in
                    Vectors.scoresMaximum(ofHalf: rows.baseAddress!, count: candidateRows.count,
                                          queries: queries.baseAddress!, queryCount: queryCount,
                                          into: exact.baseAddress!)
                }
            }
        }
        #else
        for (index, row) in candidateRows.enumerated() {
            var one = [Float](repeating: -.infinity, count: 1)
            scoreMaximum(queries: queries, queryCount: queryCount, into: &one,
                         startingRow: row, rowCount: 1)
            exact[index] = one[0]
        }
        #endif
        return exact
    }

    /// Files like `file`, by meaning alone. A long file's hundreds of page vectors are reduced to a few
    /// document-level centroids (up to four clusters, not one average that dilutes every topic), those are scored
    /// as one batch, and the strongest match counts. A picture finds pictures that look like it, a document the
    /// documents about the same thing, a video what's like its frames or its sound. The file itself is out. Words play
    /// no part: there's no query to have any.
    public func similar(toFile file: Int64, limit: Int = 20, zGate: Double = 2.0) throws -> [SearchHit] {
        if !vectorsLoaded { try reload() }
        guard let matrix, !rowFile.isEmpty else { return [] }
        // Append-only vector files are ordered by vector generation rather than segment id. Feed centroids in
        // segment order so compacting or incrementally extending the store does not change this approximation.
        let sources = rowFile.indices.filter { rowFile[$0] == file }.sorted { rowSegment[$0] < rowSegment[$1] }
        guard !sources.isEmpty else { return [] }
        // The file's vectors are all L2-normalized, and k-means keeps its centroids normalized: cosine is dot.
        var scores = [Float](repeating: -.infinity, count: rowFile.count)
        let representatives: [Float]
        if let cached = similarRepresentatives[file] {
            representatives = cached
        } else {
            var flatSources: [Float] = []
            flatSources.reserveCapacity(sources.count * Vectors.dimension)
            for source in sources {
                var query = [Float](repeating: 0, count: Vectors.dimension)
                query.withUnsafeMutableBufferPointer { target in
                    Vectors.floats(fromHalf: matrix.halves + source * Vectors.dimension, count: Vectors.dimension,
                                   to: target.baseAddress!)
                }
                flatSources.append(contentsOf: query)
            }
            representatives = Self.documentCentroids(flatSources, vectorCount: sources.count)
            if similarRepresentatives.count >= 32 { similarRepresentatives.removeAll() }
            similarRepresentatives[file] = representatives
        }
        let representativeCount = representatives.count / Vectors.dimension
        var int8Coarse = false
        // Below 50k rows the exact fp16 scan is already only a few milliseconds. Single-representation files stay
        // exact too; the approximation is for the long-document scans whose cost this phase of the plan targets.
        if representativeCount > 1, rowFile.count >= 50_000, quantizedMatrix != nil,
           Self.int8CoarseEnabled {
            scoreMaximumInt8(queries: representatives, queryCount: representativeCount, into: &scores)
            int8Coarse = true
        } else {
            scoreMaximum(queries: representatives, queryCount: representativeCount, into: &scores)
        }
        // The scale is the other files': the file's own vectors match its document centroids unusually well, which
        // would pull the mean up and the deviation wide, and the best match's z down under the gate.
        let scale = zip(rowSetsScale, rowFile).map { $0 && $1 != file }
        let best: [Int64: (z: Double, cosine: Double, row: Int)]
        if int8Coarse {
            let calibration = Self.meaningScale(scores, rowModality, setsScale: scale)
            let candidateRows = topRowsByZ(count: max(limit * 10, 100), include: { rowFile[$0] != file }) { row in
                let value = Double(scores[row]) - calibration.meanBySlot[Self.modalitySlot(rowModality[row])]
                return (value - calibration.mean) / calibration.deviation
            }
            // SQ8 chooses a small row candidate set cheaply. Rescore those rows from the exact fp16 matrix, so the
            // reported cosine and final order are exact within that candidate set.
            var exactBest: [Int64: (z: Double, cosine: Double, row: Int)] = [:]
            let exact = exactMaximumScores(of: candidateRows, queries: representatives,
                                           queryCount: representativeCount, matrix: matrix)
            for (index, row) in candidateRows.enumerated() {
                scores[row] = exact[index]
                let value = Double(scores[row]) - calibration.meanBySlot[Self.modalitySlot(rowModality[row])]
                let z = (value - calibration.mean) / calibration.deviation
                let candidate = rowFile[row]
                if z > (exactBest[candidate]?.z ?? -.infinity)
                    || (z == exactBest[candidate]?.z && row < (exactBest[candidate]?.row ?? .max)) {
                    exactBest[candidate] = (z, Double(scores[row]), row)
                }
            }
            best = exactBest
        } else {
            best = bestRowsByFile(scores, Self.meaningScale(scores, rowModality, setsScale: scale), excluding: file)
        }
        // The z gate of search, scaled by the index the same way: in a small index nothing can stand out as far.
        let zBound = (Double(rowFile.count - sources.count) - 1) / Double(max(rowFile.count - sources.count, 1)).squareRoot()
        let gate = min(zGate, 0.8 * max(zBound, 0))
        let ordered = best.filter { $0.value.z >= gate }
            .sorted { $0.value.z > $1.value.z || ($0.value.z == $1.value.z && $0.key < $1.key) }
        let selected = ordered.prefix(limit).map { (file: $0.key, semantic: $0.value) }
        let files = try fileDetails(selected.map(\.file))
        let segments = try segmentDetails(selected.map { rowSegment[$0.semantic.row] })
        var hits: [SearchHit] = []
        for item in selected {
            let file = files[item.file] ?? FileDetails()
            let segmentID = rowSegment[item.semantic.row]
            let segment = segments[segmentID] ?? SegmentDetails()
            hits.append(SearchHit(path: file.path, kind: file.kind, score: item.semantic.z, z: item.semantic.z,
                                  gate: gate, cosine: item.semantic.cosine, keywordRank: nil, segment: segment.kind,
                                  segmentID: segmentID, loc: segment.loc, locEnd: segment.locEnd,
                                  excerpt: segment.excerpt, modified: file.modified, size: file.size,
                                  info: file.info, focus: nil))
        }
        return hits
    }

    /// A small set of document-level representative vectors for `similar`. Deterministic k-means keeps as many as
    /// four centroids, so a long PDF costs one small batched matrix scan rather than one scan for every few pages.
    /// Inputs and outputs are query-major contiguous vectors of `Vectors.dimension` normalized floats.
    static func documentCentroids(_ flatVectors: [Float], vectorCount: Int, maximum: Int = 4) -> [Float] {
        let dimension = Vectors.dimension
        let clusterCount = min(maximum, vectorCount)
        guard vectorCount > 0, clusterCount > 0, flatVectors.count == vectorCount * dimension else { return [] }
        guard vectorCount > maximum else { return flatVectors }

        @inline(__always)
        func dot(_ first: [Float], _ firstRow: Int, _ second: [Float], _ secondRow: Int) -> Float {
            let firstOffset = firstRow * dimension, secondOffset = secondRow * dimension
            var total: Float = 0
            for index in 0..<dimension { total += first[firstOffset + index] * second[secondOffset + index] }
            return total
        }
        func normalize(_ centroid: inout [Float], at cluster: Int) -> Bool {
            let offset = cluster * dimension
            var squares: Float = 0
            for index in 0..<dimension { squares += centroid[offset + index] * centroid[offset + index] }
            guard squares > 1e-12 else { return false }
            let scale = 1 / squares.squareRoot()
            for index in 0..<dimension { centroid[offset + index] *= scale }
            return true
        }

        var mean = [Float](repeating: 0, count: dimension)
        for row in 0..<vectorCount {
            let offset = row * dimension
            for index in 0..<dimension { mean[index] += flatVectors[offset + index] }
        }
        var centroids = [Float](repeating: 0, count: clusterCount * dimension)
        var chosen = Set<Int>()
        var first = 0
        var strongest = -Float.infinity
        for row in 0..<vectorCount {
            let offset = row * dimension
            var similarity: Float = 0
            for index in 0..<dimension { similarity += flatVectors[offset + index] * mean[index] }
            if similarity > strongest {
                strongest = similarity
                first = row
            }
        }

        var nearest = [Float](repeating: -.infinity, count: vectorCount)   // each vector's closest chosen centroid
        func addCentroid(_ row: Int, cluster: Int) {
            chosen.insert(row)
            let source = row * dimension, target = cluster * dimension
            for index in 0..<dimension { centroids[target + index] = flatVectors[source + index] }
            for item in 0..<vectorCount {
                let similarity = dot(flatVectors, item, centroids, cluster)
                nearest[item] = max(nearest[item], similarity)
            }
        }
        addCentroid(first, cluster: 0)
        for cluster in 1..<clusterCount {
            var farthest = 0
            var lowest = Float.infinity
            for row in 0..<vectorCount where !chosen.contains(row) {
                if nearest[row] < lowest {
                    lowest = nearest[row]
                    farthest = row
                }
            }
            addCentroid(farthest, cluster: cluster)
        }

        // Three Lloyd iterations are enough here: the input is already normalized page/frame/chunk vectors, and the
        // objective is a stable small set of topic representatives rather than a converged clustering model.
        for _ in 0..<3 {
            var sums = [Float](repeating: 0, count: clusterCount * dimension)
            var counts = [Int](repeating: 0, count: clusterCount)
            for row in 0..<vectorCount {
                var best = 0
                var strongest = -Float.infinity
                for cluster in 0..<clusterCount {
                    let similarity = dot(flatVectors, row, centroids, cluster)
                    if similarity > strongest {
                        strongest = similarity
                        best = cluster
                    }
                }
                counts[best] += 1
                let source = row * dimension, target = best * dimension
                for index in 0..<dimension { sums[target + index] += flatVectors[source + index] }
            }
            for cluster in 0..<clusterCount where counts[cluster] > 0 {
                // Opposed vectors can cancel exactly; keep that cluster's previous nonzero centroid rather than
                // turning the representative into a zero vector.
                if normalize(&sums, at: cluster) {
                    let source = cluster * dimension
                    for index in 0..<dimension { centroids[source + index] = sums[source + index] }
                }
            }
        }
        return centroids
    }

    /// The file's id by its path, for `similar`: nil when it isn't in the index.
    public func fileID(ofPath path: String) throws -> Int64? {
        var id: Int64?
        try store.db.query("SELECT id FROM files WHERE path = ?", [.text(path)]) { id = $0.int(0) }
        return id
    }

    /// Code: the stretch to point at, and the line in it to open at. A name looked up points at the stretch that
    /// defines it, when one does (not the ones that call it). Otherwise the line is the first with the query's words,
    /// when they matched in this stretch; a match by meaning alone opens at the stretch's first line.
    private func codePlace(file: Int64, segment: Int64, identifier: [String]?, query: String, terms: [String],
                           wordsHere: Bool) throws -> (Int64, Double?) {
        let name = query.trimmingCharacters(in: .whitespacesAndNewlines).replacingOccurrences(of: "()", with: "")
        if let identifier {
            var best: (segment: Int64, line: Int, strength: Int)?
            try store.db.query("""
                SELECT s.id, s.loc, coalesce(fts.original, fts.body) FROM fts JOIN segments s ON s.id = fts.rowid
                WHERE fts MATCH ? AND s.file = ? ORDER BY s.loc LIMIT 300
                """, [.text(CodeLookup.phrase(identifier)), .int(file)]) { row in
                guard best?.strength ?? 0 < 2, let text = row.text(2),
                      let found = CodeLookup.definition(of: name, in: text, first: Int(row.double(1))) else { return }
                if found.strength > (best?.strength ?? 0) { best = (row.int(0), found.line, found.strength) }
            }
            if let best { return (best.segment, Double(best.line)) }
        }
        guard wordsHere || identifier != nil, let text = try text(ofSegment: segment) else { return (segment, nil) }
        var first = 1
        try store.db.query("SELECT loc FROM segments WHERE id = ?", [.int(segment)]) { first = Int($0.double(0)) }
        let words = identifier == nil ? terms : [name.lowercased()]
        return (segment, CodeLookup.firstLine(with: words, in: text, first: first).map(Double.init))
    }

    /// Codes and IDs ("K7Q2LM", "TRX50") and long numbers ("4815162342": an order, a phone number) mean nothing to an
    /// embedding but everything to keyword search: a query made of them weighs words double and meaning half. Numbers
    /// count since 2026-10-09, when text of digits lost its vectors (`SearchText.hasWords`): a number in a data dump fell
    /// below unrelated meaning matches.
    static func isLookup(_ terms: [String]) -> Bool {
        !terms.isEmpty && terms.allSatisfy {
            $0.contains(where: \.isNumber) && ($0.contains(where: \.isLetter) || $0.count >= 4)
        }
    }

    /// How many of `hits` (best first) are strong: scoring at least `ratio` × the top hit. The rest pass the gates but
    /// trail far behind, and the app folds them under "weaker matches". On both evals (2026-10-07), 0.5 cut the list
    /// from 26.2 to 5.7 results per query and never folded an expected answer.
    public static func strongCount(_ hits: [SearchHit], ratio: Double = 0.5) -> Int {
        guard let top = hits.first?.score, top > 0 else { return hits.count }
        return hits.prefix { $0.score >= top * ratio }.count
    }

    /// Cosine similarity of `query` with every stored vector (all are L2-normalized): a matrix-vector product, done a
    /// block of rows at a time, each block turned into float32 first.
    fileprivate static func score(matrix: VectorStorage?, rows: Int, query: [Float], workerLimit: Int? = nil) -> [Float] {
        var scores = [Float](repeating: 0, count: rows)
        guard let matrix, rows > 0 else { return scores }
        query.withUnsafeBufferPointer { query in
            scores.withUnsafeMutableBufferPointer { scores in
                #if canImport(Accelerate)
                var row = 0
                while row < rows {
                    let count = min(VectorStorage.blockRows, rows - row)
                    Vectors.floats(fromHalf: matrix.halves + row * Vectors.dimension, count: count * Vectors.dimension,
                                   to: matrix.block)
                    // (count × 768) · (768 × 1)
                    Vectors.scores(of: matrix.block, count: count, query: query.baseAddress!,
                                   into: scores.baseAddress! + row)
                    row += count
                }
                #else
                let context = VectorScoringContext(matrix: matrix.halves, query: query.baseAddress!,
                                                   scores: scores.baseAddress!)
                @Sendable func scoreRows(_ first: Int, _ end: Int) {
                    guard end > first else { return }
                    Vectors.scores(ofHalf: context.matrix + first * Vectors.dimension, count: end - first,
                                   query: context.query, into: context.scores + first)
                }

                // Large scans split cleanly by row: every worker reads its own contiguous slice and writes disjoint
                // scores. Below a few thousand rows the thread-pool round trip costs more than it saves.
                let workers = min(workerLimit ?? 8, ProcessInfo.processInfo.activeProcessorCount, max(1, rows / 2048))
                if workers == 1 {
                    scoreRows(0, rows)
                } else {
                    DispatchQueue.concurrentPerform(iterations: workers) { worker in
                        scoreRows(rows * worker / workers, rows * (worker + 1) / workers)
                    }
                }
                #endif
            }
        }
        return scores
    }

    /// Adds a small group of query vectors to `scores`, keeping only each row's maximum. `queries` is query-major:
    /// `queryCount` contiguous vectors of `Vectors.dimension` floats.
    private func scoreMaximum(queries: [Float], queryCount: Int, into scores: inout [Float],
                              startingRow: Int = 0, rowCount: Int? = nil) {
        let rows = rowCount ?? rowFile.count
        guard let matrix, rows > 0, queryCount > 0 else { return }
        let matrixStart = matrix.halves + startingRow * Vectors.dimension
        queries.withUnsafeBufferPointer { queries in
            scores.withUnsafeMutableBufferPointer { scores in
                #if canImport(Accelerate)
                // vDSP multiplies row-major matrices, so the query side is transposed once per group:
                // (rows × 768) · (768 × queryCount) = rows × queryCount.
                var transposed = [Float](repeating: 0, count: Vectors.dimension * queryCount)
                for k in 0..<Vectors.dimension {
                    for queryIndex in 0..<queryCount {
                        transposed[k * queryCount + queryIndex] = queries[queryIndex * Vectors.dimension + k]
                    }
                }
                transposed.withUnsafeBufferPointer { transposed in
                    var products = [Float](repeating: 0, count: VectorStorage.blockRows * queryCount)
                    products.withUnsafeMutableBufferPointer { products in
                        var row = 0
                        while row < rows {
                            let count = min(VectorStorage.blockRows, rows - row)
                            Vectors.floats(fromHalf: matrixStart + row * Vectors.dimension,
                                           count: count * Vectors.dimension, to: matrix.block)
                            Vectors.scores(of: matrix.block, count: count, queriesTransposed: transposed.baseAddress!,
                                           queryCount: queryCount, into: products.baseAddress!)
                            for item in 0..<count {
                                var best = scores[row + item]
                                for queryIndex in 0..<queryCount {
                                    best = max(best, products[item * queryCount + queryIndex])
                                }
                                scores[row + item] = best
                            }
                            row += count
                        }
                    }
                }
                #else
                let context = VectorBatchScoringContext(matrix: matrixStart, queries: queries.baseAddress!,
                                                        queryCount: queryCount, scores: scores.baseAddress!)
                @Sendable func scoreRows(_ first: Int, _ end: Int) {
                    guard end > first else { return }
                    Vectors.scoresMaximum(ofHalf: context.matrix + first * Vectors.dimension, count: end - first,
                                          queries: context.queries, queryCount: context.queryCount,
                                          into: context.scores + first)
                }

                let workers = min(8, ProcessInfo.processInfo.activeProcessorCount, max(1, rows / 2048))
                if workers == 1 {
                    scoreRows(0, rows)
                } else {
                    DispatchQueue.concurrentPerform(iterations: workers) { worker in
                        scoreRows(rows * worker / workers, rows * (worker + 1) / workers)
                    }
                }
                #endif
            }
        }
    }

    /// This query's meaning scores: each vector's cosine similarity minus the average of its modality (text, image and
    /// audio vectors can sit at slightly different levels for the same query), in standard deviations of all of them
    /// together. Within a modality that's the model's own order. Scaling each modality by its own deviation instead
    /// inflated the narrow ones and buried PDF pages under pictures (2026-10-08, on the three evals: 91 → 94 of 105
    /// queries with the right answer first).
    ///
    /// The scale (the averages and the deviation) comes from the vectors in `setsScale` (all by default): `search` leaves
    /// out the later pages of long files, which are scored on it but don't move it. A book's hundreds of pages pulled the
    /// text average down for every query, and documents rose over screenshots everywhere (2026-10-09, the testbed's long
    /// files finished: real eval 24 → 22 of 26 first; 24 with the scale kept).
    private static func modalitySlot(_ modality: Modality) -> Int {
        switch modality {
        case .none: 0
        case .text: 1
        case .image: 2
        case .audio: 3
        case .ocr: 4
        }
    }

    /// The calibration of one meaning scan, kept separate from the z array so a coarse scan can calibrate a small
    /// exact fp16 rerank without scanning every vector exactly.
    static func meaningScale(_ scores: [Float], _ modality: [Modality], setsScale: [Bool]? = nil)
        -> (meanBySlot: [Double], mean: Double, deviation: Double) {
        let means = modalityMeans(scores, modality, setsScale: setsScale)
        var meanBySlot = [Double](repeating: 0, count: 5)
        for modality in Modality.allCases { meanBySlot[modalitySlot(modality)] = means[modality] ?? 0 }
        var count = 0.0, sum = 0.0
        for row in scores.indices where setsScale?[row] ?? true {
            count += 1
            sum += Double(scores[row]) - meanBySlot[modalitySlot(modality[row])]
        }
        let mean = sum / max(count, 1)
        var squares = 0.0
        for row in scores.indices where setsScale?[row] ?? true {
            let value = Double(scores[row]) - meanBySlot[modalitySlot(modality[row])]
            squares += (value - mean) * (value - mean)
        }
        return (meanBySlot, mean, max((squares / max(count, 1)).squareRoot(), 0.02))
    }

    static func meaning(_ scores: [Float], _ modality: [Modality],
                        scale: (meanBySlot: [Double], mean: Double, deviation: Double)) -> [Double] {
        var z = [Double](repeating: 0, count: scores.count)
        for row in scores.indices {
            let value = Double(scores[row]) - scale.meanBySlot[modalitySlot(modality[row])]
            z[row] = (value - scale.mean) / scale.deviation
        }
        return z
    }

    static func meaning(_ scores: [Float], _ modality: [Modality], setsScale: [Bool]? = nil) -> [Double] {
        meaning(scores, modality, scale: meaningScale(scores, modality, setsScale: setsScale))
    }

    /// The average score of each modality for this query. Small groups (< 20 vectors) take the average of all.
    static func modalityMeans(_ scores: [Float], _ modality: [Modality], setsScale: [Bool]? = nil) -> [Modality: Double] {
        // Fixed slots avoid a dictionary lookup for every row of a large scan; `Modality` has only the five cases below.
        var sum = [Double](repeating: 0, count: 5), count = [Int](repeating: 0, count: 5)
        var totalCount = 0
        for row in scores.indices where setsScale?[row] ?? true {
            let slot = modalitySlot(modality[row])
            sum[slot] += Double(scores[row])
            count[slot] += 1
            totalCount += 1
        }
        let all = sum.reduce(0, +) / Double(max(totalCount, 1))
        var out: [Modality: Double] = [:]
        for modality in Modality.allCases {
            let slot = modalitySlot(modality)
            out[modality] = count[slot] >= 20 ? sum[slot] / Double(count[slot]) : all
        }
        return out
    }

    /// The text of a page, a document's passage or a screenshot's OCR, as it's written: the preview shows the part of a
    /// document that matched.
    public func text(ofSegment id: Int64) throws -> String? {
        var text: String?
        try store.db.query("SELECT coalesce(original, body) FROM fts WHERE rowid = ?", [.int(id)]) { text = $0.text(0) }
        return text
    }

    /// The text to answer from at a segment: its own (`text(ofSegment:)`), or for a screenshot's image the OCR
    /// text of the same file.
    public func passage(ofSegment id: Int64) throws -> String? {
        if let text = try text(ofSegment: id) { return text }
        var text: String?
        try store.db.query("""
            SELECT coalesce(f.original, f.body) FROM segments i
            JOIN segments o ON o.file = i.file AND o.kind = 'ocr' JOIN fts f ON f.rowid = o.id
            WHERE i.id = ? AND i.kind = 'image' ORDER BY o.id LIMIT 1
            """, [.int(id)]) { text = $0.text(0) }
        return text
    }

    /// The query's words (`terms`), a code name in it (`identifier`), and the FTS5 patterns `search` matches them with:
    /// one group per word (`groups`), the words to quote (`snippetTerms`), and whether a run of ideographs is
    /// matched by its pairs (`paired`).
    private func queryWords(_ text: String, prefixLast: Bool) throws
        -> (terms: [String], identifier: [String]?, groups: [[String]], snippetTerms: [String], paired: Bool) {
        let terms = Self.terms(text)
        let identifier = isCode ? CodeLookup.identifier(text) : nil
        var patterns = identifier.map { [CodeLookup.phrase($0)] } ?? Self.patterns(terms, prefixLast: prefixLast)
        // A word that's in no file as typed matches as the start of longer words, as the last word does while it's
        // being typed: "grok" finds "Grok4" and "Grokipedia" (stemming only covers endings, as in "grokking").
        // Otherwise a file the panel showed while you typed dropped out once you stopped. A word that is in the index
        // as typed stays whole, so "cat" doesn't bring in "category"; so does a word of two letters, the start of too
        // many words to stand for one.
        if identifier == nil {
            for index in terms.indices where terms[index].count >= 3 && !patterns[index].hasSuffix("*") {
                // One word becomes a prefix when it's in no file as written. A multi-piece phrase (ideographs)
                // doesn't: a prefix on its last piece is no looser than the pieces in any order.
                guard !patterns[index].contains(" ") else { continue }
                if try !isIndexed(patterns[index]) { patterns[index] += "*" }
            }
        }
        // A run of ideographs typed with nothing between, a whole question ("青岚站备用电池的校准电压是多少"), is in
        // no file as one phrase. It's then matched by its pairs of adjacent pieces, the length of most Chinese words,
        // and counts for coverage as one word: the share of its pairs the file has.
        var groups = patterns.map { [$0] }
        // The decimal sentinel is only how index and query agree with FTS; it is never in the document as written.
        // Quote the fractional digits it hides instead ("digupdecimal1米" is shown and found as "1米" inside 2.1米).
        var snippetTerms = terms.map { $0.hasPrefix("digupdecimal") ? String($0.dropFirst("digupdecimal".count)) : $0 }
        var paired = false
        if identifier == nil {
            for index in terms.indices where patterns[index].contains(" ") {
                let pieces = SearchText.ftsPieces(terms[index])
                guard pieces.count >= 3, try !isIndexed(patterns[index]) else { continue }
                let pairs = zip(pieces, pieces.dropFirst())
                groups[index] = pairs.map { "\"\($0) \($1)\"" }
                snippetTerms += pairs.map { $0 + $1 }
                paired = true
            }
        }
        return (terms, identifier, groups, snippetTerms, paired)
    }

    /// `hits` to answer from: one that points at a file's name (the query's words matched the name, its meaning fell
    /// short of the gate) points at the file's text instead, which an answer can quote: the segment with the most
    /// of the query's words, else the one closest in meaning, else the first. Other hits are kept as they are.
    public func answerHits(_ hits: [SearchHit], query: String, queryVector: [Float]?) throws -> [SearchHit] {
        var chosen: [(hit: SearchHit, segmentID: Int64, snippet: String?)?] = []
        for hit in hits {
            guard hit.segment == .name, let file = try fileID(ofPath: hit.path),
                  let (segmentID, snippet) = try textSegment(of: file, query: query, queryVector: queryVector)
            else {
                chosen.append(nil)
                continue
            }
            chosen.append((hit, segmentID, snippet))
        }
        let segments = try segmentDetails(chosen.compactMap { $0?.segmentID })
        return zip(hits, chosen).map { hit, choice in
            guard let choice else { return hit }
            let segment = segments[choice.segmentID] ?? SegmentDetails()
            return SearchHit(path: hit.path, kind: hit.kind, score: hit.score, z: hit.z,
                             gate: hit.gate, cosine: hit.cosine, keywordRank: hit.keywordRank,
                             segment: segment.kind, segmentID: choice.segmentID, loc: segment.loc,
                             locEnd: segment.locEnd, excerpt: choice.snippet ?? segment.excerpt,
                             modified: hit.modified, size: hit.size, info: hit.info)
        }
    }

    /// A short excerpt around where the query's words cluster in `text`: dense enough that one incidental pair of
    /// ideographs at the start of a long page doesn't send the answer back to the page's first characters.
    private func answerSnippet(_ text: String, terms: [String]) -> String? {
        let marks = terms.flatMap { SearchText.matches(of: $0, in: text) }.sorted { $0.lowerBound < $1.lowerBound }
        guard !marks.isEmpty else { return nil }
        let before = 100, after = 180
        let positioned = marks.map { mark -> (mark: Range<String.Index>, location: Int, length: Int) in
            let range = NSRange(mark, in: text)
            return (mark: mark, location: range.location, length: range.length)
        }
        let locations = positioned.map { $0.location }
        var lengthPrefix = [0]
        for item in positioned { lengthPrefix.append(lengthPrefix.last! + item.length) }
        func firstIndex(atOrAfter value: Int) -> Int {
            var low = 0, high = locations.count
            while low < high {
                let middle = (low + high) / 2
                if locations[middle] < value { low = middle + 1 } else { high = middle }
            }
            return low
        }
        var best = 0, bestScore = -1
        for (index, item) in positioned.enumerated() {
            let lower = max(0, item.location - before)
            let upper = item.location + item.length + after
            let first = firstIndex(atOrAfter: lower)
            let end = firstIndex(atOrAfter: upper)
            let count = end - first
            let length = lengthPrefix[end] - lengthPrefix[first]
            let score = count * 100 + length
            if score > bestScore {
                best = index
                bestScore = score
            }
        }
        let anchor = positioned[best].mark
        let start = text.index(anchor.lowerBound, offsetBy: -before, limitedBy: text.startIndex) ?? text.startIndex
        let end = text.index(anchor.upperBound, offsetBy: after, limitedBy: text.endIndex) ?? text.endIndex
        var out = start > text.startIndex ? "…" : ""
        var cursor = start
        for mark in marks where mark.lowerBound >= start && mark.upperBound <= end && mark.lowerBound >= cursor {
            out += text[cursor..<mark.lowerBound] + "«" + text[mark] + "»"
            cursor = mark.upperBound
        }
        out += text[cursor..<end] + (end < text.endIndex ? "…" : "")
        return out.replacingOccurrences(of: #"\s+"#, with: " ", options: .regularExpression)
            .trimmingCharacters(in: .whitespaces)
    }

    /// The segment of `file`'s text for `answerHits`, with the query's words quoted («word») when they are in it.
    private func textSegment(of file: Int64, query: String, queryVector: [Float]?) throws -> (Int64, String?)? {
        let words = try queryWords(query, prefixLast: false)
        let patterns = words.groups.flatMap { $0 }
        var found: (Int64, String?)?
        if !patterns.isEmpty {
            // The segment with the most of the query's words; of those, the best by bm25.
            var ranked: [(id: Int64, snippet: String?)] = []
            try store.db.query("""
                SELECT s.id, snippet(fts, 1, '«', '»', '…', 12), fts.original FROM fts
                JOIN segments s ON s.id = fts.rowid
                WHERE fts MATCH ? AND s.file = ? AND s.kind != 'name' ORDER BY bm25(fts, 3.0, 1.0) LIMIT 1000
                """, [.text(patterns.joined(separator: " OR ")), .int(file)]) { row in
                ranked.append((row.int(0),
                               row.text(2).flatMap { answerSnippet($0, terms: words.snippetTerms) } ?? row.text(1)))
            }
            var matched: [Int64: Int] = [:]
            if ranked.count > 1 {
                for pattern in patterns {
                    try store.db.query("""
                        SELECT s.id FROM fts JOIN segments s ON s.id = fts.rowid
                        WHERE fts MATCH ? AND s.file = ? AND s.kind != 'name'
                        """, [.text(pattern), .int(file)]) { matched[$0.int(0), default: 0] += 1 }
                }
            }
            let most = matched.values.max() ?? 0
            if let pick = ranked.first(where: { matched[$0.id, default: 0] == most }) {
                found = (pick.id, pick.snippet.flatMap { $0.contains("«") ? excerpt($0, limit: 400) : nil })
            }
        }
        if found == nil, let queryVector, queryVector.count == Vectors.dimension {
            if !vectorsLoaded { try reload() }
            let scores = Self.score(matrix: matrix, rows: rowFile.count, query: queryVector)
            let rows = rowFile.indices.filter { rowFile[$0] == file }.sorted { scores[$0] > scores[$1] }
            for row in rows where try passage(ofSegment: rowSegment[row]) != nil {
                found = (rowSegment[row], nil)
                break
            }
        }
        if found == nil {
            try store.db.query("""
                SELECT s.id FROM segments s JOIN fts ON fts.rowid = s.id
                WHERE s.file = ? AND s.kind != 'name' ORDER BY s.loc, s.id LIMIT 1
                """, [.int(file)]) { found = ($0.int(0), nil) }
        }
        return found
    }

    /// How tightly `termPieces` cluster in indexed text, 1 for adjacent in any order and falling off as the
    /// minimum spanning window widens. `body` is already normalized and segmented as keyword search indexed it.
    static func proximity(of termPieces: [[String]], in body: String) -> Double? {
        guard !termPieces.isEmpty else { return nil }
        let tokens = searchTokens(body)
        var positions: [[(start: Int, end: Int)]] = []
        for pieces in termPieces where !pieces.isEmpty && pieces.count <= tokens.count {
            var found: [(start: Int, end: Int)] = []
            for start in 0...(tokens.count - pieces.count)
                where Array(tokens[start..<start + pieces.count]) == pieces {
                found.append((start, start + pieces.count - 1))
            }
            positions.append(found)
        }
        guard positions.count == termPieces.count, positions.allSatisfy({ !$0.isEmpty }) else { return nil }

        // Advance the occurrence that starts first; every step is the smallest window ending before the next
        // occurrence of that term. k is the query's term count, usually two to ten.
        var indices = Array(repeating: 0, count: positions.count)
        var bestSpan = Int.max
        while true {
            var first = 0
            var minStart = Int.max
            var maxEnd = 0
            for term in positions.indices {
                let occurrence = positions[term][indices[term]]
                if occurrence.start < minStart {
                    minStart = occurrence.start
                    first = term
                }
                maxEnd = max(maxEnd, occurrence.end)
            }
            bestSpan = min(bestSpan, maxEnd - minStart + 1)
            indices[first] += 1
            if indices[first] == positions[first].count { break }
        }
        let tightest = termPieces.map(\.count).reduce(0, +)
        return Double(tightest) / Double(max(bestSpan, tightest))
    }

    /// Alphanumeric tokens as FTS sees them, except that every ideograph is one token even when indexing didn't
    /// put spaces around it. This is for measuring a match's span, not for changing what FTS matched.
    private static func searchTokens(_ text: String) -> [String] {
        var tokens: [String] = []
        var current = ""
        func flush() {
            if !current.isEmpty { tokens.append(current); current = "" }
        }
        for character in text.lowercased() {
            if character.unicodeScalars.contains(where: { Script.ideographic($0.value) }) {
                flush()
                tokens.append(String(character))
            } else if character.unicodeScalars.allSatisfy({ CharacterSet.alphanumerics.contains($0) }) {
                current.append(character)
            } else {
                flush()
            }
        }
        flush()
        return tokens
    }

    /// (The Windows and Linux app's previews keep the same list in shell/ui/results.js.)
    static let stopwords: Set<String> = [
        "a", "an", "the", "of", "in", "on", "at", "to", "for", "with", "and", "or", "my", "me", "that", "this",
        "these", "those", "from", "about", "where", "what", "which", "who", "when", "is", "was", "are", "were", "be",
        "it", "its", "some", "any", "find", "show", "file", "files", "photo", "photos", "picture", "image", "images",
        "screenshot", "screenshots", "video", "videos", "pdf", "document", "documents", "recording",
        // Bengali and Arabic (normalized, as `terms` sees them)
        "এবং", "ও", "এই", "সেই", "একটি", "আমার", "থেকে", "জন্য", "সাথে", "মধ্যে", "কোথায়", "কোন", "কী", "কি", "যে",
        "ছবি", "স্ক্রিনশট", "ভিডিও", "ফাইল", "পিডিএফ",
        "في", "من", "على", "الى", "عن", "مع", "هذا", "هذه", "ذلك", "التي", "الذي", "اين", "ما",
        "صورة", "صور", "لقطة", "شاشة", "فيديو", "ملف", "مستند",
        // Chinese (normalized to Simplified)
        "我们", "你们", "他们", "她们", "它们", "什么", "怎么", "怎样", "如何", "为什么", "哪里", "哪个", "哪些",
        "多少", "几点", "多久", "是不是", "有没有", "请问", "帮我", "帮忙", "一下", "一个", "一些", "这个", "那个",
        "这些", "那些", "可以", "应该", "怎么办", "要不要", "还是", "就是", "时候", "里面", "上面", "下面",
    ]

    /// The content words of a query, normalized as keyword search keeps its text (`SearchText`). Kind words
    /// ("screenshot", "video") and stopwords are dropped when there is anything more specific: they describe what to
    /// look for, not what's in it. A query that is only a kind word still searches the word itself, so "notes" can
    /// find notes.txt. Words of two letters or more count; a Bengali letter with its vowel sign ("মা") is two.
    public static func terms(_ text: String) -> [String] {
        let words = decimalFractionsKeyed(SearchText.normalized(text).lowercased())
            .components(separatedBy: CharacterSet.alphanumerics.inverted)
            .flatMap(ChineseTokenizer.terms(in:))
            .filter { $0.unicodeScalars.count >= 2 && !stopwords.contains($0) }
        let content = words.filter { kindWords[$0] == nil }
        var seen = Set<String>()
        return (content.isEmpty ? words : content).filter { seen.insert($0).inserted }
    }

    /// Decimal points disappear in FTS tokenization. Query-side, fold a decimal fraction into the same sentinel
    /// token the index uses (`2.1米` → `2 digupdecimal1米`), so the exact fraction is looked up rather than its last
    /// digit as a measurement of its own.
    private static func decimalFractionsKeyed(_ text: String) -> String {
        guard text.contains(".") else { return text }
        let scalars = Array(text.unicodeScalars)
        var out = String.UnicodeScalarView()
        for index in scalars.indices {
            if scalars[index] == ".", index > 0, index + 1 < scalars.count,
               CharacterSet.decimalDigits.contains(scalars[index - 1]),
               CharacterSet.decimalDigits.contains(scalars[index + 1]) {
                out.append(" ")
                out.append(contentsOf: "digupdecimal".unicodeScalars)
            } else {
                out.append(scalars[index])
            }
        }
        return String(out)
    }

    /// FTS5 patterns for the query's words: quoted, and as prefixes for the last word while it's being typed and for
    /// words of languages that attach endings (`SearchText.inflects`). `search` makes a word that's in no file a
    /// prefix too. A word with ideographs becomes one phrase of its pieces (`SearchText.ftsPieces`), which is how
    /// the index keeps them: "高筋面粉" → `"高 筋 面 粉"`, adjacent exactly as written.
    static func patterns(_ terms: [String], prefixLast: Bool) -> [String] {
        terms.enumerated().map { index, term in
            let prefix = (prefixLast && index == terms.count - 1) || SearchText.inflects(term)
            let pieces = SearchText.ftsPieces(term)
            if pieces.count == 1 {
                return "\"\(pieces[0])\"" + (prefix ? "*" : "")
            }
            // A prefix goes on the closing quote: inside the quotes the tokenizer drops the star.
            let phrase = pieces.joined(separator: " ")
            return "\"\(phrase)\"" + (prefix ? "*" : "")
        }
    }

    /// bm25 min-max normalized among the files that can appear in the results. Weaker keyword rows that don't reach
    /// the recall gate are not part of that scale: their very low scores would otherwise compress the differences
    /// between the candidates themselves.
    static func normalizedBM25(_ ranks: [Int64: Double], candidates: Set<Int64>) -> [Int64: Double] {
        let relevant = ranks.filter { candidates.contains($0.key) }
        guard let strongest = relevant.values.min(), let weakest = relevant.values.max(), strongest < weakest
        else { return [:] }
        return relevant.mapValues { (weakest - $0) / (weakest - strongest) }
    }

    /// BM25-style inverse document frequency of each query term group. A group is usually one exact phrase; when an
    /// unindexed Chinese phrase falls back to overlapping pairs, the rarest pair that occurs stands for the group:
    /// the others are evidence for the same rare name, not independent query terms. Counting uses FTS5's own index
    /// (`MATCH`), batched into compound statements rather than one round trip per pair.
    private func inverseDocumentFrequency(of groups: [[String]]) throws -> [Double] {
        let flat = groups.flatMap { $0 }
        guard !flat.isEmpty else { return [] }
        // IDF needs the corpus's magnitude, not an exact FTS row count (the weights are normalized before use), so
        // count the ordinary segments table: SQLite answers that from its index rather than scanning the FTS content
        // table on every search. Vector-only rows make the denominator slightly high for every term alike.
        var rows = 0
        try store.db.query("SELECT COUNT(*) FROM segments") { rows = Int($0.int(0)) }
        var frequency = Array(repeating: 0, count: flat.count)
        for batchStart in stride(from: 0, to: flat.count, by: 100) {
            let batch = Array(flat[batchStart..<min(batchStart + 100, flat.count)])
            let counts = batch.indices.map { index in
                "SELECT \(batchStart + index) AS pattern, COUNT(*) FROM fts WHERE fts MATCH ?"
            }.joined(separator: " UNION ALL ")
            try store.db.query(counts, batch.map { .text($0) }) { row in
                frequency[Int(row.int(0))] = Int(row.int(1))
            }
        }
        var position = 0
        return groups.map { alternatives in
            let counts = frequency[position..<position + alternatives.count]
            position += alternatives.count
            // A term no document can have (often one pair of an out-of-vocabulary name) must not dominate the
            // denominator: it can never be evidence, so it weighs nothing rather than looking maximally rare.
            guard let df = counts.filter({ $0 > 0 }).min() else { return 0 }
            let documents = Double(max(rows, 1)), frequency = Double(df)
            return log((documents - frequency + 0.5) / (frequency + 0.5) + 1)
        }
    }

    /// Whether keyword search finds `pattern` in any file.
    private func isIndexed(_ pattern: String) throws -> Bool {
        var found = false
        try store.db.query("SELECT 1 FROM fts WHERE fts MATCH ? LIMIT 1", [.text(pattern)]) { _ in found = true }
        return found
    }

    /// The query's words as an FTS5 OR-query.
    public static func ftsQuery(_ text: String, prefixLast: Bool = false) -> String? {
        let words = terms(text)
        guard !words.isEmpty else { return nil }
        return patterns(words, prefixLast: prefixLast).joined(separator: " OR ")
    }

    static let kindWords: [String: FileKind] = [
        "screenshot": .screenshot, "screenshots": .screenshot, "photo": .image, "photos": .image, "picture": .image,
        "pictures": .image, "image": .image, "images": .image, "pdf": .pdf, "pdfs": .pdf, "paper": .pdf,
        "papers": .pdf, "document": .doc, "documents": .doc, "note": .doc, "notes": .doc, "video": .video,
        "videos": .video, "clip": .video, "movie": .video, "audio": .audio, "song": .audio, "podcast": .audio,
        "voice": .audio, "sound": .audio,
        "স্ক্রিনশট": .screenshot, "ছবি": .image, "পিডিএফ": .pdf, "নোট": .doc, "ভিডিও": .video, "অডিও": .audio,
        "গান": .audio, "রেকর্ডিং": .audio,
        "لقطة": .screenshot, "صورة": .image, "صور": .image, "مستند": .doc, "ملاحظات": .doc, "فيديو": .video,
        "مقطع": .video, "صوت": .audio, "تسجيل": .audio, "اغنية": .audio,
        "截图": .screenshot, "截屏": .screenshot, "照片": .image, "图片": .image, "相片": .image,
        "视频": .video, "录像": .video, "录音": .audio, "音频": .audio, "歌曲": .audio,
        "文档": .doc, "笔记": .doc, "表格": .doc, "幻灯片": .doc, "代码": .code, "源码": .code,
    ]

    /// Kinds the query asks for ("…in a video", "screenshot of…", "ভিডিওতে"): a soft boost, not a filter. Bengali
    /// attaches case endings, so a Bengali kind word also counts at the start of a longer word.
    static func kindHints(_ text: String) -> Set<FileKind> {
        Set(SearchText.normalized(text).lowercased().components(separatedBy: CharacterSet.alphanumerics.inverted)
            .flatMap(ChineseTokenizer.terms(in:))
            .compactMap { word in
                kindWords[word] ?? kindWords.first { key, _ in
                    SearchText.inflects(key) && key.unicodeScalars.count >= 3 && word.hasPrefix(key)
                }?.value
            })
    }
}
