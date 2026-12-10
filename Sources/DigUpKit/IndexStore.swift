import Foundation

/// A file as the index knows it.
public struct FileRecord: Sendable {
    public let id: Int64
    public let path: String
    public let kind: FileKind
    public let size: Int64
    public let mtime: Double
    public let inode: UInt64
    public let device: UInt64
    public let state: String
    /// Why it was skipped or failed, or how far a long file has been read.
    public let detail: String?
}

/// What the second indexing phase has to embed for a queued segment.
public enum VectorJobInput: String, Sendable {
    case text
    case image
    case media   // the file itself must be decoded again (audio/video)
}

/// A segment whose content is already indexed but whose meaning vector still has to be embedded.
public struct VectorJob: Sendable {
    public let segment: Int64
    public let file: Int64
    public let modality: Modality
    public let prompt: String
    public let token: String
    public let kind: SegmentKind
    public let fileKind: FileKind
    public let input: VectorJobInput
    public let path: String
    public let loc: Double
}

/// SQLite settings and on-disk state that explain locking and write-ahead-log growth.
public struct DatabaseStats: Sendable {
    public let journalMode: String
    public let busyTimeoutMilliseconds: Int64
    public let walAutoCheckpointPages: Int64
    public let databaseBytes: Int64
    public let walBytes: Int64
    public let pageCount: Int64
    public let freePages: Int64
}

/// The on-disk index: one SQLite file with files, their segments (with fp16 vectors), and an FTS5 table.
///
/// Vectors live in the same database as everything else, so a crash can never leave them out of step with the
/// rows that describe them. At this scale (~20k vectors, ~30 MB) brute-force search over an in-memory copy is a
/// few milliseconds; no vector database needed.
public final class IndexStore {
    public let directory: URL
    public let db: Database
    static let schemaVersion: Int64 = 20

    /// Keyword search's tokenizer. Marks (M*) count as letters, so Bengali vowel signs and Arabic harakat stay inside
    /// their words: by default SQLite splits on them ("কলকাতায়" became "কলক", "ত", "য").
    static let tokenizer = "porter unicode61 remove_diacritics 2 categories 'L* N* Co M*'"
    /// Keyword search's table: words are matched in `body`, normalized (`SearchText`); `original` keeps the text as it's
    /// written when normalizing changed it (Traditional Chinese, Arabic with hamza or harakat, Bengali with joiners), for
    /// showing it.
    static let ftsColumns = "name, body, original UNINDEXED, tokenize = \"\(tokenizer)\""

    /// When set, `pending`, `pendingCount` and `counts` see only files under these folders: the app's helper sets the
    /// folders that are connected right now, so files on an unplugged drive neither fail nor count as waiting.
    public var scope: [String]? {
        didSet {
            guard let scope else { (scopeSQL, scopeValues) = ("", []); return }
            let ranges = scope.flatMap(Self.pathRanges(under:))
            scopeSQL = ranges.isEmpty ? " AND 0"
                : " AND (" + ranges.map { _ in "(path >= ? AND path < ?)" }.joined(separator: " OR ") + ")"
            scopeValues = ranges.flatMap { [SQLValue.text($0.from), .text($0.to)] }
        }
    }
    private var scopeSQL = ""
    private var scopeValues: [SQLValue] = []

    /// The ranges of the UNIQUE path index that hold the files under `folder`. Paths are stored as a walk reports them,
    /// which isn't always how the folder is spelled here: `standardizedFileURL` says /var where the walk says
    /// /private/var, and decomposes a name with accents or Hangul that the disk keeps precomposed ("Café", Google
    /// Drive's "내 드라이브"). Swift's `==` takes those for the same folder; SQLite compares bytes. So: a range for the
    /// folder as given, and one for its real path when that's spelled differently.
    static func pathRanges(under folder: String) -> [(from: String, to: String)] {
        var spellings = [folder]
        let real = FolderSelection.realPath(folder)
        if !real.utf8.elementsEqual(folder.utf8) { spellings.append(real) }
        return spellings.map { path in
            let prefix = path.hasSuffix("/") ? path : path + "/"
            return (prefix, prefix + "\u{10FFFF}")
        }
    }

    /// The main index's file in the index folder.
    public static let mainFile = "index.sqlite"
    /// The code index (`IndexOptions.code`) is a file of its own beside it: code search never moves the rest (its
    /// meaning scale, its keyword results, the vectors search keeps in memory), and turning it off deletes one file.
    public static let codeFile = "code.sqlite"

    public let file: URL
    var vectorStoreAppender: VectorStoreAppender?

    public init(directory: URL, file name: String = IndexStore.mainFile) throws {
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        self.directory = directory
        file = directory.appendingPathComponent(name)
        db = try Database(path: file.path)
        db.beforeCommit = { [weak self] in _ = self?.vectorStoreAppender?.flush() }
        // Missing removable-drive files are skipped only by this open helper: a new connection (or the next sync)
        // retries them, while they don't block the rest of this helper's vector queue.
        try db.execute("CREATE TEMP TABLE IF NOT EXISTS missing_vector_jobs(segment INTEGER PRIMARY KEY, token TEXT NOT NULL)")
        try migrate()
        VectorFileStore.initializeIfEmpty(in: self)
        VectorCache.cleanOldFiles(in: self, keeping: (try? vectorGeneration()) ?? -1)
        VectorFileStore.cleanOldFiles(in: self, keepingEpoch: VectorFileStore.currentEpoch(in: self))
    }

    deinit {
        vectorStoreAppender?.close()
        vectorStoreAppender = nil
    }

    /// Deletes the derived vector cache beside a database that is itself being deleted.
    public static func removeVectorCache(for file: URL) {
        VectorCache.removeAll(for: file)
        VectorFileStore.removeAll(for: file)
    }

    /// Bytes on disk: the database, its write-ahead log, and the persistent vector cache derived from it.
    public static func size(of file: URL) -> Int64 {
        var total = [file.path, file.path + "-wal"].reduce(0) { total, path in
            total + ((try? FileManager.default.attributesOfItem(atPath: path)[.size] as? Int64) ?? 0)
        }
        let stem = file.deletingPathExtension().lastPathComponent
        let prefixes = ["\(stem).vectors-", "\(stem).vstore-"]
        for name in (try? FileManager.default.contentsOfDirectory(atPath: file.deletingLastPathComponent().path)) ?? []
        where prefixes.contains(where: { name.hasPrefix($0) }) {
            total += (try? FileManager.default.attributesOfItem(
                atPath: file.deletingLastPathComponent().appendingPathComponent(name).path)[.size] as? Int64) ?? 0
        }
        return total
    }

    /// Locking and checkpoint behavior as SQLite reports it, plus the sizes a person can act on. Reading PRAGMAs is
    /// passive: this never runs a checkpoint or changes the database just to report on it.
    public func databaseStats() throws -> DatabaseStats {
        func intPragma(_ name: String) throws -> Int64 {
            var value: Int64 = 0
            try db.query("PRAGMA \(name)") { value = $0.int(0) }
            return value
        }
        var journalMode = "unknown"
        try db.query("PRAGMA journal_mode") { journalMode = $0.text(0) ?? "unknown" }
        func bytes(at path: String) -> Int64 {
            (try? FileManager.default.attributesOfItem(atPath: path)[.size] as? Int64) ?? 0
        }
        return DatabaseStats(journalMode: journalMode,
                             busyTimeoutMilliseconds: try intPragma("busy_timeout"),
                             walAutoCheckpointPages: try intPragma("wal_autocheckpoint"),
                             databaseBytes: bytes(at: file.path),
                             walBytes: bytes(at: file.path + "-wal"),
                             pageCount: try intPragma("page_count"),
                             freePages: try intPragma("freelist_count"))
    }

    /// Schema changes ship as one migration each, and the layout below was designed to need as few as possible
    /// (every forced migration is paid for by every user).
    private func migrate() throws {
        var version: Int64 = 0
        try db.query("PRAGMA user_version") { version = $0.int(0) }
        guard version <= Self.schemaVersion else {
            throw Database.Failure(message: "this index was made by a newer DigUp (schema \(version))")
        }
        guard version < Self.schemaVersion else { return }
        // The app and its helper can open the index at the same moment: one migrates while the other waits for it (up
        // to a minute, not the usual 5 s), then sees it done.
        try db.execute("PRAGMA busy_timeout = 60000")
        defer { try? db.execute("PRAGMA busy_timeout = 5000") }
        try db.transaction {
            try db.query("PRAGMA user_version") { version = $0.int(0) }
            if version == 0 { try create() }
            // Earlier migrations can requeue files, and replacement bookkeeping has to exist before they do.
            try db.execute("""
                CREATE TABLE IF NOT EXISTS replaced_segments(
                    file INTEGER NOT NULL,
                    segment INTEGER NOT NULL,
                    PRIMARY KEY(file, segment)
                );
                """)
            if version == 1 { try migrateKeywordSearch() }
            if (1...2).contains(version) { try migrateScreenshotText() }
            if (1...3).contains(version) { try migrateVectorNames() }
            if (1...4).contains(version) { try migrateLongFiles() }
            if (1...5).contains(version) { try migrateIdeographicProse() }
            if (1...6).contains(version) { try migrateIdeographicKeywords() }
            if (1...7).contains(version) { try migrateSimplifiedChineseKeywords() }
            if (1...8).contains(version) { try migrateDecimalFractionKeywords() }
            if (1...9).contains(version) { try migrateSentenceChunks() }
            if (1...10).contains(version) { try migrateOCRModality() }
            if (1...11).contains(version) { try migrateVectorQueue() }
            if (1...12).contains(version) { try migrateVectorJobInputs() }
            if (1...13).contains(version) { try migrateVectorGeneration() }
            if (1...14).contains(version) { try migrateSegmentGeneration() }
            if (1...15).contains(version) { try migrateVectorPromptHashes() }
            if (1...16).contains(version) { try migrateVectorFileInfoTrigger() }
            if (1...17).contains(version) { try migrateKeywordSegments() }
            if (1...18).contains(version) { try migrateVectorQueuePriority() }
            if (1...19).contains(version) { try migrateMediaVectorPolicies() }
        }
    }

    private func create() throws {
        try db.execute("""
            CREATE TABLE meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
            CREATE TABLE files(
                id INTEGER PRIMARY KEY,
                path TEXT NOT NULL UNIQUE,
                kind TEXT NOT NULL,
                size INTEGER NOT NULL,
                mtime REAL NOT NULL,
                inode INTEGER NOT NULL,
                device INTEGER NOT NULL,
                state TEXT NOT NULL DEFAULT 'pending',   -- pending | done | partial | skipped | failed
                detail TEXT,                              -- why skipped/failed, or how far a long file has been read
                info TEXT,                                -- JSON: pixels, pages, duration, date taken; read_to/read_end
                indexed_at REAL
            );
            CREATE INDEX files_inode ON files(device, inode);
            CREATE INDEX files_state ON files(state, kind);
            CREATE TABLE segments(
                id INTEGER PRIMARY KEY,
                file INTEGER NOT NULL REFERENCES files(id) ON DELETE CASCADE,
                kind TEXT NOT NULL,       -- SegmentKind
                modality TEXT NOT NULL,   -- Modality of the vector ('none' when there is no vector)
                loc REAL,                 -- PDF page number, or start second for audio/video
                loc_end REAL,
                excerpt TEXT,
                vec BLOB,                 -- 768 × float16, L2-normalized
                prompt_hash TEXT          -- exact embedding-input hash (text prompt or prepared media bytes)
            );
            CREATE INDEX segments_file ON segments(file);
            CREATE INDEX segments_prompt_hash ON segments(prompt_hash) WHERE prompt_hash IS NOT NULL;
            CREATE TABLE replaced_segments(
                file INTEGER NOT NULL,
                segment INTEGER NOT NULL,
                PRIMARY KEY(file, segment)
            );
            CREATE TABLE vector_queue(
                segment INTEGER PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
                file INTEGER NOT NULL,
                modality TEXT NOT NULL,
                prompt TEXT NOT NULL,
                token TEXT NOT NULL,
                input TEXT NOT NULL DEFAULT 'text',
                priority INTEGER NOT NULL,   -- text 0, image 1, media 2: cheap searchable prose finishes first
                immediate INTEGER NOT NULL,
                policy_skipped INTEGER NOT NULL DEFAULT 0,  -- paused by a media-vector folder policy, still recoverable
                queued_at REAL NOT NULL
            );
            CREATE INDEX vector_queue_file ON vector_queue(file);
            CREATE INDEX vector_queue_priority ON vector_queue(policy_skipped, priority, segment);
            CREATE TABLE media_vector_policies(
                path TEXT PRIMARY KEY,
                modalities TEXT NOT NULL,
                enabled INTEGER NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE media_vector_policy_events(
                id INTEGER PRIMARY KEY,
                path TEXT NOT NULL,
                modalities TEXT NOT NULL,
                action TEXT NOT NULL,
                revision INTEGER NOT NULL,
                at REAL NOT NULL
            );
            CREATE TABLE media_vector_missing(
                segment INTEGER PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
                file INTEGER NOT NULL,
                modality TEXT NOT NULL,
                input TEXT NOT NULL,
                immediate INTEGER NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX media_vector_missing_file ON media_vector_missing(file);
            CREATE VIRTUAL TABLE fts USING fts5(\(Self.ftsColumns));
            CREATE TABLE keyword_segments(
                segment INTEGER PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
                file INTEGER NOT NULL,
                kind TEXT NOT NULL
            ) WITHOUT ROWID;
            INSERT INTO meta(key, value) VALUES('media_policy_revision', '0');
            INSERT INTO meta(key, value) VALUES('vector_generation', '0');
            INSERT INTO meta(key, value) VALUES('vector_cache_id', lower(hex(randomblob(16))));
            CREATE TRIGGER vector_generation_insert AFTER INSERT ON segments WHEN NEW.vec IS NOT NULL BEGIN
                INSERT INTO meta(key, value) VALUES('vector_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            CREATE TRIGGER vector_generation_update AFTER UPDATE OF vec ON segments
            WHEN OLD.vec IS NOT NULL OR NEW.vec IS NOT NULL BEGIN
                INSERT INTO meta(key, value) VALUES('vector_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            CREATE TRIGGER vector_generation_delete AFTER DELETE ON segments WHEN OLD.vec IS NOT NULL BEGIN
                INSERT INTO meta(key, value) VALUES('vector_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            CREATE TRIGGER vector_generation_file_info AFTER UPDATE OF info, kind ON files
            WHEN (json_extract(OLD.info, '$.pages') IS NOT json_extract(NEW.info, '$.pages') OR OLD.kind != NEW.kind)
              AND EXISTS(SELECT 1 FROM segments WHERE file = NEW.id AND vec IS NOT NULL) BEGIN
                INSERT INTO meta(key, value) VALUES('vector_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            INSERT INTO meta(key, value) VALUES('segment_generation', '0');
            CREATE TRIGGER segment_generation_insert AFTER INSERT ON segments BEGIN
                INSERT INTO meta(key, value) VALUES('segment_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            CREATE TRIGGER segment_generation_update AFTER UPDATE OF file, kind ON segments BEGIN
                INSERT INTO meta(key, value) VALUES('segment_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            CREATE TRIGGER segment_generation_delete AFTER DELETE ON segments BEGIN
                INSERT INTO meta(key, value) VALUES('segment_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            PRAGMA user_version = \(Self.schemaVersion);
            """)
    }

    /// Schema 1 → 2: keyword search with whole Bengali and Arabic words (`tokenizer`) over normalized text
    /// (`SearchText`). The words are rebuilt from what's stored, without reading any file. PDFs whose text layer came
    /// out garbled (`PageTextProblem`) are queued again, to be read as pictures or by OCR.
    private func migrateKeywordSearch() throws {
        try db.execute("CREATE VIRTUAL TABLE fts_new USING fts5(\(Self.ftsColumns))")
        // Row by row: an index can hold tens of megabytes of text, and the app may be the one migrating.
        try db.query("SELECT rowid, name, body FROM fts") { row in
            let body = row.text(2) ?? ""
            try db.run("INSERT INTO fts_new(rowid, name, body, original) VALUES(?, ?, ?, ?)",
                       [.int(row.int(0)), .text(SearchText.normalized(row.text(1) ?? ""))] + Self.keywordText(body))
        }
        var garbled = Set<Int64>()
        try db.query("""
            SELECT s.file, fts.body FROM fts JOIN segments s ON s.id = fts.rowid JOIN files f ON f.id = s.file
            WHERE f.kind = 'pdf' AND s.kind IN ('page', 'page_image')
            """) { row in
            if PageTextProblem.check(row.text(1) ?? "") != nil { garbled.insert(row.int(0)) }
        }
        try db.execute("DROP TABLE fts; ALTER TABLE fts_new RENAME TO fts; PRAGMA user_version = 2;")
        for file in garbled { try requeue(file) }
    }

    /// Schema 2 → 3: a screenshot's OCR text is for keyword search only, and its meaning comes from the picture. The
    /// text vectors made screenshots outrank better matches in the evals; they go, nothing is read again.
    private func migrateScreenshotText() throws {
        try db.execute("UPDATE segments SET vec = NULL, modality = 'none' WHERE kind = 'ocr'; PRAGMA user_version = 3;")
    }

    /// Schema 3 → 4: indexes name their vectors by a vector version, not by the llama.cpp build that made them, so a
    /// llama.cpp update that leaves the vectors alone keeps the index (`LlamaEmbedder.vectorVersion`). Every index so
    /// far comes from b11461, which made version 1. Nothing is embedded again.
    private func migrateVectorNames() throws {
        try db.execute("""
            UPDATE meta SET value = replace(value, ' llama.cpp-b11461-metal ', ' llama.cpp-vectors1 ')
            WHERE key IN ('fingerprint', 'vector_source');
            PRAGMA user_version = 4;
            """)
    }

    /// Schema 4 → 5: long files are finished after the first pass (`Indexer.finishLongFiles`), from where they stopped,
    /// which until now was always page 30 of a PDF over 50 pages (already `partial`) and chunk 40 of a document (`done`,
    /// with 40 chunks). Those documents become `partial`; how many chunks they have is guessed from their length until
    /// the later pass counts them. And text that's mostly digits loses its vectors (`SearchText.hasWords`), as it
    /// would if it were indexed now. Nothing is read or embedded here.
    private func migrateLongFiles() throws {
        var digits: [Int64] = []
        try db.query("""
            SELECT s.id, coalesce(fts.original, fts.body) FROM segments s JOIN fts ON fts.rowid = s.id
            WHERE s.kind IN ('page', 'chunk') AND s.vec IS NOT NULL
            """) { row in
            if !SearchText.hasWords(row.text(1) ?? "") { digits.append(row.int(0)) }
        }
        for id in digits { try db.run("UPDATE segments SET vec = NULL, modality = 'none' WHERE id = ?", [.int(id)]) }
        let limits = IndexOptions()
        try db.execute("""
            UPDATE files SET detail = 'read to page 30', info = json_set(info, '$.read_to', '30', '$.read_end',
                CAST(MIN(CAST(json_extract(info, '$.pages') AS INTEGER), \(limits.maxPages)) AS TEXT))
            WHERE kind = 'pdf' AND state = 'partial' AND info IS NOT NULL;
            UPDATE files SET state = 'partial', detail = 'read to chunk 40', info = json_set(info, '$.read_to', '40',
                '$.read_end', CAST(MIN(MAX(41, (CAST(json_extract(info, '$.chars') AS INTEGER) + 1599) / 1600),
                                       \(limits.maxChunks)) AS TEXT))
            WHERE kind = 'doc' AND state = 'done' AND json_extract(info, '$.chunks') = '40';
            PRAGMA user_version = 5;
            """)
    }
    /// Schema 5 → 6: prose in Chinese, Japanese and Korean counts toward a vector now (`SearchText.hasProse`): it is
    /// written without spaces between words, so it never reached the word count before, and its chunks and pages were
    /// indexed for keyword search only. Files holding such segments are read and embedded again; the ones keyword-only
    /// for other reasons (digits, stubs) still don't read as prose and stay as they are.
    private func migrateIdeographicProse() throws {
        var files = Set<Int64>()
        try db.query("""
            SELECT s.file, coalesce(fts.original, fts.body) FROM segments s JOIN fts ON fts.rowid = s.id
            WHERE s.kind IN ('page', 'chunk') AND s.vec IS NULL
            """) { row in
            if SearchText.hasProse(row.text(1) ?? "") { files.insert(row.int(0)) }
        }
        for file in files { try requeueWhenRead(file) }
        try db.execute("PRAGMA user_version = 6;")
    }

    /// Schema 6 → 7: an ideograph is a word of its own in keyword search (`SearchText.segmented`): an unspaced
    /// Chinese, Japanese or Korean sentence was one long FTS word that only a prefix of itself could match, so a
    /// word in the middle of it was never found. The FTS table is rebuilt with the text segmented; nothing is read
    /// or embedded again.
    private func migrateIdeographicKeywords() throws {
        try rebuildKeywordSearch(version: 7)
    }

    /// Schema 7 → 8: Traditional Chinese folds to Simplified in `SearchText.normalized`, so keyword search has to be
    /// rewritten in the new spelling. The original text is still kept for showing it; nothing is read or embedded again.
    private func migrateSimplifiedChineseKeywords() throws {
        try rebuildKeywordSearch(version: 8)
    }

    /// Schema 8 → 9: decimal fractions carry a sentinel token in keyword search, so "1米" is not adjacent inside
    /// "2.1米" merely because FTS drops the point. The FTS table is rewritten from the text it already holds.
    private func migrateDecimalFractionKeywords() throws {
        try rebuildKeywordSearch(version: 9)
    }

    /// Schema 9 → 10: document chunks are sentence-aware and smaller for CJK text. Documents are read again when
    /// they are next reached, keeping their old chunks searchable until the replacement transaction commits.
    private func migrateSentenceChunks() throws {
        var files: [Int64] = []
        try db.query("SELECT id FROM files WHERE kind = 'doc' AND state IN ('done', 'partial')") {
            files.append($0.int(0))
        }
        // Remember which rows the requeued documents are replacing. The first new step of a long document can't
        // stand in for its old later chunks yet, so those rows stay until the replacement's last step commits.
        if !files.isEmpty {
            let list = files.map(String.init).joined(separator: ",")
            try db.execute("""
                INSERT OR IGNORE INTO replaced_segments(file, segment)
                SELECT file, id FROM segments WHERE file IN (\(list)) AND kind != 'name';
                """)
        }
        for file in files { try requeueWhenRead(file) }
        try db.execute("PRAGMA user_version = 10;")
    }

    /// Schema 10 → 11: screenshots' OCR text gets a semantic vector in its own modality. The screenshot is read and
    /// embedded again when it is next reached; until then its old image vector and OCR keyword text stay searchable.
    private func migrateOCRModality() throws {
        var files: [Int64] = []
        try db.query("""
            SELECT DISTINCT f.id FROM files f
            JOIN segments s ON s.file = f.id JOIN fts ON fts.rowid = s.id
            WHERE f.kind = 'screenshot' AND f.state = 'done' AND s.kind = 'ocr'
              AND length(coalesce(fts.original, fts.body, s.excerpt, '')) >= 12
            """) { files.append($0.int(0)) }
        for file in files { try requeueWhenRead(file) }
        try db.execute("PRAGMA user_version = 11;")
    }

    /// Rewrites keyword search's normalized text with the current normalizer and segmenter.
    private func rebuildKeywordSearch(version: Int64) throws {
        try db.execute("CREATE VIRTUAL TABLE fts_new USING fts5(\(Self.ftsColumns))")
        try db.query("SELECT rowid, name, body, original FROM fts") { row in
            let text = row.text(3) ?? row.text(2) ?? ""
            try db.run("INSERT INTO fts_new(rowid, name, body, original) VALUES(?, ?, ?, ?)",
                       [.int(row.int(0)), .text(SearchText.segmented(SearchText.normalized(row.text(1) ?? "")))]
                           + Self.keywordText(text))
        }
        try db.execute("DROP TABLE fts; ALTER TABLE fts_new RENAME TO fts; PRAGMA user_version = \(version);")
    }

    /// Schema 11 → 12: deferred embedding bookkeeping. The table starts empty; adding it does not re-read or
    /// re-embed anything, it only lets new indexing make text searchable before its vectors are ready.
    private func migrateVectorQueue() throws {
        try db.execute("""
            CREATE TABLE IF NOT EXISTS vector_queue(
                segment INTEGER PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
                file INTEGER NOT NULL,
                modality TEXT NOT NULL,
                prompt TEXT NOT NULL,
                token TEXT NOT NULL,
                immediate INTEGER NOT NULL,
                queued_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS vector_queue_file ON vector_queue(file);
            PRAGMA user_version = 12;
            """)
    }

    /// Schema 12 → 13: text prompts and rendered media need different second-phase inputs. Rows already queued are
    /// all text, so the default is exactly their existing meaning.
    private func migrateVectorJobInputs() throws {
        var hasInput = false
        try db.query("PRAGMA table_info(vector_queue)") { row in
            if row.text(1) == "input" { hasInput = true }
        }
        if !hasInput {
            try db.execute("ALTER TABLE vector_queue ADD COLUMN input TEXT NOT NULL DEFAULT 'text'")
        }
        try db.execute("PRAGMA user_version = 13")
    }

    /// Schema 13 -> 14: a generation number for the facts the persistent vector cache stores. SQLite triggers make any
    /// vector insert, update or delete (and the long-PDF page count its calibration depends on) a new generation even
    /// when the writer is another process.
    private func migrateVectorGeneration() throws {
        try db.execute("""
            INSERT OR IGNORE INTO meta(key, value) VALUES('vector_generation', '0');
            INSERT OR IGNORE INTO meta(key, value) VALUES('vector_cache_id', lower(hex(randomblob(16))));
            CREATE TRIGGER IF NOT EXISTS vector_generation_insert AFTER INSERT ON segments WHEN NEW.vec IS NOT NULL BEGIN
                INSERT INTO meta(key, value) VALUES('vector_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            CREATE TRIGGER IF NOT EXISTS vector_generation_update AFTER UPDATE OF vec ON segments
            WHEN OLD.vec IS NOT NULL OR NEW.vec IS NOT NULL BEGIN
                INSERT INTO meta(key, value) VALUES('vector_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            CREATE TRIGGER IF NOT EXISTS vector_generation_delete AFTER DELETE ON segments WHEN OLD.vec IS NOT NULL BEGIN
                INSERT INTO meta(key, value) VALUES('vector_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            CREATE TRIGGER IF NOT EXISTS vector_generation_file_info AFTER UPDATE OF info, kind ON files
            WHEN (json_extract(OLD.info, '$.pages') IS NOT json_extract(NEW.info, '$.pages') OR OLD.kind != NEW.kind)
              AND EXISTS(SELECT 1 FROM segments WHERE file = NEW.id AND vec IS NOT NULL) BEGIN
                INSERT INTO meta(key, value) VALUES('vector_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            PRAGMA user_version = 14;
            """)
    }

    /// Schema 14 -> 15: a generation number for the segment-id-to-file mapping keyword search keeps in memory.
    /// Unlike vector generation it changes on every segment insert or delete, not only embedded rows.
    private func migrateSegmentGeneration() throws {
        try db.execute("""
            INSERT OR IGNORE INTO meta(key, value) VALUES('segment_generation', '0');
            CREATE INDEX IF NOT EXISTS segments_keyword_map ON segments(id, file, kind);
            CREATE TRIGGER IF NOT EXISTS segment_generation_insert AFTER INSERT ON segments BEGIN
                INSERT INTO meta(key, value) VALUES('segment_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            CREATE TRIGGER IF NOT EXISTS segment_generation_update AFTER UPDATE OF file, kind ON segments BEGIN
                INSERT INTO meta(key, value) VALUES('segment_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            CREATE TRIGGER IF NOT EXISTS segment_generation_delete AFTER DELETE ON segments BEGIN
                INSERT INTO meta(key, value) VALUES('segment_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            PRAGMA user_version = 15;
            """)
    }

    /// Schema 15 -> 16: remember which exact embedding input produced each vector. Repeated chunks, copied files and
    /// repeated PDF template pages can then reuse an already embedded vector instead of paying for the model again.
    private func migrateVectorPromptHashes() throws {
        var hasColumn = false
        try db.query("PRAGMA table_info(segments)") { row in
            if row.text(1) == "prompt_hash" { hasColumn = true }
        }
        if !hasColumn { try db.execute("ALTER TABLE segments ADD COLUMN prompt_hash TEXT") }
        try db.execute("""
            CREATE INDEX IF NOT EXISTS segments_prompt_hash ON segments(prompt_hash) WHERE prompt_hash IS NOT NULL;
            PRAGMA user_version = 16;
            """)
    }

    /// Schema 16 -> 17: file metadata only invalidates vector facts when that file has vectors. Two-phase indexing
    /// writes a PDF's page count before its pages are embedded; invalidating the vector store then would make its
    /// first appended generation unreachable for no semantic reason.
    private func migrateVectorFileInfoTrigger() throws {
        try db.execute("""
            DROP TRIGGER IF EXISTS vector_generation_file_info;
            CREATE TRIGGER vector_generation_file_info AFTER UPDATE OF info, kind ON files
            WHEN (json_extract(OLD.info, '$.pages') IS NOT json_extract(NEW.info, '$.pages') OR OLD.kind != NEW.kind)
              AND EXISTS(SELECT 1 FROM segments WHERE file = NEW.id AND vec IS NOT NULL) BEGIN
                INSERT INTO meta(key, value) VALUES('vector_generation', '1')
                ON CONFLICT(key) DO UPDATE SET value = CAST(CAST(value AS INTEGER) + 1 AS TEXT);
            END;
            PRAGMA user_version = 17;
            """)
    }

    /// Schema 17 -> 18: keyword search's in-memory rowid map is kept in its own clustered table. Scanning that table
    /// avoids an FTS-rowid-to-segment primary-key lookup for every row when a search process builds the map.
    private func migrateKeywordSegments() throws {
        try db.execute("""
            CREATE TABLE IF NOT EXISTS keyword_segments(
                segment INTEGER PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
                file INTEGER NOT NULL,
                kind TEXT NOT NULL
            ) WITHOUT ROWID;
            DELETE FROM keyword_segments;
            INSERT INTO keyword_segments(segment, file, kind)
            SELECT fts.rowid, segments.file, segments.kind FROM fts
            JOIN segments ON segments.id = fts.rowid ORDER BY fts.rowid;
            DROP INDEX IF EXISTS segments_keyword_map;
            PRAGMA user_version = 18;
            """)
    }

    /// Schema 18 -> 19: cheap text vectors go before pictures and media decoding in the persistent queue. The
    /// priority column lets each batch take the next rows straight from an index rather than sorting a large queue.
    private func migrateVectorQueuePriority() throws {
        var hasColumn = false
        try db.query("PRAGMA table_info(vector_queue)") { row in
            if row.text(1) == "priority" { hasColumn = true }
        }
        if !hasColumn { try db.execute("ALTER TABLE vector_queue ADD COLUMN priority INTEGER NOT NULL DEFAULT 1") }
        try db.execute("""
            UPDATE vector_queue SET priority = CASE input WHEN 'text' THEN 0 WHEN 'image' THEN 1 ELSE 2 END;
            CREATE INDEX IF NOT EXISTS vector_queue_priority ON vector_queue(priority, segment);
            PRAGMA user_version = 19;
            """)
    }

    /// Schema 19 -> 20: folder rules can pause new media semantic vectors without deleting their pending jobs.
    /// Paused rows stay recoverable in `vector_queue` and simply leave the active work set.
    private func migrateMediaVectorPolicies() throws {
        var hasColumn = false
        try db.query("PRAGMA table_info(vector_queue)") { row in
            if row.text(1) == "policy_skipped" { hasColumn = true }
        }
        if !hasColumn {
            try db.execute("ALTER TABLE vector_queue ADD COLUMN policy_skipped INTEGER NOT NULL DEFAULT 0")
        }
        try db.execute("""
            DROP INDEX IF EXISTS vector_queue_priority;
            CREATE INDEX vector_queue_priority ON vector_queue(policy_skipped, priority, segment);
            CREATE TABLE IF NOT EXISTS media_vector_policies(
                path TEXT PRIMARY KEY,
                modalities TEXT NOT NULL,
                enabled INTEGER NOT NULL,
                created_at REAL NOT NULL,
                updated_at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS media_vector_policy_events(
                id INTEGER PRIMARY KEY,
                path TEXT NOT NULL,
                modalities TEXT NOT NULL,
                action TEXT NOT NULL,
                revision INTEGER NOT NULL,
                at REAL NOT NULL
            );
            CREATE TABLE IF NOT EXISTS media_vector_missing(
                segment INTEGER PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
                file INTEGER NOT NULL,
                modality TEXT NOT NULL,
                input TEXT NOT NULL,
                immediate INTEGER NOT NULL,
                created_at REAL NOT NULL
            );
            CREATE INDEX IF NOT EXISTS media_vector_missing_file ON media_vector_missing(file);
            INSERT OR IGNORE INTO meta(key, value) VALUES('media_policy_revision', '0');
            PRAGMA user_version = 20;
            """)
    }

    func segmentGeneration() throws -> Int64 {
        try meta("segment_generation").flatMap(Int64.init) ?? 0
    }

    func vectorGeneration() throws -> Int64 {
        try meta("vector_generation").flatMap(Int64.init) ?? 0
    }

    func vectorCacheID() throws -> String {
        try meta("vector_cache_id") ?? "missing"
    }

    // MARK: Meta

    public func meta(_ key: String) throws -> String? {
        var value: String?
        try db.query("SELECT value FROM meta WHERE key = ?", [.text(key)]) { value = $0.text(0) }
        return value
    }

    public func setMeta(_ key: String, _ value: String?) throws {
        if let value {
            try db.run("INSERT INTO meta(key, value) VALUES(?, ?) ON CONFLICT(key) DO UPDATE SET value = excluded.value",
                       [.text(key), .text(value)])
        } else {
            try db.run("DELETE FROM meta WHERE key = ?", [.text(key)])
        }
    }

    // MARK: Files

    static let fileColumns = "id, path, kind, size, mtime, inode, device, state, detail"

    static func record(_ row: Statement) -> FileRecord {
        FileRecord(id: row.int(0), path: row.text(1) ?? "", kind: FileKind(rawValue: row.text(2) ?? "") ?? .doc,
                   size: row.int(3), mtime: row.double(4), inode: UInt64(bitPattern: row.int(5)),
                   device: UInt64(bitPattern: row.int(6)), state: row.text(7) ?? "pending", detail: row.text(8))
    }

    /// Whether any indexed file is known under this folder, in either the spelling given or its resolved spelling.
    public func hasFiles(under folder: String) throws -> Bool {
        let ranges = Self.pathRanges(under: folder)
        let sql = ranges.map { _ in "(path >= ? AND path < ?)" }.joined(separator: " OR ")
        var found = false
        try db.query("SELECT 1 FROM files WHERE \(sql) LIMIT 1",
                     ranges.flatMap { [SQLValue.text($0.from), .text($0.to)] }) { _ in found = true }
        return found
    }

    /// Every file under one of `roots`.
    public func files(under roots: [String]) throws -> [FileRecord] {
        var out: [FileRecord] = []
        var seen = Set<Int64>()   // each file once, also where two spellings of a folder meet
        // A folder inside another one listed is already covered.
        for root in roots where !roots.contains(where: { FolderSelection.isInside(root, $0) }) {
            for range in Self.pathRanges(under: root) {
                try db.query("SELECT \(Self.fileColumns) FROM files WHERE path >= ? AND path < ?",
                             [.text(range.from), .text(range.to)]) { row in
                    let record = Self.record(row)
                    if seen.insert(record.id).inserted { out.append(record) }
                }
            }
        }
        return out
    }

    /// Adds a file and its name row. Filename-only files are done at once: there is no content extraction to wait for.
    @discardableResult
    public func insert(_ file: Candidate) throws -> Int64 {
        try db.transaction {   // the row and its name entry together
            let nameOnly = file.kind == .file
            try db.run("""
                INSERT INTO files(path, kind, size, mtime, inode, device, state, indexed_at)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """, [.text(file.path), .text(file.kind.rawValue), .int(file.size), .double(file.mtime),
                       .int(Int64(bitPattern: file.inode)), .int(Int64(bitPattern: file.device)),
                       .text(nameOnly ? "done" : "pending"),
                       nameOnly ? .double(Date().timeIntervalSince1970) : .null])
            let id = db.lastInsertID
            try addNameRow(file: id, path: file.path)
            return id
        }
    }

    /// Refreshes a filename-only row's metadata after the bytes changed. Its searchable text is only the path, which
    /// did not change, so the name segment and the done state stay as they are.
    public func updateNameOnly(_ id: Int64, as file: Candidate) throws {
        try db.run("""
            UPDATE files SET kind = ?, size = ?, mtime = ?, inode = ?, device = ?, state = 'done', detail = NULL,
                info = NULL, indexed_at = ? WHERE id = ?
            """, [.text(file.kind.rawValue), .int(file.size), .double(file.mtime),
                   .int(Int64(bitPattern: file.inode)), .int(Int64(bitPattern: file.device)),
                   .double(Date().timeIntervalSince1970), .int(id)])
    }

    /// The file changed on disk: drop what was extracted from it and queue it again.
    public func requeue(_ id: Int64, as file: Candidate) throws {
        try db.transaction {
            try deleteSegments(of: id, keepingName: true)
            try db.run("""
                UPDATE files SET kind = ?, size = ?, mtime = ?, inode = ?, device = ?, state = 'pending', detail = NULL,
                    info = NULL, indexed_at = NULL WHERE id = ?
                """, [.text(file.kind.rawValue), .int(file.size), .double(file.mtime),
                      .int(Int64(bitPattern: file.inode)), .int(Int64(bitPattern: file.device)), .int(id)])
        }
    }

    /// Extract and embed the file again, as it is (after a better way to read it arrived).
    func requeue(_ id: Int64) throws {
        try db.transaction {
            try deleteSegments(of: id, keepingName: true)
            try db.run("UPDATE files SET state = 'pending', detail = NULL, info = NULL, indexed_at = NULL WHERE id = ?",
                       [.int(id)])
        }
    }

    /// Extract and embed the file again when it's next read, keeping what the index has until then: a file on a
    /// drive that's away stays searchable as it was instead of losing its text and vectors to the requeue. The old
    /// segments go in the transaction that writes the new ones (`Indexer.commit`). Only the state flips: `info`
    /// (the chunk count the preview locates a match by) describes the segments that are still there.
    func requeueWhenRead(_ id: Int64) throws {
        try db.run("UPDATE files SET state = 'pending' WHERE id = ?", [.int(id)])
    }

    /// Same inode, size and date at a new path: a move or rename. Only the path changes; nothing is re-embedded.
    /// (Screenshot tools move screenshots into project folders all the time.)
    public func move(_ id: Int64, to path: String) throws {
        try db.transaction {   // the path and its name entry together
            try db.run("UPDATE files SET path = ? WHERE id = ?", [.text(path), .int(id)])
            try db.run("""
                UPDATE fts SET name = ?, body = ? WHERE rowid IN (SELECT id FROM segments WHERE file = ? AND kind = 'name')
                """, [.text(SearchText.segmented(SearchText.normalized(Self.nameText(path)))),
                      .text(SearchText.segmented(SearchText.normalized(Self.folderText(path)))),
                      .int(id)])
        }
    }

    public func delete(_ id: Int64) throws {
        try db.run("DELETE FROM fts WHERE rowid IN (SELECT id FROM segments WHERE file = ?)", [.int(id)])
        try db.run("DELETE FROM replaced_segments WHERE file = ?", [.int(id)])
        try db.run("DELETE FROM files WHERE id = ?", [.int(id)])
    }

    /// Removes every file that isn't under one of `roots` (folders taken out of the app). Returns how many went.
    @discardableResult
    public func prune(keepingUnder roots: [String]) throws -> Int {
        let prefixes = roots.flatMap { Self.pathRanges(under: $0).map(\.from) }   // a folder under /var: /private/var too
        var gone: [Int64] = []
        try db.query("SELECT id, path FROM files") { row in
            let path = row.text(1) ?? ""
            if !prefixes.contains(where: { path.hasPrefix($0) }) { gone.append(row.int(0)) }
        }
        guard !gone.isEmpty else { return 0 }
        try db.transaction {
            for id in gone { try delete(id) }
        }
        return gone.count
    }

    /// Queues every file again and forgets the fingerprint (after the model or settings changed).
    public func resetAll() throws {
        try db.transaction {
            try db.run("DELETE FROM fts WHERE rowid IN (SELECT id FROM segments WHERE kind != 'name')")
            try db.run("DELETE FROM segments WHERE kind != 'name'")
            try db.run("DELETE FROM replaced_segments")
            try db.run("UPDATE files SET state = 'pending', detail = NULL, info = NULL, indexed_at = NULL")
            try setMeta("fingerprint", nil)
        }
    }

    /// Files waiting to be embedded, in indexing order; `only` narrows it to some files (just-added ones).
    public func pending(limit: Int?, only ids: Set<Int64>? = nil) throws -> [FileRecord] {
        var out: [FileRecord] = []
        if let ids, ids.isEmpty { return out }
        let filter = ids.map { " AND id IN (\($0.map(String.init).joined(separator: ",")))" } ?? ""
        try db.query("""
            SELECT \(Self.fileColumns) FROM files WHERE state = 'pending'\(filter)\(scopeSQL)
            ORDER BY \(FileKind.indexingOrderSQL), mtime DESC LIMIT ?
            """, scopeValues + [.int(Int64(limit ?? -1))]) { out.append(Self.record($0)) }
        return out
    }

    public func pendingCount() throws -> Int {
        var count = 0
        try db.query("SELECT COUNT(*) FROM files WHERE state = 'pending'\(scopeSQL)", scopeValues) {
            count = Int($0.int(0))
        }
        return count
    }

    /// Long files with pages or chunks still to read after their first step, in indexing order (`pending`'s).
    public func unfinished() throws -> [FileRecord] {
        var out: [FileRecord] = []
        try db.query("""
            SELECT \(Self.fileColumns) FROM files WHERE state = 'partial'\(scopeSQL)
            ORDER BY \(FileKind.indexingOrderSQL), mtime DESC
            """, scopeValues) { out.append(Self.record($0)) }
        return out
    }

    /// How many long files are unfinished, and how many of their pages and chunks are left to read.
    public func unfinishedCount() throws -> (files: Int, left: Int) {
        var count = (files: 0, left: 0)
        try db.query("""
            SELECT COUNT(*), SUM(MAX(0, CAST(json_extract(info, '$.read_end') AS INTEGER)
                                      - CAST(json_extract(info, '$.read_to') AS INTEGER)))
            FROM files WHERE state = 'partial'\(scopeSQL)
            """, scopeValues) { count = (Int($0.int(0)), Int($0.int(1))) }
        return count
    }

    /// What indexing learned about a file (`finish`'s `info`).
    public func info(of id: Int64) throws -> [String: String] {
        var info: [String: String] = [:]
        try db.query("SELECT info FROM files WHERE id = ?", [.int(id)]) { row in
            if let json = row.text(0)?.data(using: .utf8) {
                info = (try? JSONSerialization.jsonObject(with: json) as? [String: String]) ?? [:]
            }
        }
        return info
    }

    /// The last page or chunk stored for a file (where a long file's reading got to, when its info doesn't say).
    func lastPlace(of id: Int64) throws -> Int? {
        var last: Int?
        try db.query("SELECT MAX(loc) FROM segments WHERE file = ? AND kind IN ('page', 'page_image', 'chunk')",
                     [.int(id)]) { last = $0.isNull(0) ? nil : Int($0.double(0)) }
        return last
    }

    public func finish(_ id: Int64, state: String, detail: String? = nil, info: [String: String] = [:]) throws {
        let json = info.isEmpty ? nil : (try? JSONSerialization.data(withJSONObject: info, options: [.sortedKeys]))
            .flatMap { String(data: $0, encoding: .utf8) }
        try db.run("UPDATE files SET state = ?, detail = ?, info = ?, indexed_at = ? WHERE id = ?",
                   [.text(state), .optional(detail), .optional(json), .double(Date().timeIntervalSince1970), .int(id)])
    }

    /// Files read once more because DigUp reads them better now, each kind once per index (the schema stays as it was,
    /// so an older DigUp still opens the index): PDFs with pages read as pictures, whose words come from OCR now
    /// (`meta` "scans_ocr"), pictures that couldn't be read at all, like SVGs, which AppKit draws now
    /// ("pictures_drawn"), and on Intel Macs the pictures the old Metal GPU path timed out on ("intel_encoder_retry").
    /// Only where this machine does either. Returns how many files.
    @discardableResult
    public func readAgainOnce() throws -> Int {
        var files = Set<Int64>(), flags: [String] = []
        if OCR.isAvailable, try meta("scans_ocr") == nil {
            try db.query("SELECT DISTINCT file FROM segments WHERE kind = 'page_image'") { files.insert($0.int(0)) }
            flags.append("scans_ocr")
        }
        if ImageExtractor.drawsVectorPictures, try meta("pictures_drawn") == nil {
            try db.query("SELECT id FROM files WHERE kind = 'image' AND state = 'skipped' AND detail = ?",
                         [.text(ExtractError.tooSmall(0, 0).description)]) { files.insert($0.int(0)) }
            flags.append("pictures_drawn")
        }
        if ImageExtractor.readsRawPictures, try meta("raw_pictures") == nil {
            try db.query("""
                SELECT id FROM files WHERE kind = 'image' AND state = 'failed' AND detail LIKE 'unreadable: RAW pictures%'
                """) { files.insert($0.int(0)) }
            flags.append("raw_pictures")
        }
        #if arch(x86_64) && os(macOS)
        if ProcessInfo.processInfo.environment["DIGUP_DEVICE"] != "gpu", try meta("intel_encoder_retry") == nil {
            try db.query("SELECT id FROM files WHERE state = 'failed' AND detail LIKE 'the encoder failed%'") {
                files.insert($0.int(0))
            }
            flags.append("intel_encoder_retry")
        }
        #endif
        guard !flags.isEmpty else { return 0 }
        try db.transaction {
            for file in files { try requeue(file) }
            for flag in flags { try setMeta(flag, "1") }
        }
        return files.count
    }

    /// A file the indexing helper had to stop on (reading it ran away): it isn't read again until it changes. A long
    /// file that was being finished keeps what was read of it. False when no file has that path.
    @discardableResult
    public func markStopped(_ path: String, why: String) throws -> Bool {
        var found: (id: Int64, state: String)?
        try db.query("SELECT id, state FROM files WHERE path = ?", [.text(path)]) { found = ($0.int(0), $0.text(1) ?? "") }
        guard let found else { return false }
        if found.state == "partial" {
            try finish(found.id, state: "done", detail: "The rest couldn't be read: it \(why)")
        } else {
            try finish(found.id, state: "failed", detail: "It \(why)")
        }
        return true
    }

    // MARK: Segments

    /// Whether this segment's vector takes part in z-score calibration. This mirrors the row selection in
    /// `Searcher.reload`, computed here so an appended vector-store row need not be recalculated on every load.
    private func vectorSetsScale(file: Int64, kind: SegmentKind, loc: Double?) -> Bool {
        var fileKind = ""
        var pages = 0
        do {
            try db.query("""
                SELECT kind, CAST(json_extract(info, '$.pages') AS INTEGER) FROM files WHERE id = ?
                """, [.int(file)]) { row in
                fileKind = row.text(0) ?? ""
                pages = Int(row.int(1))
            }
        } catch { return true }
        let steps = IndexOptions()
        let place = Int(loc ?? 0)
        let later = fileKind == FileKind.pdf.rawValue
            ? kind != .chunk && pages > steps.bigPDFPages && place > steps.pdfStep
            : kind == .chunk && place > steps.docStep
        return !later
    }

    /// Adds a segment; `text` goes into keyword search (normalized, see `SearchText`), `vector` into meaning search.
    @discardableResult
    public func addSegment(file: Int64, kind: SegmentKind, modality: Modality, loc: Double? = nil, locEnd: Double? = nil,
                           excerpt: String? = nil, text: String? = nil, vector: [Float]? = nil,
                           promptHash: String? = nil) throws -> Int64 {
        let setsScale = vector == nil ? true : vectorSetsScale(file: file, kind: kind, loc: loc)
        let halfVector = vector.map(Vectors.half)
        return try db.transaction {   // the segment and its keyword text together
            let generationBefore = try vectorGeneration()
            try db.run("""
                INSERT INTO segments(file, kind, modality, loc, loc_end, excerpt, vec, prompt_hash)
                VALUES(?, ?, ?, ?, ?, ?, ?, ?)
                """, [.int(file), .text(kind.rawValue), .text(vector == nil ? Modality.none.rawValue : modality.rawValue),
                      .optional(loc), .optional(locEnd), .optional(excerpt),
                      halfVector.map(SQLValue.blob) ?? .null, promptHash.map(SQLValue.text) ?? .null])
            let id = db.lastInsertID
            if let halfVector {
                VectorFileStore.append(to: self, expectedGeneration: generationBefore, segment: id, file: file,
                                       modality: modality, setsScale: setsScale, halfVector: halfVector)
            }
            if let text, !text.isEmpty {
                try db.run("INSERT INTO fts(rowid, name, body, original) VALUES(?, '', ?, ?)",
                           [.int(id)] + Self.keywordText(text))
                try db.run("INSERT INTO keyword_segments(segment, file, kind) VALUES(?, ?, ?)",
                           [.int(id), .int(file), .text(kind.rawValue)])
            }
            return id
        }
    }

    /// `body` and `original` for keyword search: the normalized text with every ideograph a word of its own
    /// (`SearchText.segmented`: an unspaced Chinese sentence is otherwise one long word nothing typed can match),
    /// and the text as written if that differs.
    static func keywordText(_ text: String) -> [SQLValue] {
        let prepared = SearchText.segmented(SearchText.normalized(text))
        return [.text(prepared), prepared == text ? .null : .text(text)]
    }

    private func addNameRow(file: Int64, path: String) throws {
        try db.run("INSERT INTO segments(file, kind, modality) VALUES(?, 'name', 'none')", [.int(file)])
        let segment = db.lastInsertID
        try db.run("INSERT INTO fts(rowid, name, body) VALUES(?, ?, ?)",
                   [.int(segment), .text(SearchText.segmented(SearchText.normalized(Self.nameText(path)))),
                    .text(SearchText.segmented(SearchText.normalized(Self.folderText(path))))])
        try db.run("INSERT INTO keyword_segments(segment, file, kind) VALUES(?, ?, 'name')", [.int(segment), .int(file)])
    }

    /// Queues a segment for the second indexing phase. The row references the segment with `ON DELETE CASCADE`:
    /// reindexing or deleting the file before the model gets there removes the stale job too, so a reused SQLite
    /// rowid can never receive a vector embedded for older text.
    @discardableResult
    func queueVector(segment: Int64, file: Int64, modality: Modality, prompt: String, immediate: Bool,
                     input: VectorJobInput = .text) throws -> String {
        let priority: Int
        switch input {
        case .text: priority = 0
        case .image: priority = 1
        case .media: priority = 2
        }
        let token = UUID().uuidString
        try db.run("""
            INSERT INTO vector_queue(segment, file, modality, prompt, token, input, priority, immediate,
                                     policy_skipped, queued_at)
            VALUES(?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """, [.int(segment), .int(file), .text(modality.rawValue), .text(prompt), .text(token),
                  .text(input.rawValue), .int(Int64(priority)), .int(immediate ? 1 : 0),
                  .int(0), .double(Date().timeIntervalSince1970)])
        return token
    }

    /// Records media semantic work that was never queued because its folder policy was already paused. Keeping this
    /// separate from `vector_queue` preserves the rule that newly indexed paused media does not enter the active queue,
    /// while still making exactly the missing work recoverable when the policy is resumed.
    func markMediaVectorMissing(segment: Int64, file: Int64, modality: Modality, input: VectorJobInput,
                                immediate: Bool) throws {
        try db.run("""
            INSERT OR REPLACE INTO media_vector_missing(segment, file, modality, input, immediate, created_at)
            VALUES(?, ?, ?, ?, ?, ?)
            """, [.int(segment), .int(file), .text(modality.rawValue), .text(input.rawValue),
                  .int(immediate ? 1 : 0), .double(Date().timeIntervalSince1970)])
    }

    /// Deferred vectors: prose first, then pictures, then media decoding, each in insertion order. Text vectors are
    /// the cheapest meaning a large library is still missing; letting 100k pictures go first used to delay every
    /// document's semantic search by days. The prompts are kept rather than reconstructed so the vector is exactly
    /// the one the first indexing phase promised (including its document/section context).
    func vectorJobs(limit: Int, immediateOnly: Bool = false) throws -> [VectorJob] {
        var jobs: [VectorJob] = []
        try db.query("""
            SELECT q.segment, q.file, q.modality, q.prompt, q.token, s.kind, f.kind, q.input, f.path, coalesce(s.loc, 0)
            FROM vector_queue q JOIN segments s ON s.id = q.segment JOIN files f ON f.id = q.file
            WHERE (? = 0 OR q.immediate != 0)
              AND q.policy_skipped = 0
              AND NOT EXISTS(SELECT 1 FROM temp.missing_vector_jobs m
                             WHERE m.segment = q.segment AND m.token = q.token)
            ORDER BY q.priority, q.segment LIMIT ?
            """, [.int(immediateOnly ? 1 : 0), .int(Int64(limit))]) { row in
            jobs.append(VectorJob(segment: row.int(0), file: row.int(1),
                                  modality: Modality(rawValue: row.text(2) ?? "") ?? .text,
                                  prompt: row.text(3) ?? "", token: row.text(4) ?? "",
                                  kind: SegmentKind(rawValue: row.text(5) ?? "") ?? .chunk,
                                  fileKind: FileKind(rawValue: row.text(6) ?? "") ?? .doc,
                                  input: VectorJobInput(rawValue: row.text(7) ?? "") ?? .text,
                                  path: row.text(8) ?? "", loc: row.double(9)))
        }
        return jobs
    }

    /// Applies one embedded vector and clears its queue row. Call inside one transaction for a batch. If the segment
    /// was reindexed while the model worked, its queue row went away with it; the update then affects nothing and the
    /// vector is correctly dropped.
    func applyVector(segment: Int64, token: String, vector: [Float], modality: Modality,
                     promptHash: String? = nil) throws {
        if try vectorJobIsPolicySkipped(segment: segment, token: token) { return }
        let generationBefore = try vectorGeneration()
        let halfVector = Vectors.half(vector)
        try db.run("""
            UPDATE segments SET vec = ?, modality = ?, prompt_hash = coalesce(?, prompt_hash)
            WHERE id = ? AND vec IS NULL AND EXISTS(SELECT 1 FROM vector_queue WHERE segment = ? AND token = ?)
            """, [.blob(halfVector), .text(modality.rawValue),
                  promptHash.map(SQLValue.text) ?? .null, .int(segment), .int(segment), .text(token)])
        if db.changes() > 0 {
            var facts: (file: Int64, kind: SegmentKind, loc: Double)?
            try db.query("""
                SELECT s.file, s.kind, coalesce(s.loc, 0) FROM segments s WHERE s.id = ?
                """, [.int(segment)]) { row in
                facts = (row.int(0), SegmentKind(rawValue: row.text(1) ?? "") ?? .chunk, row.double(2))
            }
            if let facts {
                VectorFileStore.append(to: self, expectedGeneration: generationBefore, segment: segment,
                                       file: facts.file, modality: modality,
                                       setsScale: vectorSetsScale(file: facts.file, kind: facts.kind, loc: facts.loc),
                                       halfVector: halfVector)
            }
        }
        try db.run("DELETE FROM vector_queue WHERE segment = ? AND token = ?", [.int(segment), .text(token)])
    }

    /// One already embedded vector for each exact embedding-input hash. Text prompts and prepared image bytes both
    /// use versioned, namespaced keys in this column, so different input contracts cannot collide.
    func cachedVectors(hashes: Set<String>) throws -> [String: [Float]] {
        guard !hashes.isEmpty else { return [:] }
        let ordered = Array(hashes)
        let marks = ordered.map { _ in "?" }.joined(separator: ",")
        var vectors: [String: [Float]] = [:]
        try db.query("""
            SELECT prompt_hash, vec FROM segments
            WHERE prompt_hash IN (\(marks)) AND vec IS NOT NULL
            """, ordered.map(SQLValue.text)) { row in
            guard let hash = row.text(0), vectors[hash] == nil,
                  let data = row.blob(1), let vector = Vectors.floats(fromHalfData: data) else { return }
            vectors[hash] = vector
        }
        return vectors
    }

    /// Whether this exact queued generation is still live. Rowids can be reused by a reindex; the token is what
    /// distinguishes the old extraction/embedding work from its replacement.
    func hasVectorJob(segment: Int64, token: String) throws -> Bool {
        var found = false
        try db.query("SELECT 1 FROM vector_queue WHERE segment = ? AND token = ?", [.int(segment), .text(token)]) { _ in
            found = true
        }
        return found
    }

    /// Removes a media job's vector-only placeholder after its real audio/frame segments have been written. The token
    /// guard keeps a reindexed replacement segment with a reused rowid from being deleted.
    func removeVectorJobPlaceholder(segment: Int64, token: String) throws {
        try db.run("""
            DELETE FROM segments
            WHERE id = ? AND vec IS NULL
              AND NOT EXISTS(SELECT 1 FROM fts WHERE rowid = ?)
              AND EXISTS(SELECT 1 FROM vector_queue WHERE segment = ? AND token = ?)
            """, [.int(segment), .int(segment), .int(segment), .text(token)])
        try db.run("DELETE FROM vector_queue WHERE segment = ? AND token = ?", [.int(segment), .text(token)])
    }

    /// A deferred media vector that can't be embedded: the queue must not retry it forever. A standalone picture's
    /// file becomes failed; a vector-only placeholder goes away, while a rendered PDF page's OCR/keyword row stays searchable.
    func failVectorJob(_ job: VectorJob, detail: String) throws {
        try db.transaction {
            // A stale job (the file was reindexed or deleted while the model worked) must not fail its replacement.
            // A PDF page's missing meaning vector doesn't fail the PDF: inline indexing already kept the page and
            // finished the file in that case, and a long PDF may still have later pages to read.
            if job.kind != .pageImage {
                try db.run("""
                    UPDATE files SET state = 'failed', detail = ?, indexed_at = ?
                    WHERE id = ? AND EXISTS(SELECT 1 FROM vector_queue WHERE segment = ? AND token = ?)
                    """, [.text(detail), .double(Date().timeIntervalSince1970), .int(job.file), .int(job.segment),
                          .text(job.token)])
            }
            try db.run("""
                DELETE FROM segments
                WHERE id = ? AND EXISTS(SELECT 1 FROM vector_queue WHERE segment = ? AND token = ?)
                  AND NOT EXISTS(SELECT 1 FROM fts WHERE rowid = ?)
                """, [.int(job.segment), .int(job.segment), .text(job.token), .int(job.segment)])
            try db.run("DELETE FROM vector_queue WHERE segment = ? AND token = ?", [.int(job.segment), .text(job.token)])
        }
    }

    /// This queue row's file wasn't there when this helper tried it. The mark is temporary (per connection): it keeps
    /// the row from blocking later jobs in this helper, but a restart or sync retries it.
    func markVectorJobMissing(segment: Int64, token: String) throws {
        try db.run("INSERT OR REPLACE INTO temp.missing_vector_jobs(segment, token) VALUES(?, ?)",
                   [.int(segment), .text(token)])
    }

    /// Retry previously missing vector jobs after a sync: the drive may be back, and one failed attempt per sync is
    /// cheap compared with losing meaning search for everything behind them.
    func clearMissingVectorJobs() throws {
        try db.execute("DELETE FROM temp.missing_vector_jobs")
    }

    /// How many currently queued jobs this helper has already found missing.
    func missingVectorJobCount(immediateOnly: Bool = false) throws -> Int {
        var count = 0
        try db.query("""
            SELECT COUNT(*) FROM vector_queue q
            JOIN temp.missing_vector_jobs m ON m.segment = q.segment AND m.token = q.token
            WHERE (? = 0 OR q.immediate != 0) AND q.policy_skipped = 0
            """, [.int(immediateOnly ? 1 : 0)]) { count = Int($0.int(0)) }
        return count
    }

    public func hasVectorJobs(immediateOnly: Bool = false) throws -> Bool {
        var found = false
        try db.query("SELECT 1 FROM vector_queue WHERE (? = 0 OR immediate != 0) AND policy_skipped = 0 LIMIT 1",
                     [.int(immediateOnly ? 1 : 0)]) { _ in found = true }
        return found
    }

    public func vectorQueueCount(immediateOnly: Bool = false) throws -> Int {
        var count = 0
        try db.query("SELECT COUNT(*) FROM vector_queue WHERE (? = 0 OR immediate != 0) AND policy_skipped = 0",
                     [.int(immediateOnly ? 1 : 0)]) { count = Int($0.int(0)) }
        return count
    }

    /// Meaning completion across restarts: vectors already present against those plus the queued ones. This is not
    /// the per-helper batch count; a helper that yields or is restarted must not show the library starting over.
    public func vectorProgress() throws -> (done: Int, total: Int) {
        var done = 0
        try db.query("SELECT COUNT(vec) FROM segments WHERE kind != 'name'") { done = Int($0.int(0)) }
        return (done, done + (try vectorQueueCount()))
    }

    // MARK: Media-vector folder policies

    /// A policy path in the same spelling the crawler stores. Symlink aliases collapse to their real folder; a
    /// spelling that cannot be resolved still remains a stable explicit path rather than silently matching nothing.
    public static func canonicalMediaVectorPolicyPath(_ path: String) -> String {
        var canonical = FolderSelection.realPath(URL(fileURLWithPath: path).standardizedFileURL.path)
        while canonical.count > 1 && canonical.hasSuffix("/") { canonical.removeLast() }
        return canonical
    }

    private static func mediaVectorKinds(text: String) -> Set<MediaVectorKind> {
        Set(text.split(separator: ",").compactMap { MediaVectorKind(rawValue: String($0)) })
    }

    private static func mediaVectorKindsText(_ kinds: Set<MediaVectorKind>) -> String {
        MediaVectorKind.allCases.filter(kinds.contains).map(\.rawValue).joined(separator: ",")
    }

    /// All persisted media-vector folder rules, longest path first. Disabled rows are kept as explicit resume state;
    /// the audit table keeps the transitions.
    public func mediaVectorPolicies(includeDisabled: Bool = true) throws -> [MediaVectorPolicy] {
        var policies: [MediaVectorPolicy] = []
        try db.query("""
            SELECT path, modalities, enabled, updated_at FROM media_vector_policies
            WHERE ? != 0 OR enabled != 0 ORDER BY length(path) DESC, path
            """, [.int(includeDisabled ? 1 : 0)]) { row in
            policies.append(MediaVectorPolicy(path: row.text(0) ?? "",
                                              modalities: Self.mediaVectorKinds(text: row.text(1) ?? ""),
                                              enabled: row.int(2) != 0,
                                              updatedAt: row.double(3)))
        }
        return policies
    }

    public func mediaVectorPolicySnapshot() throws -> MediaVectorPolicySnapshot {
        try MediaVectorPolicySnapshot(rules: mediaVectorPolicies(includeDisabled: false))
    }

    public func mediaVectorPolicyRevision() throws -> Int64 {
        try meta("media_policy_revision").flatMap(Int64.init) ?? 0
    }

    /// Sets or clears one folder rule and re-marks pending media jobs in the same transaction. Paused jobs are kept
    /// in `vector_queue` with `policy_skipped=1`, so resuming the rule can make exactly the missing work active again.
    @discardableResult
    public func setMediaVectorPolicy(path: String, modalities: Set<MediaVectorKind>, enabled: Bool) throws -> Int64 {
        let canonical = Self.canonicalMediaVectorPolicyPath(path)
        let kindText = Self.mediaVectorKindsText(modalities)
        let now = Date().timeIntervalSince1970
        var revision: Int64 = 0
        try db.transaction {
            revision = (try mediaVectorPolicyRevision()) + 1
            try db.run("""
                INSERT INTO media_vector_policies(path, modalities, enabled, created_at, updated_at)
                VALUES(?, ?, ?, ?, ?)
                ON CONFLICT(path) DO UPDATE SET modalities = excluded.modalities,
                    enabled = excluded.enabled, updated_at = excluded.updated_at
                """, [.text(canonical), .text(kindText), .int(enabled ? 1 : 0), .double(now), .double(now)])
            try db.run("""
                INSERT INTO meta(key, value) VALUES('media_policy_revision', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """, [.text(String(revision))])
            try db.run("""
                INSERT INTO media_vector_policy_events(path, modalities, action, revision, at)
                VALUES(?, ?, ?, ?, ?)
                """, [.text(canonical), .text(kindText), .text(enabled ? "pause" : "resume"),
                      .int(revision), .double(now)])
            try reconcileMediaVectorPolicy()
        }
        return revision
    }

    /// Reconciles queue/missing rows after either a rule change or a file move. Path-based rules follow the file's
    /// current location even though the file's already embedded vectors remain valid and searchable.
    func reconcileMediaVectorPolicy() throws {
        try refreshMediaVectorPolicySkipped()
        try requeueUnpausedMissingMediaVectors()
    }

    /// Recomputes which pending media jobs are paused. Existing queue rows are marked rather than deleted; media work
    /// first indexed while paused lives in `media_vector_missing` instead.
    private func refreshMediaVectorPolicySkipped() throws {
        try db.execute("UPDATE vector_queue SET policy_skipped = 0 WHERE input IN ('image', 'media')")
        for rule in try mediaVectorPolicies(includeDisabled: false) {
            var modalitySQL: [String] = []
            if rule.modalities.contains(.image) { modalitySQL.append("q.input = 'image'") }
            if rule.modalities.contains(.audio) { modalitySQL.append("(q.input = 'media' AND f.kind = 'audio')") }
            if rule.modalities.contains(.video) { modalitySQL.append("(q.input = 'media' AND f.kind = 'video')") }
            guard !modalitySQL.isEmpty else { continue }
            let prefix = rule.path == "/" ? "/" : rule.path + "/"
            try db.run("""
                UPDATE vector_queue AS q SET policy_skipped = 1
                WHERE q.input IN ('image', 'media')
                  AND EXISTS(SELECT 1 FROM files f WHERE f.id = q.file
                             AND f.path >= ? AND f.path < ? AND (\(modalitySQL.joined(separator: " OR "))))
                """, [.text(prefix), .text(prefix + "\u{10FFFF}")])
        }
    }

    /// Moves missing-media records back into the persistent queue when no enabled rule pauses them anymore.
    /// Rows beneath another still-paused rule stay out of `vector_queue`, as do rows whose modality remains paused.
    private func requeueUnpausedMissingMediaVectors() throws {
        struct Missing {
            let segment: Int64
            let file: Int64
            let modality: Modality
            let input: VectorJobInput
            let immediate: Bool
            let path: String
            let fileKind: FileKind
        }
        var rows: [Missing] = []
        try db.query("""
            SELECT m.segment, m.file, m.modality, m.input, m.immediate, f.path, f.kind
            FROM media_vector_missing m JOIN files f ON f.id = m.file ORDER BY m.segment
            """) { row in
            rows.append(Missing(segment: row.int(0), file: row.int(1),
                                modality: Modality(rawValue: row.text(2) ?? "") ?? .none,
                                input: VectorJobInput(rawValue: row.text(3) ?? "") ?? .media,
                                immediate: row.int(4) != 0, path: row.text(5) ?? "",
                                fileKind: FileKind(rawValue: row.text(6) ?? "") ?? .doc))
        }
        guard !rows.isEmpty else { return }
        let snapshot = try mediaVectorPolicySnapshot()
        for row in rows {
            let mediaKind: MediaVectorKind?
            switch row.input {
            case .image:
                mediaKind = .image
            case .media:
                mediaKind = row.fileKind == .audio ? .audio : row.fileKind == .video ? .video : nil
            case .text:
                mediaKind = nil
            }
            if let mediaKind, snapshot.pauses(mediaKind, at: row.path) { continue }
            try queueVector(segment: row.segment, file: row.file, modality: row.modality, prompt: "",
                            immediate: row.immediate, input: row.input)
            try db.run("DELETE FROM media_vector_missing WHERE segment = ?", [.int(row.segment)])
        }
    }

    /// Approximate where media-vector work is concentrated. This scans only queue/missing rows, never the indexed
    /// file table as a whole; grouping is transparent path aggregation rather than a hidden classifier.
    public func mediaVectorWorkHotspots(limit: Int = 8, roots: [String] = []) throws -> [MediaVectorWorkHotspot] {
        struct Counts {
            var activeImages = 0, pausedImages = 0, activeMedia = 0, pausedMedia = 0
            var activeAudio = 0, pausedAudio = 0, activeVideo = 0, pausedVideo = 0
        }
        var byFolder: [String: Counts] = [:]
        var rootSpellings: [String] = []
        for root in roots {
            for spelling in [root, FolderSelection.realPath(root)] where !spelling.isEmpty && !rootSpellings.contains(spelling) {
                rootSpellings.append(spelling)
            }
        }
        func add(path: String, input: String?, kind: String?, paused: Bool) {
            let parent = (path as NSString).deletingLastPathComponent
            let folder = Self.mediaHotspotFolder(for: parent, rootSpellings: rootSpellings)
            var counts = byFolder[folder] ?? Counts()
            switch (input, paused) {
            case ("image", false): counts.activeImages += 1
            case ("image", true): counts.pausedImages += 1
            case ("media", false):
                counts.activeMedia += 1
                if kind == FileKind.audio.rawValue { counts.activeAudio += 1 }
                if kind == FileKind.video.rawValue { counts.activeVideo += 1 }
            case ("media", true):
                counts.pausedMedia += 1
                if kind == FileKind.audio.rawValue { counts.pausedAudio += 1 }
                if kind == FileKind.video.rawValue { counts.pausedVideo += 1 }
            default: return
            }
            byFolder[folder] = counts
        }
        try db.query("""
            SELECT f.path, q.input, q.policy_skipped, f.kind FROM vector_queue q JOIN files f ON f.id = q.file
            WHERE q.input IN ('image', 'media')
            """) { row in
            add(path: row.text(0) ?? "", input: row.text(1), kind: row.text(3), paused: row.int(2) != 0)
        }
        try db.query("""
            SELECT f.path, m.input, f.kind FROM media_vector_missing m JOIN files f ON f.id = m.file
            WHERE m.input IN ('image', 'media')
            """) { row in
            add(path: row.text(0) ?? "", input: row.text(1), kind: row.text(2), paused: true)
        }
        var hotspots: [MediaVectorWorkHotspot] = []
        for (path, counts) in byFolder {
            hotspots.append(MediaVectorWorkHotspot(path: path,
                                                   active: counts.activeImages + counts.activeMedia,
                                                   paused: counts.pausedImages + counts.pausedMedia,
                                                   activeImages: counts.activeImages,
                                                   pausedImages: counts.pausedImages,
                                                   activeMedia: counts.activeMedia,
                                                   pausedMedia: counts.pausedMedia,
                                                   activeAudio: counts.activeAudio,
                                                   pausedAudio: counts.pausedAudio,
                                                   activeVideo: counts.activeVideo,
                                                   pausedVideo: counts.pausedVideo))
        }
        // Nested hotspots are disjoint counts, but showing them as unrelated rows makes users think the work is
        // duplicated. Keep the precise rows and expose their nearest hotspot parent instead of merging them away.
        let hotspotPaths = Set(hotspots.map(\.path))
        var parentByPath: [String: String] = [:]
        for spot in hotspots {
            var ancestor = FolderSelection.parent(spot.path)
            while !ancestor.isEmpty {
                if hotspotPaths.contains(ancestor) {
                    parentByPath[spot.path] = ancestor
                    break
                }
                let next = FolderSelection.parent(ancestor)
                if next == ancestor { break }
                ancestor = next
            }
        }
        func depth(of path: String) -> Int {
            var depth = 0, path = path
            while let parent = parentByPath[path] {
                depth += 1
                path = parent
            }
            return depth
        }
        hotspots = hotspots.map { spot in
            MediaVectorWorkHotspot(path: spot.path, active: spot.active, paused: spot.paused,
                                   activeImages: spot.activeImages, pausedImages: spot.pausedImages,
                                   activeMedia: spot.activeMedia, pausedMedia: spot.pausedMedia,
                                   activeAudio: spot.activeAudio, pausedAudio: spot.pausedAudio,
                                   activeVideo: spot.activeVideo, pausedVideo: spot.pausedVideo,
                                   parent: parentByPath[spot.path], depth: depth(of: spot.path))
        }
        var children: [String?: [MediaVectorWorkHotspot]] = [:]
        for spot in hotspots { children[spot.parent, default: []].append(spot) }
        for key in children.keys {
            children[key]?.sort { left, right in
                left.total == right.total ? left.path < right.path : left.total > right.total
            }
        }
        var ordered: [MediaVectorWorkHotspot] = []
        func visit(_ spot: MediaVectorWorkHotspot) {
            ordered.append(spot)
            for child in children[spot.path] ?? [] { visit(child) }
        }
        for root in children[nil] ?? [] { visit(root) }
        return Array(ordered.prefix(limit))
    }

    /// The bounded root-relative prefix a hotspot represents. Two components balance actionability with merging:
    /// deep machine-output leaves such as project/output/run/img roll up to project/output instead of fragmenting by
    /// run. Files outside the searchable roots keep their immediate parent as a conservative fallback.
    static func mediaHotspotFolder(for parent: String, rootSpellings: [String]) -> String {
        func clean(_ path: String) -> String {
            var clean = path
            while clean.count > 1 && clean.hasSuffix("/") { clean.removeLast() }
            return clean
        }
        let parent = clean(parent)
        var best: String?
        for spelling in rootSpellings.map(clean) {
            guard parent == spelling || FolderSelection.isInside(parent, spelling) else { continue }
            if best.map({ spelling.count > $0.count }) ?? true { best = spelling }
        }
        guard let root = best else { return parent }
        guard parent != root else { return root }
        let separator = root.hasSuffix("/") || root.hasSuffix("\\") ? 0 : 1
        let relative = String(parent.dropFirst(root.count + separator))
        let components = (relative as NSString).pathComponents
        guard components.count > 2 else { return parent }
        return components.prefix(2).reduce(root) { ($0 as NSString).appendingPathComponent($1) }
    }

    public func mediaVectorQueueCounts() throws -> MediaVectorQueueCounts {
        try mediaVectorCounts(pathFilter: "", values: [])
    }

    /// Media-vector work under one folder, without changing anything: the impact preview a pause/resume UI shows.
    public func mediaVectorWorkCounts(under folder: String) throws -> MediaVectorQueueCounts {
        let ranges = Self.pathRanges(under: folder)
        let filter = ranges.isEmpty ? "" : " AND (" + ranges.map { _ in "(f.path >= ? AND f.path < ?)" }.joined(separator: " OR ") + ")"
        return try mediaVectorCounts(pathFilter: filter, values: ranges.flatMap { [SQLValue.text($0.from), .text($0.to)] })
    }

    private func mediaVectorCounts(pathFilter: String, values: [SQLValue]) throws -> MediaVectorQueueCounts {
        var activeImages = 0, pausedImages = 0, activeMedia = 0, pausedMedia = 0
        var activeAudio = 0, pausedAudio = 0, activeVideo = 0, pausedVideo = 0
        try db.query("""
            SELECT q.input, q.policy_skipped, f.kind, COUNT(*) FROM vector_queue q JOIN files f ON f.id = q.file
            WHERE q.input IN ('image', 'media')\(pathFilter) GROUP BY q.input, q.policy_skipped, f.kind
            """, values) { row in
            let count = Int(row.int(3))
            switch (row.text(0), row.int(1) != 0) {
            case ("image", false): activeImages += count
            case ("image", true): pausedImages += count
            case ("media", false):
                activeMedia += count
                if row.text(2) == FileKind.audio.rawValue { activeAudio += count }
                if row.text(2) == FileKind.video.rawValue { activeVideo += count }
            case ("media", true):
                pausedMedia += count
                if row.text(2) == FileKind.audio.rawValue { pausedAudio += count }
                if row.text(2) == FileKind.video.rawValue { pausedVideo += count }
            default: break
            }
        }
        try db.query("""
            SELECT m.input, f.kind, COUNT(*) FROM media_vector_missing m JOIN files f ON f.id = m.file
            WHERE m.input IN ('image', 'media')\(pathFilter) GROUP BY m.input, f.kind
            """, values) { row in
            let count = Int(row.int(2))
            switch row.text(0) {
            case "image": pausedImages += count
            case "media":
                pausedMedia += count
                if row.text(1) == FileKind.audio.rawValue { pausedAudio += count }
                if row.text(1) == FileKind.video.rawValue { pausedVideo += count }
            default: break
            }
        }
        return MediaVectorQueueCounts(active: activeImages + activeMedia, paused: pausedImages + pausedMedia,
                                      activeImages: activeImages, pausedImages: pausedImages,
                                      activeMedia: activeMedia, pausedMedia: pausedMedia,
                                      activeAudio: activeAudio, pausedAudio: pausedAudio,
                                      activeVideo: activeVideo, pausedVideo: pausedVideo)
    }

    /// Whether this exact queued generation is currently policy-paused. Overlapped inference checks this before
    /// writing a result so a rule changed while the model worked cannot append a newly paused media vector.
    func vectorJobIsPolicySkipped(segment: Int64, token: String) throws -> Bool {
        var skipped = false
        try db.query("SELECT policy_skipped FROM vector_queue WHERE segment = ? AND token = ?",
                     [.int(segment), .text(token)]) { skipped = $0.int(0) != 0 }
        return skipped
    }

    /// A screenshot's OCR text as keyword search has it, used only when a reindex can't read that same text again.
    func indexedOCRText(of file: Int64) throws -> String? {
        var text: String?
        try db.query("""
            SELECT coalesce(fts.original, fts.body) FROM segments s JOIN fts ON fts.rowid = s.id
            WHERE s.file = ? AND s.kind = 'ocr' ORDER BY s.id LIMIT 1
            """, [.int(file)]) { text = $0.text(0) }
        return text
    }

    func deleteSegments(of file: Int64, keepingName: Bool) throws {
        let filter = keepingName ? "AND kind != 'name'" : ""
        try db.run("DELETE FROM fts WHERE rowid IN (SELECT id FROM segments WHERE file = ? \(filter))", [.int(file)])
        try db.run("DELETE FROM segments WHERE file = ? \(filter)", [.int(file)])
        try db.run("DELETE FROM replaced_segments WHERE file = ?", [.int(file)])
    }

    /// A reindexed file whose old rows are intentionally still searchable (`migrateSentenceChunks`).
    func hasReplacedSegments(_ file: Int64) throws -> Bool {
        var found = false
        try db.query("SELECT 1 FROM replaced_segments WHERE file = ? LIMIT 1", [.int(file)]) { _ in found = true }
        return found
    }

    /// Removes the old rows a finished replacement was shadowing. Called in the same transaction as the last new
    /// step, so a long document's later text never leaves the index between the first step and the last.
    func finishReplacedSegments(of file: Int64) throws {
        try db.run("""
            DELETE FROM fts WHERE rowid IN (SELECT segment FROM replaced_segments WHERE file = ?)
            """, [.int(file)])
        try db.run("""
            DELETE FROM segments WHERE id IN (SELECT segment FROM replaced_segments WHERE file = ?)
            """, [.int(file)])
        try db.run("DELETE FROM replaced_segments WHERE file = ?", [.int(file)])
    }

    /// "Screenshot 2026-10-01 at 9.41.07 PM.png" → searchable words.
    static func nameText(_ path: String) -> String {
        (path as NSString).lastPathComponent
    }

    /// The folders a file sits in, relative to the home folder ("Downloads Invoices"), as low-weight keywords.
    static func folderText(_ path: String) -> String {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        var folder = (path as NSString).deletingLastPathComponent
        if folder.hasPrefix(home) { folder = String(folder.dropFirst(home.count)) }
        return folder.split(separator: "/").joined(separator: " ")
    }

    // MARK: Stats

    public struct Counts: Sendable {
        public var byKindAndState: [String: [String: Int]] = [:]
        public var vectors = 0
        public var segments = 0
        /// Long files still being read (`unfinishedCount`), and their pages and chunks left.
        public var unfinished = 0
        public var left = 0
    }

    public func counts() throws -> Counts {
        var counts = Counts()
        try db.query("SELECT kind, state, COUNT(*) FROM files WHERE 1\(scopeSQL) GROUP BY kind, state", scopeValues) {
            counts.byKindAndState[$0.text(0) ?? "?", default: [:]][$0.text(1) ?? "?"] = Int($0.int(2))
        }
        (counts.unfinished, counts.left) = try unfinishedCount()
        let inScope = scope == nil ? "" : " AND file IN (SELECT id FROM files WHERE 1\(scopeSQL))"
        try db.query("SELECT COUNT(*), COUNT(vec) FROM segments WHERE kind != 'name'\(inScope)", scopeValues) {
            counts.segments = Int($0.int(0))
            counts.vectors = Int($0.int(1))
        }
        return counts
    }
}
