import Foundation

public enum IndexerError: Error, CustomStringConvertible {
    case fingerprintMismatch(index: String, now: String)

    public var description: String {
        switch self {
        case .fingerprintMismatch(let index, let now):
            "this index was built with different settings or model:\n  index: \(index)\n  now:   \(now)\n"
                + "re-run with --reindex (vectors from different settings can't be compared)"
        }
    }
}

/// Keeps the index in step with the chosen folders, then extracts and embeds whatever is pending.
///
/// Model work goes to an `Embedder` (made on first use, freed by `closeWorker`). Extraction (ImageIO, OCR, PDFKit,
/// AVFoundation) runs a few batches ahead on worker threads, so reading files and embedding them overlap (see `run`).
public final class Indexer {
    public struct SyncSummary: Sendable {
        public var added = 0, changed = 0, moved = 0, removed = 0, unchanged = 0
        public var crawl: CrawlReport
        /// Files this sync queued for embedding (new or changed), so a watcher can index exactly those first.
        public var queued: [Int64] = []
    }

    public struct Event: Sendable {
        public let done: Int
        public let total: Int
        public let path: String
        public let kind: FileKind
        public let state: String
        public let seconds: Double
        public let note: String?
    }

    /// An image or rendered PDF page copy offered to an opportunistic vector pipeline before its queue row exists.
    /// The pipeline owns `imagePath` when the speculator returns an id; extraction still owns the original artifact.
    public struct SpeculativeVectorImage: Sendable {
        public let imagePath: String
        public let kind: SegmentKind
        public let budget: Int
        public let bytes: Int64
    }

    let store: IndexStore
    let options: IndexOptions
    private let makeEmbedder: () throws -> any Embedder
    private var worker: (any Embedder)?
    private let scratch: URL

    /// When set, an index built with another model or other settings is emptied and embedded again (the app: a new
    /// version may bring a new model), and this hears about it. When nil, indexing stops with `fingerprintMismatch`.
    public var resetOnModelChange: ((_ indexed: String, _ now: String) -> Void)?

    /// The vector source of the embedders `makeEmbedder` makes, when it's known without starting one (llama.cpp's is):
    /// then `checkModel()` can notice a new model before anything needs embedding.
    public var embedderSource: String?
    /// Two-phase indexing: document text is committed to keyword search first and its vectors go into the persistent
    /// `vector_queue` for `finishQueuedVectors`. Off in direct tests/CLI uses that expect a run to finish semantic indexing.
    public var defersVectors = false
    /// Opportunistically accepts a copy of a prepared image/PDF page for embedding while extraction and OCR continue.
    /// The speculator must be thread-safe, must only enqueue in memory, and must not touch the index database. The
    /// binder connects the speculative id to the exact persistent queue row after extraction commits it.
    public var vectorImageSpeculator: (@Sendable (SpeculativeVectorImage) -> String?)?
    public var vectorImageBinder: (@Sendable (String, VectorJob) -> Void)?
    /// Queued media this helper has already found missing. These rows stay in the persistent queue; they're skipped
    /// only until the next sync or helper, so they don't block vectors for files that can be read now.
    public func missingVectorJobs(immediateOnly: Bool = false) throws -> Int {
        try store.missingVectorJobCount(immediateOnly: immediateOnly)
    }
    /// The index folder, where what indexing costs on this Mac is kept (`MeasuredCosts`) for estimates. Unset: nothing
    /// is kept.
    public var costsFolder: URL?
    private var measured = MeasuredCosts()
    /// Immutable rules for pausing new media semantic vectors. It is refreshed on the indexing thread before each
    /// sync/run/commit; preparation workers receive the snapshot by value and never query SQLite themselves.
    private var mediaVectorPolicy = MediaVectorPolicySnapshot()

    public init(store: IndexStore, options: IndexOptions, makeEmbedder: @escaping () throws -> any Embedder) throws {
        self.store = store
        self.options = options
        self.makeEmbedder = makeEmbedder
        // One folder per indexer ($TMPDIR/DigUp-<pid>-<uuid>, which the helper clears up after a process that died).
        // Flattening it lets each indexer remove its whole scratch folder rather than leave an empty process folder.
        scratch = FileManager.default.temporaryDirectory
            .appendingPathComponent("DigUp-\(ProcessInfo.processInfo.processIdentifier)-\(UUID().uuidString)")
        do {
            try FileManager.default.createDirectory(at: scratch, withIntermediateDirectories: true)
        } catch {
            throw FailureText.Message(error)
        }
        mediaVectorPolicy = (try? store.mediaVectorPolicySnapshot()) ?? MediaVectorPolicySnapshot()
    }

    deinit {
        worker?.close()
        try? FileManager.default.removeItem(at: scratch)
    }

    /// Frees the embedding model (about 1 GB) until the next file needs it.
    public func closeWorker() {
        worker?.close()
        worker = nil
    }

    /// Stops the worker and removes the scratch folder, for a process that's about to exit (deinit won't run then).
    public func finish() {
        closeWorker()
        try? FileManager.default.removeItem(at: scratch)
    }

    public var workerIsRunning: Bool { worker != nil }

    // MARK: Sync

    /// Crawls `roots` and reconciles the index: new files are queued, changed ones re-queued, moved ones re-pathed
    /// (no re-embedding), and files that are gone or newly excluded are removed.
    public func sync(_ roots: [URL], progress: ((CrawlProgress) -> Void)? = nil) throws -> SyncSummary {
        mediaVectorPolicy = try store.mediaVectorPolicySnapshot()
        try store.clearMissingVectorJobs()
        let crawl = Crawler.crawl(roots, options: options, progress: progress)
        // Candidates carry the walk's real paths. Existing rows have to be read under the same spelling, or a root
        // reached through a symlink/8.3 Windows name looks empty and its files are deleted and indexed again.
        let indexedRoots = roots.map { FolderSelection.realPath($0.standardizedFileURL.path) }
        let existing = try store.files(under: indexedRoots)
        var byPath: [String: FileRecord] = [:]
        var byInode: [String: FileRecord] = [:]
        for file in existing {
            byPath[file.path] = file
            byInode["\(file.device):\(file.inode)"] = file
        }
        let seen = Set(crawl.candidates.map(\.path))
        var movedFrom = Set<String>()
        var summary = SyncSummary(crawl: crawl)
        try store.db.transaction {
            for file in crawl.candidates {
                if let row = byPath[file.path] {
                    if row.kind == .file && file.kind == .file {
                        // Filename-only rows have nothing to re-extract when bytes change: the searchable text is the
                        // unchanged path. Refresh the displayed metadata, but never put them through the model pipeline.
                        if row.size != file.size || abs(row.mtime - file.mtime) > 0.001 || row.inode != file.inode
                            || row.device != file.device || row.state != "done" {
                            try store.updateNameOnly(row.id, as: file)
                        }
                        summary.unchanged += 1
                    } else if row.size != file.size || abs(row.mtime - file.mtime) > 0.001 || row.kind != file.kind {
                        try store.requeue(row.id, as: file)
                        summary.changed += 1
                        summary.queued.append(row.id)
                    } else if row.detail?.contains("needs LibreOffice") == true, LibreOffice.soffice != nil {
                        // It failed only because nothing could read it then; an installed LibreOffice can now.
                        try store.requeue(row.id, as: file)
                        summary.changed += 1
                        summary.queued.append(row.id)
                    } else if row.state == "failed" && FailureText.isNoSpaceDetail(row.detail) {
                        // A full temporary disk is transient in a way an unreadable file isn't: try it once each sync.
                        try store.requeue(row.id, as: file)
                        summary.changed += 1
                        summary.queued.append(row.id)
                    } else {
                        summary.unchanged += 1
                    }
                } else if let row = byInode["\(file.device):\(file.inode)"], !seen.contains(row.path),
                          !movedFrom.contains(row.path), row.size == file.size, abs(row.mtime - file.mtime) < 0.001 {
                    try store.move(row.id, to: file.path)
                    if row.kind != file.kind {
                        // Renaming can change what the file is (notes.txt → package.bin). Drop the old kind's extracted
                        // text/vectors; a filename-only target settles immediately instead of entering the pipeline.
                        try store.requeue(row.id, as: file)
                        if file.kind == .file {
                            try store.finish(row.id, state: "done")
                        } else {
                            summary.queued.append(row.id)
                        }
                        summary.changed += 1
                    }
                    movedFrom.insert(row.path)
                    summary.moved += 1
                } else {
                    let id = try store.insert(file)
                    if file.kind != .file { summary.queued.append(id) }
                    summary.added += 1
                }
            }
            // A root that went away while it was being walked (a drive ejected mid-crawl) looked emptier than it is:
            // keep its rows rather than take that for "deleted".
            let vanished = indexedRoots
                .filter { !FileManager.default.fileExists(atPath: $0) }.map { $0.hasSuffix("/") ? $0 : $0 + "/" }
            for row in existing where !seen.contains(row.path) && !movedFrom.contains(row.path)
                && !vanished.contains(where: { row.path.hasPrefix($0) }) {
                try store.delete(row.id)
                summary.removed += 1
            }
            if !movedFrom.isEmpty { try store.reconcileMediaVectorPolicy() }
        }
        return summary
    }

    // MARK: Run

    /// Processes pending files, screenshots first, newest first (`only`: just these files). Long PDFs and documents get
    /// their first step (`IndexOptions.pdfStep` pages, `docStep` chunks) and stay `partial` for `finishLongFiles`.
    /// Per-file problems are recorded on the file; a dead worker or a settings mismatch stops the run (pending files stay
    /// pending, so the next run resumes). `shouldStop` is asked between batches: pausing, or new files that should go
    /// first.
    @discardableResult
    public func run(limit: Int? = nil, only ids: Set<Int64>? = nil, shouldStop: () -> Bool = { false },
                    onEvent: (Event) -> Void = { _ in }) throws -> [String: Int] {
        mediaVectorPolicy = try store.mediaVectorPolicySnapshot()
        let queue = try store.pending(limit: limit, only: ids)
        var states: [String: Int] = [:]
        var done = 0
        try process(Self.batches(queue).map { Job(files: $0, immediateVectors: ids != nil) }, shouldStop: shouldStop) { _, job, results, seconds in
            for (offset, file) in job.files.enumerated() {
                let (state, note) = results[offset]
                states[state, default: 0] += 1
                onEvent(Event(done: done + offset + 1, total: queue.count, path: file.path, kind: file.kind,
                              state: state, seconds: seconds, note: note))
            }
            done += job.files.count
        }
        return states
    }

    /// One step of the later pass: how far it has got (`done` of the `total` pages and chunks it set out to read, in
    /// `files` files), and the file it just read more of.
    public struct Step: Sendable {
        public let done: Int
        public let total: Int
        public let files: Int        // long files not finished yet, this one included until its last step
        public let path: String
        public let kind: FileKind
        public let state: String     // "partial" until the file's last step, then "done"
        public let seconds: Double
        public let note: String?
    }

    /// The later pass: reads the rest of long PDFs and documents (`partial` after their first step), in indexing order,
    /// a step at a time. Each step is saved as one transaction, so stopping between steps (pausing, new files going
    /// first) loses nothing, and the next pass goes on from there. It runs once nothing is pending: a book's last
    /// pages matter less than everything else's first ones, and they take a while (0.04–0.2 s a page, 2026-10-09).
    @discardableResult
    public func finishLongFiles(shouldStop: () -> Bool = { false }, onStep: (Step) -> Void = { _ in }) throws
        -> [String: Int] {
        mediaVectorPolicy = try store.mediaVectorPolicySnapshot()
        var jobs: [Job] = []
        for file in try store.unfinished() {
            let info = try store.info(of: file.id)
            let size = file.kind == .pdf ? options.pdfStep : options.docStep
            // Where it stopped (after the last page or chunk stored, should its info not say; nothing stored: the start).
            var start = try info["read_to"].flatMap(Int.init) ?? store.lastPlace(of: file.id) ?? 0
            // At least one step, which settles a file whose length was only guessed (documents cut before schema 5).
            let end = max(info["read_end"].flatMap(Int.init) ?? 0, start + 1)
            while start < end {
                jobs.append(Job(files: [file], step: start..<min(start + size, end)))
                start += size
            }
        }
        // Progress counts pages and chunks: what's read once each job is through.
        var through: [Int] = []
        for job in jobs { through.append((through.last ?? 0) + (job.step?.count ?? 0)) }
        var files = Set(jobs.map { $0.files[0].id }).count
        var states: [String: Int] = [:]
        var finished = Set<Int64>()
        try process(jobs, shouldStop: shouldStop) { index, job, results, seconds in
            let file = job.files[0]
            let (state, note) = results[0]
            if state != "partial", finished.insert(file.id).inserted {
                states[state, default: 0] += 1
                files -= 1
            }
            onStep(Step(done: through[index], total: through.last ?? 0, files: files, path: file.path, kind: file.kind,
                        state: state, seconds: seconds, note: note))
        } skip: { job in
            // Finished sooner than its steps said: a document whose length was guessed, or a file that went unreadable.
            finished.contains(job.files[0].id)
        }
        return states
    }

    /// Runs `jobs` in order until `shouldStop` (asked between jobs), passing each one's results to `committed` (with
    /// its place in `jobs`). Jobs that `skip` turns down when their turn comes are left out.
    ///
    /// Two stages overlap: while the model embeds one job, the next few are read and decoded on worker threads
    /// (images scaled, screenshots OCR'd, PDF pages rendered, audio and video decoded). OCR alone is a few tenths of a second per screenshot in its helper process, about as long as embedding it.
    private func process(_ jobs: [Job], shouldStop: () -> Bool,
                         committed: (Int, Job, [(String, String?)], Double) -> Void,
                         skip: (Job) -> Bool = { _ in false }) throws {
        // Extraction is disk and codec work, which one preparer leaves idle whenever a codec or OCR waits. Keep a few
        // batches decoding at once, but commit them strictly in indexing order: the model and SQLite stay serial.
        // Media and PDF batches can hold many rendered pages or WAV windows in scratch, so they cost two slots: at
        // most two of them are in flight, as before this pipeline was widened, while cheap text/image work can go four deep.
        // Two-phase media batches only probe metadata here; their decode artifacts belong to the second phase instead.
        let scratchBudget = 4
        func cost(of job: Job) -> Int {
            switch job.files[0].kind {
            case .pdf: 2
            case .audio, .video: defersVectors ? 1 : 2
            default: 1
            }
        }
        var ahead: [Int: PendingBatch] = [:]
        var next = 0
        func prepareAhead(upTo index: Int, held: Int = 0) {
            while next < jobs.count {
                let used = held + ahead.keys.reduce(0) { $0 + cost(of: jobs[$1]) }
                guard used + cost(of: jobs[next]) <= scratchBudget || next == index else { break }
                ahead[next] = prepare(jobs[next])
                next += 1
            }
        }
        defer {
            // Jobs prepared for a run that stopped early: throw their files away.
            for pending in ahead.values {
                try? FileManager.default.removeItem(at: pending.wait().folder)
            }
            if let costsFolder, measured.hasMeasurements {
                MeasuredCosts.merge(measured, into: costsFolder)
                measured = MeasuredCosts()
            }
        }
        for (index, job) in jobs.enumerated() {
            guard !shouldStop() else { break }
            prepareAhead(upTo: index)
            guard let pending = ahead.removeValue(forKey: index) else { continue }
            let started = Date()
            let prepared = pending.wait()
            prepareAhead(upTo: index + 1, held: cost(of: job))
            defer { try? FileManager.default.removeItem(at: prepared.folder) }
            guard !skip(job) else { continue }
            // The helper's and the CLI's main thread has no run loop to drain what Foundation autoreleases while a job
            // commits: without a pool per job it all stayed until the process exited (~30 KB a text chunk).
            let modelWasRunning = worker != nil
            let results = try autoreleasepool { try commit(prepared) }
            let seconds = Date().timeIntervalSince(started)
            // A job that started the model is startup time, not a per-page or per-chunk cost. Deferred text work often
            // never starts it in phase one; then these seconds are extraction only, and phase two adds its model time.
            measure(prepared, seconds: seconds, countsTime: modelWasRunning || worker == nil)
            committed(index, job, results, seconds / Double(job.files.count))
        }
    }

    /// Inline indexing measures extraction and embedding together under the cost's long-standing name. Kinds with
    /// deferred vectors split into `.first`/`.second`; audio and video still embed in phase one.
    private func costName(_ name: String) -> String {
        guard defersVectors else { return name }
        switch name {
        case "screenshot", "image", "pdfPage", "docChunk", "codeStretch", "audioSecond", "videoSecond":
            return name + ".first"
        default: return name
        }
    }

    /// What a job read and how long it took (its reading and its model's work, which overlap), for `MeasuredCosts`.
    /// The vector share is recorded even when `countsTime` rejects a model-startup batch: those units still queue
    /// their phase-two vectors, and leaving them out would make the share too high.
    private func measure(_ prepared: Prepared, seconds: Double, countsTime: Bool) {
        func time(_ name: String, units: Double) {
            if countsTime { measured.add(costName(name), units: units, seconds: seconds) }
        }
        switch prepared.payload {
        case .images(let screenshot, let ready):
            if defersVectors {
                let semanticOCR = ready.filter { $0.ocr.count >= 12 }.count
                // Every image leaves its visual vector for phase two; a screenshot with enough OCR leaves its text vector too.
                measured.addVectorShare(screenshot ? "screenshot" : "image", units: Double(ready.count),
                                        vectors: Double(ready.count + (screenshot ? semanticOCR : 0)))
            }
            time(screenshot ? "screenshot" : "image", units: Double(ready.count))
        case .pdf(let pages, _, _, _):
            if defersVectors {
                // A rendered page leaves its image vector for phase two too; a glyph-order page leaves that as well as
                // the separate text vector made from its garbled layer.
                let vectors = pages.reduce(0) { count, page in
                    count + (page.garbled != nil ? 1 : 0) + (page.imagePath != nil ? 1 : 0)
                        + (page.imagePath == nil && SearchText.hasProse(page.text) ? 1 : 0)
                }
                measured.addVectorShare("pdfPage", units: Double(pages.count), vectors: Double(vectors))
            }
            time("pdfPage", units: Double(pages.count))
        case .doc(let chunks, _, _, _, _):
            // Chunks with a vector: a data dump's go to keyword search only and take next to nothing, which isn't
            // what a chunk of prose costs (the estimate can't tell them apart from a file's size).
            let worded = chunks.filter(SearchText.hasProse).count
            if defersVectors { measured.addVectorShare("docChunk", units: Double(worded), vectors: Double(worded)) }
            if worded > 0 { time("docChunk", units: Double(worded)) }
        case .audio(_, let duration): time("audioSecond", units: duration)
        case .video(_, _, let duration): time("videoSecond", units: duration)
        case .audioDeferred(_, let duration):
            // Phase two decodes the media whether or not any window survives silence/duplicate filtering, so every
            // measured second of media carries a second-phase share.
            if defersVectors, let duration {
                measured.addVectorShare("audioSecond", units: duration, vectors: duration)
            }
            time("audioSecond", units: duration ?? 0)
        case .videoDeferred(let duration):
            if defersVectors, let duration {
                measured.addVectorShare("videoSecond", units: duration, vectors: duration)
            }
            time("videoSecond", units: duration ?? 0)
        case .code(let file):
            if defersVectors {
                let worded = file.pieces.filter { SearchText.hasWords($0.text) }.count
                measured.addVectorShare("codeStretch", units: Double(file.pieces.count), vectors: Double(worded))
            }
            time("codeStretch", units: Double(file.pieces.count))
        case .nothing: break
        }
    }

    /// Files read and embedded together (images 8 at a time, other files one by one), or one step of a long file
    /// (`step`: the pages of a PDF or the chunks of a document to read, from 0). The first step comes with the file.
    struct Job: Sendable {
        let files: [FileRecord]
        var step: Range<Int>?
        /// New or changed files a sync put first: their vectors may be embedded even when the backfill is paused.
        var immediateVectors = false
    }

    /// Gives the overlap pipeline its own reference to a prepared artifact before OCR/commit. A hard link is free on
    /// the scratch volume; a copy is the fallback. The pipeline owns the reference only when the speculator accepts it.
    private static func speculateVectorImage(preparedPath: String, kind: SegmentKind, budget: Int, batchFolder: URL,
                                             speculator: (@Sendable (SpeculativeVectorImage) -> String?)?) -> String? {
        guard let speculator else { return nil }
        let folder = batchFolder.deletingLastPathComponent().appendingPathComponent("vector-artifacts")
        let source = URL(fileURLWithPath: preparedPath)
        let destination = folder.appendingPathComponent(UUID().uuidString + "." + source.pathExtension)
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            do {
                try FileManager.default.linkItem(at: source, to: destination)
            } catch {
                try FileManager.default.copyItem(at: source, to: destination)
            }
        } catch { return nil }
        let bytes = (try? FileManager.default.attributesOfItem(atPath: destination.path)[.size] as? Int64) ?? 0
        let image = SpeculativeVectorImage(imagePath: destination.path, kind: kind, budget: budget, bytes: bytes)
        guard let id = speculator(image) else {
            try? FileManager.default.removeItem(at: destination)
            return nil
        }
        return id
    }

    /// Images and screenshots go to the model 8 at a time; other files one by one.
    static func batches(_ queue: [FileRecord]) -> [[FileRecord]] {
        var batches: [[FileRecord]] = []
        var index = 0
        while index < queue.count {
            var batch = [queue[index]]
            if batch[0].kind == .image || batch[0].kind == .screenshot {
                while index + batch.count < queue.count, batch.count < 8,
                      queue[index + batch.count].kind == batch[0].kind {
                    batch.append(queue[index + batch.count])
                }
            }
            batches.append(batch)
            index += batch.count
        }
        return batches
    }

    /// Compares the index with the current model and settings (`embedderSource`), without starting the model; a
    /// change empties the index (see `resetOnModelChange`) or throws `fingerprintMismatch`. Without a known source the
    /// check waits for the first file to embed.
    public func checkModel() throws {
        guard let embedderSource else { return }
        try adopt("\(embedderSource) | \(options.fingerprint)")
    }

    private func adopt(_ fingerprint: String) throws {
        guard let indexed = try store.meta("fingerprint"), indexed != fingerprint else { return }
        guard let resetOnModelChange else { throw IndexerError.fingerprintMismatch(index: indexed, now: fingerprint) }
        // Everything is queued again: a run that's under way goes on with its batch, and later runs take the rest.
        try store.resetAll()
        resetOnModelChange(indexed, fingerprint)
    }

    private func fullWorker() throws -> any Embedder {
        if let worker { return worker }
        let started = try makeEmbedder()
        let fingerprint = "\(started.info.vectorSource) | \(options.fingerprint)"
        do {
            try adopt(fingerprint)
        } catch {
            started.close()
            throw error
        }
        try store.setMeta("fingerprint", fingerprint)
        try store.setMeta("vector_source", started.info.vectorSource)
        worker = started
        return started
    }

    /// The overlap pipeline uses the same startup path as the ordinary second phase: model compatibility is adopted or
    /// rejected before any opportunistic vector can be written, even when its input is already in the vector cache.
    public func overlapEmbedder() throws -> any Embedder {
        try fullWorker()
    }

    /// Applies overlap-pipeline results on the indexing thread. The pipeline itself never touches SQLite; stale rows
    /// are still ignored by the same segment/token generation check the ordinary second phase uses.
    public func applyOverlappedVectorResults(_ results: [VectorImagePipeline.Result]) throws {
        guard !results.isEmpty else { return }
        _ = try overlapEmbedder()
        var embedded: [VectorJob] = []
        var seconds = 0.0
        try store.db.transaction {
            for result in results {
                if try store.vectorJobIsPolicySkipped(segment: result.job.segment, token: result.job.token) {
                    continue   // paused while speculative inference was in flight; its persistent row stays recoverable
                }
                if let vector = result.vector {
                    try store.applyVector(segment: result.job.segment, token: result.job.token, vector: vector,
                                          modality: .image, promptHash: result.key)
                    embedded.append(result.job)
                    seconds += result.seconds
                } else if let error = result.error {
                    try store.failVectorJob(result.job, detail: error)
                }
            }
        }
        if !embedded.isEmpty {
            recordOverlappedVectorJobs(embedded, seconds: seconds)
        }
    }

    /// The second indexing phase: embed segments whose text is already searchable. Batches stay small enough for
    /// the embedder's own sequence packing; each batch is applied as one transaction so stopping or crashing never
    /// loses work that's already in the queue.
    @discardableResult
    public func finishQueuedVectors(batch: Int = 16, immediateOnly: Bool = false,
                                    shouldStop: () -> Bool = { false },
                                    onBatch: (Int, Int) -> Void = { _, _ in }) throws -> Int {
        var done = 0
        defer {
            if let costsFolder, measured.hasMeasurements {
                MeasuredCosts.merge(measured, into: costsFolder)
                measured = MeasuredCosts()
            }
        }
        while !shouldStop() {
            let jobs = try store.vectorJobs(limit: batch, immediateOnly: immediateOnly)
            guard !jobs.isEmpty else { break }
            // Startup is one fixed cost, not a per-chunk cost; start it only when a readable job really needs it.
            var worker: (any Embedder)?
            func embeddingWorker() throws -> (worker: any Embedder, startup: Double) {
                if let worker { return (worker, 0) }
                let startupStarted = Date()
                let made = try fullWorker()
                worker = made
                return (made, Date().timeIntervalSince(startupStarted))
            }
            let textJobs = jobs.filter { $0.input == .text }
            if !textJobs.isEmpty {
                let hashes = textJobs.map { Vectors.promptHash($0.prompt) }
                let cached = try store.cachedVectors(hashes: Set(hashes))
                var uniqueHashes: [String] = []
                var prompts: [String: String] = [:]
                var jobsByHash: [String: [VectorJob]] = [:]
                var cacheHits: [(VectorJob, String, [Float])] = []
                for (job, hash) in zip(textJobs, hashes) {
                    if let vector = cached[hash] {
                        cacheHits.append((job, hash, vector))
                    } else if jobsByHash[hash] != nil {
                        jobsByHash[hash]?.append(job)
                    } else {
                        uniqueHashes.append(hash)
                        prompts[hash] = job.prompt
                        jobsByHash[hash] = [job]
                    }
                }
                // An external embedder's source is unknown until it starts. Even a fully cached batch has to make
                // that check once: otherwise a worker change could be missed precisely because no prompt needs
                // inference. llama.cpp is checked ahead of time through `embedderSource`, so it keeps the savings.
                if !cacheHits.isEmpty, embedderSource == nil { _ = try embeddingWorker() }
                // Cache hits cost no model time and are committed before any new embedding work, so a later failure
                // cannot lose them. Exact duplicate prompts inside this batch are embedded once as well.
                if !cacheHits.isEmpty {
                    try store.db.transaction {
                        for (job, hash, vector) in cacheHits {
                            try store.applyVector(segment: job.segment, token: job.token, vector: vector,
                                                  modality: job.modality, promptHash: hash)
                        }
                    }
                }
                if !uniqueHashes.isEmpty {
                    let textWorker = try embeddingWorker().worker
                    let started = Date()
                    let embedded = try IndexProfiler.measure("vector.text.inference") {
                        try textWorker.embedTexts(uniqueHashes.compactMap { prompts[$0] })
                    }
                    let seconds = Date().timeIntervalSince(started)
                    guard embedded.count == uniqueHashes.count else {
                        throw WorkerError.failed("embedded \(embedded.count) vectors for \(uniqueHashes.count) prompts")
                    }
                    try store.db.transaction {
                        for (hash, vector) in zip(uniqueHashes, embedded) {
                            for job in jobsByHash[hash] ?? [] {
                                try store.applyVector(segment: job.segment, token: job.token, vector: vector,
                                                      modality: job.modality, promptHash: hash)
                            }
                        }
                    }
                    measureVectorJobs(uniqueHashes.compactMap { jobsByHash[$0]?.first }, seconds: seconds)
                }
            }
            let imageJobs = jobs.filter { $0.input == .image }
            var missingImages = 0
            if !imageJobs.isEmpty {
                let started = Date()
                var startupSeconds = 0.0
                var embedded: [(VectorJob, [Float], String?)] = []
                var imageCache: [String: [Float]] = [:]
                let folder = scratch.appendingPathComponent("vectors-\(UUID().uuidString)")
                defer { try? FileManager.default.removeItem(at: folder) }
                try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
                let imageOptions = options
                var preparations: [Int64: PendingVectorImage] = [:]
                var startedPreparations: [PendingVectorImage] = []
                defer {
                    // A worker failure can leave the pass while the next image is still decoding. Let that one finish
                    // before the shared scratch folder is removed; its result is simply unused.
                    for preparation in startedPreparations { _ = preparation.wait() }
                }
                func preparation(for job: VectorJob) -> PendingVectorImage {
                    if let pending = preparations[job.segment] { return pending }
                    let pending = PendingVectorImage { Self.prepareVectorImage(job, options: imageOptions, into: folder) }
                    preparations[job.segment] = pending
                    startedPreparations.append(pending)
                    preparing.async { pending.perform() }
                    return pending
                }
                for (position, job) in imageJobs.enumerated() {
                    let pending = preparation(for: job)
                    if position + 1 < imageJobs.count { _ = preparation(for: imageJobs[position + 1]) }
                    let outcome = pending.wait()
                    let screenshot = job.fileKind == .screenshot
                    let imagePath: String
                    let key: String?
                    switch outcome {
                    case .missing:
                        try store.markVectorJobMissing(segment: job.segment, token: job.token)
                        missingImages += 1
                        continue
                    case .failed(let error):
                        try store.failVectorJob(job, detail: error)
                        continue
                    case .prepared(let preparedPath, let preparedKey):
                        imagePath = preparedPath
                        key = preparedKey
                    }
                    let budget = job.kind == .pageImage ? options.pageBudget
                        : screenshot ? options.screenshotBudget : options.photoBudget
                    if let key {
                        if imageCache[key] == nil,
                           let cached = try store.cachedVectors(hashes: [key])[key] {
                            imageCache[key] = cached
                        }
                        if let vector = imageCache[key] {
                            // An external embedder's source is still unknown until it starts once. The cache can skip
                            // inference, not the compatibility check that protects every other queued vector.
                            if embedderSource == nil { startupSeconds += try embeddingWorker().startup }
                            embedded.append((job, vector, key))
                            continue
                        }
                    }
                    // Model startup is a batch-level failure: don't mistake it for this picture being corrupt,
                    // and don't count its one-off cost as per-vector work.
                    let startedWorker = try embeddingWorker()
                    startupSeconds += startedWorker.startup
                    do {
                        let embedding = try IndexProfiler.measure(job.kind == .pageImage ? "vector.page.inference" : "vector.image.inference") {
                            try startedWorker.worker.embedImages([imagePath], budget: budget)
                        }
                        guard let vector = embedding.first?.vector else {
                            throw WorkerError.failed(embedding.first?.error ?? "embedded no vector for \(job.path)")
                        }
                        if let key { imageCache[key] = vector }
                        embedded.append((job, vector, key))
                    } catch let error as WorkerError {
                        if case .died = error { throw error }
                        if case .failed(let why) = error {
                            try store.failVectorJob(job, detail: why)
                        } else {
                            try store.failVectorJob(job, detail: "\(error)")
                        }
                    } catch {
                        try store.failVectorJob(job, detail: "\(error)")
                    }
                }
                let seconds = Date().timeIntervalSince(started) - startupSeconds
                try store.db.transaction {
                    for (job, vector, key) in embedded {
                        try store.applyVector(segment: job.segment, token: job.token, vector: vector,
                                              modality: job.modality, promptHash: key)
                    }
                }
                measureVectorJobs(embedded.map(\.0), seconds: seconds)
            }
            var missingMedia = 0
            for job in jobs where job.input == .media {
                if try finishMediaVectorJob(job, embeddingWorker: embeddingWorker) == .missing {
                    missingMedia += 1
                }
            }
            let processed = jobs.count - missingImages - missingMedia
            done += processed
            onBatch(done, processed)
        }
        return done
    }

    private enum MediaJobResult {
        case done
        case missing
    }

    /// The second phase of one audio/video file. The first phase couldn't know how many rows there would be:
    /// silence removes audio windows and duplicate-frame filtering removes frames. Decode now, embed the surviving
    /// pieces, and replace the one placeholder with real timed rows only if this exact queue generation is still live.
    private func finishMediaVectorJob(
        _ job: VectorJob,
        embeddingWorker: () throws -> (worker: any Embedder, startup: Double)
    ) throws -> MediaJobResult {
        if !FileManager.default.fileExists(atPath: job.path) {
            try store.markVectorJobMissing(segment: job.segment, token: job.token)
            return .missing
        }
        let folder = scratch.appendingPathComponent("media-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
        let started = Date()
        let mediaOptions = options
        var startupSeconds = 0.0
        var duration = 0.0
        var frames: [MediaPiece] = []
        var sound: [MediaPiece] = []
        let quota = ScratchQuota(limitBytes: mediaOptions.mediaScratchBytes)

        do {
            // A runaway ffmpeg/AVFoundation decode needs the same watchdog attribution as first-phase extraction.
            Self.startReading(job.path)
            defer { Self.stopReading(job.path) }
            switch job.fileKind {
            case .audio:
                let (pieces, mediaDuration) = try audioWindows(of: URL(fileURLWithPath: job.path),
                                                               window: mediaOptions.audioWindow,
                                                               hop: mediaOptions.audioHop, to: folder, quota: quota)
                sound = pieces
                duration = mediaDuration
            case .video:
                let extracted = try videoKeyframes(of: URL(fileURLWithPath: job.path), every: mediaOptions.frameInterval,
                                                   maxPixel: 1024, to: folder, quota: quota)
                frames = extracted.frames
                duration = extracted.duration
                if extracted.hasAudio {
                    sound = try audioWindows(of: URL(fileURLWithPath: job.path), window: mediaOptions.audioWindow,
                                             hop: mediaOptions.audioHop, to: folder, quota: quota).pieces
                }
            default:
                throw ExtractError.unreadable("queued media job is \(job.fileKind.rawValue), not audio or video")
            }
        } catch {
            if !FileManager.default.fileExists(atPath: job.path) {
                try store.markVectorJobMissing(segment: job.segment, token: job.token)
                return .missing
            }
            try store.failVectorJob(job, detail: FailureText.describe(error))
            return .done
        }

        // Portable ffprobe/probing can return "no streams" without throwing when a removable drive went away after
        // the first existence check. Don't mistake that for an empty but healthy media file and drop the job forever.
        if !FileManager.default.fileExists(atPath: job.path) {
            try store.markVectorJobMissing(segment: job.segment, token: job.token)
            return .missing
        }

        var frameVectors: [Embedding] = []
        var soundVectors: [Embedding] = []
        // Startup is a batch-level failure: keep the queued media job instead of mistaking it for a corrupt file.
        var startedWorker: (worker: any Embedder, startup: Double)?
        if !frames.isEmpty || !sound.isEmpty {
            let made = try embeddingWorker()
            startupSeconds += made.startup
            startedWorker = made
        }
        do {
            if let startedWorker {
                if !frames.isEmpty {
                    frameVectors = try startedWorker.worker.embedImages(frames.map(\.path), budget: options.frameBudget)
                    guard frameVectors.count == frames.count else {
                        throw WorkerError.failed("embedded \(frameVectors.count) frame vectors for \(frames.count) frames")
                    }
                }
                if !sound.isEmpty {
                    soundVectors = try startedWorker.worker.embedAudio(sound.map(\.path))
                    guard soundVectors.count == sound.count else {
                        throw WorkerError.failed("embedded \(soundVectors.count) audio vectors for \(sound.count) windows")
                    }
                }
            }
        } catch let error as WorkerError {
            if case .died = error { throw error }
            if case .failed(let why) = error {
                try store.failVectorJob(job, detail: why)
            } else {
                try store.failVectorJob(job, detail: "\(error)")
            }
            return .done
        } catch {
            try store.failVectorJob(job, detail: "\(error)")
            return .done
        }

        let empty = frames.isEmpty && sound.isEmpty
        var info = (try? store.info(of: job.file)) ?? [:]
        info["duration"] = String(format: "%.1f", duration)
        if job.fileKind == .video {
            info["frames"] = "\(frames.count)"
            info["sound_windows"] = "\(sound.count)"
        }
        let state = empty ? "skipped" : "done"
        let detail: String? = empty
            ? (job.fileKind == .audio ? "silent or shorter than 2 s" : "no frames or sound")
            : nil
        var completed = false
        try store.db.transaction {
            guard try store.hasVectorJob(segment: job.segment, token: job.token) else { return }
            for (frame, embedding) in zip(frames, frameVectors) {
                try store.addSegment(file: job.file, kind: .frame, modality: .image, loc: frame.start,
                                     locEnd: frame.end, vector: embedding.vector)
            }
            for (piece, embedding) in zip(sound, soundVectors) {
                try store.addSegment(file: job.file, kind: .audio, modality: .audio, loc: piece.start,
                                     locEnd: piece.end, vector: embedding.vector)
            }
            try store.removeVectorJobPlaceholder(segment: job.segment, token: job.token)
            try store.finish(job.file, state: state, detail: detail, info: info)
            completed = true
        }
        if completed, duration > 0 {
            let name = job.fileKind == .audio ? "audioSecond.second" : "videoSecond.second"
            measured.add(name, units: duration, seconds: max(0, Date().timeIntervalSince(started) - startupSeconds))
        }
        return .done
    }

    /// Records vectors the overlap pipeline embedded while extraction was still running. Called by the indexing service
    /// after the pipeline drains, so `measured` itself remains confined to the indexing thread.
    public func recordOverlappedVectorJobs(_ jobs: [VectorJob], seconds: Double) {
        measureVectorJobs(jobs, seconds: seconds)
    }

    /// Adds a second-phase batch's model time beside the first phase's cost for its kind. Each queued row is
    /// one chunk/page/stretch/OCR text; mixed batches share the batch's seconds by count, which averages out over a run.
    private func measureVectorJobs(_ jobs: [VectorJob], seconds: Double) {
        var units: [String: Double] = [:]
        for job in jobs {
            let name: String?
            switch (job.fileKind, job.kind) {
            case (.doc, .chunk): name = "docChunk"
            case (.pdf, .page), (.pdf, .pageImage): name = "pdfPage"
            case (.screenshot, .ocr), (.screenshot, .image): name = "screenshot"
            case (.image, .image): name = "image"
            case (.code, .lines), (.code, .cells): name = "codeStretch"
            default: name = nil
            }
            if let name { units[name, default: 0] += 1 }
        }
        for (name, count) in units {
            measured.add(name + ".second", units: count, seconds: seconds * count / Double(jobs.count))
        }
    }

    // MARK: Prepare (any thread: files only, no database, no model)

    /// A job read from disk and decoded, ready for the model. Its scratch files live in `folder`.
    struct Prepared: Sendable {
        let batch: [FileRecord]
        let step: Range<Int>?                // a long file's later step (`Job.step`)
        let immediateVectors: Bool             // `Job.immediateVectors`
        let folder: URL
        var outcomes: [Int: Outcome] = [:]   // files already settled (skipped or failed while reading)
        var payload = Payload.nothing
    }

    struct Outcome: Sendable {
        let state: String
        let detail: String?
    }

    enum Payload: Sendable {
        case nothing
        case images(screenshot: Bool, ready: [ReadyImage])
        /// `read`: the pages read (from 0) of the PDF's `total`.
        case pdf(pages: [PDFExtractor.Page], read: Range<Int>, total: Int, title: String?)
        /// `chunks`: the ones in `read` (from 0) of the document's `total` (counted up to `IndexOptions.maxChunks` + 1).
        case doc(chunks: [String], sections: [String?], read: Range<Int>, total: Int, characters: Int)
        case audio(pieces: [MediaPiece], duration: Double)
        case video(frames: [MediaPiece], sound: [MediaPiece], duration: Double)
        /// Only cheap metadata/tags have been read; decoding and embedding are a queued second-phase media job.
        case audioDeferred(tags: String?, duration: Double?)
        case videoDeferred(duration: Double?)
        case code(CodeExtractor.File)
    }

    struct ReadyImage: Sendable {
        let slot: Int
        let image: ImageExtractor.Prepared
        var ocr: String
        var overlap: String?
    }

    /// A batch being prepared on the preparation queue.
    final class PendingBatch: @unchecked Sendable {
        private let ready = DispatchSemaphore(value: 0)
        private let work: @Sendable () -> Prepared
        private let lock = NSLock()
        private var began = false
        private var value: Prepared?

        init(work: @escaping @Sendable () -> Prepared) {
            self.work = work
        }

        /// Runs once, wherever it first gets a thread. The consumer does it itself when the preparation queue is
        /// starved: a parallel Swift test run can otherwise fill every cooperative thread with indexers waiting here.
        func perform() {
            lock.lock()
            if began {
                lock.unlock()
                return
            }
            began = true
            lock.unlock()
            fulfill(work())
        }

        private func fulfill(_ prepared: Prepared) {
            value = prepared
            ready.signal()
        }

        /// Blocks until it's ready. Call once.
        func wait() -> Prepared {
            perform()
            ready.wait()
            return value!
        }
    }

    /// One second-phase image or PDF page prepared for the model. Unlike first-phase extraction, these jobs are
    /// individual vectors, so the prefetch unit is one job rather than one batch.
    enum VectorImageOutcome {
        case prepared(path: String, key: String?)
        case missing
        case failed(String)
    }

    final class PendingVectorImage: @unchecked Sendable {
        private let ready = DispatchSemaphore(value: 0)
        private let work: @Sendable () -> VectorImageOutcome
        private let lock = NSLock()
        private var began = false
        private var value: VectorImageOutcome?

        init(work: @escaping @Sendable () -> VectorImageOutcome) {
            self.work = work
        }

        func perform() {
            lock.lock()
            if began {
                lock.unlock()
                return
            }
            began = true
            lock.unlock()
            let outcome = work()
            lock.lock()
            value = outcome
            lock.unlock()
            ready.signal()
        }

        /// Blocks until it's ready. Unlike the one-shot batch preparer, the vector pass also drains unfinished
        /// preparations in its error path, so a completed preparation can be asked for more than once.
        func wait() -> VectorImageOutcome {
            perform()
            lock.lock()
            if let value {
                lock.unlock()
                return value
            }
            lock.unlock()
            ready.wait()
            lock.lock()
            let value = self.value!
            lock.unlock()
            return value
        }
    }

    private static func prepareVectorImage(_ job: VectorJob, options: IndexOptions, into folder: URL)
        -> VectorImageOutcome {
        guard FileManager.default.fileExists(atPath: job.path) else { return .missing }
        startReading(job.path)
        defer { stopReading(job.path) }
        let screenshot = job.fileKind == .screenshot
        let imagePath: String
        do {
            if job.kind == .pageImage {
                let out = folder.appendingPathComponent(UUID().uuidString + ".png")
                try IndexProfiler.measure("vector.page.prepare") {
                    try PDFExtractor.renderPage(Int(job.loc.rounded()), of: URL(fileURLWithPath: job.path),
                                                pixels: 1400, to: out, png: true)
                }
                imagePath = out.path
            } else {
                imagePath = try IndexProfiler.measure("vector.image.prepare") {
                    try ImageExtractor.prepare(URL(fileURLWithPath: job.path),
                                               maxPixel: screenshot ? 1536 : 1024,
                                               minSide: options.minImageSide, to: folder,
                                               png: screenshot).path
                }
            }
        } catch {
            return FileManager.default.fileExists(atPath: job.path) ? .failed(FailureText.describe(error)) : .missing
        }
        let budget = job.kind == .pageImage ? options.pageBudget
            : screenshot ? options.screenshotBudget : options.photoBudget
        let key = IndexProfiler.measure("vector.input_hash") {
            (try? Data(contentsOf: URL(fileURLWithPath: imagePath))).map {
                Vectors.inputHash(kind: job.kind.rawValue,
                                  detail: "\(job.modality.rawValue)|\(budget)", data: $0)
            }
        }
        return .prepared(path: imagePath, key: key)
    }

    private let preparing = DispatchQueue(label: "DigUp.prepare", qos: .utility, attributes: .concurrent)
    private var jobsPrepared = 0   // names the scratch folders

    /// The file being read (extracted) right now, and since when: for a watchdog. Apple's frameworks have run away on
    /// some files (PDF text extraction growing by gigabytes a minute, never returning), and nothing stops them from
    /// outside but ending the process, so it has to know which file that was. Several files can be in flight now;
    /// the watchdog watches the oldest one, so a finished read can't reset a runaway file's clock.
    public static var nowReading: (path: String, since: Date, active: Int)? {
        readingLock.withLock {
            reading.min { $0.value.since < $1.value.since }
                .map { (path: $0.key, since: $0.value.since, active: reading.count) }
        }
    }
    nonisolated(unsafe) private static var reading: [String: (since: Date, count: Int)] = [:]
    private static let readingLock = NSLock()

    private static func startReading(_ path: String) {
        readingLock.withLock {
            if var current = reading[path] {
                current.count += 1
                reading[path] = current
            } else {
                reading[path] = (Date(), 1)
            }
        }
    }

    private static func stopReading(_ path: String) {
        readingLock.withLock {
            guard var current = reading[path] else { return }
            current.count -= 1
            reading[path] = current.count > 0 ? current : nil
        }
    }

    private func prepare(_ job: Job) -> PendingBatch {
        jobsPrepared += 1
        let (options, folder) = (options, scratch.appendingPathComponent("batch-\(jobsPrepared)"))
        let deferred = defersVectors
        let speculator = deferred ? vectorImageSpeculator : nil
        let mediaPolicy = mediaVectorPolicy
        let pending = PendingBatch {
            Self.prepare(job, options: options, defersVectors: deferred, into: folder,
                         vectorSpeculator: speculator, mediaPolicy: mediaPolicy,
                         scratchQuota: ScratchQuota(limitBytes: options.imageScratchBytes))
        }
        preparing.async { pending.perform() }
        return pending
    }


    static func prepare(_ job: Job, options: IndexOptions, defersVectors: Bool, into folder: URL,
                        vectorSpeculator: (@Sendable (SpeculativeVectorImage) -> String?)? = nil,
                        mediaPolicy: MediaVectorPolicySnapshot = MediaVectorPolicySnapshot(),
                        scratchQuota: ScratchQuota? = nil) -> Prepared {
        let batch = job.files
        var prepared = Prepared(batch: batch, step: job.step, immediateVectors: job.immediateVectors, folder: folder)
        let url = URL(fileURLWithPath: batch[0].path)
        let watchesWholeFile = batch[0].kind != .image && batch[0].kind != .screenshot
        if watchesWholeFile { startReading(batch[0].path) }
        defer { if watchesWholeFile { stopReading(batch[0].path) } }
        do {
            try FileManager.default.createDirectory(at: folder, withIntermediateDirectories: true)
            switch batch[0].kind {
            case .image, .screenshot:
                let screenshot = batch[0].kind == .screenshot
                var ready: [ReadyImage] = []
                for (slot, file) in batch.enumerated() {
                    let url = URL(fileURLWithPath: file.path)
                    startReading(file.path)
                    defer { stopReading(file.path) }
                    do {
                        let image = try IndexProfiler.measure(screenshot ? "extract.screenshot.prepare" : "extract.image.prepare") {
                            try ImageExtractor.prepare(url, maxPixel: screenshot ? 1536 : 1024,
                                                       minSide: options.minImageSide, to: folder,
                                                       png: screenshot)
                        }
                        try scratchQuota?.observe(URL(fileURLWithPath: image.path))
                        let overlap = mediaPolicy.pauses(.image, at: file.path) ? nil : speculateVectorImage(
                            preparedPath: image.path, kind: .image,
                            budget: screenshot ? options.screenshotBudget : options.photoBudget,
                            batchFolder: folder, speculator: vectorSpeculator
                        )
                        ready.append(ReadyImage(slot: slot, image: image, ocr: "", overlap: overlap))
                    } catch let error as ExtractError {
                        if case .temporaryScratchQuota = error {
                            throw error
                        }
                        if case .tooSmall = error {
                            prepared.outcomes[slot] = Outcome(state: "skipped", detail: "\(error)")
                        } else {
                            prepared.outcomes[slot] = Outcome(state: "failed", detail: "\(error)")
                        }
                    }
                }
                if screenshot {
                    // One request per screenshot through the same resident helper. The batch files differ, unlike PDF
                    // pages: the watchdog has to keep attributing a runaway read to the screenshot being recognized.
                    for index in ready.indices {
                        let path = batch[ready[index].slot].path
                        startReading(path)
                        let read = IndexProfiler.measure("extract.screenshot.ocr") {
                            OCR.texts(ofImagesAt: [URL(fileURLWithPath: ready[index].image.path)])
                        }
                        stopReading(path)
                        ready[index].ocr = read.first ?? ""
                    }
                }
                prepared.payload = .images(screenshot: screenshot, ready: ready)
            case .pdf:
                // Long PDFs (books) get their first pages now and the rest after everything else.
                var wanted = 0..<0
                let pageImagesPaused = mediaPolicy.pauses(.image, at: batch[0].path)
                let read = try IndexProfiler.measure("extract.pdf.total") {
                    try PDFExtractor.pages(of: url, range: { total in
                        wanted = (job.step ?? (total > options.bigPDFPages ? 0..<options.pdfStep : 0..<options.maxPages))
                            .clamped(to: 0..<min(total, options.maxPages))
                        return wanted
                    }, minText: options.minPageText, renderPixels: 1400, to: folder) { path in
                        try scratchQuota?.observe(URL(fileURLWithPath: path))
                        return pageImagesPaused ? nil : speculateVectorImage(preparedPath: path, kind: .pageImage,
                                                                             budget: options.pageBudget,
                                                                             batchFolder: folder, speculator: vectorSpeculator)
                    }
                }
                prepared.payload = .pdf(pages: read.pages, read: wanted, total: read.total, title: read.title)
            case .doc:
                // The chunks are cut the same way every time, so a later step goes on where the last one stopped.
                let text = try DocExtractor.text(of: url)
                let pieces = DocExtractor.chunksWithSections(text, limit: options.maxChunks + 1)
                let read = (job.step ?? 0..<options.docStep).clamped(to: 0..<min(pieces.count, options.maxChunks))
                prepared.payload = .doc(chunks: pieces[read].map(\.text), sections: pieces[read].map(\.section),
                                        read: read, total: pieces.count, characters: text.count)
            case .audio:
                if defersVectors || mediaPolicy.pauses(.audio, at: batch[0].path) {
                    prepared.payload = .audioDeferred(tags: MusicTags.of(url), duration: MediaInfo.duration(of: url))
                } else {
                    let (window, hop) = (options.audioWindow, options.audioHop)
                    let quota = ScratchQuota(limitBytes: options.mediaScratchBytes)
                    let (pieces, duration) = try audioWindows(of: url, window: window, hop: hop, to: folder, quota: quota)
                    prepared.payload = .audio(pieces: pieces, duration: duration)
                }
            case .video:
                if defersVectors || mediaPolicy.pauses(.video, at: batch[0].path) {
                    prepared.payload = .videoDeferred(duration: MediaInfo.duration(of: url))
                } else {
                    let (interval, window, hop) = (options.frameInterval, options.audioWindow, options.audioHop)
                    let quota = ScratchQuota(limitBytes: options.mediaScratchBytes)
                    let (frames, duration, hasAudio) = try videoKeyframes(of: url, every: interval, maxPixel: 1024,
                                                                          to: folder, quota: quota)
                    let sound = hasAudio
                        ? try audioWindows(of: url, window: window, hop: hop, to: folder, quota: quota).pieces
                        : []
                    prepared.payload = .video(frames: frames, sound: sound, duration: duration)
                }
            case .file:
                // Normally these rows are already done when the crawl inserts them. This is the recovery path for a
                // type transition or an interrupted older write: keep the existing name row and settle the file.
                for slot in batch.indices {
                    prepared.outcomes[slot] = Outcome(state: "done", detail: nil)
                }
            case .code:
                prepared.payload = .code(try CodeExtractor.read(url, options: options))
            }
        } catch let error as ExtractError {
            if case .leftOut = error {
                prepared.outcomes[0] = Outcome(state: "skipped", detail: "\(error)")
            } else {
                for slot in batch.indices where prepared.outcomes[slot] == nil {
                    prepared.outcomes[slot] = Outcome(state: "failed", detail: "\(error)")
                }
            }
            prepared.payload = .nothing
        } catch {
            for slot in batch.indices where prepared.outcomes[slot] == nil {
                prepared.outcomes[slot] = Outcome(state: "failed", detail: FailureText.describe(error))
            }
            prepared.payload = .nothing
        }
        return prepared
    }

    // MARK: Commit (the indexing thread: the model and the database)

    private func commit(_ prepared: Prepared) throws -> [(String, String?)] {
        let batch = prepared.batch
        let later = prepared.step != nil
        if let step = prepared.step, let outcome = prepared.outcomes[0] {
            return [try stopReading(batch[0], at: step.lowerBound, because: outcome.detail ?? outcome.state)]
        }
        var results = [(String, String?)](repeating: ("failed", nil), count: batch.count)
        try store.db.transaction {
            for (slot, outcome) in prepared.outcomes {
                try store.finish(batch[slot].id, state: outcome.state, detail: outcome.detail)
                results[slot] = (outcome.state, outcome.detail)
            }
        }
        do {
            var preservedOCR: [Int64: String] = [:]
            try store.db.transaction {
            // Read the rules inside the write transaction. A concurrent media pause/resume is serialized against
            // this commit, so queue-vs-missing decisions can't be made from a stale snapshot.
            mediaVectorPolicy = try store.mediaVectorPolicySnapshot()
            // A file requeued for reindexing (`requeueWhenRead`) has kept its old segments searchable until now:
            // they go in this transaction, so what the index has is never worse than before the reindex. Files
            // requeued as changed on disk have none yet; a long file's later steps (`step`) add to what's read.
            if prepared.step == nil {
                if case .nothing = prepared.payload {
                } else {
                    for file in batch where try !store.hasReplacedSegments(file.id) {
                        preservedOCR[file.id] = try store.indexedOCRText(of: file.id)
                        try store.deleteSegments(of: file.id, keepingName: true)
                    }
                }
            }
            switch prepared.payload {
            case .nothing:
                break
            case .images(let screenshot, let ready):
                try images(batch, screenshot: screenshot, ready: ready, preservedOCR: preservedOCR,
                           immediate: prepared.immediateVectors, results: &results)
            case .pdf(let pages, let read, let total, let title):
                results[0] = try pdf(batch[0], pages: pages, read: read, total: total, title: title, later: later,
                                     immediate: prepared.immediateVectors)
            case .doc(let chunks, let sections, let read, let total, let characters):
                results[0] = try doc(batch[0], chunks: chunks, sections: sections, read: read, total: total,
                                     characters: characters, later: later, immediate: prepared.immediateVectors)
            case .audio(let pieces, let duration):
                results[0] = try audio(batch[0], pieces: pieces, duration: duration,
                                       immediate: prepared.immediateVectors)
            case .video(let frames, let sound, let duration):
                results[0] = try video(batch[0], frames: frames, sound: sound, duration: duration,
                                       immediate: prepared.immediateVectors)
            case .audioDeferred(let tags, let duration):
                results[0] = try deferredAudio(batch[0], tags: tags, duration: duration,
                                               immediate: prepared.immediateVectors)
            case .videoDeferred(let duration):
                results[0] = try deferredVideo(batch[0], duration: duration, immediate: prepared.immediateVectors)
            case .code(let code):
                results[0] = try self.code(batch[0], code, immediate: prepared.immediateVectors)
            }
            }
        } catch let error as WorkerError {
            throw error
        } catch let error as IndexerError {
            throw error
        } catch {
            let detail = FailureText.describe(error)
            if let step = prepared.step { return [try stopReading(batch[0], at: step.lowerBound, because: detail)] }
            for (slot, file) in batch.enumerated() where prepared.outcomes[slot] == nil {
                try store.finish(file.id, state: "failed", detail: detail)
                results[slot] = ("failed", detail)
            }
        }
        return results
    }

    /// A long file that can't be read any further: it keeps the pages or chunks read so far, which stay searchable,
    /// and counts as done rather than failed or waiting to be tried again and again.
    private func stopReading(_ file: FileRecord, at place: Int, because problem: String) throws -> (String, String?) {
        var info = try store.info(of: file.id)
        info["read_to"] = nil
        info["read_end"] = nil
        let unit = file.kind == .pdf ? "page" : "chunk"
        try store.finish(file.id, state: "done", detail: "read to \(unit) \(place), not after: \(problem)", info: info)
        return ("done", "stopped before \(unit) \(place + 1): \(problem)")
    }

    private func images(_ batch: [FileRecord], screenshot: Bool, ready: [ReadyImage],
                        preservedOCR: [Int64: String], immediate: Bool, results: inout [(String, String?)]) throws {
        guard !ready.isEmpty else { return }
        let activeVectorPositions = ready.indices.filter {
            !mediaVectorPolicy.pauses(.image, at: batch[ready[$0].slot].path)
        }
        let embeddedImages: [Embedding] = defersVectors || activeVectorPositions.isEmpty ? [] : try fullWorker().embedImages(
            activeVectorPositions.map { ready[$0].image.path },
            budget: screenshot ? options.screenshotBudget : options.photoBudget)
        let vectors = Dictionary(uniqueKeysWithValues: zip(activeVectorPositions, embeddedImages))
        // OCR of a few words is noise; at a sentence or more it becomes useful semantic evidence of what was on
        // screen. It is embedded as text but stored in the separate OCR modality, so its scores are calibrated away
        // from ordinary documents instead of inheriting their scale. When an unchanged screenshot is read again and
        // OCR transiently comes back empty, its previous text stands in: losing those exact words would make the
        // reindex worse than what it replaced.
        func ocrText(at position: Int) -> String {
            let item = ready[position]
            return item.ocr.isEmpty ? preservedOCR[batch[item.slot].id] ?? "" : item.ocr
        }
        let semanticOCR = ready.indices.filter { ocrText(at: $0).count >= 12 }
        func ocrPrompt(at position: Int) -> String {
            let file = batch[ready[position].slot]
            let title = URL(fileURLWithPath: file.path).deletingPathExtension().lastPathComponent
            return Prompts.document(title: title, text: String(ocrText(at: position).prefix(4000)))
        }
        let ocrVectors = defersVectors || semanticOCR.isEmpty ? [] : try fullWorker().embedTexts(semanticOCR.map(ocrPrompt))
        let ocrVector = Dictionary(uniqueKeysWithValues: zip(semanticOCR, ocrVectors))
        let semanticOCRPositions = Set(semanticOCR)
        try store.db.transaction {
            for (position, item) in ready.enumerated() {
                let file = batch[item.slot]
                let mediaPaused = mediaVectorPolicy.pauses(.image, at: file.path)
                if mediaPaused {
                    let segment = try store.addSegment(file: file.id, kind: .image, modality: .image)
                    try store.markMediaVectorMissing(segment: segment, file: file.id, modality: .image,
                                                     input: .image, immediate: immediate)
                } else if defersVectors {
                    let segment = try store.addSegment(file: file.id, kind: .image, modality: .image)
                    let token = try store.queueVector(segment: segment, file: file.id, modality: .image, prompt: "",
                                                      immediate: immediate, input: .image)
                    if let overlap = item.overlap {
                        vectorImageBinder?(overlap, VectorJob(segment: segment, file: file.id, modality: .image,
                                                              prompt: "", token: token, kind: .image,
                                                              fileKind: file.kind, input: .image,
                                                              path: file.path, loc: 0))
                    }
                } else {
                    guard let embedding = vectors[position] else {
                        throw WorkerError.failed("missing an embedded image vector")
                    }
                    guard let vector = embedding.vector else {
                        try store.finish(file.id, state: "failed", detail: embedding.error)
                        results[item.slot] = ("failed", embedding.error)
                        continue
                    }
                    try store.addSegment(file: file.id, kind: .image, modality: .image, vector: vector)
                }
                let ocr = ocrText(at: position)
                if !ocr.isEmpty {
                    let vector = ocrVector[position]
                    let segment = try store.addSegment(file: file.id, kind: .ocr, modality: .ocr, excerpt: excerpt(ocr),
                                                       text: ocr, vector: vector,
                                                       promptHash: vector == nil ? nil : Vectors.promptHash(ocrPrompt(at: position)))
                    if defersVectors, semanticOCRPositions.contains(position) {
                        try store.queueVector(segment: segment, file: file.id, modality: .ocr,
                                              prompt: ocrPrompt(at: position), immediate: immediate)
                    }
                }
                var info = ["width": "\(item.image.width)", "height": "\(item.image.height)"]
                if let taken = item.image.taken { info["taken"] = taken }
                if screenshot { info["ocr_chars"] = "\(ocr.count)" }
                try store.finish(file.id, state: "done", info: info)
                results[item.slot] = ("done", screenshot ? "ocr \(ocr.count) chars" : nil)
            }
        }
    }

    /// Pages `read` of a PDF (all of a short one, a step of a long one). A long one stays `partial` with `read_to` and
    /// `read_end` (pages, from 0) in its info until its last step.
    private func pdf(_ file: FileRecord, pages: [PDFExtractor.Page], read: Range<Int>, total: Int, title: String?,
                     later: Bool, immediate: Bool) throws -> (String, String?) {
        let end = min(total, options.maxPages)
        let unread = read.upperBound < end
        guard !pages.isEmpty || later || unread else {
            try store.finish(file.id, state: "skipped", detail: "no pages")
            return ("skipped", "no pages")
        }
        let title = title ?? URL(fileURLWithPath: file.path).deletingPathExtension().lastPathComponent
        let textPages = pages.filter { $0.imagePath == nil }
        // A page that's mostly digits (a table, a data listing) gets keyword search only.
        let wordPages = textPages.filter { SearchText.hasProse($0.text) }
        let imagePages = pages.filter { $0.imagePath != nil }
        let pageImagesPaused = mediaVectorPolicy.pauses(.image, at: file.path)
        let vectorImagePages = pageImagesPaused ? [] : imagePages
        let garbledPages = pages.filter { $0.garbled != nil }   // rendered too: among `imagePages`
        var textVectors: [Int: [Float]] = [:]   // by page number
        var imageVectors: [Embedding] = []
        var garbledVectors: [[Float]] = []
        if !defersVectors && (!wordPages.isEmpty || !garbledPages.isEmpty || !vectorImagePages.isEmpty) {
            let worker = try fullWorker()
            let vectors = try worker.embedTexts(wordPages.map {
                Prompts.document(title: title, text: String($0.text.prefix(4000)))
            })
            textVectors = Dictionary(uniqueKeysWithValues: zip(wordPages.map(\.number), vectors))
            garbledVectors = try worker.embedTexts(garbledPages.map {
                Prompts.document(title: title, text: String($0.garbled!.prefix(4000)))
            })
            imageVectors = try worker.embedImages(vectorImagePages.compactMap(\.imagePath), budget: options.pageBudget)
        }
        let wordPageNumbers = Set(wordPages.map(\.number))
        try store.db.transaction {
            var info = later ? try store.info(of: file.id) : [:]
            info["pages"] = "\(total)"
            info["scanned_pages"] = "\((info["scanned_pages"].flatMap(Int.init) ?? 0) + imagePages.count)"
            info["read_to"] = unread ? "\(read.upperBound)" : nil
            info["read_end"] = unread ? "\(end)" : nil
            let detail = unread ? "read to page \(read.upperBound) of \(total)"
                : end < total ? "the first \(end) of \(total) pages" : nil
            // Vectors written below use the page count to decide whether they take part in score calibration.
            try store.finish(file.id, state: unread ? "partial" : "done", detail: detail, info: info)

            // Meaning only: the garbled words are never shown or matched against what you type.
            for (offset, page) in garbledPages.enumerated() {
                let vector: [Float]? = defersVectors ? nil : garbledVectors[offset]
                let segment = try store.addSegment(file: file.id, kind: .page, modality: .text,
                                                   loc: Double(page.number), vector: vector,
                                                   promptHash: vector == nil || page.garbled == nil ? nil : Vectors.promptHash(
                                                    Prompts.document(title: title, text: String(page.garbled!.prefix(4000)))))
                if defersVectors, let garbled = page.garbled {
                    try store.queueVector(segment: segment, file: file.id, modality: .text,
                                          prompt: Prompts.document(title: title, text: String(garbled.prefix(4000))), immediate: immediate)
                }
            }
            for page in textPages {
                let vector = textVectors[page.number]
                let segment = try store.addSegment(file: file.id, kind: .page, modality: .text, loc: Double(page.number),
                                                   excerpt: excerpt(page.text), text: page.text,
                                                   vector: vector,
                                                   promptHash: vector == nil ? nil : Vectors.promptHash(
                                                    Prompts.document(title: title, text: String(page.text.prefix(4000)))))
                if defersVectors, wordPageNumbers.contains(page.number) {
                    try store.queueVector(segment: segment, file: file.id, modality: .text,
                                          prompt: Prompts.document(title: title, text: String(page.text.prefix(4000))), immediate: immediate)
                }
            }
            if defersVectors || pageImagesPaused {
                for page in imagePages {
                    let segment = try store.addSegment(file: file.id, kind: .pageImage, modality: .image,
                                                       loc: Double(page.number),
                                                       excerpt: page.text.isEmpty ? nil : excerpt(page.text),
                                                       text: page.text)
                    if pageImagesPaused {
                        try store.markMediaVectorMissing(segment: segment, file: file.id, modality: .image,
                                                         input: .image, immediate: immediate)
                        continue
                    }
                    let token = try store.queueVector(segment: segment, file: file.id, modality: .image, prompt: "",
                                                      immediate: immediate, input: .image)
                    if let overlap = page.overlap {
                        vectorImageBinder?(overlap, VectorJob(segment: segment, file: file.id, modality: .image,
                                                              prompt: "", token: token, kind: .pageImage,
                                                              fileKind: file.kind, input: .image,
                                                              path: file.path, loc: Double(page.number)))
                    }
                }
            } else {
                for (page, embedding) in zip(imagePages, imageVectors) {
                    try store.addSegment(file: file.id, kind: .pageImage, modality: .image, loc: Double(page.number),
                                         excerpt: page.text.isEmpty ? nil : excerpt(page.text), text: page.text,
                                         vector: embedding.vector)
                }
            }
        }
        let ocr = pages.filter(\.ocr).count
        let span = later ? "pages \(read.lowerBound + 1)–\(read.upperBound) of \(total)" : "\(pages.count)/\(total) pages"
        return (unread ? "partial" : "done", "\(span), \(imagePages.count) as images" + (ocr > 0 ? ", \(ocr) read by OCR" : ""))
    }

    /// Chunks `read` of a document (all of a short one, a step of a long one), the way `pdf` reads pages.
    private func doc(_ file: FileRecord, chunks: [String], sections: [String?], read: Range<Int>, total: Int,
                     characters: Int, later: Bool, immediate: Bool) throws -> (String, String?) {
        guard total > 0 else {
            try store.finish(file.id, state: "skipped", detail: "no text")
            return ("skipped", "no text")
        }
        let title = URL(fileURLWithPath: file.path).deletingPathExtension().lastPathComponent
        let contexts = sections.map { section in
            guard let section else { return title }
            return "\(title) | \(section)"
        }
        // Text that's mostly digits (a data dump saved as .txt) gets keyword search only.
        let worded = chunks.indices.filter { SearchText.hasProse(chunks[$0]) }
        let vectors = defersVectors || worded.isEmpty ? [] : try fullWorker().embedTexts(worded.map {
            Prompts.document(title: contexts[$0], text: chunks[$0])
        })
        let vector = Dictionary(uniqueKeysWithValues: zip(worded, vectors))
        let wordedSet = Set(worded)
        let end = min(total, options.maxChunks)
        let unread = read.upperBound < end
        try store.db.transaction {
            for (offset, chunk) in chunks.enumerated() {
                let segmentVector = vector[offset]
                let segment = try store.addSegment(file: file.id, kind: .chunk, modality: .text,
                                                   loc: Double(read.lowerBound + offset + 1), excerpt: excerpt(chunk),
                                                   text: chunk, vector: segmentVector,
                                                   promptHash: segmentVector == nil ? nil : Vectors.promptHash(
                                                    Prompts.document(title: contexts[offset], text: chunk)))
                if defersVectors, wordedSet.contains(offset) {
                    try store.queueVector(segment: segment, file: file.id, modality: .text,
                                          prompt: Prompts.document(title: contexts[offset], text: chunk), immediate: immediate)
                }
            }
            var info = ["chunks": "\(end)", "chars": "\(characters)"]
            info["read_to"] = unread ? "\(read.upperBound)" : nil
            info["read_end"] = unread ? "\(end)" : nil
            let detail = unread ? "read to chunk \(read.upperBound) of \(end)" : end < total ? "the first \(end) chunks" : nil
            if !unread, try store.hasReplacedSegments(file.id) { try store.finishReplacedSegments(of: file.id) }
            try store.finish(file.id, state: unread ? "partial" : "done", detail: detail, info: info)
        }
        let span = later ? "chunks \(read.lowerBound + 1)–\(read.upperBound) of \(end)"
            : unread ? "\(chunks.count) of \(end) chunks" : "\(chunks.count) chunks"
        return (unread ? "partial" : "done",
                span + (worded.count < chunks.count ? ", \(chunks.count - worded.count) for keywords only" : ""))
    }

    /// A code file's stretches of lines (a notebook's of cells), each embedded with the file's path in its repo as its
    /// title, and kept with its lines for keyword search and for opening at the place.
    private func code(_ file: FileRecord, _ code: CodeExtractor.File, immediate: Bool) throws -> (String, String?) {
        guard !code.pieces.isEmpty else {
            try store.finish(file.id, state: "skipped", detail: "no code")
            return ("skipped", "no code")
        }
        // Lines that are mostly numbers and symbols (a table of constants) get keyword search only.
        let worded = code.pieces.indices.filter { SearchText.hasWords(code.pieces[$0].text) }
        let vectors = defersVectors || worded.isEmpty ? [] : try fullWorker().embedTexts(worded.map {
            Prompts.document(title: code.title, text: code.pieces[$0].text)
        })
        let vector = Dictionary(uniqueKeysWithValues: zip(worded, vectors))
        let wordedSet = Set(worded)
        try store.db.transaction {
            for (offset, piece) in code.pieces.enumerated() {
                let segmentVector = vector[offset]
                let segment = try store.addSegment(file: file.id, kind: code.cells == nil ? .lines : .cells,
                                                   modality: .text, loc: Double(piece.first), locEnd: Double(piece.last),
                                                   excerpt: CodeExtractor.summary(piece.text), text: piece.text,
                                                   vector: segmentVector,
                                                   promptHash: segmentVector == nil ? nil : Vectors.promptHash(
                                                    Prompts.document(title: code.title, text: piece.text)))
                if defersVectors, wordedSet.contains(offset) {
                    try store.queueVector(segment: segment, file: file.id, modality: .text,
                                          prompt: Prompts.document(title: code.title, text: piece.text), immediate: immediate)
                }
            }
            var info = ["lines": "\(code.lines)"]
            info["cells"] = code.cells.map(String.init)
            info["repo"] = code.repo
            try store.finish(file.id, state: "done", info: info)
        }
        return ("done", "\(code.pieces.count) stretches, \(code.cells.map { "\($0) cells" } ?? "\(code.lines) lines")"
                + (worded.count < code.pieces.count ? ", \(code.pieces.count - worded.count) for keywords only" : ""))
    }

    /// First phase of an audio file in two-phase indexing: only metadata/tags are searchable immediately. One
    /// placeholder queues the expensive decode as a single media job because silence decides how many real windows exist.
    private func deferredAudio(_ file: FileRecord, tags: String?, duration: Double?, immediate: Bool) throws
        -> (String, String?) {
        if let tags {
            try store.addSegment(file: file.id, kind: .chunk, modality: .none, text: tags)
        }
        let placeholder = try store.addSegment(file: file.id, kind: .audio, modality: .none)
        if mediaVectorPolicy.pauses(.audio, at: file.path) {
            try store.markMediaVectorMissing(segment: placeholder, file: file.id, modality: .none,
                                             input: .media, immediate: immediate)
        } else {
            try store.queueVector(segment: placeholder, file: file.id, modality: .none, prompt: "",
                                  immediate: immediate, input: .media)
        }
        var info: [String: String] = [:]
        if let duration { info["duration"] = String(format: "%.1f", duration) }
        try store.finish(file.id, state: "done", info: info)
        return ("done", "meaning search queued")
    }

    /// First phase of a video in two-phase indexing. Frame count depends on visual deduplication, so one placeholder
    /// stands for the whole decode rather than guesses at rows that may never exist.
    private func deferredVideo(_ file: FileRecord, duration: Double?, immediate: Bool) throws -> (String, String?) {
        let placeholder = try store.addSegment(file: file.id, kind: .frame, modality: .none)
        if mediaVectorPolicy.pauses(.video, at: file.path) {
            try store.markMediaVectorMissing(segment: placeholder, file: file.id, modality: .none,
                                             input: .media, immediate: immediate)
        } else {
            try store.queueVector(segment: placeholder, file: file.id, modality: .none, prompt: "",
                                  immediate: immediate, input: .media)
        }
        var info: [String: String] = [:]
        if let duration { info["duration"] = String(format: "%.1f", duration) }
        try store.finish(file.id, state: "done", info: info)
        return ("done", "meaning search queued")
    }

    private func audio(_ file: FileRecord, pieces: [MediaPiece], duration: Double, immediate: Bool) throws -> (String, String?) {
        // A music file's tags are words to find it by ("who sings this", a genre): keyword search only, the sound
        // itself is what meaning knows. They're written even when there's nothing to embed — a silent or
        // two-second song is still found by its artist.
        let tags = MusicTags.of(URL(fileURLWithPath: file.path))
        guard !pieces.isEmpty else {
            try store.db.transaction {
                if let tags {
                    try store.addSegment(file: file.id, kind: .chunk, modality: .none, text: tags)
                }
                try store.finish(file.id, state: "skipped", detail: "silent or shorter than 2 s")
            }
            return ("skipped", "silent or too short")
        }
        if mediaVectorPolicy.pauses(.audio, at: file.path) {
            try store.db.transaction {
                if let tags {
                    try store.addSegment(file: file.id, kind: .chunk, modality: .none, text: tags)
                }
                let placeholder = try store.addSegment(file: file.id, kind: .audio, modality: .none)
                try store.markMediaVectorMissing(segment: placeholder, file: file.id, modality: .none,
                                                 input: .media, immediate: immediate)
                try store.finish(file.id, state: "done", info: ["duration": String(format: "%.1f", duration)])
            }
            return ("done", "media meaning vector paused")
        }
        let vectors = try fullWorker().embedAudio(pieces.map(\.path))
        try store.db.transaction {
            for (piece, embedding) in zip(pieces, vectors) {
                try store.addSegment(file: file.id, kind: .audio, modality: .audio, loc: piece.start, locEnd: piece.end,
                                     vector: embedding.vector)
            }
            if let tags {
                try store.addSegment(file: file.id, kind: .chunk, modality: .none, text: tags)
            }
            try store.finish(file.id, state: "done", info: ["duration": String(format: "%.1f", duration)])
        }
        return ("done", "\(pieces.count) windows, \(Int(duration)) s")
    }

    private func video(_ file: FileRecord, frames: [MediaPiece], sound: [MediaPiece], duration: Double,
                       immediate: Bool) throws
        -> (String, String?) {
        guard !frames.isEmpty || !sound.isEmpty else {
            try store.finish(file.id, state: "skipped", detail: "no frames or sound")
            return ("skipped", "no frames or sound")
        }
        if mediaVectorPolicy.pauses(.video, at: file.path) {
            try store.db.transaction {
                let placeholder = try store.addSegment(file: file.id, kind: .frame, modality: .none)
                try store.markMediaVectorMissing(segment: placeholder, file: file.id, modality: .none,
                                                 input: .media, immediate: immediate)
                try store.finish(file.id, state: "done", info: ["duration": String(format: "%.1f", duration)])
            }
            return ("done", "media meaning vector paused")
        }
        let worker = try fullWorker()
        let frameVectors = try worker.embedImages(frames.map(\.path), budget: options.frameBudget)
        let soundVectors = try worker.embedAudio(sound.map(\.path))
        try store.db.transaction {
            for (frame, embedding) in zip(frames, frameVectors) {
                try store.addSegment(file: file.id, kind: .frame, modality: .image, loc: frame.start,
                                     locEnd: frame.end, vector: embedding.vector)
            }
            for (piece, embedding) in zip(sound, soundVectors) {
                try store.addSegment(file: file.id, kind: .audio, modality: .audio, loc: piece.start,
                                     locEnd: piece.end, vector: embedding.vector)
            }
            try store.finish(file.id, state: "done", info: ["duration": String(format: "%.1f", duration),
                                                            "frames": "\(frames.count)", "sound_windows": "\(sound.count)"])
        }
        return ("done", "\(frames.count) frames, \(sound.count) sound windows, \(Int(duration)) s")
    }
}
