import Foundation
import Testing
@testable import DigUpKit

/// Two-phase indexing: document text reaches keyword search first, its meaning vectors catch up from a persistent queue.
/// Serialized because synchronous media extraction must not fill every Swift concurrency worker at once on macOS.
@Suite(.serialized) final class TwoStageTests {
    let folder: URL = TestFolders.caches()

    deinit {
        try? FileManager.default.removeItem(at: folder)
    }

    var files: URL { folder.appendingPathComponent("files") }

    func store(_ name: String = "index") throws -> IndexStore {
        try IndexStore(directory: folder.appendingPathComponent(name))
    }

    func document(_ name: String = "notes.txt", text: String) throws -> URL {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let url = files.appendingPathComponent(name)
        try text.write(to: url, atomically: false, encoding: .utf8)
        return url
    }

    func found(_ store: IndexStore, _ word: String) throws -> [String] {
        var paths: [String] = []
        try store.db.query("""
            SELECT f.path FROM fts JOIN segments s ON s.id = fts.rowid JOIN files f ON f.id = s.file
            WHERE fts MATCH ? ORDER BY f.path
            """, [.text("\"\(word)\"")]) { paths.append($0.text(0) ?? "") }
        return paths
    }

    func tableCount(_ store: IndexStore, _ table: String) throws -> Int {
        var count = 0
        try store.db.query("SELECT COUNT(*) FROM \(table)") { count = Int($0.int(0)) }
        return count
    }

    @Test func unknownInstallerIsNameIndexedWithoutContentOrVectorWork() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let installer = files.appendingPathComponent("google-chrome-stable_current_amd64.deb")
        try Data("zzcontentsecret".utf8).write(to: installer)
        let store = try store("filename-only-index")
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { FakeEmbedder() })

        let first = try indexer.sync([files])
        #expect(first.added == 1)
        #expect(first.queued.isEmpty)
        let root = FolderSelection.realPath(files.standardizedFileURL.path)
        let row = try #require(store.files(under: [root]).first)
        #expect(row.kind == .file)
        #expect(row.state == "done")
        #expect(try found(store, "google") == [installer.path])
        #expect(try found(store, "chrome") == [installer.path])
        #expect(try found(store, "zzcontentsecret").isEmpty)
        #expect(try tableCount(store, "segments") == 1)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.counts().vectors == 0)

        try Data("zzcontentsecret changed".utf8).write(to: installer)
        try FileManager.default.setAttributes([.modificationDate: Date().addingTimeInterval(10)],
                                              ofItemAtPath: installer.path)
        let again = try indexer.sync([files])
        #expect(again.changed == 0)
        #expect(again.unchanged == 1)
        #expect(again.queued.isEmpty)
        let reread = try #require(store.files(under: [root]).first)
        #expect(reread.state == "done")
        #expect(reread.size == Int64("zzcontentsecret changed".utf8.count))

        // Renaming onto a document extension changes the kind: the old filename-only state must not suppress content
        // indexing, and the rename itself must not lose the row.
        let text = files.appendingPathComponent("installer-notes.txt")
        try FileManager.default.moveItem(at: installer, to: text)
        let renamed = try indexer.sync([files])
        #expect(renamed.moved == 1)
        #expect(renamed.changed == 1)
        #expect(renamed.queued == [row.id])
        #expect(try indexer.run(only: Set(renamed.queued)) == ["done": 1])
        #expect(try found(store, "zzcontentsecret") == [text.path])

        let binary = files.appendingPathComponent("installer-notes.bin")
        try FileManager.default.moveItem(at: text, to: binary)
        let back = try indexer.sync([files])
        #expect(back.moved == 1)
        #expect(back.changed == 1)
        #expect(back.queued.isEmpty)
        #expect(try found(store, "zzcontentsecret").isEmpty)
        #expect(try store.files(under: [root]).first?.state == "done")
    }

    @Test func noSpaceFailureIsRetriedByTheNextSync() throws {
        _ = try document(text: "A short note that would need no temporary media files.")
        let store = try store("lowdisk-index")
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { FakeEmbedder() })
        #expect(try indexer.sync([files]).added == 1)
        let root = FolderSelection.realPath(files.standardizedFileURL.path)
        let row = try #require(store.files(under: [root]).first)
        try store.finish(row.id, state: "failed", detail: FailureText.noSpace)

        let again = try indexer.sync([files])
        #expect(again.changed == 1)
        #expect(again.queued == [row.id])
        let reread = try #require(store.files(under: [root]).first)
        #expect(reread.state == "pending")
    }

    @Test func mediaScratchQuotaFailsClearlyBeforePartialVectors() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let samples = (0..<48_000).map { Int16($0 % 1_000 < 500 ? 8_000 : -8_000) }
        try AudioExtractor.writeWAV(samples[...], to: files.appendingPathComponent("tone.wav"))
        var options = IndexOptions()
        options.mediaScratchBytes = 1
        let store = try store("media-quota-index")
        let indexer = try Indexer(store: store, options: options, makeEmbedder: { FakeEmbedder() })
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["failed": 1])
        let root = FolderSelection.realPath(files.standardizedFileURL.path)
        let row = try #require(store.files(under: [root]).first)
        #expect(row.state == "failed")
        #expect(row.detail?.contains("quota") == true)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.counts().vectors == 0)
    }

    @Test func scannedPageScratchQuotaFailsClearlyBeforePageVectors() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let pdf = files.appendingPathComponent("scan-like.pdf")
        try TextPDF.write([""], to: pdf)   // no text layer: extraction renders the page as a picture
        var options = IndexOptions()
        options.imageScratchBytes = 1
        let store = try store("image-quota-index")
        let indexer = try Indexer(store: store, options: options, makeEmbedder: { FakeEmbedder() })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["failed": 1])
        let root = FolderSelection.realPath(files.standardizedFileURL.path)
        let row = try #require(store.files(under: [root]).first)
        #expect(row.state == "failed")
        #expect(row.detail?.contains("quota") == true)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.counts().vectors == 0)
    }

    @Test func deferredDocumentIsSearchableBeforeItsVector() throws {
        let document = try document(text: "The harbor ledger mentions the rare word quokkalight in its final notes.")
        let store = try store()
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(embedder.texts == 0)
        #expect(try found(store, "quokkalight") == [document.path])
        #expect(try store.vectorQueueCount() == 1)
        #expect(try store.counts().vectors == 0)

        #expect(try indexer.finishQueuedVectors() == 1)
        #expect(embedder.texts == 1)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.counts().vectors == 1)
        #expect(try found(store, "quokkalight") == [document.path])
    }

    @Test func deferredPDFPagesAreSearchableBeforeTheirVectors() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let pdf = files.appendingPathComponent("ledger.pdf")
        try TextPDF.write([
            "The harbor ledger keeps careful notes. The rare word quokkapage appears on this page. "
                + "The harbor ledger keeps careful notes about the morning shipment, the orchard, the bridge, "
                + "the village, the lantern, and the final notes for the careful keeper of the harbor ledger.",
            "A second page describes the orchard, the bridge, and the morning shipment. The harbor ledger keeps "
                + "careful notes about the morning shipment, the orchard, the bridge, the village, the lantern, "
                + "and the final notes for the careful keeper of the harbor ledger.",
        ], to: pdf)
        let store = try store("pdf-index")
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(embedder.texts == 0)
        #expect(try found(store, "quokkapage") == [pdf.path])
        #expect(try store.vectorQueueCount() == 2)

        #expect(try indexer.finishQueuedVectors() == 2)
        #expect(embedder.texts == 2)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.counts().vectors == 2)
    }

    @Test func deferredPDFPageImagesCatchUpByRenderingTheOriginalPDF() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let pdf = files.appendingPathComponent("scan-like.pdf")
        try TextPDF.write([""], to: pdf)   // no text layer: extraction renders the page as a picture
        let store = try store("pdf-image-index")
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(embedder.texts == 0)
        #expect(try store.vectorQueueCount() == 1)
        #expect(try store.counts().vectors == 0)
        let job = try #require(store.vectorJobs(limit: 1).first)
        #expect(job.input == .image)
        #expect(job.kind == .pageImage)
        #expect(job.loc == 1)

        #expect(try indexer.finishQueuedVectors() == 1)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.counts().vectors == 1)
        var row: (kind: String, modality: String)?
        try store.db.query("SELECT kind, modality FROM segments WHERE kind != 'name'") {
            row = ($0.text(0) ?? "", $0.text(1) ?? "")
        }
        #expect(row?.kind == "page_image")
        #expect(row?.modality == "image")
    }

    @Test func textPromptHashesKeepTheirOriginalFormat() {
        // Schema 16 already persisted keys made as SHA256("text-v1\0" + prompt); changing that spelling would
        // throw away every text vector cached before image-input hashes existed.
        #expect(Vectors.promptHash("title: note | text: hello")
                == "302f179f53c5549467318f502297b92ad583cdbe3ecaf68e2f82286c9f247ab4")
    }

    @Test func duplicateImagesReuseOnePreparedInputVector() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let sample = ImageTests.pictures.appendingPathComponent("ocr-sample.png")
        for name in ["first-copy.png", "second-copy.png"] {
            try FileManager.default.copyItem(at: sample, to: files.appendingPathComponent(name))
        }
        let store = try store("image-dedupe-index")
        let embedder = FakeEmbedder()
        var startups = 0
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: {
            startups += 1
            return embedder
        })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 2)
        #expect(try indexer.run() == ["done": 2])
        #expect(try store.vectorQueueCount() == 2)

        #expect(try indexer.finishQueuedVectors() == 2)
        #expect(embedder.imageCalls == 1)
        #expect(embedder.embeddedImagePaths.count == 1)
        #expect(try store.counts().vectors == 2)
        #expect(startups == 1)
        indexer.closeWorker()

        // A later identical copy reuses the persisted input hash too: it still starts an unknown external worker
        // once for the compatibility check, but doesn't ask it to embed the picture again.
        try FileManager.default.copyItem(at: sample, to: files.appendingPathComponent("third-copy.png"))
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(try indexer.finishQueuedVectors() == 1)
        #expect(embedder.imageCalls == 1)
        #expect(startups == 2)
        #expect(try store.counts().vectors == 3)
    }

    @Test func aFailedPDFPageImageKeepsItsKeywordText() throws {
        let store = try store("pdf-image-failure-index")
        let file = try store.insert(Candidate(path: "/scan.pdf", kind: .pdf, size: 10, mtime: 1, inode: 1, device: 1))
        try store.finish(file, state: "done")
        let segment = try store.addSegment(file: file, kind: .pageImage, modality: .image, loc: 1,
                                           text: "Invoice QXTEST87231")
        try store.queueVector(segment: segment, file: file, modality: .image, prompt: "", immediate: false,
                              input: .image)
        let job = try #require(store.vectorJobs(limit: 1).first)

        try store.failVectorJob(job, detail: "the encoder failed: test page failure")
        #expect(try store.vectorQueueCount() == 0)
        #expect(try found(store, "qxtest87231") == ["/scan.pdf"])
        var count = 0
        try store.db.query("SELECT COUNT(*) FROM segments WHERE kind = 'page_image'") { count = Int($0.int(0)) }
        #expect(count == 1)
        var state: String?
        try store.db.query("SELECT state FROM files WHERE id = ?", [.int(file)]) { state = $0.text(0) }
        #expect(state == "done")
    }

    @Test func aFailedPDFPageImageDoesNotStopAPartialPDF() throws {
        let store = try store("pdf-image-partial-index")
        let file = try store.insert(Candidate(path: "/book.pdf", kind: .pdf, size: 10, mtime: 1, inode: 1, device: 1))
        try store.finish(file, state: "partial", detail: "read to page 30 of 100")
        let segment = try store.addSegment(file: file, kind: .pageImage, modality: .image, loc: 1,
                                           text: "Invoice QXTEST87231")
        try store.queueVector(segment: segment, file: file, modality: .image, prompt: "", immediate: false,
                              input: .image)
        let job = try #require(store.vectorJobs(limit: 1).first)

        try store.failVectorJob(job, detail: "the encoder failed: test page failure")
        #expect(try store.vectorQueueCount() == 0)
        var row: (state: String, detail: String?)?
        try store.db.query("SELECT state, detail FROM files WHERE id = ?", [.int(file)]) {
            row = ($0.text(0) ?? "", $0.text(1))
        }
        #expect(row?.state == "partial")
        #expect(row?.detail == "read to page 30 of 100")
    }

    @Test func immediateVectorJobsAreSeparateFromBackfill() throws {
        let first = try document(text: "The first harbor notes mention quokkaone.")
        let store = try store("immediate-index")
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        indexer.defersVectors = true
        _ = try indexer.sync([files])
        #expect(try indexer.run() == ["done": 1])   // a backfill run: not immediate

        let second = try document("new.txt", text: "The newest harbor notes mention quokkatwo.")
        let sync = try indexer.sync([files])
        #expect(sync.queued.count == 1)
        #expect(try indexer.run(only: Set(sync.queued)) == ["done": 1])
        #expect(try store.vectorQueueCount() == 2)
        #expect(try store.vectorQueueCount(immediateOnly: true) == 1)

        #expect(try indexer.finishQueuedVectors(immediateOnly: true) == 1)
        #expect(try store.vectorQueueCount() == 1)
        #expect(try store.vectorQueueCount(immediateOnly: true) == 0)
        #expect(try indexer.finishQueuedVectors() == 1)
        #expect(try store.vectorQueueCount() == 0)
        #expect(embedder.texts == 2)
        #expect(try found(store, "quokkaone") == [first.path])
        #expect(try found(store, "quokkatwo") == [second.path])
    }

    @Test func aReusedSegmentRowidDoesNotTakeAnOlderVectorsResult() throws {
        let store = try store("reused-rowid-index")
        let file = try store.insert(Candidate(path: "/notes.txt", kind: .doc, size: 10, mtime: 1, inode: 1, device: 1))
        let segment = try store.addSegment(file: file, kind: .chunk, modality: .text, loc: 1, text: "old harbor")
        try store.queueVector(segment: segment, file: file, modality: .text, prompt: "old harbor", immediate: false)
        let oldJob = try #require(store.vectorJobs(limit: 1).first)

        // A missing-file skip is tied to this exact queue token too, not just to the reusable rowid.
        try store.markVectorJobMissing(segment: oldJob.segment, token: oldJob.token)

        // A concurrent reindex can delete the queued row and SQLite can reuse the same rowid for the replacement.
        try store.deleteSegments(of: file, keepingName: true)
        let replacement = try store.addSegment(file: file, kind: .chunk, modality: .text, loc: 1, text: "new harbor")
        #expect(replacement == segment)
        try store.queueVector(segment: replacement, file: file, modality: .text, prompt: "new harbor", immediate: false)

        try store.applyVector(segment: oldJob.segment, token: oldJob.token, vector: [1], modality: oldJob.modality)
        #expect(try store.counts().vectors == 0)   // the replacement did not take the old vector
        #expect(try store.vectorQueueCount() == 1)   // and its own job is still there
        #expect(try store.vectorJobs(limit: 1).count == 1)   // the old missing-file skip does not hide it

        let newJob = try #require(store.vectorJobs(limit: 1).first)
        try store.applyVector(segment: newJob.segment, token: newJob.token, vector: [1], modality: newJob.modality)
        #expect(try store.counts().vectors == 1)
        #expect(try store.vectorQueueCount() == 0)
    }

    @Test func aReusedMediaPlaceholderRowidIsNotRemovedByAnOlderCompletion() throws {
        let store = try store("reused-media-rowid-index")
        let file = try store.insert(Candidate(path: "/clip.mp4", kind: .video, size: 10, mtime: 1, inode: 1, device: 1))
        let placeholder = try store.addSegment(file: file, kind: .frame, modality: .none)
        try store.queueVector(segment: placeholder, file: file, modality: .none, prompt: "", immediate: false,
                              input: .media)
        let oldJob = try #require(store.vectorJobs(limit: 1).first)

        try store.deleteSegments(of: file, keepingName: true)
        let replacement = try store.addSegment(file: file, kind: .chunk, modality: .text, text: "replacement")
        #expect(replacement == placeholder)

        try store.removeVectorJobPlaceholder(segment: oldJob.segment, token: oldJob.token)
        var surviving = 0
        try store.db.query("SELECT COUNT(*) FROM segments WHERE id = ?", [.int(replacement)]) {
            surviving = Int($0.int(0))
        }
        #expect(surviving == 1)
    }

    @Test func deletingQueuedSegmentsDeletesTheirVectorJobs() throws {
        let store = try store("cascade-index")
        let file = try store.insert(Candidate(path: "/notes.txt", kind: .doc, size: 10, mtime: 1, inode: 1, device: 1))
        let segment = try store.addSegment(file: file, kind: .chunk, modality: .text, loc: 1, text: "harbor notes")
        try store.queueVector(segment: segment, file: file, modality: .text, prompt: "harbor notes", immediate: false)
        #expect(try store.vectorQueueCount() == 1)
        try store.deleteSegments(of: file, keepingName: false)
        #expect(try store.vectorQueueCount() == 0)
    }

    @Test func textVectorJobsGoBeforeImagesAndMedia() throws {
        let store = try store("vector-priority-index")
        let file = try store.insert(Candidate(path: "/notes.txt", kind: .doc, size: 10, mtime: 1, inode: 1, device: 1))
        let media = try store.addSegment(file: file, kind: .frame, modality: .none)
        try store.queueVector(segment: media, file: file, modality: .none, prompt: "", immediate: false, input: .media)
        let image = try store.addSegment(file: file, kind: .image, modality: .image)
        try store.queueVector(segment: image, file: file, modality: .image, prompt: "", immediate: false, input: .image)
        let text = try store.addSegment(file: file, kind: .chunk, modality: .text, text: "harbor notes")
        try store.queueVector(segment: text, file: file, modality: .text, prompt: "harbor notes", immediate: false)

        #expect(try store.vectorJobs(limit: 3).map(\.segment) == [text, image, media])
    }

    @Test func vectorProgressCountsExistingVectorsAgainstTheWholeBacklog() throws {
        let store = try store("vector-progress-index")
        let file = try store.insert(Candidate(path: "/notes.txt", kind: .doc, size: 10, mtime: 1, inode: 1, device: 1))
        let embedded = try store.addSegment(file: file, kind: .chunk, modality: .text, text: "already embedded",
                                            vector: [1])
        let queued = try store.addSegment(file: file, kind: .chunk, modality: .text, text: "queued")
        try store.queueVector(segment: queued, file: file, modality: .text, prompt: "queued", immediate: false)

        #expect(try store.vectorProgress() == (done: 1, total: 2))
        let job = try #require(store.vectorJobs(limit: 1).first)
        try store.applyVector(segment: job.segment, token: job.token, vector: [1], modality: job.modality)
        #expect(try store.vectorProgress() == (done: 2, total: 2))
        #expect(embedded != queued)
    }

    @Test func deferredImageVectorsCatchUpFromTheOriginalFile() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let picture = files.appendingPathComponent("blank-300.png")
        let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Pictures")
        try FileManager.default.copyItem(at: fixtures.appendingPathComponent("blank-300.png"), to: picture)
        let store = try store("image-index")
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(try store.vectorQueueCount() == 1)
        #expect(try store.counts().vectors == 0)
        #expect(embedder.texts == 0)

        #expect(try indexer.finishQueuedVectors() == 1)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.counts().vectors == 1)
        var row: (kind: String, modality: String)?
        try store.db.query("SELECT kind, modality FROM segments WHERE kind != 'name'") {
            row = ($0.text(0) ?? "", $0.text(1) ?? "")
        }
        #expect(row?.kind == "image")
        #expect(row?.modality == "image")
    }

    @Test func overlapPipelineReusesThePreparedImageArtifact() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let picture = files.appendingPathComponent("blank-300.png")
        let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Pictures")
        try FileManager.default.copyItem(at: fixtures.appendingPathComponent("blank-300.png"), to: picture)
        let store = try store("image-overlap-index")
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        indexer.defersVectors = true
        let pipeline = VectorImagePipeline(makeEmbedder: { embedder })
        indexer.vectorImageSpeculator = { pipeline.offer($0) }
        indexer.vectorImageBinder = { pipeline.bind($0, job: $1) }

        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        pipeline.drain()
        let results = pipeline.takeResults()
        pipeline.stop()
        #expect(results.count == 1)
        #expect(embedder.imageCalls == 1)
        #expect(embedder.embeddedImagePaths.first?.contains("vector-artifacts") == true)
        #expect(try store.vectorQueueCount() == 1)
        #expect(try store.counts().vectors == 0)

        try indexer.applyOverlappedVectorResults(results)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.counts().vectors == 1)
        #expect(try store.meta("fingerprint") != nil)
        #expect(try indexer.finishQueuedVectors() == 0)
        #expect(embedder.imageCalls == 1)
    }


    @Test func aPausedImageIsNotOfferedToTheOverlapPipeline() throws {
        let root = files.appendingPathComponent("media-policy-overlap")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: ImageTests.pictures.appendingPathComponent("blank-300.png"),
                                         to: root.appendingPathComponent("blank.png"))
        let store = try store("media-policy-overlap-index")
        try store.setMediaVectorPolicy(path: root.path, modalities: Set(MediaVectorKind.allCases), enabled: true)
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        indexer.defersVectors = true
        let pipeline = VectorImagePipeline(makeEmbedder: { embedder })
        indexer.vectorImageSpeculator = { pipeline.offer($0) }
        indexer.vectorImageBinder = { pipeline.bind($0, job: $1) }

        #expect(try indexer.sync([root]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        pipeline.drain()
        #expect(pipeline.takeResults().isEmpty)
        pipeline.stop()
        #expect(embedder.imageCalls == 0)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.mediaVectorQueueCounts().pausedImages == 1)
    }

    @Test func aRejectedOverlapArtifactFallsBackToTheSecondPhase() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let picture = files.appendingPathComponent("blank-300.png")
        let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Pictures")
        try FileManager.default.copyItem(at: fixtures.appendingPathComponent("blank-300.png"), to: picture)
        let store = try store("image-overlap-rejected-index")
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        indexer.defersVectors = true
        indexer.vectorImageSpeculator = { _ in nil }

        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(try store.vectorQueueCount() == 1)
        #expect(try indexer.finishQueuedVectors() == 1)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.counts().vectors == 1)
        #expect(embedder.imageCalls == 1)
    }

    @Test func overlapPipelineReusesARenderedPDFPage() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let pdf = files.appendingPathComponent("scan-like-overlap.pdf")
        try TextPDF.write([""], to: pdf)
        let store = try store("pdf-overlap-index")
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        indexer.defersVectors = true
        let pipeline = VectorImagePipeline(makeEmbedder: { embedder })
        indexer.vectorImageSpeculator = { pipeline.offer($0) }
        indexer.vectorImageBinder = { pipeline.bind($0, job: $1) }

        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        pipeline.drain()
        let results = pipeline.takeResults()
        pipeline.stop()
        #expect(results.count == 1)
        #expect(results.first?.job.kind == .pageImage)
        #expect(embedder.imageCalls == 1)
        #expect(embedder.embeddedImagePaths.first?.contains("vector-artifacts") == true)

        try indexer.applyOverlappedVectorResults(results)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.counts().vectors == 1)
        #expect(try indexer.finishQueuedVectors() == 0)
        #expect(embedder.imageCalls == 1)
    }

    func wav(_ name: String, loud: Bool) throws -> URL {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let count = Int(3 * AudioExtractor.sampleRate)
        let samples = (0..<count).map { index -> Int16 in
            guard loud else { return 0 }
            let wave = sin(2 * Double.pi * 440 * Double(index) / AudioExtractor.sampleRate)
            return Int16((wave * 0.2 * 32767).rounded())
        }
        let url = files.appendingPathComponent(name)
        try AudioExtractor.writeWAV(ArraySlice(samples), to: url)
        return url
    }

    @Test func deferredAudioDecodesAndEmbedsInTheSecondPhase() throws {
        _ = try wav("tone.wav", loud: true)
        let store = try store("audio-index")
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { FakeEmbedder() })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(try store.vectorQueueCount() == 1)
        #expect(try store.counts().vectors == 0)
        let job = try #require(store.vectorJobs(limit: 1).first)
        #expect(job.input == .media)
        #expect(job.kind == .audio)

        #expect(try indexer.finishQueuedVectors() == 1)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.counts().vectors == 1)
        var rows = 0
        try store.db.query("""
            SELECT COUNT(*) FROM segments
            WHERE kind = 'audio' AND modality = 'audio' AND vec IS NOT NULL AND loc IS NOT NULL AND loc_end IS NOT NULL
            """) { rows = Int($0.int(0)) }
        #expect(rows == 1)
        var state: String?
        try store.db.query("SELECT state FROM files WHERE kind = 'audio'") { state = $0.text(0) }
        #expect(state == "done")
    }

    @Test func aMissingDeferredMediaFileKeepsItsVectorJob() throws {
        let tone = try wav("missing-tone.wav", loud: true)
        let store = try store("missing-media-index")
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { FakeEmbedder() })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(try store.vectorQueueCount() == 1)

        try FileManager.default.removeItem(at: tone)
        #expect(try indexer.finishQueuedVectors() == 0)
        #expect(try store.vectorQueueCount() == 1)
        #expect(try indexer.missingVectorJobs() == 1)
        #expect(try store.counts().vectors == 0)
    }

    @Test func modelStartupFailureKeepsTheMediaVectorJob() throws {
        _ = try wav("startup-tone.wav", loud: true)
        let store = try store("media-startup-failure-index")
        var attempts = 0
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: {
            attempts += 1
            throw WorkerError.failed("missing model")
        })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])

        #expect(throws: WorkerError.self) { try indexer.finishQueuedVectors() }
        #expect(attempts == 1)
        #expect(try store.vectorQueueCount() == 1)
        #expect(try store.counts().vectors == 0)
    }

    @Test func aSilentDeferredAudioFileIsSkippedAfterItsQueuedDecode() throws {
        _ = try wav("silent.wav", loud: false)
        let store = try store("silent-audio-index")
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { FakeEmbedder() })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(try store.vectorQueueCount() == 1)

        #expect(try indexer.finishQueuedVectors() == 1)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.counts().vectors == 0)
        var row: (state: String, detail: String?)?
        try store.db.query("SELECT state, detail FROM files WHERE kind = 'audio'") {
            row = ($0.text(0) ?? "", $0.text(1))
        }
        #expect(row?.state == "skipped")
        #expect(row?.detail == "silent or shorter than 2 s")
        var audioRows = 0
        try store.db.query("SELECT COUNT(*) FROM segments WHERE kind = 'audio'") { audioRows = Int($0.int(0)) }
        #expect(audioRows == 0)   // the vector-only placeholder went away
    }

    @Test func deferredVideoFramesCatchUpFromTheOriginalFile() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let clip = files.appendingPathComponent("shots.ts")
        let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Videos")
        try FileManager.default.copyItem(at: fixtures.appendingPathComponent("shots.ts"), to: clip)
        let store = try store("video-index")
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { FakeEmbedder() })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(try store.vectorQueueCount() == 1)
        #expect(try store.counts().vectors == 0)
        let job = try #require(store.vectorJobs(limit: 1).first)
        #expect(job.input == .media)
        #expect(job.kind == .frame)

        #expect(try indexer.finishQueuedVectors() == 1)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.counts().vectors == 3)
        var rows = 0
        try store.db.query("""
            SELECT COUNT(*) FROM segments
            WHERE kind = 'frame' AND modality = 'image' AND vec IS NOT NULL AND loc IS NOT NULL
            """) { rows = Int($0.int(0)) }
        #expect(rows == 3)
    }

    @Test func aMissingDeferredImageKeepsItsVectorJobForTheNextHelper() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let picture = files.appendingPathComponent("blank-300.png")
        let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Pictures")
        try FileManager.default.copyItem(at: fixtures.appendingPathComponent("blank-300.png"), to: picture)
        let store = try store("missing-image-index")
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(try store.vectorQueueCount() == 1)
        _ = try document(text: "The harbor ledger mentions quokkaafter.")
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(try store.vectorQueueCount() == 2)

        // Move it aside and back: the same unchanged file stands in for a removable drive going away and returning.
        let aside = files.appendingPathComponent("blank-300-aside.png")
        try FileManager.default.moveItem(at: picture, to: aside)
        // Even with one-job batches, the missing picture is skipped inside this helper and the document behind it is embedded.
        #expect(try indexer.finishQueuedVectors(batch: 1) == 1)
        #expect(try store.vectorQueueCount() == 1)
        #expect(try indexer.missingVectorJobs() == 1)
        #expect(try store.counts().vectors == 1)
        #expect(try indexer.finishQueuedVectors(batch: 1) == 0)   // no spin on the row still missing here
        var state: String?
        try store.db.query("SELECT state FROM files WHERE path LIKE '%blank-300.png'") { state = $0.text(0) }
        #expect(state == "done")

        try FileManager.default.moveItem(at: aside, to: picture)
        _ = try indexer.sync([files])   // a sync is the helper's signal that missing files may be back
        #expect(try indexer.finishQueuedVectors(batch: 1) == 1)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.counts().vectors == 2)
    }

    @Test func aPassWithOnlyMissingImagesDoesNotStartTheModel() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let picture = files.appendingPathComponent("blank-300.png")
        let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Pictures")
        try FileManager.default.copyItem(at: fixtures.appendingPathComponent("blank-300.png"), to: picture)
        let store = try store("missing-only-index")
        let embedder = FakeEmbedder()
        var starts = 0
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: {
            starts += 1
            return embedder
        })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(starts == 0)

        try FileManager.default.removeItem(at: picture)
        #expect(try indexer.finishQueuedVectors() == 0)
        #expect(starts == 0)
        #expect(try store.vectorQueueCount() == 1)
    }

    @Test func modelStartupFailureKeepsTheImageVectorJob() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let picture = files.appendingPathComponent("blank-300.png")
        let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Pictures")
        try FileManager.default.copyItem(at: fixtures.appendingPathComponent("blank-300.png"), to: picture)
        let store = try store("startup-failure-index")
        var attempts = 0
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: {
            attempts += 1
            throw WorkerError.failed("missing model")
        })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 1)
        #expect(try indexer.run() == ["done": 1])

        #expect(throws: WorkerError.self) { try indexer.finishQueuedVectors() }
        #expect(attempts == 1)
        #expect(try store.vectorQueueCount() == 1)
        #expect(try store.counts().vectors == 0)
    }

    @Test func aFailedDeferredImageDoesNotBlockTheRestOfTheVectorQueue() throws {
        try FileManager.default.createDirectory(at: files, withIntermediateDirectories: true)
        let fixtures = URL(fileURLWithPath: #filePath).deletingLastPathComponent().appendingPathComponent("Pictures")
        try FileManager.default.copyItem(at: fixtures.appendingPathComponent("blank-300.png"),
                                         to: files.appendingPathComponent("blank-300.png"))
        _ = try document(text: "The harbor ledger mentions quokkafollower.")
        let store = try store("image-failure-index")
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        indexer.defersVectors = true
        #expect(try indexer.sync([files]).added == 2)
        #expect(try indexer.run() == ["done": 2])
        #expect(try store.vectorQueueCount() == 2)

        embedder.imageError = "the encoder failed: test image failure"
        #expect(try indexer.finishQueuedVectors() == 2)
        #expect(try store.vectorQueueCount() == 0)
        // The document behind the failed picture still received its text vector.
        #expect(try store.counts().vectors == 1)
        var states: [String: String] = [:]
        try store.db.query("SELECT path, state FROM files") { states[$0.text(0) ?? ""] = $0.text(1) ?? "" }
        #expect(states[files.appendingPathComponent("blank-300.png").path] == "failed")
        #expect(states[files.appendingPathComponent("notes.txt").path] == "done")
        var detail: String?
        try store.db.query("SELECT detail FROM files WHERE state = 'failed'") { detail = $0.text(0) }
        #expect(detail == "the encoder failed: test image failure")
        var imageRows = 0
        try store.db.query("SELECT COUNT(*) FROM segments WHERE kind = 'image'") { imageRows = Int($0.int(0)) }
        #expect(imageRows == 0)
    }

    @Test func duplicateTextPromptsReuseOneVector() throws {
        let store = try store("dedup-index")
        let file = try store.insert(Candidate(path: "/copy.txt", kind: .doc, size: 10, mtime: 1, inode: 1, device: 1))
        try store.finish(file, state: "done")
        let prompt = Prompts.document(title: "copy.txt", text: "Repeated harbor ledger notes with quokkacopy.")
        var segments: [Int64] = []
        for index in 0..<3 {
            let segment = try store.addSegment(file: file, kind: .chunk, modality: .text, loc: Double(index),
                                               text: "Repeated harbor ledger notes with quokkacopy.")
            segments.append(segment)
        }
        for segment in segments.prefix(2) {
            try store.queueVector(segment: segment, file: file, modality: .text, prompt: prompt, immediate: false)
        }
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })

        #expect(try indexer.finishQueuedVectors() == 2)
        #expect(embedder.embeddedTexts == [prompt])
        #expect(try store.counts().vectors == 2)

        try store.queueVector(segment: segments[2], file: file, modality: .text, prompt: prompt, immediate: false)
        #expect(try indexer.finishQueuedVectors() == 1)
        #expect(embedder.embeddedTexts == [prompt])   // the persistent hash reuse: no second model call
        #expect(try store.counts().vectors == 3)
    }

    @Test func aCachedTextBatchStillChecksAnUnknownEmbedder() throws {
        let store = try store("dedup-unknown-embedder-index")
        let file = try store.insert(Candidate(path: "/copy.txt", kind: .doc, size: 10, mtime: 1, inode: 1, device: 1))
        try store.finish(file, state: "done")
        let prompt = Prompts.document(title: "copy.txt", text: "Repeated harbor ledger notes with quokkacopy.")
        var segments: [Int64] = []
        for index in 0..<2 {
            let segment = try store.addSegment(file: file, kind: .chunk, modality: .text, loc: Double(index),
                                               text: "Repeated harbor ledger notes with quokkacopy.")
            segments.append(segment)
        }
        try store.queueVector(segment: segments[0], file: file, modality: .text, prompt: prompt, immediate: false)
        let embedder = FakeEmbedder()
        var startups = 0
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: {
            startups += 1
            return embedder
        })

        #expect(try indexer.finishQueuedVectors() == 1)
        #expect(startups == 1)
        indexer.closeWorker()
        try store.queueVector(segment: segments[1], file: file, modality: .text, prompt: prompt, immediate: false)
        #expect(try indexer.finishQueuedVectors() == 1)
        // The second row is a cache hit, but an embedder whose source is unknown still has to start once so its
        // compatibility check cannot be bypassed. It is not asked to embed the prompt again.
        #expect(startups == 2)
        #expect(embedder.embeddedTexts == [prompt])
    }


    @Test func pausedImageVectorsStayRecoverable() throws {
        let root = files.appendingPathComponent("media-policy-images")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: ImageTests.pictures.appendingPathComponent("ocr-sample.png"),
                                         to: root.appendingPathComponent("paused-copy.png"))
        let store = try store("media-policy-image-index")
        try store.setMediaVectorPolicy(path: root.path, modalities: Set(MediaVectorKind.allCases), enabled: true)
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        indexer.defersVectors = true

        #expect(try indexer.sync([root]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.mediaVectorQueueCounts().pausedImages == 1)
        #expect(try store.mediaVectorWorkCounts(under: root.path).pausedImages == 1)
        #expect(try store.mediaVectorWorkCounts(under: files.path).pausedImages == 1)
        #expect(try tableCount(store, "vector_queue") == 0)   // newly indexed paused media is missing work, not a queued job
        #expect(try tableCount(store, "media_vector_missing") == 1)
        #expect(try indexer.finishQueuedVectors() == 0)
        #expect(embedder.imageCalls == 0)
        #expect(try store.counts().vectors == 0)

        try store.setMediaVectorPolicy(path: root.path, modalities: Set(MediaVectorKind.allCases), enabled: false)
        #expect(try store.vectorQueueCount() == 1)
        #expect(try indexer.finishQueuedVectors() == 1)
        #expect(embedder.imageCalls == 1)
        #expect(try store.counts().vectors == 1)
    }


    @Test func aPausedImageIndexesWithoutTheVectorModel() throws {
        let root = files.appendingPathComponent("media-policy-inline")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try FileManager.default.copyItem(at: ImageTests.pictures.appendingPathComponent("blank-300.png"),
                                         to: root.appendingPathComponent("blank.png"))
        let store = try store("media-policy-inline-index")
        try store.setMediaVectorPolicy(path: root.path, modalities: Set(MediaVectorKind.allCases), enabled: true)
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })

        #expect(try indexer.sync([root]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(embedder.imageCalls == 0)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.mediaVectorQueueCounts().pausedImages == 1)
        #expect(try tableCount(store, "vector_queue") == 0)
        #expect(try tableCount(store, "media_vector_missing") == 1)
        #expect(try store.counts().vectors == 0)
    }


    @Test func aMixedImageBatchEmbedsOnlyUnpausedFiles() throws {
        let root = files.appendingPathComponent("media-policy-mixed")
        let paused = root.appendingPathComponent("paused")
        let active = root.appendingPathComponent("active")
        try FileManager.default.createDirectory(at: paused, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: active, withIntermediateDirectories: true)
        let fixture = ImageTests.pictures.appendingPathComponent("blank-300.png")
        try FileManager.default.copyItem(at: fixture, to: paused.appendingPathComponent("paused.png"))
        try FileManager.default.copyItem(at: fixture, to: active.appendingPathComponent("active.png"))
        let store = try store("media-policy-mixed-index")
        try store.setMediaVectorPolicy(path: paused.path, modalities: Set(MediaVectorKind.allCases), enabled: true)
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })

        #expect(try indexer.sync([root]).added == 2)
        #expect(try indexer.run() == ["done": 2])
        #expect(embedder.imageCalls == 1)
        #expect(embedder.embeddedImagePaths.count == 1)
        #expect(try store.counts().vectors == 1)
        #expect(try store.mediaVectorQueueCounts().pausedImages == 1)
        #expect(try tableCount(store, "vector_queue") == 0)
    }

    @Test func pausedPDFPageImageVectorsStayRecoverable() throws {
        let root = files.appendingPathComponent("media-policy-pdf")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let pdf = root.appendingPathComponent("scan-like.pdf")
        try TextPDF.write([""], to: pdf)
        let store = try store("media-policy-pdf-index")
        try store.setMediaVectorPolicy(path: root.path, modalities: Set(MediaVectorKind.allCases), enabled: true)
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        indexer.defersVectors = true

        #expect(try indexer.sync([root]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.mediaVectorQueueCounts().pausedImages == 1)
        #expect(try tableCount(store, "vector_queue") == 0)
        #expect(try tableCount(store, "media_vector_missing") == 1)
        #expect(try indexer.finishQueuedVectors() == 0)
        #expect(embedder.imageCalls == 0)

        try store.setMediaVectorPolicy(path: root.path, modalities: Set(MediaVectorKind.allCases), enabled: false)
        #expect(try store.vectorQueueCount() == 1)
        #expect(try indexer.finishQueuedVectors() == 1)
        #expect(try store.counts().vectors == 1)
    }


    @Test func mediaHotspotsRollUpToBoundedRootRelativePrefixes() throws {
        let root = files.appendingPathComponent("media-hotspot-root")
        let first = root.appendingPathComponent("project/output/run1/img")
        let second = root.appendingPathComponent("project/output/run2/img")
        try FileManager.default.createDirectory(at: first, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: second, withIntermediateDirectories: true)
        let fixture = ImageTests.pictures.appendingPathComponent("blank-300.png")
        try FileManager.default.copyItem(at: fixture, to: first.appendingPathComponent("one.png"))
        try FileManager.default.copyItem(at: fixture, to: second.appendingPathComponent("two.png"))
        let store = try store("media-hotspots-index")
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { FakeEmbedder() })
        indexer.defersVectors = true

        #expect(try indexer.sync([root]).added == 2)
        #expect(try indexer.run() == ["done": 2])
        #expect(try store.vectorQueueCount() == 2)
        let unrooted = try store.mediaVectorWorkHotspots()
        #expect(unrooted.count == 2)
        let spots = try store.mediaVectorWorkHotspots(roots: [root.path])
        #expect(spots.count == 1)
        #expect(spots.first?.path == root.appendingPathComponent("project/output").path)
        #expect(spots.first?.activeImages == 2)
        #expect(IndexStore.mediaHotspotFolder(for: "/tmp/example/output/run", rootSpellings: ["/"]) == "/tmp/example")
    }

    @Test func nestedMediaHotspotsKeepPreciseCountsAndShowAncestry() throws {
        let root = files.appendingPathComponent("media-hotspot-nesting-root")
        let shallow = root.appendingPathComponent("project")
        let deep = root.appendingPathComponent("project/output/run/img")
        try FileManager.default.createDirectory(at: deep, withIntermediateDirectories: true)
        let fixture = ImageTests.pictures.appendingPathComponent("blank-300.png")
        try FileManager.default.copyItem(at: fixture, to: shallow.appendingPathComponent("shallow.png"))
        try FileManager.default.copyItem(at: fixture, to: deep.appendingPathComponent("deep.png"))
        let store = try store("media-hotspot-nesting-index")
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { FakeEmbedder() })
        indexer.defersVectors = true

        #expect(try indexer.sync([root]).added == 2)
        #expect(try indexer.run() == ["done": 2])
        let spots = try store.mediaVectorWorkHotspots(roots: [root.path])
        #expect(spots.count == 2)
        #expect(spots.first?.path == shallow.path)
        #expect(spots.first?.activeImages == 1)
        #expect(spots.first?.parent == nil)
        #expect(spots.last?.path == root.appendingPathComponent("project/output").path)
        #expect(spots.last?.activeImages == 1)
        #expect(spots.last?.parent == shallow.path)
        #expect(spots.last?.depth == 1)
    }

    @Test func movingAPendingImageIntoAPausedFolderPausesItsVectorJob() throws {
        let root = files.appendingPathComponent("media-policy-move-job")
        let active = root.appendingPathComponent("active")
        let paused = root.appendingPathComponent("paused")
        try FileManager.default.createDirectory(at: active, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: paused, withIntermediateDirectories: true)
        let original = active.appendingPathComponent("moving.png")
        try FileManager.default.copyItem(at: ImageTests.pictures.appendingPathComponent("blank-300.png"), to: original)
        let store = try store("media-policy-move-job-index")
        try store.setMediaVectorPolicy(path: paused.path, modalities: Set(MediaVectorKind.allCases), enabled: true)
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { FakeEmbedder() })
        indexer.defersVectors = true
        #expect(try indexer.sync([root]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(try store.vectorQueueCount() == 1)
        #expect(try store.mediaVectorWorkCounts(under: active.path).activeImages == 1)
        #expect(try store.mediaVectorWorkCounts(under: paused.path).activeImages == 0)

        let moved = paused.appendingPathComponent("moving.png")
        try FileManager.default.moveItem(at: original, to: moved)
        #expect(try indexer.sync([root]).moved == 1)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.mediaVectorQueueCounts().pausedImages == 1)
        #expect(try tableCount(store, "vector_queue") == 1)   // the pre-existing job is marked, not deleted
        #expect(try store.mediaVectorWorkCounts(under: paused.path).pausedImages == 1)

        try FileManager.default.moveItem(at: moved, to: original)
        #expect(try indexer.sync([root]).moved == 1)
        #expect(try store.vectorQueueCount() == 1)
        #expect(try store.mediaVectorQueueCounts().pausedImages == 0)
    }

    @Test func movingAMissingImageOutOfAPausedFolderRequeuesIt() throws {
        let root = files.appendingPathComponent("media-policy-move-missing")
        let active = root.appendingPathComponent("active")
        let paused = root.appendingPathComponent("paused")
        try FileManager.default.createDirectory(at: active, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: paused, withIntermediateDirectories: true)
        let original = paused.appendingPathComponent("moving.png")
        try FileManager.default.copyItem(at: ImageTests.pictures.appendingPathComponent("blank-300.png"), to: original)
        let store = try store("media-policy-move-missing-index")
        try store.setMediaVectorPolicy(path: paused.path, modalities: Set(MediaVectorKind.allCases), enabled: true)
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { FakeEmbedder() })
        indexer.defersVectors = true
        #expect(try indexer.sync([root]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(try tableCount(store, "vector_queue") == 0)
        #expect(try tableCount(store, "media_vector_missing") == 1)

        let moved = active.appendingPathComponent("moving.png")
        try FileManager.default.moveItem(at: original, to: moved)
        #expect(try indexer.sync([root]).moved == 1)
        #expect(try store.vectorQueueCount() == 1)
        #expect(try tableCount(store, "media_vector_missing") == 0)
    }

    @Test func mediaPolicyDoesNotPauseDocumentTextVectors() throws {
        let root = files.appendingPathComponent("media-policy-text")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let document = root.appendingPathComponent("notes.txt")
        try "The harbor notes mention quokkapolicy in plain prose.".write(to: document, atomically: false, encoding: .utf8)
        let store = try store("media-policy-text-index")
        try store.setMediaVectorPolicy(path: root.path, modalities: Set(MediaVectorKind.allCases), enabled: true)
        let embedder = FakeEmbedder()
        let indexer = try Indexer(store: store, options: IndexOptions(), makeEmbedder: { embedder })
        indexer.defersVectors = true

        #expect(try indexer.sync([root]).added == 1)
        #expect(try indexer.run() == ["done": 1])
        #expect(try store.vectorQueueCount() == 1)
        #expect(try indexer.finishQueuedVectors() == 1)
        #expect(embedder.texts == 1)
        #expect(try found(store, "quokkapolicy") == [FolderSelection.realPath(document.path)])
    }

    @Test func mediaPolicyModalitiesMarkAudioAndVideoQueueRows() throws {
        let store = try store("media-policy-media-index")
        let audio = try store.insert(Candidate(path: "/paused-media/song.mp3", kind: .audio,
                                               size: 10, mtime: 1, inode: 1, device: 1))
        let video = try store.insert(Candidate(path: "/paused-media/movie.mp4", kind: .video,
                                               size: 10, mtime: 1, inode: 2, device: 1))
        let audioSegment = try store.addSegment(file: audio, kind: .audio, modality: .none)
        let videoSegment = try store.addSegment(file: video, kind: .frame, modality: .none)
        try store.queueVector(segment: audioSegment, file: audio, modality: .none, prompt: "",
                              immediate: false, input: .media)
        try store.queueVector(segment: videoSegment, file: video, modality: .none, prompt: "",
                              immediate: false, input: .media)
        #expect(try store.vectorQueueCount() == 2)

        try store.setMediaVectorPolicy(path: "/paused-media", modalities: Set(MediaVectorKind.allCases), enabled: true)
        #expect(try store.vectorQueueCount() == 0)
        #expect(try store.mediaVectorQueueCounts().pausedMedia == 2)
        #expect(try store.mediaVectorQueueCounts().pausedAudio == 1)
        #expect(try store.mediaVectorQueueCounts().pausedVideo == 1)
        let hotspots = try store.mediaVectorWorkHotspots()
        #expect(hotspots.count == 1)
        #expect(hotspots.first?.pausedAudio == 1)
        #expect(hotspots.first?.pausedVideo == 1)
        #expect(try store.vectorJobs(limit: 10).isEmpty)

        try store.setMediaVectorPolicy(path: "/paused-media", modalities: [.image], enabled: true)
        #expect(try store.vectorQueueCount() == 2)
        #expect(try store.mediaVectorQueueCounts().pausedMedia == 0)

        try store.setMediaVectorPolicy(path: "/paused-media", modalities: Set(MediaVectorKind.allCases), enabled: true)
        try store.setMediaVectorPolicy(path: "/paused-media", modalities: Set(MediaVectorKind.allCases), enabled: false)
        #expect(try store.vectorQueueCount() == 2)
    }

    @Test func anInflightMediaVectorDoesNotWriteAfterItsPolicyIsPaused() throws {
        let store = try store("media-policy-inflight-index")
        let file = try store.insert(Candidate(path: "/paused-inflight/picture.png", kind: .image,
                                              size: 10, mtime: 1, inode: 1, device: 1))
        let segment = try store.addSegment(file: file, kind: .image, modality: .image)
        let token = try store.queueVector(segment: segment, file: file, modality: .image, prompt: "",
                                          immediate: false, input: .image)
        let vector = FakeEmbedder.vector(for: "inflight image")

        try store.setMediaVectorPolicy(path: "/paused-inflight", modalities: Set(MediaVectorKind.allCases), enabled: true)
        try store.applyVector(segment: segment, token: token, vector: vector, modality: .image)
        var hasVector = false
        try store.db.query("SELECT vec IS NOT NULL FROM segments WHERE id = ?", [.int(segment)]) {
            hasVector = $0.int(0) != 0
        }
        #expect(!hasVector)
        var queued = 0
        try store.db.query("SELECT COUNT(*) FROM vector_queue WHERE segment = ?", [.int(segment)]) {
            queued = Int($0.int(0))
        }
        #expect(queued == 1)

        try store.setMediaVectorPolicy(path: "/paused-inflight", modalities: Set(MediaVectorKind.allCases), enabled: false)
        try store.applyVector(segment: segment, token: token, vector: vector, modality: .image)
        try store.db.query("SELECT vec IS NOT NULL FROM segments WHERE id = ?", [.int(segment)]) {
            hasVector = $0.int(0) != 0
        }
        #expect(hasVector)
        #expect(try store.vectorQueueCount() == 0)
    }

    @Test func schemaTwelveTextJobsKeepTheirMeaning() throws {
        let directory = folder.appendingPathComponent("migration-twelve-index")
        var store: IndexStore? = try IndexStore(directory: directory)
        let file = try store!.insert(Candidate(path: "/notes.txt", kind: .doc, size: 10, mtime: 1, inode: 1, device: 1))
        let segment = try store!.addSegment(file: file, kind: .chunk, modality: .text, loc: 1, text: "harbor notes")
        try store!.db.execute("""
            DROP TABLE vector_queue;
            CREATE TABLE vector_queue(
                segment INTEGER PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
                file INTEGER NOT NULL,
                modality TEXT NOT NULL,
                prompt TEXT NOT NULL,
                token TEXT NOT NULL,
                immediate INTEGER NOT NULL,
                queued_at REAL NOT NULL
            );
            CREATE INDEX vector_queue_file ON vector_queue(file);
            INSERT INTO vector_queue(segment, file, modality, prompt, token, immediate, queued_at)
            VALUES(\(segment), \(file), 'text', 'harbor notes', 'old-token', 0, 1);
            PRAGMA user_version = 12;
            """)
        store = nil

        let migrated = try IndexStore(directory: directory)
        let job = try #require(migrated.vectorJobs(limit: 1).first)
        #expect(job.input == .text)
        #expect(job.prompt == "harbor notes")
        var version: Int64 = 0
        try migrated.db.query("PRAGMA user_version") { version = $0.int(0) }
        #expect(version == IndexStore.schemaVersion)
    }


    @Test func schemaNineteenMediaJobsStayActiveAfterMigration() throws {
        let directory = folder.appendingPathComponent("migration-nineteen-index")
        var store: IndexStore? = try IndexStore(directory: directory)
        let file = try store!.insert(Candidate(path: "/scan.png", kind: .image, size: 10, mtime: 1, inode: 1, device: 1))
        let segment = try store!.addSegment(file: file, kind: .image, modality: .image)
        try store!.db.execute("""
            DROP TABLE vector_queue;
            CREATE TABLE vector_queue(
                segment INTEGER PRIMARY KEY REFERENCES segments(id) ON DELETE CASCADE,
                file INTEGER NOT NULL,
                modality TEXT NOT NULL,
                prompt TEXT NOT NULL,
                token TEXT NOT NULL,
                input TEXT NOT NULL DEFAULT 'text',
                priority INTEGER NOT NULL DEFAULT 0,
                immediate INTEGER NOT NULL,
                queued_at REAL NOT NULL
            );
            CREATE INDEX vector_queue_file ON vector_queue(file);
            INSERT INTO vector_queue(segment, file, modality, prompt, token, input, priority, immediate, queued_at)
            VALUES(\(segment), \(file), 'image', '', 'old-token', 'image', 1, 0, 1);
            PRAGMA user_version = 19;
            """)
        store = nil

        let migrated = try IndexStore(directory: directory)
        let job = try #require(migrated.vectorJobs(limit: 1).first)
        #expect(job.input == .image)
        #expect(job.fileKind == .image)
        #expect(try migrated.mediaVectorQueueCounts().activeImages == 1)
        var version: Int64 = 0
        try migrated.db.query("PRAGMA user_version") { version = $0.int(0) }
        #expect(version == IndexStore.schemaVersion)
    }

    @Test func schemaElevenGainsTheVectorQueueWithoutReindexing() throws {
        let directory = folder.appendingPathComponent("migration-index")
        var store: IndexStore? = try IndexStore(directory: directory)
        let file = try store!.insert(Candidate(path: "/notes.txt", kind: .doc, size: 10, mtime: 1, inode: 1, device: 1))
        try store!.finish(file, state: "done")
        try store!.db.execute("DROP TABLE vector_queue; PRAGMA user_version = 11")
        store = nil

        let migrated = try IndexStore(directory: directory)
        var version: Int64 = 0
        try migrated.db.query("PRAGMA user_version") { version = $0.int(0) }
        #expect(version == IndexStore.schemaVersion)
        #expect(try migrated.vectorQueueCount() == 0)
        var state: String?
        try migrated.db.query("SELECT state FROM files WHERE id = ?", [.int(file)]) { state = $0.text(0) }
        #expect(state == "done")
    }
}
