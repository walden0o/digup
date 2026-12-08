import Foundation
import Testing
@testable import DigUpKit

@Suite struct VectorCacheTests {
    private func unit(_ dimension: Int) -> [Float] {
        var vector = [Float](repeating: 0, count: Vectors.dimension)
        vector[dimension] = 1
        return vector
    }

    private func makeStore(in folder: URL) throws -> IndexStore {
        try IndexStore(directory: folder)
    }

    private func file(_ store: IndexStore, _ path: String, _ inode: UInt64, kind: FileKind = .doc) throws -> Int64 {
        try store.insert(Candidate(path: path, kind: kind, size: 1, mtime: 1, inode: inode, device: 1))
    }

    @Test func vectorGenerationFollowsVectorChanges() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorGeneration-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let file = try file(store, "/d/a.txt", 1)
        #expect(try store.vectorGeneration() == 0)

        let vectorSegment = try store.addSegment(file: file, kind: .chunk, modality: .text, vector: unit(0))
        #expect(try store.vectorGeneration() == 1)
        let textOnly = try store.addSegment(file: file, kind: .chunk, modality: .none, text: "words")
        #expect(try store.vectorGeneration() == 1)

        try store.db.run("UPDATE segments SET vec = NULL, modality = 'none' WHERE id = ?", [.int(vectorSegment)])
        #expect(try store.vectorGeneration() == 2)
        try store.db.run("DELETE FROM segments WHERE id = ?", [.int(textOnly)])
        #expect(try store.vectorGeneration() == 2)
        try store.db.run("DELETE FROM segments WHERE id = ?", [.int(vectorSegment)])
        #expect(try store.vectorGeneration() == 2)   // already vectorless: no vector fact changed

        // Page metadata only invalidates vector facts when the file still has vectors. Two-phase indexing writes
        // page counts before embedding, so treating that as a vector change would invalidate an empty store needlessly.
        try store.finish(file, state: "done", info: ["pages": "100"])
        #expect(try store.vectorGeneration() == 2)
        _ = try store.addSegment(file: file, kind: .chunk, modality: .text, vector: unit(2))
        #expect(try store.vectorGeneration() == 3)
        try store.finish(file, state: "done", info: ["pages": "101"])
        #expect(try store.vectorGeneration() == 4)
        try store.finish(file, state: "done", info: ["pages": "101", "read_to": "30"])
        #expect(try store.vectorGeneration() == 4)
    }

    @Test func persistentVectorCacheReloadsTheSameRows() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorCache-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let firstFile = try file(store, "/d/first.txt", 1)
        let secondFile = try file(store, "/d/second.txt", 2)
        try store.addSegment(file: firstFile, kind: .chunk, modality: .text, vector: unit(0))
        try store.addSegment(file: secondFile, kind: .chunk, modality: .text, vector: unit(1))

        let first = try Searcher(store: store)
        #expect(first.vectorCount == 2)
        let names = try FileManager.default.contentsOfDirectory(atPath: folder.path)
        #expect(names.contains { $0.hasPrefix("index.vstore-") && $0.hasSuffix(".meta") })
        #expect(names.contains { $0.hasPrefix("index.vstore-") && $0.hasSuffix(".f16") })

        let second = try Searcher(store: store)
        #expect(second.vectorCount == 2)
        #expect(second.rowSegment == first.rowSegment)
        #expect(second.rowFile == first.rowFile)
        #expect(second.rowModality == first.rowModality)
        let hits = try second.search(" ", queryVector: unit(0), zGate: 0)
        let hit = try #require(hits.first { $0.path == "/d/first.txt" })
        #expect(abs((hit.cosine ?? 0) - 1) < 0.002)
    }

    @Test func aPendingVectorQueueDoesNotBlockTheAppendOnlyStore() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorCachePending-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let file = try file(store, "/d/a.txt", 1)
        try store.addSegment(file: file, kind: .chunk, modality: .text, vector: unit(0))
        let waiting = try store.addSegment(file: file, kind: .chunk, modality: .none, text: "queued words")
        try store.queueVector(segment: waiting, file: file, modality: .text, prompt: "queued words", immediate: false)

        let searcher = try Searcher(store: store)
        #expect(searcher.vectorCount == 1)
        let names = try FileManager.default.contentsOfDirectory(atPath: folder.path)
        #expect(names.contains { $0.hasPrefix("index.vstore-") && $0.hasSuffix(".meta") })
    }

    @Test func aTruncatedCacheIsRepairedFromSQLite() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorCacheRepair-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let file = try file(store, "/d/a.txt", 1)
        try store.addSegment(file: file, kind: .chunk, modality: .text, vector: unit(0))
        _ = try Searcher(store: store)
        let matrix = try #require(try FileManager.default.contentsOfDirectory(atPath: folder.path)
            .first { $0.hasPrefix("index.vstore-") && $0.hasSuffix(".f16") })
        let matrixURL = folder.appendingPathComponent(matrix)
        try FileHandle(forWritingTo: matrixURL).truncate(atOffset: 10)

        let repaired = try Searcher(store: store)
        #expect(repaired.vectorCount == 1)
        #expect(try store.meta("vector_store_epoch") == "1")
        let repairedMatrix = try #require(try FileManager.default.contentsOfDirectory(atPath: folder.path)
            .first { $0.hasPrefix("index.vstore-") && $0.contains("-e1.") && $0.hasSuffix(".f16") })
        let size = try #require(try FileManager.default.attributesOfItem(
            atPath: folder.appendingPathComponent(repairedMatrix).path)[.size] as? Int64)
        #expect(size == Int64(Vectors.dimension * MemoryLayout<Float16>.stride))
    }

    @Test func aVectorAdditionAppendsToTheVectorStore() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorCacheChange-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let firstFile = try file(store, "/d/first.txt", 1)
        try store.addSegment(file: firstFile, kind: .chunk, modality: .text, vector: unit(0))
        _ = try Searcher(store: store)   // loads the appended generation-1 row

        let secondFile = try file(store, "/d/second.txt", 2)
        try store.addSegment(file: secondFile, kind: .chunk, modality: .text, vector: unit(1))
        #expect(try store.vectorGeneration() == 2)
        let searcher = try Searcher(store: store)
        #expect(searcher.vectorCount == 2)
        let matrix = try #require(try FileManager.default.contentsOfDirectory(atPath: folder.path)
            .first { $0.hasPrefix("index.vstore-") && $0.hasSuffix(".f16") })
        let size = try #require(try FileManager.default.attributesOfItem(
            atPath: folder.appendingPathComponent(matrix).path)[.size] as? Int64)
        #expect(size == Int64(2 * Vectors.dimension * MemoryLayout<Float16>.stride))
    }

    @Test func aVectorDeletionCompactsTheVectorStoreOnReload() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorStoreDelete-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let firstFile = try file(store, "/d/first.txt", 1)
        let secondFile = try file(store, "/d/second.txt", 2)
        let doomed = try store.addSegment(file: firstFile, kind: .chunk, modality: .text, vector: unit(0))
        try store.addSegment(file: secondFile, kind: .chunk, modality: .text, vector: unit(1))
        #expect(try store.vectorGeneration() == 2)
        #expect(VectorFileStore.load(from: store, generation: 2) != nil)

        try store.db.run("DELETE FROM segments WHERE id = ?", [.int(doomed)])
        #expect(try store.vectorGeneration() == 3)
        #expect(VectorFileStore.load(from: store, generation: 3) == nil)
        let searcher = try Searcher(store: store)
        #expect(searcher.vectorCount == 1)
        #expect(searcher.rowSegment == [doomed + 1])
        #expect(VectorFileStore.load(from: store, generation: 3) != nil)
        #expect(try store.meta("vector_store_epoch") == "1")
    }

    @Test func aRolledBackVectorIsOverwrittenByItsReplacement() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorRollback-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let firstFile = try file(store, "/d/first.txt", 1)
        let secondFile = try file(store, "/d/second.txt", 2)

        try store.db.transaction {
            try store.addSegment(file: firstFile, kind: .chunk, modality: .text, vector: unit(0))
            do {
                try store.db.transaction {
                    try store.addSegment(file: secondFile, kind: .chunk, modality: .text, vector: unit(1))
                    throw Database.Failure(message: "roll back the second vector")
                }
            } catch {}
            try store.addSegment(file: secondFile, kind: .chunk, modality: .text, vector: unit(2))
        }
        #expect(try store.vectorGeneration() == 2)
        #expect(VectorFileStore.load(from: store, generation: 2) != nil)
        let searcher = try Searcher(store: store)
        #expect(searcher.vectorCount == 2)
        let hits = try searcher.search(" ", queryVector: unit(2), zGate: 0)
        let hit = try #require(hits.first { $0.path == "/d/second.txt" })
        #expect(abs((hit.cosine ?? 0) - 1) < 0.002)
    }

    @Test func appendedLongPDFPagesKeepTheirCalibrationScope() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorScale-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let file = try file(store, "/d/book.pdf", 1, kind: .pdf)
        try store.finish(file, state: "partial", info: ["pages": "100"])
        try store.addSegment(file: file, kind: .page, modality: .text, loc: 1, vector: unit(0))
        try store.addSegment(file: file, kind: .page, modality: .text, loc: 31, vector: unit(1))

        let contents = try #require(VectorFileStore.load(from: store, generation: 2))
        #expect(contents.rowSetsScale == [true, false])
    }

    @Test func vectorStoreBatchesAcrossFlushBoundaries() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorBatch-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let file = try file(store, "/d/many.txt", 1)
        for index in 0..<70 {
            try store.addSegment(file: file, kind: .chunk, modality: .text, loc: Double(index), vector: unit(index % 3))
        }
        #expect(try store.vectorGeneration() == 70)
        let contents = try #require(VectorFileStore.load(from: store, generation: 70))
        #expect(contents.rowSegment.count == 70)
        #expect(contents.rowModality.allSatisfy { $0 == .text })
    }

    @Test func replayingAnAppliedVectorDoesNotDuplicateItsStoreRow() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorReplay-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let file = try file(store, "/d/a.txt", 1)
        let segment = try store.addSegment(file: file, kind: .chunk, modality: .none, text: "words")
        try store.queueVector(segment: segment, file: file, modality: .text, prompt: "words", immediate: false)
        let token = try #require(store.vectorJobs(limit: 1).first?.token)
        try store.applyVector(segment: segment, token: token, vector: unit(0), modality: .text)
        try store.queueVector(segment: segment, file: file, modality: .text, prompt: "words", immediate: false)
        try store.applyVector(segment: segment, token: token, vector: unit(0), modality: .text)

        #expect(try store.vectorGeneration() == 1)
        let contents = try #require(VectorFileStore.load(from: store, generation: 1))
        #expect(contents.rowSegment == [segment])
    }

    @Test func aRolledBackFlushIsOverwrittenByTheNextTransaction() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorOuterRollback-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let file = try file(store, "/d/a.txt", 1)
        try? store.db.transaction {
            for index in 0..<70 {
                try store.addSegment(file: file, kind: .chunk, modality: .text, loc: Double(index), vector: unit(index % 3))
            }
            throw Database.Failure(message: "roll back the batch")
        }
        #expect(try store.vectorGeneration() == 0)

        try store.addSegment(file: file, kind: .chunk, modality: .text, vector: unit(2))
        #expect(try store.vectorGeneration() == 1)
        let contents = try #require(VectorFileStore.load(from: store, generation: 1))
        #expect(contents.rowSegment.count == 1)
        let searcher = try Searcher(store: store)
        let hits = try searcher.search(" ", queryVector: unit(2), zGate: 0)
        #expect(abs((hits.first?.cosine ?? 0) - 1) < 0.002)
    }

    @Test func vectorStoreWritesTheExpectedSQ8Row() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorSQ8-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let file = try file(store, "/d/a.txt", 1)
        var vector = [Float](repeating: 0, count: Vectors.dimension)
        for index in vector.indices { vector[index] = Float(sin(Double(index) * 0.173) * 0.02) }
        try store.addSegment(file: file, kind: .chunk, modality: .text, vector: vector)

        let contents = try #require(VectorFileStore.load(from: store, generation: 1))
        let quantized = try #require(contents.quantized)
        vector = vector.map { Float(Float16($0)) }   // the persistent input is the float16 row, not the original float32
        let peak = vector.map { abs($0) }.max() ?? 0
        let scale = peak / 127
        for index in vector.indices {
            let expected = Int8(max(-127, min(127, (vector[index] / scale).rounded())))
            #expect(quantized.raw.load(fromByteOffset: index, as: Int8.self) == expected)
        }
        var bits: UInt32 = 0
        for byte in 0..<4 {
            bits |= UInt32(quantized.raw.load(fromByteOffset: Vectors.dimension + byte, as: UInt8.self)) << UInt32(byte * 8)
        }
        #expect(Float(bitPattern: bits) == scale)
    }

    @Test func aTruncatedSQ8FileFallsBackAndIsRebuilt() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorSQ8Repair-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let file = try file(store, "/d/a.txt", 1)
        try store.addSegment(file: file, kind: .chunk, modality: .text, vector: unit(0))
        _ = try Searcher(store: store)
        let quantizedName = try #require(try FileManager.default.contentsOfDirectory(atPath: folder.path)
            .first { $0.hasPrefix("index.vstore-") && $0.hasSuffix(".i8") })
        try FileHandle(forWritingTo: folder.appendingPathComponent(quantizedName)).truncate(atOffset: 10)

        let generation = try store.vectorGeneration()
        let fallback = try #require(VectorFileStore.load(from: store, generation: generation))
        #expect(fallback.quantized == nil)
        #expect(fallback.rowSegment.count == 1)
        let repaired = try Searcher(store: store)
        #expect(repaired.vectorCount == 1)
        #expect(try store.meta("vector_store_epoch") == "1")
        #expect(try FileManager.default.contentsOfDirectory(atPath: folder.path).contains {
            $0.hasPrefix("index.vstore-") && $0.contains("-e1.") && $0.hasSuffix(".i8")
        })
    }

    @Test func anSQ8LessEpochStillAppendsExactRows() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorSQ8Missing-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let file = try file(store, "/d/a.txt", 1)
        try store.addSegment(file: file, kind: .chunk, modality: .text, vector: unit(0))
        _ = try Searcher(store: store)
        let quantizedName = try #require(try FileManager.default.contentsOfDirectory(atPath: folder.path)
            .first { $0.hasPrefix("index.vstore-") && $0.hasSuffix(".i8") })
        store.vectorStoreAppender = nil
        try FileManager.default.removeItem(at: folder.appendingPathComponent(quantizedName))

        try store.addSegment(file: file, kind: .chunk, modality: .text, vector: unit(1))
        let generation = try store.vectorGeneration()
        #expect(generation == 2)
        let exact = try #require(VectorFileStore.load(from: store, generation: generation))
        #expect(exact.rowSegment.count == 2)
        #expect(exact.quantized == nil)
    }

    @Test func aRolledBackSQ8RowIsOverwrittenByItsReplacement() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorSQ8Rollback-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let firstFile = try file(store, "/d/first.txt", 1)
        let secondFile = try file(store, "/d/second.txt", 2)
        try store.db.transaction {
            try store.addSegment(file: firstFile, kind: .chunk, modality: .text, vector: unit(0))
            do {
                try store.db.transaction {
                    try store.addSegment(file: secondFile, kind: .chunk, modality: .text, vector: unit(1))
                    throw Database.Failure(message: "roll back the second vector")
                }
            } catch {}
            try store.addSegment(file: secondFile, kind: .chunk, modality: .text, vector: unit(2))
        }

        let contents = try #require(VectorFileStore.load(from: store, generation: 2))
        let quantized = try #require(contents.quantized)
        let secondRow = quantized.raw + Vectors.quantizedRowBytes
        #expect(secondRow.load(fromByteOffset: 1, as: Int8.self) == 0)
        #expect(secondRow.load(fromByteOffset: 2, as: Int8.self) == 127)
    }

    @Test func aVersionTwoCacheIsConvertedAndRemoved() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorV2Bridge-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let file = try file(store, "/d/a.txt", 1)
        let segment = try store.addSegment(file: file, kind: .chunk, modality: .text, vector: unit(0))
        VectorFileStore.removeAll(for: store.file)
        try store.db.run("DELETE FROM meta WHERE key IN ('vector_store_format', 'vector_store_epoch')")

        let matrix = try #require(VectorStorage(rows: 1))
        Vectors.half(unit(0)).withUnsafeBytes { bytes in
            UnsafeMutableRawPointer(matrix.halves).copyMemory(from: bytes.baseAddress!, byteCount: bytes.count)
        }
        try VectorCache.write(to: store, generation: 1, matrix: matrix, rowSegment: [segment], rowFile: [file],
                              rowModality: [.text], rowSetsScale: [true])

        let searcher = try Searcher(store: store)
        #expect(searcher.vectorCount == 1)
        #expect(VectorFileStore.load(from: store, generation: 1) != nil)
        let names = try FileManager.default.contentsOfDirectory(atPath: folder.path)
        #expect(!names.contains { $0.hasPrefix("index.vectors-") && $0.contains(".v2.") })
    }

    @Test func cacheCleanupKeepsLookalikeFilesAndDirectories() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorCacheNames-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        var store: IndexStore? = try makeStore(in: folder)
        let report = folder.appendingPathComponent("index.vectors-notes.meta")
        try "user report".write(to: report, atomically: false, encoding: .utf8)
        let directory = folder.appendingPathComponent("index.vectors-0123456789abcdef0123456789abcdef-g9.v2.meta")
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: false)
        store = nil

        _ = try makeStore(in: folder)   // opening cleans obsolete cache files
        #expect(FileManager.default.fileExists(atPath: report.path))
        var isDirectory: ObjCBool = false
        #expect(FileManager.default.fileExists(atPath: directory.path, isDirectory: &isDirectory) && isDirectory.boolValue)
    }

    @Test func removingAnIndexesVectorCacheKeepsLookalikeFiles() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorCacheRemove-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let file = try file(store, "/d/a.txt", 1)
        try store.addSegment(file: file, kind: .chunk, modality: .text, vector: unit(0))
        _ = try Searcher(store: store)
        let report = folder.appendingPathComponent("index.vectors-notes.meta")
        try "user report".write(to: report, atomically: false, encoding: .utf8)

        IndexStore.removeVectorCache(for: store.file)
        let names = try FileManager.default.contentsOfDirectory(atPath: folder.path)
        #expect(!names.contains {
            ($0.hasPrefix("index.vectors-") || $0.hasPrefix("index.vstore-"))
                && ($0.hasSuffix(".meta") || $0.hasSuffix(".f16")) && $0 != report.lastPathComponent
        })
        #expect(FileManager.default.fileExists(atPath: report.path))
    }

    @Test func schemaThirteenGainsVectorGenerationTriggers() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorMigration-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        var store: IndexStore? = try makeStore(in: folder)
        try store?.db.execute("""
            DROP TRIGGER vector_generation_insert;
            DROP TRIGGER vector_generation_update;
            DROP TRIGGER vector_generation_delete;
            DROP TRIGGER vector_generation_file_info;
            DELETE FROM meta WHERE key IN ('vector_generation', 'vector_cache_id');
            PRAGMA user_version = 13;
            """)
        store = nil   // close before reopening

        let migrated = try makeStore(in: folder)
        var version: Int64 = 0
        try migrated.db.query("PRAGMA user_version") { version = $0.int(0) }
        #expect(version == IndexStore.schemaVersion)
        let file = try file(migrated, "/d/a.txt", 1)
        try migrated.addSegment(file: file, kind: .chunk, modality: .text, vector: unit(0))
        #expect(try migrated.vectorGeneration() == 1)
    }
}
