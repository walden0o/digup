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

    private func file(_ store: IndexStore, _ path: String, _ inode: UInt64) throws -> Int64 {
        try store.insert(Candidate(path: path, kind: .doc, size: 1, mtime: 1, inode: inode, device: 1))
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

        // The cache also stores whether a long PDF page takes part in calibration, which depends on its page count.
        try store.finish(file, state: "done", info: ["pages": "100"])
        #expect(try store.vectorGeneration() == 3)
        try store.finish(file, state: "done", info: ["pages": "100", "read_to": "30"])
        #expect(try store.vectorGeneration() == 3)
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
        #expect(names.contains { $0.contains("-g2") && $0.hasPrefix("index.vectors-") && $0.hasSuffix(".meta") })
        #expect(names.contains { $0.contains("-g2") && $0.hasPrefix("index.vectors-") && $0.hasSuffix(".f16") })

        let second = try Searcher(store: store)
        #expect(second.vectorCount == 2)
        #expect(second.rowSegment == first.rowSegment)
        #expect(second.rowFile == first.rowFile)
        #expect(second.rowModality == first.rowModality)
        let hits = try second.search(" ", queryVector: unit(0), zGate: 0)
        let hit = try #require(hits.first { $0.path == "/d/first.txt" })
        #expect(abs((hit.cosine ?? 0) - 1) < 0.002)
    }

    @Test func aPendingVectorQueueDoesNotWriteASoonObsoleteCache() throws {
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
        #expect(!names.contains { $0.hasPrefix("index.vectors-") && $0.hasSuffix(".meta") })
    }

    @Test func aTruncatedCacheIsRepairedFromSQLite() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorCacheRepair-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let file = try file(store, "/d/a.txt", 1)
        try store.addSegment(file: file, kind: .chunk, modality: .text, vector: unit(0))
        _ = try Searcher(store: store)
        let matrix = try #require(try FileManager.default.contentsOfDirectory(atPath: folder.path)
            .first { $0.hasPrefix("index.vectors-") && $0.hasSuffix(".f16") })
        let matrixURL = folder.appendingPathComponent(matrix)
        try FileHandle(forWritingTo: matrixURL).truncate(atOffset: 10)

        let repaired = try Searcher(store: store)
        #expect(repaired.vectorCount == 1)
        let size = try #require(try FileManager.default.attributesOfItem(atPath: matrixURL.path)[.size] as? Int64)
        #expect(size == Int64(Vectors.dimension * MemoryLayout<Float16>.stride))
    }

    @Test func aVectorChangeInvalidatesThePersistentCache() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorCacheChange-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try makeStore(in: folder)
        let firstFile = try file(store, "/d/first.txt", 1)
        try store.addSegment(file: firstFile, kind: .chunk, modality: .text, vector: unit(0))
        _ = try Searcher(store: store)   // writes generation 1

        let secondFile = try file(store, "/d/second.txt", 2)
        try store.addSegment(file: secondFile, kind: .chunk, modality: .text, vector: unit(1))
        #expect(try store.vectorGeneration() == 2)
        let searcher = try Searcher(store: store)
        #expect(searcher.vectorCount == 2)
        let names = try FileManager.default.contentsOfDirectory(atPath: folder.path)
        #expect(names.contains { $0.contains("-g2") && $0.hasPrefix("index.vectors-") && $0.hasSuffix(".meta") })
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
        #expect(!names.contains { $0.hasPrefix("index.vectors-") && ($0.hasSuffix(".meta") || $0.hasSuffix(".f16")) && $0 != report.lastPathComponent })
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
