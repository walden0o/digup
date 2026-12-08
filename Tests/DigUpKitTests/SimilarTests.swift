import Foundation
import Testing
@testable import DigUpKit

@Suite struct SimilarTests {
    private func unit(_ dimension: Int) -> [Float] {
        var vector = [Float](repeating: 0, count: Vectors.dimension)
        vector[dimension] = 1
        return vector
    }

    private func mixture(_ parts: [(Int, Float)]) -> [Float] {
        var vector = [Float](repeating: 0, count: Vectors.dimension)
        for (dimension, weight) in parts { vector[dimension] = weight }
        let norm = vector.reduce(0) { $0 + $1 * $1 }.squareRoot()
        return vector.map { $0 / norm }
    }

    @Test func documentCentroidsKeepDistinctTopicsInsteadOfAveragingThemAway() {
        var flat: [Float] = []
        for _ in 0..<10 {
            for dimension in 0..<4 { flat.append(contentsOf: unit(dimension)) }
        }
        let centroids = Searcher.documentCentroids(flat, vectorCount: 40)
        #expect(centroids.count == 4 * Vectors.dimension)
        var peaks = Set<Int>()
        for cluster in 0..<4 {
            let row = Array(centroids[(cluster * Vectors.dimension)..<((cluster + 1) * Vectors.dimension)])
            let peak = row.indices.max { row[$0] < row[$1] } ?? 0
            peaks.insert(peak)
            #expect(row[peak] > 0.95)
        }
        #expect(peaks.count == 4)
    }

    @Test func similarUsesRepresentativeCentroidsAcrossALongDocument() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpSimilarTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try IndexStore(directory: folder)
        func file(_ path: String, _ inode: UInt64) throws -> Int64 {
            try store.insert(Candidate(path: path, kind: .doc, size: 1, mtime: 1, inode: inode, device: 1))
        }
        let source = try file("/d/source.txt", 1)
        // Twelve pages in four recurring topics: long enough to need representative centroids, while every topic
        // should still survive as its own cluster.
        for page in 0..<12 {
            try store.addSegment(file: source, kind: .chunk, modality: .text, loc: Double(page + 1),
                                 vector: unit(page % 4))
        }
        let firstGroup = try file("/d/first-group.txt", 2)
        let firstVector = mixture([(2, 0.95), (20, 0.05)])
        try store.addSegment(file: firstGroup, kind: .chunk, modality: .text, vector: firstVector)
        let secondGroup = try file("/d/second-group.txt", 3)
        let secondVector = mixture([(3, 0.96), (20, 0.04)])
        try store.addSegment(file: secondGroup, kind: .chunk, modality: .text, vector: secondVector)
        let decoy = try file("/d/decoy.txt", 4)
        try store.addSegment(file: decoy, kind: .chunk, modality: .text, vector: mixture([(0, 0.10), (20, 0.90)]))

        let searcher = try Searcher(store: store)
        let hits = try searcher.similar(toFile: source, zGate: 0)
        let first = try #require(hits.first { $0.path == "/d/first-group.txt" })
        let second = try #require(hits.first { $0.path == "/d/second-group.txt" })
        #expect(abs((first.cosine ?? 0) - Double(firstVector[2])) < 0.01)
        #expect(abs((second.cosine ?? 0) - Double(secondVector[3])) < 0.01)
        #expect((first.cosine ?? 0) > (hits.first { $0.path == "/d/decoy.txt" }?.cosine ?? -1))
    }

    @Test func similarMergesAFilesBestWhenItsVectorRowsAreNotContiguous() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpSimilarMergeTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try IndexStore(directory: folder)
        func file(_ path: String, _ inode: UInt64) throws -> Int64 {
            try store.insert(Candidate(path: path, kind: .doc, size: 1, mtime: 1, inode: inode, device: 1))
        }
        let source = try file("/d/source.txt", 1)
        try store.addSegment(file: source, kind: .chunk, modality: .text, vector: unit(0))
        let target = try file("/d/target.txt", 2)
        try store.addSegment(file: target, kind: .chunk, modality: .text, vector: mixture([(0, 0.2), (1, 0.8)]))
        let middle = try file("/d/middle.txt", 3)
        try store.addSegment(file: middle, kind: .chunk, modality: .text, vector: unit(2))
        // The strongest target row is behind another file's row: the reduction must merge it with the earlier weak row.
        try store.addSegment(file: target, kind: .chunk, modality: .text, vector: unit(0))

        let searcher = try Searcher(store: store)
        let hit = try #require(searcher.similar(toFile: source, zGate: 0).first { $0.path == "/d/target.txt" })
        #expect(abs((hit.cosine ?? 0) - 1) < 0.002)   // float16 rounding only
    }

    @Test func searchMergesAFilesBestWhenItsVectorRowsAreNotContiguous() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpVectorMergeTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try IndexStore(directory: folder)
        func file(_ path: String, _ inode: UInt64) throws -> Int64 {
            try store.insert(Candidate(path: path, kind: .doc, size: 1, mtime: 1, inode: inode, device: 1))
        }
        let first = try file("/d/first.txt", 1)
        try store.addSegment(file: first, kind: .chunk, modality: .text, vector: mixture([(0, 0.8), (2, 0.2)]))
        let middle = try file("/d/middle.txt", 2)
        try store.addSegment(file: middle, kind: .chunk, modality: .text, vector: unit(1))
        // A later row of the first file, after another file's row: the best-per-file reduction must merge with the
        // earlier row rather than overwrite it. Rows are usually contiguous, but later long-file steps need not be.
        try store.addSegment(file: first, kind: .chunk, modality: .text, vector: unit(0))

        let searcher = try Searcher(store: store)
        let hits = try searcher.search(" ", queryVector: unit(0), zGate: 0)
        let hit = try #require(hits.first { $0.path == "/d/first.txt" })
        #expect(abs((hit.cosine ?? 0) - 1) < 0.002)   // float16 rounding only
    }

}
