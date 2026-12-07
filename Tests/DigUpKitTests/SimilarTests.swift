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

    @Test func similarKeepsTheBestVectorAcrossBatchedSourceGroups() throws {
        let folder = FileManager.default.temporaryDirectory.appendingPathComponent("DigUpSimilarTests-\(UUID().uuidString)")
        defer { try? FileManager.default.removeItem(at: folder) }
        let store = try IndexStore(directory: folder)
        func file(_ path: String, _ inode: UInt64) throws -> Int64 {
            try store.insert(Candidate(path: path, kind: .doc, size: 1, mtime: 1, inode: inode, device: 1))
        }
        let source = try file("/d/source.txt", 1)
        // Nine source vectors make two scoring groups. Matches in both groups must survive the per-row maximum.
        for dimension in 0..<9 {
            try store.addSegment(file: source, kind: .chunk, modality: .text, loc: Double(dimension + 1),
                                 vector: unit(dimension))
        }
        let firstGroup = try file("/d/first-group.txt", 2)
        let firstVector = mixture([(4, 0.95), (20, 0.05)])
        try store.addSegment(file: firstGroup, kind: .chunk, modality: .text, vector: firstVector)
        let secondGroup = try file("/d/second-group.txt", 3)
        let secondVector = mixture([(8, 0.96), (20, 0.04)])
        try store.addSegment(file: secondGroup, kind: .chunk, modality: .text, vector: secondVector)
        // A weaker first-group match is present too; it must not displace either stronger one.
        let decoy = try file("/d/decoy.txt", 4)
        try store.addSegment(file: decoy, kind: .chunk, modality: .text, vector: mixture([(0, 0.10), (20, 0.90)]))

        let searcher = try Searcher(store: store)
        let hits = try searcher.similar(toFile: source, zGate: 0)
        let first = try #require(hits.first { $0.path == "/d/first-group.txt" })
        let second = try #require(hits.first { $0.path == "/d/second-group.txt" })
        #expect(abs((first.cosine ?? 0) - Double(firstVector[4])) < 0.01)
        #expect(abs((second.cosine ?? 0) - Double(secondVector[8])) < 0.01)
        #expect((first.cosine ?? 0) > (hits.first { $0.path == "/d/decoy.txt" }?.cosine ?? -1))
    }
}
