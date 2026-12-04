import Foundation

/// A group of files that mean similar things, for the Explore view: `center` is the file nearest the cluster's
/// centroid, `files` are the members nearest-first. Scores are cosine to the centroid.
public struct FileCluster {
    public let center: String
    public let files: [String]

    public init(center: String, files: [String]) {
        self.center = center
        self.files = files
    }
}

extension Searcher {
    /// Groups the indexed files by meaning with k-means over per-file mean vectors (cosine). Files with no vectors
    /// don't cluster. Empty below `minimumFiles` files: a handful of files isn't a landscape.
    ///
    /// k is sqrt(n/2) clamped to 2...12 (a common rule of thumb): clusters stay a browsable count as n grows.
    public func clusters(minimumFiles: Int = 4) -> [FileCluster] {
        if !vectorsLoaded { try? reload() }
        guard vectorsLoaded, let matrix else { return [] }
        // Per-file mean of its rows, renormalized: what the file is about, however many pieces it was read in.
        var sums = [Int64: [Float]](), counts = [Int64: Int]()
        var row = [Float](repeating: 0, count: Vectors.dimension)
        for index in rowFile.indices {
            row.withUnsafeMutableBufferPointer { target in
                Vectors.floats(fromHalf: matrix.halves + index * Vectors.dimension, count: Vectors.dimension,
                               to: target.baseAddress!)
            }
            var sum = sums[rowFile[index], default: [Float](repeating: 0, count: Vectors.dimension)]
            for dim in 0..<Vectors.dimension { sum[dim] += row[dim] }
            sums[rowFile[index]] = sum
            counts[rowFile[index], default: 0] += 1
        }
        var files = [Int64](), means = [[Float]]()
        for (file, sum) in sums {
            guard let count = counts[file] else { continue }
            var mean = sum.map { $0 / Float(count) }
            let norm = mean.reduce(0) { $0 + $1 * $1 }.squareRoot()
            guard norm > 0 else { continue }
            for dim in 0..<Vectors.dimension { mean[dim] /= norm }
            files.append(file)
            means.append(mean)
        }
        guard files.count >= minimumFiles else { return [] }

        // k-means with far-point seeding, 40 rounds. Deterministic (seeds from the spread, not random) so the view
        // doesn't reshuffle on every open.
        let n = files.count, k = min(12, max(2, Int((Double(n) / 2).squareRoot().rounded())))
        var centroids = [means[0]]
        while centroids.count < k {
            var farthest = 0, farthestDistance = -Float.infinity
            for (index, mean) in means.enumerated() {
                let nearest = centroids.map { dot(mean, $0) }.max() ?? 0
                if 1 - nearest > farthestDistance { farthestDistance = 1 - nearest; farthest = index }
            }
            centroids.append(means[farthest])
        }
        var assignment = [Int](repeating: 0, count: n)
        for _ in 0..<40 {
            var moved = false
            for index in means.indices {
                let nearest = centroids.indices.max(by: { dot(means[index], centroids[$0]) < dot(means[index], centroids[$1]) }) ?? 0
                if assignment[index] != nearest { assignment[index] = nearest; moved = true }
            }
            var regrouped = [[Float]](repeating: [Float](repeating: 0, count: Vectors.dimension), count: k)
            var members = [Int](repeating: 0, count: k)
            for index in means.indices {
                for dim in 0..<Vectors.dimension { regrouped[assignment[index]][dim] += means[index][dim] }
                members[assignment[index]] += 1
            }
            for cluster in 0..<k where members[cluster] > 0 {
                var mean = regrouped[cluster].map { $0 / Float(members[cluster]) }
                let norm = mean.reduce(0) { $0 + $1 * $1 }.squareRoot()
                if norm > 0 { for dim in 0..<Vectors.dimension { mean[dim] /= norm } }
                centroids[cluster] = mean
            }
            if !moved { break }
        }

        var paths = [Int64: String]()
        try? store.db.query("SELECT id, path FROM files") { paths[$0.int(0)] = $0.text(1) }
        return (0..<k).compactMap { cluster in
            let members = means.indices.filter { assignment[$0] == cluster }
                .sorted { dot(means[$0], centroids[cluster]) > dot(means[$1], centroids[cluster]) }
                .compactMap { paths[files[$0]] }
            guard let center = members.first else { return nil }
            return FileCluster(center: center, files: members)
        }
        .sorted { $0.files.count > $1.files.count }
    }
}

private func dot(_ a: [Float], _ b: [Float]) -> Float {
    var total: Float = 0
    for dim in a.indices { total += a[dim] * b[dim] }
    return total
}
