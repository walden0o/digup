// Vector math without Accelerate (Linux, Windows): SIMD lanes over the stored float16s. `Float16` is a hardware type
// on x86-64 and arm64 here (it's only missing on Intel Macs), but converting whole vectors lane by lane is slow; the
// common all-normal case expands their exponent/mantissa bits with integer SIMD instead.
#if !canImport(Accelerate)
import CSimdMath

extension Vectors {
    /// Converts `count` float16s into float32s.
    static func floats(fromHalf source: UnsafePointer<Float16>, count: Int, to destination: UnsafeMutablePointer<Float>) {
        for index in 0..<count { destination[index] = Float(source[index]) }
    }

    /// Four normal float16 bit patterns in the low 16 bits of each lane, expanded to float32 bit patterns.
    /// Zero/subnormal/infinity/NaN must not use this fast path: their exponent rules differ.
    @inline(__always)
    private static func expandedHalfBits(_ bits: SIMD4<UInt32>) -> SIMD4<Float> {
        let sign = (bits & 0x8000) &<< 16
        let exponent = (((bits & 0x7c00) &>> 10) &+ 112) &<< 23   // float16's 15 becomes float32's 127
        let mantissa = (bits & 0x03ff) &<< 13
        return unsafeBitCast(sign | exponent | mantissa, to: SIMD4<Float>.self)
    }

    @inline(__always)
    private static func allNormalHalfBits(_ bits: SIMD4<UInt32>) -> Bool {
        let exponent = (bits & 0x7c00) &>> 10
        for lane in 0..<4 where exponent[lane] == 0 || exponent[lane] == 31 { return false }
        return true
    }

    /// `scores[i]` = the dot product of row `i` of `rows` (`count` rows of `dimension` float16s) with `query`.
    /// Scoring straight from the stored halves avoids a full conversion pass over the matrix and its extra memory traffic.
    static func scores(ofHalf rows: UnsafePointer<Float16>, count: Int, query: UnsafePointer<Float>,
                       into scores: UnsafeMutablePointer<Float>) {
        let kernelDidRun = rows.withMemoryRebound(to: UInt16.self, capacity: count * Vectors.dimension) { raw in
            digup_scores_half(raw, count, query, scores, Vectors.dimension) != 0
        }
        if kernelDidRun { return }
        #if _endian(little)
        let groups = dimension / 8   // one SIMD4<UInt32> holds the bits of eight float16s
        var evenQuery: [SIMD4<Float>] = [], oddQuery: [SIMD4<Float>] = []
        evenQuery.reserveCapacity(groups)
        oddQuery.reserveCapacity(groups)
        for group in 0..<groups {
            let base = group * 8
            evenQuery.append(SIMD4<Float>(query[base], query[base + 2], query[base + 4], query[base + 6]))
            oddQuery.append(SIMD4<Float>(query[base + 1], query[base + 3], query[base + 5], query[base + 7]))
        }
        for row in 0..<count {
            let start = UnsafeRawPointer(rows + row * dimension)
            var sum = SIMD4<Float>.zero
            for group in 0..<groups {
                let packed = start.loadUnaligned(fromByteOffset: group * 16, as: SIMD4<UInt32>.self)
                let even = packed & 0xffff   // lanes 0, 2, 4, 6 on little-endian machines
                let odd = packed &>> 16      // lanes 1, 3, 5, 7
                if allNormalHalfBits(even), allNormalHalfBits(odd) {
                    sum += evenQuery[group] * expandedHalfBits(even) + oddQuery[group] * expandedHalfBits(odd)
                } else {
                    // Rare non-normal values (zero included) take the exact scalar/SIMD float16 conversion path.
                    let halves = start.loadUnaligned(fromByteOffset: group * 16, as: SIMD8<Float16>.self)
                    let floats = SIMD8<Float>(halves)
                    for lane in 0..<4 {
                        sum[lane] += evenQuery[group][lane] * floats[lane * 2]
                            + oddQuery[group][lane] * floats[lane * 2 + 1]
                    }
                }
            }
            scores[row] = sum.sum()
        }
        #else
        let lanes = dimension / 8
        let queryLanes = (0..<lanes).map {
            UnsafeRawPointer(query).loadUnaligned(fromByteOffset: $0 * 32, as: SIMD8<Float>.self)
        }
        for row in 0..<count {
            let start = UnsafeRawPointer(rows + row * dimension)
            var sum = SIMD8<Float>.zero
            for lane in 0..<lanes {
                let half = start.loadUnaligned(fromByteOffset: lane * 16, as: SIMD8<Float16>.self)
                sum += queryLanes[lane] * SIMD8<Float>(half)
            }
            scores[row] = sum.sum()
        }
        #endif
    }

    /// Keeps `scores[i]` as the larger of its incoming value and row `i`'s dot product with each of up to eight
    /// queries (`queries` is query-major, `queryCount` contiguous rows of `dimension` floats). Scoring a small group
    /// together reads the float16 matrix once per group instead of once per source vector.
    static func scoresMaximum(ofHalf rows: UnsafePointer<Float16>, count: Int, queries: UnsafePointer<Float>,
                              queryCount: Int, into scores: UnsafeMutablePointer<Float>) {
        if queryCount >= 2 {
            let kernelDidRun = rows.withMemoryRebound(to: UInt16.self, capacity: count * Vectors.dimension) { raw in
                digup_scores_half_max(raw, count, queries, queryCount, scores, Vectors.dimension) != 0
            }
            if kernelDidRun { return }
        }
        var one = [Float](repeating: 0, count: count)
        for queryIndex in 0..<queryCount {
            Self.scores(ofHalf: rows, count: count, query: queries + queryIndex * dimension, into: &one)
            for row in 0..<count where one[row] > scores[row] { scores[row] = one[row] }
        }
    }
}
#endif
