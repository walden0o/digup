import Foundation
import Testing
@testable import DigUpKit

#if !canImport(Accelerate)
@Suite final class PortableVectorMathTests {
    @Test func halfScoringMatchesScalarConversion() {
        let rows = 5
        var matrix: [Float16] = []
        matrix.reserveCapacity(rows * Vectors.dimension)
        for row in 0..<rows {
            for index in 0..<Vectors.dimension {
                matrix.append(Float16(sin(Double(row * 31 + index) * 0.013) * 0.02))
            }
        }
        // A zero/subnormal anywhere in an eight-half group takes the exact conversion path instead of bit expansion.
        matrix[Vectors.dimension + 0] = 0
        matrix[Vectors.dimension + 1] = Float16(bitPattern: 0x0001)
        matrix[Vectors.dimension + 2] = Float16(bitPattern: 0x8000)   // negative zero
        matrix[Vectors.dimension + 3] = Float16(bitPattern: 0x03ff)   // largest subnormal
        matrix[2 * Vectors.dimension + 17] = Float16(bitPattern: 0x0001)

        let query = (0..<Vectors.dimension).map { Float(cos(Double($0) * 0.017) * 0.03) }
        var scores = [Float](repeating: 0, count: rows)
        matrix.withUnsafeBufferPointer { matrix in
            query.withUnsafeBufferPointer { query in
                scores.withUnsafeMutableBufferPointer { scores in
                    Vectors.scores(ofHalf: matrix.baseAddress!, count: rows, query: query.baseAddress!,
                                   into: scores.baseAddress!)
                }
            }
        }

        for row in 0..<rows {
            var expected: Float = 0
            for index in 0..<Vectors.dimension {
                expected += Float(matrix[row * Vectors.dimension + index]) * query[index]
            }
            #expect(abs(scores[row] - expected) < 0.0002)
        }
    }
}
#endif
