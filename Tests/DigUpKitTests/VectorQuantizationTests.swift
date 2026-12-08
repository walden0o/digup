import Foundation
import Testing
@testable import DigUpKit

@Suite struct VectorQuantizationTests {
    @Test func int8ScoringMatchesExactIntegerDots() {
        let rowCount = 5
        var rows = [Int8](repeating: 0, count: rowCount * Vectors.quantizedRowBytes)
        var rowScales: [Float] = []
        for row in 0..<rowCount {
            for index in 0..<Vectors.dimension {
                let value = ((row * 37 + index * 11) % 255) - 127
                rows[row * Vectors.quantizedRowBytes + index] = Int8(value)
            }
            let scale = Float(row + 1) * 0.000137
            rowScales.append(scale)
            var bits = scale.bitPattern.littleEndian
            withUnsafeBytes(of: &bits) { bytes in
                for byte in 0..<4 { rows[row * Vectors.quantizedRowBytes + Vectors.dimension + byte] = Int8(bitPattern: bytes[byte]) }
            }
        }

        let queryCount = 4
        var quantized: [(values: [Int8], scale: Float, sum: Int32)] = []
        for queryIndex in 0..<queryCount {
            let query = (0..<Vectors.dimension).map { Float(sin(Double($0 + queryIndex * 31) * 0.019) * 0.03) }
            quantized.append(Vectors.quantizedQuery(ArraySlice(query)))
        }
        var flatQueries: [Int8] = []
        var querySums: [Int32] = []
        var queryScales: [Float] = []
        for query in quantized {
            flatQueries.append(contentsOf: query.values)
            querySums.append(query.sum)
            queryScales.append(query.scale)
        }
        var scores = [Float](repeating: -2, count: rowCount)
        rows.withUnsafeBufferPointer { rows in
            flatQueries.withUnsafeBufferPointer { queries in
                querySums.withUnsafeBufferPointer { sums in
                    queryScales.withUnsafeBufferPointer { scales in
                        scores.withUnsafeMutableBufferPointer { scores in
                            Vectors.scoresMaximum(ofInt8: rows.baseAddress!, count: rowCount,
                                                  queries: queries.baseAddress!, querySums: sums.baseAddress!,
                                                  queryScales: scales.baseAddress!, queryCount: queryCount,
                                                  into: scores.baseAddress!)
                        }
                    }
                }
            }
        }

        for row in 0..<rowCount {
            var expected: Float = -2
            for queryIndex in 0..<queryCount {
                var dot: Int32 = 0
                for index in 0..<Vectors.dimension {
                    let rowValue = Int32(rows[row * Vectors.quantizedRowBytes + index])
                    let queryValue = Int32(quantized[queryIndex].values[index])
                    dot += rowValue * queryValue
                }
                expected = max(expected, Float(dot) * rowScales[row] * queryScales[queryIndex])
            }
            #expect(abs(scores[row] - expected) < 0.000001)
        }

        var oneQueryScores = [Float](repeating: -2, count: rowCount)
        rows.withUnsafeBufferPointer { rows in
            flatQueries.withUnsafeBufferPointer { queries in
                querySums.withUnsafeBufferPointer { sums in
                    queryScales.withUnsafeBufferPointer { scales in
                        oneQueryScores.withUnsafeMutableBufferPointer { scores in
                            Vectors.scoresMaximum(ofInt8: rows.baseAddress!, count: rowCount,
                                                  queries: queries.baseAddress!, querySums: sums.baseAddress!,
                                                  queryScales: scales.baseAddress!, queryCount: 1,
                                                  into: scores.baseAddress!)
                        }
                    }
                }
            }
        }
        for row in 0..<rowCount {
            var dot: Int32 = 0
            for index in 0..<Vectors.dimension {
                dot += Int32(rows[row * Vectors.quantizedRowBytes + index]) * Int32(quantized[0].values[index])
            }
            let expected = Float(dot) * rowScales[row] * queryScales[0]
            #expect(abs(oneQueryScores[row] - expected) < 0.000001)
        }
    }
}
