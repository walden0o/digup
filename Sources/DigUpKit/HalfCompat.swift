#if arch(x86_64) && os(macOS)
import Accelerate
import Foundation

/// Intel macOS has no Swift.Float16 in the standard library. The index format is still IEEE-754 binary16;
/// this storage-only stand-in has the same two-byte layout and uses Accelerate for conversion.
struct Float16 {
    var bits: UInt16

    init(bits: UInt16) {
        self.bits = bits
    }

    init(_ value: Float) {
        self = Self.halves([value])[0]
    }

    static func halves(_ values: [Float]) -> [Float16] {
        var result = [Float16](repeating: Float16(bits: 0), count: values.count)
        values.withUnsafeBufferPointer { source in
            result.withUnsafeMutableBufferPointer { destination in
                guard let sourceData = source.baseAddress, let destinationData = destination.baseAddress else { return }
                var from = vImage_Buffer(data: UnsafeMutableRawPointer(mutating: sourceData), height: 1,
                                         width: vImagePixelCount(values.count), rowBytes: values.count * 4)
                var to = vImage_Buffer(data: destinationData, height: 1,
                                       width: vImagePixelCount(values.count), rowBytes: values.count * 2)
                vImageConvert_PlanarFtoPlanar16F(&from, &to, vImage_Flags(kvImageNoFlags))
            }
        }
        return result
    }
}
#endif
