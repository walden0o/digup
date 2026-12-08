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

    /// The spelling Swift's own Float16 uses. SQ8 code can then share one implementation across architectures.
    init(bitPattern bits: UInt16) {
        self.init(bits: bits)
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

    /// The exact float32 value of this IEEE-754 binary16 bit pattern. Kept scalar and dependency-free because the
    /// SQ8 fallback uses it one lane at a time on machines without a SIMD half conversion instruction.
    var floatValue: Float {
        let sign = UInt32(bits & 0x8000) << 16
        let exponent = Int((bits >> 10) & 0x1f)
        let fraction = UInt32(bits & 0x03ff)
        if exponent == 0 {
            guard fraction != 0 else { return sign == 0 ? 0 : -0.0 }
            // Subnormal half: fraction / 2¹⁰ × 2⁻¹⁴. Division by a power of two is exact here.
            let magnitude = Float(fraction) / 16_777_216.0
            return sign == 0 ? magnitude : -magnitude
        }
        let floatBits: UInt32
        if exponent == 31 {
            floatBits = sign | 0x7f80_0000 | (fraction << 13)   // infinity or NaN
        } else {
            floatBits = sign | UInt32(exponent + 112) << 23 | (fraction << 13)
        }
        return unsafeBitCast(floatBits, to: Float.self)
    }
}

extension Float {
    /// The conversion Swift's own Float16 provides on the other targets.
    init(_ half: Float16) {
        self = half.floatValue
    }
}
#endif
