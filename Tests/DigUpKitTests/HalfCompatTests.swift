import Foundation
import Testing
@testable import DigUpKit

@Suite final class HalfCompatTests {
    @Test func halfBitPatternsConvertExactly() {
        #expect(Float(Float16(bitPattern: 0x0000)) == 0)
        #expect(Float(Float16(bitPattern: 0x0001)) == Float(1.0 / 16_777_216.0))
        #expect(Float(Float16(bitPattern: 0x03ff)) == Float(1023.0 / 16_777_216.0))
        #expect(Float(Float16(bitPattern: 0x3c00)) == 1)
        #expect(Float(Float16(bitPattern: 0xc000)) == -2)
        #expect(Float(Float16(bitPattern: 0x7c00)).isInfinite)
        #expect(Float(Float16(bitPattern: 0x7e00)).isNaN)
        let negativeZero = Float(Float16(bitPattern: 0x8000))
        #expect(negativeZero == 0 && negativeZero.sign == .minus)
    }
}
