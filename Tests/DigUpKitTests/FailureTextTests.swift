import Foundation
import Testing
@testable import DigUpKit

@Suite struct FailureTextTests {
    @Test func noSpaceIsShortAndActionable() {
        let posix = NSError(domain: NSPOSIXErrorDomain, code: 28)
        let cocoa = NSError(domain: NSCocoaErrorDomain, code: 640, userInfo: [
            NSUnderlyingErrorKey: posix,
            "NSFilePath": "/tmp/DigUp-1234/batch-1/sound.wav",
        ])
        #expect(FailureText.describe(cocoa) == "Not enough temporary disk space for indexing")
        #expect(FailureText.describe(posix) == "Not enough temporary disk space for indexing")
        #expect("\(FailureText.Message(cocoa))" == "Not enough temporary disk space for indexing")
        #expect(FailureText.isNoSpaceDetail(FailureText.noSpace))
        #expect(FailureText.isNoSpaceDetail("Error Domain=NSCocoaErrorDomain Code=640 ..."))
        #expect(FailureText.isNoSpaceDetail("copy failed: No space left on device"))
        #expect(!FailureText.isNoSpaceDetail("unreadable: broken file"))
    }

    @Test func otherErrorsKeepTheirText() {
        let error = NSError(domain: "DigUpTest", code: 1, userInfo: [NSLocalizedDescriptionKey: "plain failure"])
        #expect(FailureText.describe(error).contains("plain failure"))
    }
}
