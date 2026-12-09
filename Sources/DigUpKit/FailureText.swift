import Foundation

/// User-facing text for failures that otherwise arrive as Foundation's verbose Cocoa/POSIX diagnostic.
public enum FailureText {
    public static let noSpace = "Not enough temporary disk space for indexing"

    /// `describe` as an error, for initialization failures that don't pass through a per-file outcome.
    public struct Message: Error, CustomStringConvertible {
        public let description: String
        public init(_ error: Error) { description = FailureText.describe(error) }
    }

    /// `error` shortened when its cause is clear. Foundation's no-space error includes the whole UserInfo chain and
    /// the temporary filename; what the person needs is the cause, not the temporary filename.
    public static func describe(_ error: Error) -> String {
        if isNoSpace(error) { return noSpace }
        return "\(error)"
    }

    /// Whether a failure already stored in an index was the same temporary-disk problem, including the verbose form
    /// versions before this normalization wrote there.
    public static func isNoSpaceDetail(_ detail: String?) -> Bool {
        guard let detail else { return false }
        return detail == noSpace || detail.contains("NSCocoaErrorDomain Code=640")
            || detail.contains("No space left on device") || detail.contains("There isn’t enough space")
    }

    private static func isNoSpace(_ error: Error) -> Bool {
        let ns = error as NSError
        // NSFileWriteNoSpaceError (640) isn't exposed by swift-corelibs-foundation.
        if ns.domain == NSCocoaErrorDomain && ns.code == 640 { return true }
        if ns.domain == NSPOSIXErrorDomain && ns.code == 28 { return true }   // ENOSPC
        if let underlying = ns.userInfo[NSUnderlyingErrorKey] as? NSError { return isNoSpace(underlying) }
        return false
    }
}
