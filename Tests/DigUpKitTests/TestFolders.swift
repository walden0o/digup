import Foundation
@testable import DigUpKit

enum TestFolders {
    /// A per-suite cache folder in the same spelling the crawl stores. Windows often spells the user's cache/temp
    /// folder through its 8.3 alias (`ADMINI~1`); resolving it here keeps tests of stored paths independent of that alias.
    static func caches() -> URL {
        let caches = FileManager.default.urls(for: .cachesDirectory, in: .userDomainMask)[0]
        let url = caches.appendingPathComponent("DigUpTests-\(UUID().uuidString)")
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)
        return URL(fileURLWithPath: FolderSelection.realPath(url.path), isDirectory: true)
    }
}
