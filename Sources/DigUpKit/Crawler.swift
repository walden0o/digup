import Foundation

/// A file the crawler decided to index.
public struct Candidate: Sendable {
    public let path: String
    public let kind: FileKind
    public let size: Int64
    public let mtime: Double
    public let inode: UInt64
    public let device: UInt64
}

public struct CrawlReport: Sendable {
    public var candidates: [Candidate] = []
    public var skipped: [String: Int] = [:]          // reason → files
    public var skippedFolders: [String: Int] = [:]   // reason → folders not walked into
    public var datasets: [String: Int] = [:]         // folder → files skipped as a dataset
    /// What each chosen folder left out, by reason (the same counts as `skipped`, split by folder), so the apps can
    /// say why a folder shows fewer files than it holds.
    public var leftOut: [String: [String: Int]] = [:]
}

/// Entries checked during a folder walk, including files that may later be skipped.
/// The count is cumulative across roots and is not an indexing total.
public struct CrawlProgress: Sendable, Equatable {
    public let checked: Int
    public let root: String?

    public init(checked: Int, root: String?) {
        self.checked = checked
        self.root = root
    }
}

private struct CrawlEntry: Sendable {
    let url: URL
    #if os(Windows)
    let scan: FileSystem.WindowsEntryInfo?
    #endif
}

private struct FoundFile: Sendable {
    let candidate: Candidate
    let root: String
}

private struct DirectoryResult: Sendable {
    var checked = 0
    var children: [URL] = []
    var found: [FoundFile] = []
    var skippedFolders: [String: Int] = [:]
    var leftOut: [String: Int] = [:]   // reason → files/folders, for the wave's chosen root
    var projectRoots: Set<String> = []
}

/// One directory's result. Workers write separate slot objects rather than sharing one Swift array's storage.
private final class DirectoryResultSlot: @unchecked Sendable {
    var result: DirectoryResult?
}

/// One wave's slots. `@unchecked` is sound here because `concurrentPerform` writes disjoint slots and returns before
/// the merge reads them.
private final class DirectoryResultsBox: @unchecked Sendable {
    let results: [DirectoryResultSlot]
    init(count: Int) { results = (0..<count).map { _ in DirectoryResultSlot() } }
}

/// The crawl's cumulative count, sent to one caller-supplied closure at a time.
private final class CrawlProgressBox: @unchecked Sendable {
    private let progress: ((CrawlProgress) -> Void)?
    private let lock = NSLock()
    private let clock = ContinuousClock()
    private var checked = 0
    private var lastUpdate = ContinuousClock().now

    init(_ progress: ((CrawlProgress) -> Void)?) { self.progress = progress }

    func start(_ root: String) {
        lock.lock()
        let count = checked
        lastUpdate = clock.now
        lock.unlock()
        progress?(CrawlProgress(checked: count, root: root))
    }

    func add(_ count: Int, root: String) {
        guard progress != nil, count > 0 else {
            lock.lock()
            checked += count
            lock.unlock()
            return
        }
        lock.lock()
        checked += count
        let total = checked
        let now = clock.now
        let send = now - lastUpdate >= .milliseconds(250)
        if send { lastUpdate = now }
        lock.unlock()
        if send { progress?(CrawlProgress(checked: total, root: root)) }
    }

    func finish() {
        lock.lock()
        let count = checked
        lock.unlock()
        progress?(CrawlProgress(checked: count, root: nil))
    }
}

/// Walks the chosen folders and applies `Rules`. Reads metadata only, never file contents (except the 600-byte
/// sniff that tells a real MPEG-TS video from a TypeScript file).
///
/// For the code index (`IndexOptions.code`) it walks the code folders instead: code files only (`Rules.classifyCode`),
/// in a git repo only those git keeps (`GitFiles`), and none in vendored or built folders.
public enum Crawler {
    /// The folder can be opened for listing, as a walk of it would (a folder macOS won't let us read, or one that's
    /// gone, says no). Opening is enough: listing a cloud folder's top level could take a while.
    public static func canList(_ url: URL) -> Bool { FileSystem.canList(url.path) }

    public static func crawl(_ roots: [URL], options: IndexOptions,
                             progress: ((CrawlProgress) -> Void)? = nil) -> CrawlReport {
        let home = FileManager.default.homeDirectoryForCurrentUser.path
        var report = CrawlReport()
        var projectRoots = Set<String>()
        let repos = GitRepoBox()
        var found: [FoundFile] = []
        var foundRoot: [String: String] = [:]   // path → the chosen folder it was found under (a folder inside
                                                // another root would be walked twice)
        func leftOut(_ reason: String, under root: String) {
            report.skipped[reason, default: 0] += 1
            report.leftOut[root, default: [:]][reason, default: 0] += 1
        }
        let rootPaths = Set(roots.map { $0.standardizedFileURL.path })
        let progressBox = CrawlProgressBox(progress)

        @Sendable func process(_ directory: URL, root: URL, skips: [String]) -> DirectoryResult {
            autoreleasepool {
                var result = DirectoryResult()
                #if os(Windows)
                let entries = FileSystem.entries(in: directory)
                #else
                let keys = FileSystem.crawlKeys
                let urls = (try? FileManager.default.contentsOfDirectory(at: directory, includingPropertiesForKeys: keys,
                                                                         options: [.skipsHiddenFiles])) ?? []
                let entries = urls.map { CrawlEntry(url: $0) }
                #endif
                result.checked = entries.count

                // Resource values are autoreleased; drain them in slices so one huge flat folder doesn't pile up
                // the whole directory on a worker thread.
                for chunkStart in stride(from: 0, to: entries.count, by: 256) {
                    autoreleasepool {
                        let chunkEnd = min(chunkStart + 256, entries.count)
                        for entry in entries[chunkStart..<chunkEnd] {
                            let url = entry.url
                            #if os(Windows)
                            // Foundation's resource values can trap on 2–4 GiB files, even for isDirectory alone.
                            // The directory scan supplies this bit from WIN32_FIND_DATAW without asking Foundation.
                            let values: URLResourceValues? = nil
                            let isDirectory = url.hasDirectoryPath
                            #else
                            let values = try? url.resourceValues(forKeys: Set(keys))
                            let isDirectory = values?.isDirectory == true
                            #endif
                            let isPackage = FileSystem.isPackage(url, values)
                            if isDirectory, !isPackage {
                                if let reason = Rules.skipReason(forFolder: url, home: home, excluded: skips)
                                    ?? (options.code ? Rules.codeSkipReason(forFolder: url) : nil) {
                                    result.skippedFolders[reason, default: 0] += 1
                                    result.leftOut["folders " + reason, default: 0] += 1
                                } else {
                                    if options.code {
                                        repos.enter(url.path)
                                    } else if Rules.isProjectRoot(url.path) {
                                        result.projectRoots.insert(url.path)
                                    }
                                    result.children.append(url)
                                }
                                continue
                            }
                            if isPackage {
                                let library = ["photoslibrary", "photolibrary"].contains(url.pathExtension.lowercased())
                                result.leftOut[library ? "Photos library" : "app or bundle", default: 0] += 1
                                continue
                            }
                            let classification = options.code ? Rules.classifyCode(url, options: options)
                                : Rules.classify(url, values: values, options: options)
                            switch classification {
                            case .ignore:
                                result.leftOut["other type", default: 0] += 1
                            case .skip(let reason):
                                result.leftOut[reason, default: 0] += 1
                            case .index(let kind):
                                #if os(Windows)
                                // Cheap rejections use only the directory entry first; the volume file id is read after them.
                                var fileInfo = FileSystem.info(of: url.path, scan: entry.scan, identity: false)
                                #else
                                let fileInfo = FileSystem.info(of: url.path)
                                #endif
                                guard let preliminary = fileInfo, preliminary.isRegular else {
                                    result.leftOut["link or special file", default: 0] += 1
                                    continue
                                }
                                // Reading a dataless placeholder (iCloud "Optimize Mac Storage", File Providers) downloads it.
                                if preliminary.dataless {
                                    result.leftOut["in the cloud, not downloaded", default: 0] += 1
                                    continue
                                }
                                let ext = url.pathExtension.lowercased()
                                if options.code || ((options.includeLooseCode || options.includeCode)
                                    && Rules.sourceExtensions.contains(ext)) {
                                    // Too big to be written by hand; a notebook's file holds its outputs too.
                                    let limit = ext == "ipynb" ? options.maxNotebookBytes : options.maxCodeBytes
                                    if preliminary.size > limit {
                                        result.leftOut["too big to be written by hand", default: 0] += 1
                                        continue
                                    }
                                }
                                if options.code, repos.ignores(url.path) {
                                    result.leftOut["ignored by git", default: 0] += 1
                                    continue
                                }
                                #if os(Windows)
                                fileInfo = FileSystem.info(of: url.path, scan: entry.scan)
                                #endif
                                guard let info = fileInfo else { continue }
                                result.found.append(FoundFile(candidate: Candidate(path: url.path, kind: kind,
                                                                                   size: info.size, mtime: info.mtime,
                                                                                   inode: info.inode,
                                                                                   device: info.device),
                                                              root: root.path))
                            }
                        }
                    }
                }
                return result
            }
        }

        for root in roots.map({ $0.standardizedFileURL }) {
            progressBox.start(root.path)
            if Rules.isCacheDirectory(root) {
                report.skippedFolders["cache folder", default: 0] += 1
                continue
            }
            // A folder chosen on purpose is read whole, whatever markers it holds (a home folder with its dotfiles in
            // git, a repo of notes and pictures); the code-project rule applies to project folders found inside it.
            if options.code { repos.enterRoot(root.path) }
            // A skip applies inside the chosen folders that contain it: a folder chosen inside a skipped one is
            // walked whole (`FolderSelection`). The walk reports real paths (/private/var, where the root says /var).
            let real = FolderSelection.realPath(root.path)
            let skips = options.excludedFolders.filter {
                FolderSelection.isInside($0, root.path) || FolderSelection.isInside($0, real)
            }.flatMap { [$0, FolderSelection.realPath($0)] }

            // Directory reading is I/O-bound and most folders fan out quickly: walk breadth-first, each wave in
            // parallel. Results stay deterministic because every wave is merged in directory order afterwards.
            let walkRoot = URL(fileURLWithPath: real, isDirectory: true)
            var wave = [walkRoot]
            while !wave.isEmpty {
                let current = wave
                let box = DirectoryResultsBox(count: current.count)
                DispatchQueue.concurrentPerform(iterations: current.count) { index in
                    box.results[index].result = process(current[index], root: root, skips: skips)
                }
                var children: [URL] = []
                for index in current.indices {
                    guard let result = box.results[index].result else { continue }
                    progressBox.add(result.checked, root: root.path)
                    for (reason, count) in result.leftOut {
                        // Folder skip counts belong to skippedFolders; `skipped` counts files, as the serial walk did.
                        if !reason.hasPrefix("folders ") {
                            report.skipped[reason, default: 0] += count
                        }
                        report.leftOut[root.path, default: [:]][reason, default: 0] += count
                    }
                    for (reason, count) in result.skippedFolders {
                        report.skippedFolders[reason, default: 0] += count
                    }
                    projectRoots.formUnion(result.projectRoots)
                    found.append(contentsOf: result.found)
                    children.append(contentsOf: result.children)
                }
                wave = children
            }
        }

        // Inside a code project only screenshots count (assets, fixtures and datasets don't).
        var inProject: [String: Bool] = [:]
        func isInProject(_ folder: String) -> Bool {
            if let known = inProject[folder] { return known }
            let parent = (folder as NSString).deletingLastPathComponent
            let answer = projectRoots.contains(folder) || (parent != folder && parent.count > 1 && isInProject(parent))
            inProject[folder] = answer
            return answer
        }
        var kept: [Candidate] = []
        for item in found {
            let file = item.candidate
            guard foundRoot[file.path] == nil else { continue }
            foundRoot[file.path] = item.root
            if !options.code, file.kind != .screenshot, isInProject((file.path as NSString).deletingLastPathComponent) {
                leftOut("inside a code project", under: item.root)
            } else {
                kept.append(file)
            }
        }

        if !options.includeDatasets, !options.code {
            let datasets = Rules.datasetFolders(kept.map {
                (($0.path as NSString).deletingLastPathComponent,
                 (($0.path as NSString).lastPathComponent as NSString).deletingPathExtension, $0.kind)
            }, roots: rootPaths)
            if !datasets.isEmpty {
                report.datasets = datasets
                kept.removeAll { file in
                    let skip = datasets[(file.path as NSString).deletingLastPathComponent] != nil
                        && [.image, .audio, .video].contains(file.kind)
                    if skip { leftOut("dataset", under: foundRoot[file.path] ?? "") }
                    return skip
                }
            }
        }
        report.candidates = kept
        progressBox.finish()
        return report
    }
}

/// The git repos a code crawl walks through, and the files each keeps (`GitFiles`): a file git ignores (a build, an
/// environment, data, a secret listed in .gitignore) isn't code search's to read. A folder that isn't in a repo, or a
/// Mac without git, has no list: everything there counts.
struct GitRepos {
    /// Repo folder → the files git keeps in it (paths relative to it), or nil when git couldn't say.
    private var files: [String: Set<String>?] = [:]
    /// Folder → the repo it's in (nil: none), as the walk found them.
    private var repoOf: [String: String?] = [:]

    /// A chosen folder: a repo itself, or inside one (a repo's subfolder chosen on its own).
    mutating func enterRoot(_ path: String) {
        var folder = path
        while true {
            if FileManager.default.fileExists(atPath: folder + "/.git") {
                files[folder] = GitFiles.list(folder)
                repoOf[path] = folder
                return
            }
            let parent = (folder as NSString).deletingLastPathComponent
            guard parent != folder, parent.count > 1 else { break }
            folder = parent
        }
        repoOf[path] = .some(nil)
    }

    /// A folder the walk goes into: a repo of its own when it has a .git folder (a submodule's or a worktree's .git
    /// file keeps it out of the walk: `Rules.codeSkipReason`).
    mutating func enter(_ path: String) {
        var isFolder: ObjCBool = false
        if FileManager.default.fileExists(atPath: path + "/.git", isDirectory: &isFolder), isFolder.boolValue {
            files[path] = GitFiles.list(path)
            repoOf[path] = path
        }
    }

    /// The repo `folder` is in, from the closest folder the walk has seen.
    private mutating func repo(of folder: String) -> String? {
        if let known = repoOf[folder] { return known }
        let parent = (folder as NSString).deletingLastPathComponent
        let answer = parent != folder && parent.count > 1 ? repo(of: parent) : nil
        repoOf[folder] = answer
        return answer
    }

    /// Whether git ignores the file at `path` (in a repo whose files git listed).
    mutating func ignores(_ path: String) -> Bool {
        guard let repo = repo(of: (path as NSString).deletingLastPathComponent), let kept = files[repo] ?? nil
        else { return false }
        return !kept.contains(String(path.dropFirst(repo.count + 1)))
    }
}

/// The files git keeps in a repo: tracked ones, and new ones its .gitignore doesn't leave out.
enum GitFiles {
    /// Paths relative to `repo`, or nil when git can't say (no git, not a repo, an error). The git is `FileSystem.git`.
    static func list(_ repo: String) -> Set<String>? {
        guard let git = FileSystem.git else { return nil }
        let process = Process()
        process.executableURL = URL(fileURLWithPath: git)
        // A repo that arrived unzipped or copied keeps its own .git/config, which can name a program (core.fsmonitor
        // runs for ls-files; hooks could for anything else): those settings are overridden, and the system's and
        // the user's config files are left out, so no config git reads here can run anything.
        #if os(Windows)
        let nullDevice = "NUL"
        #else
        let nullDevice = "/dev/null"
        #endif
        process.arguments = ["-c", "core.fsmonitor=false", "-c", "core.hooksPath=\(nullDevice)", "-C", repo,
                             "ls-files", "-z", "--cached", "--others", "--exclude-standard"]
        // Reading only: never wait for, or take, the repo's lock (an editor's git may be busy in it).
        process.environment = ["GIT_OPTIONAL_LOCKS": "0", "GIT_CONFIG_NOSYSTEM": "1", "GIT_CONFIG_GLOBAL": nullDevice,
                               "PATH": "/usr/bin:/bin", "HOME": NSHomeDirectory()]
        let output = Pipe()
        process.standardOutput = output
        process.standardError = FileHandle.nullDevice
        process.standardInput = FileHandle.nullDevice
        do {
            try process.run()
        } catch {
            return nil
        }
        let data = output.fileHandleForReading.readDataToEndOfFile()
        process.waitUntilExit()
        guard process.terminationStatus == 0 else { return nil }
        return Set(data.split(separator: 0).compactMap { String(data: Data($0), encoding: .utf8) })
    }
}

/// GitRepos is a cache of parent-folder lookups and `git ls-files` output. The parallel walk can reach sibling folders
/// together, so every lookup goes through this lock; the answers themselves are idempotent.
private final class GitRepoBox: @unchecked Sendable {
    private var repos = GitRepos()
    private let lock = NSLock()

    func enterRoot(_ path: String) {
        lock.lock()
        repos.enterRoot(path)
        lock.unlock()
    }

    func enter(_ path: String) {
        lock.lock()
        repos.enter(path)
        lock.unlock()
    }

    func ignores(_ path: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return repos.ignores(path)
    }
}
