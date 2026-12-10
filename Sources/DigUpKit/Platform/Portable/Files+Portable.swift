// File kinds and the file system on Linux and Windows: by extension and POSIX calls, where macOS has Uniform Type
// Identifiers, the screenshot xattr and iCloud placeholders (Platform/Apple).
#if !canImport(UniformTypeIdentifiers)
import Foundation
#if canImport(Glibc)
import Glibc
#elseif os(Windows)
import WinSDK
#endif

extension Rules {
    /// What macOS gets from the type system, as extension sets. RAW pictures need an optional decoder (ImageMagick or
    /// libraw) here; SVGs are rasterized through ffmpeg's librsvg decoder when the bundled/system ffmpeg has it.
    static let imageExtensions: Set<String> = [
        "jpg", "jpeg", "jpe", "jfif", "png", "gif", "bmp", "tif", "tiff", "webp", "heic", "heif", "avif", "psd", "tga",
        "pnm", "ppm", "pgm", "svg", "cr2", "cr3", "nef", "arw", "dng", "raf", "orf", "rw2",
    ]
    static let audioExtensions: Set<String> = [
        "mp3", "m4a", "m4b", "aac", "wav", "wave", "flac", "ogg", "oga", "opus", "aiff", "aif", "wma", "amr", "caf", "mka",
    ]
    static let videoExtensions: Set<String> = [
        "mp4", "m4v", "mov", "mkv", "webm", "avi", "wmv", "flv", "3gp", "3g2", "mpg", "mpeg", "m2v", "ogv", "mxf",
    ]

    /// `classify` as on macOS, by extension (for files with one, macOS's types come from the extension too).
    static func classify(_ url: URL, values: URLResourceValues?, options: IndexOptions) -> Classification {
        let ext = url.pathExtension.lowercased()
        if options.excludedExtensions.contains(ext) { return .skip("excluded type") }
        if isSecret(url.lastPathComponent) { return .skip("key or password file") }
        if protectedExtensions.contains(ext) { return .skip("copy-protected") }
        // .ts / .mts are usually TypeScript. Only a real transport stream is video.
        if ext == "ts" || ext == "mts" || ext == "m2ts" {
            // The look inside would download a cloud placeholder; the crawl leaves placeholders alone anyway.
            #if os(Windows)
            if FileSystem.info(of: url.path, identity: false)?.dataless == true {
                return .skip("in the cloud, not downloaded")
            }
            #else
            if FileSystem.info(of: url.path)?.dataless == true { return .skip("in the cloud, not downloaded") }
            #endif
            if isMPEGTransportStream(url) { return .index(.video) }
            if ext == "m2ts" { return .index(.file) }
            return options.includeLooseCode || options.includeCode ? .index(.doc) : .skip("code or data file")
        }
        if docExtensions.contains(ext) { return .index(.doc) }
        // A loose script outside a code project is often one of the user's own files, not part of a repo's noise.
        // Projects inside a chosen folder still drop it after the crawl; data files stay out either way.
        if sourceExtensions.contains(ext) {
            return options.includeLooseCode || options.includeCode ? .index(.doc) : .skip("code or data file")
        }
        if codeExtensions.contains(ext) {
            return options.includeCode ? .index(.doc) : .skip("code or data file")
        }
        if ext == "pdf" { return .index(.pdf) }
        if imageExtensions.contains(ext) { return .index(isScreenshot(url) ? .screenshot : .image) }
        if videoExtensions.contains(ext) { return .index(.video) }
        if audioExtensions.contains(ext) { return .index(.audio) }
        // Installers, archives and other unknown binaries are still files someone may look for by name. The crawl
        // records only their name and metadata; nothing here opens their bytes.
        return .index(.file)
    }

    /// Only macOS marks screenshots; elsewhere their names tell (`screenshotPrefixes` covers Snipping Tool, Win+PrtScn,
    /// GNOME and KDE: they all start with "Screenshot").
    static func hasScreenshotMarker(_ url: URL) -> Bool { false }
}

enum FileSystem {
    /// What the crawl asks of each URL.
    static let crawlKeys: [URLResourceKey] = [.isDirectoryKey, .isPackageKey]

    /// Mac bundles that may sit on a shared or copied disk (an app, a Photos library): skipped whole here too, by name,
    /// since nothing else knows them as one thing.
    static let packageExtensions: Set<String> = [
        "app", "framework", "bundle", "plugin", "appex", "xpc", "kext", "xcodeproj", "xcworkspace", "playground",
        "photoslibrary", "musiclibrary", "tvlibrary", "imovielibrary", "fcpbundle", "logicx", "band", "pkg", "dmg",
    ]
    static func isPackage(_ url: URL, _ values: URLResourceValues?) -> Bool {
        (url.hasDirectoryPath || values?.isDirectory == true) && packageExtensions.contains(url.pathExtension.lowercased())
    }

    #if os(Windows)
    /// The spelling Win32 needs for paths that may be longer than MAX_PATH. The index still stores the ordinary
    /// absolute path; only these native calls use the `\\?\` form, which works whether or not the machine has
    /// LongPathsEnabled set. Extended paths are not normalized by Windows, so callers pass already standardized
    /// absolute paths and this helper only converts separators.
    private static func win32Path(_ path: String) -> String {
        let native = path.replacingOccurrences(of: "/", with: "\\")
        if native.hasPrefix("\\\\?\\") { return native }
        if native.hasPrefix("\\\\") { return "\\\\?\\UNC\\" + String(native.dropFirst(2)) }
        let characters = Array(native)
        if characters.count >= 3, characters[0].isLetter, characters[1] == ":", characters[2] == "\\" {
            return "\\\\?\\" + native
        }
        return native
    }

    private static func win32SearchPattern(in path: String) -> String {
        let base = win32Path(path)
        return base.hasSuffix("\\") ? base + "*" : base + "\\*"
    }

    /// The facts `FindFirstFile`/`FindNextFile` already read for one entry. Keeping them through the walk avoids a
    /// second name lookup for every file the crawl indexes.
    struct WindowsEntryInfo: Sendable {
        let isRegular: Bool
        let size: Int64
        let mtime: Double
        let dataless: Bool
    }

    static func scanInfo(_ found: WIN32_FIND_DATAW) -> WindowsEntryInfo {
        let attributes = found.dwFileAttributes
        let symlink: DWORD = 0xA000_000C, junction: DWORD = 0xA000_0003   // IO_REPARSE_TAG_SYMLINK, _MOUNT_POINT
        let link = attributes & DWORD(FILE_ATTRIBUTE_REPARSE_POINT) != 0
            && (found.dwReserved0 == symlink || found.dwReserved0 == junction)
        let isRegular = attributes & DWORD(FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_DEVICE) == 0 && !link
        // FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS, FILE_ATTRIBUTE_RECALL_ON_OPEN, FILE_ATTRIBUTE_OFFLINE
        let dataless = attributes & (0x0040_0000 | 0x0004_0000 | DWORD(FILE_ATTRIBUTE_OFFLINE)) != 0
        let ticks = UInt64(found.ftLastWriteTime.dwHighDateTime) << 32 | UInt64(found.ftLastWriteTime.dwLowDateTime)
        return WindowsEntryInfo(isRegular: isRegular,
                                size: Int64(found.nFileSizeHigh) << 32 | Int64(found.nFileSizeLow),
                                mtime: (Double(ticks) - 116_444_736_000_000_000) / 10_000_000,  // from 1601, in 100 ns
                                dataless: dataless)
    }

    /// The file's own facts, without following a link. OneDrive's Files On-Demand placeholders are `dataless` (their
    /// attributes say the contents would be downloaded on read, or on open), and they're never opened here. `scan` is
    /// what the directory walk already knows; only the volume file id still needs the file opened.
    static func info(of path: String, scan scanned: WindowsEntryInfo? = nil, identity: Bool = true) -> FileInfo? {
        let native = path.replacingOccurrences(of: "/", with: "\\")
        var scan = scanned
        if scan == nil {
            var found = WIN32_FIND_DATAW()
            let search = win32Path(native).withCString(encodedAs: UTF16.self) {
                FindFirstFileExW($0, FindExInfoBasic, &found, FindExSearchNameMatch, nil, 0)
            }
            guard let search, search != INVALID_HANDLE_VALUE else { return nil }
            FindClose(search)
            scan = scanInfo(found)
        }
        guard let scan else { return nil }
        // The file's id on its volume stands in for the inode: it's what lets a moved file keep its vectors.
        var (inode, device): (UInt64, UInt64) = (0, 0)
        if identity, scan.isRegular, !scan.dataless {
            let handle = win32Path(native).withCString(encodedAs: UTF16.self) {
                CreateFileW($0, 0, DWORD(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE), nil,
                            DWORD(OPEN_EXISTING), DWORD(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT), nil)
            }
            if let handle, handle != INVALID_HANDLE_VALUE {
                var file = BY_HANDLE_FILE_INFORMATION()
                if GetFileInformationByHandle(handle, &file) {
                    inode = UInt64(file.nFileIndexHigh) << 32 | UInt64(file.nFileIndexLow)
                    device = UInt64(file.dwVolumeSerialNumber)
                }
                CloseHandle(handle)
            }
        }
        return FileInfo(isRegular: scan.isRegular, size: scan.size, mtime: scan.mtime,
                        inode: inode, device: device, dataless: scan.dataless)
    }
    #else
    /// The file's own facts, without following a link.
    static func info(of path: String) -> FileInfo? {
        var info = stat()
        guard lstat(path, &info) == 0 else { return nil }
        return FileInfo(isRegular: (UInt32(info.st_mode) & UInt32(S_IFMT)) == UInt32(S_IFREG),
                        size: Int64(info.st_size),
                        mtime: Double(info.st_mtim.tv_sec) + Double(info.st_mtim.tv_nsec) / 1e9,
                        inode: UInt64(info.st_ino), device: UInt64(info.st_dev), dataless: false)
    }
    #endif

    #if os(Windows)

    struct WindowsEntry {
        let url: URL
        let scan: WindowsEntryInfo
    }

    /// One folder's immediate entries, with the facts FindFirstFile/FindNextFile already read. Hidden files (the
    /// attribute, or a name starting with a dot, as on a Mac) are left out, and directory links are not followed.
    static func entries(in folder: URL) -> [WindowsEntry] {
        // Even asking Foundation only for directory/hidden flags reads the file size internally and can
        // trap when its low DWORD does not fit Int32 (swift-foundation#2096). Keep the whole walk native.
        let pattern = win32SearchPattern(in: folder.path)
        var found = WIN32_FIND_DATAW()
        let search = pattern.withCString(encodedAs: UTF16.self) {
            // FIND_FIRST_EX_LARGE_FETCH: one kernel/network round trip can return many entries.
            FindFirstFileExW($0, FindExInfoBasic, &found, FindExSearchNameMatch, nil, 0x0000_0002)
        }
        guard let search, search != INVALID_HANDLE_VALUE else { return [] }
        defer { FindClose(search) }
        var entries: [WindowsEntry] = []
        repeat {
            let name = withUnsafePointer(to: &found.cFileName) {
                $0.withMemoryRebound(to: WCHAR.self, capacity: Int(MAX_PATH)) {
                    String(decodingCString: $0, as: UTF16.self)
                }
            }
            let attributes = found.dwFileAttributes
            if name.hasPrefix(".") || attributes & DWORD(FILE_ATTRIBUTE_HIDDEN) != 0 { continue }
            // Do not walk directory symlinks or junctions, which can lead outside a root or back into it.
            let link = attributes & DWORD(FILE_ATTRIBUTE_REPARSE_POINT) != 0
                && (found.dwReserved0 == 0xA000_000C || found.dwReserved0 == 0xA000_0003)
            let directory = attributes & DWORD(FILE_ATTRIBUTE_DIRECTORY) != 0
            if directory && link { continue }
            entries.append(WindowsEntry(url: folder.appendingPathComponent(name, isDirectory: directory),
                                        scan: scanInfo(found)))
        } while FindNextFileW(search, &found)
        return entries
    }

    #endif

    /// The folder opens for listing. Cheaper than listing it: a cloud folder's top level can hold thousands of entries.
    static func canList(_ path: String) -> Bool {
        #if os(Windows)
        let pattern = win32SearchPattern(in: path)
        var found = WIN32_FIND_DATAW()
        let search = pattern.withCString(encodedAs: UTF16.self) {
            // FIND_FIRST_EX_LARGE_FETCH: one kernel/network round trip can return many entries.
            FindFirstFileExW($0, FindExInfoBasic, &found, FindExSearchNameMatch, nil, 0x0000_0002)
        }
        guard let search, search != INVALID_HANDLE_VALUE else { return false }
        FindClose(search)
        return true
        #else
        guard let dir = opendir(path) else { return false }
        closedir(dir)
        return true
        #endif
    }

    /// git on PATH; none → everything in a folder counts, as on a Mac without it.
    static let git: String? = executable("git")

    /// A program's file name here: "ffmpeg.exe" on Windows.
    static func program(_ name: String) -> String {
        #if os(Windows)
        return name + ".exe"
        #else
        return name
        #endif
    }

    /// `name` on PATH.
    static func executable(_ name: String) -> String? {
        #if os(Windows)
        // Windows calls it "Path", and names are case-insensitive.
        let path = ProcessInfo.processInfo.environment.first { $0.key.uppercased() == "PATH" }?.value ?? ""
        let separator: Character = ";"
        #else
        let path = ProcessInfo.processInfo.environment["PATH"] ?? "/usr/local/bin:/usr/bin:/bin"
        let separator: Character = ":"
        #endif
        for folder in path.split(separator: separator) where !folder.isEmpty {
            let candidate = "\(folder)/\(program(name))"
            if FileManager.default.isExecutableFile(atPath: candidate) { return candidate }
        }
        return nil
    }
}

#endif
