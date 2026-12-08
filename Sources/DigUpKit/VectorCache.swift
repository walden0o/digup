import Foundation

/// A persistent, derived copy of the vector matrix. SQLite stays the source of truth; these files only avoid reading
/// and copying every vector blob again each time a search helper opens a large index. They are versioned by the
/// database's vector generation, so a vector change never reuses an old file and Windows never has to replace a file
/// another search process may still have mapped.
enum VectorCache {
    struct Contents {
        let matrix: VectorStorage
        let rowSegment: [Int64]
        let rowFile: [Int64]
        let rowModality: [Modality]
        let rowSetsScale: [Bool]
    }

    private static let magic: [UInt8] = [68, 85, 80, 86, 77, 84, 48, 50]   // "DUPVMT02"
    private static let headerBytes = 24

    private static func stem(of store: IndexStore) -> String {
        store.file.deletingPathExtension().lastPathComponent
    }

    private static func paths(for store: IndexStore, generation: Int64, id: String) -> (meta: URL, matrix: URL) {
        let name = "\(stem(of: store)).vectors-\(id)-g\(generation).v2"
        return (store.directory.appendingPathComponent(name + ".meta"),
                store.directory.appendingPathComponent(name + ".f16"))
    }

    /// Loads the cache for exactly this vector generation. Any malformed or inconsistent file is treated as a miss:
    /// the caller falls back to SQLite, and the next unchanged-generation load can write a fresh cache.
    static func load(from store: IndexStore, generation: Int64) -> Contents? {
        let paths = paths(for: store, generation: generation, id: (try? store.vectorCacheID()) ?? "missing")
        guard let data = try? Data(contentsOf: paths.meta), data.count >= headerBytes else { return nil }
        var rows = 0
        var rowSegment: [Int64] = []
        var rowFile: [Int64] = []
        var rowModality: [Modality] = []
        var rowSetsScale: [Bool] = []
        let valid = data.withUnsafeBytes { buffer -> Bool in
            guard buffer.count >= headerBytes else { return false }
            for (index, byte) in magic.enumerated() where buffer[index] != byte { return false }
            let storedGeneration = UInt64(littleEndian: buffer.loadUnaligned(fromByteOffset: 8, as: UInt64.self))
            let count = UInt64(littleEndian: buffer.loadUnaligned(fromByteOffset: 16, as: UInt64.self))
            let maxRows = (Int.max - headerBytes) / (2 * MemoryLayout<Int64>.stride + 2)
            guard storedGeneration == UInt64(bitPattern: generation), count > 0, count <= UInt64(maxRows) else { return false }
            rows = Int(count)
            let intBytes = rows * MemoryLayout<Int64>.stride
            let fileOffset = headerBytes + intBytes
            let modalityOffset = fileOffset + intBytes
            let scaleOffset = modalityOffset + rows
            guard buffer.count == scaleOffset + rows else { return false }
            rowSegment = int64s(from: buffer, offset: headerBytes, count: rows)
            rowFile = int64s(from: buffer, offset: fileOffset, count: rows)
            rowModality.reserveCapacity(rows)
            rowSetsScale.reserveCapacity(rows)
            for row in 0..<rows {
                guard let modality = modality(code: buffer[modalityOffset + row]) else { return false }
                rowModality.append(modality)
                rowSetsScale.append(buffer[scaleOffset + row] != 0)
            }
            return true
        }
        guard valid, let matrix = VectorStorage(mappingFile: paths.matrix.path, rows: rows),
              rowSegment.count == rows, rowFile.count == rows, rowModality.count == rows, rowSetsScale.count == rows
        else {
            // A meta file is published only after its matrix, so a bad pair is corrupt rather than half-written.
            // Remove it when possible; the SQLite fallback below can then write a correct replacement instead of
            // treating the existing filenames as a successful cache forever.
            try? FileManager.default.removeItem(at: paths.meta)
            try? FileManager.default.removeItem(at: paths.matrix)
            return nil
        }
        return Contents(matrix: matrix, rowSegment: rowSegment, rowFile: rowFile,
                        rowModality: rowModality, rowSetsScale: rowSetsScale)
    }

    /// Writes the cache. The matrix file appears first and the meta file last; a crash between them leaves only an
    /// orphan matrix, never a meta file pointing at a partial matrix.
    static func write(to store: IndexStore, generation: Int64, matrix: VectorStorage,
                      rowSegment: [Int64], rowFile: [Int64], rowModality: [Modality], rowSetsScale: [Bool]) throws {
        let rows = rowSegment.count
        guard rows > 0, rowFile.count == rows, rowModality.count == rows, rowSetsScale.count == rows,
              matrix.rows == rows else { return }
        let paths = paths(for: store, generation: generation, id: (try? store.vectorCacheID()) ?? "missing")
        if FileManager.default.fileExists(atPath: paths.meta.path),
           FileManager.default.fileExists(atPath: paths.matrix.path) { return }

        let suffix = "tmp-\(ProcessInfo.processInfo.processIdentifier)-\(UUID().uuidString)"
        let matrixTemp = paths.matrix.appendingPathExtension(suffix)
        let metaTemp = paths.meta.appendingPathExtension(suffix)
        defer {
            try? FileManager.default.removeItem(at: matrixTemp)
            try? FileManager.default.removeItem(at: metaTemp)
        }

        try writeMatrix(matrix, to: matrixTemp)
        try writeMeta(generation: generation, rowSegment: rowSegment, rowFile: rowFile,
                      rowModality: rowModality, rowSetsScale: rowSetsScale, to: metaTemp)

        // Another helper may write the same immutable generation concurrently. It is identical by construction, so
        // losing that race is success; on Windows moving over an existing destination is not atomic anyway.
        if !FileManager.default.fileExists(atPath: paths.matrix.path) {
            try? FileManager.default.moveItem(at: matrixTemp, to: paths.matrix)
        }
        guard FileManager.default.fileExists(atPath: paths.matrix.path),
              !FileManager.default.fileExists(atPath: paths.meta.path) else { return }
        try FileManager.default.moveItem(at: metaTemp, to: paths.meta)
        cleanOldFiles(in: store, keeping: generation)
    }

    private static func writeMatrix(_ matrix: VectorStorage, to url: URL) throws {
        let bytes = matrix.rows * Vectors.dimension * MemoryLayout<Float16>.stride
        guard FileManager.default.createFile(atPath: url.path, contents: nil) else {
            throw Database.Failure(message: "cannot create vector cache")
        }
        let handle = try FileHandle(forWritingTo: url)
        var offset = 0
        while offset < bytes {
            let count = min(8 << 20, bytes - offset)
            let data = Data(bytes: UnsafeRawPointer(matrix.halves) + offset, count: count)
            try handle.write(contentsOf: data)
            offset += count
        }
        handle.synchronizeFile()
        try handle.close()
    }

    private static func writeMeta(generation: Int64, rowSegment: [Int64], rowFile: [Int64],
                                  rowModality: [Modality], rowSetsScale: [Bool], to url: URL) throws {
        var data = Data()
        data.reserveCapacity(headerBytes + rowSegment.count * (2 * MemoryLayout<Int64>.stride + 2))
        data.append(contentsOf: magic)
        appendLE(UInt64(bitPattern: generation), to: &data)
        appendLE(UInt64(rowSegment.count), to: &data)
        for value in rowSegment { appendLE(UInt64(bitPattern: value), to: &data) }
        for value in rowFile { appendLE(UInt64(bitPattern: value), to: &data) }
        for value in rowModality { data.append(code(of: value)) }
        for value in rowSetsScale { data.append(value ? 1 : 0) }
        try data.write(to: url, options: .atomic)
    }

    /// Copies the little-endian integer array in one memory copy. Every supported target is little-endian;
    /// the loops in `writeMeta` are what define the on-disk byte order.
    private static func int64s(from buffer: UnsafeRawBufferPointer, offset: Int, count: Int) -> [Int64] {
        Array(unsafeUninitializedCapacity: count) { destination, initialized in
            if let source = buffer.baseAddress, let target = destination.baseAddress {
                UnsafeMutableRawPointer(target).copyMemory(from: source + offset, byteCount: count * MemoryLayout<Int64>.stride)
            }
            initialized = count
        }
    }

    private static func appendLE(_ value: UInt64, to data: inout Data) {
        var little = value.littleEndian
        withUnsafeBytes(of: &little) { data.append(contentsOf: $0) }
    }

    private static func code(of modality: Modality) -> UInt8 {
        switch modality {
        case .none: 0
        case .text: 1
        case .image: 2
        case .audio: 3
        case .ocr: 4
        }
    }

    private static func modality(code: UInt8) -> Modality? {
        switch code {
        case 0: Modality.none
        case 1: .text
        case 2: .image
        case 3: .audio
        case 4: .ocr
        default: nil
        }
    }

    private enum CacheFileName {
        case final
        case temporary
    }

    /// Exactly the cache names this version writes. Cleanup must never treat a user's lookalike report or a directory
    /// as a derived file: the index directory is user-visible, and `removeItem` would delete a directory recursively.
    private static func cacheFileName(_ name: String, stem: String) -> CacheFileName? {
        let prefix = "\(stem).vectors-"
        guard name.hasPrefix(prefix) else { return nil }
        let rest = String(name.dropFirst(prefix.count))
        if let temporary = rest.range(of: ".tmp-") {
            let base = String(rest[..<temporary.lowerBound])
            let suffix = String(rest[temporary.upperBound...])
            return isCacheBase(base) && isTemporarySuffix(suffix) ? .temporary : nil
        }
        return isCacheBase(rest) ? .final : nil
    }

    private static func isCacheBase(_ base: String) -> Bool {
        let parts = base.split(separator: ".", omittingEmptySubsequences: false)
        guard parts.count == 3, parts[1] == "v2", parts[2] == "meta" || parts[2] == "f16",
              let separator = parts[0].range(of: "-g") else { return false }
        let id = parts[0][..<separator.lowerBound]
        let generation = parts[0][separator.upperBound...]
        return id.count == 32 && id.allSatisfy(\.isHexDigit)
            && !generation.isEmpty && generation.allSatisfy(\.isNumber)
    }

    private static func isTemporarySuffix(_ suffix: String) -> Bool {
        guard let dash = suffix.firstIndex(of: "-") else { return false }
        let pid = suffix[..<dash]
        let uuid = String(suffix[suffix.index(after: dash)...])
        let bytes = Array(uuid.utf8)
        let dashes = [8, 13, 18, 23]
        return !pid.isEmpty && pid.allSatisfy(\.isNumber) && bytes.count == 36
            && bytes.enumerated().allSatisfy { offset, byte in
                dashes.contains(offset) ? byte == UInt8(ascii: "-")
                    : (byte >= UInt8(ascii: "0") && byte <= UInt8(ascii: "9"))
                        || (byte >= UInt8(ascii: "a") && byte <= UInt8(ascii: "f"))
                        || (byte >= UInt8(ascii: "A") && byte <= UInt8(ascii: "F"))
            }
    }

    private static func isRegularFile(_ url: URL) -> Bool {
        (try? FileManager.default.attributesOfItem(atPath: url.path)[.type] as? FileAttributeType) == .typeRegular
    }

    /// Removes every cache file derived from `file` (used when its database itself is deleted). Exact-name matching is
    /// deliberately the same as cleanup's: a lookalike user file is not ours to delete.
    static func removeAll(for file: URL) {
        let directory = file.deletingLastPathComponent()
        let stem = file.deletingPathExtension().lastPathComponent
        for name in (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? [] {
            let url = directory.appendingPathComponent(name)
            guard cacheFileName(name, stem: stem) != nil, isRegularFile(url) else { continue }
            try? FileManager.default.removeItem(at: url)
        }
    }

    /// Removes generations this search helper no longer needs. Failure is expected on Windows when another helper has
    /// one mapped; the files are small compared with the index and are retried whenever a new generation is written.
    static func cleanOldFiles(in store: IndexStore, keeping generation: Int64) {
        let current = paths(for: store, generation: generation, id: (try? store.vectorCacheID()) ?? "missing")
        let stem = stem(of: store)
        for name in (try? FileManager.default.contentsOfDirectory(atPath: store.directory.path)) ?? [] {
            guard let cacheName = cacheFileName(name, stem: stem),
                  name != current.meta.lastPathComponent, name != current.matrix.lastPathComponent
            else { continue }
            let url = store.directory.appendingPathComponent(name)
            guard isRegularFile(url) else { continue }
            if cacheName == .temporary {
                // Another helper may still be writing its temporary file. Only remove one a crash clearly left behind.
                let modified = (try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate] as? Date) ?? nil
                guard let modified, modified.timeIntervalSinceNow < -3600 else { continue }
            }
            try? FileManager.default.removeItem(at: url)
        }
    }
}
