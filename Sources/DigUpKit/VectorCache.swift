import Foundation
#if os(Windows)
import WinSDK
#elseif canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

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
        guard valid, let mapped = VectorStorage(mappingFile: paths.matrix.path, rows: rows),
              let matrix = VectorStorage(rows: rows),
              rowSegment.count == rows, rowFile.count == rows, rowModality.count == rows, rowSetsScale.count == rows
        else {
            // A meta file is published only after its matrix, so a bad pair is corrupt rather than half-written.
            // Remove it when possible; the SQLite fallback below can then write a correct replacement instead of
            // treating the existing filenames as a successful cache forever.
            try? FileManager.default.removeItem(at: paths.meta)
            try? FileManager.default.removeItem(at: paths.matrix)
            return nil
        }
        // This v2 file is only a migration bridge now. Copy it into memory so the one-time conversion below does not
        // keep the obsolete file mapped: on Windows a delete then only marks it delete-pending, and it stays visible.
        matrix.halves.update(from: mapped.halves, count: rows * Vectors.dimension)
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

/// Open append handles for one index store. `IndexStore` is confined to one thread, as is its SQLite connection.
/// Rows are addressed by generation rather than by the current end of the file. That overwrites rows left behind by
/// rolled-back transactions instead of turning them into holes in the generation chain.
final class VectorStoreAppender {
    let epoch: Int64
    private let baseGeneration: Int64
    private let baseRows: Int
    #if os(Windows)
    private let matrix: FileHandle
    private let quantized: FileHandle?
    private let meta: FileHandle
    #else
    private let matrixFD: Int32
    private let quantizedFD: Int32?
    private let metaFD: Int32
    #endif
    private let paths: (meta: URL, matrix: URL, quantized: URL)
    private let rowBytes: Int
    private let quantizedRowBytes: Int
    private let recordBytes: Int
    private let headerBytes: Int
    private var writesQuantized: Bool
    private var matrixPending = Data()
    private var quantizedPending = Data()
    private var metaPending = Data()
    private var pendingRows = 0
    private var matrixStart: UInt64 = 0
    private var quantizedStart: UInt64 = 0
    private var metaStart: UInt64 = 0
    private var pendingStartRow = 0
    private var validRows: Int
    private var broken = false
    private var closed = false

    init?(epoch: Int64, paths: (meta: URL, matrix: URL, quantized: URL), baseGeneration: Int64, baseRows: Int,
          rowBytes: Int, recordBytes: Int, headerBytes: Int) {
        self.epoch = epoch
        self.baseGeneration = baseGeneration
        self.baseRows = baseRows
        self.paths = paths
        self.rowBytes = rowBytes
        quantizedRowBytes = Vectors.quantizedRowBytes
        self.recordBytes = recordBytes
        self.headerBytes = headerBytes
        guard let matrixBytes = VectorFileStore.size(of: paths.matrix),
              let metaBytes = VectorFileStore.size(of: paths.meta), metaBytes >= Int64(headerBytes) else { return nil }
        // SQ8 is an optional derived acceleration. An epoch written before it existed can keep accepting exact
        // fp16 rows; the next idle compaction adds the quantized matrix instead of invalidating the store.
        validRows = min(Int(matrixBytes / Int64(rowBytes)),
                        Int((metaBytes - Int64(headerBytes)) / Int64(recordBytes)))
        if let quantizedBytes = VectorFileStore.size(of: paths.quantized) {
            writesQuantized = Int(quantizedBytes / Int64(quantizedRowBytes)) >= validRows
        } else {
            writesQuantized = false
        }
        guard validRows >= baseRows else { return nil }
        matrixPending.reserveCapacity(64 * rowBytes)
        quantizedPending.reserveCapacity(64 * quantizedRowBytes)
        metaPending.reserveCapacity(64 * recordBytes)
        #if os(Windows)
        guard let matrix = try? FileHandle(forWritingTo: paths.matrix),
              let meta = try? FileHandle(forWritingTo: paths.meta) else { return nil }
        let quantized = writesQuantized ? try? FileHandle(forWritingTo: paths.quantized) : nil
        if writesQuantized, quantized == nil { return nil }
        self.matrix = matrix
        self.quantized = quantized
        self.meta = meta
        #else
        matrixFD = open(paths.matrix.path, O_WRONLY)
        guard matrixFD >= 0 else { return nil }
        if !writesQuantized {
            quantizedFD = nil
        } else {
            let fd = open(paths.quantized.path, O_WRONLY)
            guard fd >= 0 else {
                Self.closeFD(matrixFD)
                return nil
            }
            quantizedFD = fd
        }
        metaFD = open(paths.meta.path, O_WRONLY)
        guard metaFD >= 0 else {
            Self.closeFD(matrixFD)
            if let quantizedFD { Self.closeFD(quantizedFD) }
            return nil
        }
        #endif
    }

    func row(for generationBefore: Int64) -> Int? {
        guard generationBefore >= baseGeneration else { return nil }
        return baseRows + Int(generationBefore - baseGeneration)
    }

    #if os(Windows)
    private static func writeAll(_ handle: FileHandle, _ data: Data, at offset: UInt64) throws {
        try handle.seek(toOffset: offset)
        try handle.write(contentsOf: data)
    }
    #else
    private static func writeAll(_ fd: Int32, _ data: Data, at offset: UInt64) throws {
        try data.withUnsafeBytes { buffer in
            guard let base = buffer.baseAddress else { return }
            var written = 0
            while written < buffer.count {
                let result = pwrite(fd, base + written, buffer.count - written, off_t(offset) + off_t(written))
                if result <= 0 { throw Database.Failure(message: "cannot append vector store") }
                written += result
            }
        }
    }
    #endif

    #if !os(Windows)
    private static func closeFD(_ fd: Int32) {
        #if canImport(Darwin)
        Darwin.close(fd)
        #else
        Glibc.close(fd)
        #endif
    }
    #endif

    /// Validates that all rows before `row` exist, then buffers that row. A row below this handle's logical end is a
    /// transaction rollback being rewritten: SQLite's generation went back with the savepoint, and the append file must
    /// replace the uncommitted suffix rather than preserve it.
    func append(matrixRow: Data, record: Data, row: Int) -> Bool {
        guard !broken else { return false }
        if row > validRows {
            // Another process may have written those rows in an earlier transaction. The sizes are checked only when
            // the generation jumps past this handle's contiguous row sequence, not once per vector.
            guard let matrixBytes = VectorFileStore.size(of: paths.matrix),
                  let metaBytes = VectorFileStore.size(of: paths.meta),
                  Int(matrixBytes / Int64(rowBytes)) >= row,
                  Int((metaBytes - Int64(headerBytes)) / Int64(recordBytes)) >= row
            else { return false }
            if writesQuantized {
                if let quantizedBytes = VectorFileStore.size(of: paths.quantized) {
                    if Int(quantizedBytes / Int64(quantizedRowBytes)) < row { writesQuantized = false }
                } else {
                    writesQuantized = false
                }
            }
            validRows = row
        } else if row < validRows {
            let end = pendingStartRow + pendingRows
            if row >= pendingStartRow, row < end {
                let keep = row - pendingStartRow
                matrixPending.removeSubrange((keep * rowBytes)..<matrixPending.count)
                quantizedPending.removeSubrange((keep * quantizedRowBytes)..<quantizedPending.count)
                metaPending.removeSubrange((keep * recordBytes)..<metaPending.count)
                pendingRows = keep
            } else {
                // The suffix is already in the file. Rewrite this row directly; rolled-back rows after it are ignored
                // by readers and will be overwritten if their generations are produced again.
                guard flush() else { return false }
                var quantizedRow: Data?
                if writesQuantized {
                    var rowBytes = Data(count: quantizedRowBytes)
                    rowBytes.withUnsafeMutableBytes { buffer in
                        Vectors.packQuantizedHalfVectorData(matrixRow, into: buffer.baseAddress!)
                    }
                    quantizedRow = rowBytes
                }
                do {
                    let matrixOffset = UInt64(row * rowBytes)
                    let quantizedOffset = UInt64(row * quantizedRowBytes)
                    let metaOffset = UInt64(headerBytes + row * recordBytes)
                    #if os(Windows)
                    try Self.writeAll(matrix, matrixRow, at: matrixOffset)
                    if let quantized, let quantizedRow { try Self.writeAll(quantized, quantizedRow, at: quantizedOffset) }
                    try Self.writeAll(meta, record, at: metaOffset)
                    #else
                    try Self.writeAll(matrixFD, matrixRow, at: matrixOffset)
                    if let quantizedFD, let quantizedRow { try Self.writeAll(quantizedFD, quantizedRow, at: quantizedOffset) }
                    try Self.writeAll(metaFD, record, at: metaOffset)
                    #endif
                    validRows = row + 1
                    return true
                } catch {
                    broken = true
                    return false
                }
            }
            validRows = row
        }
        guard row == validRows else { return false }
        if pendingRows == 0 {
            pendingStartRow = row
            matrixStart = UInt64(row * rowBytes)
            quantizedStart = UInt64(row * quantizedRowBytes)
            metaStart = UInt64(headerBytes + row * recordBytes)
        }
        matrixPending.append(matrixRow)
        quantizedPending.append(Data(count: quantizedRowBytes))
        let quantizedOffsetInBatch = quantizedPending.count - quantizedRowBytes
        quantizedPending.withUnsafeMutableBytes { buffer in
            Vectors.packQuantizedHalfVectorData(matrixRow, into: buffer.baseAddress! + quantizedOffsetInBatch)
        }
        metaPending.append(record)
        pendingRows += 1
        validRows += 1
        if pendingRows >= 64 { return flush() }
        return true
    }

    @discardableResult
    func flush() -> Bool {
        guard pendingRows > 0 else { return !broken }
        do {
            #if os(Windows)
            try Self.writeAll(matrix, matrixPending, at: matrixStart)
            if writesQuantized, let quantized { try Self.writeAll(quantized, quantizedPending, at: quantizedStart) }
            try Self.writeAll(meta, metaPending, at: metaStart)
            #else
            try Self.writeAll(matrixFD, matrixPending, at: matrixStart)
            if writesQuantized, let quantizedFD { try Self.writeAll(quantizedFD, quantizedPending, at: quantizedStart) }
            try Self.writeAll(metaFD, metaPending, at: metaStart)
            #endif
            matrixPending.removeAll(keepingCapacity: true)
            quantizedPending.removeAll(keepingCapacity: true)
            metaPending.removeAll(keepingCapacity: true)
            pendingRows = 0
            return true
        } catch {
            broken = true
            matrixPending.removeAll()
            quantizedPending.removeAll()
            metaPending.removeAll()
            pendingRows = 0
            return false
        }
    }

    func close() {
        guard !closed else { return }
        closed = true
        flush()
        #if os(Windows)
        try? matrix.close()
        try? quantized?.close()
        try? meta.close()
        #else
        Self.closeFD(matrixFD)
        if let quantizedFD { Self.closeFD(quantizedFD) }
        Self.closeFD(metaFD)
        #endif
    }

    deinit { close() }
}

/// An append-only vector file. Every appended row carries the SQLite vector generation it belongs to, so readers can
/// use exactly the committed prefix their database snapshot sees even while an indexing transaction keeps appending.
/// Deletes and metadata changes do not append rows; they make a gap in the generation sequence, which invalidates the
/// store until a compaction writes a new hole-free epoch. No per-row SQLite bookkeeping is needed.
enum VectorFileStore {
    struct Contents {
        let matrix: VectorStorage
        let quantized: MappedBytes?
        let rowSegment: [Int64]
        let rowFile: [Int64]
        let rowModality: [Modality]
        let rowSetsScale: [Bool]
    }

    private static let magic: [UInt8] = [68, 85, 80, 86, 65, 83, 48, 49]   // "DUPVAS01"
    private static let headerBytes = 32
    private static let recordBytes = 32
    private static var rowBytes: Int { Vectors.dimension * MemoryLayout<Float16>.stride }

    private static func stem(of store: IndexStore) -> String {
        store.file.deletingPathExtension().lastPathComponent
    }

    private static func paths(for store: IndexStore, epoch: Int64, id: String) -> (meta: URL, matrix: URL, quantized: URL) {
        let name = "\(stem(of: store)).vstore-\(id)-e\(epoch)"
        return (store.directory.appendingPathComponent(name + ".meta"),
                store.directory.appendingPathComponent(name + ".f16"),
                store.directory.appendingPathComponent(name + ".i8"))
    }

    private static func intMeta(_ store: IndexStore, _ key: String) -> Int64? {
        (try? store.meta(key))?.flatMap(Int64.init)
    }

    static func size(of url: URL) -> Int64? {
        (try? FileManager.default.attributesOfItem(atPath: url.path)[.size] as? Int64) ?? nil
    }

    /// New and still vectorless indexes get an empty store before indexing starts. That is what lets every later
    /// second-phase vector append incrementally instead of making the first search write a whole snapshot first.
    static func initializeIfEmpty(in store: IndexStore) {
        guard intMeta(store, "vector_store_format") == nil else { return }
        var rows = 0
        do {
            try store.db.query("SELECT COUNT(*) FROM segments WHERE vec IS NOT NULL") { rows = Int($0.int(0)) }
        } catch { return }
        guard rows == 0 else { return }
        let generation = (try? store.vectorGeneration()) ?? 0
        let epoch = nextEpoch(in: store)
        let paths = paths(for: store, epoch: epoch, id: (try? store.vectorCacheID()) ?? "missing")
        guard !FileManager.default.fileExists(atPath: paths.meta.path),
              !FileManager.default.fileExists(atPath: paths.matrix.path),
              !FileManager.default.fileExists(atPath: paths.quantized.path) else { return }
        do {
            try writeRaw(Data(), to: paths.matrix)
            try writeRaw(Data(), to: paths.quantized)
            try writeRaw(header(baseGeneration: generation, baseRows: 0), to: paths.meta)
            _ = try publish(store, epoch: epoch, generation: generation)
        } catch {
            try? FileManager.default.removeItem(at: paths.meta)
            try? FileManager.default.removeItem(at: paths.matrix)
            try? FileManager.default.removeItem(at: paths.quantized)
        }
    }

    /// Loads exactly the prefix belonging to `generation`. Extra rows may already be in the files because another
    /// process is indexing; they are later generations and are neither read nor mapped. A gap at or before the
    /// requested generation means a vector delete/update happened without an append-only representation.
    static func load(from store: IndexStore, generation: Int64) -> Contents? {
        guard intMeta(store, "vector_store_format") == 1,
              let epoch = intMeta(store, "vector_store_epoch") else { return nil }
        let paths = paths(for: store, epoch: epoch, id: (try? store.vectorCacheID()) ?? "missing")
        guard let header = readPrefix(paths.meta, bytes: headerBytes), header.count == headerBytes,
              header.prefix(magic.count).elementsEqual(magic) else { return nil }
        let (baseGeneration, baseRows) = header.withUnsafeBytes { buffer -> (Int64, Int) in
            (Int64(bitPattern: UInt64(littleEndian: buffer.loadUnaligned(fromByteOffset: 8, as: UInt64.self))),
             Int(UInt64(littleEndian: buffer.loadUnaligned(fromByteOffset: 16, as: UInt64.self))))
        }
        guard generation >= baseGeneration else { return nil }
        let rows = baseRows + Int(generation - baseGeneration)
        guard rows > 0, matrixBytes(paths.matrix) >= rows * rowBytes else { return nil }
        let metaBytes = headerBytes + rows * recordBytes
        guard let data = readPrefix(paths.meta, bytes: metaBytes), data.count == metaBytes else { return nil }

        var rowSegment = [Int64](repeating: 0, count: rows)
        var rowFile = [Int64](repeating: 0, count: rows)
        var rowModality = [Modality](repeating: .none, count: rows)
        var rowSetsScale = [Bool](repeating: false, count: rows)
        let valid = data.withUnsafeBytes { buffer -> Bool in
            for index in 0..<rows {
                let offset = headerBytes + index * recordBytes
                let row = Int(UInt32(littleEndian: buffer.loadUnaligned(fromByteOffset: offset + 16, as: UInt32.self)))
                guard row == index, let modality = modality(code: buffer[offset + 20]) else { return false }
                if index >= baseRows {
                    // The first record after a snapshot must be its next generation, and every vector mutation has
                    // to be present exactly once. A delete or metadata change increments generation without a record.
                    let expected = baseGeneration + Int64(index - baseRows + 1)
                    let recordGeneration = Int64(bitPattern: UInt64(littleEndian:
                        buffer.loadUnaligned(fromByteOffset: offset + 24, as: UInt64.self)))
                    guard recordGeneration == expected else { return false }
                }
                rowSegment[index] = Int64(bitPattern: UInt64(littleEndian:
                    buffer.loadUnaligned(fromByteOffset: offset, as: UInt64.self)))
                rowFile[index] = Int64(bitPattern: UInt64(littleEndian:
                    buffer.loadUnaligned(fromByteOffset: offset + 8, as: UInt64.self)))
                rowModality[index] = modality
                rowSetsScale[index] = buffer[offset + 21] & 1 != 0
            }
            return true
        }
        guard valid, let matrix = VectorStorage(mappingFile: paths.matrix.path, rows: rows, exactSize: false)
        else { return nil }
        // The SQ8 file is an optional acceleration beside the authoritative fp16 rows. An older vstore epoch can
        // still load exactly without it; the caller compacts it into a quantized epoch when indexing goes idle.
        let quantized = MappedBytes(mappingFile: paths.quantized.path, bytes: rows * Vectors.quantizedRowBytes,
                                    exactSize: false)
        return Contents(matrix: matrix, quantized: quantized, rowSegment: rowSegment, rowFile: rowFile,
                        rowModality: rowModality, rowSetsScale: rowSetsScale)
    }

    private static func readPrefix(_ url: URL, bytes: Int) -> Data? {
        guard let handle = try? FileHandle(forReadingFrom: url) else { return nil }
        defer { try? handle.close() }
        return try? handle.read(upToCount: bytes)
    }

    private static func matrixBytes(_ url: URL) -> Int {
        guard let bytes = size(of: url), bytes >= 0, bytes <= Int64(Int.max) else { return 0 }
        return Int(bytes)
    }

    /// Appends one live vector after its SQLite row changed. `expectedGeneration` must be the vector generation
    /// immediately before that SQLite write; if some other vector fact changed first, this write would only extend an
    /// already invalid generation chain, so it is skipped.
    @discardableResult
    static func append(to store: IndexStore, expectedGeneration: Int64, segment: Int64, file: Int64,
                       modality: Modality, setsScale: Bool, halfVector: Data) -> Bool {
        do {
            guard halfVector.count == rowBytes,
                  intMeta(store, "vector_store_format") == 1,
                  let epoch = intMeta(store, "vector_store_epoch"),
                  try store.vectorGeneration() == expectedGeneration + 1
            else { return false }
            let paths = paths(for: store, epoch: epoch, id: (try? store.vectorCacheID()) ?? "missing")

            if store.vectorStoreAppender?.epoch != epoch {
                guard let header = readPrefix(paths.meta, bytes: headerBytes), header.count == headerBytes,
                      header.prefix(magic.count).elementsEqual(magic) else { return false }
                let (baseGeneration, baseRows) = header.withUnsafeBytes { buffer -> (Int64, Int) in
                    (Int64(bitPattern: UInt64(littleEndian: buffer.loadUnaligned(fromByteOffset: 8, as: UInt64.self))),
                     Int(UInt64(littleEndian: buffer.loadUnaligned(fromByteOffset: 16, as: UInt64.self))))
                }
                store.vectorStoreAppender = VectorStoreAppender(epoch: epoch, paths: paths,
                                                                baseGeneration: baseGeneration, baseRows: baseRows,
                                                                rowBytes: rowBytes, recordBytes: recordBytes,
                                                                headerBytes: headerBytes)
            }
            guard let appender = store.vectorStoreAppender,
                  let row = appender.row(for: expectedGeneration) else { return false }

            var record = Data()
            record.reserveCapacity(recordBytes)
            appendLE(UInt64(bitPattern: segment), to: &record)
            appendLE(UInt64(bitPattern: file), to: &record)
            appendLE(UInt64(row), to: &record, bytes: 4)
            record.append(code(of: modality))
            record.append(setsScale ? 1 : 0)
            record.append(contentsOf: [0, 0])
            appendLE(UInt64(bitPattern: expectedGeneration + 1), to: &record)
            guard appender.append(matrixRow: halfVector, record: record, row: row) else {
                store.vectorStoreAppender = nil
                return false
            }
            if !store.db.inTransaction, !appender.flush() {
                store.vectorStoreAppender = nil
                return false
            }
            return true
        } catch {
            return false
        }
    }

    /// Writes a hole-free epoch from a complete in-memory scan. Publication is conditional on the generation still
    /// being the scanned one; versioned epochs mean a search process can keep its old file mapped, including on Windows.
    static func writeSnapshot(to store: IndexStore, generation: Int64, matrix: VectorStorage,
                              rowSegment: [Int64], rowFile: [Int64], rowModality: [Modality],
                              rowSetsScale: [Bool]) throws {
        store.vectorStoreAppender = nil
        let rows = rowSegment.count
        guard rows > 0, rowFile.count == rows, rowModality.count == rows, rowSetsScale.count == rows,
              matrix.rows == rows else { return }
        let epoch = nextEpoch(in: store)
        let paths = paths(for: store, epoch: epoch, id: (try? store.vectorCacheID()) ?? "missing")
        guard !FileManager.default.fileExists(atPath: paths.meta.path),
              !FileManager.default.fileExists(atPath: paths.matrix.path),
              !FileManager.default.fileExists(atPath: paths.quantized.path) else { return }

        let suffix = "tmp-\(ProcessInfo.processInfo.processIdentifier)-\(UUID().uuidString)"
        let matrixTemp = paths.matrix.appendingPathExtension(suffix)
        let quantizedTemp = paths.quantized.appendingPathExtension(suffix)
        let metaTemp = paths.meta.appendingPathExtension(suffix)
        defer {
            try? FileManager.default.removeItem(at: matrixTemp)
            try? FileManager.default.removeItem(at: quantizedTemp)
            try? FileManager.default.removeItem(at: metaTemp)
        }
        try writeMatrix(matrix, to: matrixTemp)
        try writeQuantizedMatrix(matrix, to: quantizedTemp)

        var meta = header(baseGeneration: generation, baseRows: rows)
        meta.reserveCapacity(headerBytes + rows * recordBytes)
        for index in 0..<rows {
            appendLE(UInt64(bitPattern: rowSegment[index]), to: &meta)
            appendLE(UInt64(bitPattern: rowFile[index]), to: &meta)
            appendLE(UInt64(index), to: &meta, bytes: 4)
            meta.append(code(of: rowModality[index]))
            meta.append(rowSetsScale[index] ? 1 : 0)
            meta.append(contentsOf: [0, 0])
            appendLE(0, to: &meta)   // snapshot rows predate the append chain
        }
        try writeRaw(meta, to: metaTemp)

        if !FileManager.default.fileExists(atPath: paths.matrix.path) {
            try? FileManager.default.moveItem(at: matrixTemp, to: paths.matrix)
        }
        if !FileManager.default.fileExists(atPath: paths.quantized.path) {
            try? FileManager.default.moveItem(at: quantizedTemp, to: paths.quantized)
        }
        guard FileManager.default.fileExists(atPath: paths.matrix.path),
              FileManager.default.fileExists(atPath: paths.quantized.path),
              !FileManager.default.fileExists(atPath: paths.meta.path) else { return }
        try FileManager.default.moveItem(at: metaTemp, to: paths.meta)
        if try publish(store, epoch: epoch, generation: generation) {
            VectorCache.removeAll(for: store.file)   // the append-only store is now the only derived copy needed
            cleanOldFiles(in: store, keepingEpoch: epoch)
        }
    }

    private static func header(baseGeneration: Int64, baseRows: Int) -> Data {
        var data = Data()
        data.reserveCapacity(headerBytes)
        data.append(contentsOf: magic)
        appendLE(UInt64(bitPattern: baseGeneration), to: &data)
        appendLE(UInt64(baseRows), to: &data)
        appendLE(0, to: &data)
        return data
    }

    private static func publish(_ store: IndexStore, epoch: Int64, generation: Int64) throws -> Bool {
        try store.db.transaction {
            guard try store.vectorGeneration() == generation else { return false }
            try store.db.run("""
                INSERT INTO meta(key, value) VALUES ('vector_store_format', '1'), ('vector_store_epoch', ?)
                ON CONFLICT(key) DO UPDATE SET value = excluded.value
                """, [.text("\(epoch)")])
            return true
        }
    }

    private static func writeMatrix(_ matrix: VectorStorage, to url: URL) throws {
        let bytes = matrix.rows * rowBytes
        guard FileManager.default.createFile(atPath: url.path, contents: nil) else {
            throw Database.Failure(message: "cannot create vector store")
        }
        let handle = try FileHandle(forWritingTo: url)
        var offset = 0
        while offset < bytes {
            let count = min(8 << 20, bytes - offset)
            try handle.write(contentsOf: Data(bytes: UnsafeRawPointer(matrix.halves) + offset, count: count))
            offset += count
        }
        handle.synchronizeFile()
        try handle.close()
    }

    private static func writeQuantizedMatrix(_ matrix: VectorStorage, to url: URL) throws {
        guard FileManager.default.createFile(atPath: url.path, contents: nil) else {
            throw Database.Failure(message: "cannot create quantized vector store")
        }
        let handle = try FileHandle(forWritingTo: url)
        var row = 0
        while row < matrix.rows {
            let count = min(64, matrix.rows - row)
            var batch = Data(count: count * Vectors.quantizedRowBytes)
            batch.withUnsafeMutableBytes { buffer in
                guard let base = buffer.baseAddress else { return }
                for item in 0..<count {
                    Vectors.packQuantizedHalfRow(matrix.halves + (row + item) * Vectors.dimension,
                                                 into: base + item * Vectors.quantizedRowBytes)
                }
            }
            try handle.write(contentsOf: batch)
            row += count
        }
        handle.synchronizeFile()
        try handle.close()
    }

    private static func writeRaw(_ data: Data, to url: URL) throws {
        guard FileManager.default.createFile(atPath: url.path, contents: nil) else {
            throw Database.Failure(message: "cannot create vector store")
        }
        let handle = try FileHandle(forWritingTo: url)
        try handle.write(contentsOf: data)
        handle.synchronizeFile()
        try handle.close()
    }

    private static func nextEpoch(in store: IndexStore) -> Int64 {
        var next = (intMeta(store, "vector_store_epoch") ?? -1) + 1
        let stem = stem(of: store)
        for name in (try? FileManager.default.contentsOfDirectory(atPath: store.directory.path)) ?? [] {
            guard let parsed = parseEpoch(name, stem: stem) else { continue }
            next = max(next, parsed + 1)
        }
        return next
    }

    private static func parseEpoch(_ name: String, stem: String) -> Int64? {
        let prefix = "\(stem).vstore-"
        guard name.hasPrefix(prefix), name.hasSuffix(".meta") || name.hasSuffix(".f16") || name.hasSuffix(".i8") else { return nil }
        var rest = String(name.dropFirst(prefix.count))
        if let temporary = rest.range(of: ".tmp-") { rest = String(rest[..<temporary.lowerBound]) }
        rest = rest.replacingOccurrences(of: ".meta", with: "").replacingOccurrences(of: ".f16", with: "")
            .replacingOccurrences(of: ".i8", with: "")
        guard let separator = rest.range(of: "-e") else { return nil }
        let id = rest[..<separator.lowerBound]
        let epoch = rest[separator.upperBound...]
        guard id.count == 32, id.allSatisfy(\.isHexDigit), !epoch.isEmpty, epoch.allSatisfy(\.isNumber) else { return nil }
        return Int64(epoch)
    }

    private static func appendLE(_ value: UInt64, to data: inout Data, bytes: Int = 8) {
        var little = value.littleEndian
        withUnsafeBytes(of: &little) { data.append(contentsOf: $0.prefix(bytes)) }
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

    static func currentEpoch(in store: IndexStore) -> Int64? {
        intMeta(store, "vector_store_epoch")
    }

    /// Versioned epochs make compaction safe beside a search process that still maps the old file, including on
    /// Windows. Cleanup is exact-name only; a locked old epoch is simply retried at the next compaction.
    static func cleanOldFiles(in store: IndexStore, keepingEpoch epoch: Int64? = nil) {
        let stem = stem(of: store)
        let current = (try? store.vectorCacheID()).flatMap { id in
            epoch.map { paths(for: store, epoch: $0, id: id) }
        }
        for name in (try? FileManager.default.contentsOfDirectory(atPath: store.directory.path)) ?? [] {
            guard parseEpoch(name, stem: stem) != nil,
                  name != current?.meta.lastPathComponent, name != current?.matrix.lastPathComponent,
                  name != current?.quantized.lastPathComponent
            else { continue }
            let url = store.directory.appendingPathComponent(name)
            guard (try? FileManager.default.attributesOfItem(atPath: url.path)[.type] as? FileAttributeType) == .typeRegular
            else { continue }
            if name.contains(".tmp-") {
                let modified = (try? FileManager.default.attributesOfItem(atPath: url.path)[.modificationDate] as? Date) ?? nil
                guard let modified, modified.timeIntervalSinceNow < -3600 else { continue }
            }
            try? FileManager.default.removeItem(at: url)
        }
    }

    static func removeAll(for file: URL) {
        let directory = file.deletingLastPathComponent()
        let stem = file.deletingPathExtension().lastPathComponent
        for name in (try? FileManager.default.contentsOfDirectory(atPath: directory.path)) ?? [] {
            guard parseEpoch(name, stem: stem) != nil else { continue }
            let url = directory.appendingPathComponent(name)
            guard (try? FileManager.default.attributesOfItem(atPath: url.path)[.type] as? FileAttributeType) == .typeRegular
            else { continue }
            try? FileManager.default.removeItem(at: url)
        }
    }
}
