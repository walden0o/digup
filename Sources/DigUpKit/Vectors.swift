#if canImport(CryptoKit)
import CryptoKit
#endif
import Foundation
#if os(Windows)
import WinSDK
#elseif canImport(Darwin)
import Darwin
#elseif canImport(Glibc)
import Glibc
#endif

/// Public facts the developer CLI's synthetic-vector benchmark needs, without exposing the storage internals.
public enum VectorFormat {
    public static let dimension = Vectors.dimension
}

/// Vectors are stored as 768 × float16 (1.5 KB each), kept that way in memory too, and scored as float32.
enum Vectors {
    static let dimension = 768

    static func half(_ vector: [Float]) -> Data {
        let halves = vector.map { Float16($0) }
        return halves.withUnsafeBufferPointer { Data(buffer: $0) }
    }

    /// The stable key of one exact text embedding prompt. The version prefix makes a future prompt/template change
    /// unable to reuse vectors embedded for a different input.
    static func promptHash(_ prompt: String) -> String {
        hash("text-v1", prompt, Data())
    }

    /// The stable key of one exact non-text embedding input. `detail` carries what the bytes don't say (modality,
    /// segment kind and token budget), so the same picture embedded under another input contract can't be reused.
    static func inputHash(kind: String, detail: String, data: Data) -> String {
        hash("input-v1", kind + "\0" + detail, data)
    }

    private static func hash(_ version: String, _ text: String, _ data: Data) -> String {
        var sha = SHA256()
        sha.update(data: Data((version + "\0").utf8))
        sha.update(data: Data(text.utf8))
        // A text prompt's historical key ended at its text. Keep that exact digest so schema-16 rows written
        // before media inputs joined the cache still hit; only byte-bearing inputs need the separator.
        if !data.isEmpty {
            sha.update(data: Data([0]))
            sha.update(data: data)
        }
        return sha.finalize().map { String(format: "%02x", $0) }.joined()
    }

    /// Decodes one stored float16 vector back to float32. The conversion cost is tiny beside a model forward pass,
    /// and the result is bit-for-bit what the original row would have searched with.
    static func floats(fromHalfData data: Data) -> [Float]? {
        guard data.count == dimension * MemoryLayout<Float16>.stride else { return nil }
        let halves = UnsafeMutablePointer<Float16>.allocate(capacity: dimension)
        defer { halves.deallocate() }
        data.copyBytes(to: UnsafeMutableRawBufferPointer(start: halves, count: data.count))
        var result = [Float](repeating: 0, count: dimension)
        result.withUnsafeMutableBufferPointer { destination in
            floats(fromHalf: halves, count: dimension, to: destination.baseAddress!)
        }
        return result
    }
}

/// The vectors search scores, as stored (float16), plus room to turn `blockRows` of them into float32 at a time.
/// Half the memory of keeping float32 (70,000 vectors: 108 MB instead of 215) for ~2 ms more a query (2026-10-09).
///
/// It's mmap'd so that releasing it really frees it. Malloc keeps freed large blocks in its cache: a freed 60 MB matrix
/// (20k vectors) stayed in the app's footprint even after `malloc_zone_pressure_relief` (measured 2026-10-07), while
/// `munmap` returns it at once. (VirtualAlloc and VirtualFree on Windows.) The persistent vector cache maps a file
/// instead; search never writes the matrix, only the float32 conversion block.
final class VectorStorage {
    static let blockRows = 1024
    let rows: Int
    let halves: UnsafeMutablePointer<Float16>   // rows × dimension
    let block: UnsafeMutablePointer<Float>      // blockRows × dimension
    private let raw: UnsafeMutableRawPointer
    private let bytes: Int
    private let ownsBlock: Bool
    private let mappedFile: Bool
    #if os(Windows)
    private let fileHandle: HANDLE?
    private let mappingHandle: HANDLE?
    #endif

    init?(rows: Int) {
        guard rows > 0 else { return nil }
        let halfBytes = rows * Vectors.dimension * MemoryLayout<Float16>.stride
        let blockBytes = Self.blockRows * Vectors.dimension * MemoryLayout<Float>.stride
        bytes = halfBytes + blockBytes
        #if os(Windows)
        guard let raw = VirtualAlloc(nil, SIZE_T(bytes), DWORD(MEM_COMMIT | MEM_RESERVE), DWORD(PAGE_READWRITE))
        else { return nil }
        #else
        guard let raw = mmap(nil, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0), raw != MAP_FAILED
        else { return nil }
        #endif
        self.raw = raw
        self.rows = rows
        halves = raw.bindMemory(to: Float16.self, capacity: rows * Vectors.dimension)
        block = (raw + halfBytes).bindMemory(to: Float.self, capacity: Self.blockRows * Vectors.dimension)
        ownsBlock = false
        mappedFile = false
        #if os(Windows)
        fileHandle = nil
        mappingHandle = nil
        #endif
    }

    /// Maps a persistent float16 matrix read-only. The separate conversion block is normal writable memory.
    init?(mappingFile path: String, rows: Int, exactSize: Bool = true) {
        guard rows > 0 else { return nil }
        let halfBytes = rows * Vectors.dimension * MemoryLayout<Float16>.stride
        bytes = halfBytes
        #if os(Windows)
        let native = path.replacingOccurrences(of: "/", with: "\\")
        let file = native.withCString(encodedAs: UTF16.self) {
            CreateFileW($0, DWORD(GENERIC_READ), DWORD(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE), nil,
                        DWORD(OPEN_EXISTING), DWORD(FILE_ATTRIBUTE_NORMAL), nil)
        }
        guard let file, file != INVALID_HANDLE_VALUE else { return nil }
        var size = LARGE_INTEGER()
        guard GetFileSizeEx(file, &size), exactSize ? size.QuadPart == Int64(halfBytes) : size.QuadPart >= Int64(halfBytes),
              let mapping = CreateFileMappingW(file, nil, DWORD(PAGE_READONLY), 0, 0, nil)
        else {
            CloseHandle(file)
            return nil
        }
        guard let view = MapViewOfFile(mapping, DWORD(FILE_MAP_READ), 0, 0, exactSize ? 0 : SIZE_T(halfBytes)) else {
            CloseHandle(mapping)
            CloseHandle(file)
            return nil
        }
        raw = view
        fileHandle = file
        mappingHandle = mapping
        #else
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else { return nil }
        var info = stat()
        guard fstat(fd, &info) == 0, exactSize ? Int64(info.st_size) == Int64(halfBytes) : Int64(info.st_size) >= Int64(halfBytes) else {
            close(fd)
            return nil
        }
        guard let view = mmap(nil, halfBytes, PROT_READ, MAP_PRIVATE, fd, 0), view != MAP_FAILED else {
            close(fd)
            return nil
        }
        close(fd)
        raw = view
        #endif
        self.rows = rows
        halves = raw.bindMemory(to: Float16.self, capacity: rows * Vectors.dimension)
        block = UnsafeMutablePointer<Float>.allocate(capacity: Self.blockRows * Vectors.dimension)
        ownsBlock = true
        mappedFile = true
    }

    deinit {
        if mappedFile {
            #if os(Windows)
            UnmapViewOfFile(raw)
            if let mappingHandle { CloseHandle(mappingHandle) }
            if let fileHandle { CloseHandle(fileHandle) }
            #else
            munmap(raw, bytes)
            #endif
        } else {
            #if os(Windows)
            VirtualFree(raw, 0, DWORD(MEM_RELEASE))
            #else
            munmap(raw, bytes)
            #endif
        }
        if ownsBlock { block.deallocate() }
    }
}
