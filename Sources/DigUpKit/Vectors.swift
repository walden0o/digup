#if canImport(CryptoKit)
import CryptoKit
#endif
import CSimdMath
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

    /// Bytes of one persistent SQ8 row: the signed quantized vector, its little-endian float32 scale, and padding
    /// to a 32-byte row boundary so every AVX row starts with the same alignment.
    static let quantizedRowBytes = ((dimension * MemoryLayout<Int8>.stride + MemoryLayout<UInt32>.stride) + 31) / 32 * 32

    /// Writes one persistent SQ8 row as quantized bytes plus explicit little-endian scale bytes.
    static func packQuantizedHalfRow(_ source: UnsafePointer<Float16>, into destination: UnsafeMutableRawPointer) {
        if digup_quantize_half_row_packed(UnsafeRawPointer(source), destination.assumingMemoryBound(to: Int8.self),
                                          dimension) != 0 {
            return
        }
        let bytes = destination.assumingMemoryBound(to: Int8.self)
        var peak: Float = 0
        for index in 0..<dimension { peak = max(peak, abs(Float(source[index]))) }
        let scale = peak > 0 ? peak / 127 : 0
        for index in 0..<dimension {
            let quantized = scale > 0 ? (Float(source[index]) / scale).rounded() : 0
            bytes[index] = Int8(max(-127, min(127, quantized)))
        }
        writeQuantizedScale(scale, into: destination)
    }

    private static func writeQuantizedScale(_ scale: Float, into destination: UnsafeMutableRawPointer) {
        let bits = scale.bitPattern
        for byte in 0..<MemoryLayout<UInt32>.stride {
            destination.storeBytes(of: UInt8((bits >> UInt32(byte * 8)) & 0xff), toByteOffset: dimension + byte,
                                   as: UInt8.self)
        }
    }

    /// Packs one float16 data blob without rebinding its potentially unaligned bytes. Every supported target is
    /// little-endian, as is the persisted vector format.
    static func packQuantizedHalfVectorData(_ source: Data, into destination: UnsafeMutableRawPointer) {
        precondition(source.count == dimension * MemoryLayout<Float16>.stride)
        var simdDidRun = false
        source.withUnsafeBytes { buffer in
            if let base = buffer.baseAddress {
                simdDidRun = digup_quantize_half_row_packed(base, destination.assumingMemoryBound(to: Int8.self),
                                                            dimension) != 0
            }
        }
        guard !simdDidRun else { return }
        var scale: Float = 0
        source.withUnsafeBytes { buffer in
            var peak: Float = 0
            for index in 0..<dimension {
                let bits = buffer.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self)
                peak = max(peak, abs(Float(Float16(bitPattern: bits))))
            }
            scale = peak > 0 ? peak / 127 : 0
            let bytes = destination.assumingMemoryBound(to: Int8.self)
            for index in 0..<dimension {
                let bits = buffer.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self)
                let value = Float(Float16(bitPattern: bits))
                bytes[index] = scale > 0 ? Int8(max(-127, min(127, (value / scale).rounded()))) : 0
            }
        }
        writeQuantizedScale(scale, into: destination)
    }

    /// Keeps `scores[i]` as the maximum approximate dot against a small group of signed SQ8 queries. Persistent
    /// rows use signed SQ8 at ±127; queries are limited to ±63 so the unsigned/signed AVX2 pair sum fits in int16.
    static func scoresMaximum(ofInt8 rows: UnsafePointer<Int8>, count: Int,
                              queries: UnsafePointer<Int8>, querySums: UnsafePointer<Int32>,
                              queryScales: UnsafePointer<Float>, queryCount: Int,
                              into scores: UnsafeMutablePointer<Float>) {
        _ = digup_scores_int8_max(rows, count, Vectors.quantizedRowBytes, queries, queryCount, querySums,
                                  queryScales, scores, Vectors.dimension)
    }

    /// Queries use signed six-bit integers. The coarse scan only chooses candidates: limiting the query to 63 keeps
    /// the unsigned/signed AVX2 pair sum inside int16, and the fp16 rerank restores exact ordering.
    static func quantizedQuery(_ query: ArraySlice<Float>) -> (values: [Int8], scale: Float, sum: Int32) {
        let peak = query.reduce(0) { max($0, abs($1)) }
        guard peak > 0 else { return (Array(repeating: 0, count: query.count), 0, 0) }
        let scale = peak / 63
        let values = query.map { value -> Int8 in
            let quantized = (value / scale).rounded()
            return Int8(max(-63, min(63, quantized)))
        }
        return (values, scale, values.reduce(0) { $0 + Int32($1) })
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

/// A read-only memory-mapped byte file. Used for the persistent SQ8 matrix, whose row layout is not the float16
/// layout of `VectorStorage`.
final class MappedBytes {
    let bytes: Int
    let raw: UnsafeRawPointer
    #if os(Windows)
    private let fileHandle: HANDLE?
    private let mappingHandle: HANDLE?
    #endif

    init?(mappingFile path: String, bytes needed: Int, exactSize: Bool = true) {
        guard needed > 0 else { return nil }
        bytes = needed
        #if os(Windows)
        let native = path.replacingOccurrences(of: "/", with: "\\")
        let file = native.withCString(encodedAs: UTF16.self) {
            CreateFileW($0, DWORD(GENERIC_READ), DWORD(FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE), nil,
                        DWORD(OPEN_EXISTING), DWORD(FILE_ATTRIBUTE_NORMAL), nil)
        }
        guard let file, file != INVALID_HANDLE_VALUE else { return nil }
        var size = LARGE_INTEGER()
        guard GetFileSizeEx(file, &size), exactSize ? size.QuadPart == Int64(needed) : size.QuadPart >= Int64(needed),
              let mapping = CreateFileMappingW(file, nil, DWORD(PAGE_READONLY), 0, 0, nil)
        else {
            CloseHandle(file)
            return nil
        }
        guard let view = MapViewOfFile(mapping, DWORD(FILE_MAP_READ), 0, 0, SIZE_T(needed)) else {
            CloseHandle(mapping)
            CloseHandle(file)
            return nil
        }
        raw = UnsafeRawPointer(view)
        fileHandle = file
        mappingHandle = mapping
        #else
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else { return nil }
        var info = stat()
        guard fstat(fd, &info) == 0,
              exactSize ? Int64(info.st_size) == Int64(needed) : Int64(info.st_size) >= Int64(needed) else {
            close(fd)
            return nil
        }
        guard let view = mmap(nil, needed, PROT_READ, MAP_PRIVATE, fd, 0), view != MAP_FAILED else {
            close(fd)
            return nil
        }
        close(fd)
        raw = UnsafeRawPointer(view)
        #endif
    }

    var int8s: UnsafePointer<Int8> { raw.assumingMemoryBound(to: Int8.self) }

    deinit {
        #if os(Windows)
        UnmapViewOfFile(UnsafeMutableRawPointer(mutating: raw))
        if let mappingHandle { CloseHandle(mappingHandle) }
        if let fileHandle { CloseHandle(fileHandle) }
        #else
        munmap(UnsafeMutableRawPointer(mutating: raw), bytes)
        #endif
    }
}
