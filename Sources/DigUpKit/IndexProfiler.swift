import Foundation

/// Optional indexing timing breakdown for benchmark builds. Disabled unless DIGUP_INDEX_PROFILE names an output file;
/// when enabled, operation time is summed by name and written as JSON at the end of the helper.
public enum IndexProfiler {
    private struct Totals: Codable {
        var seconds: Double
        var count: Int
    }

    private static let output = ProcessInfo.processInfo.environment["DIGUP_INDEX_PROFILE"]
    private static let lock = NSLock()
    nonisolated(unsafe) private static var totals: [String: (seconds: Double, count: Int)] = [:]

    private static var enabled: Bool { output?.isEmpty == false }

    public static func measure<T>(_ name: String, _ body: () throws -> T) rethrows -> T {
        guard enabled else { return try body() }
        let started = Date()
        do {
            let result = try body()
            add(name, seconds: Date().timeIntervalSince(started))
            return result
        } catch {
            add(name, seconds: Date().timeIntervalSince(started))
            throw error
        }
    }

    public static func add(_ name: String, seconds: Double) {
        guard enabled, seconds > 0 else { return }
        lock.lock()
        let current = totals[name] ?? (0, 0)
        totals[name] = (current.seconds + seconds, current.count + 1)
        lock.unlock()
    }

    public static func write() {
        guard enabled, let output else { return }
        lock.lock()
        let snapshot = totals.mapValues { Totals(seconds: $0.seconds, count: $0.count) }
        lock.unlock()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        guard let data = try? encoder.encode(snapshot) else { return }
        try? data.write(to: URL(fileURLWithPath: output), options: .atomic)
    }
}
