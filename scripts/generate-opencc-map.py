#!/usr/bin/env python3
"""Regenerate Sources/DigUpKit/ChineseTraditionalMap.swift from OpenCC's TSCharacters.txt."""

import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = "https://raw.githubusercontent.com/BYVoid/OpenCC/master/data/dictionary/TSCharacters.txt"
OUT = ROOT / "Sources/DigUpKit/ChineseTraditionalMap.swift"

data = urllib.request.urlopen(SOURCE, timeout=20).read().decode("utf-8")
pairs = []
for line in data.splitlines():
    if not line or line.startswith("#") or "\t" not in line:
        continue
    key, values = line.split("\t", 1)
    value = values.split()[0]
    if key == value:
        continue
    if len(key) != 1 or len(value) != 1:
        raise ValueError(f"expected single-character mapping: {line!r}")
    pairs.append((key, value))

# One first/default candidate is itself a traditional variant (薴 → 苧 → 苎). Search normalization wants the
# final simplified spelling, not OpenCC's intermediate one-hop result.
defaults = dict(pairs)
def final(key):
    seen = set()
    value = key
    while value in defaults and value not in seen:
        seen.add(value)
        value = defaults[value]
    return value
pairs = [(ord(key), ord(final(key))) for key, _ in pairs]

pairs.sort()
if len(pairs) != len({key for key, _ in pairs}):
    raise ValueError("duplicate traditional characters")

with OUT.open("w", encoding="utf-8") as out:
    out.write("""// Generated from OpenCC's TSCharacters.txt (Apache-2.0): the first/default simplified form of each traditional
// single character. Source: https://github.com/BYVoid/OpenCC/blob/master/data/dictionary/TSCharacters.txt
// The table is data, not platform ICU behavior, so macOS, Linux and Windows normalize exactly the same way.
// Regenerate with scripts/generate-opencc-map.py.

/// OpenCC's single-character Traditional Chinese → Simplified Chinese map, packed as source << 32 | target and
/// sorted by source for binary search.
enum ChineseTraditionalMap {
    static func simplified(_ scalar: Unicode.Scalar) -> Unicode.Scalar {
        guard scalar.value >= 0x3400 else { return scalar }
        var low = 0, high = pairs.count
        while low < high {
            let middle = (low + high) / 2
            let source = UInt32(pairs[middle] >> 32)
            if scalar.value == source {
                return Unicode.Scalar(UInt32(pairs[middle] & 0xffff_ffff)) ?? scalar
            }
            if scalar.value < source { high = middle } else { low = middle + 1 }
        }
        return scalar
    }

    private static let pairs: [UInt64] = [
""")
    for index in range(0, len(pairs), 6):
        row = pairs[index:index + 6]
        out.write("        " + ", ".join(str((key << 32) | value) for key, value in row) + ",\n")
    out.write("    ]\n}\n")

print(f"{OUT}: {len(pairs)} changed mappings")
