#!/usr/bin/env python3
"""Regenerate Sources/DigUpKit/ChineseLexicon.swift from jieba's dictionary."""

import base64
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE = "https://raw.githubusercontent.com/fxsjy/jieba/master/jieba/dict.txt"
OUT = ROOT / "Sources/DigUpKit/ChineseLexicon.swift"


def varint(number):
    out = bytearray()
    while True:
        byte = number & 0x7F
        number >>= 7
        out.append(byte | (0x80 if number else 0))
        if not number:
            return bytes(out)


rows = []
for line in urllib.request.urlopen(SOURCE, timeout=30).read().decode("utf-8").splitlines():
    parts = line.split()
    if len(parts) < 2 or not parts[1].isdigit():
        continue
    word, frequency = parts[0], int(parts[1])
    part_of_speech = parts[2] if len(parts) > 2 else ""
    # Two-character frequency-3 words keep common compounds such as 退租. Longer words need frequency 10:
    # jieba's low-frequency tail contains many accidental name fragments. Proper nouns are deliberately left out;
    # retrieval finds those by the tokenizer's overlapping-bigram fallback instead.
    proper = part_of_speech.startswith(("nr", "ns", "nt", "nz"))
    if len(word) <= 8 and not proper and (
        len(word) == 1 and frequency >= 4
        or len(word) == 2 and frequency >= 3
        or len(word) >= 3 and frequency >= 10
    ):
        rows.append((word, frequency))

rows.sort()
packed = bytearray()
previous = b""
for word, frequency in rows:
    encoded = word.encode("utf-8")
    shared = 0
    while shared < min(len(encoded), len(previous)) and encoded[shared] == previous[shared]:
        shared += 1
    packed += varint(shared)
    packed += varint(len(encoded) - shared)
    packed += encoded[shared:]
    packed += varint(frequency)
    previous = encoded

blob = base64.b64encode(packed).decode("ascii")
lines = [blob[index:index + 100] for index in range(0, len(blob), 100)]
total = sum(frequency for _, frequency in rows)
header = '''// Generated from jieba's dict.txt (MIT): word frequencies for deterministic Chinese query segmentation.
// Source: https://github.com/fxsjy/jieba/blob/master/jieba/dict.txt
// Regenerate with scripts/generate-chinese-lexicon.py. The blob is front-compressed sorted UTF-8 entries:
// shared-prefix byte count, suffix byte count, suffix bytes and frequency, each count as a varint.

import Foundation

enum ChineseLexicon {
    static let totalFrequency = @TOTAL@

    static let frequencies: [String: Int] = decode()

    private static func decode() -> [String: Int] {
        guard let data = Data(base64Encoded: packed, options: .ignoreUnknownCharacters) else {
            fatalError("invalid generated Chinese lexicon")
        }
        var frequencies: [String: Int] = [:]
        frequencies.reserveCapacity(@COUNT@)
        var position = data.startIndex
        func byte() -> Int {
            let value = Int(data[position])
            position = data.index(after: position)
            return value
        }
        func integer() -> Int {
            var value = 0, shift = 0
            while true {
                let piece = byte()
                value |= (piece & 0x7f) << shift
                if piece & 0x80 == 0 { return value }
                shift += 7
            }
        }
        var previous: [UInt8] = []
        while position < data.endIndex {
            let shared = integer()
            let suffixCount = integer()
            guard shared <= previous.count, position + suffixCount <= data.endIndex else {
                fatalError("corrupt generated Chinese lexicon")
            }
            let suffix = data[position..<position + suffixCount]
            position += suffixCount
            let wordBytes = Array(previous.prefix(shared)) + Array(suffix)
            frequencies[String(decoding: wordBytes, as: UTF8.self)] = integer()
            previous = wordBytes
        }
        return frequencies
    }

    private static let packed = """
'''.replace('@TOTAL@', str(total)).replace('@COUNT@', str(len(rows)))

with OUT.open("w", encoding="utf-8") as out:
    out.write(header)
    out.write("\n".join(lines))
    out.write('\n"""\n}\n')

print(f"{OUT}: {len(rows)} entries, {len(packed)} packed bytes, {len(blob)} base64 bytes")
