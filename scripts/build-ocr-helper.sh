#!/bin/bash
# Builds digup-ocr, the local RapidOCR helper shared by macOS, Windows and Linux. The helper is Rust because
# simd-paddle-ocr-rs runs PP-OCRv6 without a .NET or ONNX Runtime dependency. Output: Vendor/ocr-helper/bin/.
set -euo pipefail
cd "$(dirname "$0")/.."

(cd ocr-helper && cargo build --release --locked)

out=Vendor/ocr-helper/bin
mkdir -p "$out"
if [[ -f ocr-helper/target/release/digup-ocr.exe ]]; then
  cp ocr-helper/target/release/digup-ocr.exe "$out/"
else
  cp ocr-helper/target/release/digup-ocr "$out/"
fi
ls -lh "$out"/digup-ocr* | cat
