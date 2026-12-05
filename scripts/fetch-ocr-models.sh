#!/bin/bash
# The local OCR model every platform shares: PP-OCRv6 Small, pinned and verified, in Vendor/ocr-models with the names
# simd-paddle-ocr-rs expects. Nothing is downloaded at runtime; this is a build/package step.
set -euo pipefail
cd "$(dirname "$0")/.."

PYTHON=python3
python3 -c 'import hashlib' 2>/dev/null || PYTHON=python
PINS=$("$PYTHON" -c 'import hashlib; print(hashlib.sha256(open("scripts/vendor-checksums.json", "rb").read()).hexdigest())')
STAMP="ocr-models-v1 $PINS"
if [[ "$(cat Vendor/ocr-models/VENDOR 2>/dev/null)" == "$STAMP" ]]; then exit 0; fi

T=$(mktemp -d)
trap 'rm -rf "$T"' EXIT
mkdir -p Vendor
download() {
  local name="$1" url="$2"
  curl --fail --silent --show-error --location --proto '=https' --proto-redir '=https' -o "$T/$name" "$url"
  "$PYTHON" - "$name" "$T/$name" <<'PY'
import hashlib, json, sys
name, path = sys.argv[1:]
with open('scripts/vendor-checksums.json') as pins:
    expected = json.load(pins)[name]
with open(path, 'rb') as source:
    digest = hashlib.file_digest(source, 'sha256').hexdigest() if hasattr(hashlib, 'file_digest') else hashlib.sha256(source.read()).hexdigest()
if digest != expected:
    sys.exit(f'SHA-256 mismatch for {name}: expected {expected}, got {digest}')
PY
}

echo "RapidOCR PP-OCRv6 small"
download PP-OCRv6_det_small.onnx \
  "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/det/PP-OCRv6_det_small.onnx"
download PP-OCRv6_rec_small.onnx \
  "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/onnx/PP-OCRv6/rec/PP-OCRv6_rec_small.onnx"
download ppocrv6_dict.txt \
  "https://www.modelscope.cn/models/RapidAI/RapidOCR/resolve/v3.10.0/paddle/PP-OCRv6/rec/PP-OCRv6_rec_small/ppocrv6_dict.txt"

rm -rf Vendor/ocr-models && mkdir -p Vendor/ocr-models
cp "$T/PP-OCRv6_det_small.onnx" Vendor/ocr-models/small_det.onnx
cp "$T/PP-OCRv6_rec_small.onnx" Vendor/ocr-models/small_rec.onnx
cp "$T/ppocrv6_dict.txt" Vendor/ocr-models/rec_keys.txt
echo "$STAMP" > Vendor/ocr-models/VENDOR
ls -lh Vendor/ocr-models/small_* Vendor/ocr-models/rec_keys.txt | cat
