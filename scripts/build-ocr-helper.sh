#!/bin/bash
# Builds digup-ocr, the local RapidOCR helper shared by macOS, Windows and Linux. The helper is Rust because
# simd-paddle-ocr-rs runs PP-OCRv6 without a .NET or ONNX Runtime dependency. Output: Vendor/ocr-helper/bin/.
# On macOS, MACOS_ARCH=x86_64 or arm64 chooses the machine the binary is for (useful when cross-building on Apple silicon).
set -euo pipefail
cd "$(dirname "$0")/.."

target=()
binary=ocr-helper/target/release/digup-ocr
if [[ $(uname -s) == Darwin && -n "${MACOS_ARCH:-}" ]]; then
  case "$MACOS_ARCH" in
    arm64) triple=aarch64-apple-darwin ;;
    x86_64) triple=x86_64-apple-darwin ;;
    *) echo "MACOS_ARCH must be arm64 or x86_64, not $MACOS_ARCH" >&2; exit 1 ;;
  esac
  # rustup selects the pinned nightly only inside ocr-helper/; at the repo root it would install/check the target for the default toolchain.
  if ! (cd ocr-helper && rustup target list --installed 2>/dev/null | grep -qx "$triple"); then
    (cd ocr-helper && rustup target add "$triple")
  fi
  target=(--target "$triple")
  binary="ocr-helper/target/$triple/release/digup-ocr"
fi

if ((${#target[@]})); then
  (cd ocr-helper && cargo build --release --locked "${target[@]}")
else
  # Bash 3.2 (still /bin/bash on macOS) treats expanding an empty array under `set -u` as unbound.
  (cd ocr-helper && cargo build --release --locked)
fi

out=Vendor/ocr-helper/bin
mkdir -p "$out"
if [[ -f ocr-helper/target/release/digup-ocr.exe ]]; then
  cp ocr-helper/target/release/digup-ocr.exe "$out/"
else
  cp "$binary" "$out/"
fi
ls -lh "$out"/digup-ocr* | cat
