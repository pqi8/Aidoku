#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
OUT_BIN="${AIDOKU_OCR_BIN:-/Users/pqi-mbp/aidoku-translation-train/bin/aidoku-ocr}"

mkdir -p "$(dirname "${OUT_BIN}")"

swiftc -O \
    -o "${OUT_BIN}" \
    -framework Foundation \
    -framework CoreGraphics \
    -framework ImageIO \
    -framework Vision \
    -framework NaturalLanguage \
    "${SCRIPT_DIR}/Shims.swift" \
    "${SCRIPT_DIR}/main.swift" \
    "${REPO_ROOT}/Aidoku/Core/Translation/OCR/ComicBubbleClusterer.swift" \
    "${REPO_ROOT}/Aidoku/Core/Translation/OCR/ComicLanguageDetector.swift" \
    "${REPO_ROOT}/Aidoku/Core/Translation/OCR/HangulTextFilter.swift"

echo "Built ${OUT_BIN}"
