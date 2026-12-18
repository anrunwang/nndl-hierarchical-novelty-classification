#!/usr/bin/env bash
# Unzip data/*_images.zip into data/ (or $NNDL_DATA), skipping macOS metadata.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEST="${NNDL_DATA:-$ROOT/data}"
for split in train test; do
  if [ -d "$DEST/${split}_images" ]; then
    echo "$DEST/${split}_images exists, skipping"
  else
    unzip -q "$DEST/${split}_images.zip" -x '__MACOSX/*' -d "$DEST"
  fi
  echo "$split: $(find "$DEST/${split}_images" -name '*.jpg' | wc -l | tr -d ' ') images"
done
