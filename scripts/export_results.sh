#!/usr/bin/env bash
# Copy the small result tables from outputs/results (gitignored) into the tracked results/ folder.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
for f in outputs/results/*.csv outputs/results/*.json; do
  case "$(basename "$f")" in *_partial_old.csv) continue ;; esac
  cp "$f" results/
done
ls -la results
