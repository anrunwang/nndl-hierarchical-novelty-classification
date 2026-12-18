#!/usr/bin/env bash
# Final recipe (user, 2026-12-12): LP-FT DINOv2, aug, dropout 0.75, backbone LR 3e-5, 20 epochs, guide AE defaults.
# Runs the guide's three fine-tuned rotations for the final recipe (seed 0). Start it after the 87-class run.
# Runs resume from their last checkpoint and finished runs are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=outputs/logs/final
mkdir -p "$LOG"
RECIPE="--backbone dinov2_vit_b14 --method lpft --seed 0 --epochs 20 --aug --dropout 0.75"
for s in 0 1 2; do
  echo "$(date '+%F %T') start rotation $s"
  if uv run python scripts/run_finetune.py --group final-rotation --resume $RECIPE --space rotation:$s \
      > "$LOG/rotation$s.log" 2>&1; then
    echo "$(date '+%F %T') done  rotation $s"
  else
    echo "$(date '+%F %T') FAILED rotation $s (see $LOG/rotation$s.log)"
  fi
done
echo "$(date '+%F %T') queue finished"
