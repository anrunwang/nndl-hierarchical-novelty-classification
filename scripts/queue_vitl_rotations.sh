#!/usr/bin/env bash
# DINOv2 ViT-L/14 under the final recipe's procedure: the three fine-tuned rotations of the final cell (seed 0),
# so its p_u choice uses the same rotation evidence as ViT-B's final cell. Runs resume; finished runs are skipped.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=outputs/logs/vitl
mkdir -p "$LOG"
RECIPE="--backbone dinov2_vit_l14 --method lpft --seed 0 --epochs 20 --aug --dropout 0.75"
for s in 0 1 2; do
  echo "$(date '+%F %T') start rotation $s"
  if uv run python scripts/run_finetune.py --group vitl-final-rotation --resume $RECIPE --space rotation:$s \
      > "$LOG/final_rotation$s.log" 2>&1; then
    echo "$(date '+%F %T') done  rotation $s"
  else
    echo "$(date '+%F %T') FAILED rotation $s (see $LOG/final_rotation$s.log)"
  fi
done
echo "$(date '+%F %T') queue finished"
