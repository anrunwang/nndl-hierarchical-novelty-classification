#!/usr/bin/env bash
# Colour jitter (brightness / saturation / hue) and random greyscale on the final recipe (user, 2026-12-13).
# Each cell is the final recipe (LP-FT DINOv2 ViT-B/14, aug, dropout 0.75, LR 3e-5, 20 epochs) plus --jitter K and
# --gray P: main space at seeds 0 and 1, then the recipe's own three rotations at seed 0, as for the final recipe.
#   scripts/queue_cj.sh <group> <K>:<P> [<K>:<P> ...]
#   e.g. scripts/queue_cj.sh cj-strength 0.5:0 1:0 2:0      (jitter strength, greyscale off)
#        scripts/queue_cj.sh cj-gray 1:0.05 1:0.1 1:0.2     (greyscale probability at the chosen strength)
# Runs resume from their last checkpoint and finished runs are skipped, so the queue can be restarted.
set -uo pipefail
cd "$(dirname "$0")/.."
GROUP=$1; shift
LOG=outputs/logs/$GROUP
mkdir -p "$LOG"
RECIPE="--backbone dinov2_vit_b14 --method lpft --epochs 20 --aug --dropout 0.75"

run() {  # group, then run_finetune.py arguments
  local group=$1; shift
  local tag; tag=$(echo "$*" | tr ' :' '__' | tr -d '-')
  echo "$(date '+%F %T') start $group $*"
  if uv run python scripts/run_finetune.py --group "$group" --resume $RECIPE "$@" > "$LOG/$tag.log" 2>&1; then
    echo "$(date '+%F %T') done  $group $*"
  else
    echo "$(date '+%F %T') FAILED $group $* (see $LOG/$tag.log)"
  fi
}

for cell in "$@"; do
  k=${cell%%:*}; p=${cell##*:}
  for seed in 0 1; do
    run "$GROUP" --seed $seed --jitter "$k" --gray "$p"
  done
  for s in 0 1 2; do
    run "$GROUP-rotation" --seed 0 --jitter "$k" --gray "$p" --space rotation:$s
  done
done
echo "$(date '+%F %T') queue finished"
