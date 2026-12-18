#!/usr/bin/env bash
# S2 regularisation queue: augmentation on/off x dropout on/off on LP-FT, for CLIP and DINOv2.
# 20 epochs (the guide's 20-30); the aug-off/dropout-off cell is rerun at 20 epochs so all four cells
# train equally long (the S1 models ran 10). Dropout 0.5 on the standardised feature before the head
# (the guide gives no rate). Seed 0 of every cell runs first, then seed 1.
# Runs resume from their last checkpoint and finished runs are skipped, so the queue can be restarted.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=outputs/logs/s2
mkdir -p "$LOG"
EPOCHS=${EPOCHS:-20}
DROPOUT=${DROPOUT:-0.5}

run() {  # group, then run_finetune.py arguments
  local group=$1; shift
  local tag; tag=$(echo "$*" | tr ' :' '__' | tr -d '-')
  echo "$(date '+%F %T') start $group $*"
  if uv run python scripts/run_finetune.py --group "$group" --resume "$@" > "$LOG/$tag.log" 2>&1; then
    echo "$(date '+%F %T') done  $group $*"
  else
    echo "$(date '+%F %T') FAILED $group $* (see $LOG/$tag.log)"
  fi
}

for seed in 0 1; do
  for bb in clip_vit_b16 dinov2_vit_b14; do
    run s2 --backbone $bb --method lpft --seed $seed --epochs $EPOCHS
    run s2 --backbone $bb --method lpft --seed $seed --epochs $EPOCHS --aug
    run s2 --backbone $bb --method lpft --seed $seed --epochs $EPOCHS --dropout $DROPOUT
    run s2 --backbone $bb --method lpft --seed $seed --epochs $EPOCHS --aug --dropout $DROPOUT
  done
done
echo "$(date '+%F %T') queue finished"
