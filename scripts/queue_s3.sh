#!/usr/bin/env bash
# Conditional sweeps after S2 (NOTES.md), LP-FT, 20 epochs, augmentation on, both backbones, seeds 0 and 1.
# 1. Dropout rate: S2 showed dropout 0.5 raising tuned score A over aug alone in every seed on both backbones,
#    so rates 0.1, 0.25 and 0.75 are run beside 0.5 (0.75 because the gain from 0 to 0.5 gives no sign of a peak).
# 2. LP-FT backbone LR 1e-5 and 1e-4 on the S2 winner cell (aug + dropout 0.5); S1 swept LR for full FT only.
# Runs resume from their last checkpoint and finished runs are skipped, so the queue can be restarted.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=outputs/logs/s3
mkdir -p "$LOG"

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
    for rate in 0.1 0.25 0.75; do
      run s2-dropout --backbone $bb --method lpft --seed $seed --epochs 20 --aug --dropout $rate
    done
  done
done
echo "$(date '+%F %T') dropout sweep finished"
for seed in 0 1; do
  for bb in clip_vit_b16 dinov2_vit_b14; do
    for lr in 1e-5 1e-4; do
      run s2-lr --backbone $bb --method lpft --seed $seed --epochs 20 --aug --dropout 0.5 --backbone-lr $lr
    done
  done
done
echo "$(date '+%F %T') queue finished"
