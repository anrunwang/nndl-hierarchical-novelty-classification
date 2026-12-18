#!/usr/bin/env bash
# S1 fine-tuning queue, one run at a time. Every run resumes from its last checkpoint and finished
# runs are skipped, so the queue can simply be restarted after an interruption.
# Run after scripts/run_probes.py (LP-FT reads each backbone's chosen probe weight decay).
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=outputs/logs/s1
mkdir -p "$LOG"
ROT=$(python3 -c "import json;print(json.load(open('data/splits.json'))['s1_rotation_super'])")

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

# DINOv2 fine-tuning is the guide's "only if time allows" extension; the LR sweep stays on the two required backbones.
FT_BACKBONES="sup_vit_b16 clip_vit_b16 dinov2_vit_b14"
for seed in 0 1; do
  for bb in $FT_BACKBONES; do
    run s1-ft   --backbone $bb --method full --seed $seed
    run s1-lpft --backbone $bb --method lpft --seed $seed
  done
done
for bb in sup_vit_b16 clip_vit_b16; do
  for lr in 1e-5 1e-4; do
    run s1-lr --backbone $bb --method full --seed 0 --backbone-lr $lr
  done
done
for bb in $FT_BACKBONES; do
  for m in full lpft; do
    run s1-rotation --backbone $bb --method $m --seed 0 --space rotation:$ROT
  done
done
echo "$(date '+%F %T') queue finished"
