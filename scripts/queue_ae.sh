#!/usr/bin/env bash
# Autoencoder sweeps (loss weights + architecture), run next to the fine-tuning queue. The fits are small MLPs on
# cached features (one CPU core each for the non-match sampler, little GPU), so two processes run at once.
#   1. seed 0, every variant, LP-FT CLIP and LP-FT DINOv2 (one process per model)
#   2. seed 1 for the top 2 variants of each sweep (plus base), ranked on group-A threshold-free measures
#   3. DINOv2 probe (three rotations): seed 0 every variant, then seed 1 for the same picks
# Finished (model, variant, seed) are skipped, so the queue can be restarted.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=outputs/logs/ae
mkdir -p "$LOG"

sweep() {  # log tag, then sweep_ae.py arguments
  local tag=$1; shift
  echo "$(date '+%F %T') start $tag: $*"
  if uv run python scripts/sweep_ae.py "$@" >> "$LOG/$tag.log" 2>&1; then
    echo "$(date '+%F %T') done  $tag"
  else
    echo "$(date '+%F %T') FAILED $tag (see $LOG/$tag.log)"
  fi
}

sweep clip_s0 --models lpft_clip_vit_b16 --seed 0 &
sweep dino_s0 --models lpft_dinov2_vit_b14 --seed 0 &
wait
sweep clip_s1 --models lpft_clip_vit_b16 --seed 1 --top 2 &
sweep dino_s1 --models lpft_dinov2_vit_b14 --seed 1 --top 2 &
wait
# DINOv2 probe: split the variants over two processes.
sweep probe_s0_a --models probe_dinov2_vit_b14 --seed 0 --variants base other_heavy other_only strong_nm sibling_heavy &
sweep probe_s0_b --models probe_dinov2_vit_b14 --seed 0 --variants h512_c64 h256_c32 h256_c128 h512_c128 h256_c64_l2 &
wait
sweep probe_s1 --models probe_dinov2_vit_b14 --seed 1 --top 2
echo "$(date '+%F %T') queue finished"
