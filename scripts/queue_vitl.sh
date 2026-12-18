#!/usr/bin/env bash
# DINOv2 ViT-L/14 (user, 2026-12-13) through the same procedure as the ViT-B backbones:
#   1. linear probes on cached features (3 seeds, 3 rotations), as run_probes.py does for every backbone;
#   2. S1: full fine-tuning and LP-FT at backbone LR 3e-5, 10 epochs, seeds 0 and 1, plus one rotation each;
#   3. the final recipe's cell (LP-FT, aug, dropout 0.75, 20 epochs) at seeds 0 and 1, comparable with ViT-B.
# Batch size stays 64 as for ViT-B; if one training step does not fit in memory, gradient checkpointing is
# turned on (same updates, recomputed activations). Starts after the final-recipe rotation queue.
set -uo pipefail
cd "$(dirname "$0")/.."
LOG=outputs/logs/vitl
mkdir -p "$LOG"
until grep -q "queue finished" outputs/logs/queue_final.log 2>/dev/null; do sleep 30; done
BB=dinov2_vit_l14
ROT=$(python3 -c "import json;print(json.load(open('data/splits.json'))['s1_rotation_super'])")

GC=""
if ! uv run python - > "$LOG/memory_check.log" 2>&1 <<'PY'
import torch
from nndl.backbones import build_backbone
m = build_backbone("dinov2_vit_l14").cuda().train()
opt = torch.optim.AdamW(m.parameters(), lr=1e-5)
x = torch.randn(64, 3, 196, 196, device="cuda")
for _ in range(2):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss = m(x).float().pow(2).mean()
    loss.backward(); opt.step(); opt.zero_grad(set_to_none=True)
print("peak GiB", torch.cuda.max_memory_allocated() / 2**30)
PY
then GC="--grad-checkpointing"; fi
echo "$(date '+%F %T') memory check: $(tail -1 $LOG/memory_check.log) -> ${GC:-no checkpointing}"

run() {  # group, then run_finetune.py arguments
  local group=$1; shift
  local tag; tag=$(echo "$*" | tr ' :' '__' | tr -d '-')
  echo "$(date '+%F %T') start $group $*"
  if uv run python scripts/run_finetune.py --group "$group" --resume $GC "$@" > "$LOG/$tag.log" 2>&1; then
    echo "$(date '+%F %T') done  $group $*"
  else
    echo "$(date '+%F %T') FAILED $group $* (see $LOG/$tag.log)"
  fi
}

echo "$(date '+%F %T') start probes"
if uv run python scripts/run_probes.py --backbones $BB > "$LOG/probes.log" 2>&1; then
  echo "$(date '+%F %T') done  probes"
else
  echo "$(date '+%F %T') FAILED probes (see $LOG/probes.log)"
fi
for seed in 0 1; do
  run s1-ft   --backbone $BB --method full --seed $seed
  run s1-lpft --backbone $BB --method lpft --seed $seed
done
for m in full lpft; do
  run s1-rotation --backbone $BB --method $m --seed 0 --space rotation:$ROT
done
for seed in 0 1; do
  run vitl-final-cell --backbone $BB --method lpft --seed $seed --epochs 20 --aug --dropout 0.75
done
echo "$(date '+%F %T') queue finished"
