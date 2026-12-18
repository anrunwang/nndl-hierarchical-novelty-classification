# Hierarchical novelty classification

**Anthony Wang · COMS 4776, Neural Networks and Deep Learning · Fall 2026**
[Experiment report](REPORT.md) · [Evaluation results](REPORT.md#511-baseline-max-softmax-thresholding-reported-on-group-b-2026-12-16)

> [!IMPORTANT]
> **TL;DR** · An unfamiliar dog breed and an unfamiliar kind of animal need different predictions. This model can label an image as a dog while rejecting its breed, or reject both labels. On the course leaderboard, the final model reached **91.98% superclass accuracy** and **91.59% subclass accuracy** across 11,180 images.

1. **Classify.** Train a linear probe and fine-tune a DINOv2 ViT-B/14 backbone. Sum subclass probabilities to choose among birds, dogs and reptiles. Within that group, select the most probable subclass.
2. **Score novelty.** Reconstruct the image features with a class-conditioned autoencoder. A high minimum error across all classes signals an unfamiliar animal. A high minimum within the predicted group signals an unfamiliar subclass.
3. **Decide.** Fit extreme-value thresholds using out-of-fold reconstruction errors. If the first threshold is exceeded, output novel labels at both levels. If only the second is exceeded, keep the superclass and mark the subclass novel.

## Getting started

Install the locked dependencies with uv and Python 3.11 or 3.12. Report verification and the following smoke tests run on CPU.

```bash
uv sync --locked
uv run python scripts/make_report_tables.py --check
uv run pytest -q tests/test_prediction_precision.py
```

### Prepare the competition data

The repository includes the class mappings and seed-0 split manifest. Place your course copies of `train_data.csv`, `example_test_predictions.csv`, `train_images.zip` and `test_images.zip` in `data/`, then run the following commands. The full offline suite uses these inputs.

```bash
bash scripts/prepare_data.sh
uv run pytest -q -m 'not net and not gpu'
```

To use an external directory, set `NNDL_DATA` to its absolute path and place the supplied mappings and split manifest alongside the course inputs.

### Train the final model

Use a CUDA-capable GPU and allow the first run to download pretrained weights. From a fresh checkout, this command uses the recorded final probe weight decay of 0.001. A previous probe sweep in `outputs/results/probes.json` overrides that default.

```bash
uv run python scripts/run_finetune.py \
  --backbone dinov2_vit_b14 --method lpft --space final --seed 0 \
  --backbone-lr 3e-5 --epochs 20 --aug --dropout 0.75 \
  --jitter 1 --gray 0.1 --p-u-super 0.001 --p-u-sub 0.4 --no-wandb
```

The runner caches backbone features, trains the classifier, fits the novelty model and writes holdout metrics under `outputs/runs/`. The submission ending in `_tuned_pu0.001_sub0.4.csv` under `outputs/submissions/` uses the final thresholds. The report provides commands for the 72-class development split, held-out superclass rotations and threshold sweeps. [Experiment protocol](REPORT.md#2-task-and-data)

## Results

| Course leaderboard entry | Superclass accuracy | Subclass accuracy | Known subclass accuracy | Novel subclass accuracy |
|---|---:|---:|---:|---:|
| C2AE + EVT, first submission | 90.29% | **91.99%** | **77.49%** | 95.91% |
| C2AE + EVT, final submission | **91.98%** | 91.59% | 74.25% | **96.27%** |
| Max-softmax, same final classifier | 90.89% | 90.16% | 69.29% | 95.80% |

Colour augmentation and the retuned thresholds improved superclass accuracy over the first submission. Known subclass accuracy fell by 3.24 percentage points. The max-softmax row isolates the choice of novelty scoring and calibration on the final classifier. [Run comparisons and per-group measurements](REPORT.md#511-baseline-max-softmax-thresholding-reported-on-group-b-2026-12-16)

## Acknowledgments

The final classifier uses DINOv2 features. The novelty detector adapts the class-conditioned autoencoder of Oza and Patel to those features. The experiment also compares CLIP and supervised ViT backbones. [Models and training](REPORT.md#3-models-and-training)
