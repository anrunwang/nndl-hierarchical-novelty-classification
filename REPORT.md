# Open-set hierarchical classification: final report

This report records the data splits, training recipes, threshold choices and submission results.
Run `uv run python scripts/make_report_tables.py --check` to verify the generated tables against the published measurements.

## Summary

- **Final model (current submission):** LP-FT DINOv2 ViT-B/14 (linear probe, then full fine-tuning at backbone LR
  3e-5), 20 epochs, dropout 0.75 on the head input, retrained on all 87 known sub-classes.
  - Augmentation: RandAugment-style plus colour jitter (k = 1: brightness 0.4, saturation 0.7, hue 0.015) and random
    greyscale (p 0.1).
  - Novelty comes from a feature-space class-conditioned autoencoder (C2AE) with EVT thresholds at p_u super 0.001 /
    p_u sub 0.4.
- **Held-out known images (630):** super-class accuracy 1.000, sub-class accuracy 0.837. No image is called a new
  animal and 15.7% are called a new breed.
- **Model selection (72-class space, group A):**
  - selection score 0.925 (0.926 on the untouched group B);
  - 0.918 / 0.927 for the same recipe without the colour augmentations;
  - 0.738 for the best recipe at the guide's thresholds (LP-FT CLIP, 10 epochs).
- **Baseline (§5.11):** max-softmax thresholding on the same model, with thresholds chosen on A + rotations by the
  same protocol, scores 0.914 [0.900, 0.928] on group B against 0.926 [0.914, 0.938] for ours. The paired Δ is
  −0.013 [−0.024, −0.001], and the loss is mostly at the sub-class level.
  - Group B stands in for the test set because submissions are limited and the test set is unlabelled.
  - Group B has no novel animals, only 6 unseen breeds and no test-set shift (caveats in §5.11).
- **Leaderboard (three submissions, all 87-class models; §5.11):**
  - **Current submission** (colour aug): super 91.98%, sub 91.59%.
  - **Max-softmax baseline on the same model:** super 90.89%, sub 90.16%. It is behind the current submission on all
    six leaderboard numbers. The largest gap is seen-breed sub-class accuracy (69.29 vs 74.25), the same weakness as
    on group B.
  - **First submission** (no colour aug): super 90.29%, sub 91.99%. It has the better sub-class numbers and the worse
    super-class numbers of the two C2AE models, so neither dominates.
  - **Course CLIP/B-32 baseline:** all three are far above it on unseen classes (super 94.7–95.8 vs 32.9, sub
    95.8–96.3 vs 0.2) and below it on seen super-classes (88.1–90.6 vs 99.1).
  - **Group-B caveats confirmed:** seen-breed sub-class accuracy on test is 9–11 points below each model's holdout,
    and new-animal detection (94.7–95.8%) is below the rotations' 98–100%.
- **What mattered most:**
  - *The super-class threshold.* The guide's p_u 0.28 called most unseen breeds a new animal. Choosing τ0 on group A
    and rotations raised the score by 0.11–0.25 on every model.
  - *Regularisation* (augmentation + dropout) added about 0.01–0.02. Colour jitter + greyscale added 0.007 on
    group A (both seeds above both baseline seeds), but the gain is not monotone in the greyscale rate (§5.9).
  - Autoencoder loss weights and architecture changed nothing beyond noise.
- **Open question:** test images reconstruct much worse than held-out known images (§5.7). Either the test set is
  mostly novel or it is shifted. On the leaderboard, every submission's seen-breed accuracy is 9–11 points below its
  holdout (§5.11), which points to at least some shift.

## 1. Final submission

### 1.1 Current: with colour jitter and random greyscale (2026-12-14)

- **File:** `outputs/submissions/final_cj_test_predictions.csv`, with a tracked copy at
  `results/submissions/final_cj_test_predictions.csv`.
  - It has 11,180 rows in the `image,superclass_index,subclass_index` format and passes `nndl.submission.check_csv`.
  - sha256: `d7851767b36790e3fe26ce54889d126fca4818f41e06e3977b59e9d8da8959ca`.
- **Model:** `outputs/runs/lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_gs0.1_final/`.
  - Recipe: the §1.2 recipe plus `--jitter 1 --gray 0.1`. Its LP-FT probe phase used weight decay 1e-3, not
    1e-4 (§3.2).
  - Priors p_u 0.001 / 0.4, tuned on the k = 1, p = 0.1 cell's 72-class models and rotations.
- **Predicted labels:**
  - super-class 0 / 1 / 2 / novel = 2,785 / 2,840 / 1,805 / 3,750;
  - 81.1% of test images are output as a novel sub-class.
- **Against the first submission:** it agrees on 95.4% of test super-class labels and 96.5% of sub-class labels.
- **Holdout sub-class accuracy is lower than the first model's** (0.837 vs 0.863). This is the sub-class prior
  alone, which was chosen on group A:
  - p_u sub 0.4 calls 15.7% of known images a new breed, against 12.9% at 0.3.
  - At 0.3 this model scores 0.867 with 12.5% called new, against the first model's 0.863 / 12.9%.
  - Closed-set sub-class accuracy is 0.987.
  - The holdout is reporting only and was not used to choose.
- **Leaderboard** (submitted as "model 2", 2026-12-14 15:57 ET; matched to this CSV by its write time, 15:05 ET):
  - super-class 91.98% (seen 90.62, unseen 95.41);
  - sub-class 91.59% (seen 74.25, unseen 96.27).
  - It has the best super-class accuracy of the three submissions; §5.11 compares them.

*Generated:* the model at three sets of priors (holdout = 630 known images, so "called novel" is the false-novel cost):

<!-- BEGIN table:final_cj -->
| Priors | p_u super / sub | τ0 | Holdout super acc | Holdout sub acc | Holdout called novel super | Holdout called novel sub | Test called novel super / sub (descriptive) | CSV format check |
|---|---|---|---|---|---|---|---|---|
| tuned (submitted) | 0.001 / 0.4 | 0.665 | 1.000 | 0.837 | 0.000 | 0.157 | 0.335 / 0.811 | passes |
| guide | 0.28 / 0.5 | 0.396 | 0.938 | 0.808 | 0.062 | 0.186 | 0.757 / 0.823 | passes |
| C2AE default | 0.5 / 0.5 | 0.374 | 0.903 | 0.808 | 0.097 | 0.186 | 0.783 / 0.823 | passes |
<!-- END table:final_cj -->

### 1.2 First submission: no colour augmentation (2026-12-13, kept)

- **File:** `outputs/submissions/final_test_predictions.csv`. It has 11,180 rows, one per test image, and passes
  `nndl.submission.check_csv`. sha256: `94abf40ed1addec376f7e87372100d0db404de9b097a24b415b58dbca9c6b09f`.
- **Model:** `outputs/runs/lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_final/` holds four files:
  - `model.pt`: backbone + head;
  - `novelty.pt`: feature standardisation, autoencoder and EVT tail fits;
  - `test_preds.npz`: test probabilities and autoencoder errors;
  - `results.json`.
- **Predicted labels:** super-class 0 / 1 / 2 / novel = 2,661 / 2,781 / 1,772 / 3,966. 80.2% of test images are
  output as a novel sub-class.
- **Leaderboard** (submitted as "model 1", 2026-12-13 12:15 ET; matched to this CSV by its write time, 12:04 ET):
  - super-class 90.29% (seen 88.13, unseen 95.76);
  - sub-class 91.99% (seen 77.49, unseen 95.91).
  - It has the best sub-class accuracy of the three submissions.

*Generated:* the first model at three sets of priors:

<!-- BEGIN table:final -->
| Priors | p_u super / sub | τ0 | Holdout super acc | Holdout sub acc | Holdout called novel super | Holdout called novel sub | Test called novel super / sub (descriptive) | CSV format check |
|---|---|---|---|---|---|---|---|---|
| tuned (first submission) | 0.002 / 0.3 | 0.659 | 1.000 | 0.863 | 0.000 | 0.129 | 0.355 / 0.802 | passes |
| guide | 0.28 / 0.5 | 0.399 | 0.929 | 0.800 | 0.071 | 0.192 | 0.771 / 0.822 | passes |
| C2AE default | 0.5 / 0.5 | 0.377 | 0.884 | 0.800 | 0.116 | 0.192 | 0.797 / 0.822 | passes |
<!-- END table:final -->

## 2. Task and data

- **Training data:** 6,288 images, 64×64, labelled with a super-class and a sub-class: bird (0) 1,850 images, dog (1)
  2,084, reptile (2) 2,354. Each super-class has 29 sub-classes, 87 in all; 39 sub-classes have about 100 images and
  48 have about 50.
- **Test data:** 11,180 unlabelled images. They may contain novel super-classes (output super 3, sub 87) and novel
  sub-classes of known super-classes (output sub 87).
- **Selection score** (`nndl.metrics.selection_score`): the mean of four numbers on a validation side:
  - seen super-class accuracy;
  - seen sub-class accuracy;
  - hidden-breed super-class accuracy;
  - the share of hidden-breed images output as novel sub-class.

### 2.1 Splits (`src/nndl/splits.py`, committed as `data/splits.json`)

Seed 0; splits hash `ba9c5fab417615327e161860af14c494bbe8361b56f77fe99a43ba674b364f34` (recorded in every run).

- **Hidden sub-classes,** standing in for novel breeds: 5 per super-class, 15 in all. The large/small mix is 1 / 4
  (bird), 2 / 3 (dog) and 3 / 2 (reptile) by size, drawn at random. Three per super-class go to group A and the rest
  to group B:
  - group A: sub-classes 19, 41, 51, 32, 37, 45, 58, 68, 71 (597 images);
  - group B: 20, 75, 38, 46, 50, 55 (449 images).
  - The main space therefore has 72 known sub-classes.
- **Seen validation:** 10% of every known sub-class, split into seen-val A (282 images) and seen-val B (243). The
  other 4,717 images train.
- **A and B:** A (seen-val A + hidden A) is the only side used for any choice. B (seen-val B + hidden B) is
  reporting only and was never tuned on.
- **Rotations:** for super-class s, train on the other two super-classes' training images and treat all of s as
  novel. These measure novel-super-class detection, which the selection score cannot see.

  | Rotation (held-out super) | Train | Seen-val | Novel |
  |---|---|---|---|
  | 0 (bird) | 3,322 | 370 | 1,850 |
  | 1 (dog) | 3,155 | 350 | 2,084 |
  | 2 (reptile) | 2,957 | 330 | 2,354 |

  S1 and the ViT-L S1 runs use rotation 0 only. Probes and both final-recipe cells use all three.
- **Final split:** 5,658 training images over all 87 sub-classes. The 630-image holdout is seen-val A + B plus 10% of
  every formerly hidden sub-class, all known classes.
- **Rules:**
  - Choices use group A and rotation models only.
  - No share of novel images in the test set is assumed anywhere. Test shares called novel are
    reported as descriptive only.

## 3. Models and training

### 3.1 Backbones (`src/nndl/backbones.py`)

| Backbone | Source | Input | Normalisation | Feature dim |
|---|---|---|---|---|
| Sup ViT-B/16 | torchvision `vit_b_16` IMAGENET1K_V1 | 224 | ImageNet | 768 |
| CLIP ViT-B/16 | open_clip `ViT-B-16-quickgelu` / openai (visual tower, no projection) | 224 | CLIP | 768 |
| DINOv2 ViT-B/14 | timm `vit_base_patch14_dinov2.lvd142m` | 196 | ImageNet | 768 |
| DINOv2 ViT-L/14 | timm `vit_large_patch14_dinov2.lvd142m` | 196 | ImageNet | 1,024 |

The 64×64 images are resized bicubically to the input size. The feature is the CLS token.

### 3.2 Classifier

- **Head:** a linear head on features standardised with the training set's mean and std. The standardisation is kept
  as frozen buffers.
- **Outputs:** softmax over the known sub-classes. A super-class's probability is the sum over its sub-classes.
- **Dropout:** applied to the standardised feature, when used.
- **Linear probe** (`ProbeConfig`):
  - AdamW, LR 1e-3, cosine schedule, 100 epochs, batch 256, on cached features.
  - Weight decay chosen from {1e-4, 1e-3, 1e-2} on score A (3 seeds). The three values score identically on every
    backbone, and 1e-4 was kept for all four.
  - **Which value the LP-FT runs used:** `run_finetune.py` reads the chosen value from `outputs/results/probes.json`
    and falls back to 1e-3 when that file is missing. Every LP-FT run up to the first final model used 1e-4. The
    2026-12-13 cleanup (§7) deleted `outputs/results/`, so all 31 colour-augmentation runs (§5.9: both sweeps,
    their rotations and the current final model) used 1e-3. The recorded `probe_weight_decay` in
    `results/run_metrics/*.json` confirms this. Because the probe's score does not depend on the value, this is
    unlikely to matter, but the colour cells in §5.9 differ from their k = 0, p = 0 reference in this setting
    too.
- **Fine-tuning** (`FinetuneConfig`, `scripts/run_finetune.py`):
  - AdamW, weight decay 0.05 on weights only; biases, norms, class token and position embeddings are excluded.
  - 1 warm-up epoch, then cosine to 0; gradient clip 1.0; bf16 autocast; batch 64.
  - Backbone LR 3e-5 unless swept (1e-5, 1e-4).
  - Full FT: a fresh head on the pretrained features' statistics, head LR ×10.
  - LP-FT: a copy of the backbone's linear probe as the head, head LR ×1, then the whole network trains.
- **Training length:** 10 epochs in S1; 20 epochs in S2 and after.
- **Augmentation** (`--aug`, `nndl.data.build_transform`): RandomResizedCrop(scale 0.5–1, ratio 3/4–4/3), horizontal
  flip, RandAugment(2 ops, magnitude 9), RandomErasing(0.4).
  - Optional colour steps after RandAugment: `--jitter K` adds ColorJitter (brightness 0.4K, saturation 0.7K,
    hue 0.015K), and `--gray P` adds RandomGrayscale(P).
  - The current final model uses K = 1, P = 0.1.
  - The eval transform is resize only.
- **Checkpoints:** saved every epoch; a resumed run reproduces an uninterrupted one exactly (tested).

### 3.3 Novelty: feature-space C2AE (`src/nndl/autoencoder.py`)

- **Architecture:**
  - Encoder 768 → 256 → 64, one hidden layer with ReLU.
  - Decoder: the 64-d code is FiLM-modulated by a ±1 class-condition vector, then decoded 64 → 256 → 768.
- **Stage 1** (30 epochs, AdamW 1e-3, batch 256): the encoder and a linear classifier on the code train with
  cross-entropy; the encoder is then frozen.
- **Stage 2** (100 epochs): the decoder trains on 0.9 × L1(image, decoded under its own class), plus 0.05 × L1 to a
  target from another super-class, plus 0.05 × L1 to a target from a sibling sub-class.
  - The 0.9 / 0.1 match / non-match split is C2AE's (Oza & Patel, CVPR 2019); the guide splits the 0.1 evenly between
    the two non-match levels.
- **Error used for novelty:** the L1 reconstruction error of a feature decoded under each known class.

### 3.4 Thresholds and decision (`src/nndl/evt.py`, `src/nndl/rule.py`)

- **Out-of-fold errors:** 5-fold out-of-fold errors on the training features give four distributions:
  - match: error under the image's own class;
  - super non-match: best error under another super-class;
  - sub match: best error within the super-class;
  - sub non-match: best error under a sibling.
- **Tail fits:** each tail is fitted with a generalised Pareto distribution on its top 10%.
- **Threshold:** τ minimises (1 − p_u)·P(false novel) + p_u·P(missed novel). There is one τ0 for the super level and
  one τ_sub per super-class.
- **Decision for each image:**
  - The head gives a super-class ŝ (argmax of the summed probabilities) and a sub-class ĵ within ŝ.
  - If the minimum error over all classes is > τ0, the output is novel / novel.
  - Otherwise, if the minimum error within ŝ is > τ_sub(ŝ), the sub-class is novel.
  - An error equal to τ counts as known.

### 3.5 Choosing the priors (`src/nndl/tuning.py`, `scripts/sweep_thresholds.py`)

Nothing is retrained: saved probabilities, errors and out-of-fold fits are reloaded and only τ0 and τ_sub change.

1. **p_u super:** swept over 1e-5 … 0.5. The value is chosen on balanced super-class accuracy,
   `mean(seen super acc A, hidden-breed super acc A, rotation detection)`, with equal weights and no assumed test
   share. Ties go to the smallest p_u.
2. **p_u sub:** swept over {0.05, 0.1, 0.2, 0.3, 0.4, 0.5}, then chosen on score A at that τ0.

- **Why the score alone can't choose τ0:** it never sees a novel super-class, so it would push τ0 to infinity.
- **The grid floor:** the grid first started at 0.001. ViT-L/14 showed that floor was binding, so it now starts at
  1e-5 (§5.8). Below about 2e-4 the main model's τ0 usually stops moving. At that point the fitted match tail puts
  the false-novel probability at zero, the loosest threshold the fit allows.
- **Rate rule (comparison only):** τ0 is set where the match tail gives P(error > τ0) = α.
- **Rotation detection** comes from the recipe's own rotation models where they exist. S2-style cells without
  rotations use their backbone's 10-epoch S1 LP-FT rotation 0.

### 3.6 Compute

- **Hardware:** one NVIDIA L4 (24 GB) with 8 CPUs; torch 2.14.1+cu126, timm 1.0.32, open_clip 4.3.0.
- **Fine-tuning runs:** about 16.6 GPU-hours (73 runs including evaluation).
- **Probes:** 43 minutes.
- **Autoencoder sweeps:** about 3 hours.
- **Threshold sweeps:** about 7 minutes each.
- **Training time per run:** ViT-B 4–6 minutes for 10 epochs, 10–14 for 20. ViT-L 16 minutes for 10 epochs, 32 for
  20.

## 4. Experimental choices

| Decision | Basis |
| --- | --- |
| Linux pins torch cu12.6 wheels (driver 550 cannot run the locked CUDA 13 build) | Environment |
| W&B entity / project; head standardisation as frozen buffers | setup |
| Fine-tune DINOv2 as well as Sup ViT and CLIP | S1 |
| No test novel share assumed; choose only on group A + rotations | §3.5 |
| Super-class threshold: guide's p_u rule with p_u swept | §5.3 |
| Dropout: one rate per backbone, the best tuned score A (CLIP 0.5, DINOv2 0.75) | §5.5 |
| Autoencoder: the guide's defaults (no variant beat them; loss split grounded in C2AE) | §5.4 |
| Final recipe: LP-FT DINOv2 ViT-B/14, aug, dropout 0.75, LR 3e-5, 20 epochs, its own three rotations | §5.5–5.6 |
| Try DINOv2 ViT-L/14 with the same procedure | §5.8 |
| Extend the p_u grid to 1e-5 | §5.8 |
| Add colour jitter (brightness, saturation, hue) and random greyscale to the final recipe; submit with both | §5.9 |
| Jitter as strength k × YOLO11's HSV defaults; grids k ∈ {0.5, 1, 2}, then p ∈ {0.05, 0.1, 0.2} at the best k | §5.9 |
| Every sweep's settings and triggers (seeds, dropout rates, LRs, AE variants) | §5 |
| Baseline: max-softmax only, reported on group B rather than the test set | §5.11 |
| Baseline thresholds: seen-val A quantile rule, grid extended above the seen-val A maximum when the A-side pick sat at its edge | §5.11 |

Correction under the extended grid: CLIP's best dropout rate is now 0.25 (tuned score A 0.899) rather than 0.5
(0.898). The gap is 0.001, within seed noise. CLIP is not in the final recipe, so nothing downstream changes.

## 5. Results

### 5.1 Linear probes (pretrained features)

*Generated* (`results/probes.json`; mean of 3 seeds at the chosen weight decay, guide thresholds p_u 0.28 / 0.5;
rotations averaged over all three):

<!-- BEGIN table:probes -->
| Backbone | Probe weight decay (chosen on score A) | Closed sub acc A / B | Score A / B (p_u 0.28 / 0.5) | AE novel-breed AUROC A / B | MSP AUROC A / B | Rotation AUROC (3 rotations) | Rotation detection | Minutes (all seeds, λ, rotations) |
|---|---|---|---|---|---|---|---|---|
| Sup ViT-B/16 | 0.0001 | 0.959 / 0.971 | 0.691 / 0.641 | 0.843 / 0.911 | 0.810 / 0.908 | 0.997 | 1.000 | 9.1 |
| CLIP ViT-B/16 | 0.0001 | 0.948 / 0.957 | 0.708 / 0.736 | 0.710 / 0.806 | 0.803 / 0.885 | 1.000 | 1.000 | 10.0 |
| DINOv2 ViT-B/14 | 0.0001 | 0.982 / 0.982 | 0.722 / 0.672 | 0.797 / 0.930 | 0.860 / 0.946 | 1.000 | 1.000 | 10.1 |
| DINOv2 ViT-L/14 | 0.0001 | 0.987 / 0.993 | 0.689 / 0.638 | 0.787 / 0.958 | 0.859 / 0.959 | 1.000 | 1.000 | 13.3 |
<!-- END table:probes -->

### 5.2 S1: how to adapt the backbone (72 classes, guide thresholds)

10 epochs, backbone LR 3e-5 unless noted. Fine-tuned rows are the mean of 2 seeds (the LR sweep has 1 seed); probe
rows are the mean of 3 seeds. Source: `results/s1_summary.csv`.

| Recipe | Seeds | Closed sub acc (seen A) | Score A | Score B | Hidden super acc A / B | AUROC sub AE / MSP (A) | AUROC sub AE / MSP (B) | Seen false-novel sub | Seen false-novel super (actual / predicted) |
|---|---|---|---|---|---|---|---|---|---|
| Probe, Sup ViT | 3 | 0.959 | 0.691 | 0.641 | 0.451 / 0.218 | 0.843 / 0.810 | 0.911 / 0.908 | 0.499 | 0.124 / 0.130 |
| Probe, CLIP | 3 | 0.948 | 0.708 | 0.736 | 0.642 / 0.597 | 0.710 / 0.803 | 0.806 / 0.885 | 0.474 | 0.105 / 0.099 |
| Probe, DINOv2 | 3 | 0.982 | 0.722 | 0.672 | 0.523 / 0.205 | 0.797 / 0.860 | 0.930 / 0.946 | 0.392 | 0.091 / 0.099 |
| Full FT, Sup ViT | 2 | 0.968 | 0.658 | 0.653 | 0.173 / 0.068 | 0.905 / 0.875 | 0.959 / 0.967 | 0.246 | 0.157 / 0.079 |
| Full FT, Sup ViT (LR 1e-5) | 1 | 0.972 | 0.644 | 0.657 | 0.201 / 0.131 | 0.893 / 0.864 | 0.949 / 0.964 | 0.318 | 0.143 / 0.080 |
| Full FT, Sup ViT (LR 1e-4) | 1 | 0.972 | 0.662 | 0.661 | 0.152 / 0.056 | 0.912 / 0.826 | 0.966 / 0.938 | 0.215 | 0.156 / 0.071 |
| Full FT, CLIP | 2 | 0.972 | 0.668 | 0.685 | 0.257 / 0.151 | 0.854 / 0.837 | 0.934 / 0.945 | 0.207 | 0.148 / 0.066 |
| Full FT, CLIP (LR 1e-5) | 1 | 0.972 | 0.650 | 0.649 | 0.219 / 0.056 | 0.862 / 0.878 | 0.955 / 0.963 | 0.248 | 0.183 / 0.067 |
| Full FT, CLIP (LR 1e-4) | 1 | 0.954 | 0.683 | 0.723 | 0.281 / 0.232 | 0.858 / 0.838 | 0.935 / 0.944 | 0.181 | 0.114 / 0.059 |
| Full FT, DINOv2 | 2 | 0.975 | 0.674 | 0.668 | 0.185 / 0.062 | 0.905 / 0.884 | 0.964 / 0.972 | 0.179 | 0.153 / 0.047 |
| LP-FT, Sup ViT | 2 | 0.972 | 0.678 | 0.637 | 0.302 / 0.128 | 0.900 / 0.843 | 0.938 / 0.936 | 0.413 | 0.126 / 0.130 |
| LP-FT, CLIP | 2 | 0.973 | 0.738 | 0.754 | 0.539 / 0.360 | 0.821 / 0.883 | 0.922 / 0.948 | 0.224 | 0.079 / 0.070 |
| LP-FT, DINOv2 | 2 | 0.980 | 0.691 | 0.680 | 0.270 / 0.117 | 0.886 / 0.908 | 0.954 / 0.970 | 0.253 | 0.107 / 0.092 |

Every rotation run (rotation 0) detects 100% of the held-out super-class at p_u 0.28, with AE AUROC 0.998–1.000;
Appendix A2 has every rotation run.

Findings:
- **Full fine-tuning** gives the autoencoder the best ranking of novel breeds (AUROC up to 0.91 / 0.96). But its
  super-class threshold is miscalibrated: about twice as many seen images are called novel super-class as the EVT
  fit predicts.
- **LP-FT** keeps the thresholds calibrated.
- **At the guide's thresholds,** LP-FT CLIP has the best score (0.738) and DINOv2 the best closed-set accuracy.
- **Other checks:**
  - p_u 0.28 beats 0.5 on every probe rotation.
  - The tail fraction (5 / 10 / 20%) and the probe weight decay barely matter.
  - 50-image sub-classes are not flagged more than 100-image ones, so no balanced sampler is needed.
  - The head and the autoencoder disagree on under 1% of images.

### 5.3 Threshold tuning

At p_u 0.28 the rule called 19–78% of the rotation models' own hidden breeds a novel super-class. On the main models,
hidden super-class accuracy on group A was only 0.17–0.64.

Why the guide's fit lands too low:
- The super-level non-match errors (an image decoded under another super-class) are a poor stand-in for real novel
  animals, so the risk minimum sits close to the matches.
- Unseen breeds of known animals have raised errors and fall above τ0.
- The autoencoder already separates hidden breeds from a held-out super-class (rotation AUROC hidden vs novel
  0.97–1.00); only the threshold was wrong.
- At the sub level, the sibling non-match is a good stand-in for a new breed, so p_u sub stays near the guide's
  value (0.2–0.5).

The guide's thresholds against the tuned ones for every recipe are in Appendix B. Tuning raises score A by
0.11–0.25 on every model, and rotation detection stays at 0.96–1.00.

Rate rule on LP-FT CLIP (p_u sub 0.5): detection stays near 100% until τ0 is very high.

| Target false-novel rate | τ0 | Score A | Score B | Seen super acc A | Hidden super acc A | Rotation detection | Rotation: hidden breeds called novel super | Bal. super acc A | Test share called novel super (descriptive) |
|---|---|---|---|---|---|---|---|---|---|
| 0.0001 | 0.573 | 0.865 | 0.910 | 0.998 | 0.968 | 0.979 | 0.024 | 0.982 | 0.24 |
| 0.0002 | 0.559 | 0.864 | 0.906 | 0.998 | 0.963 | 0.986 | 0.028 | 0.982 | 0.27 |
| 0.0005 | 0.540 | 0.861 | 0.902 | 0.998 | 0.951 | 0.992 | 0.038 | 0.981 | 0.32 |
| 0.001 | 0.523 | 0.858 | 0.898 | 0.998 | 0.941 | 0.996 | 0.044 | 0.978 | 0.35 |
| 0.002 | 0.505 | 0.856 | 0.892 | 0.998 | 0.929 | 0.998 | 0.062 | 0.975 | 0.39 |
| 0.005 | 0.480 | 0.845 | 0.883 | 0.998 | 0.885 | 1.000 | 0.101 | 0.961 | 0.45 |
| 0.01 | 0.458 | 0.832 | 0.866 | 0.996 | 0.837 | 1.000 | 0.149 | 0.944 | 0.51 |
| 0.02 | 0.435 | 0.811 | 0.840 | 0.986 | 0.765 | 1.000 | 0.253 | 0.917 | 0.58 |
| 0.05 | 0.401 | 0.767 | 0.778 | 0.957 | 0.616 | 1.000 | 0.433 | 0.858 | 0.68 |
| 0.1 | 0.373 | 0.713 | 0.726 | 0.897 | 0.460 | 1.000 | 0.594 | 0.786 | 0.76 |

- **Sub-class prior:** tuning p_u sub on score A adds 0.00–0.03.
- **Refitting the match tails on seen-val A** (the guide's fallback for fine-tuned backbones):
  - At the default p_u it gives +0.01 to +0.03 score A for full fine-tuning and nothing for LP-FT.
  - Once τ0 is tuned it is redundant.

| Recipe | Score A oof / held-out | Score B oof / held-out | Seen-val B false-novel super oof / held-out |
|---|---|---|---|
| Full FT, CLIP | 0.668 / 0.688 | 0.685 / 0.687 | 0.126 / 0.111 |
| Full FT, DINOv2 | 0.674 / 0.706 | 0.668 / 0.692 | 0.152 / 0.111 |
| Full FT, Sup ViT | 0.658 / 0.668 | 0.653 / 0.656 | 0.165 / 0.165 |
| LP-FT, CLIP | 0.738 / 0.737 | 0.754 / 0.740 | 0.074 / 0.074 |
| LP-FT, DINOv2 | 0.691 / 0.695 | 0.680 / 0.671 | 0.113 / 0.138 |
| LP-FT, Sup ViT | 0.678 / 0.661 | 0.637 / 0.612 | 0.136 / 0.163 |

Caveats:
- Very small targets extrapolate the GPD tail past the observed matches.
- Rotations hold out a whole, very different animal group, which may be easier than the test set's novel animals.

### 5.4 Autoencoder loss and architecture sweeps

- **Setup:** the head and features are fixed; only the autoencoder is retrained.
  - Models: LP-FT CLIP and LP-FT DINOv2 (10-epoch S1 models), and the DINOv2 probe.
  - Each variant fits the main space (5 out-of-fold models + the final one) and the rotation models.
  - Seed 0 for all variants; seed 1 for base plus the top two of each sweep on group-A threshold-free measures.
- **What varies:**
  - Loss variants change the (match, other-super-class, sibling) weights at 256 / 64 / one layer.
  - Architecture variants change hidden width, code size and depth at 0.9 / 0.05 / 0.05.
- **Thresholds:** these scores use the 0.001-floor p_u grid of the time.
- **Column definitions:**
  - *OOF rel. gap* is (median non-match − median match) / median match.
  - *Train / OOF* is the final model's match error on its own training images over the out-of-fold error; lower means
    more memorisation.

*Generated* (`results/ae_sweep_summary.csv`; seeds "0+1" rows are two-seed means):

<!-- BEGIN table:ae -->
| Model | Variant | Seeds | Hidden→code, depth | Loss w match / other / sibling | AE novel-breed AUROC A / B | AE − MSP AUROC A | Rotation AUROC hidden vs novel A | OOF sub rel. gap (nm − match)/match | Train / OOF match error | Tuned score A / B |
|---|---|---|---|---|---|---|---|---|---|---|
| lpft_clip_vit_b16 | base | 0 | 256→64, 1 layer | 0.9 / 0.05 / 0.05 | 0.823 / 0.907 | -0.061 | 0.997 | 0.348 | 0.926 | 0.869 / 0.900 |
| lpft_clip_vit_b16 | h256_c128 | 0 | 256→128, 1 layer | 0.9 / 0.05 / 0.05 | 0.831 / 0.908 | -0.053 | 0.995 | 0.460 | 0.920 | 0.859 / 0.873 |
| lpft_clip_vit_b16 | h256_c32 | 0 | 256→32, 1 layer | 0.9 / 0.05 / 0.05 | 0.813 / 0.897 | -0.071 | 0.995 | 0.224 | 0.928 | 0.872 / 0.902 |
| lpft_clip_vit_b16 | h256_c64_l2 | 0 | 256→64, 2 layer | 0.9 / 0.05 / 0.05 | 0.829 / 0.920 | -0.055 | 0.995 | 0.526 | 0.894 | 0.863 / 0.884 |
| lpft_clip_vit_b16 | h512_c128 | 0 | 512→128, 1 layer | 0.9 / 0.05 / 0.05 | 0.831 / 0.914 | -0.053 | 0.996 | 0.593 | 0.873 | 0.863 / 0.881 |
| lpft_clip_vit_b16 | h512_c64 | 0 | 512→64, 1 layer | 0.9 / 0.05 / 0.05 | 0.825 / 0.917 | -0.059 | 0.996 | 0.462 | 0.887 | 0.877 / 0.907 |
| lpft_clip_vit_b16 | other_heavy | 0 | 256→64, 1 layer | 0.9 / 0.09 / 0.01 | 0.816 / 0.896 | -0.068 | 0.996 | 0.316 | 0.923 | 0.865 / 0.890 |
| lpft_clip_vit_b16 | other_only | 0 | 256→64, 1 layer | 0.9 / 0.1 / 0 | 0.819 / 0.896 | -0.065 | 0.997 | 0.307 | 0.923 | 0.866 / 0.890 |
| lpft_clip_vit_b16 | sibling_heavy | 0 | 256→64, 1 layer | 0.9 / 0.01 / 0.09 | 0.832 / 0.906 | -0.052 | 0.995 | 0.390 | 0.930 | 0.876 / 0.894 |
| lpft_clip_vit_b16 | strong_nm | 0 | 256→64, 1 layer | 0.8 / 0.1 / 0.1 | 0.831 / 0.920 | -0.053 | 0.997 | 0.600 | 0.934 | 0.866 / 0.890 |
| lpft_clip_vit_b16 | base | 0+1 | 256→64, 1 layer | 0.9 / 0.05 / 0.05 | 0.820 / 0.922 | -0.063 | 0.996 | 0.344 | 0.923 | 0.863 / 0.915 |
| lpft_clip_vit_b16 | h256_c128 | 0+1 | 256→128, 1 layer | 0.9 / 0.05 / 0.05 | 0.827 / 0.928 | -0.056 | 0.995 | 0.448 | 0.917 | 0.864 / 0.906 |
| lpft_clip_vit_b16 | h512_c128 | 0+1 | 512→128, 1 layer | 0.9 / 0.05 / 0.05 | 0.822 / 0.930 | -0.061 | 0.995 | 0.577 | 0.870 | 0.861 / 0.894 |
| lpft_clip_vit_b16 | sibling_heavy | 0+1 | 256→64, 1 layer | 0.9 / 0.01 / 0.09 | 0.830 / 0.925 | -0.053 | 0.995 | 0.381 | 0.926 | 0.868 / 0.905 |
| lpft_clip_vit_b16 | strong_nm | 0+1 | 256→64, 1 layer | 0.8 / 0.1 / 0.1 | 0.837 / 0.936 | -0.047 | 0.996 | 0.592 | 0.932 | 0.864 / 0.897 |
| lpft_dinov2_vit_b14 | base | 0 | 256→64, 1 layer | 0.9 / 0.05 / 0.05 | 0.878 / 0.959 | -0.029 | 1.000 | 0.297 | 0.937 | 0.909 / 0.925 |
| lpft_dinov2_vit_b14 | h256_c128 | 0 | 256→128, 1 layer | 0.9 / 0.05 / 0.05 | 0.880 / 0.948 | -0.027 | 0.999 | 0.392 | 0.934 | 0.914 / 0.916 |
| lpft_dinov2_vit_b14 | h256_c32 | 0 | 256→32, 1 layer | 0.9 / 0.05 / 0.05 | 0.876 / 0.963 | -0.031 | 0.999 | 0.221 | 0.944 | 0.901 / 0.913 |
| lpft_dinov2_vit_b14 | h256_c64_l2 | 0 | 256→64, 2 layer | 0.9 / 0.05 / 0.05 | 0.869 / 0.958 | -0.038 | 1.000 | 0.483 | 0.922 | 0.909 / 0.930 |
| lpft_dinov2_vit_b14 | h512_c128 | 0 | 512→128, 1 layer | 0.9 / 0.05 / 0.05 | 0.875 / 0.955 | -0.032 | 1.000 | 0.478 | 0.883 | 0.908 / 0.924 |
| lpft_dinov2_vit_b14 | h512_c64 | 0 | 512→64, 1 layer | 0.9 / 0.05 / 0.05 | 0.865 / 0.956 | -0.042 | 0.999 | 0.372 | 0.896 | 0.904 / 0.922 |
| lpft_dinov2_vit_b14 | other_heavy | 0 | 256→64, 1 layer | 0.9 / 0.09 / 0.01 | 0.877 / 0.961 | -0.030 | 1.000 | 0.275 | 0.937 | 0.910 / 0.926 |
| lpft_dinov2_vit_b14 | other_only | 0 | 256→64, 1 layer | 0.9 / 0.1 / 0 | 0.877 / 0.961 | -0.030 | 1.000 | 0.270 | 0.938 | 0.910 / 0.929 |
| lpft_dinov2_vit_b14 | sibling_heavy | 0 | 256→64, 1 layer | 0.9 / 0.01 / 0.09 | 0.876 / 0.959 | -0.031 | 1.000 | 0.319 | 0.939 | 0.908 / 0.919 |
| lpft_dinov2_vit_b14 | strong_nm | 0 | 256→64, 1 layer | 0.8 / 0.1 / 0.1 | 0.882 / 0.958 | -0.025 | 1.000 | 0.535 | 0.954 | 0.913 / 0.945 |
| lpft_dinov2_vit_b14 | base | 0+1 | 256→64, 1 layer | 0.9 / 0.05 / 0.05 | 0.886 / 0.954 | -0.023 | 0.999 | 0.304 | 0.936 | 0.910 / 0.921 |
| lpft_dinov2_vit_b14 | h256_c128 | 0+1 | 256→128, 1 layer | 0.9 / 0.05 / 0.05 | 0.886 / 0.946 | -0.022 | 0.999 | 0.393 | 0.932 | 0.910 / 0.910 |
| lpft_dinov2_vit_b14 | h512_c128 | 0+1 | 512→128, 1 layer | 0.9 / 0.05 / 0.05 | 0.878 / 0.952 | -0.030 | 1.000 | 0.483 | 0.884 | 0.910 / 0.914 |
| lpft_dinov2_vit_b14 | sibling_heavy | 0+1 | 256→64, 1 layer | 0.9 / 0.01 / 0.09 | 0.884 / 0.953 | -0.024 | 0.999 | 0.326 | 0.938 | 0.909 / 0.917 |
| lpft_dinov2_vit_b14 | strong_nm | 0+1 | 256→64, 1 layer | 0.8 / 0.1 / 0.1 | 0.890 / 0.958 | -0.018 | 0.999 | 0.543 | 0.955 | 0.907 / 0.900 |
| probe_dinov2_vit_b14 | base | 0 | 256→64, 1 layer | 0.9 / 0.05 / 0.05 | 0.797 / 0.930 | -0.064 | 0.996 | 0.160 | 0.933 | 0.863 / 0.881 |
| probe_dinov2_vit_b14 | h256_c128 | 0 | 256→128, 1 layer | 0.9 / 0.05 / 0.05 | 0.803 / 0.925 | -0.058 | 0.997 | 0.185 | 0.930 | 0.879 / 0.903 |
| probe_dinov2_vit_b14 | h256_c32 | 0 | 256→32, 1 layer | 0.9 / 0.05 / 0.05 | 0.806 / 0.930 | -0.055 | 0.995 | 0.138 | 0.951 | 0.863 / 0.870 |
| probe_dinov2_vit_b14 | h256_c64_l2 | 0 | 256→64, 2 layer | 0.9 / 0.05 / 0.05 | 0.801 / 0.939 | -0.060 | 0.996 | 0.238 | 0.918 | 0.871 / 0.914 |
| probe_dinov2_vit_b14 | h512_c128 | 0 | 512→128, 1 layer | 0.9 / 0.05 / 0.05 | 0.807 / 0.932 | -0.054 | 0.996 | 0.221 | 0.875 | 0.874 / 0.907 |
| probe_dinov2_vit_b14 | h512_c64 | 0 | 512→64, 1 layer | 0.9 / 0.05 / 0.05 | 0.807 / 0.932 | -0.054 | 0.995 | 0.188 | 0.889 | 0.864 / 0.877 |
| probe_dinov2_vit_b14 | other_heavy | 0 | 256→64, 1 layer | 0.9 / 0.09 / 0.01 | 0.797 / 0.930 | -0.064 | 0.996 | 0.151 | 0.933 | 0.863 / 0.894 |
| probe_dinov2_vit_b14 | other_only | 0 | 256→64, 1 layer | 0.9 / 0.1 / 0 | 0.795 / 0.929 | -0.066 | 0.996 | 0.146 | 0.931 | 0.864 / 0.891 |
| probe_dinov2_vit_b14 | sibling_heavy | 0 | 256→64, 1 layer | 0.9 / 0.01 / 0.09 | 0.801 / 0.933 | -0.060 | 0.996 | 0.178 | 0.935 | 0.867 / 0.871 |
| probe_dinov2_vit_b14 | strong_nm | 0 | 256→64, 1 layer | 0.8 / 0.1 / 0.1 | 0.810 / 0.936 | -0.051 | 0.994 | 0.254 | 0.945 | 0.877 / 0.932 |
| probe_dinov2_vit_b14 | base | 0+1 | 256→64, 1 layer | 0.9 / 0.05 / 0.05 | 0.802 / 0.931 | -0.059 | 0.996 | 0.161 | 0.934 | 0.868 / 0.886 |
| probe_dinov2_vit_b14 | h256_c128 | 0+1 | 256→128, 1 layer | 0.9 / 0.05 / 0.05 | 0.806 / 0.933 | -0.055 | 0.997 | 0.185 | 0.929 | 0.874 / 0.908 |
| probe_dinov2_vit_b14 | h512_c128 | 0+1 | 512→128, 1 layer | 0.9 / 0.05 / 0.05 | 0.805 / 0.936 | -0.056 | 0.997 | 0.224 | 0.876 | 0.874 / 0.910 |
| probe_dinov2_vit_b14 | sibling_heavy | 0+1 | 256→64, 1 layer | 0.9 / 0.01 / 0.09 | 0.803 / 0.931 | -0.058 | 0.996 | 0.177 | 0.935 | 0.871 / 0.878 |
| probe_dinov2_vit_b14 | strong_nm | 0+1 | 256→64, 1 layer | 0.8 / 0.1 / 0.1 | 0.811 / 0.937 | -0.050 | 0.995 | 0.256 | 0.950 | 0.877 / 0.911 |
<!-- END table:ae -->

Findings:
- **No gap left to widen.** Rotation AUROC hidden-vs-novel is 0.994–1.000 for every variant, so moving weight from
  sibling to other-super-class targets cannot widen it.
- **strong_nm** (0.8 / 0.1 / 0.1) is the only gain beyond seed noise, and only on CLIP: novel-breed AUROC A 0.837 vs
  0.820. It nearly doubles the out-of-fold match / non-match gap.
- **Capacity doesn't help.** The AE − MSP gap stays at −0.05 to −0.07 (CLIP) and −0.02 to −0.04 (DINOv2) across hidden
  256 / 512, code 32 / 64 / 128 and two layers.
  - Wider models memorise their training images (train / OOF 0.87–0.90 against 0.92–0.94 for base).
  - Code 32 underfits.
- **After τ0 is tuned,** every variant's score is within ±0.01 of base. The guide's defaults were kept.

### 5.5 S2 and its follow-ups: augmentation, dropout rate, LP-FT backbone LR

- **Recipes:** LP-FT, 20 epochs, seeds 0 and 1.
  - S2: augmentation on/off × dropout 0 / 0.5.
  - Dropout-rate sweep (0.1, 0.25, 0.75) with augmentation on, triggered because dropout 0.5 helped in every seed on
    both backbones.
  - Backbone LR 1e-5 / 1e-4 on aug + dropout 0.5.
- **Thresholds:** tuned with the current grid. The rotation term comes from the 10-epoch S1 LP-FT rotation 0, except
  DINOv2 aug + dropout 0.75, which has its own three rotations.

*Generated* (run JSONs and `results/threshold_sweep*.csv`):

<!-- BEGIN table:lpft20 -->
| Backbone | Backbone LR | Aug | Dropout | Seeds | Closed sub acc A / B | AE AUROC A / B | MSP AUROC A / B | Guide 0.28 / 0.5: score A / B | Tuned p_u super / sub | Tuned: score A / B | Tuned score A per seed (s0 / s1) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| CLIP | 1e-05 | yes | 0.5 | 2 | 0.977 / 0.988 | 0.841 / 0.931 | 0.884 / 0.968 | 0.767 / 0.781 | 0.001 / 0.5 | 0.881 / 0.910 | 0.880 / 0.882 |
| CLIP | 3e-05 | no | 0 | 2 | 0.977 / 0.981 | 0.841 / 0.925 | 0.864 / 0.956 | 0.727 / 0.719 | 0.005 / 0.5 | 0.879 / 0.911 | 0.868 / 0.890 |
| CLIP | 3e-05 | no | 0.5 | 2 | 0.975 / 0.979 | 0.857 / 0.947 | 0.869 / 0.957 | 0.728 / 0.726 | 5e-4 / 0.5 | 0.889 / 0.925 | 0.886 / 0.892 |
| CLIP | 3e-05 | yes | 0 | 2 | 0.973 / 0.986 | 0.855 / 0.925 | 0.878 / 0.961 | 0.777 / 0.788 | 0.002 / 0.5 | 0.887 / 0.917 | 0.880 / 0.893 |
| CLIP | 3e-05 | yes | 0.1 | 2 | 0.980 / 0.992 | 0.856 / 0.946 | 0.894 / 0.962 | 0.779 / 0.778 | 0.001 / 0.5 | 0.894 / 0.941 | 0.894 / 0.895 |
| CLIP | 3e-05 | yes | 0.25 | 2 | 0.982 / 0.988 | 0.866 / 0.937 | 0.886 / 0.956 | 0.777 / 0.789 | 5e-4 / 0.5 | 0.899 / 0.922 | 0.899 / 0.898 |
| CLIP | 3e-05 | yes | 0.5 | 2 | 0.975 / 0.984 | 0.869 / 0.945 | 0.902 / 0.962 | 0.771 / 0.774 | 0.001 / 0.5 | 0.898 / 0.917 | 0.896 / 0.900 |
| CLIP | 3e-05 | yes | 0.75 | 2 | 0.979 / 0.977 | 0.875 / 0.968 | 0.887 / 0.959 | 0.755 / 0.765 | 2e-4 / 0.5 | 0.892 / 0.930 | 0.881 / 0.902 |
| CLIP | 0.0001 | yes | 0.5 | 2 | 0.979 / 0.977 | 0.858 / 0.929 | 0.842 / 0.931 | 0.755 / 0.769 | 0.002 / 0.5 | 0.887 / 0.902 | 0.889 / 0.886 |
| DINOv2 | 1e-05 | yes | 0.5 | 2 | 0.980 / 0.990 | 0.883 / 0.973 | 0.909 / 0.970 | 0.728 / 0.702 | 0.002 / 0.3 | 0.905 / 0.923 | 0.908 / 0.902 |
| DINOv2 | 3e-05 | no | 0 | 2 | 0.968 / 0.977 | 0.878 / 0.956 | 0.884 / 0.950 | 0.684 / 0.678 | 0.002 / 0.4 | 0.903 / 0.913 | 0.901 / 0.905 |
| DINOv2 | 3e-05 | no | 0.5 | 2 | 0.979 / 0.984 | 0.880 / 0.958 | 0.866 / 0.955 | 0.704 / 0.687 | 0.002 / 0.5 | 0.901 / 0.893 | 0.896 / 0.905 |
| DINOv2 | 3e-05 | yes | 0 | 2 | 0.980 / 0.994 | 0.891 / 0.969 | 0.900 / 0.975 | 0.726 / 0.701 | 0.002 / 0.2 | 0.905 / 0.904 | 0.906 / 0.905 |
| DINOv2 | 3e-05 | yes | 0.1 | 2 | 0.980 / 0.990 | 0.880 / 0.967 | 0.907 / 0.977 | 0.741 / 0.695 | 0.002 / 0.3 | 0.906 / 0.902 | 0.909 / 0.902 |
| DINOv2 | 3e-05 | yes | 0.25 | 2 | 0.975 / 0.992 | 0.884 / 0.966 | 0.897 / 0.971 | 0.748 / 0.709 | 0.002 / 0.4 | 0.908 / 0.911 | 0.916 / 0.901 |
| DINOv2 | 3e-05 | yes | 0.5 | 2 | 0.977 / 0.994 | 0.900 / 0.969 | 0.895 / 0.959 | 0.739 / 0.707 | 0.002 / 0.4 | 0.916 / 0.903 | 0.918 / 0.913 |
| DINOv2 | 3e-05 | yes | 0.75 | 2 | 0.982 / 0.992 | 0.898 / 0.973 | 0.885 / 0.968 | 0.738 / 0.709 | 0.002 / 0.3 | 0.918 / 0.927 | 0.917 / 0.918 |
| DINOv2 | 0.0001 | yes | 0.5 | 2 | 0.986 / 0.988 | 0.894 / 0.964 | 0.847 / 0.939 | 0.746 / 0.734 | 1e-5 / 0.4 | 0.907 / 0.920 | 0.907 / 0.907 |
<!-- END table:lpft20 -->

Findings:
- **Augmentation + dropout is the best S2 cell on both backbones** (tuned score A 0.898 CLIP, 0.916 DINOv2 at
  dropout 0.5). With augmentation on, dropout raises tuned score A in every seed on both backbones.
- **Augmentation alone** helps novel-breed AUROC (AE +0.014 / +0.013) but tuned score A by under 0.01.
- **Closed-set sub-class accuracy is 0.97–0.99 in every cell.** Regularisation changes novelty detection, not
  closed-set accuracy.
- **Dropout rate:**
  - CLIP is flat from 0.1 to 0.5 (0.894–0.899; 0.25 is now best by 0.001) and drops at 0.75 (0.892, one seed at 0.881).
  - DINOv2 is best at 0.5–0.75 (0.916 / 0.918; both seeds ≥ 0.913 at those rates).
  - Autoencoder AUROC rises with the rate; MSP AUROC falls at 0.75.
- **Backbone LR:** the guide's 3e-5 is best on both backbones in every seed. 1e-4 lowers MSP AUROC most (head
  overconfident on novel breeds) while closed-set accuracy holds.
- **30 epochs** was not run: seen-val accuracy plateaus from about epoch 15.

### 5.6 S3: autoencoder vs max-softmax for novel breeds

Novel-breed AUROC (hidden-group images vs seen-val images of the same super-classes), mean over seeds. AUROCs don't
depend on thresholds.

| Model | Seeds | AE A | MSP A | AE − MSP A | AE B | MSP B | AE − MSP B |
|---|---|---|---|---|---|---|---|
| full_clip_vit_b16_lr0.0001_e10 | 1 | 0.858 | 0.838 | +0.020 | 0.935 | 0.944 | -0.009 |
| full_clip_vit_b16_lr1e-05_e10 | 1 | 0.862 | 0.878 | -0.017 | 0.955 | 0.963 | -0.008 |
| full_clip_vit_b16_lr3e-05_e10 | 2 | 0.854 | 0.837 | +0.017 | 0.934 | 0.945 | -0.011 |
| full_dinov2_vit_b14_lr3e-05_e10 | 2 | 0.905 | 0.884 | +0.020 | 0.964 | 0.972 | -0.007 |
| full_sup_vit_b16_lr0.0001_e10 | 1 | 0.912 | 0.826 | +0.085 | 0.966 | 0.938 | +0.028 |
| full_sup_vit_b16_lr1e-05_e10 | 1 | 0.893 | 0.864 | +0.029 | 0.949 | 0.964 | -0.015 |
| full_sup_vit_b16_lr3e-05_e10 | 2 | 0.905 | 0.875 | +0.030 | 0.959 | 0.967 | -0.009 |
| lpft_clip_vit_b16_lr0.0001_e20_aug_do0.5 | 2 | 0.858 | 0.842 | +0.016 | 0.929 | 0.931 | -0.002 |
| lpft_clip_vit_b16_lr1e-05_e20_aug_do0.5 | 2 | 0.841 | 0.884 | -0.043 | 0.931 | 0.968 | -0.038 |
| lpft_clip_vit_b16_lr3e-05_e10 | 2 | 0.821 | 0.883 | -0.063 | 0.922 | 0.948 | -0.026 |
| lpft_clip_vit_b16_lr3e-05_e20 | 2 | 0.841 | 0.864 | -0.022 | 0.925 | 0.956 | -0.031 |
| lpft_clip_vit_b16_lr3e-05_e20_aug | 2 | 0.855 | 0.878 | -0.022 | 0.925 | 0.961 | -0.036 |
| lpft_clip_vit_b16_lr3e-05_e20_aug_do0.1 | 2 | 0.856 | 0.894 | -0.038 | 0.946 | 0.962 | -0.015 |
| lpft_clip_vit_b16_lr3e-05_e20_aug_do0.25 | 2 | 0.866 | 0.886 | -0.020 | 0.937 | 0.956 | -0.019 |
| lpft_clip_vit_b16_lr3e-05_e20_aug_do0.5 | 2 | 0.869 | 0.902 | -0.033 | 0.945 | 0.962 | -0.017 |
| lpft_clip_vit_b16_lr3e-05_e20_aug_do0.75 | 2 | 0.875 | 0.887 | -0.012 | 0.968 | 0.959 | +0.009 |
| lpft_clip_vit_b16_lr3e-05_e20_do0.5 | 2 | 0.857 | 0.869 | -0.013 | 0.947 | 0.957 | -0.010 |
| lpft_dinov2_vit_b14_lr0.0001_e20_aug_do0.5 | 2 | 0.894 | 0.847 | +0.047 | 0.964 | 0.939 | +0.025 |
| lpft_dinov2_vit_b14_lr1e-05_e20_aug_do0.5 | 2 | 0.883 | 0.909 | -0.026 | 0.973 | 0.970 | +0.003 |
| lpft_dinov2_vit_b14_lr3e-05_e10 | 2 | 0.886 | 0.908 | -0.022 | 0.954 | 0.970 | -0.016 |
| lpft_dinov2_vit_b14_lr3e-05_e20 | 2 | 0.878 | 0.884 | -0.005 | 0.956 | 0.950 | +0.007 |
| lpft_dinov2_vit_b14_lr3e-05_e20_aug | 2 | 0.891 | 0.900 | -0.009 | 0.969 | 0.975 | -0.006 |
| lpft_dinov2_vit_b14_lr3e-05_e20_aug_do0.1 | 2 | 0.880 | 0.907 | -0.027 | 0.967 | 0.977 | -0.009 |
| lpft_dinov2_vit_b14_lr3e-05_e20_aug_do0.25 | 2 | 0.884 | 0.897 | -0.013 | 0.966 | 0.971 | -0.005 |
| lpft_dinov2_vit_b14_lr3e-05_e20_aug_do0.5 | 2 | 0.900 | 0.895 | +0.005 | 0.969 | 0.959 | +0.010 |
| lpft_dinov2_vit_b14_lr3e-05_e20_aug_do0.75 | 2 | 0.898 | 0.885 | +0.012 | 0.973 | 0.968 | +0.005 |
| lpft_dinov2_vit_b14_lr3e-05_e20_do0.5 | 2 | 0.880 | 0.866 | +0.014 | 0.958 | 0.955 | +0.004 |
| lpft_sup_vit_b16_lr3e-05_e10 | 2 | 0.900 | 0.843 | +0.056 | 0.938 | 0.936 | +0.002 |
| probe_clip_vit_b16 | 1 | 0.710 | 0.805 | -0.096 | 0.806 | 0.882 | -0.077 |
| probe_dinov2_vit_b14 | 1 | 0.797 | 0.861 | -0.064 | 0.930 | 0.943 | -0.012 |
| probe_sup_vit_b16 | 1 | 0.843 | 0.809 | +0.035 | 0.911 | 0.909 | +0.001 |

- **The autoencoder beats max-softmax** on group A for 13 of these 31 ViT-B models, and on group B for 10.
- **It wins where max-softmax is weak:**
  - full fine-tuning;
  - LP-FT at LR 1e-4;
  - the Sup ViT probe and Sup ViT LP-FT;
  - DINOv2 LP-FT with dropout ≥ 0.5.
- **On the CLIP and DINOv2 probes, max-softmax is far ahead.** The autoencoder needs adapted features.
- **The final recipe:** AE 0.898 vs MSP 0.885 on A.

### 5.7 Final model

- **Selection on the 72-class model, both seeds:** the final recipe's 72-class model scores 0.918 / 0.927 (A / B) at
  p_u 0.002 / 0.3.
  - Balanced super-class accuracy A is 0.993.
  - Its three own rotations detect 99.9% of the held-out super-class.
  - p_u 0.001 ties at 0.993, and below 0.001 detection falls (0.97 at 5e-4, 0.87 at 1e-4).
- **Rotations of the final recipe** (seed 0, LP-FT DINOv2, aug, dropout 0.75, 20 epochs): AE AUROC 1.000 on all three
  rotations (Appendix A2).
- **The 87-class retrain** (`--space final`, 12.3 minutes): its autoencoder and EVT fits are redone on 87-class
  features; only the priors carry over from the 72-class model. Holdout results are in §1.

**Open question: test images reconstruct much worse than held-out known images.**

| Min autoencoder error | 10th pct | 25th | median | 75th | 90th |
|---|---|---|---|---|---|
| Held-out known images | 0.219 | 0.250 | 0.288 | 0.336 | 0.381 |
| Test images | 0.295 | 0.417 | 0.579 | 0.719 | 0.770 |
| Out-of-fold training matches | 0.219 | 0.249 | 0.288 | 0.332 | 0.375 |

- **Held-out errors match the training errors,** so the fits are calibrated.
- **Test errors are much larger:** their 25th percentile is above the held-out 90th, and 80% of test images are called
  a novel breed.
- **Two explanations fit:**
  1. The test set is mostly novel classes. A random sample includes a fish.
  2. The test set is shifted. Test images are darker and less warm on average (mean RGB 0.37 / 0.36 / 0.27 against
     0.43 / 0.39 / 0.33).
- **What would settle it:** choosing between the two needs an assumed novel share, which isn't made here. The
  leaderboard score or a labelled test sample would settle it. If (2) holds, leaderboard sub-class accuracy will fall
  well below the holdout's 0.863.
- **Update (2026-12-16, §5.11):** every leaderboard submission scores 9–11 points lower on seen-breed sub-class
  accuracy than on its own holdout:
  - first submission 77.5 vs 86.3;
  - current submission 74.3 vs 83.7;
  - max-softmax baseline 69.3 vs 80.2 (on the 348 holdout images not used for its thresholds).
  This is the drop predicted under (2), so some shift is likely. Whether the test set is also mostly novel is still
  open.

### 5.8 DINOv2 ViT-L/14 under the same procedure

- **Runs:**
  - the probe;
  - S1 full FT and LP-FT (10 epochs, 2 seeds, rotation 0 each);
  - the final-recipe cell (2 seeds) with its own three rotations.
- **Memory:** batch 64 fits on the L4 without gradient checkpointing (15.8 GiB peak).
- **Thresholds:** tuned p_u on the current grid. The two ViT-L picks at 1e-5 (one per backbone) sit on a plateau that
  starts at 2e-4.

| Recipe | Backbone | Train min | Closed sub acc A / B | AE AUROC A / B | MSP AUROC A / B | p_u super / sub | Hidden super acc A | Rotation detection | Score A | Score B |
|---|---|---|---|---|---|---|---|---|---|---|
| Probe | ViT-B/14 | – | 0.982 / 0.982 | 0.797 / 0.930 | 0.861 / 0.943 | 0.02 / 0.4 | 0.965 | 1.000 | 0.863 | 0.882 |
| Probe | ViT-L/14 | – | 0.987 / 0.993 | 0.787 / 0.958 | 0.860 / 0.961 | 0.05 / 0.4 | 0.943 | 0.998 | 0.868 | 0.837 |
| Full FT, 10 ep | ViT-B/14 | 5.2 | 0.975 / 0.992 | 0.905 / 0.964 | 0.884 / 0.972 | 5e-4 / 0.2 | 0.949 | 1.000 | 0.903 | 0.886 |
| Full FT, 10 ep | ViT-L/14 | 15.9 | 0.986 / 0.988 | 0.893 / 0.978 | 0.888 / 0.977 | 1e-5 / 0.3 | 0.953 | 1.000 | 0.902 | 0.928 |
| LP-FT, 10 ep | ViT-B/14 | 5.2 | 0.980 / 0.988 | 0.886 / 0.954 | 0.908 / 0.970 | 0.002 / 0.3 | 0.984 | 1.000 | 0.911 | 0.919 |
| LP-FT, 10 ep | ViT-L/14 | 16.0 | 0.975 / 0.990 | 0.838 / 0.963 | 0.903 / 0.961 | 0.002 / 0.2 | 0.966 | 1.000 | 0.896 | 0.881 |
| Final cell (LP-FT, aug, do 0.75, 20 ep) | ViT-B/14 | 10.5 | 0.982 / 0.992 | 0.898 / 0.973 | 0.885 / 0.968 | 0.002 / 0.3 | 0.980 | 0.999 | 0.918 | 0.927 |
| Final cell (LP-FT, aug, do 0.75, 20 ep) | ViT-L/14 | 32.2 | 0.979 / 0.996 | 0.875 / 0.980 | 0.906 / 0.967 | 5e-4 / 0.5 | 0.971 | 1.000 | 0.909 | 0.907 |

- **ViT-L/14 never beats ViT-B/14 on group A** in a fine-tuned recipe:
  - level under full FT;
  - −0.015 under LP-FT;
  - −0.009 in the final cell, where both ViT-L seeds (0.911 / 0.905) score below both ViT-B seeds (0.917 / 0.918).
- **Its only clear win** is full FT on group B, which is reporting only.
- **Known-class accuracy is the same** on both backbones. The difference is the super-class threshold: one ViT-L seed
  sets a lower τ0 at the same p_u, so more hidden breeds become a new animal. Its autoencoder AUROC on A is also
  0.012–0.048 lower.
- **Cost:** 3× the training time.
- **Not run for ViT-L:** the S2 / dropout / LR sweeps and the 87-class retrain.
- **The final model stays ViT-B/14.**

Extending the grid (§3.5) moved these picks on other models; none changes the final recipe:

| Recipe | p_u super old → new | Score A | Score B |
|---|---|---|---|
| Full FT DINOv2 ViT-B/14, 10 ep | 0.001 → 5e-4 | 0.903 (same) | 0.886 (same) |
| LP-FT CLIP, aug, dropout 0.25 | 0.001 → 5e-4 | 0.897 → 0.899 | 0.921 → 0.922 |
| LP-FT CLIP, aug, dropout 0.75 | 0.001 → 2e-4 | 0.885 → 0.892 | 0.923 → 0.930 |
| LP-FT CLIP, dropout 0.5, no aug | 0.002 → 5e-4 | 0.885 → 0.889 | 0.922 → 0.925 |
| LP-FT DINOv2 ViT-B/14, LR 1e-4 | 0.002 → 1e-5 | 0.899 → 0.907 | 0.898 → 0.920 |

### 5.9 Colour jitter and random greyscale on the final recipe

- **Flags:**
  - `--jitter K` adds `ColorJitter(brightness 0.4K, saturation 0.7K, hue 0.015K)`. K = 1 is YOLO11's HSV defaults,
    and contrast is untouched.
  - `--gray P` adds `RandomGrayscale(P)`.
  - Both come after RandAugment and only with `--aug`.
- **Runs:** each cell is the final recipe at seeds 0 and 1 with its own three rotations (`scripts/queue_cj.sh`).
  Thresholds are tuned as in §3.5.
  - These runs used probe weight decay 1e-3, while the k = 0, p = 0 reference used 1e-4 (§3.2).
- **Sweeps:** jitter strength k ∈ {0.5, 1, 2} with greyscale off, then greyscale p ∈ {0.05, 0.1, 0.2} at the chosen k.

*Generated* (`results/threshold_sweep_cj*.csv`; the k 0 / p 0 row is the final recipe's cell from the main sweep):

<!-- BEGIN table:cj -->
| Jitter k | Greyscale p | Seeds | Closed sub acc A / B | AE AUROC A / B | MSP AUROC A / B | Rotation AE AUROC | Tuned p_u super / sub | Hidden super acc A | Rotation detection | Tuned: score A / B | Tuned score A per seed (s0 / s1) | Test median min AE error (descriptive) | Test called novel super (descriptive) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 2 | 0.982 / 0.992 | 0.898 / 0.973 | 0.885 / 0.968 | 1.000 | 0.002 / 0.3 | 0.980 | 0.999 | 0.918 / 0.927 | 0.917 / 0.918 | – | 0.346 |
| 0.5 | 0 | 2 | 0.977 / 0.992 | 0.901 / 0.967 | 0.888 / 0.965 | 1.000 | 0.002 / 0.4 | 0.983 | 1.000 | 0.915 / 0.927 | 0.914 / 0.916 | 0.601 | 0.337 |
| 1 | 0 | 2 | 0.982 / 0.990 | 0.895 / 0.967 | 0.893 / 0.963 | 1.000 | 0.005 / 0.4 | 0.984 | 1.000 | 0.918 / 0.909 | 0.917 / 0.918 | 0.599 | 0.330 |
| 2 | 0 | 2 | 0.980 / 0.994 | 0.891 / 0.968 | 0.892 / 0.968 | 1.000 | 0.002 / 0.4 | 0.982 | 1.000 | 0.913 / 0.912 | 0.917 / 0.909 | 0.596 | 0.353 |
| 1 | 0.05 | 2 | 0.988 / 0.994 | 0.894 / 0.971 | 0.884 / 0.969 | 1.000 | 0.001 / 0.5 | 0.981 | 1.000 | 0.917 / 0.910 | 0.916 / 0.917 | 0.608 | 0.350 |
| 1 | 0.1 | 2 | 0.982 / 0.996 | 0.913 / 0.972 | 0.897 / 0.969 | 1.000 | 0.001 / 0.4 | 0.983 | 1.000 | 0.925 / 0.926 | 0.922 / 0.928 | 0.606 | 0.328 |
| 1 | 0.2 | 2 | 0.980 / 0.994 | 0.899 / 0.974 | 0.897 / 0.964 | 1.000 | 0.002 / 0.3 | 0.982 | 1.000 | 0.917 / 0.933 | 0.912 / 0.922 | 0.606 | 0.353 |
<!-- END table:cj -->

- **Jitter strength:** none beats the final recipe on group A. k = 1 ties it at 0.918, and 0.5 and 2 are
  0.003–0.005 lower, within seed spread. k = 1 was chosen for the greyscale sweep.
- **Greyscale at k = 1:** p = 0.1 scores 0.925 / 0.926. Both its seeds (0.922 / 0.928) are above both of the final
  recipe's (0.917 / 0.918). The gain is in novel-breed AUROC (AE A 0.913 vs 0.898). It is not monotone in p
  (0.05 and 0.2 score 0.917), so read it as at least as good, not a settled gain.
- **Chosen:** k = 1, p = 0.1, at priors 0.001 / 0.4.
- **The 87-class retrain** (`--space final`, 12.4 minutes of training) is the current submission (§1.1).
- **Test images still reconstruct far worse than held-out known images** (§5.7), so the colour augmentation does
  not explain the gap:

  | Min autoencoder error (87-class model with colour augmentation) | 10th pct | 25th | median | 75th | 90th |
  |---|---|---|---|---|---|
  | Held-out known images | 0.215 | 0.245 | 0.284 | 0.330 | 0.370 |
  | Test images | 0.285 | 0.401 | 0.570 | 0.721 | 0.767 |
  | Out-of-fold training matches | 0.218 | 0.244 | 0.279 | 0.323 | 0.367 |

- **Interruption:** the VM stopped once mid-sweep. Resuming crashed on a GPU RNG-state bug, and
  the interrupted run then resumed from its checkpoint.

### 5.10 Reconstruction errors by class group, on training and evaluation data

- **Models:** the current final recipe (k = 1, p = 0.1): its two 72-class models, its three rotation models and the
  87-class final model.
- **The error:** an image's minimum autoencoder error over all known classes, the score τ0 thresholds.
- **Training rows** use the model's own training images (seen classes only; unseen classes have no training images
  by construction):
  - *in-sample:* the final autoencoder on those images;
  - *out-of-fold:* the 5-fold errors the EVT tails are fitted to.
- **Evaluation rows:**
  - seen sub-classes: seen-val or holdout;
  - unseen sub-classes of seen super-classes: the hidden breeds;
  - an unseen super-class: rotation models only, all images of the held-out animal group;
  - test images.
- **Comparing:** errors are in each model's own feature space, so compare within a model. The ratio column divides by
  the same model's seen-evaluation median. Percentiles are per model, averaged over 2 seeds or 3 rotations.
- **τ0 column:** the share above τ0 uses p_u super 0.001, the recipe's tuned prior. It is descriptive and chose
  nothing.

*Generated* (`results/recon_errors.csv`, `scripts/recon_errors.py`):

<!-- BEGIN table:recon -->
| Model | Data | Images | n | 10th pct | 25th | median | 75th | 90th | Median ÷ seen eval median | Share above τ0 (p_u 0.001) |
|---|---|---|---|---|---|---|---|---|---|---|
| 72-class (2 seeds) | training | seen classes, in-sample | 4,717 | 0.209 | 0.234 | 0.267 | 0.307 | 0.348 | 0.96 | 0.000 |
| 72-class (2 seeds) | training | seen classes, out-of-fold | 4,717 | 0.220 | 0.248 | 0.284 | 0.328 | 0.372 | 1.02 | 0.000 |
| 72-class (2 seeds) | evaluation | seen sub-classes (seen-val A+B) | 525 | 0.221 | 0.246 | 0.280 | 0.325 | 0.371 | 1.00 | 0.000 |
| 72-class (2 seeds) | evaluation | unseen sub-classes of seen super-classes (hidden A+B) | 1,046 | 0.344 | 0.401 | 0.472 | 0.569 | 0.649 | 1.69 | 0.062 |
| 72-class (2 seeds) | evaluation | test images | 11,180 | 0.308 | 0.445 | 0.606 | 0.727 | 0.775 | 2.17 | 0.328 |
| rotation (3 held-out super-classes) | training | seen classes, in-sample | 3,145 (mean per rotation) | 0.205 | 0.229 | 0.261 | 0.300 | 0.341 | 0.94 | 0.000 |
| rotation (3 held-out super-classes) | training | seen classes, out-of-fold | 3,145 (mean per rotation) | 0.218 | 0.245 | 0.280 | 0.325 | 0.371 | 1.01 | 0.000 |
| rotation (3 held-out super-classes) | evaluation | seen sub-classes (seen-val) | 350 (mean per rotation) | 0.221 | 0.243 | 0.277 | 0.327 | 0.374 | 1.00 | 0.000 |
| rotation (3 held-out super-classes) | evaluation | unseen sub-classes of seen super-classes | 697 (mean per rotation) | 0.332 | 0.396 | 0.480 | 0.582 | 0.651 | 1.73 | 0.221 |
| rotation (3 held-out super-classes) | evaluation | unseen super-class (all its images) | 2,096 (mean per rotation) | 0.749 | 0.770 | 0.792 | 0.811 | 0.825 | 2.86 | 1.000 |
| rotation (3 held-out super-classes) | evaluation | test images | 11,180 (mean per rotation) | 0.353 | 0.536 | 0.726 | 0.791 | 0.813 | 2.62 | 0.688 |
| 87-class final | training | seen classes, in-sample | 5,658 | 0.209 | 0.234 | 0.267 | 0.307 | 0.348 | 0.94 | 0.000 |
| 87-class final | training | seen classes, out-of-fold | 5,658 | 0.218 | 0.244 | 0.279 | 0.323 | 0.367 | 0.98 | 0.000 |
| 87-class final | evaluation | seen sub-classes (holdout) | 630 | 0.215 | 0.245 | 0.284 | 0.330 | 0.370 | 1.00 | 0.000 |
| 87-class final | evaluation | test images | 11,180 | 0.285 | 0.401 | 0.570 | 0.721 | 0.767 | 2.01 | 0.335 |
<!-- END table:recon -->

- **Training and held-out seen images match.** The out-of-fold errors, which the thresholds are fitted to, have the
  same distribution as seen evaluation images (ratio 0.98–1.02). In-sample errors are slightly lower (0.94–0.96):
  mild memorisation, which is why the fits use out-of-fold errors.
- **Unseen breeds of a seen animal** sit at about 1.7× the seen median, with a broad spread.
- **A whole unseen animal group sits at about 2.9×, in a narrow band** (10th–90th percentile 0.75–0.83). All of it
  is above τ0.
- **Test images fall between, over the whole range.** Their median is 2.0–2.6× the seen median. Their 10th
  percentile is close to seen images and their upper quarter is close to an unseen super-class.
  - This fits either explanation in §5.7: a mixture of known, new-breed and new-animal images, or a shift that
    raises every error.
  - No novel share is inferred from it.

### 5.11 Baseline: max-softmax thresholding, reported on group B (2026-12-16)

**Why group B, not the test set.**
- **Limited submissions.** Leaderboard submissions are limited, and they are kept for the final model.
- **Unlabelled test set.** The test set has no labels on our side. It allows no per-group breakdown, no confidence
  interval and no paired comparison between methods, and every look costs a submission.
- **Clean held-out set.** Group B (seen-val B + hidden group B) was fixed with the splits before any experiment. No
  choice for any row below, or anywhere else in the project, was made on it. That makes it a clean held-out set for
  comparing methods under identical conditions.

**Caveats of reporting on group B.**
1. **No novel super-class.** B holds only unseen breeds of known animals, so novel-animal detection comes from the
   final recipe's three rotation models (seed 0). Each holds out a whole, very different animal group, which may be
   easier to detect than the test set's novel animals.
2. **Small.** B has 243 seen + 449 hidden images, from only 6 unseen breeds. The CIs below come from an image-level
   bootstrap and do not capture breed-to-breed variance, which is large. One breed (king penguin) is called a new
   animal by every method, and it alone costs about 0.11 of hidden-breed super-class accuracy (per-breed table
   below).
3. **No distribution shift.** B is drawn from the training distribution, so it cannot show the test-set shift of
   §5.7. Absolute B numbers probably overstate leaderboard performance. What B supports is the comparison between
   methods, not a prediction of the leaderboard.
4. **Held out, not unseen.** Our method's B numbers appeared in earlier tables (they were never used to choose).
5. **72-class models.** The submitted model is the 87-class retrain, which trained on B's breeds. Every row uses the
   final recipe's 72-class models (seeds 0 and 1).

**Setup** (`scripts/run_baselines.py`, `src/nndl/baselines.py`; nothing is retrained, about 20 s on CPU):
- **What changes:** every row uses the same model, the same head and the same two-level rule (§3.4). Only the
  novelty score and/or the thresholds change.
- **Baseline score:** max-softmax (Hendrycks & Gimpel, ICLR 2017). The super-class score is 1 − P(ŝ); the sub-class
  score is 1 − max_{j∈ŝ} p_j / P(ŝ). Higher means more novel.
- **Baseline thresholds:** max-softmax has no non-match proxy for an EVT fit, so its thresholds come from held-out
  known images:
  - τ is the (1 − α) quantile of the seen-val A scores, per predicted super-class for τ_sub;
  - α = 0 is their maximum, and λ > 0 gives τ = max + λ·(max − median), so a threshold can sit above every known
    score, as the EVT tail allows;
  - grids: super α ∈ {0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0} and λ ∈ {0.25, 0.5, 0.75, 1, 2, …, 128}; sub
    α ∈ {0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0} and λ ∈ {0.5, 1}.
- **Choice,** as in §3.5: α_super on balanced super-class accuracy A, with each rotation model applying the same
  α / λ to its own seen-val A scores; then α_sub on score A. Both use the two-seed mean, and ties go to the looser
  threshold.
- **The grid edge was binding.** The grid first stopped at the seen-val A maximum (λ = 0), and both quantile rows
  picked that edge on A. It was extended, as the p_u floor was in §5.8, until both A-side picks were interior. The
  capped run's B numbers were seen at the time.
- **"C2AE, same thresholds as baseline"** puts the autoencoder errors through the identical quantile protocol, so
  this row differs from the baseline only in the score.
- **CIs:** 10,000 stratified bootstrap resamples of the seen-val B and hidden-B images. The resamples are shared
  across rows, so Δ is paired. The score is the two-seed mean.

*Generated* (`results/baselines_summary.csv`; rotation columns are the mean of the three seed-0 rotation models):

<!-- BEGIN table:baselines -->
| Method | Thresholds (chosen on A + rotations) | Score A | Score B [95% CI] | Δ score B vs ours [paired 95% CI] | Score B per seed (s0 / s1) | Seen super acc B | Seen sub acc B | Hidden-breed super acc B | Hidden-breed sub → novel B | Rotation detection (novel animal) | Rotation: hidden breeds called novel super | Novel-breed AUROC B | Rotation AUROC |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Max-softmax (baseline) | seen-val A quantile: super max + 16·(max − median), sub rate 0.2 | 0.906 | **0.914** [0.900, 0.928] | -0.013 [-0.024, -0.001] | 0.917 / 0.910 | 1.000 | 0.813 | 0.888 | 0.955 | 0.984 | 0.106 | 0.969 | 1.000 |
| C2AE, same thresholds as baseline | seen-val A quantile: super max + 0.75·(max − median), sub rate 0.1 | 0.924 | **0.927** [0.915, 0.939] | +0.001 [-0.004, +0.006] | 0.933 / 0.922 | 1.000 | 0.887 | 0.888 | 0.935 | 0.994 | 0.130 | 0.972 | 1.000 |
| C2AE + EVT, tuned priors (ours, submitted) | EVT p_u 0.001 / 0.4 | 0.925 | **0.926** [0.914, 0.938] | – | 0.928 / 0.925 | 1.000 | 0.895 | 0.878 | 0.933 | 1.000 | 0.221 | 0.972 | 1.000 |
| C2AE + EVT, guide priors | EVT p_u 0.28 / 0.5 | 0.751 | **0.726** [0.709, 0.742] | -0.201 [-0.214, -0.187] | 0.732 / 0.720 | 0.944 | 0.856 | 0.148 | 0.954 | 1.000 | 0.588 | 0.972 | 1.000 |
<!-- END table:baselines -->

*Generated:* hidden group B per breed, mean of 2 seeds (`results/baselines_per_breed.csv`):

<!-- BEGIN table:baselines_breed -->
| Hidden breed (sub-class) | Super-class | Images | Max-softmax (baseline): super acc / sub → novel | C2AE, same thresholds as baseline: super acc / sub → novel | C2AE + EVT, tuned priors (ours, submitted): super acc / sub → novel | C2AE + EVT, guide priors: super acc / sub → novel |
|---|---|---|---|---|---|---|
| king penguin (20) | bird | 50 | 0.01 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 | 0.00 / 1.00 |
| Sealyham terrier (38) | dog | 49 | 0.99 / 1.00 | 1.00 / 0.94 | 1.00 / 0.97 | 0.40 / 0.98 |
| papillon (46) | dog | 100 | 1.00 / 1.00 | 1.00 / 1.00 | 1.00 / 1.00 | 0.00 / 1.00 |
| European fire salamander (50) | reptile | 100 | 1.00 / 0.97 | 1.00 / 0.93 | 1.00 / 0.91 | 0.20 / 0.94 |
| loggerhead (55) | reptile | 50 | 1.00 / 0.66 | 1.00 / 0.63 | 1.00 / 0.61 | 0.55 / 0.73 |
| chickadee (75) | bird | 100 | 0.99 / 1.00 | 0.99 / 1.00 | 0.95 / 1.00 | 0.00 / 1.00 |
<!-- END table:baselines_breed -->

- **Leaderboard CSV for the baseline** (`scripts/baseline_submission.py`, 2026-12-16):
  `outputs/submissions/msp_baseline_test_predictions.csv`, with a tracked copy and details in
  `results/submissions/`. It has 11,180 rows and passes `check_csv`. sha256:
  `657f567b0b66f97df65e624d491522458e7a62ab956c411f406d7088cdb0d951`.
  - **Model:** the same 87-class final model as the current submission (§1.1), with max-softmax in place of the C2AE.
  - **Thresholds:** the settings chosen on the 72-class models carry over (λ 16, α_sub 0.2), as the EVT priors do.
    τ0 and τ_sub are recomputed from this model's max-softmax scores on seen-val A, which is in its holdout:
    τ0 = 0.0202, and τ_sub = 6.9e-5 / 4.2e-4 / 1.0e-4 for bird / dog / reptile.
  - **Holdout** (the 348 holdout images not used for thresholds): super-class accuracy 1.000, sub-class accuracy
    0.802, 19.8% called a new breed. The submitted C2AE model scores 0.837 with 15.7% called a new breed on all 630.
  - **Test (descriptive):** 34.2% output as a new animal and 82.0% as a new breed. It agrees with the current
    submission on 95.2% of super-class and 92.0% of sub-class labels.

**Leaderboard results** (all three of our submissions; percentages as the leaderboard shows them; cross-entropy
columns not recorded; best of our three in bold). Each leaderboard entry is matched to its CSV by write time: the CSV
was written 11, 52 and 2 minutes before the entry, respectively.

| Model (leaderboard name, submitted ET) | Super acc | Seen super | Unseen super | Sub acc | Seen sub | Unseen sub |
|---|---|---|---|---|---|---|
| Course baseline CLIP/B-32 (from the competition PDF) | 80.42 | 99.14 | 32.91 | – (printed as "1310") | 60.75 | 0.24 |
| First submission: C2AE + EVT, no colour aug, p_u 0.002 / 0.3 ("model 1", Dec 13 12:15) | 90.29 | 88.13 | **95.76** | **91.99** | **77.49** | 95.91 |
| Current submission: C2AE + EVT, colour aug, p_u 0.001 / 0.4 ("model 2", Dec 14 15:57) | **91.98** | **90.62** | 95.41 | 91.59 | 74.25 | **96.27** |
| Max-softmax baseline on the current submission's model ("baseline", Dec 15 22:02) | 90.89 | 89.40 | 94.65 | 90.16 | 69.29 | 95.80 |
| *Group B + rotations, 72-class models (2 seeds):* current recipe, C2AE + EVT | – | 92.1 | 100.0 (rotation detection) | – | 89.5 | 93.3 |
| *Group B + rotations, 72-class models (2 seeds):* max-softmax baseline | – | 92.7 | 98.4 (rotation detection) | – | 81.3 | 95.5 |

- **Column definitions:** this assumes the leaderboard uses the course's evaluation script in
  `simple_cnn_demo.ipynb`.
  - *Seen super:* all images of the three known super-classes, known and new breeds alike.
  - *Unseen super:* novel-animal images.
  - *Seen sub:* known breeds.
  - *Unseen sub:* every image whose true sub-class is novel, novel animals included.
- **Group-B rows:** seen super pools seen-val B with hidden group B; unseen super is the rotation detection rate.
  Overall accuracies are not computed for B.
- **C2AE vs max-softmax on test.** This is the same 87-class model, with only the novelty score changed.
  - The C2AE (current submission) is ahead on all six numbers: super +1.09, seen super +1.22, unseen super +0.76,
    sub +1.43, seen sub +4.96, unseen sub +0.47 points.
  - The largest gap is seen-breed sub-class accuracy, as on group B (89.5 vs 81.3 there).
  - The test therefore agrees with the group-B ranking. It is one submission per method, with no interval.
- **Against the course baseline:**
  - *Ahead:* all three of our submissions are far ahead on unseen classes (super 94.65–95.76 vs 32.91, sub
    95.80–96.27 vs 0.24) and on seen sub-classes (69.29–77.49 vs 60.75).
  - *Behind:* they are behind on seen super-classes (88.13–90.62 vs 99.14), because they call some known-animal
    images a new animal, which the course baseline almost never does.
- **Against group B,** the test confirms caveats 1 and 3 for both methods:
  - *New-breed output is about the same* (C2AE 96.27 vs 93.3, max-softmax 95.80 vs 95.5).
  - *New-animal detection is lower on test* than on the rotations (C2AE 95.41 vs 100.0, max-softmax 94.65 vs 98.4).
    Holding out a whole training super-class is easier than the test's novel animals.
  - *Seen-breed sub-class accuracy drops most:* C2AE 74.25 against 89.5 on group B and 83.7 on the holdout;
    max-softmax 69.29 against 81.3 and 80.2. Group B overstates performance on known breeds, through a shift,
    harder test images, or both.
  - *Seen super accuracy is a little lower* (C2AE 90.62 vs 92.1, max-softmax 89.40 vs 92.7).
- **First vs current submission (colour augmentation, §5.9):** neither dominates.
  - The current submission is ahead on super-class (91.98 vs 90.29; seen super 90.62 vs 88.13) and behind on
    sub-class (91.59 vs 91.99; seen sub 74.25 vs 77.49).
  - The seen-sub gap matches its higher sub-class prior (p_u sub 0.4 vs 0.3), which calls more known images a new
    breed (holdout 15.7% vs 12.9%, §1.1).

Findings:
- **Max-softmax is a strong baseline once its thresholds are tuned on A.**
  - Score B is 0.914 [0.900, 0.928] against 0.926 [0.914, 0.938] for our submitted method, a paired Δ of −0.013
    [−0.024, −0.001].
  - Both baseline seeds are below both of ours, on A and on B.
  - The gap is small, the paired CI only just excludes zero, and it rests on 6 breeds (caveat 2).
- **The baseline loses at the sub-class level.**
  - To output 95.5% of hidden breeds as a new breed, its sub-class threshold also calls 18.7% of seen B images a new
    breed, against 10.5% for ours. Seen sub-class accuracy B is 0.813 against 0.895.
  - Novel-breed AUROC is lower on A (0.897 vs 0.913) and close on B (0.969 vs 0.972).
- **The super-class level is roughly even.**
  - Hidden-breed super-class accuracy B is 0.888 vs 0.878.
  - The baseline detects 98.4% of a held-out animal group against 100%.
  - On the rotation models it calls fewer hidden breeds a new animal (0.106 vs 0.221).
- **Through the same quantile thresholds, the C2AE matches the submitted method** (0.927, Δ +0.001
  [−0.004, +0.006]). Once both are tuned on A, the EVT thresholds and the simpler quantile rule end up equivalent.
  The C2AE's edge over max-softmax comes from its score, not from the EVT machinery.
- **The threshold matters far more than the score.** At the guide's priors, the same C2AE scores 0.726 on B. That is
  0.20 below its tuned version and 0.19 below the max-softmax baseline.
- **Per breed:**
  - Every method calls the king penguin a new animal, so hidden-breed super-class accuracy B is capped near 0.89 for
    all of them.
  - The loggerhead turtle is the hardest new breed to flag: only 61–66% of its images are output as novel sub-class
    by any tuned method, likely because it is close to the known turtles.

## 6. Open questions

- **Test-set shift vs novel share (§5.7, §5.10):** every submission's seen-breed accuracy on test is 9–11 points below
  its holdout, which points to some shift. Whether the test set is also mostly novel is still open.
- **Backbone:** keep DINOv2 ViT-B/14 (current) or switch to ViT-L/14 (no gain found, 3× cost).
- **strong_nm loss weights:** they help CLIP's novel-breed AUROC beyond noise but change no tuned score. The guide's
  defaults were kept.
- **Colour augmentation:** its 0.007 gain on group A rests on two seeds and is not monotone in the greyscale rate.
  The leaderboard does not separate them either: the colour model is ahead on super-class accuracy (91.98 vs 90.29)
  and behind on sub-class (91.59 vs 91.99).
- **C2AE vs max-softmax (§5.11):** the C2AE beats tuned max-softmax by 0.013 on group B. The paired CI only just
  excludes zero, and it rests on 6 unseen breeds. The leaderboard agrees: on the same model, the C2AE is ahead on all
  six numbers (sub-class +1.43, seen sub +4.96 points). That is one submission each.
- **Seeds:** most comparisons rest on two seeds. Differences under about 0.005 in score A are within seed spread.

## 7. Reproducing the experiments

```bash
uv sync                                    # Linux pins torch 2.14.1+cu126
scripts/prepare_data.sh                    # unzip data/*_images.zip
uv run python scripts/run_probes.py        # probes, probe AE/EVT, probe rotations (~45 min)
scripts/queue_s1.sh                        # S1 full FT / LP-FT, LR sweep, rotation 0
scripts/queue_ae.sh                        # autoencoder sweeps (~3 h)
scripts/queue_s2.sh; scripts/queue_s3.sh   # S2, dropout rate, LP-FT LR
uv run python scripts/run_finetune.py --group final --backbone dinov2_vit_b14 --method lpft --seed 0 \
    --epochs 20 --aug --dropout 0.75 --space final --p-u-super 0.002 --p-u-sub 0.3
scripts/queue_final.sh                     # the final recipe's three rotations
scripts/queue_vitl.sh; scripts/queue_vitl_rotations.sh   # DINOv2 ViT-L/14
scripts/queue_cj.sh cj-strength 0.5:0 1:0 2:0            # colour jitter strength (§5.9)
scripts/queue_cj.sh cj-gray 1:0.05 1:0.1 1:0.2           # random greyscale at k = 1
uv run python scripts/sweep_thresholds.py --glob '*_cj*_main' --tag cj --no-probes
uv run python scripts/run_finetune.py --group final-cj --backbone dinov2_vit_b14 --method lpft --seed 0 \
    --epochs 20 --aug --dropout 0.75 --jitter 1 --gray 0.1 --space final --p-u-super 0.001 --p-u-sub 0.4
uv run python scripts/sweep_thresholds.py  # threshold sweep over every saved model
uv run python scripts/run_baselines.py     # max-softmax baseline vs C2AE on group B (§5.11; needs the cj1_gs0.1 runs)
scripts/export_results.sh                  # copy summaries into results/
uv run python scripts/make_report_tables.py
uv run python scripts/report_plots.py REPORT.md results/figures   # 32 matplotlib figures from the tables above
uv run python scripts/build_artifact_data.py   # results/artifact/baseline_data.json (results page data)
```

## Appendix A. Every run

### A1. Main-space runs (72 classes, guide thresholds)

*Generated* (`results/run_metrics/*.json`):

<!-- BEGIN table:runs_main -->
| Run | W&B group | Seed | Train min | Closed sub acc A / B | Score A / B (guide p_u 0.28 / 0.5) | Hidden super acc A (guide) | AE AUROC A / B | MSP AUROC A / B | Seen-val false novel super | Seen-val false novel sub |
|---|---|---|---|---|---|---|---|---|---|---|
| `full_clip_vit_b16_lr0.0001_s0_e10_main` | s1-lr | 0 | 5.5 | 0.954 / 0.984 | 0.683 / 0.723 | 0.281 | 0.858 / 0.935 | 0.838 / 0.944 | 0.114 | 0.181 |
| `full_clip_vit_b16_lr1e-05_s0_e10_main` | s1-lr | 0 | 5.4 | 0.972 / 0.979 | 0.650 / 0.649 | 0.219 | 0.862 / 0.955 | 0.878 / 0.963 | 0.183 | 0.248 |
| `full_clip_vit_b16_lr3e-05_s0_e10_main` | s1-ft | 0 | 6.0 | 0.975 / 0.975 | 0.670 / 0.684 | 0.253 | 0.863 / 0.927 | 0.869 / 0.942 | 0.152 | 0.208 |
| `full_clip_vit_b16_lr3e-05_s1_e10_main` | s1-ft | 1 | 5.5 | 0.968 / 0.988 | 0.667 / 0.686 | 0.261 | 0.845 / 0.942 | 0.806 / 0.949 | 0.143 | 0.206 |
| `full_dinov2_vit_b14_lr3e-05_s0_e10_main` | s1-ft | 0 | 5.1 | 0.975 / 0.992 | 0.679 / 0.665 | 0.198 | 0.902 / 0.957 | 0.895 / 0.963 | 0.150 | 0.175 |
| `full_dinov2_vit_b14_lr3e-05_s1_e10_main` | s1-ft | 1 | 5.2 | 0.975 / 0.992 | 0.670 / 0.670 | 0.173 | 0.908 / 0.971 | 0.873 / 0.981 | 0.156 | 0.183 |
| `full_dinov2_vit_l14_lr3e-05_s0_e10_main` | s1-ft | 0 | 15.9 | 0.986 / 0.988 | 0.692 / 0.689 | 0.235 | 0.888 / 0.973 | 0.890 / 0.971 | 0.116 | 0.154 |
| `full_dinov2_vit_l14_lr3e-05_s1_e10_main` | s1-ft | 1 | 16.0 | 0.986 / 0.988 | 0.701 / 0.705 | 0.265 | 0.899 / 0.983 | 0.885 / 0.983 | 0.101 | 0.133 |
| `full_sup_vit_b16_lr0.0001_s0_e10_main` | s1-lr | 0 | 5.6 | 0.972 / 0.971 | 0.662 / 0.661 | 0.152 | 0.912 / 0.966 | 0.826 / 0.938 | 0.156 | 0.215 |
| `full_sup_vit_b16_lr1e-05_s0_e10_main` | s1-lr | 0 | 5.6 | 0.972 / 0.979 | 0.644 / 0.657 | 0.201 | 0.893 / 0.949 | 0.864 / 0.964 | 0.143 | 0.318 |
| `full_sup_vit_b16_lr3e-05_s0_e10_main` | s1-ft | 0 | 6.2 | 0.968 / 0.967 | 0.664 / 0.656 | 0.178 | 0.904 / 0.953 | 0.875 / 0.968 | 0.150 | 0.238 |
| `full_sup_vit_b16_lr3e-05_s1_e10_main` | s1-ft | 1 | 5.6 | 0.968 / 0.975 | 0.652 / 0.651 | 0.169 | 0.907 / 0.965 | 0.875 / 0.967 | 0.164 | 0.253 |
| `lpft_clip_vit_b16_lr0.0001_s0_e20_aug_do0.5_main` | s2-lr | 0 | 11.1 | 0.982 / 0.984 | 0.751 / 0.770 | 0.481 | 0.854 / 0.930 | 0.852 / 0.932 | 0.067 | 0.179 |
| `lpft_clip_vit_b16_lr0.0001_s1_e20_aug_do0.5_main` | s2-lr | 1 | 11.2 | 0.975 / 0.971 | 0.760 / 0.769 | 0.479 | 0.862 / 0.928 | 0.832 / 0.930 | 0.050 | 0.166 |
| `lpft_clip_vit_b16_lr1e-05_s0_e20_aug_do0.5_main` | s2-lr | 0 | 11.1 | 0.979 / 0.988 | 0.764 / 0.769 | 0.590 | 0.841 / 0.943 | 0.881 / 0.967 | 0.051 | 0.223 |
| `lpft_clip_vit_b16_lr1e-05_s1_e20_aug_do0.5_main` | s2-lr | 1 | 11.1 | 0.975 / 0.988 | 0.770 / 0.794 | 0.585 | 0.840 / 0.918 | 0.888 / 0.970 | 0.048 | 0.223 |
| `lpft_clip_vit_b16_lr3e-05_s0_e10_main` | s1-lpft | 0 | 5.5 | 0.982 / 0.979 | 0.738 / 0.748 | 0.538 | 0.824 / 0.907 | 0.884 / 0.956 | 0.091 | 0.234 |
| `lpft_clip_vit_b16_lr3e-05_s0_e20_aug_do0.1_main` | s2-dropout | 0 | 11.0 | 0.979 / 0.992 | 0.790 / 0.771 | 0.606 | 0.857 / 0.953 | 0.892 / 0.966 | 0.034 | 0.170 |
| `lpft_clip_vit_b16_lr3e-05_s0_e20_aug_do0.25_main` | s2-dropout | 0 | 11.1 | 0.986 / 0.988 | 0.781 / 0.783 | 0.554 | 0.873 / 0.940 | 0.889 / 0.954 | 0.042 | 0.189 |
| `lpft_clip_vit_b16_lr3e-05_s0_e20_aug_do0.5_main` | s2 | 0 | 12.7 | 0.979 / 0.984 | 0.772 / 0.774 | 0.524 | 0.856 / 0.944 | 0.907 / 0.967 | 0.040 | 0.170 |
| `lpft_clip_vit_b16_lr3e-05_s0_e20_aug_do0.75_main` | s2-dropout | 0 | 11.0 | 0.979 / 0.975 | 0.749 / 0.765 | 0.446 | 0.874 / 0.969 | 0.880 / 0.965 | 0.046 | 0.109 |
| `lpft_clip_vit_b16_lr3e-05_s0_e20_aug_main` | s2 | 0 | 12.0 | 0.979 / 0.988 | 0.776 / 0.772 | 0.590 | 0.847 / 0.940 | 0.870 / 0.963 | 0.048 | 0.206 |
| `lpft_clip_vit_b16_lr3e-05_s0_e20_do0.5_main` | s2 | 0 | 13.6 | 0.972 / 0.979 | 0.728 / 0.725 | 0.412 | 0.855 / 0.957 | 0.847 / 0.950 | 0.072 | 0.141 |
| `lpft_clip_vit_b16_lr3e-05_s0_e20_main` | s2 | 0 | 11.1 | 0.982 / 0.988 | 0.724 / 0.725 | 0.494 | 0.818 / 0.927 | 0.854 / 0.956 | 0.091 | 0.230 |
| `lpft_clip_vit_b16_lr3e-05_s1_e10_main` | s1-lpft | 1 | 5.5 | 0.965 / 0.988 | 0.738 / 0.760 | 0.539 | 0.818 / 0.938 | 0.883 / 0.939 | 0.067 | 0.213 |
| `lpft_clip_vit_b16_lr3e-05_s1_e20_aug_do0.1_main` | s2-dropout | 1 | 11.1 | 0.982 / 0.992 | 0.767 / 0.786 | 0.528 | 0.855 / 0.940 | 0.896 / 0.957 | 0.053 | 0.187 |
| `lpft_clip_vit_b16_lr3e-05_s1_e20_aug_do0.25_main` | s2-dropout | 1 | 11.1 | 0.979 / 0.988 | 0.774 / 0.794 | 0.546 | 0.858 / 0.933 | 0.883 / 0.958 | 0.048 | 0.187 |
| `lpft_clip_vit_b16_lr3e-05_s1_e20_aug_do0.5_main` | s2 | 1 | 12.2 | 0.972 / 0.984 | 0.769 / 0.774 | 0.501 | 0.882 / 0.946 | 0.896 / 0.957 | 0.038 | 0.173 |
| `lpft_clip_vit_b16_lr3e-05_s1_e20_aug_do0.75_main` | s2-dropout | 1 | 11.1 | 0.979 / 0.979 | 0.761 / 0.765 | 0.474 | 0.876 / 0.966 | 0.894 / 0.953 | 0.042 | 0.116 |
| `lpft_clip_vit_b16_lr3e-05_s1_e20_aug_main` | s2 | 1 | 12.8 | 0.968 / 0.984 | 0.778 / 0.803 | 0.571 | 0.864 / 0.910 | 0.885 / 0.960 | 0.053 | 0.225 |
| `lpft_clip_vit_b16_lr3e-05_s1_e20_do0.5_main` | s2 | 1 | 12.9 | 0.979 / 0.979 | 0.727 / 0.727 | 0.369 | 0.859 / 0.938 | 0.891 / 0.964 | 0.070 | 0.150 |
| `lpft_clip_vit_b16_lr3e-05_s1_e20_main` | s2 | 1 | 12.8 | 0.972 / 0.975 | 0.729 / 0.713 | 0.429 | 0.865 / 0.923 | 0.873 / 0.956 | 0.101 | 0.230 |
| `lpft_dinov2_vit_b14_lr0.0001_s0_e20_aug_do0.5_main` | s2-lr | 0 | 10.5 | 0.989 / 0.984 | 0.753 / 0.729 | 0.410 | 0.892 / 0.960 | 0.845 / 0.940 | 0.055 | 0.149 |
| `lpft_dinov2_vit_b14_lr0.0001_s1_e20_aug_do0.5_main` | s2-lr | 1 | 10.5 | 0.982 / 0.992 | 0.738 / 0.739 | 0.345 | 0.896 / 0.967 | 0.849 / 0.938 | 0.055 | 0.141 |
| `lpft_dinov2_vit_b14_lr1e-05_s0_e20_aug_do0.5_main` | s2-lr | 0 | 10.5 | 0.982 / 0.988 | 0.719 / 0.694 | 0.348 | 0.886 / 0.974 | 0.909 / 0.971 | 0.076 | 0.227 |
| `lpft_dinov2_vit_b14_lr1e-05_s1_e20_aug_do0.5_main` | s2-lr | 1 | 10.5 | 0.979 / 0.992 | 0.737 / 0.709 | 0.397 | 0.880 / 0.972 | 0.909 / 0.970 | 0.072 | 0.206 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e10_main` | s1-lpft | 0 | 5.2 | 0.979 / 0.988 | 0.687 / 0.675 | 0.276 | 0.878 / 0.959 | 0.907 / 0.970 | 0.118 | 0.257 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.1_main` | s2-dropout | 0 | 10.4 | 0.979 / 0.988 | 0.735 / 0.686 | 0.402 | 0.887 / 0.974 | 0.916 / 0.977 | 0.055 | 0.232 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.25_main` | s2-dropout | 0 | 10.5 | 0.979 / 0.992 | 0.758 / 0.712 | 0.414 | 0.888 / 0.963 | 0.910 / 0.976 | 0.059 | 0.170 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.5_main` | s2 | 0 | 12.0 | 0.982 / 0.992 | 0.739 / 0.701 | 0.340 | 0.901 / 0.971 | 0.908 / 0.962 | 0.059 | 0.179 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj0.5_main` | cj-strength | 0 | 10.7 | 0.975 / 0.988 | 0.746 / 0.724 | 0.372 | 0.897 / 0.971 | 0.882 / 0.960 | 0.051 | 0.156 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_gs0.05_main` | cj-gray | 0 | 10.7 | 0.986 / 0.992 | 0.771 / 0.726 | 0.425 | 0.894 / 0.976 | 0.895 / 0.969 | 0.042 | 0.147 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_gs0.1_main` | cj-gray | 0 | 10.6 | 0.986 / 0.996 | 0.750 / 0.732 | 0.335 | 0.911 / 0.976 | 0.895 / 0.974 | 0.048 | 0.147 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_gs0.2_main` | cj-gray | 0 | 10.6 | 0.982 / 0.992 | 0.734 / 0.718 | 0.342 | 0.898 / 0.975 | 0.904 / 0.962 | 0.057 | 0.162 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_main` | cj-strength | 0 | 10.6 | 0.979 / 0.992 | 0.747 / 0.717 | 0.362 | 0.899 / 0.979 | 0.900 / 0.967 | 0.053 | 0.147 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj2_main` | cj-strength | 0 | 10.5 | 0.979 / 0.992 | 0.740 / 0.726 | 0.345 | 0.904 / 0.979 | 0.903 / 0.971 | 0.048 | 0.137 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_main` | s2-dropout | 0 | 10.5 | 0.982 / 0.988 | 0.734 / 0.713 | 0.338 | 0.898 / 0.975 | 0.888 / 0.960 | 0.061 | 0.152 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_main` | s2 | 0 | 12.1 | 0.982 / 0.996 | 0.721 / 0.695 | 0.337 | 0.895 / 0.971 | 0.899 / 0.977 | 0.074 | 0.215 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_do0.5_main` | s2 | 0 | 12.0 | 0.972 / 0.984 | 0.693 / 0.678 | 0.275 | 0.876 / 0.964 | 0.857 / 0.957 | 0.128 | 0.198 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_main` | s2 | 0 | 12.0 | 0.972 / 0.979 | 0.687 / 0.672 | 0.303 | 0.870 / 0.962 | 0.883 / 0.951 | 0.126 | 0.236 |
| `lpft_dinov2_vit_b14_lr3e-05_s1_e10_main` | s1-lpft | 1 | 5.1 | 0.982 / 0.988 | 0.694 / 0.685 | 0.263 | 0.894 / 0.949 | 0.909 / 0.969 | 0.095 | 0.250 |
| `lpft_dinov2_vit_b14_lr3e-05_s1_e20_aug_do0.1_main` | s2-dropout | 1 | 10.5 | 0.982 / 0.992 | 0.746 / 0.704 | 0.409 | 0.872 / 0.961 | 0.897 / 0.976 | 0.076 | 0.185 |
| `lpft_dinov2_vit_b14_lr3e-05_s1_e20_aug_do0.25_main` | s2-dropout | 1 | 10.5 | 0.972 / 0.992 | 0.739 / 0.706 | 0.390 | 0.881 / 0.969 | 0.885 / 0.965 | 0.067 | 0.189 |
| `lpft_dinov2_vit_b14_lr3e-05_s1_e20_aug_do0.5_main` | s2 | 1 | 10.4 | 0.972 / 0.996 | 0.738 / 0.713 | 0.347 | 0.899 / 0.967 | 0.882 / 0.956 | 0.065 | 0.173 |
| `lpft_dinov2_vit_b14_lr3e-05_s1_e20_aug_do0.75_cj0.5_main` | cj-strength | 1 | 10.7 | 0.979 / 0.996 | 0.741 / 0.724 | 0.337 | 0.904 / 0.963 | 0.893 / 0.969 | 0.053 | 0.160 |
| `lpft_dinov2_vit_b14_lr3e-05_s1_e20_aug_do0.75_cj1_gs0.05_main` | cj-gray | 1 | 10.8 | 0.989 / 0.996 | 0.751 / 0.726 | 0.384 | 0.894 / 0.966 | 0.872 / 0.970 | 0.059 | 0.139 |
| `lpft_dinov2_vit_b14_lr3e-05_s1_e20_aug_do0.75_cj1_gs0.1_main` | cj-gray | 1 | 10.7 | 0.979 / 0.996 | 0.752 / 0.720 | 0.345 | 0.915 / 0.967 | 0.899 / 0.965 | 0.051 | 0.131 |
| `lpft_dinov2_vit_b14_lr3e-05_s1_e20_aug_do0.75_cj1_gs0.2_main` | cj-gray | 1 | 10.6 | 0.979 / 0.996 | 0.762 / 0.721 | 0.392 | 0.901 / 0.972 | 0.890 / 0.966 | 0.042 | 0.143 |
| `lpft_dinov2_vit_b14_lr3e-05_s1_e20_aug_do0.75_cj1_main` | cj-strength | 1 | 10.7 | 0.986 / 0.988 | 0.761 / 0.720 | 0.405 | 0.891 / 0.956 | 0.886 / 0.960 | 0.057 | 0.137 |
| `lpft_dinov2_vit_b14_lr3e-05_s1_e20_aug_do0.75_cj2_main` | cj-strength | 1 | 10.6 | 0.982 / 0.996 | 0.769 / 0.734 | 0.454 | 0.878 / 0.957 | 0.880 / 0.964 | 0.040 | 0.143 |
| `lpft_dinov2_vit_b14_lr3e-05_s1_e20_aug_do0.75_main` | s2-dropout | 1 | 10.5 | 0.982 / 0.996 | 0.742 / 0.706 | 0.348 | 0.898 / 0.971 | 0.882 / 0.975 | 0.067 | 0.154 |
| `lpft_dinov2_vit_b14_lr3e-05_s1_e20_aug_main` | s2 | 1 | 11.5 | 0.979 / 0.992 | 0.730 / 0.707 | 0.362 | 0.887 / 0.968 | 0.901 / 0.973 | 0.078 | 0.189 |
| `lpft_dinov2_vit_b14_lr3e-05_s1_e20_do0.5_main` | s2 | 1 | 10.5 | 0.986 / 0.984 | 0.715 / 0.695 | 0.315 | 0.883 / 0.953 | 0.875 / 0.952 | 0.099 | 0.179 |
| `lpft_dinov2_vit_b14_lr3e-05_s1_e20_main` | s2 | 1 | 11.5 | 0.965 / 0.975 | 0.680 / 0.685 | 0.248 | 0.886 / 0.950 | 0.884 / 0.948 | 0.120 | 0.210 |
| `lpft_dinov2_vit_l14_lr3e-05_s0_e10_main` | s1-lpft | 0 | 16.0 | 0.975 / 0.992 | 0.706 / 0.693 | 0.315 | 0.846 / 0.968 | 0.896 / 0.950 | 0.088 | 0.202 |
| `lpft_dinov2_vit_l14_lr3e-05_s0_e20_aug_do0.75_main` | vitl-final-cell | 0 | 32.2 | 0.979 / 0.996 | 0.737 / 0.721 | 0.325 | 0.882 / 0.979 | 0.898 / 0.964 | 0.051 | 0.107 |
| `lpft_dinov2_vit_l14_lr3e-05_s1_e10_main` | s1-lpft | 1 | 16.0 | 0.975 / 0.988 | 0.695 / 0.701 | 0.315 | 0.830 / 0.957 | 0.910 / 0.972 | 0.088 | 0.217 |
| `lpft_dinov2_vit_l14_lr3e-05_s1_e20_aug_do0.75_main` | vitl-final-cell | 1 | 32.3 | 0.979 / 0.996 | 0.737 / 0.726 | 0.343 | 0.868 / 0.981 | 0.915 / 0.971 | 0.053 | 0.095 |
| `lpft_sup_vit_b16_lr3e-05_s0_e10_main` | s1-lpft | 0 | 6.2 | 0.972 / 0.975 | 0.688 / 0.641 | 0.347 | 0.894 / 0.942 | 0.856 / 0.940 | 0.116 | 0.421 |
| `lpft_sup_vit_b16_lr3e-05_s1_e10_main` | s1-lpft | 1 | 5.6 | 0.972 / 0.971 | 0.668 / 0.633 | 0.256 | 0.905 / 0.933 | 0.831 / 0.932 | 0.135 | 0.406 |
<!-- END table:runs_main -->

### A2. Rotation runs

*Generated* (`results/run_metrics/*.json`; p_u 0.28):

<!-- BEGIN table:runs_rotation -->
| Run | W&B group | Held-out super-class | Train min | AE AUROC novel super | MSP AUROC novel super | Detection (p_u 0.28) | False novel (p_u 0.28) | Seen super acc | Seen sub acc |
|---|---|---|---|---|---|---|---|---|---|
| `full_clip_vit_b16_lr3e-05_s0_e10_rotation0` | s1-rotation | 0 | 4.2 | 0.999 | 0.996 | 1.000 | 0.073 | 0.927 | 0.841 |
| `full_dinov2_vit_b14_lr3e-05_s0_e10_rotation0` | s1-rotation | 0 | 3.9 | 1.000 | 1.000 | 1.000 | 0.116 | 0.884 | 0.851 |
| `full_dinov2_vit_l14_lr3e-05_s0_e10_rotation0` | s1-rotation | 0 | 12.3 | 1.000 | 1.000 | 1.000 | 0.076 | 0.924 | 0.857 |
| `full_sup_vit_b16_lr3e-05_s0_e10_rotation0` | s1-rotation | 0 | 4.2 | 1.000 | 1.000 | 1.000 | 0.124 | 0.876 | 0.759 |
| `lpft_clip_vit_b16_lr3e-05_s0_e10_rotation0` | s1-rotation | 0 | 4.2 | 1.000 | 0.990 | 1.000 | 0.024 | 0.976 | 0.781 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e10_rotation0` | s1-rotation | 0 | 4.0 | 1.000 | 1.000 | 1.000 | 0.049 | 0.951 | 0.781 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj0.5_rotation0` | cj-strength-rotation | 0 | 8.3 | 1.000 | 1.000 | 1.000 | 0.011 | 0.989 | 0.857 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj0.5_rotation1` | cj-strength-rotation | 1 | 7.9 | 1.000 | 1.000 | 1.000 | 0.029 | 0.971 | 0.889 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj0.5_rotation2` | cj-strength-rotation | 2 | 7.6 | 1.000 | 1.000 | 1.000 | 0.018 | 0.982 | 0.885 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_gs0.05_rotation0` | cj-gray-rotation | 0 | 8.2 | 1.000 | 1.000 | 1.000 | 0.024 | 0.976 | 0.854 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_gs0.05_rotation1` | cj-gray-rotation | 1 | 7.9 | 1.000 | 1.000 | 1.000 | 0.037 | 0.963 | 0.871 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_gs0.05_rotation2` | cj-gray-rotation | 2 | 7.6 | 1.000 | 1.000 | 1.000 | 0.027 | 0.973 | 0.891 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_gs0.1_rotation0` | cj-gray-rotation | 0 | 8.1 | 1.000 | 1.000 | 1.000 | 0.014 | 0.986 | 0.838 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_gs0.1_rotation1` | cj-gray-rotation | 1 | 7.9 | 1.000 | 1.000 | 1.000 | 0.026 | 0.974 | 0.869 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_gs0.1_rotation2` | cj-gray-rotation | 2 | 7.6 | 1.000 | 1.000 | 1.000 | 0.018 | 0.982 | 0.873 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_gs0.2_rotation0` | cj-gray-rotation | 0 | 4.6 | 1.000 | 1.000 | 1.000 | 0.011 | 0.989 | 0.865 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_gs0.2_rotation1` | cj-gray-rotation | 1 | 7.9 | 1.000 | 1.000 | 1.000 | 0.029 | 0.971 | 0.863 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_gs0.2_rotation2` | cj-gray-rotation | 2 | 7.6 | 1.000 | 1.000 | 1.000 | 0.033 | 0.967 | 0.894 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_rotation0` | cj-strength-rotation | 0 | 8.1 | 1.000 | 1.000 | 1.000 | 0.014 | 0.986 | 0.862 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_rotation1` | cj-strength-rotation | 1 | 7.9 | 1.000 | 1.000 | 1.000 | 0.043 | 0.957 | 0.860 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj1_rotation2` | cj-strength-rotation | 2 | 7.5 | 1.000 | 1.000 | 1.000 | 0.024 | 0.976 | 0.888 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj2_rotation0` | cj-strength-rotation | 0 | 8.1 | 1.000 | 1.000 | 1.000 | 0.011 | 0.989 | 0.846 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj2_rotation1` | cj-strength-rotation | 1 | 7.8 | 1.000 | 1.000 | 1.000 | 0.031 | 0.969 | 0.843 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_cj2_rotation2` | cj-strength-rotation | 2 | 7.5 | 1.000 | 1.000 | 1.000 | 0.015 | 0.985 | 0.885 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_rotation0` | final-rotation | 0 | 8.1 | 1.000 | 1.000 | 1.000 | 0.014 | 0.986 | 0.846 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_rotation1` | final-rotation | 1 | 10.0 | 1.000 | 1.000 | 1.000 | 0.037 | 0.963 | 0.891 |
| `lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_rotation2` | final-rotation | 2 | 7.5 | 1.000 | 1.000 | 1.000 | 0.027 | 0.973 | 0.900 |
| `lpft_dinov2_vit_l14_lr3e-05_s0_e10_rotation0` | s1-rotation | 0 | 12.2 | 1.000 | 1.000 | 1.000 | 0.027 | 0.973 | 0.835 |
| `lpft_dinov2_vit_l14_lr3e-05_s0_e20_aug_do0.75_rotation0` | vitl-final-rotation | 0 | 24.6 | 1.000 | 1.000 | 1.000 | 0.008 | 0.992 | 0.903 |
| `lpft_dinov2_vit_l14_lr3e-05_s0_e20_aug_do0.75_rotation1` | vitl-final-rotation | 1 | 23.9 | 1.000 | 1.000 | 1.000 | 0.017 | 0.983 | 0.920 |
| `lpft_dinov2_vit_l14_lr3e-05_s0_e20_aug_do0.75_rotation2` | vitl-final-rotation | 2 | 22.8 | 1.000 | 1.000 | 1.000 | 0.015 | 0.985 | 0.927 |
| `lpft_sup_vit_b16_lr3e-05_s0_e10_rotation0` | s1-rotation | 0 | 4.2 | 0.998 | 0.999 | 1.000 | 0.097 | 0.903 | 0.541 |
<!-- END table:runs_rotation -->

## Appendix B. Threshold choice for every recipe

*Generated* (`results/threshold_sweep_summary.csv`; out-of-fold fits, seeds pooled, current grid):

<!-- BEGIN table:threshold -->
| Recipe (seeds pooled) | Seeds | Guide 0.28 / 0.5: score A / B | Tuned p_u super / sub | Tuned: score A / B | Bal. super acc A | Rotation detection | Hidden super acc A | Seen sub acc A | Test called novel super (descriptive) | Rate rule: rate / sub: score A / B |
|---|---|---|---|---|---|---|---|---|---|---|
| `full_clip_vit_b16_lr0.0001_e10` | 1 | 0.683 / 0.723 | 0.002 / 0.4 | 0.876 / 0.896 | 0.959 | 0.965 | 0.916 | 0.801 | 0.219 | 2e-4 / 0.4: 0.865 / 0.878 |
| `full_clip_vit_b16_lr1e-05_e10` | 1 | 0.650 / 0.649 | 0.01 / 0.2 | 0.893 / 0.919 | 0.989 | 0.991 | 0.975 | 0.830 | 0.301 | 1e-4 / 0.2: 0.872 / 0.908 |
| `full_clip_vit_b16_lr3e-05_e10` | 2 | 0.668 / 0.685 | 0.002 / 0.4 | 0.874 / 0.893 | 0.959 | 0.965 | 0.920 | 0.789 | 0.368 | 1e-4 / 0.4: 0.854 / 0.882 |
| `full_dinov2_vit_b14_lr3e-05_e10` | 2 | 0.674 / 0.668 | 5e-4 / 0.2 | 0.903 / 0.886 | 0.982 | 1.000 | 0.949 | 0.881 | 0.455 | 1e-4 / 0.2: 0.879 / 0.839 |
| `full_dinov2_vit_l14_lr3e-05_e10` | 2 | 0.696 / 0.697 | 1e-5 / 0.3 | 0.902 / 0.928 | 0.984 | 0.999 | 0.953 | 0.876 | 0.426 | 1e-4 / 0.3: 0.848 / 0.819 |
| `full_sup_vit_b16_lr0.0001_e10` | 1 | 0.662 / 0.661 | 0.002 / 0.2 | 0.894 / 0.826 | 0.963 | 1.000 | 0.888 | 0.858 | 0.524 | 1e-4 / 0.2: 0.872 / 0.813 |
| `full_sup_vit_b16_lr1e-05_e10` | 1 | 0.644 / 0.657 | 0.002 / 0.2 | 0.897 / 0.819 | 0.972 | 1.000 | 0.916 | 0.872 | 0.489 | 1e-4 / 0.2: 0.863 / 0.781 |
| `full_sup_vit_b16_lr3e-05_e10` | 2 | 0.658 / 0.653 | 0.001 / 0.2 | 0.881 / 0.811 | 0.941 | 0.970 | 0.856 | 0.862 | 0.551 | 1e-4 / 0.2: 0.837 / 0.780 |
| `lpft_clip_vit_b16_lr0.0001_e20_aug_do0.5` | 2 | 0.755 / 0.769 | 0.002 / 0.5 | 0.887 / 0.902 | 0.977 | 0.979 | 0.951 | 0.798 | 0.189 | 1e-4 / 0.5: 0.887 / 0.902 |
| `lpft_clip_vit_b16_lr1e-05_e20_aug_do0.5` | 2 | 0.767 / 0.781 | 0.001 / 0.5 | 0.881 / 0.910 | 0.986 | 0.972 | 0.987 | 0.738 | 0.263 | 1e-4 / 0.5: 0.875 / 0.900 |
| `lpft_clip_vit_b16_lr3e-05_e10` | 2 | 0.738 / 0.754 | 0.005 / 0.5 | 0.865 / 0.911 | 0.985 | 0.989 | 0.968 | 0.745 | 0.229 | 2e-4 / 0.5: 0.864 / 0.906 |
| `lpft_clip_vit_b16_lr3e-05_e20` | 2 | 0.727 / 0.719 | 0.005 / 0.5 | 0.879 / 0.911 | 0.988 | 0.989 | 0.977 | 0.745 | 0.124 | 2e-4 / 0.5: 0.877 / 0.899 |
| `lpft_clip_vit_b16_lr3e-05_e20_aug` | 2 | 0.777 / 0.788 | 0.002 / 0.5 | 0.887 / 0.917 | 0.983 | 0.979 | 0.971 | 0.757 | 0.203 | 1e-4 / 0.5: 0.885 / 0.911 |
| `lpft_clip_vit_b16_lr3e-05_e20_aug_do0.1` | 2 | 0.779 / 0.778 | 0.001 / 0.5 | 0.894 / 0.941 | 0.985 | 0.972 | 0.984 | 0.789 | 0.057 | 1e-4 / 0.5: 0.891 / 0.918 |
| `lpft_clip_vit_b16_lr3e-05_e20_aug_do0.25` | 2 | 0.777 / 0.789 | 5e-4 / 0.5 | 0.899 / 0.922 | 0.983 | 0.965 | 0.983 | 0.778 | 0.144 | 2e-4 / 0.5: 0.893 / 0.909 |
| `lpft_clip_vit_b16_lr3e-05_e20_aug_do0.5` | 2 | 0.771 / 0.774 | 0.001 / 0.5 | 0.898 / 0.917 | 0.983 | 0.972 | 0.977 | 0.801 | 0.244 | 1e-4 / 0.5: 0.895 / 0.911 |
| `lpft_clip_vit_b16_lr3e-05_e20_aug_do0.75` | 2 | 0.755 / 0.765 | 2e-4 / 0.5 | 0.892 / 0.930 | 0.968 | 0.958 | 0.947 | 0.851 | 0.262 | 1e-4 / 0.5: 0.883 / 0.921 |
| `lpft_clip_vit_b16_lr3e-05_e20_do0.5` | 2 | 0.728 / 0.726 | 5e-4 / 0.5 | 0.889 / 0.925 | 0.978 | 0.965 | 0.970 | 0.837 | 0.166 | 1e-4 / 0.5: 0.883 / 0.912 |
| `lpft_dinov2_vit_b14_lr0.0001_e20_aug_do0.5` | 2 | 0.746 / 0.734 | 1e-5 / 0.4 | 0.907 / 0.920 | 0.979 | 0.974 | 0.961 | 0.849 | 0.224 | 1e-4 / 0.4: 0.896 / 0.892 |
| `lpft_dinov2_vit_b14_lr1e-05_e20_aug_do0.5` | 2 | 0.728 / 0.702 | 0.002 / 0.3 | 0.905 / 0.923 | 0.993 | 1.000 | 0.980 | 0.848 | 0.374 | 1e-4 / 0.3: 0.899 / 0.886 |
| `lpft_dinov2_vit_b14_lr3e-05_e10` | 2 | 0.691 / 0.680 | 0.002 / 0.3 | 0.911 / 0.919 | 0.995 | 1.000 | 0.984 | 0.837 | 0.322 | 1e-4 / 0.3: 0.906 / 0.907 |
| `lpft_dinov2_vit_b14_lr3e-05_e20` | 2 | 0.684 / 0.678 | 0.002 / 0.4 | 0.903 / 0.913 | 0.997 | 1.000 | 0.992 | 0.800 | 0.229 | 1e-4 / 0.4: 0.899 / 0.902 |
| `lpft_dinov2_vit_b14_lr3e-05_e20_aug` | 2 | 0.726 / 0.701 | 0.002 / 0.2 | 0.905 / 0.904 | 0.991 | 1.000 | 0.973 | 0.899 | 0.365 | 1e-4 / 0.2: 0.899 / 0.855 |
| `lpft_dinov2_vit_b14_lr3e-05_e20_aug_do0.1` | 2 | 0.741 / 0.695 | 0.002 / 0.3 | 0.906 / 0.902 | 0.993 | 1.000 | 0.978 | 0.869 | 0.350 | 1e-4 / 0.3: 0.899 / 0.877 |
| `lpft_dinov2_vit_b14_lr3e-05_e20_aug_do0.25` | 2 | 0.748 / 0.709 | 0.002 / 0.4 | 0.908 / 0.911 | 0.992 | 1.000 | 0.977 | 0.844 | 0.342 | 1e-4 / 0.4: 0.899 / 0.872 |
| `lpft_dinov2_vit_b14_lr3e-05_e20_aug_do0.5` | 2 | 0.739 / 0.707 | 0.002 / 0.4 | 0.916 / 0.903 | 0.995 | 1.000 | 0.985 | 0.867 | 0.366 | 1e-4 / 0.4: 0.906 / 0.885 |
| `lpft_dinov2_vit_b14_lr3e-05_e20_aug_do0.75` | 2 | 0.738 / 0.709 | 0.002 / 0.3 | 0.918 / 0.927 | 0.993 | 0.999 | 0.980 | 0.904 | 0.346 | 1e-4 / 0.3: 0.907 / 0.892 |
| `lpft_dinov2_vit_b14_lr3e-05_e20_do0.5` | 2 | 0.704 / 0.687 | 0.002 / 0.5 | 0.901 / 0.893 | 0.993 | 1.000 | 0.978 | 0.801 | 0.354 | 1e-4 / 0.5: 0.892 / 0.851 |
| `lpft_dinov2_vit_l14_lr3e-05_e10` | 2 | 0.700 / 0.697 | 0.002 / 0.2 | 0.896 / 0.881 | 0.989 | 1.000 | 0.966 | 0.897 | 0.404 | 1e-4 / 0.2: 0.889 / 0.861 |
| `lpft_dinov2_vit_l14_lr3e-05_e20_aug_do0.75` | 2 | 0.737 / 0.723 | 5e-4 / 0.5 | 0.909 / 0.907 | 0.990 | 1.000 | 0.971 | 0.876 | 0.422 | 1e-4 / 0.5: 0.886 / 0.863 |
| `lpft_sup_vit_b16_lr3e-05_e10` | 2 | 0.678 / 0.637 | 0.1 / 0.4 | 0.894 / 0.902 | 0.993 | 1.000 | 0.978 | 0.711 | 0.210 | 0.005 / 0.4: 0.869 / 0.827 |
| `probe_clip_vit_b16` | 1 | 0.709 / 0.736 | 0.05 / 0.5 | 0.824 / 0.849 | 0.998 | 1.000 | 0.995 | 0.504 | 0.044 | 0.001 / 0.5: 0.821 / 0.845 |
| `probe_dinov2_vit_b14` | 1 | 0.722 / 0.673 | 0.02 / 0.4 | 0.863 / 0.881 | 0.988 | 1.000 | 0.965 | 0.741 | 0.384 | 1e-4 / 0.4: 0.861 / 0.868 |
| `probe_dinov2_vit_l14` | 1 | 0.689 / 0.638 | 0.05 / 0.4 | 0.868 / 0.837 | 0.980 | 0.998 | 0.943 | 0.745 | 0.474 | 1e-4 / 0.4: 0.866 / 0.828 |
| `probe_sup_vit_b16` | 1 | 0.691 / 0.641 | 0.1 / 0.5 | 0.853 / 0.865 | 0.996 | 1.000 | 0.988 | 0.486 | 0.001 | 0.005 / 0.5: 0.837 / 0.839 |
<!-- END table:threshold -->
