"""Draw every results figure from REPORT.md with matplotlib (Set1 colours).

Usage: python report_plots.py path/to/REPORT.md [out_dir]  -> writes PNGs into out_dir (default ./figures/)
The baseline λ curve also reads results/baselines_sweep.csv next to REPORT.md.
"""
import csv
import re
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

S1 = plt.get_cmap("Set1").colors
RED, BLUE, GREEN, PURPLE, ORANGE, _, BROWN, PINK, GREY = S1
BACKBONE = {"Supervised ViT": GREEN, "CLIP": BLUE, "DINOv2 ViT-B": RED, "DINOv2 ViT-L": PURPLE}
FOCUS, BASE = ORANGE, GREY  # the result in focus vs its reference
ROOT = Path(".")  # folder of REPORT.md, set in main

# Leaderboard results on the 11,180 test images (percent), under the leaderboard's own entry names.
LB_COLS = ["Superclass", "Seen superclass", "Unseen superclass", "Subclass", "Seen subclass", "Unseen subclass"]
LEADERBOARD = {
    "model 1 (first submission, C2AE + EVT)": [90.29, 88.13, 95.76, 91.99, 77.49, 95.91],
    "model 2 (current submission, C2AE + EVT, colour aug)": [91.98, 90.62, 95.41, 91.59, 74.25, 96.27],
    "baseline (max-softmax on model 2's network)": [90.89, 89.40, 94.65, 90.16, 69.29, 95.80],
}
COURSE = ("Course baseline CLIP/B-32 (overall subclass accuracy printed as \"1310\"; left out)", [80.42, 99.14, 32.91, None, 60.75, 0.24])  # overall sub printed as "1310"
# Holdout sub-class accuracy of the same networks and rules (baseline: the 348 holdout images not used for thresholds).
HOLDOUT_SUB = [86.3, 83.7, 80.2]
METHOD_COLOURS = [BLUE, PURPLE, FOCUS, BASE]  # max-softmax, C2AE quantile, C2AE + EVT tuned (ours), C2AE + EVT guide

# First header cells that identify each table in REPORT.md.
TABLES = {
    "final": "table:final", "final_cj": "table:final_cj", "cj": "| Jitter k |", "recon": "| Model | Data | Images |",
    "shift_cj": "| Min autoencoder error (87-class", "rotsplit": "| Rotation (held-out super)", "backbones": "| Backbone | Source |",
    "probes": "| Backbone | Probe weight decay", "s1": "| Recipe | Seeds | Closed sub acc (seen A)",
    "rate": "| Target false-novel rate", "refit": "| Recipe | Score A oof", "ae": "| Model | Variant |",
    "lpft20": "| Backbone | Backbone LR | Aug", "s3": "| Model | Seeds | AE A", "shift": "| Min autoencoder error",
    "vitl": "| Recipe | Backbone | Train min", "grid": "| Recipe | p_u super old", "decisions": "| Decision |",
    "runs": "| Run | W&B group | Seed", "rot": "| Run | W&B group | Held-out", "thr": "| Recipe (seeds pooled)",
    "baselines": "table:baselines", "baselines_breed": "table:baselines_breed",
}

# Abbreviation expansions applied to headers and recipe labels.
EXPAND = [
    (r"\bsub-classes\b", "subclasses"), (r"\bsuper-classes\b", "superclasses"), (r"\bseen-val\b", "seen-validation"),
    (r"\bA\+B\b", "groups A and B"),
    (r"\bScore\b", "Selection score"), (r"(?<!Selection )\bscore\b", "selection score"), (r"\bFull FT\b", "Full fine-tuning"), (r"(?<!LP-)\bFT\b", "fine-tuning"), (r"^Probe\b", "Linear probe"),
    (r"\bSup ViT\b", "Supervised ViT"), (r"\bAE\b", "autoencoder"), (r"\bMSP\b", "max-softmax"),
    (r"\bClosed\b", "Closed-set"), (r"\bacc\b", "accuracy"), (r"\bsub\b", "subclass"),
    (r"\bsuper-class\b", "superclass"), (r"\bsuper\b", "superclass"), (r"\bAug\b", "Augmentation"),
    (r"\baug\b", "augmentation"), (r"\bLR\b", "learning rate"), (r"\b(oof|OOF)\b", "out-of-fold"),
    (r"\bBal\.", "Balanced"), (r"\bTrain min\b", "Training minutes"), (r"\bMin\b", "Minimum"),
    (r"\bmin autoencoder\b", "minimum autoencoder"), (r"\bmin\b", "minutes"), (r"^n$", "Images (count)"),
    (r"\beval\b", "evaluation"), (r"\(s0 / s1\)", "(seed 0 / seed 1)"), (r"\bpct\b", "percentile"), (r"\bnm\b", "non-match"), (r"\bw\b", "weight"),
    (r"\bep\b", "epochs"), (r"\bdo (\d)", r"dropout \1"), (r"\bW&B\b", "Weights & Biases"),
    (r"\brel\.", "relative"), (r"Hidden→code, depth", "Hidden width → code size, depth"), (r"\bp_u\b", "unknown prior"), (r"^τ0$", "Superclass threshold τ0"),
    (r"Seen-val\b", "Seen-validation"), (r"\bA / B\b", "group A / group B"),
    (r"(?<![-/\w])(?<!group )(?<!groups )(?<!and )([AB])(?![/\w-])", r"group \1"),
]


VARIANT = {"base": "Base (hidden 256, code 64, 1 layer; loss 0.9 / 0.05 / 0.05)", "h256_c128": "Code size 128",
           "h256_c32": "Code size 32", "h256_c64_l2": "Two hidden layers", "h512_c128": "Hidden width 512, code size 128",
           "h512_c64": "Hidden width 512", "other_heavy": "Loss 0.9 / 0.09 / 0.01 (other-superclass heavy)",
           "other_only": "Loss 0.9 / 0.1 / 0 (other superclass only)", "sibling_heavy": "Loss 0.9 / 0.01 / 0.09 (sibling heavy)",
           "strong_nm": "Loss 0.8 / 0.1 / 0.1 (stronger non-match)"}


def expand(text):
    """Spell out the report's abbreviations in a header or label."""
    for pat, rep in EXPAND:
        text = re.sub(pat, rep, text)
    return text[:1].upper() + text[1:]


def nice(run_id):
    """Turn a run id such as lpft_clip_vit_b16_lr3e-05_e20_aug_do0.5 into words."""
    n = run_id.strip("`")
    method = {"full": "Full fine-tuning", "lpft": "LP-FT", "probe": "Linear probe"}[n.split("_")[0]]
    names = {"sup_vit_b16": "Supervised ViT-B/16", "clip_vit_b16": "CLIP ViT-B/16",
             "dinov2_vit_b14": "DINOv2 ViT-B/14", "dinov2_vit_l14": "DINOv2 ViT-L/14"}
    parts = [method, next(v for k, v in names.items() if k in n)]
    if m := re.search(r"_lr([0-9.e-]+?)_(?=[se]\d)", n):
        parts.append("learning rate " + re.sub(r"e-0*", "e-", f"{float(m.group(1)):.0e}"))
    if m := re.search(r"_e(\d+)", n):
        parts.append(f"{m.group(1)} epochs")
    if "_aug" in n:
        parts.append("augmentation")
    if m := re.search(r"_do([\d.]+)", n):
        parts.append(f"dropout {m.group(1)}")
    if m := re.search(r"_cj([\d.]+)", n):
        parts.append(f"colour jitter {m.group(1)}")
    if m := re.search(r"_gs([\d.]+)", n):
        parts.append(f"greyscale {m.group(1)}")
    if m := re.search(r"_s(\d)_", n):
        parts.append(f"seed {m.group(1)}")
    if m := re.search(r"rotation(\d)", n):
        parts.append("holding out " + ["birds", "dogs", "reptiles"][int(m.group(1))])
    return ", ".join(parts)


def load_tables(path):
    """Read every results table of REPORT.md into {key: {cols, rows}} of strings."""
    lines = [l.strip() for l in Path(path).read_text().splitlines()]
    out = {}
    for key, head in TABLES.items():
        if head.startswith("table:"):  # a generated table, found by its marker comment
            i = lines.index(f"<!-- BEGIN {head} -->") + 1
        else:
            i = next(i for i, l in enumerate(lines) if l.startswith(head))
        block = []
        while i < len(lines) and lines[i].startswith("|"):
            block.append([c.strip().strip("`").replace("**", "") for c in lines[i].strip("|").split("|")])
            i += 1
        out[key] = {"cols": block[0], "rows": block[2:]}
    return out


def num(s):
    """First number in a cell, or None."""
    m = re.search(r"[-+]?\d[\d,]*\.?\d*(?:e-?\d+)?", s.replace("−", "-"))
    return float(m.group(0).replace(",", "")) if m else None


def nums(s):
    """Every number in a cell, e.g. '0.914 [0.900, 0.928]' -> [0.914, 0.9, 0.928]."""
    return [float(x) for x in re.findall(r"[-+]?\d+\.\d+|[-+]?\d+", s.replace("−", "-"))]


def pair(s, sep="/"):
    """Numbers on either side of a separator, e.g. '0.959 / 0.971'."""
    return [num(x) for x in s.split(sep)]


def col(t, j, f=num):
    return [f(r[j]) for r in t["rows"]]


def backbone(label):
    for key in ("DINOv2 ViT-L", "dinov2_vit_l", "ViT-L"):
        if key in label:
            return "DINOv2 ViT-L"
    if "dinov2" in label.lower():
        return "DINOv2 ViT-B"
    return "CLIP" if "clip" in label.lower() else "Supervised ViT"


def lpft20_cell(T, bb, lr="3e-05", aug="yes", do="0.5"):
    """One row of the 20-epoch LP-FT table."""
    return next(r for r in T["lpft20"]["rows"] if (r[0], r[1], r[2], r[3]) == (bb, lr, aug, do))


def tuned(T, recipe):
    """Tuned selection score on group A for a pooled recipe in Appendix B."""
    return next(pair(r[4])[0] for r in T["thr"]["rows"] if r[0] == recipe)


def effects(T):
    """Change in tuned score A that each technique causes, for CLIP and DINOv2 ViT-B/14."""
    def cell(bb, **kw):
        return pair(lpft20_cell(T, bb, **kw)[10])[0]
    rows = []
    for name, f in [
        ("Augmentation (no dropout)", lambda b: cell(b, do="0") - cell(b, aug="no", do="0")),
        ("Dropout 0.5 (with augmentation)", lambda b: cell(b) - cell(b, do="0")),
        ("Dropout 0.75 instead of 0.5", lambda b: cell(b, do="0.75") - cell(b)),
        ("Learning rate 1e-5 instead of 3e-5", lambda b: cell(b, lr="1e-05") - cell(b)),
        ("Learning rate 1e-4 instead of 3e-5", lambda b: cell(b, lr="0.0001") - cell(b)),
    ]:
        rows.append((name, round(f("CLIP"), 3), round(f("DINOv2"), 3)))
    ids = {"CLIP": "clip_vit_b16", "DINOv2": "dinov2_vit_b14"}
    t = lambda m, b, s="_lr3e-05_e10": tuned(T, f"{m}_{ids[b]}{s}" if m != "probe" else f"probe_{ids[b]}")
    rows.append(("LP-FT instead of full fine-tuning", *(round(t("lpft", b) - t("full", b), 3) for b in ids)))
    rows.append(("LP-FT instead of a linear probe", *(round(t("lpft", b) - t("probe", b), 3) for b in ids)))
    rows.append(("20 epochs instead of 10", *(round(t("lpft", b, "_lr3e-05_e20") - t("lpft", b), 3) for b in ids)))
    cj = lambda k, p: pair(next(r for r in T["cj"]["rows"] if (r[0], r[1]) == (k, p))[10])[0]
    rows.append(("Colour jitter 1 + greyscale 0.1 (dropout 0.75)", None, round(cj("1", "0.1") - cj("0", "0"), 3)))
    return rows


def novelty_split(T):
    """Final colour recipe: autoencoder vs. max-softmax AUROC per seed (new breeds) and per rotation (new animals)."""
    rows = []
    for r in T["runs"]["rows"]:
        if "_cj1_gs0.1_main" in r[0]:
            seed = r[0].split("_s")[1][0]
            for k, g in ((0, "A"), (1, "B")):
                rows.append((f"New breeds, group {g}, seed {seed}", pair(r[7])[k], pair(r[8])[k]))
    for r in T["rot"]["rows"]:
        if "_cj1_gs0.1_rotation" in r[0]:
            animal = ["birds", "dogs", "reptiles"][int(r[2])]
            rows.append((f"New animal: {animal} held out", num(r[4]), num(r[5])))
    return sorted(rows, key=lambda x: ("animal" in x[0], x[0]))


# ---------- drawing helpers ----------

def dotplot(ax, labels, series, names, colors, link=True, xlabel="Value", legend=True):
    """Dot plot: one row per label, one dot per series, optional line between them."""
    y = np.arange(len(labels))[::-1]
    arr = np.array([[np.nan if v is None else v for v in s] for s in series], dtype=float)
    if link and len(series) > 1:
        ax.hlines(y, np.nanmin(arr, 0), np.nanmax(arr, 0), color="0.8", lw=2, zorder=1)
    for vals, n, c in zip(arr, names, colors):
        ax.scatter(vals, y, s=42, color=c, label=n, zorder=3, edgecolor="white", lw=0.8)
    ax.set_yticks(y, labels)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.3)
    if legend and len(series) > 1:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2 if len(series) > 2 else len(series), frameon=False)


def hbars(ax, labels, series, names, colors, xlabel="Value", fmt="{:.2f}"):
    """Grouped horizontal bars from zero with value labels (None leaves a gap)."""
    y = np.arange(len(labels))[::-1]
    h = 0.8 / len(series)
    for k, (vals, n, c) in enumerate(zip(series, names, colors)):
        pos = y + 0.4 - h * (k + 0.5)
        ax.barh(pos, [v or 0 for v in vals], height=h * 0.9, color=c, label=n)
        for p, v in zip(pos, vals):
            if v is not None:
                ax.text(v, p, " " + fmt.format(v), va="center", fontsize=8)
    ax.set_yticks(y, labels)
    ax.set_xlabel(xlabel)
    ax.axvline(0, color="0.5", lw=0.8)
    if len(series) > 1:
        ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2 if len(series) > 2 else len(series), frameon=False)


def ci_plot(ax, labels, mid, lo, hi, colors, xlabel):
    """One dot per row with a horizontal 95% interval."""
    y = np.arange(len(labels))[::-1]
    for yy, m, a, b, c in zip(y, mid, lo, hi, colors):
        ax.hlines(yy, a, b, color=c, lw=2.5, alpha=0.6)
        ax.scatter(m, yy, s=50, color=c, zorder=3, edgecolor="white")
        ax.text(b, yy, f"  {m:.3f} [{a:.3f}, {b:.3f}]", va="center", fontsize=8)
    ax.set_yticks(y, labels)
    ax.set_xlabel(xlabel)
    ax.grid(axis="x", alpha=0.3)


def fig(h=4.5, w=8):
    return plt.subplots(figsize=(w, h), constrained_layout=True)


# ---------- one function per figure ----------

def fig_leaderboard(T):
    names = list(LEADERBOARD) + [COURSE[0]]
    series = list(LEADERBOARD.values()) + [COURSE[1]]
    f, ax = fig(6.5, 9)
    hbars(ax, [k + " accuracy" for k in LB_COLS], series, names, [BASE, FOCUS, BLUE, BROWN],
          "Accuracy on the 11,180 test images (%)", "{:.2f}")
    ax.legend(loc="upper center", bbox_to_anchor=(0.4, -0.08), ncol=1, frameon=False)
    ax.set_xlim(0, 112)
    return f


def fig_holdout_vs_test(T):
    names = ["model 1", "model 2", "baseline"]
    test = [v[LB_COLS.index("Seen subclass")] for v in LEADERBOARD.values()]
    f, ax = fig(2.8)
    hbars(ax, [f"Seen subclass, {n}" for n in names], [HOLDOUT_SUB, test],
          ["Held-out known images", "Test (leaderboard)"], [BROWN, FOCUS], "Accuracy (%)", "{:.1f}")
    ax.set_xlim(0, 105)
    return f


def fig_baselines(T):
    t = T["baselines"]["rows"]
    names = [r[0] for r in t]
    sb = [nums(r[3]) for r in t]
    f, axs = plt.subplots(1, 2, figsize=(13, 3.4), constrained_layout=True, sharey=True)
    ci_plot(axs[0], names, [s[0] for s in sb], [s[1] for s in sb], [s[2] for s in sb], METHOD_COLOURS,
            "Selection score, group B (95% bootstrap CI, 2-seed mean)")
    rows = [(i, nums(r[4])) for i, r in enumerate(t) if r[4] != "–"]
    y = np.arange(len(t))[::-1]
    for i, (m, a, b) in rows:
        axs[1].hlines(y[i], a, b, color=METHOD_COLOURS[i], lw=2.5, alpha=0.6)
        axs[1].scatter(m, y[i], s=50, color=METHOD_COLOURS[i], zorder=3, edgecolor="white")
        axs[1].text(b, y[i], f"  {m:+.3f} [{a:+.3f}, {b:+.3f}]", va="center", fontsize=8)
    axs[1].axvline(0, color="0.4", lw=1)
    axs[1].set_xlabel("Δ selection score B vs ours (paired 95% CI)")
    axs[1].grid(axis="x", alpha=0.3)
    return f


def fig_baseline_metrics(T):
    t = T["baselines"]
    keep = [(6, "Seen superclass accuracy B"), (7, "Seen subclass accuracy B"), (8, "Hidden-breed superclass accuracy B"),
            (9, "Hidden-breed subclass → novel B"), (10, "Rotation detection (novel animal)"),
            (11, "Rotation: hidden breeds called novel superclass"), (12, "Novel-breed AUROC B")]
    f, ax = fig(4.8)
    dotplot(ax, [l for _, l in keep], [[num(r[j]) for j, _ in keep] for r in t["rows"]], [r[0] for r in t["rows"]],
            METHOD_COLOURS, False, "Proportion (2-seed mean; rotations: 3 seed-0 models)")
    return f


def fig_baseline_breeds(T):
    t = T["baselines_breed"]
    methods = [c.split(":")[0] for c in t["cols"][3:]]
    labels = [f"{r[0]}, {r[1]}, n={r[2]}" for r in t["rows"]]
    f, axs = plt.subplots(1, 2, figsize=(13, 3.6), constrained_layout=True, sharey=True)
    for ax, k, xl in [(axs[0], 0, "Superclass accuracy"), (axs[1], 1, "Output as a novel subclass")]:
        dotplot(ax, labels, [[pair(r[3 + m])[k] for r in t["rows"]] for m in range(len(methods))], methods,
                METHOD_COLOURS, False, xl + " (hidden group B, 2-seed mean)", legend=(k == 0))
    return f


def fig_baseline_lambda(T):
    acc = defaultdict(list)
    with open(ROOT / "results" / "baselines_sweep.csv") as fh:
        rows = list(csv.DictReader(fh))
    first_sub = rows[0]["alpha_sub"]
    for r in rows:
        if r["alpha_sub"] == first_sub:  # balanced super accuracy does not depend on the sub threshold
            acc[(r["method"], float(r["alpha_super"]))].append(float(r["bal_super_a"]))
    alphas = sorted({a for _, a in acc})
    label = lambda a: f"λ {-a:g}" if a < 0 else ("max" if a == 0 else f"α {a:g}")
    f, ax = fig(3.6, 10)
    for m, c, n, pick in [("msp_quantile", BLUE, "Max-softmax", -16), ("ae_quantile", PURPLE, "C2AE", -0.75)]:
        v = [np.mean(acc[(m, a)]) for a in alphas]
        ax.plot(range(len(alphas)), v, marker="o", color=c, lw=2, label=n)
        i = alphas.index(pick)
        ax.scatter(i, v[i], s=160, facecolor="none", edgecolor=c, lw=2, zorder=4)
    ax.set_xticks(range(len(alphas)), [label(a) for a in alphas], rotation=45, ha="right")
    ax.set_ylabel("Balanced superclass accuracy, group A")
    ax.set_xlabel("Superclass threshold: max + λ·(max − median) of seen-val A scores, or their (1 − α) quantile")
    ax.set_ylim(0.6, 1.0)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, title="Circled: the pick")
    return f


def fig_final_priors(T, key="final_cj"):
    t = T[key]
    cols = [3, 4, 5, 6]
    labels = [expand(t["cols"][j]) for j in cols] + ["Test called novel superclass", "Test called novel subclass"]
    series = [[num(r[j]) for j in cols] + pair(r[7]) for r in t["rows"]]
    f, ax = fig(4.5)
    hbars(ax, labels, series, [r[0] for r in t["rows"]], [FOCUS, BASE, BROWN], "Proportion of images")
    ax.set_xlim(0, 1.12)
    return f


def fig_first_priors(T):
    return fig_final_priors(T, "final")


def fig_cj(T):
    t = T["cj"]
    labels = [f"Jitter {r[0]}, greyscale {r[1]}" for r in t["rows"]]
    f, axs = plt.subplots(1, 2, figsize=(11, 3.6), constrained_layout=True, sharey=True)
    dotplot(axs[0], labels, [[pair(r[10])[k] for r in t["rows"]] for k in (0, 1)], ["Group A", "Group B"],
            [FOCUS, BASE], True, "Tuned selection score")
    dotplot(axs[1], labels, [[pair(r[j])[0] for r in t["rows"]] for j in (4, 5)], ["Autoencoder", "Max-softmax"],
            [PURPLE, BLUE], True, "Novel-breed AUROC, group A")
    return f


def fig_novelty_split(T):
    rows = novelty_split(T)
    f, ax = fig(4)
    dotplot(ax, [r[0] for r in rows], [[r[1] for r in rows], [r[2] for r in rows]],
            ["Autoencoder (head classifies, autoencoder detects novelty)", "Max-softmax (softmax does both)"],
            [PURPLE, BLUE], True, "AUROC: novel images ranked above known ones")
    return f


def fig_recon(T):
    t = T["recon"]
    models = list(dict.fromkeys(r[0] for r in t["rows"]))
    f, axs = plt.subplots(len(models), 1, figsize=(11, 9), constrained_layout=True, sharex=True)
    for ax, m in zip(axs, models):
        rows = [r for r in t["rows"] if r[0] == m]
        y = np.arange(len(rows))[::-1]
        for yy, r in zip(y, rows):
            p10, p25, med, p75, p90 = (num(v) for v in r[4:9])
            c = FOCUS if "test" in r[2].lower() else RED if "unseen" in r[2].lower() else BASE
            ax.hlines(yy, p10, p90, color=c, lw=1.5)
            ax.hlines(yy, p25, p75, color=c, lw=6)
            ax.scatter(med, yy, color="white", edgecolor=c, zorder=3, s=30)
        ax.set_yticks(y, [f"{r[1]}: {r[2]}" for r in rows], fontsize=7)
        ax.set_title(m, fontsize=9)
        ax.grid(axis="x", alpha=0.3)
    axs[-1].set_xlabel("Minimum autoencoder error (10th, 25th, median, 75th, 90th percentile)")
    return f


def fig_splits(T):
    t = T["rotsplit"]
    f, ax = fig(2.8)
    left = np.zeros(len(t["rows"]))
    for j, c in zip([1, 2, 3], [BLUE, GREEN, ORANGE]):
        v = np.array(col(t, j))
        ax.barh([r[0] for r in t["rows"]][::-1], v[::-1], left=left[::-1], color=c, label=expand(t["cols"][j]))
        left += v
    ax.set_xlabel("Images")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    return f


def fig_backbones(T):
    t = T["backbones"]
    names = [expand(r[0]) for r in t["rows"]]
    f, axs = plt.subplots(1, 2, figsize=(10, 2.6), constrained_layout=True, sharey=True)
    for ax, j, xl in [(axs[0], 4, "Feature dimension"), (axs[1], 2, "Input size (pixels per side)")]:
        hbars(ax, names, [col(t, j)], [xl], [GREY], xl, "{:.0f}")
        for p, n in zip(ax.patches, names):
            p.set_color(BACKBONE[backbone(n)])
    return f


def fig_probes(T):
    t = T["probes"]
    metrics = [("Closed-set subclass accuracy, group A", 2, 0), ("Selection score, group A", 3, 0),
               ("Selection score, group B", 3, 1), ("Autoencoder novel-breed AUROC, group A", 4, 0),
               ("Max-softmax novel-breed AUROC, group A", 5, 0), ("Autoencoder novel-breed AUROC, group B", 4, 1),
               ("Max-softmax novel-breed AUROC, group B", 5, 1)]
    series = [[pair(r[j])[k] for _, j, k in metrics] for r in t["rows"]]
    names = [expand(r[0]) for r in t["rows"]]
    f, ax = fig(4.5)
    dotplot(ax, [m[0] for m in metrics], series, names, [BACKBONE[backbone(n)] for n in names], False,
            "Value (guide thresholds)")
    return f


def fig_s1_scores(T):
    t = T["s1"]
    f, ax = fig(5.5)
    dotplot(ax, [expand(r[0]) for r in t["rows"]], [col(t, 3), col(t, 4)], ["Group A", "Group B"],
            [FOCUS, BASE], True, "Selection score at the guide's thresholds")
    return f


def fig_s1_calibration(T):
    t = T["s1"]
    f, ax = fig(4.5, 5.5)
    for r in t["rows"]:
        a, p = pair(r[9])
        ax.scatter(p, a, s=50, color=BACKBONE[backbone(r[0].replace("Sup", "Supervised"))],
                   marker={"Pro": "s", "Ful": "o", "LP-": "^"}[r[0][:3]], edgecolor="white")
    ax.plot([0, 0.2], [0, 0.2], color="0.6", ls="--", lw=1)
    ax.set_xlabel("Predicted by the extreme-value fit")
    ax.set_ylabel("Actual share of seen images called a novel superclass")
    ax.set_title("Squares: linear probe, circles: full fine-tuning, triangles: LP-FT", fontsize=9)
    return f


def fig_threshold(T):
    t = T["thr"]
    rows = sorted(t["rows"], key=lambda r: pair(r[4])[0])
    f, ax = fig(9)
    dotplot(ax, [nice(r[0]) for r in rows], [[pair(r[2])[0] for r in rows], [pair(r[4])[0] for r in rows]],
            ["Guide's priors (0.28 / 0.5)", "Tuned priors"], [BASE, FOCUS], True, "Selection score, group A")
    ax.tick_params(axis="y", labelsize=7)
    return f


def fig_rate_rule(T):
    t = T["rate"]
    x = [r[0] for r in t["rows"]]
    f, ax = fig(4.5)
    for j, c in zip([2, 3, 5, 6, 7, 9], [RED, BLUE, GREEN, PURPLE, BROWN, PINK]):
        ax.plot(x, col(t, j), marker="o", color=c, label=expand(t["cols"][j]), lw=2)
    ax.set_xlabel("Target false-novel rate (log steps)")
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0), frameon=False)
    return f


def fig_refit(T):
    t = T["refit"]
    f, ax = fig(3.5)
    dotplot(ax, [expand(r[0]) for r in t["rows"]], [[pair(r[1])[0] for r in t["rows"]], [pair(r[1])[1] for r in t["rows"]]],
            ["Out-of-fold match tail", "Match tail refit on seen-validation group A"], [BASE, FOCUS], True,
            "Selection score, group A (guide's priors)")
    return f


def fig_aug_dropout(T):
    cells = [("No augmentation, no dropout", "no", "0"), ("No augmentation, dropout 0.5", "no", "0.5"),
             ("Augmentation, no dropout", "yes", "0"), ("Augmentation, dropout 0.5", "yes", "0.5")]
    f, axs = plt.subplots(1, 2, figsize=(10, 3.2), constrained_layout=True)
    for ax, j, xl in [(axs[0], 10, "Tuned selection score, group A"), (axs[1], 6, "Autoencoder novel-breed AUROC, group A")]:
        series = [[pair(lpft20_cell(T, b, aug=a, do=d)[j])[0] for _, a, d in cells] for b in ("CLIP", "DINOv2")]
        dotplot(ax, [c[0] for c in cells], series, ["CLIP ViT-B/16", "DINOv2 ViT-B/14"], [BLUE, RED], False, xl)
    return f


def _sweep(T, xs, key, xlabel):
    f, axs = plt.subplots(1, 3, figsize=(11, 3.2), constrained_layout=True)
    for ax, j, yl in zip(axs, [10, 6, 7], ["Tuned selection score", "Autoencoder AUROC", "Max-softmax AUROC"]):
        for b, c in [("CLIP", BLUE), ("DINOv2", RED)]:
            ax.plot([str(x) for x in xs], [pair(lpft20_cell(T, b, **{key: x})[j])[0] for x in xs], marker="o", color=c, lw=2,
                    label={"CLIP": "CLIP ViT-B/16", "DINOv2": "DINOv2 ViT-B/14"}[b])
        ax.set_title(yl + ", group A", fontsize=10)
        ax.set_xlabel(xlabel)
        ax.grid(alpha=0.3)
    axs[0].legend(frameon=False)
    return f


def fig_dropout_rate(T):
    return _sweep(T, ["0", "0.1", "0.25", "0.5", "0.75"], "do", "Dropout rate (with augmentation)")


def fig_learning_rate(T):
    return _sweep(T, ["1e-05", "3e-05", "0.0001"], "lr", "Backbone learning rate (augmentation, dropout 0.5)")


def fig_adaptation(T):
    ids = [("Supervised ViT-B/16", "sup_vit_b16"), ("CLIP ViT-B/16", "clip_vit_b16"),
           ("DINOv2 ViT-B/14", "dinov2_vit_b14"), ("DINOv2 ViT-L/14", "dinov2_vit_l14")]
    methods = [("Linear probe", "probe_{}"), ("Full fine-tuning, 10 epochs", "full_{}_lr3e-05_e10"),
               ("LP-FT, 10 epochs", "lpft_{}_lr3e-05_e10")]
    f, ax = fig(3)
    dotplot(ax, [m[0] for m in methods], [[tuned(T, p.format(i)) for _, p in methods] for _, i in ids],
            [n for n, _ in ids], [BACKBONE[backbone(n)] for n, _ in ids], False, "Tuned selection score, group A")
    return f


def fig_closed_acc(T):
    t = T["lpft20"]
    labels = [f"{r[0]}, learning rate {r[1]}, augmentation {r[2]}, dropout {r[3]}" for r in t["rows"]]
    f, ax = fig(6)
    dotplot(ax, labels, [[pair(r[5])[k] for r in t["rows"]] for k in (0, 1)], ["Group A", "Group B"],
            [FOCUS, BASE], True, "Closed-set subclass accuracy")
    ax.set_xlim(0.9, 1.0)
    ax.tick_params(axis="y", labelsize=7)
    return f


def fig_effects(T):
    rows = effects(T)
    f, ax = fig(4)
    hbars(ax, [r[0] for r in rows], [[r[1] for r in rows], [r[2] for r in rows]],
          ["CLIP ViT-B/16", "DINOv2 ViT-B/14"], [BLUE, RED], "Change in tuned selection score, group A", "{:+.3f}")
    return f


def fig_ae_vs_msp(T):
    t = T["s3"]
    rows = sorted(t["rows"], key=lambda r: num(r[4]))
    f, ax = fig(9)
    hbars(ax, [nice(r[0]) for r in rows], [[num(r[4]) for r in rows], [num(r[7]) for r in rows]],
          ["Group A", "Group B"], [FOCUS, BASE], "Autoencoder AUROC minus max-softmax AUROC (novel breeds)", "{:+.3f}")
    ax.tick_params(axis="y", labelsize=7)
    return f


def fig_ae_sweep(T):
    t = T["ae"]
    models = [("lpft_clip_vit_b16", BLUE), ("lpft_dinov2_vit_b14", RED), ("probe_dinov2_vit_b14", PINK)]
    variants = [r[1] for r in t["rows"] if r[0] == models[0][0] and r[2] == "0"]
    f, axs = plt.subplots(1, 3, figsize=(15, 4.5), constrained_layout=True, sharey=True)
    for ax, (j, k, xl) in zip(axs, [(10, 0, "Tuned selection score, group A"), (5, 0, "Autoencoder novel-breed AUROC, group A"),
                                     (9, None, "Training / out-of-fold match error")]):
        series = [[(pair(r[j])[k] if k is not None else num(r[j])) for v in variants
                   for r in t["rows"] if r[0] == m and r[1] == v and r[2] == "0"] for m, _ in models]
        dotplot(ax, [VARIANT[v] for v in variants], series, [nice(m) for m, _ in models], [c for _, c in models], False, xl, legend=False)
    f.legend(*axs[0].get_legend_handles_labels(), loc="outside upper center", ncol=3, frameon=False)
    return f


def fig_vitl(T):
    t = T["vitl"]
    recipes = list(dict.fromkeys(r[0] for r in t["rows"]))
    get = lambda rec, b, j: next(num(r[j]) for r in t["rows"] if r[0] == rec and r[1] == b)
    f, axs = plt.subplots(1, 2, figsize=(11, 3.2), constrained_layout=True, sharey=True)
    for ax, j, xl in [(axs[0], 9, "Tuned selection score, group A"), (axs[1], 10, "Tuned selection score, group B")]:
        dotplot(ax, [expand(r) for r in recipes], [[get(r, b, j) for r in recipes] for b in ("ViT-B/14", "ViT-L/14")],
                ["DINOv2 ViT-B/14", "DINOv2 ViT-L/14"], [RED, PURPLE], True, xl)
    return f


def fig_grid(T):
    t = T["grid"]
    old = [pair(r[2], "→")[0] for r in t["rows"]]
    new = [pair(r[2], "→")[-1] for r in t["rows"]]
    f, ax = fig(3)
    dotplot(ax, [expand(r[0]) for r in t["rows"]], [old, new], ["Grid starting at 0.001", "Grid starting at 1e-5"],
            [BASE, FOCUS], True, "Tuned selection score, group A")
    return f


def fig_shift(T):
    t = T["shift"]
    x = [c for c in t["cols"][1:]]
    f, ax = fig(3.5, 7)
    for r, c in zip(t["rows"], [BASE, FOCUS, BROWN]):
        ax.plot(x, [num(v) for v in r[1:]], marker="o", color=c, lw=2, label=r[0])
    r = T["shift_cj"]["rows"][1]
    ax.plot(x, [num(v) for v in r[1:]], marker="s", color=PURPLE, lw=2, ls="--", label="Test images, colour model")
    ax.set_xlabel("Percentile")
    ax.set_ylabel("Minimum autoencoder error")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    return f


def fig_runs(T):
    t = T["runs"]
    f, ax = fig(5, 5.5)
    for r in t["rows"]:
        ax.scatter(pair(r[8])[0], pair(r[7])[0], color=BACKBONE[backbone(r[0])], s=36, edgecolor="white")
    ax.plot([0.78, 0.93], [0.78, 0.93], color="0.6", ls="--", lw=1)
    ax.set_xlabel("Max-softmax novel-breed AUROC, group A")
    ax.set_ylabel("Autoencoder novel-breed AUROC, group A")
    for n, c in BACKBONE.items():
        ax.scatter([], [], color=c, label=n)
    ax.legend(frameon=False, fontsize=8)
    return f


def fig_rotations(T):
    t = T["rot"]
    f, ax = fig(11, 10)
    dotplot(ax, [nice(r[0]) for r in t["rows"]], [col(t, 7), [1 - v for v in col(t, 9)]],
            ["Seen images called a novel superclass", "Seen subclass error"], [RED, BLUE], False, "Proportion of seen images")
    ax.tick_params(axis="y", labelsize=7)
    return f


FIGURES = [fig_leaderboard, fig_holdout_vs_test, fig_baselines, fig_baseline_metrics, fig_baseline_breeds,
           fig_baseline_lambda, fig_final_priors, fig_first_priors, fig_cj,
           fig_novelty_split, fig_recon, fig_splits, fig_backbones, fig_probes,
           fig_s1_scores, fig_s1_calibration, fig_threshold, fig_rate_rule, fig_refit, fig_aug_dropout,
           fig_dropout_rate, fig_learning_rate, fig_adaptation, fig_closed_acc, fig_effects, fig_ae_vs_msp,
           fig_ae_sweep, fig_vitl, fig_grid, fig_shift, fig_runs, fig_rotations]


if __name__ == "__main__":
    report = Path(sys.argv[1] if len(sys.argv) > 1 else "REPORT.md")
    ROOT = report.resolve().parent
    tables = load_tables(report)
    out = Path(sys.argv[2] if len(sys.argv) > 2 else "figures")
    out.mkdir(parents=True, exist_ok=True)
    for fn in FIGURES:
        fn(tables).savefig(out / f"{fn.__name__[4:]}.png", dpi=150)
        plt.close("all")
    print(f"wrote {len(FIGURES)} figures to {out}/")
