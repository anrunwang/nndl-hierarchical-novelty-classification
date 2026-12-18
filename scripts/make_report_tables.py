"""Fill the generated tables in REPORT.md from tracked files only (results/run_metrics/*.json, results/*.csv,
results/probes.json), so the report can be regenerated after the run folders are deleted.

Each table sits between `<!-- BEGIN table:<name> -->` and `<!-- END table:<name> -->` in REPORT.md; everything
else in the file is left alone. Usage: uv run python scripts/make_report_tables.py [--check]
(--check exits 1 if REPORT.md is out of date instead of rewriting it).
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
REPORT = ROOT / "REPORT.md"
BACKBONE = {"sup_vit_b16": "Sup ViT-B/16", "clip_vit_b16": "CLIP ViT-B/16", "dinov2_vit_b14": "DINOv2 ViT-B/14",
            "dinov2_vit_l14": "DINOv2 ViT-L/14"}


def f3(x) -> str:
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:.3f}"


def pu(x) -> str:
    """p_u / rate values: plain decimals down to 1e-3, scientific below."""
    return f"{x:g}" if x >= 1e-3 else f"{x:.0e}".replace("e-0", "e-")


def md(header: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def runs() -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((RES / "run_metrics").glob("*.json"))]


def recipe(c: dict) -> str:
    parts = [c["method"].replace("lpft", "LP-FT").replace("full", "Full FT"), BACKBONE[c["backbone"]],
             f"LR {c['backbone_lr']:g}", f"{c['epochs']} ep"]
    if c.get("aug"):
        parts.append("aug")
    if c.get("dropout"):
        parts.append(f"do {c['dropout']:g}")
    if c.get("jitter"):
        parts.append(f"colour jitter {c['jitter']:g}")
    if c.get("gray"):
        parts.append(f"greyscale {c['gray']:g}")
    return ", ".join(parts)


def t_probes() -> str:
    d = json.loads((RES / "probes.json").read_text())
    rows = []
    for bb, r in d.items():
        m = r["main"]
        g = lambda k: m[k]["mean"]
        rot = [r["rotation"][s]["0.28"] for s in ("0", "1", "2")]
        rows.append([BACKBONE[bb], f"{r['best_wd']:g}", f"{g('seen_a/closed_sub_acc'):.3f} / {g('seen_b/closed_sub_acc'):.3f}",
                     f"{g('score_a'):.3f} / {g('score_b'):.3f}",
                     f"{g('auroc_sub_ae_a'):.3f} / {g('auroc_sub_ae_b'):.3f}",
                     f"{g('auroc_sub_msp_a'):.3f} / {g('auroc_sub_msp_b'):.3f}",
                     f3(np.mean([x["auroc"]["mean"] for x in rot])),
                     f3(np.mean([x["detection_rate"]["mean"] for x in rot])), f"{r['minutes']:.1f}"])
    return md(["Backbone", "Probe weight decay (chosen on score A)", "Closed sub acc A / B",
               "Score A / B (p_u 0.28 / 0.5)", "AE novel-breed AUROC A / B", "MSP AUROC A / B",
               "Rotation AUROC (3 rotations)", "Rotation detection", "Minutes (all seeds, λ, rotations)"], rows)


def t_runs_main() -> str:
    rows = []
    for r in runs():
        c = r["config"]
        if c["space"] != "main":
            continue
        m = r["main"]
        rows.append([f"`{r['name']}`", c["group"], c["seed"], f"{r['train_minutes']:.1f}",
                     f"{m['seen_a/closed_sub_acc']:.3f} / {m['seen_b/closed_sub_acc']:.3f}",
                     f"{m['score_a']:.3f} / {m['score_b']:.3f}", f3(m["hidden_a/super_acc"]),
                     f"{m['auroc_sub_ae_a']:.3f} / {m['auroc_sub_ae_b']:.3f}",
                     f"{m['auroc_sub_msp_a']:.3f} / {m['auroc_sub_msp_b']:.3f}",
                     f3(m["seen/false_novel_super"]), f3(m["seen/false_novel_sub"])])
    return md(["Run", "W&B group", "Seed", "Train min", "Closed sub acc A / B", "Score A / B (guide p_u 0.28 / 0.5)",
               "Hidden super acc A (guide)", "AE AUROC A / B", "MSP AUROC A / B", "Seen-val false novel super",
               "Seen-val false novel sub"], rows)


def t_runs_rotation() -> str:
    rows = []
    for r in runs():
        c = r["config"]
        if not c["space"].startswith("rotation"):
            continue
        x = r["rotation"]["0.28"]
        rows.append([f"`{r['name']}`", c["group"], c["space"].split(":")[1], f"{r['train_minutes']:.1f}",
                     f3(x["auroc"]), f3(x["auroc_msp"]), f3(x["detection_rate"]), f3(x["false_novel_rate"]),
                     f3(x["seen_super_acc"]), f3(x["seen_sub_acc"])])
    return md(["Run", "W&B group", "Held-out super-class", "Train min", "AE AUROC novel super",
               "MSP AUROC novel super", "Detection (p_u 0.28)", "False novel (p_u 0.28)", "Seen super acc",
               "Seen sub acc"], rows)


def final_table(name: str, tuned_label: str) -> str:
    r = json.loads((RES / "run_metrics" / f"{name}.json").read_text())
    tuned = next(k for k in r if k.startswith("test_tuned_"))
    rows = []
    for k, label in ((tuned, tuned_label), ("test_pu0.28", "guide"), ("test_pu0.5", "C2AE default")):
        x = r[k]
        rows.append([label, f"{pu(x['p_u_super'])} / {x['p_u_sub']:g}", f3(x["tau0"]), f3(x["holdout_super_acc"]),
                     f3(x["holdout_sub_acc"]), f3(x["holdout_false_novel_super"]), f3(x["holdout_false_novel_sub"]),
                     f"{x['novel_super_share']:.3f} / {x['novel_sub_share']:.3f}", "passes" if x["check"] == [] else "fails"])
    return md(["Priors", "p_u super / sub", "τ0", "Holdout super acc", "Holdout sub acc", "Holdout called novel super",
               "Holdout called novel sub", "Test called novel super / sub (descriptive)", "CSV format check"], rows)


def t_final() -> str:
    return final_table("lpft_dinov2_vit_b14_lr3e-05_s0_e20_aug_do0.75_final", "tuned (first submission)")


def t_final_cj() -> str:
    names = [p.stem for p in (RES / "run_metrics").glob("*_final.json") if "_cj" in p.stem]
    if len(names) != 1:
        raise SystemExit(f"expected one colour-jitter final run, found {names}")
    return final_table(names[0], "tuned (submitted)")


def t_threshold() -> str:
    s = pd.read_csv(RES / "threshold_sweep_summary.csv")
    s = s[s.calib == "oof"]
    rows = []
    for rec, g in s.groupby("recipe", sort=True):
        d = g[g.choice == "default"].iloc[0]
        t = g[g.choice == "tuned_p_u"].iloc[0]
        rt = g[g.choice == "tuned_rate"]
        rt = rt.iloc[0] if len(rt) else None
        rows.append([f"`{rec}`", int(t.n_seeds), f"{d.score_a:.3f} / {d.score_b:.3f}",
                     f"{pu(t.super_value)} / {t.p_u_sub:g}", f"{t.score_a:.3f} / {t.score_b:.3f}",
                     f3(t.bal_super_a), f3(t.rot_detection), f3(t.hidden_a_super), f3(t.seen_a_sub),
                     f3(t.test_novel_super_share),
                     "–" if rt is None else f"{pu(rt.super_value)} / {rt.p_u_sub:g}: {rt.score_a:.3f} / {rt.score_b:.3f}"])
    return md(["Recipe (seeds pooled)", "Seeds", "Guide 0.28 / 0.5: score A / B", "Tuned p_u super / sub",
               "Tuned: score A / B", "Bal. super acc A", "Rotation detection", "Hidden super acc A", "Seen sub acc A",
               "Test called novel super (descriptive)", "Rate rule: rate / sub: score A / B"], rows)


def t_ae() -> str:
    s = pd.read_csv(RES / "ae_sweep_summary.csv", dtype={"seeds": str})
    rows = []
    for _, r in s.sort_values(["model", "seeds", "variant"]).iterrows():
        rows.append([r.model, r.variant, r.seeds.replace(",", "+"), f"{int(r.hidden)}→{int(r.code)}, {int(r.n_layers)} layer",
                     f"{r.w_match:g} / {r.w_other:g} / {r.w_sibling:g}",
                     f"{r.auroc_sub_ae_a:.3f} / {r.auroc_sub_ae_b:.3f}", f"{r.auroc_sub_gap_a:+.3f}",
                     f3(r.rot_auroc_hidden_vs_novel_a), f3(r.oof_rel_gap_sub), f3(r.train_over_oof_sub_match),
                     f"{r['tuned_p_u/score_a']:.3f} / {r['tuned_p_u/score_b']:.3f}"])
    return md(["Model", "Variant", "Seeds", "Hidden→code, depth", "Loss w match / other / sibling",
               "AE novel-breed AUROC A / B", "AE − MSP AUROC A", "Rotation AUROC hidden vs novel A",
               "OOF sub rel. gap (nm − match)/match", "Train / OOF match error", "Tuned score A / B"], rows)


def report_sweep(stem: str) -> Path:
    """Prefer newly exported sweep results over the compact published table inputs."""
    full = RES / f"{stem}.csv"
    return full if full.exists() else RES / f"{stem}_report.csv.gz"


def t_lpft20() -> str:
    """S2, dropout-rate and LR cells: LP-FT, 20 epochs, ViT-B backbones; tuned p_u picks from the current sweep."""
    s = pd.read_csv(RES / "threshold_sweep_summary.csv")
    s = s[(s.calib == "oof")]
    sw = pd.read_csv(report_sweep("threshold_sweep"), usecols=["recipe", "seed", "calib", "super_rule", "super_value",
                                                            "p_u_sub", "score_a"])
    sw = sw[(sw.calib == "oof") & (sw.super_rule == "p_u")]
    by_recipe: dict[str, list[dict]] = {}
    for r in runs():
        c = r["config"]
        if (c["method"] == "lpft" and c["epochs"] == 20 and c["space"] == "main" and c["backbone"] != "dinov2_vit_l14"
                and not c.get("jitter") and not c.get("gray")):
            by_recipe.setdefault(re.sub(r"_s\d+_", "_", r["name"]).removesuffix("_main"), []).append(r)
    rows = []
    for rec, rs in sorted(by_recipe.items(), key=lambda kv: (kv[1][0]["config"]["backbone"], kv[1][0]["config"]["backbone_lr"],
                                                             kv[1][0]["config"]["aug"], kv[1][0]["config"]["dropout"])):
        c = rs[0]["config"]
        mean = lambda k: np.mean([r["main"][k] for r in rs])
        g = s[s.recipe == rec]
        d, t = g[g.choice == "default"].iloc[0], g[g.choice == "tuned_p_u"].iloc[0]
        per = sw[(sw.recipe == rec) & np.isclose(sw.super_value, t.super_value) & np.isclose(sw.p_u_sub, t.p_u_sub)]
        per = " / ".join(f"{x:.3f}" for x in per.sort_values("seed").score_a)
        rows.append([BACKBONE[c["backbone"]].split()[0], f"{c['backbone_lr']:g}", "yes" if c["aug"] else "no",
                     f"{c['dropout']:g}", len(rs),
                     f"{mean('seen_a/closed_sub_acc'):.3f} / {mean('seen_b/closed_sub_acc'):.3f}",
                     f"{mean('auroc_sub_ae_a'):.3f} / {mean('auroc_sub_ae_b'):.3f}",
                     f"{mean('auroc_sub_msp_a'):.3f} / {mean('auroc_sub_msp_b'):.3f}",
                     f"{d.score_a:.3f} / {d.score_b:.3f}", f"{pu(t.super_value)} / {t.p_u_sub:g}",
                     f"{t.score_a:.3f} / {t.score_b:.3f}", per])
    return md(["Backbone", "Backbone LR", "Aug", "Dropout", "Seeds", "Closed sub acc A / B", "AE AUROC A / B",
               "MSP AUROC A / B", "Guide 0.28 / 0.5: score A / B", "Tuned p_u super / sub", "Tuned: score A / B",
               "Tuned score A per seed (s0 / s1)"], rows)


def t_cj() -> str:
    """Colour jitter / greyscale cells on the final recipe; the baseline row is the final recipe's own cell."""
    base = "lpft_dinov2_vit_b14_lr3e-05_e20_aug_do0.75"
    cols = ["recipe", "seed", "calib", "super_rule", "super_value", "p_u_sub", "score_a"]
    summ = pd.concat([pd.read_csv(RES / "threshold_sweep_summary.csv").query("recipe == @base"),
                      pd.read_csv(RES / "threshold_sweep_cj_summary.csv")])
    summ = summ[summ.calib == "oof"]
    sw = pd.concat([pd.read_csv(report_sweep("threshold_sweep"), usecols=cols).query("recipe == @base"),
                    pd.read_csv(report_sweep("threshold_sweep_cj"), usecols=cols)])
    sw = sw[(sw.calib == "oof") & (sw.super_rule == "p_u")]
    med = pd.read_csv(report_sweep("threshold_sweep_cj")).groupby("recipe").test_min_err_median.mean()
    by_recipe: dict[str, list[dict]] = {}
    for r in runs():
        rec = re.sub(r"_s\d+_", "_", r["name"]).removesuffix("_main")
        if r["config"]["space"] == "main" and (rec == base or rec.startswith(base + "_")):
            by_recipe.setdefault(rec, []).append(r)
    rows = []
    for rec, rs in sorted(by_recipe.items(), key=lambda kv: (kv[1][0]["config"].get("gray", 0),
                                                             kv[1][0]["config"].get("jitter", 0))):
        c = rs[0]["config"]
        mean = lambda k: np.mean([r["main"][k] for r in rs])
        g = summ[summ.recipe == rec]
        t = g[g.choice == "tuned_p_u"].iloc[0]
        per = sw[(sw.recipe == rec) & np.isclose(sw.super_value, t.super_value) & np.isclose(sw.p_u_sub, t.p_u_sub)]
        rows.append([f"{c.get('jitter', 0):g}", f"{c.get('gray', 0):g}", len(rs),
                     f"{mean('seen_a/closed_sub_acc'):.3f} / {mean('seen_b/closed_sub_acc'):.3f}",
                     f"{mean('auroc_sub_ae_a'):.3f} / {mean('auroc_sub_ae_b'):.3f}",
                     f"{mean('auroc_sub_msp_a'):.3f} / {mean('auroc_sub_msp_b'):.3f}", f3(t.rot_auroc),
                     f"{pu(t.super_value)} / {t.p_u_sub:g}", f3(t.hidden_a_super), f3(t.rot_detection),
                     f"{t.score_a:.3f} / {t.score_b:.3f}",
                     " / ".join(f"{x:.3f}" for x in per.sort_values("seed").score_a),
                     f3(med.get(rec)), f3(t.test_novel_super_share)])
    return md(["Jitter k", "Greyscale p", "Seeds", "Closed sub acc A / B", "AE AUROC A / B", "MSP AUROC A / B",
               "Rotation AE AUROC", "Tuned p_u super / sub", "Hidden super acc A", "Rotation detection",
               "Tuned: score A / B", "Tuned score A per seed (s0 / s1)",
               "Test median min AE error (descriptive)", "Test called novel super (descriptive)"], rows)


def t_recon() -> str:
    """Min autoencoder error by data (training / evaluation) and class group, from scripts/recon_errors.py."""
    d = pd.read_csv(RES / "recon_errors.csv")
    rows = []
    for _, r in d.iterrows():
        n = f"{r.n:,.0f}" + (" (mean per rotation)" if r.model.startswith("rotation") else "")
        rows.append([r.model, r.data, r.group, n, *(f"{r[f'p{q}']:.3f}" for q in (10, 25, 50, 75, 90)),
                     f"{r.median_over_seen_eval:.2f}", f3(r.above_tau0)])
    return md(["Model", "Data", "Images", "n", "10th pct", "25th", "median", "75th", "90th",
               "Median ÷ seen eval median", f"Share above τ0 (p_u {d.p_u_super.iloc[0]:g})"], rows)


BASELINE_ROWS = {"msp_quantile": "Max-softmax (baseline)", "ae_quantile": "C2AE, same thresholds as baseline",
                 "ae_evt_tuned": "C2AE + EVT, tuned priors (ours, submitted)",
                 "ae_evt_guide": "C2AE + EVT, guide priors"}


def baseline_thresholds(r) -> str:
    if r.method.endswith("quantile"):
        sup = f"max + {-r.alpha_super:g}·(max − median)" if r.alpha_super < 0 else f"rate {r.alpha_super:g}"
        return f"seen-val A quantile: super {sup}, sub rate {r.alpha_sub:g}"
    return f"EVT p_u {pu(r.p_u_super)} / {r.p_u_sub:g}"


def t_baselines() -> str:
    """Max-softmax vs C2AE on the final recipe's 72-class models, from scripts/run_baselines.py."""
    d = pd.read_csv(RES / "baselines_summary.csv")
    rows = []
    for _, r in d.iterrows():
        delta = "–" if r.method == "ae_evt_tuned" else \
            f"{r.delta_b_vs_ref:+.3f} [{r.delta_b_ci_lo:+.3f}, {r.delta_b_ci_hi:+.3f}]"
        rows.append([BASELINE_ROWS[r.method], baseline_thresholds(r), f3(r.score_a),
                     f"**{r.score_b:.3f}** [{r.score_b_ci_lo:.3f}, {r.score_b_ci_hi:.3f}]", delta,
                     f"{r.score_b_s0:.3f} / {r.score_b_s1:.3f}", f3(r.seen_super_b), f3(r.seen_sub_b),
                     f3(r.hidden_super_b), f3(r.hidden_sub_novel_b), f3(r.rot_detection),
                     f3(r.rot_hidden_called_novel_super), f3(r.auroc_sub_b), f3(r.rot_auroc)])
    return md(["Method", "Thresholds (chosen on A + rotations)", "Score A", "Score B [95% CI]",
               "Δ score B vs ours [paired 95% CI]", "Score B per seed (s0 / s1)", "Seen super acc B",
               "Seen sub acc B", "Hidden-breed super acc B", "Hidden-breed sub → novel B",
               "Rotation detection (novel animal)", "Rotation: hidden breeds called novel super",
               "Novel-breed AUROC B", "Rotation AUROC"], rows)


def t_baselines_breed() -> str:
    """Hidden group B per breed: super-class accuracy / share output as novel sub-class, per method."""
    d = pd.read_csv(RES / "baselines_per_breed.csv")
    names = pd.read_csv(ROOT / "data" / "subclass_mapping.csv").set_index("index")["class"]
    supers = ("bird", "dog", "reptile")
    rows = []
    for sub, g in d.groupby("subclass", sort=False):
        g = g.set_index("method")
        rows.append([f"{names[sub].split(',')[0]} ({sub})", supers[g.superclass.iloc[0]], g.n.iloc[0],
                     *(f"{g.loc[m, 'super_acc']:.2f} / {g.loc[m, 'sub_novel']:.2f}" for m in BASELINE_ROWS)])
    return md(["Hidden breed (sub-class)", "Super-class", "Images",
               *(f"{v}: super acc / sub → novel" for v in BASELINE_ROWS.values())], rows)


TABLES = {"probes": t_probes, "runs_main": t_runs_main, "runs_rotation": t_runs_rotation, "final": t_final,
          "threshold": t_threshold, "ae": t_ae, "lpft20": t_lpft20, "cj": t_cj,
          "final_cj": t_final_cj, "recon": t_recon, "baselines": t_baselines, "baselines_breed": t_baselines_breed}


def fill(text: str) -> str:
    for name, fn in TABLES.items():
        pat = re.compile(rf"(<!-- BEGIN table:{name} -->\n)(?:.*?\n)?(<!-- END table:{name} -->)", re.S)
        if not pat.search(text):
            raise SystemExit(f"REPORT.md has no markers for table {name}")
        text = pat.sub(lambda m: m.group(1) + fn() + "\n" + m.group(2), text)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    old = REPORT.read_text()
    new = fill(old)
    if a.check:
        sys.exit(0 if new == old else 1)
    REPORT.write_text(new)
    print(f"filled {len(TABLES)} tables in {REPORT.name}")


if __name__ == "__main__":
    main()
