"""Summarise finished fine-tuning runs (outputs/runs/*/results.json) and the probes, mean ± std over seeds.

uv run python scripts/summarize_s1.py [--csv outputs/results/s1_summary.csv]
"""
import argparse
import json
from collections import defaultdict

import numpy as np
import pandas as pd

from nndl import paths

OUT = paths.ROOT / "outputs"
MAIN_KEYS = ["seen_a/closed_sub_acc", "seen_a/super_acc", "seen_a/sub_acc", "hidden_a/super_acc",
             "hidden_b/super_acc", "score_a", "score_b", "auroc_sub_ae_a", "auroc_sub_msp_a",
             "auroc_sub_ae_b", "auroc_sub_msp_b", "seen/false_novel_sub", "seen/false_novel_super",
             "evt/false_novel_super_pred"]
ROT_KEYS = ["auroc", "auroc_msp", "detection_rate", "false_novel_rate"]


def fmt(vals):
    return f"{np.mean(vals):.3f}" + (f"±{np.std(vals):.3f}" if len(vals) > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(OUT / "results" / "s1_summary.csv"))
    args = ap.parse_args()
    main_rows, rot_rows = defaultdict(list), defaultdict(list)
    probes = json.loads((OUT / "results" / "probes.json").read_text())
    for bb, r in probes.items():
        main_rows[("probe", bb, "-", "-", "-", "-")] = [{k: r["main"][k]["mean"] for k in MAIN_KEYS}]
        rot_rows[("probe", bb, "-", "-", "-", "-")] = [{k: np.mean([r["rotation"][s]["0.28"][k]["mean"] for s in "012"])
                                         for k in ROT_KEYS}]
    for f in sorted((OUT / "runs").glob("*/results.json")):
        r = json.loads(f.read_text())
        c = r["config"]
        key = (c["method"], c["backbone"], f"{c['backbone_lr']:g}", c["epochs"], bool(c["aug"]), c["dropout"])
        if "main" in r:
            main_rows[key].append({k: r["main"][k] for k in MAIN_KEYS})
        if "rotation" in r:
            rot_rows[key].append({k: r["rotation"]["0.28"][k] for k in ROT_KEYS})
    table = []
    for key, runs in main_rows.items():
        row = {"method": key[0], "backbone": key[1], "backbone_lr": key[2], "epochs": key[3], "aug": key[4],
               "dropout": key[5], "n_seeds": 3 if key[0] == "probe" else len(runs)}
        row.update({k: fmt([m[k] for m in runs]) for k in MAIN_KEYS})
        table.append(row)
    df = pd.DataFrame(table)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print("Main space (72 classes), p_u_super 0.28; ± is std over seeds (probes: mean of 3 seeds)")
    print(df.to_string(index=False))
    rt = pd.DataFrame([{"method": k[0], "backbone": k[1], "backbone_lr": k[2], "epochs": k[3],
                        **{x: fmt([m[x] for m in v]) for x in ROT_KEYS}} for k, v in rot_rows.items()])
    print("\nRotation (probes: mean of 3 rotations; fine-tuned: the one S1 rotation), p_u_super 0.28")
    print(rt.to_string(index=False))
    df.to_csv(args.csv, index=False)
    rt.to_csv(args.csv.replace(".csv", "_rotation.csv"), index=False)


if __name__ == "__main__":
    main()
