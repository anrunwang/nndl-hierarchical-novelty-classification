"""Smoke checks of behaviour and math on the real data. Prints PASS/FAIL per check; exit code 1 on any FAIL.

uv run python scripts/smoke.py [--backbone sup_vit_b16]
"""
import argparse
import math
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from nndl import paths
from nndl.autoencoder import AEConfig, Encoder, FiLMDecoder, ae_loss, error_matrix, train_autoencoder
from nndl.backbones import BACKBONE_SPECS, build_backbone, extract_features
from nndl.classes import load_classes
from nndl.data import ImageSet, build_transform, make_loader, read_train_table
from nndl.evaluate import evaluate_main, head_probs, predict
from nndl.evt import fit_novelty, level_stats
from nndl.features import load_or_compute
from nndl.head import LinearHead, feature_stats
from nndl.rule import best_subclass, head_group
from nndl.seed import set_seed
from nndl.splits import known_space, load_splits
from nndl.submission import check_csv, write_csv
from nndl.train_classifier import FinetuneConfig, ProbeConfig, finetune_model, train_finetune, train_probe

FAILS = []


def check(name: str, ok: bool, detail: str = "") -> None:
    print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""), flush=True)
    if not ok:
        FAILS.append(name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backbone", default="sup_vit_b16", help="backbone for the AE/EVT/fine-tune checks")
    args = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    check("CUDA available", dev == "cuda", torch.cuda.get_device_name(0) if dev == "cuda" else "cpu only")
    set_seed(0)
    splits = load_splits(paths.DATA / "splits.json")
    classes = load_classes()
    table = read_train_table()
    space = known_space(splits, classes.sub2super, "main")
    ln_c = math.log(space.n)

    caches = {}
    for bb in BACKBONE_SPECS:
        spec = BACKBONE_SPECS[bb]
        # 1. transforms on real images
        tf = build_transform(bb, aug=False)
        ds = ImageSet(splits["train"][:64], paths.TRAIN_DIR, tf, table)
        x = torch.stack([ds[i][0] for i in range(len(ds))])
        mu, sd = x.mean((0, 2, 3)), x.std((0, 2, 3))
        check(f"{bb}: eval transform shape", tuple(x.shape[1:]) == (3, spec.img_size, spec.img_size),
              str(tuple(x.shape[1:])))
        check(f"{bb}: normalised channel stats", bool((mu.abs() < 1).all() and (sd > 0.5).all() and (sd < 2).all()),
              f"mean {mu.numpy().round(2)}, std {sd.numpy().round(2)}")
        with Image.open(paths.TRAIN_DIR / splits["train"][0]) as img:
            xa = build_transform(bb, aug=True)(img.convert("RGB"))
        check(f"{bb}: aug transform shape", tuple(xa.shape) == (3, spec.img_size, spec.img_size))

        # 2. features
        t = time.time()
        cache = load_or_compute(lambda: build_backbone(bb), bb, "pretrained", splits["hash"], dev)
        caches[bb] = cache
        check(f"{bb}: cached features", cache.train.shape == (6288, 768) and cache.test.shape == (11180, 768)
              and bool(torch.isfinite(cache.train).all() and torch.isfinite(cache.test).all()),
              f"{time.time() - t:.0f}s")
        model = build_backbone(bb).to(dev)
        loader = make_loader(ds, 64, shuffle=False, seed=0)
        again, names = extract_features(model, loader, dev)
        ref = cache.of(names)
        rel = ((again - ref).abs().max() / ref.abs().max()).item()
        cos = F.cosine_similarity(again, ref).min().item()
        # TF32 matmuls round differently at different batch sizes, so compare within a tolerance.
        check(f"{bb}: re-extracted features match cache", rel < 1e-2 and cos > 0.9999,
              f"max rel diff {rel:.2e}, min cosine {cos:.6f}")
        del model
        torch.cuda.empty_cache()

        # 3. probe: initial loss, CE formula, loss decreasing, seen-val accuracy
        tr = cache.of(splits["train"]).to(dev)
        y = torch.as_tensor(space.to_contig(table.loc[splits["train"], "subclass_index"].to_numpy()), device=dev)
        mean, std = feature_stats(tr, np.arange(len(tr)))
        torch.manual_seed(0)
        head0 = LinearHead(768, space.n, mean, std).to(dev).eval()
        with torch.no_grad():
            logits = head0(tr)
            ce = F.cross_entropy(logits, y).item()
            manual = (-torch.log_softmax(logits, 1)[torch.arange(len(y)), y]).mean().item()
        check(f"{bb}: probe CE at init ~ ln({space.n})={ln_c:.2f}", abs(ce - ln_c) < 0.5, f"{ce:.3f}")
        check(f"{bb}: F.cross_entropy equals manual NLL", abs(ce - manual) < 1e-5, f"{ce:.6f} vs {manual:.6f}")
        losses = []
        for ep in (1, 3, 10, 100):
            h = train_probe(tr, y, space.n, ProbeConfig(epochs=ep, weight_decay=1e-3), mean, std)
            with torch.no_grad():
                losses.append(F.cross_entropy(h(tr), y).item())
        check(f"{bb}: probe train loss falls with epochs", all(a > b for a, b in zip(losses, losses[1:])),
              " > ".join(f"{v:.3f}" for v in losses))
        sv = splits["seen_val_a"] + splits["seen_val_b"]
        p = head_probs(h, cache.of(sv), dev)
        ps, in_s = head_group(p, space)
        ytrue_sup = table.loc[sv, "superclass_index"].to_numpy()
        ytrue_sub = table.loc[sv, "subclass_index"].to_numpy()
        pj = space.to_orig(best_subclass(p, in_s))
        sup_acc, sub_acc = np.mean(ps == ytrue_sup), np.mean(pj == ytrue_sub)
        check(f"{bb}: probe closed-set seen-val accuracy", sup_acc > 0.95 and sub_acc > 0.5,
              f"super {sup_acc:.3f}, sub {sub_acc:.3f}")
        caches[bb + "_probe"] = h

    # 4. autoencoder on real features (one backbone)
    bb = args.backbone
    cache, head = caches[bb], caches[bb + "_probe"]
    tr = cache.of(splits["train"]).to(dev)
    y_np = space.to_contig(table.loc[splits["train"], "subclass_index"].to_numpy())
    y = torch.as_tensor(y_np, device=dev)
    mean, std = feature_stats(tr, np.arange(len(tr)))
    htr = (tr - mean) / std
    cfg = AEConfig()
    torch.manual_seed(0)
    enc0 = Encoder(space.n, cfg).to(dev)
    with torch.no_grad():
        ce1 = F.cross_entropy(enc0.classify(enc0(htr)), y).item()
    check(f"AE stage-1 CE at init ~ ln({space.n})", abs(ce1 - ln_c) < 0.5, f"{ce1:.3f}")
    dec0 = FiLMDecoder(space.n, cfg).to(dev)
    with torch.no_grad():
        idx = torch.arange(32, device=dev)
        a, b = (y[idx] + 30) % space.n, (y[idx] + 1) % space.n
        ha, hb = htr[idx + 100], htr[idx + 200]
        z = enc0(htr[idx])
        lv = ae_loss(htr[idx], z, dec0, y[idx], a, b, ha, hb, cfg).item()
        hand = (0.9 * (htr[idx] - dec0(z, y[idx])).abs().mean(1) + 0.05 * (ha - dec0(z, a)).abs().mean(1)
                + 0.05 * (hb - dec0(z, b)).abs().mean(1)).mean().item()
    check("ae_loss equals 0.9/0.05/0.05 hand computation", abs(lv - hand) < 1e-6, f"{lv:.6f} vs {hand:.6f}")
    t = time.time()
    enc, dec = train_autoencoder(htr, y_np, space, cfg)
    t_ae = time.time() - t
    with torch.no_grad():
        acc1 = (enc.classify(enc(htr)).argmax(1) == y).float().mean().item()
    check("AE stage-1 encoder fits training labels", acc1 > 0.9, f"train acc {acc1:.3f}, both stages {t_ae:.0f}s")
    sv = splits["seen_val_a"] + splits["seen_val_b"]
    hsv = ((cache.of(sv).to(dev) - mean) / std)
    ysv = space.to_contig(table.loc[sv, "subclass_index"].to_numpy())
    err_sv = error_matrix(enc, dec, hsv, space.n).numpy()
    st = level_stats(err_sv, ysv, space)
    msg = {k: round(float(np.median(v)), 4) for k, v in st.items()}
    check("held-out seen-val: match error < super non-match", np.median(st["super_match"]) < np.median(st["super_nm"]), str(msg))
    check("held-out seen-val: sub match < sub non-match", np.median(st["sub_match"]) < np.median(st["sub_nm"]))
    true_err = err_sv[np.arange(len(ysv)), ysv]
    check("true-class condition is the argmin error on most seen-val", np.mean(err_sv.argmin(1) == ysv) > 0.5,
          f"{np.mean(err_sv.argmin(1) == ysv):.3f}; mean true-class err {true_err.mean():.3f} vs mean all {err_sv.mean():.3f}")

    # 5. EVT thresholds with out-of-fold errors, and the full evaluation
    t = time.time()
    nov = fit_novelty(tr, y_np, space, cfg)
    check("fit_novelty (5-fold OOF + final AE)", True, f"{time.time() - t:.0f}s, tau0 {nov.tau0:.4f}, "
          f"tau_sub { {k: round(v, 4) for k, v in nov.tau_sub.items()} }")
    s = nov.stats
    check("tau0 between medians of super match and non-match",
          np.median(s["super_match"]) < nov.tau0 < np.median(s["super_nm"]),
          f"{np.median(s['super_match']):.4f} < {nov.tau0:.4f} < {np.median(s['super_nm']):.4f}")
    for k in nov.tau_sub:
        ysup = space.super_of(y_np)
        sm, snm = s["sub_match"][ysup == k], s["sub_nm"][ysup == k]
        # Not a law: under heavy overlap the Bayes threshold can sit below the match median.
        print(f"[INFO] tau_sub[{k}] = {nov.tau_sub[k]:.4f}; sub match median {np.median(sm):.4f}, "
              f"sub non-match median {np.median(snm):.4f}; OOF false-novel {np.mean(sm > nov.tau_sub[k]):.3f}")
    m, out = evaluate_main(head, nov, cache, splits, space, table, dev)
    check("EVT-predicted false-novel ~ OOF empirical",
          abs(m["evt/false_novel_super_pred"] - m["evt/false_novel_super_oof"]) < 0.02,
          f"pred {m['evt/false_novel_super_pred']:.3f}, oof {m['evt/false_novel_super_oof']:.3f}, "
          f"seen-val {m['seen/false_novel_super']:.3f}")
    print({k: round(v, 4) for k, v in m.items()})
    check("probe+AE seen-val super accuracy under the rule", m["seen_a/super_acc"] > 0.8, f"{m['seen_a/super_acc']:.3f}")

    # 6. dry-run submission (not uploaded)
    te = predict(head, nov, cache.test, space, dev)
    out_csv = paths.ROOT / "outputs" / "dryrun" / f"probe_{bb}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    write_csv(cache.test_files, te["pred_sup"], te["pred_sub"], out_csv)
    errs = check_csv(out_csv, classes.sub2super)
    check("dry-run test CSV passes the checker", errs == [], f"{out_csv}; novel super share "
          f"{np.mean(te['pred_sup'] == 3):.3f}, novel sub share {np.mean(te['pred_sub'] == 87):.3f}")
    check("stale example file fails the checker", check_csv(paths.EXAMPLE_PRED_CSV, classes.sub2super) != [])

    # 7. fine-tuning overfits 32 real images in bf16
    tf = build_transform(bb, aug=False)
    files = splits["train"][:32]
    ds = ImageSet(files, paths.TRAIN_DIR, tf, table)
    loader = make_loader(ds, 32, shuffle=True, seed=0, num_workers=2)
    model = finetune_model(build_backbone(bb), space.n, mean.cpu(), std.cpu())
    before = [p.detach().clone() for p in model.backbone.parameters()][:5]
    log = []
    t = time.time()
    train_finetune(model, loader, space, FinetuneConfig(epochs=60, warmup_epochs=5, backbone_lr=1e-4), dev,
                   on_epoch_end=lambda e, st: log.append(st["loss"]))
    changed = any(not torch.equal(b, a.detach().cpu()) for b, a in zip([b.to("cpu") for b in before],
                                                                     list(model.backbone.parameters())[:5]))
    check("fine-tune: loss starts ~ ln(C) and overfits 32 images", abs(log[0] - ln_c) < 1.0 and log[-1] < 0.1,
          f"{log[0]:.3f} -> {log[-1]:.4f} in {time.time() - t:.0f}s")
    check("fine-tune: backbone weights change", changed)

    print(f"\n{len(FAILS)} failed: {FAILS}" if FAILS else "\nALL CHECKS PASSED")
    sys.exit(1 if FAILS else 0)


if __name__ == "__main__":
    main()
