"""Everything the guide's "What to record" lists, for one head + novelty model on cached features."""
import numpy as np
import pandas as pd
import torch
from torch import nn

from nndl.autoencoder import error_matrix
from nndl.classes import NOVEL_SUB, NOVEL_SUPER, ClassSpace, labels
from nndl.evt import NoveltyModel, make_cdfs
from nndl.metrics import auroc, disagreement, msp_scores, rotation_metrics, selection_score
from nndl.rule import best_subclass, decide, head_group, reconstruction_scores


@torch.no_grad()
def head_probs(head: nn.Module, feats: torch.Tensor, device: str, batch_size: int = 4096) -> np.ndarray:
    """Sub-class probabilities from a head on raw features, in eval mode."""
    head = head.to(device).eval()
    return torch.cat([torch.softmax(head(f.to(device)).float(), 1).cpu()
                      for f in feats.float().split(batch_size)]).numpy()


def ae_errors(nov: NoveltyModel, feats: torch.Tensor, n: int) -> np.ndarray:
    """Error matrix (N, n) of the novelty model on raw features, standardised with its own stats."""
    dev = next(nov.dec.parameters()).device
    h = (feats.float().to(dev) - nov.mean.to(dev)) / nov.std.to(dev)
    return error_matrix(nov.enc, nov.dec, h, n).numpy()


def predict(head: nn.Module, nov: NoveltyModel, feats: torch.Tensor, space: ClassSpace,
            device: str) -> dict:
    """Probabilities, errors, both novelty scores and the rule's output for a set of features."""
    p = head_probs(head, feats, device)
    err = ae_errors(nov, feats, space.n)
    sup, sub = decide(p, err, space, nov.tau0, nov.tau_sub)
    s_hat, in_s = head_group(p, space)
    super_error, sub_error = reconstruction_scores(err, in_s)
    msp_sup, msp_sub = msp_scores(p, space)
    return {"p": p, "err": err, "pred_sup": sup, "pred_sub": sub, "s_hat": s_hat,
            "closed_sub": space.to_orig(best_subclass(p, in_s)),
            "e_super": super_error, "e_sub": sub_error,
            "msp_super": 1 - msp_sup, "msp_sub": 1 - msp_sub}


def _cat(*outs: dict) -> dict:
    return {k: np.concatenate([o[k] for o in outs]) for k in outs[0]}


def evaluate_main(head: nn.Module, nov: NoveltyModel, cache, splits: dict, space: ClassSpace,
                  table: pd.DataFrame, device: str) -> tuple[dict, dict]:
    """Metrics on seen-val A/B and hidden groups A/B; also returns the per-set predictions."""
    sizes = table.subclass_index.value_counts()
    out, m = {}, {}
    for name in ("seen_val_a", "seen_val_b", "hidden_a", "hidden_b"):
        o = predict(head, nov, cache.of(splits[name]), space, device)
        o["true_sup"], o["true_sub"] = labels(table, splits[name])
        out[name] = o
    for g in ("a", "b"):
        s, h = out[f"seen_val_{g}"], out[f"hidden_{g}"]
        m[f"seen_{g}/super_acc"] = float(np.mean(s["pred_sup"] == s["true_sup"]))
        m[f"seen_{g}/sub_acc"] = float(np.mean(s["pred_sub"] == s["true_sub"]))
        m[f"seen_{g}/closed_super_acc"] = float(np.mean(s["s_hat"] == s["true_sup"]))
        m[f"seen_{g}/closed_sub_acc"] = float(np.mean(s["closed_sub"] == s["true_sub"]))
        m[f"hidden_{g}/super_acc"] = float(np.mean(h["pred_sup"] == h["true_sup"]))
        m[f"hidden_{g}/closed_super_acc"] = float(np.mean(h["s_hat"] == h["true_sup"]))
        m[f"hidden_{g}/sub_novel_rate"] = float(np.mean(h["pred_sub"] == NOVEL_SUB))
        both = _cat(s, h)
        is_hidden = np.r_[np.zeros(len(s["pred_sup"]), bool), np.ones(len(h["pred_sup"]), bool)]
        m[f"score_{g}"] = selection_score(both["pred_sup"], both["pred_sub"], both["true_sup"],
                                          both["true_sub"], is_hidden)
        m[f"auroc_sub_ae_{g}"] = auroc(both["e_sub"], is_hidden)
        m[f"auroc_sub_msp_{g}"] = auroc(both["msp_sub"], is_hidden)
        m[f"disagree_hidden_{g}"] = float(disagreement(h["p"], h["err"], space).mean())
    seen = _cat(out["seen_val_a"], out["seen_val_b"])
    small = sizes.loc[seen["true_sub"]].to_numpy() < 100
    fn_sub = seen["pred_sub"] == NOVEL_SUB
    m["seen/false_novel_sub"] = float(fn_sub.mean())
    m["seen/false_novel_sub_small"] = float(fn_sub[small].mean())
    m["seen/false_novel_sub_large"] = float(fn_sub[~small].mean())
    m["seen/false_novel_super"] = float(np.mean(seen["pred_sup"] == NOVEL_SUPER))
    m["seen/disagree"] = float(disagreement(seen["p"], seen["err"], space).mean())
    m.update(evt_predicted_rates(nov, space))
    m["tau0"] = nov.tau0
    m.update({f"tau_sub_{s}": t for s, t in nov.tau_sub.items()})
    return m, out


def evt_predicted_rates(nov: NoveltyModel, space: ClassSpace) -> dict:
    """False-novel rates the fits predict on known images, to compare with seen-val."""
    st = nov.stats
    if not st:
        return {}
    pred_super = float(make_cdfs(st["super_match"], st["super_nm"], nov.frac).false_novel(nov.tau0))
    ysup = space.super_of(nov.y)
    tau = np.array([nov.tau_sub[int(s)] for s in ysup])
    return {"evt/false_novel_super_pred": pred_super,
            "evt/false_novel_super_oof": float(np.mean(st["super_match"] > nov.tau0)),
            "evt/false_novel_sub_oof": float(np.mean(st["sub_match"] > tau)),
            "evt/missed_super_oof": float(np.mean(st["super_nm"] <= nov.tau0)),
            "evt/missed_sub_oof": float(np.mean(st["sub_nm"] <= tau))}


def evaluate_rotation(head: nn.Module, nov: NoveltyModel, cache, splits: dict, s: int,
                      space: ClassSpace, table: pd.DataFrame, device: str) -> dict:
    """Super-class novelty metrics for one rotation: held-out super-class images vs seen-val of the rest."""
    rot = splits["rotation"][str(s)]
    known = predict(head, nov, cache.of(rot["seen"]), space, device)
    novel = predict(head, nov, cache.of(rot["novel"]), space, device)
    both = _cat(known, novel)
    is_novel = np.r_[np.zeros(len(known["pred_sup"]), bool), np.ones(len(novel["pred_sup"]), bool)]
    m = rotation_metrics(both["e_super"], both["pred_sup"], both["pred_sub"], is_novel)
    m["auroc_msp"] = auroc(both["msp_super"], is_novel)
    true_sup, true_sub = labels(table, rot["seen"])
    m["seen_super_acc"] = float(np.mean(known["pred_sup"] == true_sup))
    m["seen_sub_acc"] = float(np.mean(known["pred_sub"] == true_sub))
    m["disagree_seen"] = float(disagreement(known["p"], known["err"], space).mean())
    m["tau0"] = nov.tau0
    return m
