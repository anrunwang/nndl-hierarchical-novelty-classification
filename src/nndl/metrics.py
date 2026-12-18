"""Selection score, rotation metrics, AUROC, max-softmax baseline and head–autoencoder disagreement."""
import numpy as np
from sklearn.metrics import roc_auc_score

from nndl.classes import NOVEL_SUB, NOVEL_SUPER, ClassSpace


def selection_score(pred_sup: np.ndarray, pred_sub: np.ndarray, true_sup: np.ndarray,
                    true_sub: np.ndarray, is_hidden: np.ndarray) -> float:
    """Mean of seen super/sub accuracy and hidden super accuracy and hidden sub = novel rate."""
    hid = np.asarray(is_hidden, bool)
    seen = ~hid
    accs = [np.mean(pred_sup[seen] == true_sup[seen]), np.mean(pred_sub[seen] == true_sub[seen]),
            np.mean(pred_sup[hid] == true_sup[hid]), np.mean(pred_sub[hid] == NOVEL_SUB)]
    return float(np.mean(accs))


def auroc(score: np.ndarray, is_novel: np.ndarray) -> float:
    """AUROC with higher score meaning more novel."""
    return float(roc_auc_score(np.asarray(is_novel, bool), score))


def rotation_metrics(e_super: np.ndarray, pred_sup: np.ndarray, pred_sub: np.ndarray,
                     is_novel: np.ndarray) -> dict[str, float]:
    """auroc of e_super, detection_rate as (3, 87) on novel, false_novel_rate as super 3 on known."""
    nov = np.asarray(is_novel, bool)
    detected = (pred_sup == NOVEL_SUPER) & (pred_sub == NOVEL_SUB)
    return {"auroc": auroc(e_super, nov), "detection_rate": float(detected[nov].mean()),
            "false_novel_rate": float((pred_sup[~nov] == NOVEL_SUPER).mean())}


def msp_scores(p: np.ndarray, space: ClassSpace) -> tuple[np.ndarray, np.ndarray]:
    """Baseline confidences: P(s_hat) and the largest q_j = p_j / P(s_hat) within s_hat."""
    big_p = space.super_probabilities(p)
    s_hat = big_p.argmax(1)
    sup_conf = big_p.max(1)
    in_s = space.subclass_mask(s_hat)
    return sup_conf, np.where(in_s, p, 0.0).max(1) / sup_conf


def disagreement(p: np.ndarray, err: np.ndarray, space: ClassSpace) -> np.ndarray:
    """True where the super-class of argmin error differs from the head's s_hat."""
    s_hat = (space.super_probabilities(p)).argmax(1)
    return space.super_of(np.asarray(err).argmin(1)) != s_hat
