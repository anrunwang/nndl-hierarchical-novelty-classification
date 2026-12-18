"""Max-softmax baseline: the two-level rule with any novelty score, quantile thresholds, and bootstrap CIs.

The rule is the one in `nndl.rule.decide` with the autoencoder errors replaced by two score vectors (higher = more
novel): `e_super` against tau0 and `e_sub` against tau_sub of the head's super-class s_hat.

The baseline has no EVT non-match proxy, so its thresholds come from held-out known images: tau is the (1 - alpha)
quantile of seen-val A scores (per predicted super-class for tau_sub), and alpha = 0 means their maximum. A
negative alpha sets tau above every held-out known score, tau = max + |alpha| (max - median), so the loosest end of
the grid is not capped at the largest seen-val A score (the EVT tail fit has no such cap). The same rule is applied
to the autoencoder's errors so that the score is the only difference between the two rows.
"""
import numpy as np

from nndl.classes import NOVEL_SUB, NOVEL_SUPER, ClassSpace
from nndl.rule import apply_thresholds, best_subclass, head_group, reconstruction_scores
from nndl.metrics import msp_scores, selection_score

ALPHAS_SUPER = (-128.0, -64.0, -32.0, -16.0, -8.0, -4.0, -2.0, -1.0, -0.75, -0.5, -0.25, 0.0, 0.005, 0.01, 0.02, 0.05,
                0.1, 0.2)
ALPHAS_SUB = (-1.0, -0.5, 0.0, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5)


def head_labels(p: np.ndarray, space: ClassSpace) -> tuple[np.ndarray, np.ndarray]:
    """s_hat (argmax of summed super-class probabilities) and j_hat (contiguous argmax within s_hat)."""
    p = np.asarray(p, float)
    superclass, in_group = head_group(p, space)
    return superclass, best_subclass(p, in_group)


def msp_novelty(p: np.ndarray, space: ClassSpace) -> tuple[np.ndarray, np.ndarray]:
    """(e_super, e_sub) = (1 - P(s_hat), 1 - max_{j in s_hat} p_j / P(s_hat))."""
    sup_conf, sub_conf = msp_scores(np.asarray(p, float), space)
    return 1 - sup_conf, 1 - sub_conf


def ae_novelty(p: np.ndarray, err: np.ndarray, space: ClassSpace) -> tuple[np.ndarray, np.ndarray]:
    """(e_super, e_sub) = (min error over all classes, min error within s_hat), as `rule.decide` uses them."""
    _, in_group = head_group(np.asarray(p, float), space)
    return reconstruction_scores(np.asarray(err, float), in_group)


def decide_scores(p: np.ndarray, e_super: np.ndarray, e_sub: np.ndarray, space: ClassSpace, tau0: float,
                  tau_sub: dict[int, float]) -> tuple[np.ndarray, np.ndarray]:
    """Output (super, sub) in original ids; 3 and 87 mean novel; a score equal to tau is known."""
    s_hat, j_hat = head_labels(p, space)
    return apply_thresholds(s_hat, space.to_orig(j_hat), e_super, e_sub, tau0, tau_sub)


def quantile_tau(scores: np.ndarray, alpha: float) -> float:
    """Threshold calling a share alpha of these known-image scores novel; alpha = 0 gives their maximum and
    alpha < 0 gives max + |alpha| (max - median)."""
    scores = np.asarray(scores, float)
    if alpha < 0:
        return float(scores.max() - alpha * (scores.max() - np.median(scores)))
    return float(scores.max()) if alpha == 0 else float(np.quantile(scores, 1 - alpha))


def quantile_taus(e_super: np.ndarray, e_sub: np.ndarray, s_hat: np.ndarray, alpha_super: float,
                  alpha_sub: float) -> tuple[float, dict[int, float]]:
    """tau0 and per-super-class tau_sub from held-out known images (seen-val A)."""
    return quantile_tau(e_super, alpha_super), {int(s): quantile_tau(e_sub[s_hat == s], alpha_sub)
                                                for s in np.unique(s_hat)}


def group_metrics(seen: tuple, hidden: tuple) -> dict:
    """Selection score and its four parts from (pred_sup, pred_sub, true_sup, true_sub) of seen and hidden images."""
    both = [np.r_[seen[i], hidden[i]] for i in range(4)]
    is_hid = np.r_[np.zeros(len(seen[0]), bool), np.ones(len(hidden[0]), bool)]
    return {"seen_super": float(np.mean(seen[0] == seen[2])), "seen_sub": float(np.mean(seen[1] == seen[3])),
            "hidden_super": float(np.mean(hidden[0] == hidden[2])),
            "hidden_sub_novel": float(np.mean(hidden[1] == NOVEL_SUB)),
            "false_novel_super": float(np.mean(seen[0] == NOVEL_SUPER)),
            "false_novel_sub": float(np.mean(seen[1] == NOVEL_SUB)),
            "score": selection_score(*both, is_hid)}


def bootstrap_scores(seen_ok: np.ndarray, hidden_ok: np.ndarray, n_boot: int = 10000, seed: int = 0) -> np.ndarray:
    """Selection scores under a stratified image bootstrap (seen and hidden images resampled separately).

    seen_ok: (M, n_seen, 2) booleans [super correct, sub correct]; hidden_ok: (M, n_hidden, 2) [super correct, sub
    novel]. M indexes methods (or method x seed); every method gets the same resampled images, so differences
    between rows of the result are paired. Returns (n_boot, M)."""
    rng = np.random.default_rng(seed)
    seen_ok, hidden_ok = np.asarray(seen_ok, float), np.asarray(hidden_ok, float)
    i_s = rng.integers(0, seen_ok.shape[1], (n_boot, seen_ok.shape[1]))
    i_h = rng.integers(0, hidden_ok.shape[1], (n_boot, hidden_ok.shape[1]))
    s = seen_ok[:, i_s].mean(2)  # (M, n_boot, 2)
    h = hidden_ok[:, i_h].mean(2)
    return ((s.sum(2) + h.sum(2)) / 4).T


def ci(x: np.ndarray, level: float = 0.95) -> tuple[float, float]:
    """Percentile interval."""
    lo = (1 - level) / 2
    return float(np.quantile(x, lo)), float(np.quantile(x, 1 - lo))
