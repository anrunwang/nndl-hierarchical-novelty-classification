"""Extreme value thresholds for the autoencoder: tail fits, out-of-fold errors, two-level fits."""
from collections.abc import Callable
from dataclasses import dataclass, field, replace

import numpy as np
import torch
from scipy.stats import genpareto
from sklearn.model_selection import StratifiedKFold

from nndl.autoencoder import AEConfig, Encoder, EpochCallback, FiLMDecoder, error_matrix, train_autoencoder
from nndl.classes import ClassSpace
from nndl.head import feature_stats


@dataclass(frozen=True)
class TailFit:
    """Generalized Pareto fit to the values above the cut-off u."""
    u: float
    xi: float
    sigma: float
    frac: float


def fit_tail(x: np.ndarray, frac: float = 0.1) -> TailFit:
    """Fit a GPD (location 0) to the exceedances over the (1 - frac) quantile of x."""
    x = np.asarray(x, dtype=float)
    u = float(np.quantile(x, 1 - frac))
    xi, _, sigma = genpareto.fit(x[x > u] - u, floc=0)
    return TailFit(u, float(xi), float(sigma), frac)


@dataclass
class ErrorCDFs:
    """Empirical body plus GPD tail for the match and non-match errors."""
    match: np.ndarray
    nonmatch: np.ndarray
    match_tail: TailFit
    nonmatch_tail: TailFit

    def false_novel(self, tau: np.ndarray) -> np.ndarray:
        """1 - G_m(tau) = P(match error > tau)."""
        tau = np.asarray(tau, dtype=float)
        t = self.match_tail
        body = 1 - np.searchsorted(self.match, tau, side="right") / len(self.match)
        p_tail = np.mean(self.match > t.u)
        tail = p_tail * genpareto.sf(np.maximum(tau - t.u, 0), t.xi, scale=t.sigma)
        return np.where(tau > t.u, tail, body)

    def missed_novel(self, tau: np.ndarray) -> np.ndarray:
        """1 - G_nm(tau) = P(non-match error <= tau)."""
        tau = np.asarray(tau, dtype=float)
        t = self.nonmatch_tail
        body = np.searchsorted(self.nonmatch, tau, side="right") / len(self.nonmatch)
        p_tail = np.mean(-self.nonmatch > t.u)
        tail = p_tail * genpareto.sf(np.maximum(-tau - t.u, 0), t.xi, scale=t.sigma)
        return np.where(-tau > t.u, tail, body)


def make_cdfs(match: np.ndarray, nonmatch: np.ndarray, frac: float = 0.1) -> ErrorCDFs:
    """Fit the high tail of the match errors and the low tail of the non-match errors."""
    match, nonmatch = np.sort(np.asarray(match, float)), np.sort(np.asarray(nonmatch, float))
    return ErrorCDFs(match, nonmatch, fit_tail(match, frac), fit_tail(-nonmatch, frac))


def threshold(match: np.ndarray, nonmatch: np.ndarray, p_u: float, frac: float = 0.1,
              grid: int = 1000) -> float:
    """tau* minimising (1 - p_u) P(false novel) + p_u P(missed novel); gap midpoint if disjoint."""
    match, nonmatch = np.asarray(match, float), np.asarray(nonmatch, float)
    if match.max() < nonmatch.min():
        return float((match.max() + nonmatch.min()) / 2)
    cdf = make_cdfs(match, nonmatch, frac)
    taus = np.linspace(min(match.min(), nonmatch.min()), max(match.max(), nonmatch.max()), grid)
    risk = (1 - p_u) * cdf.false_novel(taus) + p_u * cdf.missed_novel(taus)
    return float(taus[np.argmin(risk)])


def level_stats(err: np.ndarray, y: np.ndarray, space: ClassSpace) -> dict[str, np.ndarray]:
    """super_match, super_nm, sub_match and sub_nm per image from errors (N, n) and labels y."""
    err, y = np.asarray(err, float), np.asarray(y)
    sup = space.super_of(np.arange(space.n))
    same = sup[None, :] == sup[y][:, None]
    sibling = same & (np.arange(space.n)[None, :] != y[:, None])
    return {"super_match": err.min(1),
            "super_nm": np.where(~same, err, np.inf).min(1),
            "sub_match": np.where(same, err, np.inf).min(1),
            "sub_nm": np.where(sibling, err, np.inf).min(1)}


def oof_folds(y: np.ndarray, k: int = 5, seed: int = 0) -> np.ndarray:
    """Fold id per image, stratified by label."""
    y = np.asarray(y)
    folds = np.empty(len(y), dtype=int)
    for f, (_, held) in enumerate(StratifiedKFold(k, shuffle=True, random_state=seed).split(y, y)):
        folds[held] = f
    return folds


def oof_errors(h: torch.Tensor, y: np.ndarray, space: ClassSpace, cfg: AEConfig, k: int = 5,
               seed: int = 0, on_epoch_end: Callable[[int, int, dict], None] | None = None) -> np.ndarray:
    """Error matrix on already-standardised h; each row comes from an AE trained without its fold.
    on_epoch_end(fold, epoch, stats) sees every fold's training epochs."""
    y = np.asarray(y)
    folds = oof_folds(y, k, seed)
    err = np.zeros((len(y), space.n))
    for f in range(k):
        train, held = folds != f, folds == f
        # The callback is passed only when given, so train_autoencoder keeps its four-argument call otherwise.
        kw = {} if on_epoch_end is None else {"on_epoch_end": lambda e, st, f=f: on_epoch_end(f, e, st)}
        enc, dec = train_autoencoder(h[torch.as_tensor(train)], y[train], space, replace(cfg, seed=cfg.seed + f), **kw)
        err[held] = np.asarray(error_matrix(enc, dec, h[torch.as_tensor(held)], space.n).cpu())
    return err


@dataclass
class NoveltyModel:
    """Autoencoder trained on all training features plus its two-level thresholds."""
    enc: Encoder
    dec: FiLMDecoder
    mean: torch.Tensor
    std: torch.Tensor
    tau0: float
    tau_sub: dict[int, float]
    stats: dict = field(default_factory=dict)
    y: np.ndarray | None = None
    p_u_super: float = 0.28
    p_u_sub: float = 0.5
    frac: float = 0.1
    fit_log: dict = field(default_factory=dict)  # last-epoch training losses: per fold, fold means, final model


def fit_thresholds(stats: dict, y: np.ndarray, space: ClassSpace, p_u_super: float, p_u_sub: float,
                   frac: float = 0.1) -> tuple[float, dict[int, float]]:
    """tau0 from the pooled super-class statistics and one sub-class tau per training super-class."""
    tau0 = threshold(stats["super_match"], stats["super_nm"], p_u_super, frac)
    ysup = space.super_of(np.asarray(y))
    tau_sub = {int(s): threshold(stats["sub_match"][ysup == s], stats["sub_nm"][ysup == s], p_u_sub, frac)
               for s in np.unique(ysup)}
    return tau0, tau_sub


def with_thresholds(nov: "NoveltyModel", space: ClassSpace, p_u_super: float | None = None,
                    p_u_sub: float | None = None, frac: float | None = None) -> "NoveltyModel":
    """The same autoencoder with thresholds refit from its stored out-of-fold statistics."""
    p_u_super = nov.p_u_super if p_u_super is None else p_u_super
    p_u_sub = nov.p_u_sub if p_u_sub is None else p_u_sub
    frac = nov.frac if frac is None else frac
    tau0, tau_sub = fit_thresholds(nov.stats, nov.y, space, p_u_super, p_u_sub, frac)
    return replace(nov, tau0=tau0, tau_sub=tau_sub, p_u_super=p_u_super, p_u_sub=p_u_sub, frac=frac)


def fit_novelty(feats: torch.Tensor, y: np.ndarray, space: ClassSpace, cfg: AEConfig,
                p_u_super: float = 0.28, p_u_sub: float = 0.5, frac: float = 0.1,
                k: int = 5, on_epoch_end: EpochCallback | None = None) -> NoveltyModel:
    """Standardise, compute out-of-fold errors, fit tau0 and one tau per super-class, train the final AE.
    on_epoch_end(epoch, stats) sees only the final autoencoder's epochs; the folds' and the final model's
    last-epoch losses are kept in fit_log ("fold{f}/stage2/loss", "folds_mean/stage2/loss", "final/...")."""
    y = np.asarray(y)
    cfg = replace(cfg, dim=feats.shape[1])  # the autoencoder's input is the backbone's feature size
    mean, std = feature_stats(feats, np.arange(len(feats)))
    h = (feats.float() - mean.to(feats.device)) / std.to(feats.device)
    last: dict = {}

    def keep_fold(f, epoch, stats):
        last.update({f"fold{f}/{key}": v for key, v in stats.items()})

    track = on_epoch_end is not None
    st = level_stats(oof_errors(h, y, space, cfg, k, cfg.seed, keep_fold if track else None), y, space)
    tau0, tau_sub = fit_thresholds(st, y, space, p_u_super, p_u_sub, frac)

    def final(epoch, stats):
        last.update({f"final/{key}": v for key, v in stats.items()})
        on_epoch_end(epoch, stats)

    enc, dec = train_autoencoder(h, y, space, cfg, **({"on_epoch_end": final} if track else {}))
    if track:
        for key in {key.split("/", 1)[1] for key in last if key.startswith("fold")}:
            last[f"folds_mean/{key}"] = float(np.mean([last[f"fold{f}/{key}"] for f in range(k)]))
    return NoveltyModel(enc, dec, mean, std, tau0, tau_sub, st, y, p_u_super, p_u_sub, frac, last)


def load_novelty(path, space: ClassSpace, device: str = "cpu", cfg: AEConfig = AEConfig()) -> NoveltyModel:
    """A NoveltyModel saved by run_probes.py or run_finetune.py (weights, standardisation, OOF stats)."""
    d = torch.load(path, map_location="cpu", weights_only=False)
    cfg = replace(cfg, dim=d["mean"].numel())
    enc, dec = Encoder(space.n, cfg), FiLMDecoder(space.n, cfg)
    enc.load_state_dict(d["enc"])
    dec.load_state_dict(d["dec"])
    return NoveltyModel(enc.to(device).eval(), dec.to(device).eval(), d["mean"], d["std"], d["tau0"],
                        {int(k): v for k, v in d["tau_sub"].items()}, d.get("stats", {}), d.get("y"),
                        d.get("p_u_super", 0.28), d.get("p_u_sub", 0.5), d.get("frac", 0.1))
