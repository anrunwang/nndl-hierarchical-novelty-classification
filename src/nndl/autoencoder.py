"""Class-conditioned autoencoder (C2AE in feature space): encoder, FiLM decoder, losses, errors."""
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from nndl.classes import ClassSpace


@dataclass
class AEConfig:
    """Autoencoder sizes, loss weights and training settings."""
    dim: int = 768
    hidden: int = 256
    code: int = 64
    n_layers: int = 1  # hidden layers per side (encoder dim -> hidden^n -> code, decoder code -> hidden^n -> dim)
    w_match: float = 0.9
    w_other: float = 0.05    # non-match target from another super-class
    w_sibling: float = 0.05  # non-match target from a sibling in the same super-class
    lr: float = 1e-3
    batch_size: int = 256
    epochs_stage1: int = 30
    epochs_stage2: int = 100
    seed: int = 0


def label_vector(c: torch.Tensor, n: int) -> torch.Tensor:
    """±1 condition vectors of shape (N, n): +1 at class c, -1 elsewhere."""
    c = torch.as_tensor(c, dtype=torch.long)
    v = -torch.ones(len(c), n, device=c.device)
    v[torch.arange(len(c), device=c.device), c] = 1.0
    return v


EpochCallback = Callable[[int, dict], None]


def mlp(d_in: int, hidden: int, d_out: int, n_layers: int) -> nn.Sequential:
    """d_in -> hidden (n_layers times, each Linear + ReLU) -> d_out. n_layers = 1 gives Linear, ReLU, Linear."""
    if n_layers < 1:
        raise ValueError("n_layers must be at least 1")
    layers: list[nn.Module] = [nn.Linear(d_in, hidden), nn.ReLU()]
    for _ in range(n_layers - 1):
        layers += [nn.Linear(hidden, hidden), nn.ReLU()]
    return nn.Sequential(*layers, nn.Linear(hidden, d_out))


class Encoder(nn.Module):
    """E: dim -> hidden (n_layers) -> code, with its own linear classifier on the code for stage 1."""

    def __init__(self, n_classes: int, cfg: AEConfig = AEConfig()):
        super().__init__()
        self.net = mlp(cfg.dim, cfg.hidden, cfg.code, cfg.n_layers)
        self.cls = nn.Linear(cfg.code, n_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(h)

    def classify(self, z: torch.Tensor) -> torch.Tensor:
        """Stage-1 logits from the code z."""
        return self.cls(z)


class FiLMDecoder(nn.Module):
    """G: FiLM-modulate the code z by the class condition, then code -> hidden (n_layers) -> dim."""

    def __init__(self, n_classes: int, cfg: AEConfig = AEConfig()):
        super().__init__()
        self.n = n_classes
        self.gamma = nn.Linear(n_classes, cfg.code)
        self.beta = nn.Linear(n_classes, cfg.code)
        self.net = mlp(cfg.code, cfg.hidden, cfg.dim, cfg.n_layers)

    def film(self, c: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Scale and shift (each (N, code)) for contiguous classes c."""
        v = label_vector(torch.as_tensor(c, device=self.gamma.weight.device), self.n)
        return self.gamma(v), self.beta(v)

    def forward(self, z: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.film(c)
        return self.net(gamma * z + beta)


def l1(x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Per-row L1 distance, averaged over the feature dimension."""
    return (x - y).abs().mean(1)


def stage1_loss(enc: Encoder, h: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Cross-entropy of the encoder's classifier on the code."""
    return F.cross_entropy(enc.classify(enc(h)), y)


def sample_nonmatch(y: np.ndarray, pool_y: np.ndarray, space: ClassSpace,
                    rng: np.random.Generator):
    """Per image: a (other super-class), b (sibling), and pool indices ta, tb of targets in a, b."""
    y, pool_y = np.asarray(y), np.asarray(pool_y)
    sup = space.super_of(np.arange(space.n))
    in_pool = np.zeros(space.n, dtype=bool)
    in_pool[np.unique(pool_y)] = True
    a, b = np.empty(len(y), dtype=int), np.empty(len(y), dtype=int)
    for u in np.unique(y):
        mask = y == u
        others = np.flatnonzero((sup != sup[u]) & in_pool)
        siblings = np.flatnonzero((sup == sup[u]) & in_pool & (np.arange(space.n) != u))
        if len(others) == 0 or len(siblings) == 0:
            raise ValueError(f"class {u} has no other-super-class or sibling class in the pool")
        a[mask] = rng.choice(others, mask.sum())
        b[mask] = rng.choice(siblings, mask.sum())
    ta, tb = np.empty_like(a), np.empty_like(b)
    for wrong, target in ((a, ta), (b, tb)):
        for c in np.unique(wrong):
            mask = wrong == c
            target[mask] = rng.choice(np.flatnonzero(pool_y == c), mask.sum())
    return a, b, ta, tb


def ae_loss_terms(h: torch.Tensor, z: torch.Tensor, dec: FiLMDecoder, y: torch.Tensor,
                  a: torch.Tensor, b: torch.Tensor, h_a: torch.Tensor, h_b: torch.Tensor,
                  cfg: AEConfig = AEConfig()) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Per-row weighted terms of ae_loss: match, other-super-class and sibling L1."""
    return (cfg.w_match * l1(h, dec(z, y)), cfg.w_other * l1(h_a, dec(z, a)), cfg.w_sibling * l1(h_b, dec(z, b)))


def ae_loss(h: torch.Tensor, z: torch.Tensor, dec: FiLMDecoder, y: torch.Tensor,
            a: torch.Tensor, b: torch.Tensor, h_a: torch.Tensor, h_b: torch.Tensor,
            cfg: AEConfig = AEConfig()) -> torch.Tensor:
    """w_match L1 to the image + w_other L1 to an other-super-class target + w_sibling L1 to a sibling target
    (0.9, 0.05, 0.05 by default)."""
    t_match, t_other, t_sibling = ae_loss_terms(h, z, dec, y, a, b, h_a, h_b, cfg)
    return (t_match + t_other + t_sibling).mean()


def _batches(n: int, batch_size: int, g: torch.Generator):
    return torch.randperm(n, generator=g).split(batch_size)


def train_stage1(h: torch.Tensor, y: torch.Tensor, space: ClassSpace, cfg: AEConfig,
                 on_epoch_end: EpochCallback | None = None) -> Encoder:
    """Train E and its classifier with cross-entropy, then freeze E. on_epoch_end(epoch, stats) gets the epoch's
    mean cross-entropy ("stage1/ce") and the classifier's running train accuracy ("stage1/train_acc")."""
    y = torch.as_tensor(y, dtype=torch.long, device=h.device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg.seed)
        enc = Encoder(space.n, cfg).to(h.device)
        opt = torch.optim.AdamW(enc.parameters(), lr=cfg.lr)
        g = torch.Generator().manual_seed(cfg.seed)
        for epoch in range(cfg.epochs_stage1):
            ce_sum = torch.zeros((), device=h.device)
            correct = torch.zeros((), device=h.device)
            n_batches = 0
            for idx in _batches(len(y), cfg.batch_size, g):
                idx = idx.to(h.device)
                logits = enc.classify(enc(h[idx]))
                loss = F.cross_entropy(logits, y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                if on_epoch_end is not None:
                    ce_sum += loss.detach()
                    correct += (logits.detach().argmax(1) == y[idx]).sum()
                    n_batches += 1
            if on_epoch_end is not None:
                on_epoch_end(epoch, {"stage1/ce": ce_sum.item() / n_batches,
                                     "stage1/train_acc": correct.item() / len(y)})
    enc.eval().requires_grad_(False)
    return enc


def train_stage2(enc: Encoder, h: torch.Tensor, y: torch.Tensor, space: ClassSpace,
                 cfg: AEConfig, on_epoch_end: EpochCallback | None = None) -> FiLMDecoder:
    """Train G with the match and non-match losses; targets come only from h. on_epoch_end(epoch, stats) gets the
    epoch means of the total loss ("stage2/loss") and its weighted parts ("stage2/match", "stage2/other",
    "stage2/sibling"), which add up to the total."""
    y_np = np.asarray(torch.as_tensor(y).cpu())
    y = torch.as_tensor(y_np, dtype=torch.long, device=h.device)
    with torch.no_grad():
        z = enc(h)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg.seed + 1)
        dec = FiLMDecoder(space.n, cfg).to(h.device)
        opt = torch.optim.AdamW(dec.parameters(), lr=cfg.lr)
        g = torch.Generator().manual_seed(cfg.seed + 1)
        rng = np.random.default_rng(cfg.seed + 1)
        for epoch in range(cfg.epochs_stage2):
            sums = torch.zeros(3, device=h.device)
            n_batches = 0
            for idx in _batches(len(y), cfg.batch_size, g):
                a, b, ta, tb = sample_nonmatch(y_np[idx.numpy()], y_np, space, rng)
                idx = idx.to(h.device)
                a, b = torch.as_tensor(a, device=h.device), torch.as_tensor(b, device=h.device)
                ta, tb = torch.as_tensor(ta, device=h.device), torch.as_tensor(tb, device=h.device)
                terms = ae_loss_terms(h[idx], z[idx], dec, y[idx], a, b, h[ta], h[tb], cfg)
                loss = (terms[0] + terms[1] + terms[2]).mean()
                opt.zero_grad()
                loss.backward()
                opt.step()
                if on_epoch_end is not None:
                    sums += torch.stack([t.detach().mean() for t in terms])
                    n_batches += 1
            if on_epoch_end is not None:
                m, o, s = (sums / n_batches).tolist()
                on_epoch_end(epoch, {"stage2/loss": m + o + s, "stage2/match": m, "stage2/other": o,
                                     "stage2/sibling": s})
    return dec.eval()


def train_autoencoder(h: torch.Tensor, y: torch.Tensor, space: ClassSpace, cfg: AEConfig,
                      on_epoch_end: EpochCallback | None = None) -> tuple[Encoder, FiLMDecoder]:
    """Both stages on standardised features h with contiguous labels y; the callback sees both stages'
    epochs (keys start with "stage1/" or "stage2/")."""
    enc = train_stage1(h, y, space, cfg, on_epoch_end)
    return enc, train_stage2(enc, h, y, space, cfg, on_epoch_end)


@torch.no_grad()
def error_matrix(enc: Encoder, dec: FiLMDecoder, h: torch.Tensor, n_classes: int,
                 batch_size: int = 1024) -> torch.Tensor:
    """Errors e_c = l1(h, G(E(h) | c)) for every known class c, shape (N, n), in fp32."""
    device = next(dec.parameters()).device
    out = []
    classes = torch.arange(n_classes, device=device)
    for hb in h.float().split(batch_size):
        hb = hb.to(device)
        z = enc(hb).repeat_interleave(n_classes, 0)
        recon = dec(z, classes.repeat(len(hb)))
        out.append(l1(hb.repeat_interleave(n_classes, 0), recon).view(len(hb), n_classes).cpu())
    return torch.cat(out)
