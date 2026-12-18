"""Linear probe, full fine-tuning and LP-FT for the backbone + linear head."""
import copy
import math
import os
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader

from nndl.classes import ClassSpace
from nndl.head import LinearHead


@dataclass
class ProbeConfig:
    """Linear-probe settings on cached features."""
    lr: float = 1e-3
    weight_decay: float = 1e-3
    batch_size: int = 256
    epochs: int = 100
    dropout: float = 0.0
    seed: int = 0


@dataclass
class FinetuneConfig:
    """Full fine-tuning settings; LP-FT phase 2 sets head_lr_mult to 1."""
    backbone_lr: float = 3e-5
    head_lr_mult: float = 10.0
    weight_decay: float = 0.05
    epochs: int = 10
    warmup_epochs: int = 1
    grad_clip: float = 1.0
    amp: bool = True
    dropout: float = 0.0
    seed: int = 0


class Classifier(nn.Module):
    """Backbone followed by a linear head."""

    def __init__(self, backbone: nn.Module, head: nn.Module):
        super().__init__()
        self.backbone = backbone
        self.head = head

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.backbone(x))


# Token and position embeddings are not weights: like biases and norms they get no weight decay.
NO_DECAY_NAMES = ("class_token", "pos_embedding", "class_embedding", "positional_embedding",
                  "cls_token", "pos_embed", "reg_token", "mask_token")


def _no_decay(name: str, p: torch.Tensor) -> bool:
    return p.ndim < 2 or name.split(".")[-1] in NO_DECAY_NAMES


def _split_decay(named_params) -> tuple[list, list]:
    named = [(n, p) for n, p in named_params if p.requires_grad]
    return [p for n, p in named if not _no_decay(n, p)], [p for n, p in named if _no_decay(n, p)]


def param_groups(model: Classifier, backbone_lr: float, head_lr: float,
                 weight_decay: float) -> list[dict]:
    """AdamW groups: backbone and head at their own rates; no decay on biases and norms."""
    groups = []
    for module, lr in ((model.backbone, backbone_lr), (model.head, head_lr)):
        decay, no_decay = _split_decay(module.named_parameters())
        groups += [{"params": decay, "lr": lr, "weight_decay": weight_decay},
                   {"params": no_decay, "lr": lr, "weight_decay": 0.0}]
    return [g for g in groups if g["params"]]


def train_probe(feats: torch.Tensor, y: torch.Tensor, n_classes: int, cfg: ProbeConfig,
                mean: torch.Tensor, std: torch.Tensor) -> LinearHead:
    """Train a LinearHead on cached features with contiguous labels y."""
    y = torch.as_tensor(y, dtype=torch.long, device=feats.device)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(cfg.seed)
        head = LinearHead(feats.shape[1], n_classes, mean, std, cfg.dropout).to(feats.device)
        decay, no_decay = _split_decay(head.named_parameters())
        opt = torch.optim.AdamW([{"params": decay, "weight_decay": cfg.weight_decay},
                                 {"params": no_decay, "weight_decay": 0.0}], lr=cfg.lr)
        steps_per_epoch = math.ceil(len(y) / cfg.batch_size)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs * steps_per_epoch)
        g = torch.Generator().manual_seed(cfg.seed)
        head.train()
        for _ in range(cfg.epochs):
            for idx in torch.randperm(len(y), generator=g).split(cfg.batch_size):
                idx = idx.to(feats.device)
                loss = F.cross_entropy(head(feats[idx]), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
                sched.step()
    return head.eval()


def lp_ft_model(backbone: nn.Module, probe_head: LinearHead, dropout: float = 0.0) -> Classifier:
    """LP-FT phase-2 start: the backbone plus a copy of the probe head.

    The probe's standardisation stays as frozen buffers rather than being folded into the linear
    layer, so dropout keeps acting on the standardised feature and phase 2 starts from exactly the
    probe's logits."""
    head = copy.deepcopy(probe_head)
    head.dropout.p = dropout
    return Classifier(backbone, head)


def finetune_model(backbone: nn.Module, n_classes: int, mean: torch.Tensor, std: torch.Tensor,
                   dropout: float = 0.0, seed: int = 0) -> Classifier:
    """Full fine-tuning start: the backbone plus a fresh head that standardises with the pretrained
    backbone's training-feature mean and std (frozen buffers)."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        head = LinearHead(len(mean), n_classes, mean, std, dropout)
    return Classifier(backbone, head)


def _warmup_cosine(warmup: int, total: int):
    def f(step: int) -> float:
        if step < warmup:
            return (step + 1) / warmup
        return 0.5 * (1 + math.cos(math.pi * (step - warmup) / max(1, total - warmup)))
    return f


def _rng_state(loader: DataLoader) -> dict:
    gen = getattr(loader, "generator", None)
    return {"torch": torch.get_rng_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "numpy": np.random.get_state(), "python": random.getstate(),
            "loader": gen.get_state() if gen is not None else None}


def _set_rng_state(state: dict, loader: DataLoader) -> None:
    # RNG states are CPU ByteTensors; torch.load(map_location="cuda") moves them, so move them back.
    torch.set_rng_state(state["torch"].cpu())
    if state["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    gen = getattr(loader, "generator", None)
    if gen is not None and state["loader"] is not None:
        gen.set_state(state["loader"].cpu())


def train_finetune(model: Classifier, loader: DataLoader, space: ClassSpace,
                   cfg: FinetuneConfig, device: str = "cpu", ckpt_path: Path | None = None,
                   resume: bool = False,
                   on_epoch_end: Callable[[int, dict], None] | None = None) -> Classifier:
    """Fine-tune backbone and head with cross-entropy; loader yields original sub-class ids.

    With ckpt_path, model, optimizer, scheduler and RNG states are saved after every epoch; with
    resume, training continues from that checkpoint when it exists. on_epoch_end(epoch, stats)
    receives the epoch's mean loss, training accuracy and learning rates."""
    torch.manual_seed(cfg.seed)
    model.to(device).train()
    if cfg.dropout and isinstance(model.head, LinearHead):
        model.head.dropout.p = cfg.dropout
    opt = torch.optim.AdamW(param_groups(model, cfg.backbone_lr, cfg.backbone_lr * cfg.head_lr_mult,
                                         cfg.weight_decay))
    total = cfg.epochs * len(loader)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, _warmup_cosine(cfg.warmup_epochs * len(loader), total))
    start = 0
    if resume and ckpt_path is not None and Path(ckpt_path).exists():
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        _set_rng_state(ck["rng"], loader)
        start = ck["epoch"] + 1
    use_amp = cfg.amp and device.startswith("cuda")
    for epoch in range(start, cfg.epochs):
        model.train()
        loss_sum, correct, seen = 0.0, 0, 0
        for x, sub, _, _ in loader:
            y = torch.as_tensor(space.to_contig(sub.numpy()), device=device)
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x.to(device))
            loss = F.cross_entropy(logits.float(), y)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"non-finite loss {loss.item()} in epoch {epoch}")
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(y)
            correct += (logits.argmax(1) == y).sum().item()
            seen += len(y)
        stats = {"loss": loss_sum / seen, "train_acc": correct / seen,
                 "lr_backbone": opt.param_groups[0]["lr"], "lr_head": opt.param_groups[-1]["lr"]}
        if ckpt_path is not None:
            Path(ckpt_path).parent.mkdir(parents=True, exist_ok=True)
            tmp = Path(str(ckpt_path) + ".tmp")
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "epoch": epoch, "rng": _rng_state(loader), "stats": stats}, tmp)
            os.replace(tmp, ckpt_path)
        if on_epoch_end is not None:
            on_epoch_end(epoch, stats)
    return model.eval()
