"""Linear head on standardised features, with optional dropout, and super-class sums."""
import torch
from torch import nn


class LinearHead(nn.Module):
    """Standardise h with buffers mean and std, then self.dropout, then self.linear (dim -> n_classes)."""

    def __init__(self, dim: int, n_classes: int, mean: torch.Tensor, std: torch.Tensor,
                 dropout: float = 0.0):
        super().__init__()
        self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32).clone())
        self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32).clone())
        self.dropout = nn.Dropout(dropout)
        self.linear = nn.Linear(dim, n_classes)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.linear(self.dropout((h - self.mean) / self.std))

    @torch.no_grad()
    def fold(self) -> nn.Linear:
        """Linear layer on raw h equal to this head in eval mode."""
        w = self.linear.weight / self.std
        out = nn.Linear(w.shape[1], w.shape[0]).to(w.device)
        out.weight.copy_(w)
        out.bias.copy_(self.linear.bias - w @ self.mean)
        return out


def feature_stats(feats: torch.Tensor, idx) -> tuple[torch.Tensor, torch.Tensor]:
    """Mean and std of the rows idx only."""
    rows = feats[torch.as_tensor(idx, dtype=torch.long)].float()
    return rows.mean(0), rows.std(0).clamp_min(1e-6)


def super_probs(p: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    """Super-class probabilities (N, 3) from sub-class probabilities (N, n) and the 0/1 matrix."""
    return p @ m.to(p.dtype)


def load_head(rdir, n: int) -> LinearHead:
    """Restore the classification head and standardization buffers from a fine-tuned model."""
    sd = torch.load(rdir / "model.pt", map_location="cpu", weights_only=False)
    hd = {k.removeprefix("head."): v for k, v in sd.items() if k.startswith("head.")}
    head = LinearHead(hd["mean"].numel(), n, hd["mean"], hd["std"])
    head.load_state_dict(hd)
    return head
