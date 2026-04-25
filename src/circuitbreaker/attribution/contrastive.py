"""Contrastive feature attribution.

s_j^l = ( E_{D+}[z_j] - E_{D-}[z_j] ) / ( sqrt(Var_{D+ ∪ D-}[z_j]) + eps ) * IG_j
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, Optional
import torch


@dataclass
class ContrastiveStats:
    mean_pos: torch.Tensor   # [F]
    mean_neg: torch.Tensor   # [F]
    var_all: torch.Tensor    # [F]
    n_pos: int
    n_neg: int


class StreamingMoments:
    """Welford's algorithm in feature space; tensors live on CPU."""

    def __init__(self, n_features: int):
        self.n = 0
        self.mean = torch.zeros(n_features, dtype=torch.float64)
        self.M2 = torch.zeros(n_features, dtype=torch.float64)

    def update(self, x: torch.Tensor) -> None:
        x = x.detach().to(torch.float64).reshape(-1, x.shape[-1])
        for row in x:                # streaming token-by-token to keep RAM small
            self.n += 1
            delta = row - self.mean
            self.mean += delta / self.n
            self.M2 += delta * (row - self.mean)

    def update_batch(self, x: torch.Tensor) -> None:
        x = x.detach().to(torch.float64).reshape(-1, x.shape[-1])
        n_b = x.shape[0]
        if n_b == 0:
            return
        m_b = x.mean(dim=0)
        var_b_unscaled = ((x - m_b) ** 2).sum(dim=0)
        if self.n == 0:
            self.n = n_b
            self.mean = m_b
            self.M2 = var_b_unscaled
            return
        delta = m_b - self.mean
        new_n = self.n + n_b
        self.mean = self.mean + delta * (n_b / new_n)
        self.M2 = self.M2 + var_b_unscaled + (delta ** 2) * (self.n * n_b / new_n)
        self.n = new_n

    @property
    def variance(self) -> torch.Tensor:
        if self.n < 2:
            return torch.zeros_like(self.M2)
        return self.M2 / max(1, self.n - 1)


def contrastive_score(
    pos_acts: torch.Tensor,        # [N+, F]
    neg_acts: torch.Tensor,        # [N-, F]
    ig_correction: Optional[torch.Tensor] = None,   # [F], from integrated_gradient_score
    eps: float = 1e-6,
) -> torch.Tensor:
    """Direct (non-streaming) version. Use StreamingMoments for the corpus loop."""
    p = pos_acts.to(torch.float64)
    n = neg_acts.to(torch.float64)
    mp, mn = p.mean(0), n.mean(0)
    all_ = torch.cat([p, n], dim=0)
    var = all_.var(0, unbiased=True)
    s = (mp - mn) / (var.sqrt() + eps)
    if ig_correction is not None:
        s = s * ig_correction.to(torch.float64)
    return s.to(torch.float32)
