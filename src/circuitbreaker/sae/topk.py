"""TopK and BatchTopK sparse autoencoders.

Encoder:    z = TopK(W_enc h + b_enc)
Decoder:    h_hat = W_dec z + b_dec
Decoder columns are kept unit-norm, encoder is initialized as W_dec^T.
AuxK loss revives dead features by feeding the residual through the top-aux
*dead* features as in Anthropic's recipe.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple
import torch
from torch import nn


def _topk_keep(x: torch.Tensor, k: int) -> torch.Tensor:
    if k >= x.shape[-1]:
        return x.clamp_min(0)
    vals, idx = torch.topk(x, k=k, dim=-1)
    out = torch.zeros_like(x)
    out.scatter_(-1, idx, vals.clamp_min(0))
    return out


class TopKSAEBase(nn.Module):
    def __init__(self, d_model: int, n_features: int, k: int,
                 aux_k: int = 0, decoder_unit_norm: bool = True):
        super().__init__()
        self.d_model = d_model
        self.n_features = n_features
        self.k = int(k)
        self.aux_k = int(aux_k)
        self.decoder_unit_norm = decoder_unit_norm
        self.W_enc = nn.Parameter(torch.empty(n_features, d_model))
        self.b_enc = nn.Parameter(torch.zeros(n_features))
        self.W_dec = nn.Parameter(torch.empty(n_features, d_model))
        self.b_dec = nn.Parameter(torch.zeros(d_model))
        # decoder unit-norm rows (each feature's decoder vector)
        nn.init.kaiming_uniform_(self.W_dec, a=5 ** 0.5)
        with torch.no_grad():
            self.W_dec.div_(self.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8))
            self.W_enc.copy_(self.W_dec.detach().clone())
        # bookkeeping for dead features
        self.register_buffer("last_active_step", torch.zeros(n_features, dtype=torch.long))
        self.register_buffer("global_step", torch.zeros(1, dtype=torch.long))

    def encode_pre(self, h: torch.Tensor) -> torch.Tensor:
        return (h - self.b_dec) @ self.W_enc.T + self.b_enc

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec

    def normalize_decoder(self) -> None:
        if not self.decoder_unit_norm:
            return
        with torch.no_grad():
            n = self.W_dec.norm(dim=-1, keepdim=True).clamp_min(1e-8)
            self.W_dec.div_(n)


class TopKSAE(TopKSAEBase):
    """Per-token TopK SAE."""

    def forward(self, h: torch.Tensor, aux_k: Optional[int] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        pre = self.encode_pre(h)
        z = _topk_keep(pre, self.k)
        h_hat = self.decode(z)
        info: dict = {"z": z, "pre": pre}
        if (aux_k or self.aux_k) and self.training:
            ak = int(aux_k or self.aux_k)
            with torch.no_grad():
                age = self.global_step - self.last_active_step
                # mask alive features (active in last window)
                dead_mask = (age > 12500).to(pre.dtype)
            pre_dead = pre * dead_mask
            z_aux = _topk_keep(pre_dead, ak)
            r = h - h_hat.detach()
            aux_recon = z_aux @ self.W_dec + 0.0
            info["aux_recon"] = aux_recon
            info["residual_target"] = r
        # update activity
        if self.training:
            with torch.no_grad():
                self.global_step += 1
                fired = (z.detach().abs().sum(dim=tuple(range(z.dim() - 1))) > 0)
                self.last_active_step[fired] = self.global_step.item()
        return h_hat, z, info


class BatchTopKSAE(TopKSAEBase):
    """BatchTopK: keep the top-(k * batch) activations across the whole batch.
    Maintains average L0 = k per token while allowing variation across tokens.
    """

    def forward(self, h: torch.Tensor, aux_k: Optional[int] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        pre = self.encode_pre(h)
        flat = pre.reshape(-1, pre.shape[-1])     # [N, F]
        N, F = flat.shape
        K = self.k * N
        flat_pos = flat.clamp_min(0)
        # global threshold across all entries
        if K >= flat_pos.numel():
            z_flat = flat_pos
        else:
            kth = torch.topk(flat_pos.flatten(), K).values[-1]
            z_flat = torch.where(flat_pos >= kth, flat_pos, torch.zeros_like(flat_pos))
        z = z_flat.view_as(pre)
        h_hat = self.decode(z)
        info: dict = {"z": z, "pre": pre}
        if self.training:
            with torch.no_grad():
                self.global_step += 1
                fired = (z.detach().abs().sum(dim=tuple(range(z.dim() - 1))) > 0)
                self.last_active_step[fired] = self.global_step.item()
        return h_hat, z, info
