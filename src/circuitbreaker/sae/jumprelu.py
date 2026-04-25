"""JumpReLU sparse autoencoder.

z_j = (W_enc h + b_enc)_j  if (...) > theta_j else 0

We use the straight-through estimator from Rajamanoharan et al. 2024 for both the
ReLU jump and the threshold.
"""
from __future__ import annotations
from typing import Optional, Tuple
import torch
from torch import nn

from .topk import TopKSAEBase


class JumpReLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, theta, bandwidth):
        gate = (x > theta).to(x.dtype)
        ctx.save_for_backward(x, theta, torch.tensor(bandwidth, dtype=x.dtype))
        return x * gate

    @staticmethod
    def backward(ctx, grad_output):
        x, theta, bw = ctx.saved_tensors
        # forward gate
        gate = (x > theta).to(x.dtype)
        # x grad: pass through where gate is on
        gx = grad_output * gate
        # theta grad: -kernel((x - theta) / bw) / bw  (rectangular kernel)
        kernel = ((x - theta).abs() <= bw).to(x.dtype) / (2.0 * bw)
        gtheta = -grad_output * kernel
        # reduce theta grad to per-feature shape
        if gtheta.dim() > theta.dim():
            gtheta = gtheta.sum(dim=tuple(range(gtheta.dim() - theta.dim())))
        return gx, gtheta, None


class HeavisideSTE(torch.autograd.Function):
    """Surrogate gradient for L0 = sum (x > theta)."""
    @staticmethod
    def forward(ctx, x, theta, bandwidth):
        gate = (x > theta).to(x.dtype)
        ctx.save_for_backward(x, theta, torch.tensor(bandwidth, dtype=x.dtype))
        return gate

    @staticmethod
    def backward(ctx, grad_output):
        x, theta, bw = ctx.saved_tensors
        kernel = ((x - theta).abs() <= bw).to(x.dtype) / (2.0 * bw)
        gx = grad_output * kernel
        gtheta = -grad_output * kernel
        if gtheta.dim() > theta.dim():
            gtheta = gtheta.sum(dim=tuple(range(gtheta.dim() - theta.dim())))
        return gx, gtheta, None


class JumpReLUSAE(TopKSAEBase):
    def __init__(self, d_model: int, n_features: int, threshold_init: float = 0.02,
                 bandwidth: float = 1.0e-3, decoder_unit_norm: bool = True):
        super().__init__(d_model, n_features, k=0, aux_k=0,
                         decoder_unit_norm=decoder_unit_norm)
        self.log_theta = nn.Parameter(torch.full((n_features,), float(torch.log(torch.tensor(threshold_init)).item())))
        self.bandwidth = bandwidth

    @property
    def theta(self) -> torch.Tensor:
        return self.log_theta.exp()

    def forward(self, h: torch.Tensor, aux_k: Optional[int] = None
                ) -> Tuple[torch.Tensor, torch.Tensor, dict]:
        pre = self.encode_pre(h)
        z = JumpReLU.apply(pre, self.theta, self.bandwidth)
        h_hat = self.decode(z)
        gate = HeavisideSTE.apply(pre, self.theta, self.bandwidth)
        info = {"z": z, "pre": pre, "gate": gate}
        if self.training:
            with torch.no_grad():
                self.global_step += 1
                fired = (z.detach().abs().sum(dim=tuple(range(z.dim() - 1))) > 0)
                self.last_active_step[fired] = self.global_step.item()
        return h_hat, z, info
