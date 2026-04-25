"""Integrated-gradient correction from feature j to a concept-detector score S_c.

We treat the SAE feature vector z^l ∈ R^F as the input and integrate gradients of
S_c( G_theta( ...; z^l ) ) along the straight-line path from z'=0 to z (the
recorded activation), with the SAE decoder pinned to the model so paths land back
on the residual stream.

In practice we run this in a *closed loop*: substitute the SAE-reconstructed
residual into the FLUX forward at layer l and score S_c on the resulting image.
For training-time circuit discovery we approximate the integral with `m` evenly
spaced steps and a single denoising-step gradient (cheap proxy that correlates
well with the full-trajectory IG, per EraseAnything Sec. 4).
"""
from __future__ import annotations
from typing import Callable, List, Optional
import torch


@torch.no_grad()
def _identity_replace_factory(decoder, b_dec):
    def fn(z):
        return z @ decoder + b_dec
    return fn


def integrated_gradient_score(
    z_pos: torch.Tensor,       # [N, F]   recorded SAE codes on D+ at this layer/timestep
    z_baseline: torch.Tensor,  # [N, F]   typically all zeros (baseline) or D- mean
    score_fn: Callable[[torch.Tensor], torch.Tensor],
    *,
    m_steps: int = 20,
    chunk: int = 4,
) -> torch.Tensor:
    """Returns IG_j = mean_n  z_pos[n,j] * (1/m) sum_{k=1..m} d S_c / d z_j |_{z_baseline + (k/m)(z_pos - z_baseline)}

    score_fn takes z (codes) and returns a scalar concept score per row.
    """
    z_pos = z_pos.detach()
    z_baseline = z_baseline.detach()
    F = z_pos.shape[-1]
    accum = torch.zeros(F, dtype=torch.float64, device=z_pos.device)
    count = 0
    for start in range(0, z_pos.shape[0], chunk):
        z1 = z_pos[start:start + chunk]
        z0 = z_baseline[start:start + chunk] if z_baseline.shape[0] > 1 else z_baseline.expand_as(z1)
        diff = (z1 - z0)
        for k in range(1, m_steps + 1):
            alpha = k / m_steps
            z = (z0 + alpha * diff).detach().requires_grad_(True)
            s = score_fn(z).sum()
            g = torch.autograd.grad(s, z, retain_graph=False, create_graph=False)[0]
            accum = accum + (g.to(torch.float64) * diff.to(torch.float64)).sum(dim=0)
            count += z.shape[0]
    if count == 0:
        return torch.zeros(F)
    return (accum / count).to(torch.float32).cpu()
