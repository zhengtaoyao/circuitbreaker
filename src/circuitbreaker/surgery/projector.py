"""Forbidden-subspace projector P^l_C = D (D^T D + eta I)^{-1} D^T.

D is [d_model, m] of decoder columns (one per circuit feature at layer l).
"""
from __future__ import annotations
from typing import Iterable
import torch


def build_subspace_projector(decoder_columns: torch.Tensor, eta: float = 1e-3) -> torch.Tensor:
    """decoder_columns: [d_model, m] (each column is a unit-norm decoder direction).
    Returns P: [d_model, d_model], P @ x projects x onto the forbidden subspace.
    """
    D = decoder_columns
    d_model, m = D.shape
    if m == 0:
        return torch.zeros(d_model, d_model, device=D.device, dtype=D.dtype)
    # gram = D^T D : [m, m]
    gram = D.T @ D
    reg = gram + eta * torch.eye(m, device=D.device, dtype=D.dtype)
    inv = torch.linalg.solve(reg, torch.eye(m, device=D.device, dtype=D.dtype))
    return D @ inv @ D.T


def project_off(P: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    """Apply (I - P) @ W (project columns of W onto the orthogonal complement of
    the forbidden subspace).
    """
    I = torch.eye(P.shape[0], device=P.device, dtype=P.dtype)
    return (I - P) @ W
