"""Greedy minimal sufficient circuit selection.

Given a candidate set V (nodes = (layer, feature)) ordered by score, find the
smallest subset C* such that ablating V \ C* on positive prompts changes
generations by less than eps_suf, where d() = α·MSE + β·CLIP_dist + γ·|S_c diff|.
"""
from __future__ import annotations
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Tuple

import torch


@dataclass
class Circuit:
    nodes: List[Tuple[int, int]]               # [(layer, feature), ...]
    edges: List[Tuple[Tuple[int, int], Tuple[int, int], float]] = field(default_factory=list)
    sufficiency_loss: float = 0.0


def greedy_minimal_circuit(
    candidate_nodes: List[Tuple[int, int, float]],     # (layer, feature, score) sorted desc by |score|
    sufficiency_fn: Callable[[List[Tuple[int, int]]], float],
    eps_suf: float,
    *,
    max_size: int = 256,
    patience: int = 4,
) -> Circuit:
    """Forward selection: start empty, add the next-best node only if it reduces
    sufficiency loss. Stop when loss < eps_suf or `patience` consecutive adds fail
    to improve. Computes only sufficiency (V \ C* ablation), not necessity here."""
    chosen: List[Tuple[int, int]] = []
    last_loss = sufficiency_fn(chosen)
    no_improve = 0
    for layer, feat, _score in candidate_nodes:
        if len(chosen) >= max_size:
            break
        chosen.append((layer, feat))
        loss = sufficiency_fn(chosen)
        if loss + 1e-9 < last_loss:
            last_loss = loss
            no_improve = 0
        else:
            chosen.pop()
            no_improve += 1
            if no_improve >= patience:
                break
        if last_loss < eps_suf:
            break
    return Circuit(nodes=chosen, sufficiency_loss=last_loss)
