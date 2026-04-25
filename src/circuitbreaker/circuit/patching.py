"""Edge-level activation patching for SAE-feature → SAE-feature.

For (u = (l, j), v = (l', j')) with l < l', we run the FLUX forward on a negative
prompt p- but replace the activation contribution of feature u in layer l with the
positive-prompt activation, then measure the downstream change in feature v at l'
and the final concept score S_c.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple
import torch

from ..backbone.flux import FluxBackbone


@dataclass
class EdgeAttribution:
    src_layer: int
    src_feature: int
    dst_layer: int
    dst_feature: int
    score: float


def _patch_token_residual(h: torch.Tensor, sae_l, j: int, contribution_pos: torch.Tensor):
    """Replace feature j's contribution on the residual h with the positive value.

    Intuition:  h = sum_k z_k * d_k + r   where d_k = decoder row.
    To inject z_j^+ instead of z_j^-, we add (z_j^+ - z_j^-) * d_j.
    """
    z_neg = (h - sae_l.b_dec) @ sae_l.W_enc.T + sae_l.b_enc           # current code
    delta = contribution_pos - z_neg[..., j:j + 1]                    # broadcast
    return h + delta * sae_l.W_dec[j].to(h.dtype)


def edge_attribution(
    backbone: FluxBackbone,
    sae_per_layer: Dict[int, torch.nn.Module],
    pos_codes: Dict[int, torch.Tensor],
    neg_prompts: List[str],
    pos_prompts: List[str],
    src: Tuple[int, int],
    dst: Tuple[int, int],
    score_fn: Callable[[List], torch.Tensor],
    *,
    timestep_idx: int = 14,
    num_inference_steps: int = 28,
    height: int = 512, width: int = 512,
) -> EdgeAttribution:
    """Returns A_{u->v} = E[ S_c(G(p-; patch)) - S_c(G(p-)) ] averaged across pairs.

    Implementation note: a *full* edge sweep over all (l, j) is O(L*F^2) which is
    impossible at expansion 16x. Use the contrastive-attribution top-K *as src
    candidates* and then this function evaluates each candidate edge.
    """
    src_l, src_j = src
    dst_l, dst_j = dst
    assert src_l < dst_l, "edges must go forward"

    # baseline negative-prompt generations
    imgs_base = backbone.generate(neg_prompts, num_inference_steps=num_inference_steps,
                                  height=height, width=width)
    s_base = score_fn(imgs_base)

    # patched generations: at the src layer hook, override feature src_j with the
    # positive-prompt's recorded code at the matched index.
    sae_src = sae_per_layer[src_l]
    pos_code_src = pos_codes[src_l][..., src_j: src_j + 1].to(backbone.device)

    def patch_fn(layer_idx: int, h: torch.Tensor) -> torch.Tensor:
        if layer_idx != src_l:
            return h
        return _patch_token_residual(h, sae_src, src_j, pos_code_src)

    imgs_patch = []
    with backbone.hooks([src_l, dst_l], record=False, patch_fn=patch_fn):
        imgs_patch = backbone.generate(neg_prompts, num_inference_steps=num_inference_steps,
                                       height=height, width=width)

    s_patch = score_fn(imgs_patch)
    return EdgeAttribution(src_layer=src_l, src_feature=src_j,
                           dst_layer=dst_l, dst_feature=dst_j,
                           score=float((s_patch - s_base).mean().item()))
