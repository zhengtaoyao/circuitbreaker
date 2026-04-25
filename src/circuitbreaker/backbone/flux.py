"""FLUX.1-dev wrapper with residual-stream hooks at chosen MMDiT block indices.

Unified layer index:
  0..18  -> transformer_blocks[i]            (dual stream, hook image stream after block)
  19..56 -> single_transformer_blocks[i-19]  (single stream, hook full residual after block)

Hooks are non-destructive (record only) by default; when patch_fn is set on a hook,
the hook replaces the corresponding stream with the patch (used for activation patching).
"""

from __future__ import annotations
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Tuple

import torch
from torch import nn

FLUX_NUM_DUAL = 19
FLUX_NUM_SINGLE = 38
HIDDEN = 3072


def layer_index_to_block(idx: int) -> Tuple[str, int]:
    if 0 <= idx < FLUX_NUM_DUAL:
        return "dual", idx
    if FLUX_NUM_DUAL <= idx < FLUX_NUM_DUAL + FLUX_NUM_SINGLE:
        return "single", idx - FLUX_NUM_DUAL
    raise ValueError(f"layer index {idx} out of FLUX range [0, {FLUX_NUM_DUAL + FLUX_NUM_SINGLE})")


@dataclass
class HookState:
    record: bool = True
    # cache holds residuals for the most-recent forward at each hooked layer.
    # By default we keep tensors on-device in their native dtype so the inner
    # block loop is fast; the caller copies to CPU/fp16 when flushing.
    cache: Dict[int, torch.Tensor] = field(default_factory=dict)
    on_device: bool = True
    # If False (training mode), the cache holds the LIVE tensor (gradient still
    # flows through it). If True (default, inference), the hook .detach()es so
    # downstream stats can't accidentally double-backward.
    detach: bool = True
    # patch_fn(layer_idx, residual) -> residual (called to optionally overwrite)
    patch_fn: Optional[Callable[[int, torch.Tensor], torch.Tensor]] = None


class FluxBackbone:
    """Thin wrapper around `diffusers.FluxPipeline` exposing residual hooks.

    Lazy-imports diffusers so unit tests can mock the transformer.
    """

    def __init__(
        self,
        repo: str = "black-forest-labs/FLUX.1-dev",
        dtype: torch.dtype = torch.bfloat16,
        device: str = "cuda",
        hf_token: Optional[str] = None,
    ):
        from diffusers import FluxPipeline  # noqa: WPS433

        self.repo = repo
        self.dtype = dtype
        self.device = device
        self.pipe = FluxPipeline.from_pretrained(repo, torch_dtype=dtype, token=hf_token)
        self.pipe.to(device)
        self.transformer = self.pipe.transformer
        self.dual_blocks: nn.ModuleList = self.transformer.transformer_blocks
        self.single_blocks: nn.ModuleList = self.transformer.single_transformer_blocks
        assert len(self.dual_blocks) == FLUX_NUM_DUAL, len(self.dual_blocks)
        assert len(self.single_blocks) == FLUX_NUM_SINGLE, len(self.single_blocks)
        # Freeze every parameter — only later-attached LoRA modules will be
        # trainable. This is essential for gradient-tracked forwards: any param
        # with requires_grad=True forces autograd to retain intermediates.
        for p in self.transformer.parameters():
            p.requires_grad_(False)
        for enc_name in ("text_encoder", "text_encoder_2", "text_encoder_3"):
            enc = getattr(self.pipe, enc_name, None)
            if enc is not None:
                for p in enc.parameters():
                    p.requires_grad_(False)
        if hasattr(self.pipe, "vae"):
            for p in self.pipe.vae.parameters():
                p.requires_grad_(False)
        self._handles: List[torch.utils.hooks.RemovableHandle] = []
        self._hook_indices: List[int] = []
        self._state = HookState()

    # ---------------------- hook lifecycle ----------------------
    def install_hooks(self, indices: List[int]) -> None:
        self.remove_hooks()
        self._hook_indices = list(indices)

        # Both FluxTransformerBlock and FluxSingleTransformerBlock in
        # diffusers >= 0.32 return (encoder_hidden_states, hidden_states).
        # We hook the image stream `hidden_states` (the second element).
        def make_hook(i: int, _kind: str):
            def hook(_mod, _inp, out):
                if isinstance(out, tuple):
                    enc, h = out[0], out[1]
                else:
                    enc, h = None, out
                if self._state.record:
                    cap = h.detach() if self._state.detach else h
                    self._state.cache[i] = cap if self._state.on_device else cap.to("cpu", non_blocking=True)
                if self._state.patch_fn is not None:
                    h = self._state.patch_fn(i, h)
                if isinstance(out, tuple):
                    return (enc, h) + out[2:]
                return h
            return hook

        make_dual = lambda i: make_hook(i, "dual")
        make_single = lambda i: make_hook(i, "single")

        for idx in indices:
            kind, local = layer_index_to_block(idx)
            block = (self.dual_blocks if kind == "dual" else self.single_blocks)[local]
            fn = make_dual(idx) if kind == "dual" else make_single(idx)
            self._handles.append(block.register_forward_hook(fn))

    def remove_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []

    @contextmanager
    def hooks(self, indices: List[int], record: bool = True,
              patch_fn: Optional[Callable[[int, torch.Tensor], torch.Tensor]] = None,
              on_device: bool = True, detach: bool = True):
        self.install_hooks(indices)
        prev = (self._state.record, self._state.patch_fn, self._state.on_device, self._state.detach)
        self._state.record, self._state.patch_fn = record, patch_fn
        self._state.on_device, self._state.detach = on_device, detach
        self._state.cache.clear()
        try:
            yield self._state
        finally:
            self._state.record, self._state.patch_fn, self._state.on_device, self._state.detach = prev
            self.remove_hooks()

    # ---------------------- generation ----------------------
    @torch.no_grad()
    def generate(self, prompts: List[str], num_inference_steps: int = 28,
                 guidance_scale: float = 3.5, height: int = 1024, width: int = 1024,
                 generator: Optional[torch.Generator] = None):
        return self.pipe(
            prompt=prompts,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            height=height, width=width,
            generator=generator,
        ).images

    @torch.no_grad()
    def encode_prompts(self, prompts: List[str]):
        """Returns the (pooled, prompt_embeds, text_ids) tuple used by FluxPipeline."""
        return self.pipe.encode_prompt(prompt=prompts, prompt_2=None, device=self.device,
                                       num_images_per_prompt=1)

    # ---------------------- direct transformer call ----------------------
    def transformer_forward(self, hidden_states, encoder_hidden_states, pooled_projections,
                            timestep, img_ids, txt_ids, guidance=None):
        kwargs = dict(
            hidden_states=hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            pooled_projections=pooled_projections,
            timestep=timestep,
            img_ids=img_ids,
            txt_ids=txt_ids,
            return_dict=False,
        )
        if guidance is not None:
            kwargs["guidance"] = guidance
        return self.transformer(**kwargs)[0]
