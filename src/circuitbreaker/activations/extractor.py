"""Run the FLUX denoising loop over a list of prompts and harvest residual-stream
activations at the chosen layer indices for a chosen subset of timesteps.

Storage trick: residual at 512x512 is [B, T_seq=1024, D=3072] per layer per step.
Caching the full sequence over 100k prompts is ~16TB. We subsample
`tokens_per_step` random token positions per (prompt, step) before sharding;
default 64 keeps things feasible (~120GB / 8-layer concept run).
"""

from __future__ import annotations
from typing import Dict, List, Optional
import torch
from tqdm.auto import tqdm

from ..backbone.flux import FluxBackbone
from .cache import ShardedActivationWriter


@torch.no_grad()
def extract_activations(
    backbone: FluxBackbone,
    prompts: List[str],
    layer_indices: List[int],
    writer: ShardedActivationWriter,
    *,
    timesteps_to_record: Optional[List[int]] = None,
    num_inference_steps: int = 28,
    guidance_scale: float = 3.5,
    height: int = 512,
    width: int = 512,
    micro_batch: int = 2,
    prompt_offset: int = 0,
    tokens_per_step: int = 64,
) -> None:
    """Iterates `prompts` in micro-batches; for each denoising step in
    `timesteps_to_record` (default: 4 evenly spaced steps), records the cached
    residuals at the requested layer indices via the FLUX hooks.
    """
    pipe = backbone.pipe
    if timesteps_to_record is None:
        s = num_inference_steps
        timesteps_to_record = sorted(set([s // 6, s // 3, s // 2, (2 * s) // 3]))

    for start in tqdm(range(0, len(prompts), micro_batch), desc="extract"):
        chunk = prompts[start: start + micro_batch]
        with backbone.hooks(layer_indices, record=True, patch_fn=None, on_device=True) as state:
            def cb(pipe_obj, step_i, t, callback_kwargs):
                if step_i in timesteps_to_record:
                    for li in list(state.cache.keys()):
                        acts = state.cache[li]            # on-device, [B, T, D]
                        if acts.dim() != 3:
                            continue
                        B, T, D = acts.shape
                        if tokens_per_step and tokens_per_step < T:
                            tok_idx = torch.randperm(T, device=acts.device)[:tokens_per_step]
                            acts = acts.index_select(1, tok_idx)
                        # flush to writer in fp16 on CPU
                        acts_cpu = acts.to(torch.float16).cpu().contiguous()
                        steps_t = torch.full((B,), step_i, dtype=torch.int32)
                        pids_t = torch.arange(B, dtype=torch.int32) + (start + prompt_offset)
                        writer.add(li, acts_cpu, steps_t, pids_t)
                        del state.cache[li]
                return callback_kwargs

            pipe(prompt=chunk,
                 num_inference_steps=num_inference_steps,
                 guidance_scale=guidance_scale,
                 height=height, width=width,
                 callback_on_step_end=cb,
                 callback_on_step_end_tensor_inputs=["latents"])
    writer.finalize()
