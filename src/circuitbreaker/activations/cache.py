"""On-disk sharded activation store using safetensors.

Layout:
  root/
    meta.json
    layer_<idx>/
      shard_00000.safetensors    -> {"acts": [N, T, D], "step": [N], "prompt_id": [N]}
      shard_00001.safetensors
      ...

Designed for streaming SAE training: tokens flatten across (batch, time, seq).
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Tuple
import json, math, os, threading

import torch
from safetensors.torch import save_file, load_file


@dataclass
class ShardSpec:
    layer_idx: int
    rows: int  # rows of the leading axis (sample x time)
    seq_len: int
    d_model: int


class ShardedActivationWriter:
    def __init__(self, root: str | Path, layer_indices: List[int],
                 d_model: int, rows_per_shard: int = 8192):
        self.root = Path(root)
        self.layers = layer_indices
        self.d_model = d_model
        self.rows_per_shard = rows_per_shard
        self.root.mkdir(parents=True, exist_ok=True)
        self._buffers: Dict[int, Dict[str, List[torch.Tensor]]] = {
            i: {"acts": [], "step": [], "prompt_id": []} for i in layer_indices
        }
        self._shard_idx: Dict[int, int] = {i: 0 for i in layer_indices}
        self._meta = {"d_model": d_model, "layers": layer_indices,
                      "rows_per_shard": rows_per_shard, "shards": {str(i): 0 for i in layer_indices}}
        self._lock = threading.Lock()
        for i in layer_indices:
            (self.root / f"layer_{i}").mkdir(parents=True, exist_ok=True)
        self._write_meta()

    def add(self, layer_idx: int, acts: torch.Tensor,
            step: torch.Tensor, prompt_id: torch.Tensor) -> None:
        """acts: [B, T, D] or [B, S, T, D]; we store as [rows, D] by flattening
        leading axes after collapsing seq/time. step/prompt_id are broadcast."""
        a = acts.detach().to(torch.float16).cpu()
        if a.dim() == 4:        # [B, S, T, D]
            B, S, T, D = a.shape
            a = a.reshape(B * S * T, D)
            step = step.repeat_interleave(S * T)
            prompt_id = prompt_id.repeat_interleave(S * T)
        elif a.dim() == 3:      # [B, T, D]
            B, T, D = a.shape
            a = a.reshape(B * T, D)
            step = step.repeat_interleave(T)
            prompt_id = prompt_id.repeat_interleave(T)
        elif a.dim() == 2:      # [B, D]
            pass
        else:
            raise ValueError(f"unexpected acts dim {a.dim()}")
        with self._lock:
            buf = self._buffers[layer_idx]
            buf["acts"].append(a)
            buf["step"].append(step.to(torch.int32))
            buf["prompt_id"].append(prompt_id.to(torch.int32))
            self._maybe_flush(layer_idx)

    def _maybe_flush(self, layer_idx: int) -> None:
        buf = self._buffers[layer_idx]
        rows = sum(t.shape[0] for t in buf["acts"])
        while rows >= self.rows_per_shard:
            acts = torch.cat(buf["acts"], dim=0)
            step = torch.cat(buf["step"], dim=0)
            pid = torch.cat(buf["prompt_id"], dim=0)
            n = self.rows_per_shard
            shard = {"acts": acts[:n].contiguous(),
                     "step": step[:n].contiguous(),
                     "prompt_id": pid[:n].contiguous()}
            self._write_shard(layer_idx, shard)
            buf["acts"] = [acts[n:]]; buf["step"] = [step[n:]]; buf["prompt_id"] = [pid[n:]]
            rows -= n

    def _write_shard(self, layer_idx: int, shard: Dict[str, torch.Tensor]) -> None:
        idx = self._shard_idx[layer_idx]
        path = self.root / f"layer_{layer_idx}" / f"shard_{idx:05d}.safetensors"
        save_file(shard, str(path))
        self._shard_idx[layer_idx] += 1
        self._meta["shards"][str(layer_idx)] = self._shard_idx[layer_idx]
        self._write_meta()

    def _write_meta(self) -> None:
        with open(self.root / "meta.json", "w") as f:
            json.dump(self._meta, f)

    def finalize(self) -> None:
        for i in list(self._buffers.keys()):
            buf = self._buffers[i]
            if not buf["acts"]:
                continue
            acts = torch.cat(buf["acts"], dim=0)
            step = torch.cat(buf["step"], dim=0)
            pid = torch.cat(buf["prompt_id"], dim=0)
            if acts.shape[0] > 0:
                self._write_shard(i, {"acts": acts, "step": step, "prompt_id": pid})
            buf["acts"] = []; buf["step"] = []; buf["prompt_id"] = []


class ActivationStore:
    """Streaming reader. Iterates token batches from a layer's shards in random order."""

    def __init__(self, root: str | Path, layer_idx: int, batch_tokens: int = 4096,
                 shuffle_buffer: int = 16384, seed: int = 0, dtype=torch.bfloat16):
        self.root = Path(root)
        self.layer_idx = layer_idx
        self.batch_tokens = batch_tokens
        self.shuffle_buffer = shuffle_buffer
        self.seed = seed
        self.dtype = dtype
        with open(self.root / "meta.json") as f:
            meta = json.load(f)
        self.d_model = meta["d_model"]
        self.num_shards = meta["shards"][str(layer_idx)]
        self.shard_paths = [self.root / f"layer_{layer_idx}" / f"shard_{i:05d}.safetensors"
                            for i in range(self.num_shards)]

    def __iter__(self) -> Iterator[torch.Tensor]:
        import random
        rng = random.Random(self.seed)
        order = list(range(self.num_shards))
        rng.shuffle(order)
        buf: List[torch.Tensor] = []
        for idx in order:
            shard = load_file(str(self.shard_paths[idx]))
            a = shard["acts"].to(self.dtype)
            perm = torch.randperm(a.shape[0], generator=torch.Generator().manual_seed(self.seed + idx))
            buf.append(a[perm])
            tot = sum(t.shape[0] for t in buf)
            while tot >= self.batch_tokens:
                cat = torch.cat(buf, dim=0)
                yield cat[: self.batch_tokens].clone()
                buf = [cat[self.batch_tokens:]]
                tot = buf[0].shape[0]
        if buf and buf[0].shape[0] > 0:
            yield buf[0]
