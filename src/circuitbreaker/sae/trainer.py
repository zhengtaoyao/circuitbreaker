"""Per-layer SAE trainer. Reads from ActivationStore and writes safetensors."""
from __future__ import annotations
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Optional
import json, time
import torch
from torch import nn
from torch.optim import AdamW
from safetensors.torch import save_file

from .topk import TopKSAE, BatchTopKSAE
from .jumprelu import JumpReLUSAE
from ..activations.cache import ActivationStore


@dataclass
class SAETrainConfig:
    arch: str = "topk"            # topk | batchtopk | jumprelu
    d_model: int = 3072
    n_features: int = 49152
    k: int = 64
    jumprelu_threshold_init: float = 0.02
    l1_coef: float = 1.0e-3
    l0_coef: float = 0.0
    aux_k: int = 256
    aux_k_coef: float = 1.0 / 32
    lr: float = 3.0e-4
    weight_decay: float = 0.0
    warmup_steps: int = 500
    total_steps: int = 50_000
    grad_clip: float = 1.0
    bf16: bool = True
    log_every: int = 50
    ckpt_every: int = 5000


def build_sae(cfg: SAETrainConfig) -> nn.Module:
    if cfg.arch == "topk":
        return TopKSAE(cfg.d_model, cfg.n_features, k=cfg.k, aux_k=cfg.aux_k)
    if cfg.arch == "batchtopk":
        return BatchTopKSAE(cfg.d_model, cfg.n_features, k=cfg.k, aux_k=cfg.aux_k)
    if cfg.arch == "jumprelu":
        return JumpReLUSAE(cfg.d_model, cfg.n_features,
                           threshold_init=cfg.jumprelu_threshold_init)
    raise ValueError(cfg.arch)


def lr_lambda(step: int, cfg: SAETrainConfig) -> float:
    if step < cfg.warmup_steps:
        return step / max(1, cfg.warmup_steps)
    p = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
    return max(0.1, 1.0 - p)


class SAETrainer:
    def __init__(self, cfg: SAETrainConfig, store: ActivationStore,
                 out_dir: str | Path, device: str = "cuda"):
        self.cfg = cfg
        self.store = store
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.device = device
        self.model = build_sae(cfg).to(device, dtype=torch.float32)
        self.opt = AdamW(self.model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
        self.dtype = torch.bfloat16 if cfg.bf16 else torch.float32

    def fit(self) -> None:
        cfg = self.cfg
        step = 0
        t0 = time.time()
        loss_ema = None
        while step < cfg.total_steps:
            for batch in self.store:
                if step >= cfg.total_steps:
                    break
                h = batch.to(self.device, dtype=torch.float32)
                with torch.amp.autocast("cuda", dtype=self.dtype, enabled=cfg.bf16):
                    h_hat, z, info = self.model(h)
                    rec = ((h_hat - h) ** 2).mean()
                    l1 = z.abs().mean()
                    loss = rec + cfg.l1_coef * l1
                    if cfg.l0_coef and "gate" in info:
                        loss = loss + cfg.l0_coef * info["gate"].mean()
                    if "aux_recon" in info:
                        loss = loss + cfg.aux_k_coef * ((info["aux_recon"] - info["residual_target"]) ** 2).mean()
                self.opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), cfg.grad_clip)
                # adjust lr
                for pg in self.opt.param_groups:
                    pg["lr"] = cfg.lr * lr_lambda(step, cfg)
                self.opt.step()
                self.model.normalize_decoder()
                # log
                with torch.no_grad():
                    le = loss.item()
                    loss_ema = le if loss_ema is None else 0.98 * loss_ema + 0.02 * le
                if step % cfg.log_every == 0:
                    elapsed = time.time() - t0
                    print(f"[sae] step={step} rec={rec.item():.4f} l1={l1.item():.4f} loss_ema={loss_ema:.4f} dt={elapsed:.1f}s")
                if step > 0 and step % cfg.ckpt_every == 0:
                    self.save(self.out_dir / f"ckpt_{step:07d}.safetensors")
                step += 1
        self.save(self.out_dir / "final.safetensors")

    def save(self, path: Path) -> None:
        sd = {k: v.detach().to(torch.float32).cpu() for k, v in self.model.state_dict().items()}
        save_file(sd, str(path))
        with open(path.with_suffix(".json"), "w") as f:
            json.dump({"config": asdict(self.cfg)}, f, indent=2)
