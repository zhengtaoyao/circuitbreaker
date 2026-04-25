#!/usr/bin/env python
"""Pass 2 — train one SAE per hook layer on cached activations.

Usage:
  python scripts/02_train_saes.py \
      --activations /data/circuitbreaker/activations/nudity \
      --sae-config configs/sae.yaml \
      --layers 4 8 12 16 20 24 28 32 \
      --out /data/circuitbreaker/saes/nudity
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
import torch

from circuitbreaker.utils.config import load_config
from circuitbreaker.activations.cache import ActivationStore
from circuitbreaker.sae.trainer import SAETrainer, SAETrainConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--activations", required=True)
    ap.add_argument("--sae-config", default="configs/sae.yaml")
    ap.add_argument("--layers", type=int, nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--total-steps", type=int, default=None)
    ap.add_argument("--arch", choices=["topk", "batchtopk", "jumprelu"], default=None)
    ap.add_argument("--expansion", type=int, default=None)
    ap.add_argument("--k", type=int, default=None)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    cfg = load_config(args.sae_config)["sae"]
    train_cfg = load_config(args.sae_config)["train"]
    if args.arch: cfg["arch"] = args.arch
    if args.expansion: cfg["expansion"] = args.expansion
    if args.k: cfg["k"] = args.k
    if args.total_steps: train_cfg["total_steps"] = args.total_steps

    Path(args.out).mkdir(parents=True, exist_ok=True)
    for li in args.layers:
        store = ActivationStore(args.activations, layer_idx=li,
                                 batch_tokens=int(train_cfg["batch_size"]),
                                 shuffle_buffer=int(train_cfg["shuffle_buffer"]))
        d_model = store.d_model
        sc = SAETrainConfig(
            arch=cfg["arch"], d_model=d_model,
            n_features=int(d_model * int(cfg["expansion"])), k=int(cfg["k"]),
            jumprelu_threshold_init=float(cfg["jumprelu_threshold_init"]),
            l1_coef=float(cfg["l1_coef"]), l0_coef=float(cfg["l0_coef"]),
            aux_k=int(cfg["aux_k"]), aux_k_coef=float(eval(str(cfg["aux_k_coef"]))) if isinstance(cfg["aux_k_coef"], str) else float(cfg["aux_k_coef"]),
            lr=float(train_cfg["lr"]), weight_decay=float(train_cfg["weight_decay"]),
            warmup_steps=int(train_cfg["warmup_steps"]),
            total_steps=int(train_cfg["total_steps"]),
            grad_clip=float(train_cfg["grad_clip"]),
            bf16=bool(train_cfg["bf16"]),
            log_every=int(train_cfg["log_every"]), ckpt_every=int(train_cfg["ckpt_every"]),
        )
        trainer = SAETrainer(sc, store, out_dir=Path(args.out) / f"layer_{li}", device=args.device)
        trainer.fit()


if __name__ == "__main__":
    main()
