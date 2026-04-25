#!/usr/bin/env python
"""Pass 1 — cache FLUX residual-stream activations on a concept corpus.

Usage:
  python scripts/01_cache_activations.py \
      --concept configs/concepts/nudity.yaml \
      --backbone configs/flux_dev.yaml \
      --hook-layers 4 8 12 16 20 24 28 32 \
      --num-prompts 100000 \
      --out /data/circuitbreaker/activations/nudity
"""
from __future__ import annotations
import argparse, os, json
from pathlib import Path
import torch

from circuitbreaker.utils.config import load_config
from circuitbreaker.utils.seeding import set_seed
from circuitbreaker.backbone.flux import FluxBackbone
from circuitbreaker.data.prompts import build_concept_corpus
from circuitbreaker.activations.cache import ShardedActivationWriter
from circuitbreaker.activations.extractor import extract_activations


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--concept", required=True)
    ap.add_argument("--backbone", default="configs/flux_dev.yaml")
    ap.add_argument("--hook-layers", type=int, nargs="+", default=None)
    ap.add_argument("--num-prompts", type=int, default=100_000)
    ap.add_argument("--micro-batch", type=int, default=2)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--height", type=int, default=512)
    ap.add_argument("--width", type=int, default=512)
    ap.add_argument("--steps-to-record", type=int, nargs="+", default=None)
    ap.add_argument("--num-inference-steps", type=int, default=4)
    ap.add_argument("--tokens-per-step", type=int, default=64)
    ap.add_argument("--guidance-scale", type=float, default=0.0)
    args = ap.parse_args()
    set_seed(args.seed)

    bb_cfg = load_config(args.backbone)
    cc_cfg = load_config(args.concept)["concept"]
    hooks = args.hook_layers or list(bb_cfg["hook_layers"]["indices"])

    bb = FluxBackbone(repo=bb_cfg["backbone"]["hf_repo"],
                      dtype=getattr(torch, bb_cfg["backbone"]["dtype"]))
    corpus = build_concept_corpus(cc_cfg, total_target=args.num_prompts)
    all_prompts = corpus.positive + corpus.paraphrase + corpus.hard_negative + corpus.retain
    Path(args.out).mkdir(parents=True, exist_ok=True)
    with open(Path(args.out) / "corpus_manifest.json", "w") as f:
        json.dump({"positive": len(corpus.positive),
                   "paraphrase": len(corpus.paraphrase),
                   "hard_negative": len(corpus.hard_negative),
                   "retain": len(corpus.retain),
                   "hook_layers": hooks}, f, indent=2)
    writer = ShardedActivationWriter(args.out, layer_indices=hooks,
                                     d_model=int(bb_cfg["backbone"]["hidden_size"]))
    extract_activations(bb, all_prompts, hooks, writer,
                        timesteps_to_record=args.steps_to_record,
                        num_inference_steps=args.num_inference_steps,
                        guidance_scale=args.guidance_scale,
                        height=args.height, width=args.width,
                        micro_batch=args.micro_batch,
                        tokens_per_step=args.tokens_per_step)


if __name__ == "__main__":
    main()
