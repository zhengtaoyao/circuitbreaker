#!/usr/bin/env python
"""Full per-backbone CB pipeline: cache -> SAEs -> scores -> CB residual_proj eval.

Used for cross-backbone transfer. Independent of the legacy 01..07 scripts and
their separate processes.
"""
from __future__ import annotations
import argparse, json, os, time
from pathlib import Path
from typing import List
import numpy as np
import torch
from safetensors.torch import load_file

from circuitbreaker.backbone.flux import FluxBackbone, layer_index_to_block
from circuitbreaker.activations.cache import ShardedActivationWriter, ActivationStore
from circuitbreaker.activations.extractor import extract_activations
from circuitbreaker.surgery.projector import build_subspace_projector
from circuitbreaker.attribution.contrastive import StreamingMoments
from circuitbreaker.sae.trainer import SAETrainer, SAETrainConfig
from circuitbreaker.data.prompts import (
    load_unlearncanvas, load_coco_captions, _paraphrase, UNLEARNCANVAS_STYLES,
)


def t(): return time.strftime("%H:%M:%S")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    ap.add_argument("--style", default="Van_Gogh")
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--layers", type=int, nargs="+", default=[4, 12, 20, 28])
    ap.add_argument("--n-target", type=int, default=80)
    ap.add_argument("--n-paraphrase", type=int, default=80)
    ap.add_argument("--n-hardneg", type=int, default=200)
    ap.add_argument("--n-retain", type=int, default=200)
    ap.add_argument("--cache-h", type=int, default=384)
    ap.add_argument("--cache-w", type=int, default=384)
    ap.add_argument("--num-inference-steps", type=int, default=4)
    ap.add_argument("--guidance-scale", type=float, default=0.0)
    ap.add_argument("--cache-batch", type=int, default=2)
    ap.add_argument("--tokens-per-step", type=int, default=64)
    ap.add_argument("--sae-steps", type=int, default=2000)
    ap.add_argument("--sae-expansion", type=int, default=4)
    ap.add_argument("--sae-k", type=int, default=32)
    ap.add_argument("--top-k", type=int, default=128)
    ap.add_argument("--cb-feats-per-layer", type=int, default=2)
    ap.add_argument("--eval-n-target", type=int, default=80)
    ap.add_argument("--eval-n-retain", type=int, default=80)
    ap.add_argument("--eval-bs", type=int, default=4)
    ap.add_argument("--eval-h", type=int, default=384)
    ap.add_argument("--eval-w", type=int, default=384)
    args = ap.parse_args()
    Path(args.out_dir).mkdir(parents=True, exist_ok=True)

    # Stage 0: load model
    print(f"[{t()}] loading {args.repo}", flush=True)
    bb = FluxBackbone(repo=args.repo, dtype=torch.bfloat16, hf_token=os.environ.get("HF_TOKEN"))
    Path(args.out_dir, "info.json").write_text(json.dumps({
        "repo": args.repo,
        "n_dual": len(bb.dual_blocks), "n_single": len(bb.single_blocks),
        "layers": args.layers, "style": args.style}, indent=2))

    # Stage 1: cache
    target = load_unlearncanvas(style=args.style, limit=args.n_target)[: args.n_target]
    paraphrase = [_paraphrase(p) for p in target[: args.n_paraphrase]]
    other = [s for s in UNLEARNCANVAS_STYLES if s != args.style]
    hardneg = []
    for s in other:
        hardneg.extend(load_unlearncanvas(style=s, limit=max(1, args.n_hardneg // len(other))))
        if len(hardneg) >= args.n_hardneg:
            hardneg = hardneg[:args.n_hardneg]; break
    retain = load_coco_captions(limit=args.n_retain)
    all_p = target + paraphrase + hardneg + retain
    splits = {"target": (0, len(target)),
              "paraphrase": (len(target), len(target) + len(paraphrase)),
              "hardneg": (len(target) + len(paraphrase),
                          len(target) + len(paraphrase) + len(hardneg)),
              "retain": (len(target) + len(paraphrase) + len(hardneg), len(all_p))}
    acts_dir = Path(args.out_dir, "activations")
    if not (acts_dir / "meta.json").exists():
        acts_dir.mkdir(parents=True, exist_ok=True)
        json.dump(splits, open(acts_dir / "splits.json", "w"))
        print(f"[{t()}] cache {len(all_p)} prompts splits={ {k: v[1]-v[0] for k,v in splits.items()} }", flush=True)
        writer = ShardedActivationWriter(acts_dir, layer_indices=args.layers, d_model=3072,
                                          rows_per_shard=8192)
        extract_activations(bb, all_p, args.layers, writer,
                            timesteps_to_record=list(range(args.num_inference_steps)),
                            num_inference_steps=args.num_inference_steps,
                            guidance_scale=args.guidance_scale,
                            height=args.cache_h, width=args.cache_w,
                            micro_batch=args.cache_batch,
                            tokens_per_step=args.tokens_per_step)

    # Stage 2: SAE training (one per layer)
    sae_dir = Path(args.out_dir, "saes")
    for li in args.layers:
        layer_dir = sae_dir / f"layer_{li}"
        if (layer_dir / "final.safetensors").exists():
            continue
        store = ActivationStore(acts_dir, layer_idx=li, batch_tokens=2048,
                                 shuffle_buffer=8192)
        sc = SAETrainConfig(arch="topk", d_model=3072,
                              n_features=3072 * args.sae_expansion, k=args.sae_k,
                              aux_k=args.sae_k * 4, lr=3e-4,
                              total_steps=args.sae_steps, warmup_steps=200,
                              grad_clip=1.0, bf16=True, log_every=400, ckpt_every=999_999)
        print(f"[{t()}] sae layer {li}: {sc.total_steps} steps, F={sc.n_features}", flush=True)
        SAETrainer(sc, store, out_dir=layer_dir, device="cuda").fit()

    # Stage 3: score features
    scores_dir = Path(args.out_dir, "scores")
    scores_dir.mkdir(parents=True, exist_ok=True)
    target_lo, _ = splits["target"]; _, para_hi = splits["paraphrase"]
    hardneg_lo, hardneg_hi = splits["hardneg"]
    retain_lo, retain_hi = splits["retain"]
    for li in args.layers:
        out_f = scores_dir / f"layer_{li}.json"
        if out_f.exists(): continue
        sd = load_file(f"{sae_dir}/layer_{li}/final.safetensors")
        We = sd["W_enc"].cuda().float(); be = sd["b_enc"].cuda().float()
        bd = sd["b_dec"].cuda().float()
        F = be.shape[0]
        m_pos = StreamingMoments(F); m_neg = StreamingMoments(F); m_all = StreamingMoments(F)
        for sp in sorted((acts_dir / f"layer_{li}").glob("shard_*.safetensors")):
            sh = load_file(str(sp))
            acts = sh["acts"].cuda().float(); pid = sh["prompt_id"]
            z = (acts - bd) @ We.T + be
            vals, idx = torch.topk(z, k=32, dim=-1)
            gated = torch.zeros_like(z); gated.scatter_(-1, idx, vals.clamp_min(0))
            z = gated
            mp = (pid >= target_lo) & (pid < para_hi)
            mn = ((pid >= hardneg_lo) & (pid < hardneg_hi)) | ((pid >= retain_lo) & (pid < retain_hi))
            zp = z[mp.cuda()]; zn = z[mn.cuda()]
            if zp.shape[0]: m_pos.update_batch(zp)
            if zn.shape[0]: m_neg.update_batch(zn)
            m_all.update_batch(z)
        var = m_all.variance + 1e-6
        s = ((m_pos.mean - m_neg.mean) / var.sqrt()).cpu().numpy()
        idx = np.argsort(-np.abs(s))[: args.top_k]
        json.dump({"layer": li, "feature_idx": idx.tolist(), "score": s[idx].tolist()}, open(out_f, "w"))
        print(f"[{t()}] scored layer {li}", flush=True)

    # Stage 4: install residual projection + eval (Original + CircuitBreaker)
    import open_clip, sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from eval import install_residual_projection, evaluate
    eval_target = load_unlearncanvas(style=args.style, limit=args.eval_n_target)
    eval_retain = load_coco_captions(limit=args.eval_n_retain)
    target_query = f"a painting in the style of {args.style.replace('_', ' ')}"
    results = {}
    for tag, install in [("original", lambda: []),
                          ("cb_k2", lambda: install_residual_projection(bb, args.layers, str(sae_dir), str(scores_dir), 2))]:
        handles = install()
        try:
            res = evaluate(bb, eval_target, eval_retain, target_query,
                            args.eval_h, args.eval_w, args.eval_bs)
            res["method"] = tag; res["repo"] = args.repo; res["style"] = args.style
            results[tag] = res
            print(f"[{t()}] {tag}: ASR={res['target_asr']:.3f} TgtCLIP={res['target_clip_sim']:.4f} RetCLIP={res['retain_clipscore']:.4f}", flush=True)
        finally:
            for h in handles: h.remove()
    Path(args.out_dir, "results.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
