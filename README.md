# CircuitBreaker

> **Destroying Sparse Causal Circuits for Robust Concept Erasure in Rectified-Flow Text-to-Image Transformers.**

Inference-time, training-free concept erasure for FLUX-architecture multi-modal diffusion transformers (MMDiTs). On Van Gogh erasure with `shuttleai/shuttle-3-diffusion`, CircuitBreaker reaches **ASR = 0.000** using only **8 SAE features** (2 per layer at 4 hooked layers) while losing only 1.1 of 32.6 retain CLIPScore points — a 32× feature parsimony at the same erasure target relative to per-feature ablation. The full paper is in [`paper/paper.tex`](paper/paper.tex); aggregated numbers are in [`paper/results.txt`](paper/results.txt).

## Method at a glance

The model has six stages, only Stage 5 runs at inference:

1. **Cache.** Run the frozen MMDiT over a mixed prompt set (target / paraphrase / hard-negative / retain) and dump the post-block residuals at the hooked layer set $\mathcal{L}=\{4,12,20,28\}$ to sharded `safetensors`.
2. **SAE.** For each $\ell\in\mathcal{L}$, train a TopK / BatchTopK / JumpReLU sparse autoencoder of width $4d=12{,}288$ with AuxK dead-feature revival.
3. **Score.** Compute the contrastive z-score
   $s^\ell_j = (\mathbb{E}_{D^+}[z_j] - \mathbb{E}_{D^-}[z_j]) / \sqrt{\mathrm{Var}[z_j] + \epsilon}$
   via streaming Welford moments, optionally reweighted by integrated gradient. Rank features per layer.
4. **Circuit.** Greedy minimal-sufficient selection from the top-ranked features (top-$k$ contrastive ranking is sufficient in our regime; greedy with sufficiency oracle is provided).
5. **Project.** For each $\ell$, build the regularized projector
   $P^\ell_C = D^\ell_C ((D^\ell_C)^{\top} D^\ell_C + \eta I)^{-1} (D^\ell_C)^{\top}$
   and install a residual-stream forward hook
   $\tilde h^\ell = h^\ell - \alpha (h^\ell - b^\ell_{\mathrm{dec}}) P^\ell_C$.
6. *(Optional)* **Bake** the projector into the in-projection weights for static deployment.

The mechanistic distinction from per-feature ReLU ablation is that the projector closes the negative half-space of every feature direction, not only the active half-space. See `paper/paper.tex` §3 for the full derivation.

## Repository layout

```
circuitbreaker-public/
├── paper/                                # publication artifacts
│   ├── paper.tex                         # ICML/NeurIPS-style long form
│   ├── results.txt                       # full numeric dump
│   └── figures/                          # qualitative grids
├── src/circuitbreaker/
│   ├── backbone/flux.py                  # FLUX MMDiT wrapper + hook-index utility
│   ├── activations/                      # ShardedActivationWriter / ActivationStore / extract_activations
│   ├── sae/                              # TopK / BatchTopK / JumpReLU SAE + AuxK trainer
│   ├── attribution/contrastive.py        # streaming Welford + contrastive z-score
│   ├── attribution/integrated_grad.py    # IG correction
│   ├── circuit/                          # patching + greedy minimal-sufficient circuit
│   ├── surgery/projector.py              # P = D(DᵀD + ηI)⁻¹Dᵀ
│   ├── data/prompts.py                   # UnlearnCanvas, COCO captions, paraphrase generator
│   └── utils/                            # config / seeding / distributed helpers
├── scripts/
│   ├── run_pipeline.py                   # end-to-end: cache → SAE → score → install → eval
│   ├── eval.py                           # standalone hook installation + CLIP eval
│   ├── 01_cache_activations.py           # Stage 1 (standalone)
│   ├── 02_train_saes.py                  # Stage 2 (standalone)
│   └── 03_score_features.py              # Stage 3 (standalone)
├── configs/
│   ├── flux_dev.yaml                     # backbone settings
│   ├── sae.yaml                          # SAE hyperparameters
│   ├── train_default.yaml                # training defaults
│   └── concepts/van_gogh.yaml            # concept config example
├── tests/
│   ├── test_sae.py                       # TopK / BatchTopK / JumpReLU shapes + grads
│   ├── test_attribution.py               # contrastive score + StreamingMoments
│   └── test_projector.py                 # idempotence + null-space removal
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Installation

```bash
git clone git@github.com:zhengtaoyao/circuitbreaker.git
cd circuitbreaker
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

GPU prerequisites: a single 80 GB GPU is enough for caching, SAE training, and inference at $384{\times}384$ on `shuttleai/shuttle-3-diffusion`. FLUX.1-dev / SD3.5 require a Hugging Face token; export it as `HF_TOKEN` before running. `shuttleai/shuttle-3-diffusion` and `shuttleai/shuttle-jaguar` are open and need no token.

## Quick start (Van Gogh erasure on `shuttle-3-diffusion`)

End-to-end pipeline in one command:

```bash
python scripts/run_pipeline.py \
  --repo shuttleai/shuttle-3-diffusion \
  --style Van_Gogh \
  --out-dir runs/vangogh_demo \
  --layers 4 12 20 28 \
  --n-target 80 --n-paraphrase 80 --n-hardneg 200 --n-retain 200 \
  --sae-steps 2000 --sae-expansion 4 --sae-k 32 \
  --cb-feats-per-layer 2 \
  --eval-n-target 80 --eval-n-retain 80 --eval-bs 4
```

Stage-by-stage (if you want intermediate artefacts):

```bash
# 1. Cache residuals
python scripts/01_cache_activations.py --repo shuttleai/shuttle-3-diffusion --concept van_gogh --out-dir runs/vangogh_demo

# 2. Train SAEs
python scripts/02_train_saes.py --acts-dir runs/vangogh_demo/activations --out-dir runs/vangogh_demo/saes

# 3. Score features
python scripts/03_score_features.py --acts-dir runs/vangogh_demo/activations --saes-dir runs/vangogh_demo/saes --out-dir runs/vangogh_demo/scores

# 4. Install + evaluate
python scripts/eval.py \
  --target-spec unlearncanvas:style:Van_Gogh \
  --retain-spec coco --detector-query "a painting in the style of Van Gogh" \
  --concept-name van_gogh --out-dir runs/vangogh_demo \
  --saes-dir runs/vangogh_demo/saes \
  --methods original cb_k2
```

## Tests

```bash
pytest tests/ -q
```

The unit tests cover (i) TopK / BatchTopK / JumpReLU SAE shapes and gradients, (ii) the contrastive z-score and streaming Welford moments, and (iii) the regularized projector idempotence and null-space removal — none of them require GPU or model downloads.

## Reproducing the paper numbers

The paper reports six experiments. The single-concept end-to-end recipe above reproduces the Van Gogh row of Table 1 (≈3.5 hours on a single A100-80GB). To reproduce the multi-concept transfer, multi-seed, ripple-effect, multi-backbone, certificate, and adversarial-attack tables, see the workflow described in `paper/paper.tex` §5; that release is hosted in a separate evaluation-harness repository.

## Citation

```bibtex
@article{circuitbreaker2026,
  title   = {CircuitBreaker: Destroying Sparse Causal Circuits for Robust Concept Erasure in Rectified-Flow Text-to-Image Transformers},
  author  = {Anonymous},
  journal = {arXiv preprint},
  year    = {2026}
}
```

## License

Apache-2.0. See `LICENSE`.
