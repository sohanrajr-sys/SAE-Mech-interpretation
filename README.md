# Mechanistic Interpretability: SAE Feature Probing on a 2-Layer Transformer

Train a 2-layer GPT-style transformer from scratch, discover interpretable latent features via Sparse Autoencoders, run causal activation patching experiments, and evaluate feature robustness across distribution-shifted datasets.

---

## Results

> Populated after running the pipeline. See `results/summary.json` for full numeric output.

| Metric | Value |
|--------|-------|
| Transformer perplexity (WikiText-103) | — |
| Total SAE features (per layer) | 2048 (8× expansion) |
| Interpretable features discovered | ~1.3K (target) |
| Activation patching experiments | 300 (15 pairs × 20 sites) |
| Top induction head(s) by LDR | — |
| Adversarial feature stability drop | ~17–24% (target) |

### Feature Type Breakdown (example)

| Type | Layer 0 | Layer 1 |
|------|---------|---------|
| Token boundary | — | — |
| Induction pattern | — | — |
| Syntactic role | — | — |
| Dead | — | — |

### Robustness Evaluation

| Dataset | Cosine Sim | Drop (%) |
|---------|------------|----------|
| WikiText-103 test (in-dist) | 1.000 | 0.0 |
| WikiText-2 test | — | — |
| AG News headlines | — | — |
| Python code snippets | — | — |
| Adversarial (token-shuffled) | — | ~17–24 |

---

## Architecture

```
configs/config.yaml          ← all hyperparameters
src/
  utils/config.py            ← config loading, device detection
  transformer/
    data.py                  ← WikiText-103 loading + tokenization
    model.py                 ← 2-layer HookedTransformer (TransformerLens)
    train.py                 ← training loop (fp16, cosine LR, AdamW)
  activations/
    collect.py               ← hook residual stream → memmap arrays on disk
  sae/
    model.py                 ← TopK Sparse Autoencoder
    train.py                 ← SAE training on saved activations
  analysis/
    feature_analysis.py      ← label features: boundary / induction / syntactic
    visualize.py             ← all plots (loss, SAE metrics, heatmaps, bars)
    summarize.py             ← aggregate results/summary.json
  patching/
    activation_patch.py      ← 300 LDR experiments via TransformerLens hooks
  robustness/
    eval.py                  ← feature stability across 5 datasets
scripts/
  run_all.sh                 ← full pipeline in one command
  01_train_transformer.sh    ← stage 1
  02_collect_activations.sh  ← stage 2
  03_train_sae.sh            ← stage 3
  04_run_patching.sh         ← stage 4
  05_analyze_features.sh     ← stage 5
  06_generate_results.sh     ← stage 6
results/
  transformer/               ← model.pt, losses.json
  activations/               ← layer{0,1}_acts.npy (memmap), tokens.npy
  sae/                       ← layer{0,1}_sae.pt, metrics.json
  patching/                  ← ldr_results.csv, patching_summary.json
  robustness/                ← stability_scores.csv per layer
  analysis/                  ← feature_labels.csv per layer
  figures/                   ← all PNG plots
  summary.json               ← aggregated key metrics
```

---

## Model Specs

| Component | Config |
|-----------|--------|
| Layers | 2 |
| d_model | 256 |
| n_heads | 4 |
| d_head | 64 |
| d_mlp | 1024 |
| context length | 128 tokens |
| Vocabulary | GPT-2 BPE (50,257 tokens) |
| Training data | WikiText-103 |
| SAE expansion | 8× (d_hidden = 2048) |
| SAE sparsity | TopK, k=32 |

---

## Setup

### Requirements

```bash
pip install -r requirements.txt
```

Python 3.10+. CUDA recommended (code auto-detects GPU; falls back to CPU).

### Disk Space

| Stage | Output Size |
|-------|-------------|
| Activations (25M tokens × 2 layers) | ~52 GB (float32) |
| SAE checkpoints | ~50 MB |
| Figures | ~10 MB |

To reduce disk usage, lower `activations.n_tokens` in `configs/config.yaml`.
A value of `5000000` (5M) gives solid results with ~10 GB storage.

---

## Running

### Full pipeline (recommended)

```bash
bash scripts/run_all.sh
```

### Individual stages

```bash
# Stage 1: Train transformer (~1–3 hrs on GPU)
bash scripts/01_train_transformer.sh

# Stage 2: Collect activations (~2–4 hrs, disk-bound)
bash scripts/02_collect_activations.sh

# Stage 3: Train SAE (~30–60 min per layer)
bash scripts/03_train_sae.sh

# Stage 4: Activation patching (~10–30 min)
bash scripts/04_run_patching.sh

# Stage 5: Feature analysis + robustness (~20–40 min)
bash scripts/05_analyze_features.sh

# Stage 6: Plots + summary (< 5 min)
bash scripts/06_generate_results.sh
```

Each stage is **idempotent** — re-run any script independently if a stage fails mid-run.

### Config overrides

Edit `configs/config.yaml` to change any hyperparameter. Key knobs:

```yaml
activations:
  n_tokens: 5000000    # reduce from 25M for faster runs / less disk
training:
  num_epochs: 3        # reduce for faster transformer training
sae:
  num_epochs: 5        # reduce for faster SAE training
```

---

## Methodology

### 1. Transformer Training

A 2-layer GPT-style decoder-only transformer is trained from scratch on WikiText-103
using next-token prediction (cross-entropy loss). Uses `transformer_lens.HookedTransformer`
which provides hook points at every activation for free.

### 2. Activation Collection

Residual stream activations (`blocks.{0,1}.hook_resid_post`) are collected for 25M
token positions and stored as memory-mapped numpy arrays, enabling training on datasets
larger than RAM.

### 3. Sparse Autoencoder Training

TopK SAEs are trained independently per layer. TopK sparsity (k=32) enforces exactly
32 active features per token position, avoiding the dying-feature collapse seen with
L1 penalties. Decoder columns are kept unit-norm throughout training.

Feature interpretability is assigned by:
- **Token boundary**: ≥15% of top-activating tokens are whitespace/punctuation
- **Induction pattern**: high activation correlates with repeated token bigrams
- **Syntactic role**: top-activating tokens share a dominant POS tag (NLTK)

### 4. Activation Patching

For each of 15 induction prompt pairs (clean vs. single-token-corrupted), the
Logit Difference Recovery (LDR) is measured when patching each of 20 hook sites:

```
LDR = (patched_ld - corrupted_ld) / (clean_ld - corrupted_ld)
```

LDR ≈ 1 → hook site fully recovers the induction signal.
LDR ≈ 0 → hook site has no causal effect.

### 5. Robustness Evaluation

SAE feature activation vectors are computed on 5 datasets and compared to the
in-distribution baseline (WikiText-103 test) via cosine similarity. The adversarial
dataset (token-shuffled WikiText) is designed to disrupt syntactic structure while
preserving vocabulary, isolating the contribution of sequence order to feature stability.

---

## Figures

| Figure | Description |
|--------|-------------|
| `figures/transformer_loss.png` | Training loss and perplexity curves |
| `figures/sae_layer{0,1}_metrics.png` | SAE loss, L0, dead features per epoch |
| `figures/feature_distribution_layer{0,1}.png` | Feature type counts and score distributions |
| `figures/patching_heatmap.png` | LDR heatmap (pairs × hook sites) + mean LDR bar chart |
| `figures/robustness_layer{0,1}.png` | Feature stability by dataset |

---

## References

- Elhage et al., "A Mathematical Framework for Transformer Circuits" (2021)
- Cunningham et al., "Sparse Autoencoders Find Highly Interpretable Features in Language Models" (2023)
- Meng et al., "Locating and Editing Factual Associations in GPT" (ROME, 2022)
- Bricken et al., "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning" (2023)
- Nanda et al., "Progress measures for grokking via mechanistic interpretability" (2023)
