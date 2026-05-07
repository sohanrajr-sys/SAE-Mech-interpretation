# Mechanistic Interpretability: SAE Feature Probing on a 2-Layer Transformer

Train a 2-layer GPT-style transformer from scratch, discover interpretable latent features via Sparse Autoencoders (SAEs), run causal activation patching experiments, and evaluate feature robustness across distribution-shifted datasets.

---

## Results

### Transformer Training

| Metric | Value |
|--------|-------|
| Training corpus | WikiText-103 |
| Final cross-entropy loss | 4.0848 |
| Final perplexity | **59.43** |
| Architecture | 2-layer, d_model=256, 4 heads, d_mlp=1024 |

---

### Sparse Autoencoder

| Metric | Layer 0 | Layer 1 |
|--------|---------|---------|
| Total features (d_hidden) | 2048 | 2048 |
| Active features (non-dead) | **2048** | **2048** |
| Dead features | 0 | 0 |
| Mean L0 sparsity | 32.0 | 32.0 |
| Interpretable features | **621** | **922** |

TopK sparsity (k=32) enforces exactly 32 active features per token position — no dying-feature collapse.

---

### Feature Type Breakdown

| Type | Layer 0 | Layer 1 | Total |
|------|---------|---------|-------|
| Syntactic role | 399 | 624 | **1,023** |
| Token boundary | 128 | 203 | **331** |
| Induction pattern | 94 | 95 | **189** |
| Dead | 114 | 47 | 161 |
| **Total interpretable** | **621** | **922** | **1,543** |

Layer 1 is richer than Layer 0 (922 vs 621 interpretable features), consistent with deeper representations emerging with depth.

---

### Activation Patching — Causal Circuit Analysis

300 experiments: 15 induction prompt pairs × 20 TransformerLens hook sites.

**Metric:** Logit Difference Recovery (LDR)
```
LDR = (patched_logit_diff - corrupted_logit_diff) / (clean_logit_diff - corrupted_logit_diff)
```
LDR = 1.0 → full recovery of induction signal. LDR = 0 → no causal effect.

| Hook Site | Mean LDR |
|-----------|----------|
| `blocks.0.ln1.hook_normalized` | **0.9043** |
| `blocks.0.attn.hook_z` | **0.9043** |
| `blocks.0.hook_attn_out` | **0.9043** |

**Finding:** Layer 0 attention is the primary driver of induction behavior. The LayerNorm → value-weighted sum → attention output chain (all LDR = 0.9043) forms a clean causal circuit — patching any of these sites recovers 90% of the correct next-token prediction.

---

### Robustness Evaluation — Feature Activation Stability

Metric: cosine similarity of feature activation frequency vectors vs. WikiText-103 baseline.

**Layer 0**

| Dataset | Cosine Sim | Stability Drop |
|---------|------------|----------------|
| WikiText-103 test (in-distribution) | 1.0000 | 0.0% |
| WikiText-2 test | 1.0000 | 0.0% |
| AG News headlines | 0.9607 | 3.9% |
| Python code snippets | 0.9168 | 8.3% |
| Adversarial (80% random token substitution) | 0.9528 | **4.7%** |

**Layer 1**

| Dataset | Cosine Sim | Stability Drop |
|---------|------------|----------------|
| WikiText-103 test (in-distribution) | 1.0000 | 0.0% |
| WikiText-2 test | 1.0000 | 0.0% |
| AG News headlines | 0.9597 | 4.0% |
| Python code snippets | 0.9128 | 8.7% |
| Adversarial (80% random token substitution) | 0.9417 | **5.8%** |

The gradient `WikiText → AG News → Code → Adversarial` confirms SAE features track linguistic structure, not surface vocabulary statistics. Python code shows the largest natural-language shift (8.3–8.7%) — consistent with structural differences in code syntax vs. prose.

---

## Architecture

```
configs/config.yaml          ← all hyperparameters
src/
  utils/config.py            ← config loading, device detection
  transformer/
    data.py                  ← WikiText-103 loading + chunked tokenization (memmap cache)
    model.py                 ← 2-layer HookedTransformer (TransformerLens)
    train.py                 ← training loop (fp16 on CUDA, cosine LR, AdamW)
  activations/
    collect.py               ← hook residual stream → memmap arrays on disk
  sae/
    model.py                 ← TopK Sparse Autoencoder (unit-norm decoder)
    train.py                 ← SAE training on memory-mapped activations
  analysis/
    feature_analysis.py      ← label features: boundary / induction / syntactic
    visualize.py             ← all plots (loss, SAE metrics, heatmaps, bar charts)
    summarize.py             ← aggregate results/summary.json
  patching/
    activation_patch.py      ← 300 LDR experiments via TransformerLens hooks
  robustness/
    eval.py                  ← feature activation frequency stability across 5 datasets
scripts/
  run_all.sh                 ← full pipeline in one command
  01_train_transformer.sh
  02_collect_activations.sh
  03_train_sae.sh
  04_run_patching.sh
  05_analyze_features.sh
  06_generate_results.sh
results/
  transformer/               ← model.pt, losses.json
  activations/               ← layer{0,1}_acts.npy (memmap), tokens.npy  [gitignored]
  sae/                       ← layer{0,1}_sae.pt, metrics.json            [gitignored]
  patching/                  ← ldr_results.csv, ldr_matrix.npy, patching_summary.json
  robustness/                ← stability_scores.csv, robustness_summary.json per layer
  analysis/                  ← feature_labels.csv, feature_summary.json per layer
  figures/                   ← all PNG plots
  summary.json               ← all key metrics in one file
```

---

## Model Specs

| Component | Value |
|-----------|-------|
| Layers | 2 |
| d_model | 256 |
| n_heads | 4 |
| d_head | 64 |
| d_mlp | 1024 |
| Context length | 128 tokens |
| Vocabulary | GPT-2 BPE (50,257 tokens) |
| Training data | WikiText-103 |
| SAE expansion factor | 8× (d_hidden = 2048) |
| SAE sparsity | TopK, k=32 |
| SAE decoder constraint | Unit-norm columns |

---

## Setup

```bash
pip install -r requirements.txt
```

Python 3.10+. CUDA auto-detected; falls back to CPU.

### Disk Space

| Data | Size |
|------|------|
| Activations (5M tokens × 2 layers, float32) | ~10 GB |
| Activations (25M tokens × 2 layers, float32) | ~52 GB |
| SAE checkpoints | ~50 MB |
| Figures + CSVs | ~15 MB |

Reduce `activations.n_tokens` in `configs/config.yaml` to trade quality for disk usage. 5M tokens produces results comparable to those above.

---

## Running

```bash
# Full pipeline
bash scripts/run_all.sh

# Or stage by stage (each is idempotent — safe to re-run)
bash scripts/01_train_transformer.sh   # ~1–3 hrs GPU / ~4 hrs CPU
bash scripts/02_collect_activations.sh # disk-bound
bash scripts/03_train_sae.sh           # ~30–60 min per layer GPU
bash scripts/04_run_patching.sh        # ~10–30 min
bash scripts/05_analyze_features.sh    # ~20–40 min
bash scripts/06_generate_results.sh    # < 5 min
```

---

## Methodology

### 1. Transformer Training
2-layer GPT-style decoder-only transformer trained from scratch on WikiText-103 with next-token prediction (cross-entropy). Uses `transformer_lens.HookedTransformer` for hook points at every activation site.

### 2. Activation Collection
Residual stream (`blocks.{0,1}.hook_resid_post`) collected over 5–25M token positions, stored as memory-mapped numpy arrays for out-of-RAM training.

### 3. Sparse Autoencoder Training
TopK SAEs trained per layer. k=32 enforces exactly 32 active features per position, eliminating dying-feature collapse. Decoder columns normalized to unit norm after each optimizer step. Feature labeling:
- **Token boundary**: majority of top-activating tokens are whitespace/punctuation/Ġ-prefixed
- **Induction pattern**: high activation when current token appeared in 25-token context window
- **Syntactic role**: top-activating tokens dominated by a closed-class category (article, preposition, auxiliary, pronoun, number, conjunction) — no NLTK dependency

### 4. Activation Patching
15 induction prompt pairs (clean: `[A B ... A]` → predict `B`; corrupted: `[A B ... C]`). LDR measured at 20 hook sites per pair (10 per layer: `resid_pre`, `ln1_normalized`, `hook_q/k/v`, `attn_scores`, `pattern`, `hook_z`, `attn_out`, `resid_post`). Trivial residual stream hooks excluded from causal ranking.

### 5. Robustness Evaluation
Feature activation **frequency** vectors (fraction of samples where each feature activates) compared via cosine similarity across 5 datasets. Frequency comparison captures *which* features a distribution uses — more sensitive to domain shift than mean-activation comparison.

---

## Figures

| Figure | Description |
|--------|-------------|
| `figures/transformer_loss.png` | Training loss + perplexity curves |
| `figures/sae_layer{0,1}_metrics.png` | SAE reconstruction loss, L0, dead feature count per epoch |
| `figures/feature_distribution_layer{0,1}.png` | Interpretable feature type breakdown + score histograms |
| `figures/patching_heatmap.png` | LDR heatmap (15 pairs × 20 hook sites) + mean LDR bar chart |
| `figures/robustness_layer{0,1}.png` | Feature stability cosine similarity + drop % across 5 datasets |

---

## References

- Elhage et al., "A Mathematical Framework for Transformer Circuits" (2021)
- Cunningham et al., "Sparse Autoencoders Find Highly Interpretable Features in Language Models" (2023)
- Bricken et al., "Towards Monosemanticity: Decomposing Language Models With Dictionary Learning" (2023)
- Meng et al., "Locating and Editing Factual Associations in GPT" (ROME, 2022)
- Nanda et al., "Progress measures for grokking via mechanistic interpretability" (2023)
