# Mechanistic Interpretability: SAE Feature Probing on 2-Layer Transformer

**Date:** 2026-02-01  
**Status:** Approved  

---

## Goal

Build a complete mechanistic interpretability pipeline from scratch:
1. Train a 2-layer GPT-style transformer on WikiText-2
2. Train sparse autoencoders (SAEs) on residual stream activations
3. Discover ~1.3K interpretable latent features
4. Run 300 activation patching experiments to identify induction heads
5. Evaluate feature robustness across 5 distribution-shifted datasets
6. Generate all results, plots, and a detailed README

---

## Project Structure

```
mech-interp/
├── configs/
│   └── config.yaml              # all hyperparams
├── src/
│   ├── transformer/
│   │   ├── model.py             # 2-layer GPT-style transformer
│   │   └── train.py             # pretraining on WikiText-2
│   ├── sae/
│   │   ├── model.py             # sparse autoencoder
│   │   └── train.py             # SAE training on saved activations
│   ├── activations/
│   │   └── collect.py           # hook residual streams, save 25M activations
│   ├── patching/
│   │   └── activation_patch.py  # 300 causal patching experiments
│   ├── robustness/
│   │   └── eval.py              # 5-dataset feature stability evaluation
│   └── analysis/
│       ├── feature_analysis.py  # feature labeling (token boundary, induction, syntax)
│       └── visualize.py         # plots, heatmaps, histograms
├── scripts/
│   ├── 01_train_transformer.sh
│   ├── 02_collect_activations.sh
│   ├── 03_train_sae.sh
│   ├── 04_run_patching.sh
│   ├── 05_run_robustness.sh
│   └── 06_analyze_features.sh
├── results/
│   ├── transformer/             # model checkpoint, loss curves
│   ├── activations/             # memory-mapped activation arrays
│   ├── sae/                     # SAE checkpoints per layer
│   ├── patching/                # patching experiment results, heatmaps
│   ├── robustness/              # stability scores per dataset
│   ├── figures/                 # all generated plots
│   └── summary.json             # all key numeric results
├── requirements.txt
└── README.md
```

---

## Model Specifications

### 2-Layer Transformer
| Param | Value |
|-------|-------|
| d_model | 256 |
| n_heads | 4 |
| n_layers | 2 |
| d_ff | 1024 |
| context_length | 128 |
| vocab_size | GPT-2 BPE (~50K) |
| tokenizer | GPT-2 BPE (HuggingFace) |

Training: WikiText-2, 5 epochs, AdamW, cosine LR schedule, gradient clipping, fp16 if CUDA available.

### Sparse Autoencoder (SAE)
| Param | Value |
|-------|-------|
| d_input | 256 (residual stream dim) |
| d_hidden | 2048 (8× expansion) |
| sparsity | TopK (k=32) or L1 penalty |
| trained on | layers 0 and 1 separately |

Target: ~1.3K active (non-dead) features after training.

---

## Pipeline Stages

### Stage 1 — Transformer Pretraining
- Dataset: WikiText-2 via HuggingFace `datasets`
- Tokenizer: GPT-2 BPE via `transformers`
- Save: `results/transformer/model.pt`, loss curve PNG

### Stage 2 — Activation Collection
- Hook residual stream at layer 0 and layer 1 output via forward hooks
- Process full WikiText-2 train split (128-token windows)
- Target: 25M activation vectors (256-dim each)
- Save as memory-mapped numpy arrays: `results/activations/layer{0,1}_acts.npy`
- Also save token IDs for downstream analysis: `results/activations/tokens.npy`

### Stage 3 — SAE Training
- Load saved activations, train SAE independently per layer
- Loss: reconstruction MSE + TopK sparsity (k=32)
- Track: dead feature count, L0 norm, explained variance
- Save: `results/sae/layer{0,1}_sae.pt`

### Stage 4 — Feature Analysis
- For each of 2048 SAE features: collect max-activating token contexts
- Auto-label each feature with one of three categories:
  - **Token boundary**: high activation at space/punctuation tokens
  - **Induction pattern**: high activation on repeated token pairs
  - **Syntactic role**: correlation with POS tags (via NLTK)
- Filter to ~1.3K interpretable features (activation variance > threshold, dead feature count < 5%)
- Save: `results/analysis/feature_labels.csv`

### Stage 5 — Activation Patching (300 experiments)
- Use TransformerLens to load trained weights and run hook-based patching
- Prompt pairs: clean (with induction signal) vs. corrupted (single token replaced)
- Patch sites: 2 layers × 4 heads × {attn_output, mlp_output} = 20 sites per pair
- 15 prompt pairs × 20 sites = 300 experiments
- Metric: logit difference recovery (LDR) = (patched - corrupted) / (clean - corrupted)
- Output: `results/patching/ldr_matrix.csv`, heatmap PNG
- Identify top-2 heads by mean LDR (expected: induction heads in layer 1)

### Stage 6 — Robustness Evaluation (5 datasets)
| # | Dataset | Type |
|---|---------|------|
| 1 | WikiText-2 test | In-distribution |
| 2 | Tiny Shakespeare | Prose domain shift |
| 3 | CodeParrot Python snippets | Structural shift |
| 4 | AG News headlines | Short-text shift |
| 5 | Token-shuffled WikiText-2 | Adversarial |

- Metric: feature activation stability = mean cosine similarity of feature activation vectors vs. in-distribution baseline (1K samples per dataset)
- Expected: 17–24% drop on adversarial dataset
- Save: `results/robustness/stability_scores.csv`, bar chart PNG

### Stage 7 — Summary & README
- Auto-populate `results/summary.json` with all key numbers post-run
- README includes: how to run, environment setup, results table with actual values, figure references

---

## Key Dependencies
- `torch` — model training
- `transformers` — GPT-2 tokenizer
- `datasets` — WikiText-2, AG News, CodeParrot
- `transformer_lens` — activation patching experiments
- `numpy` — memory-mapped activation storage
- `nltk` — POS tagging for syntactic feature labeling
- `matplotlib`, `seaborn` — visualization
- `pyyaml` — config loading
- `tqdm` — progress bars

---

## Environment
- CUDA auto-detected, falls back to CPU
- fp16 training on CUDA, fp32 on CPU
- All paths relative to project root, configurable via `config.yaml`

---

## Success Criteria
- Transformer trains to reasonable perplexity on WikiText-2 (<50)
- SAE achieves >80% explained variance on residual stream
- ~1.3K interpretable features identified (within ±10%)
- 2 attention heads identified with LDR > 0.5 (strong causal influence on induction)
- Feature stability drop of 17–24% on adversarial dataset
- All figures generated, README populated with actual result values
