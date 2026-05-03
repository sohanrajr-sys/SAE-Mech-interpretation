import os
import json
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", palette="muted")


def _ensure(path: str):
    os.makedirs(os.path.dirname(path), exist_ok=True)


# ---------------------------------------------------------------------------
# Loss curves
# ---------------------------------------------------------------------------

def plot_transformer_loss(cfg: dict):
    loss_path = os.path.join(cfg["training"]["checkpoint_dir"], "losses.json")
    if not os.path.exists(loss_path):
        print("  No loss file found — skipping transformer loss plot")
        return

    with open(loss_path) as f:
        losses = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(losses, alpha=0.4, linewidth=0.6, color="steelblue")
    # Smoothed
    window = max(1, len(losses) // 200)
    smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
    axes[0].plot(smoothed, linewidth=1.5, color="steelblue", label="smoothed")
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Cross-entropy loss")
    axes[0].set_title("Transformer Training Loss")
    axes[0].legend()

    axes[1].plot(np.exp(losses), alpha=0.3, linewidth=0.6, color="darkorange")
    ppl_smooth = np.exp(smoothed)
    axes[1].plot(ppl_smooth, linewidth=1.5, color="darkorange", label="smoothed")
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Perplexity")
    axes[1].set_title("Transformer Perplexity")
    axes[1].legend()

    out = os.path.join(cfg["results"]["figures_dir"], "transformer_loss.png")
    _ensure(out)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# SAE training metrics
# ---------------------------------------------------------------------------

def plot_sae_metrics(cfg: dict, layer: int):
    metrics_path = os.path.join(cfg["sae"]["save_dir"], f"layer{layer}_metrics.json")
    if not os.path.exists(metrics_path):
        print(f"  No SAE metrics for layer {layer} — skipping")
        return

    with open(metrics_path) as f:
        m = json.load(f)

    epochs = list(range(1, len(m["losses"]) + 1))

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(f"SAE Training — Layer {layer}", fontsize=13)

    axes[0].plot(epochs, m["losses"], marker="o", color="steelblue")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Reconstruction MSE")
    axes[0].set_title("Reconstruction Loss")

    axes[1].plot(epochs, m["l0_norms"], marker="o", color="darkorange")
    axes[1].axhline(cfg["sae"]["k"], linestyle="--", color="gray", label=f"k={cfg['sae']['k']}")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Mean L0")
    axes[1].set_title("Feature Sparsity (L0 norm)")
    axes[1].legend()

    axes[2].plot(epochs, m["dead_feature_counts"], marker="o", color="crimson")
    axes[2].set_xlabel("Epoch")
    axes[2].set_ylabel("Dead feature count")
    axes[2].set_title("Dead Features")

    out = os.path.join(cfg["results"]["figures_dir"], f"sae_layer{layer}_metrics.png")
    _ensure(out)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Feature label distribution
# ---------------------------------------------------------------------------

def plot_feature_distribution(cfg: dict, layer: int):
    csv_path = os.path.join(cfg["analysis"]["save_dir"], f"layer{layer}_feature_labels.csv")
    if not os.path.exists(csv_path):
        print(f"  No feature labels for layer {layer} — skipping")
        return

    labels = []
    scores = []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            if row["interpretable"] == "True":
                labels.append(row["label"])
                scores.append(float(row["score"]))

    label_counts = {}
    for l in labels:
        label_counts[l] = label_counts.get(l, 0) + 1

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    fig.suptitle(f"SAE Feature Analysis — Layer {layer}", fontsize=13)

    ax = axes[0]
    cats = list(label_counts.keys())
    counts = [label_counts[c] for c in cats]
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    ax.bar(cats, counts, color=colors[: len(cats)])
    ax.set_xlabel("Feature Type")
    ax.set_ylabel("Count")
    ax.set_title(f"Interpretable Feature Distribution (n={sum(counts)})")
    for i, (c, v) in enumerate(zip(cats, counts)):
        ax.text(i, v + 0.5, str(v), ha="center", fontsize=10)

    axes[1].hist(scores, bins=30, color="steelblue", edgecolor="white", alpha=0.8)
    axes[1].set_xlabel("Interpretability Score")
    axes[1].set_ylabel("Count")
    axes[1].set_title("Score Distribution (interpretable features)")

    out = os.path.join(cfg["results"]["figures_dir"], f"feature_distribution_layer{layer}.png")
    _ensure(out)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Activation patching heatmap
# ---------------------------------------------------------------------------

def plot_patching_heatmap(cfg: dict):
    save_dir = cfg["patching"]["save_dir"]
    matrix_path = os.path.join(save_dir, "ldr_matrix.npy")
    hooks_path = os.path.join(save_dir, "hook_order.npy")
    summary_path = os.path.join(save_dir, "patching_summary.json")

    if not os.path.exists(matrix_path):
        print("  No patching matrix found — skipping heatmap")
        return

    ldr_matrix = np.load(matrix_path)
    hook_order = list(np.load(hooks_path, allow_pickle=True))

    with open(summary_path) as f:
        summary = json.load(f)

    fig, axes = plt.subplots(1, 2, figsize=(18, 6))
    fig.suptitle("Activation Patching — Logit Difference Recovery", fontsize=13)

    # Heatmap: rows = prompt pairs, cols = hook sites
    short_labels = [h.replace("blocks.", "L").replace(".hook_", "\n") for h in hook_order]
    ax = axes[0]
    im = ax.imshow(ldr_matrix, aspect="auto", cmap="RdYlGn", vmin=-0.5, vmax=1.5)
    ax.set_xticks(range(len(hook_order)))
    ax.set_xticklabels(short_labels, rotation=90, fontsize=7)
    ax.set_yticks(range(ldr_matrix.shape[0]))
    ax.set_yticklabels([f"Pair {i}" for i in range(ldr_matrix.shape[0])], fontsize=8)
    ax.set_title("LDR per (Pair, Hook Site)")
    plt.colorbar(im, ax=ax, label="LDR")

    # Bar chart: mean LDR per hook site
    mean_ldr = ldr_matrix.mean(axis=0)
    sorted_idx = np.argsort(mean_ldr)[::-1]

    ax2 = axes[1]
    colors_bar = ["#2ecc71" if mean_ldr[i] > 0.5 else "#3498db" for i in sorted_idx]
    ax2.barh(
        [short_labels[i] for i in sorted_idx],
        [mean_ldr[i] for i in sorted_idx],
        color=colors_bar,
    )
    ax2.axvline(0.5, linestyle="--", color="gray", label="LDR=0.5 threshold")
    ax2.set_xlabel("Mean LDR")
    ax2.set_title("Mean Logit Difference Recovery by Hook Site")
    ax2.legend()

    out = os.path.join(cfg["results"]["figures_dir"], "patching_heatmap.png")
    _ensure(out)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Robustness bar chart
# ---------------------------------------------------------------------------

def plot_robustness(cfg: dict, layer: int):
    rob_path = os.path.join(cfg["robustness"]["save_dir"], f"layer{layer}_robustness_summary.json")
    if not os.path.exists(rob_path):
        print(f"  No robustness results for layer {layer} — skipping")
        return

    with open(rob_path) as f:
        summary = json.load(f)

    scores = summary["stability_scores"]
    datasets = list(scores.keys())
    sims = [scores[d]["cosine_similarity"] for d in datasets]
    drops = [scores[d]["drop_pct"] for d in datasets]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(f"Feature Activation Stability — Layer {layer}", fontsize=13)

    palette = ["#2ecc71" if d != "adversarial_shuffled" else "#e74c3c" for d in datasets]

    ax = axes[0]
    bars = ax.bar(datasets, sims, color=palette)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Cosine Similarity vs. In-Distribution")
    ax.set_title("Feature Activation Stability (cosine sim)")
    ax.set_xticklabels(datasets, rotation=20, ha="right")
    for bar, v in zip(bars, sims):
        ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01, f"{v:.3f}", ha="center", fontsize=9)

    ax2 = axes[1]
    bars2 = ax2.bar(datasets, drops, color=palette)
    ax2.set_ylabel("Drop from In-Distribution (%)")
    ax2.set_title("Stability Drop (%)")
    ax2.set_xticklabels(datasets, rotation=20, ha="right")
    for bar, v in zip(bars2, drops):
        ax2.text(bar.get_x() + bar.get_width() / 2, v + 0.2, f"{v:.1f}%", ha="center", fontsize=9)

    out = os.path.join(cfg["results"]["figures_dir"], f"robustness_layer{layer}.png")
    _ensure(out)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved {out}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def generate_all_plots(cfg: dict):
    figs_dir = cfg["results"]["figures_dir"]
    os.makedirs(figs_dir, exist_ok=True)
    print("Generating plots...")
    plot_transformer_loss(cfg)
    for layer in cfg["activations"]["layers"]:
        plot_sae_metrics(cfg, layer)
        plot_feature_distribution(cfg, layer)
        plot_robustness(cfg, layer)
    plot_patching_heatmap(cfg)
    print("All plots saved.")


if __name__ == "__main__":
    from src.utils.config import load_config
    cfg = load_config()
    generate_all_plots(cfg)
