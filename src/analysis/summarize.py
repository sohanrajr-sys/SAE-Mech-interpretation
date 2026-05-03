"""Aggregate all results into results/summary.json."""

import os
import json
from src.utils.config import load_config


def build_summary(cfg: dict) -> dict:
    summary = {}

    # --- Transformer training ---
    loss_path = os.path.join(cfg["training"]["checkpoint_dir"], "losses.json")
    if os.path.exists(loss_path):
        import numpy as np
        with open(loss_path) as f:
            losses = json.load(f)
        import math
        summary["transformer"] = {
            "final_loss": round(losses[-1], 4),
            "final_perplexity": round(math.exp(losses[-1]), 2),
            "min_loss": round(min(losses), 4),
            "training_steps": len(losses),
        }

    # --- SAE training ---
    summary["sae"] = {}
    for layer in cfg["activations"]["layers"]:
        metrics_path = os.path.join(cfg["sae"]["save_dir"], f"layer{layer}_metrics.json")
        if os.path.exists(metrics_path):
            with open(metrics_path) as f:
                m = json.load(f)
            summary["sae"][f"layer{layer}"] = {
                "final_loss": round(m["losses"][-1], 6),
                "final_l0": round(m["l0_norms"][-1], 2),
                "final_dead_features": m["final_dead_features"],
                "active_features": m["final_active_features"],
                "n_training_tokens": m["n_training_tokens"],
            }

    # --- Feature analysis ---
    summary["feature_analysis"] = {}
    total_interpretable = 0
    for layer in cfg["activations"]["layers"]:
        feat_path = os.path.join(cfg["analysis"]["save_dir"], f"layer{layer}_feature_summary.json")
        if os.path.exists(feat_path):
            with open(feat_path) as f:
                fs = json.load(f)
            summary["feature_analysis"][f"layer{layer}"] = fs
            total_interpretable += fs.get("interpretable_features", 0)
    summary["feature_analysis"]["total_interpretable"] = total_interpretable

    # --- Activation patching ---
    patch_path = os.path.join(cfg["patching"]["save_dir"], "patching_summary.json")
    if os.path.exists(patch_path):
        with open(patch_path) as f:
            ps = json.load(f)
        summary["activation_patching"] = {
            "n_experiments": ps["n_experiments"],
            "n_pairs": ps["n_pairs"],
            "n_hook_sites": ps["n_hook_sites"],
            "top_causal_sites": ps["top_causal_sites"][:3],
        }

    # --- Robustness ---
    summary["robustness"] = {}
    for layer in cfg["activations"]["layers"]:
        rob_path = os.path.join(cfg["robustness"]["save_dir"], f"layer{layer}_robustness_summary.json")
        if os.path.exists(rob_path):
            with open(rob_path) as f:
                rs = json.load(f)
            scores = rs["stability_scores"]
            adversarial_drop = scores.get("adversarial_shuffled", {}).get("drop_pct", None)
            summary["robustness"][f"layer{layer}"] = {
                "scores": scores,
                "adversarial_drop_pct": adversarial_drop,
            }

    out_path = cfg["results"]["summary_path"]
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"Summary written to {out_path}")
    _print_summary(summary)
    return summary


def _print_summary(summary: dict):
    print("\n" + "=" * 60)
    print("  RESULTS SUMMARY")
    print("=" * 60)

    if "transformer" in summary:
        t = summary["transformer"]
        print(f"\nTransformer:")
        print(f"  Final perplexity : {t['final_perplexity']}")
        print(f"  Final loss       : {t['final_loss']}")

    if "sae" in summary:
        print(f"\nSAE:")
        for lname, m in summary["sae"].items():
            print(f"  {lname}: active={m['active_features']}  dead={m['final_dead_features']}  l0={m['final_l0']}")

    if "feature_analysis" in summary:
        fa = summary["feature_analysis"]
        print(f"\nFeature Analysis:")
        print(f"  Total interpretable features: {fa.get('total_interpretable', '?')}")
        for lname, fs in fa.items():
            if lname == "total_interpretable":
                continue
            if isinstance(fs, dict):
                print(f"  {lname}: {fs.get('interpretable_features','?')} interpretable  "
                      f"dead={fs.get('dead_features','?')}  "
                      f"labels={fs.get('label_counts', {})}")

    if "activation_patching" in summary:
        ap = summary["activation_patching"]
        print(f"\nActivation Patching:")
        print(f"  Experiments: {ap['n_experiments']}")
        print(f"  Top causal sites:")
        for s in ap["top_causal_sites"]:
            print(f"    {s['hook']:55s}  LDR={s['mean_ldr']:.4f}")

    if "robustness" in summary:
        print(f"\nRobustness Evaluation:")
        for lname, rs in summary["robustness"].items():
            drop = rs.get("adversarial_drop_pct")
            print(f"  {lname}: adversarial_drop={drop}%")
            for dset, sc in rs["scores"].items():
                print(f"    {dset:30s}  cosine_sim={sc['cosine_similarity']:.4f}  drop={sc['drop_pct']:.1f}%")

    print("=" * 60 + "\n")


if __name__ == "__main__":
    cfg = load_config()
    build_summary(cfg)
