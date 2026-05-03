"""
Activation patching: 15 induction prompt pairs × 20 hook sites = 300 experiments.

Hook sites per layer (×2 layers = 20 total):
  blocks.{l}.hook_resid_pre
  blocks.{l}.ln1.hook_normalized
  blocks.{l}.attn.hook_q
  blocks.{l}.attn.hook_k
  blocks.{l}.attn.hook_v
  blocks.{l}.attn.hook_attn_scores
  blocks.{l}.attn.hook_pattern
  blocks.{l}.attn.hook_z
  blocks.{l}.hook_attn_out
  blocks.{l}.hook_resid_post

Metric: Logit Difference Recovery (LDR)
  LDR = (patched_logit_diff - corrupted_logit_diff)
        / (clean_logit_diff - corrupted_logit_diff + eps)
"""

import os
import csv
import json
import numpy as np
import torch
from collections import defaultdict
from tqdm import tqdm

from src.utils.config import load_config, get_device
from src.transformer.model import load_model


HOOK_SITES_PER_LAYER = [
    "hook_resid_pre",
    "ln1.hook_normalized",
    "attn.hook_q",
    "attn.hook_k",
    "attn.hook_v",
    "attn.hook_attn_scores",
    "attn.hook_pattern",
    "attn.hook_z",
    "hook_attn_out",
    "hook_resid_post",
]


def _build_hook_names(n_layers: int) -> list:
    names = []
    for l in range(n_layers):
        for site in HOOK_SITES_PER_LAYER:
            names.append(f"blocks.{l}.{site}")
    return names  # 10 * 2 = 20 sites


def _make_induction_pairs(n_pairs: int, ctx_len: int, seed: int = 42) -> list:
    """
    Each pair:
      clean    = [prefix] + [A, B] + [filler] + [A]   → model should predict B
      corrupted= [prefix] + [A, B] + [filler] + [C]   → induction signal broken
    """
    rng = np.random.default_rng(seed)
    # Use token IDs 100-999: well-represented, no special tokens
    common = list(range(100, 1000))

    pairs = []
    for _ in range(n_pairs):
        A = int(rng.choice(common))
        B = int(rng.choice([t for t in common if t != A]))
        C = int(rng.choice([t for t in common if t != A and t != B]))

        half = ctx_len // 2
        prefix = [int(rng.choice(common)) for _ in range(half - 2)]
        filler = [int(rng.choice(common)) for _ in range(half - 1)]

        clean = (prefix + [A, B] + filler + [A])[:ctx_len]
        corrupted = (prefix + [A, B] + filler + [C])[:ctx_len]

        # Pad if short
        while len(clean) < ctx_len:
            clean.append(int(rng.choice(common)))
        while len(corrupted) < ctx_len:
            corrupted.append(int(rng.choice(common)))

        pairs.append({"clean": clean, "corrupted": corrupted, "target": B, "A": A, "C": C})

    return pairs


def _logit_diff(logits: torch.Tensor, pos: int, target: int) -> float:
    """Logit of target token minus mean of all other logits at position pos."""
    lgt = logits[0, pos]  # [vocab]
    target_logit = lgt[target].item()
    other_mean = (lgt.sum() - target_logit) / (lgt.shape[0] - 1)
    return float(target_logit - other_mean)


def run_patching_experiments(model, cfg: dict, device: torch.device) -> tuple:
    patch_cfg = cfg["patching"]
    trans_cfg = cfg["transformer"]

    n_pairs = patch_cfg["n_prompt_pairs"]
    ctx_len = trans_cfg["n_ctx"]
    n_layers = trans_cfg["n_layers"]
    save_dir = patch_cfg["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    hook_names = _build_hook_names(n_layers)  # 20 sites
    pairs = _make_induction_pairs(n_pairs, ctx_len, seed=patch_cfg["seed"])

    model.eval()
    model.to(device)

    results = []
    n_experiments = 0

    for pair_idx, pair in enumerate(tqdm(pairs, desc="Prompt pairs")):
        clean_tok = torch.tensor([pair["clean"]], dtype=torch.long, device=device)
        corrupt_tok = torch.tensor([pair["corrupted"]], dtype=torch.long, device=device)
        target = pair["target"]

        with torch.no_grad():
            clean_logits, clean_cache = model.run_with_cache(clean_tok)
            corrupt_logits, corrupt_cache = model.run_with_cache(corrupt_tok)

        clean_ld = _logit_diff(clean_logits, -1, target)
        corrupt_ld = _logit_diff(corrupt_logits, -1, target)
        denom = clean_ld - corrupt_ld

        for hook_name in tqdm(hook_names, desc=f"  Pair {pair_idx+1}", leave=False):
            if hook_name not in clean_cache:
                continue

            cached = clean_cache[hook_name]

            def make_hook(val):
                def hook_fn(x, hook):
                    return val
                return hook_fn

            with torch.no_grad():
                patched_logits = model.run_with_hooks(
                    corrupt_tok,
                    fwd_hooks=[(hook_name, make_hook(cached))],
                )

            patched_ld = _logit_diff(patched_logits, -1, target)
            ldr = (patched_ld - corrupt_ld) / (denom + 1e-8)

            results.append(
                {
                    "pair_idx": pair_idx,
                    "hook_name": hook_name,
                    "clean_ld": round(clean_ld, 6),
                    "corrupt_ld": round(corrupt_ld, 6),
                    "patched_ld": round(patched_ld, 6),
                    "ldr": round(float(ldr), 6),
                }
            )
            n_experiments += 1

    # Save raw results
    csv_path = os.path.join(save_dir, "ldr_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["pair_idx", "hook_name", "clean_ld", "corrupt_ld", "patched_ld", "ldr"])
        writer.writeheader()
        writer.writerows(results)

    # Aggregate: mean LDR per hook site
    ldr_by_hook = defaultdict(list)
    for r in results:
        ldr_by_hook[r["hook_name"]].append(r["ldr"])
    mean_ldr = {h: float(np.mean(v)) for h, v in ldr_by_hook.items()}

    all_sites = sorted(mean_ldr.items(), key=lambda x: x[1], reverse=True)

    # Exclude trivially-LDR=1 residual stream hooks from "top causal" ranking.
    # Patching the full residual stream always recovers perfectly by definition —
    # this tells us nothing. The interesting signal is in component-level hooks.
    TRIVIAL = {"hook_resid_pre", "hook_resid_mid", "hook_resid_post"}
    component_sites = [
        (h, ldr) for h, ldr in all_sites
        if not any(t in h for t in TRIVIAL)
    ]

    # Build matrix [n_pairs, n_hooks] ordered by component LDR for heatmap
    hook_order = [h for h, _ in all_sites]
    ldr_matrix = np.zeros((n_pairs, len(hook_order)))
    for r in results:
        pi = r["pair_idx"]
        hi = hook_order.index(r["hook_name"]) if r["hook_name"] in hook_order else -1
        if hi >= 0:
            ldr_matrix[pi, hi] = r["ldr"]

    np.save(os.path.join(save_dir, "ldr_matrix.npy"), ldr_matrix)
    np.save(os.path.join(save_dir, "hook_order.npy"), np.array(hook_order))

    summary = {
        "n_experiments": n_experiments,
        "n_pairs": n_pairs,
        "n_hook_sites": len(hook_names),
        "mean_ldr_by_hook": {k: round(v, 4) for k, v in mean_ldr.items()},
        "top_causal_sites": [
            {"hook": h, "mean_ldr": round(ldr, 4)} for h, ldr in component_sites[:5]
        ],
        "top_causal_sites_all": [
            {"hook": h, "mean_ldr": round(ldr, 4)} for h, ldr in all_sites[:5]
        ],
    }
    with open(os.path.join(save_dir, "patching_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nCompleted {n_experiments} patching experiments")
    print("Top component-level causal sites (residual stream hooks excluded):")
    for h, ldr in component_sites[:5]:
        print(f"  {h:55s}  mean_LDR={ldr:.4f}")

    return results, mean_ldr, ldr_matrix, hook_order


if __name__ == "__main__":
    cfg = load_config()
    device = get_device()
    checkpoint = os.path.join(cfg["training"]["checkpoint_dir"], "model.pt")
    model = load_model(cfg, checkpoint, device)
    run_patching_experiments(model, cfg, device)
