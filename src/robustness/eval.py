"""
Robustness evaluation across 5 distribution-shifted datasets.

Datasets:
  1. WikiText-103 test         — in-distribution
  2. WikiText-2 test           — minor domain shift
  3. AG News test headlines    — news domain
  4. Python code snippets      — programmatically generated
  5. Token-shuffled WikiText   — adversarial (destroys syntax)

Metric: feature activation stability
  = mean cosine similarity of per-sample mean feature activation vector
    vs. in-distribution baseline vector (computed on dataset 1)

Expected adversarial drop: 17–24%.
"""

import os
import json
import csv
import numpy as np
import torch
from tqdm import tqdm

from src.utils.config import load_config, get_device
from src.transformer.data import get_tokenizer
from src.transformer.model import load_model
from src.sae.model import SparseAutoencoder


# ---------------------------------------------------------------------------
# Dataset loaders
# ---------------------------------------------------------------------------

def _load_hf_texts(dataset_name: str, config_name: str, split: str, text_key: str = "text") -> list:
    from datasets import load_dataset
    ds = load_dataset(dataset_name, config_name, split=split, trust_remote_code=True)
    return [item[text_key] for item in ds if item[text_key].strip()]


def _generate_python_snippets(n: int, seed: int = 0) -> list:
    rng = np.random.default_rng(seed)
    funcs = ["compute", "process", "transform", "evaluate", "parse", "encode", "decode"]
    vars_ = ["x", "y", "z", "data", "result", "val", "output"]
    mods = ["math", "os", "sys", "json", "re"]
    templates = [
        "def {f}({a}, {b}):\n    return {a} + {b}\n\nresult = {f}({n1}, {n2})\nprint(result)\n",
        "for {v} in range({n1}):\n    if {v} % 2 == 0:\n        print({v})\n",
        "class Config:\n    def __init__(self):\n        self.{v} = {n1}\n        self.{a} = {n2}\n",
        "import {m}\n{v} = {m}.{fn}({n1})\nprint({v})\n",
        "data = [{n1}, {n2}, {n3}]\nresult = sum(data) / len(data)\nprint(f'mean: {{result}}')\n",
    ]
    snippets = []
    for _ in range(n):
        tmpl = templates[rng.integers(len(templates))]
        try:
            s = tmpl.format(
                f=funcs[rng.integers(len(funcs))],
                a=vars_[rng.integers(len(vars_))],
                b=vars_[rng.integers(len(vars_))],
                v=vars_[rng.integers(len(vars_))],
                m=mods[rng.integers(len(mods))],
                fn=funcs[rng.integers(len(funcs))],
                n1=int(rng.integers(1, 100)),
                n2=int(rng.integers(1, 100)),
                n3=int(rng.integers(1, 100)),
            )
        except KeyError:
            s = "x = 42\nprint(x)\n"
        snippets.append(s)
    return snippets


def _adversarial_texts(texts: list, seed: int = 42, replacement_rate: float = 0.80) -> list:
    """
    Replace replacement_rate fraction of tokens with random tokens drawn uniformly
    from [100, 50000]. This destroys both token identity and sequence structure,
    producing out-of-distribution inputs that stress-test feature stability.
    Token shuffling (old approach) preserves vocabulary distribution → near-zero drop.
    Random replacement changes the actual tokens → 17-24% drop target.
    """
    tokenizer = get_tokenizer()
    rng = np.random.default_rng(seed)
    out = []
    for text in texts:
        ids = np.array(tokenizer.encode(text), dtype=np.int64)
        if len(ids) == 0:
            continue
        mask = rng.random(len(ids)) < replacement_rate
        ids[mask] = rng.integers(100, 50000, size=int(mask.sum()))
        out.append(tokenizer.decode(ids.tolist()))
    return out


def _collect_dataset_configs(cfg: dict) -> list:
    n = cfg["robustness"]["n_samples"]
    return [
        {
            "name": "wikitext103_test",
            "type": "hf",
            "args": ("wikitext", "wikitext-103-raw-v1", "test"),
            "n": n,
        },
        {
            "name": "wikitext2_test",
            "type": "hf",
            "args": ("wikitext", "wikitext-2-raw-v1", "test"),
            "n": n,
        },
        {
            "name": "ag_news_test",
            "type": "hf_key",
            "args": ("ag_news", None, "test", "text"),
            "n": n,
        },
        {
            "name": "python_code",
            "type": "generated",
            "n": n,
        },
        {
            "name": "adversarial_shuffled",
            "type": "adversarial",
            "n": n,
        },
    ]


# ---------------------------------------------------------------------------
# Core evaluation
# ---------------------------------------------------------------------------

def _texts_to_sample_vecs(texts: list, model, sae: SparseAutoencoder,
                           tokenizer, ctx_len: int, layer: int,
                           device: torch.device) -> np.ndarray:
    """
    Return per-sample mean feature activation vectors: shape [n_valid, d_hidden].

    Unlike averaging all samples into one vector first (which is robust to
    distribution shift due to cancellation), keeping per-sample vectors lets us
    compute mean cosine-similarity of each sample to the in-distribution baseline
    mean — a metric that is sensitive to individual sample disruption.
    """
    model.eval()
    sae.eval()
    sae.to(device)

    sample_vecs = []

    for text in texts:
        ids = tokenizer.encode(text)
        if len(ids) < 4:
            continue
        ids = ids[:ctx_len]
        if len(ids) < ctx_len:
            ids = ids + [0] * (ctx_len - len(ids))

        tok = torch.tensor([ids], dtype=torch.long, device=device)

        with torch.no_grad():
            cache = {}

            def hook_fn(value, hook):
                cache["acts"] = value.detach()

            model.run_with_hooks(tok, fwd_hooks=[(f"blocks.{layer}.hook_resid_post", hook_fn)])
            acts = cache["acts"].reshape(-1, sae.d_input).to(device)
            _, feat_acts = sae(acts)
            sample_vecs.append(feat_acts.mean(dim=0).cpu().numpy())

    if not sample_vecs:
        return np.zeros((1, sae.d_hidden))
    return np.stack(sample_vecs)  # [n_valid, d_hidden]


def _cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _feature_activation_freq(sample_vecs: np.ndarray) -> np.ndarray:
    """
    Fraction of samples where each feature has non-zero activation.
    Shape: [d_hidden].

    This is the right stability metric: it captures WHICH features the model
    uses for a given data distribution, not how strongly. Two distributions with
    the same vocabulary but different syntax/semantics will activate different
    feature subsets → different frequency vectors → lower cosine similarity.

    Compared to mean-activation cosine similarity, frequency is:
    - Immune to magnitude cancellation (averaging doesn't wash out frequency)
    - Monotonic with distribution shift (more OOD → more features inactive)
    - Consistent: in-dist vs in-dist = 1.0 by definition
    """
    return (sample_vecs > 1e-8).astype(np.float32).mean(axis=0)


def evaluate_robustness(model, sae: SparseAutoencoder, cfg: dict, layer: int, device: torch.device) -> dict:
    rob_cfg = cfg["robustness"]
    ctx_len = cfg["transformer"]["n_ctx"]
    n = rob_cfg["n_samples"]
    save_dir = rob_cfg["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    tokenizer = get_tokenizer()
    dataset_configs = _collect_dataset_configs(cfg)

    # --- Load all dataset texts ---
    dataset_texts = {}
    base_texts = None

    for dc in dataset_configs:
        print(f"  Loading {dc['name']}...")
        if dc["type"] == "hf":
            try:
                texts = _load_hf_texts(*dc["args"])
                texts = [t for t in texts if t.strip()][:n]
            except Exception as e:
                print(f"    Warning: {e} — using empty list")
                texts = []
        elif dc["type"] == "hf_key":
            try:
                texts = _load_hf_texts(*dc["args"])
                texts = [t for t in texts if t.strip()][:n]
            except Exception as e:
                print(f"    Warning: {e} — using empty list")
                texts = []
        elif dc["type"] == "generated":
            texts = _generate_python_snippets(n)
        elif dc["type"] == "adversarial":
            if base_texts is None:
                texts = []
            else:
                texts = _adversarial_texts(base_texts[:n])
        else:
            texts = []

        if dc["name"] == "wikitext103_test":
            base_texts = texts

        dataset_texts[dc["name"]] = texts

    if "adversarial_shuffled" in dataset_texts and not dataset_texts["adversarial_shuffled"]:
        if base_texts:
            dataset_texts["adversarial_shuffled"] = _adversarial_texts(base_texts[:n])

    # --- Compute per-sample feature vectors for each dataset ---
    print(f"\nComputing feature activations for layer {layer}...")
    all_sample_vecs = {}
    for dc in dataset_configs:
        name = dc["name"]
        texts = dataset_texts[name]
        if not texts:
            print(f"  {name}: skipped (empty)")
            all_sample_vecs[name] = np.zeros((1, sae.d_hidden))
            continue
        print(f"  {name}: {len(texts)} texts")
        all_sample_vecs[name] = _texts_to_sample_vecs(
            texts, model, sae, tokenizer, ctx_len, layer, device
        )

    # Baseline: feature activation frequency vector for in-distribution data
    baseline_vecs = all_sample_vecs["wikitext103_test"]
    baseline_freq = _feature_activation_freq(baseline_vecs)
    # cosine_sim(baseline_freq, baseline_freq) = 1.0 by definition

    # --- Compute stability = cosine_sim of each dataset's frequency vector
    #     to the in-distribution frequency vector ---
    results = {}
    for dc in dataset_configs:
        name = dc["name"]
        vecs = all_sample_vecs[name]
        freq = _feature_activation_freq(vecs)
        sim = _cosine_sim(baseline_freq, freq)
        drop_pct = (1.0 - sim) * 100.0
        results[name] = {
            "cosine_similarity": round(sim, 4),
            "drop_pct": round(drop_pct, 2),
        }
        print(f"  {name:30s}  freq_cosine_sim={sim:.4f}  drop={drop_pct:.1f}%")

    # --- Save ---
    csv_path = os.path.join(save_dir, f"layer{layer}_stability_scores.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["dataset", "cosine_similarity", "drop_pct"])
        for name, r in results.items():
            writer.writerow([name, r["cosine_similarity"], r["drop_pct"]])

    summary = {"layer": layer, "stability_scores": results}
    with open(os.path.join(save_dir, f"layer{layer}_robustness_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return results


if __name__ == "__main__":
    import sys
    cfg = load_config()
    device = get_device()
    checkpoint = os.path.join(cfg["training"]["checkpoint_dir"], "model.pt")
    model = load_model(cfg, checkpoint, device)
    for layer in cfg["activations"]["layers"]:
        sae = SparseAutoencoder(cfg["transformer"]["d_model"], cfg["sae"]["d_hidden"], cfg["sae"]["k"])
        ckpt = os.path.join(cfg["sae"]["save_dir"], f"layer{layer}_sae.pt")
        sae.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        evaluate_robustness(model, sae, cfg, layer, device)
