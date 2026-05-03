import os
import json
import csv
import numpy as np
import torch
from collections import Counter
from tqdm import tqdm

from src.utils.config import load_config, get_device
from src.sae.model import SparseAutoencoder
from src.transformer.data import get_tokenizer


BOUNDARY_CHARS = set(".,!?;:—–()[]{}\"'`")
GPT2_SPACE_PREFIX = "Ġ"

# Coarse syntactic categories — reliable with GPT-2 subword tokens
_ARTICLES      = {"the", "a", "an"}
_CONJUNCTIONS  = {"and", "or", "but", "nor", "yet", "so", "for", "although",
                  "because", "while", "if", "when", "though"}
_PREPOSITIONS  = {"in", "on", "at", "to", "for", "with", "by", "from", "of",
                  "about", "as", "into", "through", "during", "before", "after",
                  "above", "below", "between", "among", "against", "along", "following"}
_AUXILIARIES   = {"is", "are", "was", "were", "be", "been", "being", "have",
                  "has", "had", "do", "does", "did", "will", "would", "could",
                  "should", "may", "might", "shall", "must", "can", "need"}
_PRONOUNS      = {"i", "you", "he", "she", "it", "we", "they", "me", "him",
                  "her", "us", "them", "my", "your", "his", "its", "our", "their",
                  "this", "that", "these", "those", "who", "which", "what"}


def _token_category(tok_str: str) -> str:
    raw = tok_str
    clean = tok_str.strip().lstrip(GPT2_SPACE_PREFIX).lower()
    if not clean:
        return "whitespace"
    if all(c in ".,!?;:—–-()[]{}\"'`" for c in clean):
        return "punctuation"
    if clean.isdigit() or (clean.replace(".", "").replace(",", "").isdigit()):
        return "number"
    if clean in _ARTICLES:
        return "article"
    if clean in _PRONOUNS:
        return "pronoun"
    if clean in _CONJUNCTIONS:
        return "conjunction"
    if clean in _PREPOSITIONS:
        return "preposition"
    if clean in _AUXILIARIES:
        return "auxiliary"
    if raw.startswith(GPT2_SPACE_PREFIX) and len(raw) > 1 and raw[1].isupper():
        return "capitalized"
    return "content"


def _is_boundary_token(tok_str: str) -> bool:
    s = tok_str.strip()
    return s == "" or tok_str.startswith(GPT2_SPACE_PREFIX) or (len(s) == 1 and s in BOUNDARY_CHARS)


def _induction_score(feat_vals: np.ndarray, tokens: np.ndarray, window: int = 25) -> float:
    """
    Feature activates at positions where the token has appeared earlier in a
    sliding context window — the core signal of induction heads.
    Uses 75th percentile of non-zero activations as threshold.
    """
    nonzero = feat_vals[feat_vals > 0]
    if len(nonzero) < 10:
        return 0.0
    threshold = np.percentile(nonzero, 75)
    high_mask = feat_vals >= threshold
    hits, total = 0, 0
    for i in range(1, len(tokens)):
        if high_mask[i]:
            total += 1
            context = set(tokens[max(0, i - window) : i])
            if tokens[i] in context:
                hits += 1
    return hits / total if total > 0 else 0.0


def _syntax_score(top_token_strs: list) -> float:
    """
    Fraction of top tokens belonging to the most common non-content syntactic
    category (article, conjunction, preposition, auxiliary, pronoun, punctuation,
    number, capitalized). Avoids NLTK — works directly on GPT-2 subword tokens.
    """
    if not top_token_strs:
        return 0.0
    cats = [_token_category(t) for t in top_token_strs]
    # Only count closed-class / structured categories
    structured = [c for c in cats if c not in ("content", "whitespace")]
    if not structured:
        return 0.0
    most_common_count = Counter(structured).most_common(1)[0][1]
    return most_common_count / len(top_token_strs)


def _boundary_score(top_token_strs: list) -> float:
    if not top_token_strs:
        return 0.0
    return sum(_is_boundary_token(t) for t in top_token_strs) / len(top_token_strs)


def analyze_features(sae: SparseAutoencoder, cfg: dict, layer: int, device: torch.device) -> list:
    act_cfg = cfg["activations"]
    ana_cfg = cfg["analysis"]
    d_model = cfg["transformer"]["d_model"]
    d_hidden = cfg["sae"]["d_hidden"]

    act_path = os.path.join(act_cfg["save_dir"], f"layer{layer}_acts.npy")
    tok_path = os.path.join(act_cfg["save_dir"], "tokens.npy")

    file_size = os.path.getsize(act_path)
    n_total = file_size // (4 * d_model)
    acts = np.memmap(act_path, dtype="float32", mode="r", shape=(n_total, d_model))
    tokens = np.memmap(tok_path, dtype="int64", mode="r", shape=(n_total,))

    sample_size = min(150_000, n_total)
    rng = np.random.default_rng(42)
    idx = rng.choice(n_total, sample_size, replace=False)
    idx.sort()

    x_sample = torch.tensor(acts[idx], dtype=torch.float32, device=device)
    tok_sample = tokens[idx]

    sae.eval()
    sae.to(device)

    # Compute feature activations in chunks to avoid OOM
    chunk = 8192
    feat_acts_list = []
    with torch.no_grad():
        for start in tqdm(range(0, sample_size, chunk), desc=f"SAE encode L{layer}"):
            _, fa = sae(x_sample[start : start + chunk])
            feat_acts_list.append(fa.cpu().numpy())
    feat_acts = np.concatenate(feat_acts_list, axis=0)  # [sample_size, d_hidden]

    tokenizer = get_tokenizer()
    dead_thresh = ana_cfg["dead_feature_threshold"]
    interp_min = ana_cfg["interpretability_min_score"]
    n_top = ana_cfg["n_top_activating"]

    feature_labels = []
    n_interpretable = 0

    for feat_idx in tqdm(range(d_hidden), desc=f"Labeling features L{layer}"):
        feat_vals = feat_acts[:, feat_idx]

        if feat_vals.max() < dead_thresh:
            feature_labels.append(
                {
                    "feature_idx": feat_idx,
                    "label": "dead",
                    "score": 0.0,
                    "interpretable": False,
                    "boundary_score": 0.0,
                    "induction_score": 0.0,
                    "syntax_score": 0.0,
                }
            )
            continue

        top_k = min(n_top, sample_size)
        top_idx = np.argpartition(feat_vals, -top_k)[-top_k:]
        top_tok_ids = tok_sample[top_idx]
        top_tok_strs = [tokenizer.decode([int(t)]) for t in top_tok_ids]

        b_score = _boundary_score(top_tok_strs)
        i_score = _induction_score(feat_vals, tok_sample)
        s_score = _syntax_score(top_tok_strs)

        scores = {"token_boundary": b_score, "induction": i_score, "syntactic": s_score}
        primary = max(scores, key=scores.get)
        primary_score = scores[primary]
        interpretable = primary_score >= interp_min

        if interpretable:
            n_interpretable += 1

        feature_labels.append(
            {
                "feature_idx": feat_idx,
                "label": primary,
                "score": float(primary_score),
                "interpretable": interpretable,
                "boundary_score": float(b_score),
                "induction_score": float(i_score),
                "syntax_score": float(s_score),
            }
        )

    save_dir = ana_cfg["save_dir"]
    os.makedirs(save_dir, exist_ok=True)
    csv_path = os.path.join(save_dir, f"layer{layer}_feature_labels.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["feature_idx", "label", "score", "interpretable",
                         "boundary_score", "induction_score", "syntax_score"],
        )
        writer.writeheader()
        writer.writerows(feature_labels)

    label_counts = Counter(fl["label"] for fl in feature_labels if fl["interpretable"])
    print(
        f"Layer {layer}: {n_interpretable} interpretable features  "
        f"| boundary={label_counts.get('token_boundary', 0)}"
        f"  induction={label_counts.get('induction', 0)}"
        f"  syntactic={label_counts.get('syntactic', 0)}"
    )

    summary = {
        "layer": layer,
        "total_features": d_hidden,
        "interpretable_features": n_interpretable,
        "dead_features": sum(1 for fl in feature_labels if fl["label"] == "dead"),
        "label_counts": dict(label_counts),
    }
    with open(os.path.join(save_dir, f"layer{layer}_feature_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    return feature_labels


if __name__ == "__main__":
    import sys
    cfg = load_config()
    device = get_device()
    for layer in cfg["activations"]["layers"]:
        sae = SparseAutoencoder(cfg["transformer"]["d_model"], cfg["sae"]["d_hidden"], cfg["sae"]["k"])
        ckpt = os.path.join(cfg["sae"]["save_dir"], f"layer{layer}_sae.pt")
        sae.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
        analyze_features(sae, cfg, layer, device)
