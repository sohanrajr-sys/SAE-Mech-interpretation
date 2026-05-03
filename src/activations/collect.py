import os
import numpy as np
import torch
from tqdm import tqdm

from src.utils.config import load_config, get_device
from src.transformer.data import load_wikitext
from src.transformer.model import load_model


def collect_activations(model, cfg: dict, device: torch.device):
    act_cfg = cfg["activations"]
    layers = act_cfg["layers"]
    n_tokens = act_cfg["n_tokens"]
    save_dir = act_cfg["save_dir"]
    d_model = cfg["transformer"]["d_model"]
    batch_size = act_cfg.get("collection_batch_size", 256)
    os.makedirs(save_dir, exist_ok=True)

    # Pre-allocate memory-mapped arrays on disk
    memmaps = {}
    for layer in layers:
        path = os.path.join(save_dir, f"layer{layer}_acts.npy")
        memmaps[layer] = np.memmap(path, dtype="float32", mode="w+", shape=(n_tokens, d_model))
        print(f"  Allocated {path} ({n_tokens * d_model * 4 / 1e9:.2f} GB)")

    tok_path = os.path.join(save_dir, "tokens.npy")
    tok_memmap = np.memmap(tok_path, dtype="int64", mode="w+", shape=(n_tokens,))

    # Override batch size for collection
    cfg_copy = dict(cfg)
    cfg_copy["data"] = dict(cfg["data"])
    cfg_copy["data"]["batch_size"] = batch_size

    train_loader, _ = load_wikitext(cfg_copy, split="train")

    model.eval()
    collected = 0

    print(f"Collecting {n_tokens:,} activation vectors across layers {layers}...")

    with torch.no_grad():
        for x, _ in tqdm(train_loader, desc="Collecting activations"):
            if collected >= n_tokens:
                break

            x = x.to(device)
            b, s = x.shape

            cache = {}

            def make_hook(layer_idx):
                def hook_fn(value, hook):
                    cache[layer_idx] = value.detach().cpu().float().numpy()
                return hook_fn

            hooks = [(f"blocks.{l}.hook_resid_post", make_hook(l)) for l in layers]
            model.run_with_hooks(x, fwd_hooks=hooks)

            flat_acts = {l: cache[l].reshape(-1, d_model) for l in layers}
            flat_toks = x.cpu().numpy().reshape(-1)

            n_new = b * s
            n_save = min(n_new, n_tokens - collected)

            for layer in layers:
                memmaps[layer][collected : collected + n_save] = flat_acts[layer][:n_save]
            tok_memmap[collected : collected + n_save] = flat_toks[:n_save]

            collected += n_save

    # If we ran out of data before n_tokens, collect more epochs
    if collected < n_tokens:
        print(f"  Dataset exhausted at {collected:,}; looping until {n_tokens:,}...")
        while collected < n_tokens:
            for x, _ in train_loader:
                if collected >= n_tokens:
                    break
                x = x.to(device)
                b, s = x.shape
                cache = {}

                def make_hook(layer_idx):
                    def hook_fn(value, hook):
                        cache[layer_idx] = value.detach().cpu().float().numpy()
                    return hook_fn

                hooks = [(f"blocks.{l}.hook_resid_post", make_hook(l)) for l in layers]
                model.run_with_hooks(x, fwd_hooks=hooks)

                flat_acts = {l: cache[l].reshape(-1, d_model) for l in layers}
                flat_toks = x.cpu().numpy().reshape(-1)
                n_new = b * s
                n_save = min(n_new, n_tokens - collected)

                for layer in layers:
                    memmaps[layer][collected : collected + n_save] = flat_acts[layer][:n_save]
                tok_memmap[collected : collected + n_save] = flat_toks[:n_save]
                collected += n_save

    # Flush to disk
    for layer in layers:
        memmaps[layer].flush()
        del memmaps[layer]
    tok_memmap.flush()
    del tok_memmap

    print(f"Saved {collected:,} activation vectors to {save_dir}")
    return collected


if __name__ == "__main__":
    cfg = load_config()
    device = get_device()
    checkpoint = os.path.join(cfg["training"]["checkpoint_dir"], "model.pt")
    model = load_model(cfg, checkpoint, device)
    collect_activations(model, cfg, device)
