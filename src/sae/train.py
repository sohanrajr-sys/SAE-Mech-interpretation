import os
import json
import numpy as np
import torch
from torch.optim import Adam
from tqdm import tqdm

from src.utils.config import load_config, get_device
from src.sae.model import SparseAutoencoder


def _load_acts(act_path: str, d_model: int):
    file_size = os.path.getsize(act_path)
    n_total = file_size // (4 * d_model)
    return np.memmap(act_path, dtype="float32", mode="r", shape=(n_total, d_model))


def train_sae(cfg: dict, layer: int, device: torch.device):
    sae_cfg = cfg["sae"]
    act_cfg = cfg["activations"]
    d_model = cfg["transformer"]["d_model"]
    d_hidden = sae_cfg["d_hidden"]
    k = sae_cfg["k"]

    act_path = os.path.join(act_cfg["save_dir"], f"layer{layer}_acts.npy")
    acts = _load_acts(act_path, d_model)
    n_total = acts.shape[0]
    print(f"Layer {layer}: {n_total:,} activation vectors")

    sae = SparseAutoencoder(d_model, d_hidden, k).to(device)
    optimizer = Adam(sae.parameters(), lr=sae_cfg["lr"])

    batch_size = sae_cfg["batch_size"]
    n_epochs = sae_cfg["num_epochs"]
    save_dir = sae_cfg["save_dir"]
    os.makedirs(save_dir, exist_ok=True)

    losses = []
    l0_norms = []
    dead_counts = []

    # Track which features ever activate
    ever_activated = torch.zeros(d_hidden, dtype=torch.bool, device=device)

    for epoch in range(n_epochs):
        indices = np.random.permutation(n_total)
        epoch_loss = 0.0
        epoch_l0 = 0.0
        n_batches = 0

        sae.train()
        pbar = tqdm(range(0, n_total, batch_size), desc=f"SAE L{layer} E{epoch+1}/{n_epochs}")

        for i in pbar:
            batch_idx = indices[i : i + batch_size]
            x = torch.tensor(acts[batch_idx], dtype=torch.float32, device=device)

            recon, feat_acts = sae(x)
            recon_loss = (recon - x).pow(2).mean()

            optimizer.zero_grad()
            recon_loss.backward()
            optimizer.step()
            sae.normalize_decoder()

            with torch.no_grad():
                ever_activated |= feat_acts.any(dim=0)
                l0 = (feat_acts > 0).float().sum(dim=-1).mean().item()

            epoch_loss += recon_loss.item()
            epoch_l0 += l0
            n_batches += 1

            pbar.set_postfix(loss=f"{recon_loss.item():.5f}", l0=f"{l0:.1f}")

        avg_loss = epoch_loss / n_batches
        avg_l0 = epoch_l0 / n_batches
        n_dead = (~ever_activated).sum().item()

        losses.append(avg_loss)
        l0_norms.append(avg_l0)
        dead_counts.append(n_dead)

        print(
            f"  Epoch {epoch+1}: loss={avg_loss:.5f}  l0={avg_l0:.1f}"
            f"  dead_features={n_dead}/{d_hidden}"
        )

        if (epoch + 1) % sae_cfg["checkpoint_every"] == 0:
            torch.save(
                sae.state_dict(),
                os.path.join(save_dir, f"layer{layer}_sae_epoch{epoch+1}.pt"),
            )

    torch.save(sae.state_dict(), os.path.join(save_dir, f"layer{layer}_sae.pt"))

    metrics = {
        "layer": layer,
        "n_training_tokens": n_total,
        "losses": losses,
        "l0_norms": l0_norms,
        "dead_feature_counts": dead_counts,
        "final_dead_features": int((~ever_activated).sum().item()),
        "final_active_features": int(ever_activated.sum().item()),
    }
    with open(os.path.join(save_dir, f"layer{layer}_metrics.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print(
        f"Layer {layer} SAE: {ever_activated.sum().item()} active features, "
        f"{(~ever_activated).sum().item()} dead"
    )
    return sae, metrics


if __name__ == "__main__":
    cfg = load_config()
    device = get_device()
    print(f"Training SAEs on {device}")
    for layer in cfg["activations"]["layers"]:
        train_sae(cfg, layer, device)
