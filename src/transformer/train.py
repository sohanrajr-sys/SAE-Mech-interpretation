import os
import json
import math
import torch
import torch.nn as nn
from torch.optim import AdamW
from tqdm import tqdm

from src.utils.config import load_config, get_device, ensure_dirs
from src.transformer.data import load_wikitext
from src.transformer.model import create_model


def get_lr(step: int, cfg: dict, total_steps: int) -> float:
    warmup = cfg["training"]["warmup_steps"]
    lr = cfg["training"]["learning_rate"]
    if step < warmup:
        return lr * step / warmup
    progress = (step - warmup) / (total_steps - warmup)
    return lr * 0.5 * (1 + math.cos(math.pi * progress))


def train(cfg: dict, device: torch.device):
    torch.manual_seed(cfg["training"]["seed"])

    train_loader, _ = load_wikitext(cfg, split="train")

    model = create_model(cfg)
    model.to(device)

    use_fp16 = cfg["training"]["use_fp16"] and device.type == "cuda"
    scaler = torch.cuda.amp.GradScaler() if use_fp16 else None

    optimizer = AdamW(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
        betas=(0.9, 0.95),
    )

    n_epochs = cfg["training"]["num_epochs"]
    total_steps = n_epochs * len(train_loader)
    checkpoint_dir = cfg["training"]["checkpoint_dir"]
    os.makedirs(checkpoint_dir, exist_ok=True)

    losses = []
    step = 0

    for epoch in range(n_epochs):
        model.train()
        epoch_loss = 0.0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{n_epochs}")
        for x, y in pbar:
            x, y = x.to(device), y.to(device)

            # Update LR
            for pg in optimizer.param_groups:
                pg["lr"] = get_lr(step, cfg, total_steps)

            optimizer.zero_grad()

            if use_fp16:
                with torch.amp.autocast("cuda"):
                    logits = model(x)
                    loss = nn.functional.cross_entropy(
                        logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
                    )
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["max_grad_norm"])
                scaler.step(optimizer)
                scaler.update()
            else:
                logits = model(x)
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, logits.shape[-1]), y.reshape(-1)
                )
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["max_grad_norm"])
                optimizer.step()

            loss_val = loss.item()
            epoch_loss += loss_val
            losses.append(loss_val)
            step += 1

            pbar.set_postfix(loss=f"{loss_val:.4f}", ppl=f"{math.exp(loss_val):.1f}")

        avg = epoch_loss / len(train_loader)
        print(f"Epoch {epoch + 1}: avg_loss={avg:.4f}  perplexity={math.exp(avg):.2f}")

    torch.save(model.state_dict(), os.path.join(checkpoint_dir, "model.pt"))
    with open(os.path.join(checkpoint_dir, "losses.json"), "w") as f:
        json.dump(losses, f)

    print(f"Model saved to {checkpoint_dir}/model.pt")
    return model, losses


if __name__ == "__main__":
    cfg = load_config()
    device = get_device()
    ensure_dirs(cfg)
    print(f"Training on {device}")
    train(cfg, device)
