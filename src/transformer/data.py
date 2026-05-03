import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from datasets import load_dataset
from transformers import AutoTokenizer
from tqdm import tqdm

CACHE_DIR = "results/token_cache"


class TokenDataset(Dataset):
    def __init__(self, tokens: np.memmap, ctx_len: int):
        self.tokens = tokens
        self.ctx_len = ctx_len
        self.n_seqs = (len(tokens) - 1) // ctx_len

    def __len__(self):
        return self.n_seqs

    def __getitem__(self, idx):
        start = idx * self.ctx_len
        x = torch.tensor(self.tokens[start : start + self.ctx_len], dtype=torch.long)
        y = torch.tensor(self.tokens[start + 1 : start + self.ctx_len + 1], dtype=torch.long)
        return x, y


def _cache_path(dataset_name: str, split: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    safe = dataset_name.replace("/", "_").replace("-", "_")
    return os.path.join(CACHE_DIR, f"{safe}_{split}.npy")


def _tokenize_and_cache(dataset_name: str, split: str, tokenizer) -> np.memmap:
    """Tokenize dataset in chunks, write to a memmap file — avoids loading all text into RAM."""
    cache = _cache_path(dataset_name, split)
    if os.path.exists(cache):
        print(f"  Loading cached tokens from {cache}")
        n = os.path.getsize(cache) // 4  # int32 = 4 bytes
        return np.memmap(cache, dtype="int32", mode="r", shape=(n,))

    print(f"  Tokenizing {dataset_name} ({split}) in chunks...")
    dataset = load_dataset("wikitext", dataset_name, split=split)

    # Pass 1: count total tokens to pre-allocate memmap
    total = 0
    chunk_ids = []
    for item in tqdm(dataset, desc="  Counting tokens"):
        text = item["text"].strip()
        if not text:
            continue
        ids = tokenizer.encode(text + "\n")
        chunk_ids.append(ids)
        total += len(ids)

    print(f"  Total tokens: {total:,}  — writing to {cache}")
    mm = np.memmap(cache, dtype="int32", mode="w+", shape=(total,))
    offset = 0
    for ids in tqdm(chunk_ids, desc="  Writing cache"):
        mm[offset : offset + len(ids)] = ids
        offset += len(ids)
    mm.flush()
    del mm

    return np.memmap(cache, dtype="int32", mode="r", shape=(total,))


def load_wikitext(cfg: dict, split: str = "train"):
    data_cfg = cfg["data"]
    tokenizer = AutoTokenizer.from_pretrained("gpt2")

    print(f"Loading {data_cfg['dataset_name']} ({split})...")
    tokens = _tokenize_and_cache(data_cfg["dataset_name"], split, tokenizer)
    print(f"  {len(tokens):,} tokens")

    ctx_len = cfg["transformer"]["n_ctx"]
    token_dataset = TokenDataset(tokens, ctx_len)

    loader = DataLoader(
        token_dataset,
        batch_size=data_cfg["batch_size"],
        shuffle=(split == "train"),
        num_workers=0,           # 0 workers avoids memmap multiprocess issues
        pin_memory=torch.cuda.is_available(),
    )
    return loader, tokenizer


def get_tokenizer():
    return AutoTokenizer.from_pretrained("gpt2")
