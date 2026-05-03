import yaml
import os


def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def get_device():
    import torch
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ensure_dirs(cfg: dict):
    dirs = [
        cfg["training"]["checkpoint_dir"],
        cfg["activations"]["save_dir"],
        cfg["sae"]["save_dir"],
        cfg["patching"]["save_dir"],
        cfg["robustness"]["save_dir"],
        cfg["analysis"]["save_dir"],
        cfg["results"]["figures_dir"],
        os.path.dirname(cfg["results"]["summary_path"]),
    ]
    for d in dirs:
        if d:
            os.makedirs(d, exist_ok=True)
