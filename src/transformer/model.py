import torch
from transformer_lens import HookedTransformer, HookedTransformerConfig


def create_model(cfg: dict) -> HookedTransformer:
    """Create a 2-layer GPT-style transformer via TransformerLens."""
    tc = cfg["transformer"]
    model_cfg = HookedTransformerConfig(
        n_layers=tc["n_layers"],
        d_model=tc["d_model"],
        d_head=tc["d_head"],
        n_heads=tc["n_heads"],
        d_mlp=tc["d_mlp"],
        d_vocab=tc["d_vocab"],
        n_ctx=tc["n_ctx"],
        act_fn=tc["act_fn"],
        normalization_type=tc["normalization_type"],
        attn_only=False,
        seed=42,
    )
    return HookedTransformer(model_cfg)


def load_model(cfg: dict, checkpoint_path: str, device: torch.device) -> HookedTransformer:
    model = create_model(cfg)
    state = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model
