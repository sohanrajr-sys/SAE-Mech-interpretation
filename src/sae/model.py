import torch
import torch.nn as nn


class SparseAutoencoder(nn.Module):
    def __init__(self, d_input: int, d_hidden: int, k: int = 32):
        super().__init__()
        self.d_input = d_input
        self.d_hidden = d_hidden
        self.k = k

        self.W_enc = nn.Linear(d_input, d_hidden, bias=True)
        self.W_dec = nn.Linear(d_hidden, d_input, bias=True)
        self.b_pre = nn.Parameter(torch.zeros(d_input))

        with torch.no_grad():
            nn.init.kaiming_uniform_(self.W_enc.weight)
            # Decoder columns start unit-norm
            self.W_dec.weight.data = nn.functional.normalize(self.W_dec.weight.data, dim=0)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        x_centered = x - self.b_pre
        pre_acts = self.W_enc(x_centered)
        # TopK: keep only the k largest positive activations
        topk = torch.topk(pre_acts, self.k, dim=-1)
        acts = torch.zeros_like(pre_acts)
        acts.scatter_(-1, topk.indices, torch.relu(topk.values))
        return acts

    def decode(self, acts: torch.Tensor) -> torch.Tensor:
        return self.W_dec(acts) + self.b_pre

    def forward(self, x: torch.Tensor):
        acts = self.encode(x)
        recon = self.decode(acts)
        return recon, acts

    @torch.no_grad()
    def normalize_decoder(self):
        """Keep decoder columns unit-norm after each optimizer step."""
        self.W_dec.weight.data = nn.functional.normalize(self.W_dec.weight.data, dim=0)

    def get_feature_directions(self) -> torch.Tensor:
        """Returns decoder weight matrix [d_hidden, d_input] — each row is a feature direction."""
        return self.W_dec.weight.T.detach()
