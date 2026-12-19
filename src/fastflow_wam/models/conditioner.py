import torch
from torch import nn


class EmbodimentConditioner(nn.Module):
    """Learned per-embodiment embedding added to the observation embedding."""

    def __init__(self, n_emb: int, dim: int):
        super().__init__()
        self.table = nn.Embedding(n_emb, dim)

    def forward(self, obs_emb: torch.Tensor, emb_id: torch.Tensor) -> torch.Tensor:
        return obs_emb + self.table(emb_id)
