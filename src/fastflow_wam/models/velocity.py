import torch
from torch import nn

from fastflow_wam.models.conditioner import EmbodimentConditioner
from fastflow_wam.primitives.embeddings import sinusoidal_embedding


class ChunkMLP(nn.Module):
    """Conditional MLP over a flattened action chunk. Inactive dims are zeroed on input and output."""

    def __init__(self, obs_dim: int, H: int, D: int, n_emb: int = 2, hidden: int = 256, t_dim: int = 32):
        super().__init__()
        self.H, self.D, self.t_dim = H, D, t_dim
        self.x_enc = nn.Linear(H * D, hidden)
        self.t_enc = nn.Linear(t_dim, hidden)
        self.obs_enc = nn.Linear(obs_dim, hidden)
        self.cond = EmbodimentConditioner(n_emb, hidden)
        self.out = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, H * D))

    def forward(self, x, t, obs, emb, mask):
        """x [B,H,D], t [B], obs [B,obs_dim], emb [B] long, mask [B,D] bool -> [B,H,D]."""
        m = mask[:, None, :].to(x.dtype)
        h = (
            self.x_enc((x * m).flatten(1))
            + self.t_enc(sinusoidal_embedding(t, self.t_dim))
            + self.cond(self.obs_enc(obs), emb)
        )
        return self.out(h).view(-1, self.H, self.D) * m
