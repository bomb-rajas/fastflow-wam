"""Small AdaLN-Zero DiT velocity net over the H steps of an action chunk (tokens = chunk steps)."""
import torch
import torch.nn.functional as F
from torch import nn

from fastflow_wam.models.conditioner import EmbodimentConditioner
from fastflow_wam.models.heads import FlowMatchingHead
from fastflow_wam.primitives.attention import MHA
from fastflow_wam.primitives.embeddings import sinusoidal_embedding


def _modulate(x, shift, scale):
    return x * (1 + scale) + shift


class DiTBlock(nn.Module):
    """Pre-norm self-attention + MLP; AdaLN-Zero gates are zero-initialised so the block is the identity."""

    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, elementwise_affine=False)
        self.attn = MHA(dim, heads, causal=False)
        self.norm2 = nn.LayerNorm(dim, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.SiLU(), nn.Linear(4 * dim, dim))
        self.ada = nn.Linear(dim, 6 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

    def forward(self, x, c):
        """x [B,T,dim], c [B,dim] -> [B,T,dim]."""
        s1, sc1, g1, s2, sc2, g2 = self.ada(F.silu(c))[:, None].chunk(6, dim=-1)
        x = x + g1 * self.attn(_modulate(self.norm1(x), s1, sc1))[0]
        return x + g2 * self.mlp(_modulate(self.norm2(x), s2, sc2))


class DiTVelocity(nn.Module):
    """Same call signature as ChunkMLP: forward(x, t, obs, emb, mask) -> [B,H,D]; inactive dims zeroed."""

    def __init__(self, obs_dim: int, H: int, D: int, n_emb: int = 2, dim: int = 128, depth: int = 2,
                 heads: int = 4, t_dim: int = 32):
        super().__init__()
        self.H, self.D, self.t_dim = H, D, t_dim
        self.in_proj = nn.Linear(D, dim)
        self.t_enc = nn.Linear(t_dim, dim)
        self.obs_enc = nn.Linear(obs_dim, dim)
        self.cond = EmbodimentConditioner(n_emb, dim)
        self.blocks = nn.ModuleList(DiTBlock(dim, heads) for _ in range(depth))
        self.final_norm = nn.LayerNorm(dim, elementwise_affine=False)
        self.final_ada = nn.Linear(dim, 2 * dim)
        self.out = nn.Linear(dim, D)
        for layer in (self.final_ada, self.out):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, t, obs, emb, mask):
        m = mask[:, None, :].to(x.dtype)
        c = self.t_enc(sinusoidal_embedding(t, self.t_dim)) + self.cond(self.obs_enc(obs), emb)
        h = self.in_proj(x * m)
        for blk in self.blocks:
            h = blk(h, c)
        shift, scale = self.final_ada(F.silu(c))[:, None].chunk(2, dim=-1)
        return self.out(_modulate(self.final_norm(h), shift, scale)) * m


class DiTFlowHead(FlowMatchingHead):
    """Flow matching (same loss and Euler sampler) with the DiT velocity net in place of ChunkMLP."""

    def __init__(self, obs_dim: int, H: int, D: int, n_emb: int = 2, **dit_kwargs):
        super().__init__(obs_dim, H, D, n_emb, hidden=8)  # the ChunkMLP built here is replaced below
        self.net = DiTVelocity(obs_dim, H, D, n_emb, **dit_kwargs)
