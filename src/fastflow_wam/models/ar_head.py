"""Autoregressive discrete action-token head: uniform bins, causal transformer over the flattened H*D chunk."""
import torch
import torch.nn.functional as F
from torch import nn

from fastflow_wam.models.conditioner import EmbodimentConditioner
from fastflow_wam.primitives.attention import MHA


class _Block(nn.Module):
    def __init__(self, dim: int, heads: int):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.attn = MHA(dim, heads, causal=True)
        self.mlp = nn.Sequential(nn.Linear(dim, 4 * dim), nn.SiLU(), nn.Linear(4 * dim, dim))

    def forward(self, x, kv=None):
        a, kv = self.attn(self.n1(x), kv)
        x = x + a
        return x + self.mlp(self.n2(x)), kv


class ARTokenHead(nn.Module):
    """Token j of the flattened chunk (row-major h*D+d) is one bin of one active dim.

    Input at position 0 is the observation+embodiment token; position j>0 is the embedding of token j-1.
    Inactive dims use pad id n_bins on the input side and are excluded from the loss and zeroed on output.
    """

    def __init__(self, obs_dim: int, H: int, D: int, n_emb: int = 2, dim: int = 32, depth: int = 2,
                 heads: int = 2, n_bins: int = 256, lo: float = -1.5, hi: float = 1.5):
        super().__init__()
        self.H, self.D, self.N = H, D, H * D
        self.n_bins, self.lo, self.hi = n_bins, lo, hi
        self.obs_enc = nn.Linear(obs_dim, dim)
        self.cond = EmbodimentConditioner(n_emb, dim)
        self.tok = nn.Embedding(n_bins + 1, dim)  # index n_bins = pad
        self.blocks = nn.ModuleList(_Block(dim, heads) for _ in range(depth))
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_bins)

    def tokenize(self, action, mask):
        """action [B,H,D], mask [B,D] bool -> ids [B,N] long; inactive positions get pad id n_bins."""
        flat = mask[:, None, :].expand_as(action).reshape(action.shape[0], self.N)
        w = (self.hi - self.lo) / self.n_bins
        bins = ((action.clamp(self.lo, self.hi) - self.lo) / w).floor().clamp(0, self.n_bins - 1).long()
        return torch.where(flat, bins.reshape(-1, self.N), torch.full_like(bins.reshape(-1, self.N), self.n_bins))

    def detokenize(self, ids, mask):
        """ids [B,N] (pad id allowed) -> bin centres [B,H,D]; inactive dims are exactly 0."""
        w = (self.hi - self.lo) / self.n_bins
        flat = mask[:, None, :].expand(ids.shape[0], self.H, self.D).reshape(-1, self.N)
        vals = self.lo + (ids.clamp_max(self.n_bins - 1).float() + 0.5) * w
        return torch.where(flat, vals, torch.zeros_like(vals)).view(-1, self.H, self.D)

    def _obs_token(self, obs, emb):
        return self.cond(self.obs_enc(obs), emb)

    def prefix_inputs(self, obs, emb, ids):
        """Teacher-forcing inputs [B,N,dim]: obs token, then embeddings of ids[:, :-1]."""
        return torch.cat([self._obs_token(obs, emb)[:, None], self.tok(ids[:, :-1])], dim=1)

    def _run(self, x, caches):
        caches = caches or [None] * len(self.blocks)
        new = []
        for blk, kv in zip(self.blocks, caches):
            x, kv = blk(x, kv)
            new.append(kv)
        return self.head(self.norm(x)), new

    def loss(self, obs, action, mask, emb):
        ids = self.tokenize(action, mask)
        logits, _ = self._run(self.prefix_inputs(obs, emb, ids), None)
        active = (ids < self.n_bins).float()
        ce = F.cross_entropy(logits.reshape(-1, self.n_bins), ids.clamp_max(self.n_bins - 1).reshape(-1),
                             reduction="none").view_as(active)
        return (ce * active).sum() / active.sum().clamp_min(1)

    @torch.no_grad()
    def sample(self, obs, mask, emb, steps=None):
        """Categorical sampling token by token with a KV cache (steps is ignored: N forward steps)."""
        B = obs.shape[0]
        flat = mask[:, None, :].expand(B, self.H, self.D).reshape(B, self.N)
        ids = torch.full((B, self.N), self.n_bins, dtype=torch.long, device=obs.device)
        cur, caches = self._obs_token(obs, emb)[:, None], None
        for j in range(self.N):
            logits, caches = self._run(cur, caches)
            draw = torch.multinomial(F.softmax(logits[:, -1], dim=-1), 1).squeeze(1)
            ids[:, j] = torch.where(flat[:, j], draw, torch.full_like(draw, self.n_bins))
            cur = self.tok(ids[:, j : j + 1])
        return self.detokenize(ids, mask)
