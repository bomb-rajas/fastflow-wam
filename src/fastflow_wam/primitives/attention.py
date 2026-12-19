"""Multi-head attention with rotary position embeddings (RoPE) and a functional KV cache."""
import torch
import torch.nn.functional as F
from torch import nn


def rope_cos_sin(positions: torch.Tensor, dim: int, base: float = 10000.0):
    """positions [T] (absolute) -> cos, sin each [T, dim]; dim must be even (half-split convention)."""
    half = dim // 2
    freqs = base ** (-torch.arange(half, dtype=torch.float32) / half)
    ang = positions.float()[:, None] * freqs[None, :]
    ang = torch.cat([ang, ang], dim=-1)
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [..., T, dim]; cos/sin [T, dim]."""
    half = x.shape[-1] // 2
    rotated = torch.cat([-x[..., half:], x[..., :half]], dim=-1)
    return x * cos + rotated * sin


class MHA(nn.Module):
    """Self-attention. forward(x, kv) -> (y, kv_new); kv is (k, v) [B, heads, P, dh] or None.

    Queries at absolute positions P..P+T-1 attend to keys j <= their own position (causal),
    so a cached token-by-token decode equals the full forward pass.
    """

    def __init__(self, dim: int, heads: int, causal: bool = True):
        super().__init__()
        assert dim % heads == 0 and (dim // heads) % 2 == 0, "head dim must be even for RoPE"
        self.heads, self.dh, self.causal = heads, dim // heads, causal
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor, kv=None):
        B, T, _ = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.heads, self.dh).permute(2, 0, 3, 1, 4)
        past = 0 if kv is None else kv[0].shape[2]
        cos, sin = rope_cos_sin(torch.arange(past, past + T), self.dh)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if kv is not None:
            k, v = torch.cat([kv[0], k], dim=2), torch.cat([kv[1], v], dim=2)
        mask = None
        if self.causal:
            mask = torch.arange(past, past + T)[:, None] >= torch.arange(past + T)[None, :]
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        return self.proj(y.transpose(1, 2).reshape(B, T, -1)), (k, v)
