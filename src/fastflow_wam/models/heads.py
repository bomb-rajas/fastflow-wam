import torch
from torch import nn

from fastflow_wam.models.velocity import ChunkMLP


def fm_interpolate(x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor):
    """OT path: x_t = (1-t) x0 + t x1, target velocity u = x1 - x0. t: [B]."""
    tt = t.view(-1, 1, 1)
    return (1 - tt) * x0 + tt * x1, x1 - x0


def _masked_mean(se: torch.Tensor, m: torch.Tensor) -> torch.Tensor:
    return (se * m).sum() / m.expand_as(se).sum().clamp_min(1)


class FlowMatchingHead(nn.Module):
    def __init__(self, obs_dim: int, H: int, D: int, n_emb: int = 2, hidden: int = 256):
        super().__init__()
        self.H, self.D = H, D
        self.net = ChunkMLP(obs_dim, H, D, n_emb, hidden)

    def loss(self, obs, action, mask, emb):
        m = mask[:, None, :].to(action.dtype)
        x1 = action * m
        x0 = torch.randn_like(x1) * m
        t = torch.sigmoid(torch.randn(x1.shape[0], device=action.device))  # logit-normal t
        x_t, u = fm_interpolate(x0, x1, t)
        v = self.net(x_t, t, obs, emb, mask)
        return _masked_mean((v - u) ** 2, m)

    @torch.no_grad()
    def sample(self, obs, mask, emb, steps: int = 16):
        m = mask[:, None, :].to(obs.dtype)
        x = torch.randn(obs.shape[0], self.H, self.D, dtype=obs.dtype, device=obs.device) * m
        dt = 1.0 / steps
        for i in range(steps):
            t = torch.full((obs.shape[0],), i * dt, dtype=obs.dtype, device=obs.device)
            x = x + dt * self.net(x, t, obs, emb, mask)  # explicit Euler
        return x * m


class L2Head(nn.Module):
    """Direct regression of the action chunk; the network is called with zero x and t."""

    def __init__(self, obs_dim: int, H: int, D: int, n_emb: int = 2, hidden: int = 256):
        super().__init__()
        self.H, self.D = H, D
        self.net = ChunkMLP(obs_dim, H, D, n_emb, hidden)

    def _pred(self, obs, mask, emb):
        z = torch.zeros(obs.shape[0], self.H, self.D, dtype=obs.dtype, device=obs.device)
        return self.net(z, torch.zeros(obs.shape[0], dtype=obs.dtype, device=obs.device), obs, emb, mask)

    def loss(self, obs, action, mask, emb):
        m = mask[:, None, :].to(action.dtype)
        return _masked_mean((self._pred(obs, mask, emb) - action * m) ** 2, m)

    @torch.no_grad()
    def sample(self, obs, mask, emb, steps: int = 1):
        """steps is ignored (single forward pass); kept for a common sampler signature."""
        return self._pred(obs, mask, emb)
