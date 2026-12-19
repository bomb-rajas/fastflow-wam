"""DDPM epsilon-prediction head with a DDIM sampler (eta=1 is ancestral DDPM, eta=0 deterministic)."""
import torch
from torch import nn

from fastflow_wam.models.heads import _masked_mean
from fastflow_wam.models.velocity import ChunkMLP


class DDPMHead(nn.Module):
    def __init__(self, obs_dim: int, H: int, D: int, n_emb: int = 2, hidden: int = 256, T: int = 100,
                 beta_start: float = 1e-4, beta_end: float = 0.02):
        super().__init__()
        self.H, self.D, self.T = H, D, T
        self.net = ChunkMLP(obs_dim, H, D, n_emb, hidden)
        # shortcut: linear beta schedule with T=100 (Ho et al. 2020), not tuned, upgrade path: cosine schedule.
        betas = torch.linspace(beta_start, beta_end, T, dtype=torch.float64)
        self.register_buffer("betas", betas.float())
        self.register_buffer("abar", torch.cumprod(1 - betas, 0).float())

    def _eps(self, x, k, obs, mask, emb):
        t = k.to(x.dtype) / self.T  # ChunkMLP takes t in [0, 1)
        return self.net(x, t, obs, emb, mask)

    def loss(self, obs, action, mask, emb):
        m = mask[:, None, :].to(action.dtype)
        x0 = action * m
        k = torch.randint(0, self.T, (x0.shape[0],), device=action.device)
        eps = torch.randn_like(x0) * m
        a = self.abar[k].view(-1, 1, 1)
        x_t = a.sqrt() * x0 + (1 - a).sqrt() * eps
        return _masked_mean((self._eps(x_t, k, obs, mask, emb) - eps) ** 2, m)

    @torch.no_grad()
    def sample(self, obs, mask, emb, steps: int = None, eta: float = 1.0):
        """DDIM update (Song et al. 2021, eq. 12) over `steps` evenly spaced timesteps of the T-step schedule."""
        m = mask[:, None, :].to(obs.dtype)
        ks = torch.linspace(self.T - 1, 0, steps or self.T).round().long().tolist()
        x = torch.randn(obs.shape[0], self.H, self.D, dtype=obs.dtype, device=obs.device) * m
        one = torch.ones((), dtype=obs.dtype, device=obs.device)
        for i, k in enumerate(ks):
            a = self.abar[k]
            a_prev = self.abar[ks[i + 1]] if i + 1 < len(ks) else one
            eps = self._eps(x, torch.full((obs.shape[0],), k, device=obs.device), obs, mask, emb)
            x0_hat = (x - (1 - a).sqrt() * eps) / a.sqrt()
            sigma = eta * ((1 - a_prev) / (1 - a) * (1 - a / a_prev)).clamp_min(0).sqrt()
            noise = torch.randn_like(x) * m if eta > 0 and i + 1 < len(ks) else torch.zeros_like(x)
            x = a_prev.sqrt() * x0_hat + (1 - a_prev - sigma**2).clamp_min(0).sqrt() * eps + sigma * noise
        return x * m
