"""One network, two streams: action chunk and future latent, each with its own flow time.

Convention (same as models/heads.py): t = 0 is pure noise, t = 1 is clean, x_t = (1-t) x0 + t x1, target x1 - x0.
So "action fully noised" is t_a = 0 here (the spec's t_action = 1.0 under the opposite convention).
Setting t_a = 0 with the action loss off lets action-free demonstrations train the latent stream alone.
"""
import torch
from torch import nn

from fastflow_wam.primitives.embeddings import sinusoidal_embedding
from fastflow_wam.models.conditioner import EmbodimentConditioner


class JointWAMNet(nn.Module):
    """forward(a_t [B,H,D], t_a [B], z_t [B,Z], t_v [B], obs [B,obs_dim], emb [B], mask [B,D]) -> (v_a, v_z)."""

    def __init__(self, obs_dim: int, Z: int, H: int, D: int, n_emb: int = 2, hidden: int = 256, t_dim: int = 32):
        super().__init__()
        self.H, self.D, self.Z, self.t_dim = H, D, Z, t_dim
        self.a_in = nn.Linear(H * D, hidden)
        self.z_in = nn.Linear(Z, hidden)
        self.ta_in = nn.Linear(t_dim, hidden)
        self.tv_in = nn.Linear(t_dim, hidden)
        self.obs_in = nn.Linear(obs_dim, hidden)
        self.cond = EmbodimentConditioner(n_emb, hidden)
        self.trunk = nn.Sequential(nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU())
        self.a_out = nn.Linear(hidden, H * D)
        self.z_out = nn.Linear(hidden, Z)

    def forward(self, a_t, t_a, z_t, t_v, obs, emb, mask):
        m = mask[:, None, :].to(a_t.dtype)
        h = (self.a_in((a_t * m).flatten(1)) + self.z_in(z_t)
             + self.ta_in(sinusoidal_embedding(t_a, self.t_dim)) + self.tv_in(sinusoidal_embedding(t_v, self.t_dim))
             + self.obs_in(obs))
        h = self.trunk(self.cond(h, emb))
        return self.a_out(h).view(-1, self.H, self.D) * m, self.z_out(h)


def sample_t(n: int, p_end: float = 0.3, device=None) -> torch.Tensor:
    """Logit-normal flow times; with prob p_end the time is an endpoint (0 or 1), so t=0 and t=1 are both trained."""
    t = torch.sigmoid(torch.randn(n, device=device))
    end = (torch.rand(n, device=device) < p_end).float()
    coin = (torch.rand(n, device=device) < 0.5).float()
    return end * coin + (1 - end) * t


def dual_timestep_loss(net, obs, act, z1, mask, emb, act_valid, p_end: float = 0.3, tied_t: bool = False):
    """Independent t_a, t_v per sample. tied_t=True (ablation): t_v = t_a, one shared noise level per sample.
    Samples with act_valid=False are action-free: t_a forced to 0, no action loss; with tied_t the latent keeps the shared t.

    Returns (total, action_loss, latent_loss); total = action_loss + latent_loss.
    """
    B = obs.shape[0]
    m = mask[:, None, :].to(act.dtype)
    a1, a0 = act * m, torch.randn_like(act) * m
    z0 = torch.randn_like(z1)
    t0 = sample_t(B, p_end, obs.device)  # drawn first so tied_t keeps the same RNG order as the independent path
    ta = t0 * act_valid.to(act.dtype)
    tv = t0 if tied_t else sample_t(B, p_end, obs.device)
    a_t = (1 - ta)[:, None, None] * a0 + ta[:, None, None] * a1
    z_t = (1 - tv)[:, None] * z0 + tv[:, None] * z1
    va, vz = net(a_t, ta, z_t, tv, obs, emb, mask)
    w = act_valid.to(act.dtype)[:, None, None] * m
    la = (((va - (a1 - a0)) ** 2) * w).sum() / w.expand_as(va).sum().clamp_min(1)
    lz = ((vz - (z1 - z0)) ** 2).mean()
    return la + lz, la, lz
