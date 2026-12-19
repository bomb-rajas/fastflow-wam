"""Test-time selection over candidate action chunks, scored by the latent forward model (mode D) toward a goal latent.

Goal-conditioned (V-JEPA 2-AC style): z_goal is the future latent the chosen chunk should reach. The eval script
passes the demonstration's own future state, so selection is goal-privileged; see README.
"""
import torch

from fastflow_wam.world.modes import mode_d_forward


def best_of_n_select(cands: torch.Tensor, costs: torch.Tensor) -> torch.Tensor:
    """cands [W,N,H,D], costs [W,N] (lower is better) -> [W,H,D], the argmin candidate of each window."""
    idx = costs.argmin(1)
    return cands[torch.arange(cands.shape[0]), idx]


def make_scorer(net, z_goal: torch.Tensor, steps: int = 16):
    """-> scorer(obs [W,...], mask [W,D], emb [W], cands [W,P,H,D]) -> squared latent distance to z_goal [W,P]."""

    def scorer(obs, mask, emb, cands):
        W, P = cands.shape[:2]
        rep = lambda x: x.repeat_interleave(P, 0)  # noqa: E731  (window-major, matches cands.flatten(0,1))
        z_hat = mode_d_forward(net, rep(obs), cands.flatten(0, 1), rep(mask), rep(emb), steps)
        return ((z_hat - rep(z_goal)) ** 2).sum(-1).view(W, P)

    return scorer


@torch.no_grad()
def latent_cem(cost_fn, init: torch.Tensor, mask: torch.Tensor, pop: int = 8, iters: int = 2, elites: int = 2,
               sigma0: float = 0.5) -> torch.Tensor:
    """CEM over masked action chunks, one Gaussian per window starting at `init` [W,H,D] (the policy draw).

    cost_fn: [W,P,H,D] -> [W,P]. Budget: pop * iters scored candidates per window (init is not scored).
    Returns the lowest-cost candidate seen in any iteration, [W,H,D].
    """
    W, H, D = init.shape
    m = mask[:, None, :].to(init.dtype)  # [W,1,D]
    mu, sig = init.clone(), torch.full_like(init, sigma0) * m
    best, best_cost = init.clone(), torch.full((W,), float("inf"), dtype=init.dtype)
    rows = torch.arange(W)
    for _ in range(iters):
        c = mu[:, None] + sig[:, None] * torch.randn(W, pop, H, D, dtype=init.dtype) * m[:, None]
        cost = cost_fn(c)
        cb, ib = cost.min(1)
        better = cb < best_cost
        best = torch.where(better[:, None, None], c[rows, ib], best)
        best_cost = torch.where(better, cb, best_cost)
        ce = c[rows[:, None], cost.topk(elites, dim=1, largest=False).indices]  # [W,E,H,D]
        mu = ce.mean(1) * m
        sig = (ce.std(1, unbiased=False).clamp_min(1e-3)) * m
    return best
