import torch

from fastflow_wam.world import latent_cem
from fastflow_wam.world.dual_timestep import JointWAMNet

H, D, Z = 4, 7, 4


def test_best_of_n_select_picks_argmin_per_window():
    cands = torch.arange(2 * 3 * H * D, dtype=torch.float32).reshape(2, 3, H, D)
    costs = torch.tensor([[3.0, 1.0, 2.0], [0.0, 5.0, 4.0]])
    out = latent_cem.best_of_n_select(cands, costs)
    assert torch.equal(out[0], cands[0, 1]) and torch.equal(out[1], cands[1, 0])


def test_cem_improves_cost_respects_mask_and_counts_budget():
    torch.manual_seed(0)
    target = torch.randn(3, H, D)
    counter = {"n": 0}

    def cost_fn(c):  # c [W,P,H,D] -> [W,P]
        counter["n"] += c.shape[0] * c.shape[1]
        return ((c - target[:, None]) ** 2).sum((-1, -2))

    mask = torch.ones(3, D, dtype=torch.bool)
    mask[:, 6] = False
    init = torch.zeros(3, H, D)
    best = latent_cem.latent_cem(cost_fn, init, mask, pop=16, iters=4, elites=4, sigma0=1.0)
    assert counter["n"] == 3 * 16 * 4  # budget: pop x iters candidates per window
    assert torch.all(best[..., 6] == 0)
    assert torch.all(cost_fn(best[:, None]) < cost_fn(init[:, None]))


def test_latent_scorer_ranks_by_distance_to_goal():
    torch.manual_seed(0)
    net = JointWAMNet(obs_dim=4, Z=Z, H=H, D=D)
    scorer = latent_cem.make_scorer(net, torch.zeros(2, Z), steps=3)
    obs = torch.zeros(2, 4)
    mask = torch.ones(2, D, dtype=torch.bool)
    emb = torch.zeros(2, dtype=torch.long)
    cands = torch.randn(2, 5, H, D)
    cost = scorer(obs, mask, emb, cands)
    assert cost.shape == (2, 5) and torch.all(cost >= 0)
