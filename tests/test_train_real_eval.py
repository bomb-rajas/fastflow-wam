import importlib.util
from pathlib import Path

import torch

from fastflow_wam.data.lerobot_state import D_MAX

H = 8


def _load_train_real():
    path = Path(__file__).resolve().parents[1] / "scripts" / "train_real.py"
    spec = importlib.util.spec_from_file_location("train_real", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class _Recorder:
    """Stands in for a head: records the obs it was asked to score, returns zeros."""

    def __init__(self):
        self.seen = None

    def sample(self, obs, mask, emb, steps=1):
        self.seen = obs
        return torch.zeros(obs.shape[0], H, D_MAX)


def test_evaluate_scores_each_head_on_its_own_obs():
    tr = _load_train_real()
    n = 6
    flow_obs, l2_obs = torch.zeros(n, 3), torch.ones(n, 3)  # distinct encoder outputs per head
    act, mask, emb = torch.zeros(n, H, D_MAX), torch.ones(n, D_MAX), torch.zeros(n, dtype=torch.long)
    f, l = _Recorder(), _Recorder()
    tr.evaluate(f, l, flow_obs, l2_obs, act, mask, emb, act_dim=2)
    assert torch.equal(l.seen, l2_obs)  # L2 must not be scored with the flow head's encoder output
    assert f.seen.shape[0] == n * tr.K  # flow draws are repeated K times per observation


def test_run_seed_dit_and_l2_only_heads_run_on_synthetic_state():
    import argparse
    import numpy as np
    tr = _load_train_real()
    g = torch.Generator().manual_seed(0)

    def split(n):
        return {"obs": torch.randn(n, 6, generator=g), "act": torch.randn(n, H, D_MAX, generator=g) * 0.5,
                "mask": torch.ones(n, D_MAX, dtype=torch.bool), "emb": torch.zeros(n, dtype=torch.long), "n_windows": n}

    data = {"train": split(64), "val": split(16)}
    for head in ("dit", "l2"):
        args = argparse.Namespace(dataset="svla_so101_pickplace", obs="state", head=head, img_size=64, budget_s=1e9)
        out = tr.run_seed(0, data, args, steps_cap=3)
        assert out["steps_run"]["L2"][0] == 3
        assert np.isfinite(out["res"]["l2"])
        if head == "dit":
            assert out["steps_run"]["flow"][0] == 3 and np.isfinite(out["res"]["flow_mean_k"])
        else:
            assert "flow" not in out["steps_run"] and "flow_mean_k" not in out["res"]


def test_train_stops_at_budget_s_and_steps_cap():
    tr = _load_train_real()
    class Head(torch.nn.Module):  # stub with the loss(obs, act, mask, emb) interface train() calls
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.zeros(1))

        def loss(self, obs, act, mask, emb):
            return ((self.w + obs.sum()) ** 2).mean()

    head = Head()
    obs_fn = lambda idx: torch.zeros(len(idx), 3)  # noqa: E731
    act, mask, emb = torch.zeros(8, H, D_MAX), torch.ones(8, D_MAX), torch.zeros(8, dtype=torch.long)
    params = list(head.parameters())
    assert tr.train(head, obs_fn, act, mask, emb, 8, params, steps=5, budget_s=0.0)[0] == 0  # guard checked first
    assert tr.train(head, obs_fn, act, mask, emb, 8, params, steps=5, budget_s=1e9)[0] == 5
