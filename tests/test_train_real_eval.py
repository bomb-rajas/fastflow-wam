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
