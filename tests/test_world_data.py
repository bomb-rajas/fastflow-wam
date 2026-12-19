import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from fastflow_wam.world.dual_timestep import JointWAMNet

ROOT = Path(__file__).resolve().parents[1]
SVLA = ROOT / "data" / "svla_so101_pickplace"


def _load_script():
    spec = importlib.util.spec_from_file_location("wam_modes_compare", ROOT / "scripts" / "wam_modes_compare.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_synthetic_future_latent_is_horizon_mean_of_first_latent_dims():
    s = _load_script()
    d = s.make_synthetic_world(64, seed=0)
    expect = d["state"] + s.SYN_DISP * d["act"][:, :, :s.SYN_Z].mean(1)
    assert np.allclose(d["z1"], expect, atol=1e-6)
    assert d["z1"].shape == (64, s.SYN_Z)


def test_paired_bootstrap_ci_brackets_mean_and_is_deterministic():
    s = _load_script()
    rng = np.random.default_rng(0)
    diff = rng.normal(0.5, 1.0, size=300)
    clusters = np.repeat(np.arange(30), 10)
    lo, hi = s.paired_bootstrap_ci(diff, clusters, n_boot=2000, seed=1)
    assert lo < diff.mean() < hi
    assert (lo, hi) == s.paired_bootstrap_ci(diff, clusters, n_boot=2000, seed=1)
    assert s.paired_bootstrap_ci(np.full(20, 2.0), np.arange(20), n_boot=100, seed=0) == (2.0, 2.0)


def test_training_loop_reduces_dual_timestep_loss():
    s = _load_script()
    d = s.make_synthetic_world(512, seed=0)
    torch.manual_seed(0)
    net = JointWAMNet(obs_dim=4, Z=s.SYN_Z, H=s.SYN_H, D=7)
    losses = s.train_net(net, d, steps=300, seed=0)
    assert np.mean(losses[-50:]) < 0.8 * np.mean(losses[:50])


@pytest.mark.skipif(not (SVLA / "data").exists(), reason="svla_so101_pickplace not in data/")
def test_real_windows_future_state_is_h_steps_ahead():
    s = _load_script()
    H = 8
    w = s.load_windows(SVLA, H=H, split="train", seed=0)
    lsm = s.lerobot_state
    episodes = lsm._read_episodes(SVLA)
    first = lsm._split_episodes(len(episodes), 0.2, 0)["train"][0]  # position in episodes (= w["ep"] value)
    st = episodes[first][1]
    ns = lsm.train_norm_stats(SVLA)
    rows = np.flatnonzero(w["ep"] == first)
    assert len(rows) == len(st) - H  # last window dropped: its future index would leave the episode
    assert np.allclose(w["z1"][rows[0]], (st[H] - ns["state_mean"]) / ns["state_std"], atol=1e-5)
    assert np.allclose(w["state"][rows[3]], (st[3] - ns["state_mean"]) / ns["state_std"], atol=1e-5)
