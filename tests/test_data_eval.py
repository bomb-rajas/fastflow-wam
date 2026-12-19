import numpy as np
import pytest

from fastflow_wam.data.synthetic import make_dataset, bimodal_modes
from fastflow_wam.eval.metrics import wilson_ci, mode_coverage


def test_wilson_known_value():
    lo, hi = wilson_ci(50, 100)
    assert lo == pytest.approx(0.404, abs=1e-3)
    assert hi == pytest.approx(0.596, abs=1e-3)


def test_wilson_bounds_and_edges():
    lo, hi = wilson_ci(0, 10)
    assert lo == 0.0 and 0 < hi < 0.35
    lo, hi = wilson_ci(10, 10)
    assert 0.65 < lo < 1.0 and hi == pytest.approx(1.0)


def test_dataset_shapes_and_mask_both_embodiments():
    d = make_dataset(200, seed=0)
    assert d["obs"].shape == (200, 4)
    assert d["action"].shape == (200, 4, 7)
    assert d["mask"].shape == (200, 7) and d["mask"].dtype == bool
    assert d["emb_id"].shape == (200,)
    e0 = d["emb_id"] == 0
    e1 = d["emb_id"] == 1
    assert e0.any() and e1.any()
    assert np.all(d["mask"][e0].sum(1) == 6) and not d["mask"][e0][:, 6].any()
    assert np.all(d["mask"][e1].sum(1) == 7)
    assert np.all(d["action"][~np.broadcast_to(d["mask"][:, None, :], d["action"].shape)] == 0)


def test_dataset_deterministic():
    a = make_dataset(50, seed=3)
    b = make_dataset(50, seed=3)
    for k in a:
        assert np.array_equal(a[k], b[k])


def test_bimodal_modes_are_symmetric():
    d = make_dataset(20, seed=1)
    modes = bimodal_modes(d["obs"], d["mask"])
    assert modes.shape == (20, 2, 4, 7)
    assert np.allclose(modes[:, 0], -modes[:, 1])


def test_mode_coverage_exact_and_far_samples():
    d = make_dataset(10, seed=2)
    modes = bimodal_modes(d["obs"], d["mask"])
    samples = np.stack([modes[:, 0], modes[:, 1]], axis=1)  # [E,K=2,H,D]
    cov = mode_coverage(samples, modes, d["mask"], tol=0.1)
    assert cov["coverage"] == 1.0
    assert cov["mean_nearest_dist"] == pytest.approx(0.0, abs=1e-7)
    far = np.zeros_like(samples)
    cov0 = mode_coverage(far, modes, d["mask"], tol=0.1)
    assert cov0["coverage"] == 0.0 and cov0["mean_nearest_dist"] > 0.1
