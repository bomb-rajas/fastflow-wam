import numpy as np

from fastflow_wam.eval.multimodal import draw_split_excess, two_means_gain


def test_two_means_gain_separates_bimodal_from_unimodal():
    rng = np.random.default_rng(0)
    base = rng.normal(size=(1, 48))
    bi = np.concatenate([base + 0.05 * rng.normal(size=(40, 48)), -base + 0.05 * rng.normal(size=(40, 48))])
    uni = base + 0.05 * rng.normal(size=(80, 48))
    assert two_means_gain(bi) > 0.9
    assert two_means_gain(bi) > two_means_gain(uni) + 0.3


def test_two_means_gain_zero_variance_is_zero():
    assert two_means_gain(np.ones((10, 4))) == 0.0


def test_draw_excess_controls_bimodal_positive_unimodal_near_zero():
    rng = np.random.default_rng(0)
    n, K, H, D = 300, 8, 4, 7
    base = np.abs(rng.normal(size=(n, 1, H, D))) + 0.6
    coin = rng.integers(0, 2, size=(n, K, 1, 1)) * 2 - 1
    bimodal = base * coin + rng.normal(0, 0.02, size=(n, K, H, D))
    unimodal = base + rng.normal(0, 0.02, size=(n, K, H, D))
    eb = draw_split_excess(bimodal)
    eu = draw_split_excess(unimodal)
    assert eb["excess_median"] > 0.5
    assert abs(eu["excess_median"]) < 0.1
    assert eb["excess"].shape == (n,)
    assert draw_split_excess(bimodal, seed=0)["excess_median"] == eb["excess_median"]  # seeded, deterministic


def test_draw_excess_ignores_inactive_dims():
    rng = np.random.default_rng(0)
    n, K, H, D = 200, 8, 4, 7
    base = np.abs(rng.normal(size=(n, 1, H, 2))) + 0.6
    coin = rng.integers(0, 2, size=(n, K, 1, 1)) * 2 - 1
    x = np.zeros((n, K, H, D))
    x[..., :2] = base * coin + rng.normal(0, 0.02, size=(n, K, H, 2))
    junk = x.copy()
    junk[..., 2:] = rng.normal(0, 100.0, size=(n, K, H, D - 2))
    assert draw_split_excess(x, act_dim=2)["excess_median"] == draw_split_excess(junk, act_dim=2)["excess_median"]
    assert draw_split_excess(x)["excess_median"] != draw_split_excess(junk)["excess_median"]  # junk does matter unsliced
