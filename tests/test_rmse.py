import numpy as np

from fastflow_wam.eval.metrics import draw_rmse


def test_draw_rmse_ignores_inactive_dims_and_is_exact():
    N, K, H, D = 2, 3, 4, 7
    rng = np.random.default_rng(0)
    gt = rng.normal(size=(N, H, D))
    mask = np.zeros((N, D), bool)
    mask[:, :6] = True
    samples = np.repeat(gt[:, None], K, axis=1)
    samples[..., :6] += 0.5          # constant error 0.5 on the 6 active dims
    samples[..., 6] += 1e6           # huge error on the inactive dim must not count
    r = draw_rmse(samples, gt, mask)
    assert r.shape == (N, K)
    assert np.allclose(r, 0.5)
    assert np.allclose(draw_rmse(np.repeat(gt[:, None], K, 1), gt, mask), 0.0)
