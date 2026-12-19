"""Multimodality of a sampler's draws for each observation, calibrated against a matched-spread Gaussian.

Why not a kNN check on the data: neighbouring observations also differ in their (smooth) action trend, which the
2-means split picks up as fake modes (measured: the unimodal control scored as high as the bimodal one).
"""
import numpy as np


def two_means_gain(x: np.ndarray, iters: int = 20) -> float:
    """x [n,d]. Fraction of the total scatter removed by the best 2-means split (deterministic Lloyd).

    0 = a split does not help (unimodal-like); near 1 = two tight, well-separated clusters.
    Init: the two mutually farthest points. Degenerate (zero scatter) -> 0.
    """
    x = np.asarray(x, dtype=np.float64)
    sse1 = ((x - x.mean(0)) ** 2).sum()
    if sse1 <= 1e-12:
        return 0.0
    i = int(np.argmax(((x - x.mean(0)) ** 2).sum(1)))
    j = int(np.argmax(((x - x[i]) ** 2).sum(1)))
    c = np.stack([x[i], x[j]])
    for _ in range(iters):
        lab = ((x[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        for k in (0, 1):
            if np.any(lab == k):
                c[k] = x[lab == k].mean(0)
    sse2 = sum(((x[lab == k] - c[k]) ** 2).sum() for k in (0, 1) if np.any(lab == k))
    return float(max(0.0, 1.0 - sse2 / sse1))


def draw_split_excess(samples: np.ndarray, seed: int = 0, act_dim: int | None = None) -> dict:
    """samples [n,K,H,D] (K draws per observation). act_dim: score only the first act_dim dims (padded dims are junk).

    For each observation: 2-means gain of its K draws, minus the same statistic for K draws from a Gaussian with the
    same mean and the same (per-observation) std. Excess > 0 means the draws split into clusters more than a
    unimodal cloud of the same spread would. Returns medians and the per-observation excess.
    """
    if act_dim is not None:
        samples = samples[..., :act_dim]
    n, K = samples.shape[:2]
    flat = samples.reshape(n, K, -1).astype(np.float64)
    mu = flat.mean(1, keepdims=True)
    sig = np.sqrt(((flat - mu) ** 2).mean((1, 2), keepdims=True))
    gauss = mu + sig * np.random.default_rng(seed).normal(size=flat.shape)
    flow_g = np.array([two_means_gain(flat[i]) for i in range(n)])
    null_g = np.array([two_means_gain(gauss[i]) for i in range(n)])
    excess = flow_g - null_g
    return {"flow_gain": float(np.median(flow_g)), "gauss_gain": float(np.median(null_g)),
            "excess_median": float(np.median(excess)), "excess": excess}
