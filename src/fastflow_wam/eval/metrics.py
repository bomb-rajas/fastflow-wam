import math

import numpy as np


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        raise ValueError("n must be positive")
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return max(0.0, centre - half), min(1.0, centre + half)


def mode_coverage(samples: np.ndarray, modes: np.ndarray, mask: np.ndarray, tol: float) -> dict:
    """samples [E,K,H,D], modes [E,2,H,D], mask [E,D] (active dims).

    Distance is the RMS error over active elements. coverage = mean over observations of the
    fraction of the two modes hit by at least one sample within tol.
    obs_ok = observations whose K draws are ALL within tol of some mode (the unit for Wilson CIs,
    since draws of one observation are clustered and not independent).
    """
    m = mask.astype(float)[:, None, None, :]  # [E,1,1,D]
    sq = ((samples[:, :, None] - modes[:, None]) ** 2) * m[:, :, None]  # [E,K,2,H,D]
    n_el = samples.shape[2] * mask.sum(-1)  # [E]
    dist = np.sqrt(sq.sum(axis=(3, 4)) / n_el[:, None, None])  # [E,K,2]
    hit = (dist < tol).any(axis=1)  # [E,2]
    nearest = dist.min(-1)  # [E,K]
    return {
        "coverage": float(hit.mean()),
        "mean_nearest_dist": float(nearest.mean()),
        "obs_ok_k": int((nearest < tol).all(axis=1).sum()),
        "obs_n": int(nearest.shape[0]),
    }


def draw_rmse(samples: np.ndarray, gt: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per-draw RMSE over active elements: samples [N,K,H,D], gt [N,H,D], mask [N,D] bool -> [N,K]."""
    m = mask.astype(float)[:, None, None, :]
    se = ((samples - gt[:, None]) ** 2) * m
    n_el = gt.shape[1] * mask.sum(-1)
    return np.sqrt(se.sum(axis=(2, 3)) / n_el[:, None])
