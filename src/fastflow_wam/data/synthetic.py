"""Deterministic bimodal action chunks for two embodiments (6-DoF and 7-DoF, padded to D=7)."""
import numpy as np

H = 4
D_MAX = 7
OBS_DIM = 4
NOISE_STD = 0.02
_EMB_DOF = np.array([6, 7])  # embodiment 0 -> 6 active dims, embodiment 1 -> 7
_W = np.random.default_rng(1234).normal(size=(OBS_DIM, H * D_MAX)) / np.sqrt(OBS_DIM)


def emb_mask(emb_id: np.ndarray) -> np.ndarray:
    return np.arange(D_MAX)[None, :] < _EMB_DOF[emb_id][:, None]


def bimodal_modes(obs: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Returns [N, 2, H, D]: the two modes (+m, -m) of the action chunk given each observation."""
    base = (0.6 + 0.4 * np.tanh(obs @ _W)).reshape(-1, H, D_MAX) * mask[:, None, :]
    return np.stack([base, -base], axis=1)


def make_dataset(n: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    obs = rng.uniform(-1, 1, size=(n, OBS_DIM)).astype(np.float32)
    emb_id = rng.integers(0, 2, size=n)
    mask = emb_mask(emb_id)
    coin = rng.integers(0, 2, size=n) * 2 - 1  # which of the two modes this sample takes
    base = bimodal_modes(obs, mask)[:, 0]
    noise = rng.normal(0.0, NOISE_STD, size=(n, H, D_MAX))
    action = (coin[:, None, None] * base + noise) * mask[:, None, :]
    return {"obs": obs, "action": action.astype(np.float32), "mask": mask, "emb_id": emb_id}
