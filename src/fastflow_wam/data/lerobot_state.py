"""State-only loader for lerobot/svla_so101_pickplace (LeRobot v3, SO-101, 6 joints with values within about ±100 (gripper 0..100), consistent with LeRobot normalized range; physical unit unconfirmed; no images).

Window: obs = observation.state at frame t, target = action[t:t+H].
Windows that would run past an episode end are DROPPED (never padded), so every target is a recorded action.
Split: whole episodes via a seeded permutation. Normalisation: per-dim mean/std from train-split frames only.
"""
from pathlib import Path

import numpy as np

SO101_DOF = 6
D_MAX = 7
SO101_EMB_ID = 0  # embodiment 0 = 6 active dims, as in data/synthetic.py


def _read_episodes(root) -> list:
    import pyarrow as pa  # optional extra: pip install -e '.[data]'
    import pyarrow.parquet as pq

    files = sorted(Path(root, "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no data parquet files under {Path(root, 'data')}")
    t = pa.concat_tables([pq.read_table(f, columns=["episode_index", "frame_index", "observation.state", "action"])
                          for f in files])
    ep, fi = t["episode_index"].to_numpy(), t["frame_index"].to_numpy()
    st = np.asarray(t["observation.state"].to_pylist(), dtype=np.float64)
    ac = np.asarray(t["action"].to_pylist(), dtype=np.float64)
    episodes = []
    for e in np.unique(ep):
        order = np.flatnonzero(ep == e)
        order = order[np.argsort(fi[order])]
        if not np.array_equal(fi[order], np.arange(len(order))):
            raise ValueError(f"episode {e} has non-contiguous frame_index")
        episodes.append((st[order], ac[order]))
    return episodes


def _split_episodes(n_ep: int, val_frac: float, seed: int) -> dict:
    perm = np.random.default_rng(seed).permutation(n_ep)
    n_val = max(1, round(val_frac * n_ep))
    if not 0 < n_val < n_ep:
        raise ValueError(f"val_frac={val_frac} leaves no train or no val episodes out of {n_ep}")
    return {"val": np.sort(perm[:n_val]), "train": np.sort(perm[n_val:])}


def _windows(episodes: list, H: int):
    obs, act = [], []
    for st, ac in episodes:
        n = len(st) - H + 1  # windows that run past the episode end are dropped
        if n <= 0:
            continue
        idx = np.arange(n)[:, None] + np.arange(H)
        obs.append(st[:n])
        act.append(ac[idx])
    if not obs:
        raise ValueError(f"no episode is long enough for horizon {H}")
    return np.concatenate(obs), np.concatenate(act)


def train_norm_stats(root, val_frac: float = 0.2, seed: int = 0) -> dict:
    """Per-joint mean/std over ALL frames of the train-split episodes (same split as load_state_chunks).

    Keys: state_mean, state_std, action_mean, action_std, each [6]. Apply these to any split or new data
    (std floored at 1e-6).
    """
    episodes = _read_episodes(root)
    parts = _split_episodes(len(episodes), val_frac, seed)
    s_all = np.concatenate([episodes[i][0] for i in parts["train"]])
    a_all = np.concatenate([episodes[i][1] for i in parts["train"]])
    return {"state_mean": s_all.mean(0), "state_std": np.maximum(s_all.std(0), 1e-6),
            "action_mean": a_all.mean(0), "action_std": np.maximum(a_all.std(0), 1e-6)}


def load_state_chunks(root, horizon: int = 8, split: str = "train", val_frac: float = 0.2, seed: int = 0):
    """Returns (obs_state [N,6] f32, action_chunk [N,H,6] f32, action_mask [N,D_MAX] bool, emb_id [N] i64).

    Both splits are normalised with the TRAIN-split statistics (train_norm_stats); the split is recomputed from `seed`.
    """
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")
    episodes = _read_episodes(root)
    parts = _split_episodes(len(episodes), val_frac, seed)
    st = train_norm_stats(root, val_frac, seed)
    obs, act = _windows([episodes[i] for i in parts[split]], horizon)
    obs = (obs - st["state_mean"]) / st["state_std"]
    act = (act - st["action_mean"]) / st["action_std"]
    mask = np.zeros((len(obs), D_MAX), dtype=bool)
    mask[:, :SO101_DOF] = True
    emb = np.full(len(obs), SO101_EMB_ID, dtype=np.int64)
    return obs.astype(np.float32), act.astype(np.float32), mask, emb


def pad_action(action: np.ndarray) -> np.ndarray:
    """[N,H,6] -> [N,H,D_MAX], zeros in the inactive dims (the heads expect D_MAX)."""
    return np.pad(action, ((0, 0), (0, 0), (0, D_MAX - action.shape[-1])))
