"""LeRobot v3 loader: state (+ optional video-frame rows) for lerobot/svla_so101_pickplace and lerobot/pusht.

Window: obs = observation.state at frame t, target = action[t:t+H].
Windows that would run past an episode end are DROPPED (never padded), so every target is a recorded action.
Split: whole episodes via a seeded permutation. Normalisation: per-dim mean/std from train-split frames only.
Video: with camera=..., each window also returns the row of its frame in the decoded camera video, computed from
meta/episodes from_timestamp * fps (checked against dataset_from_index). SO-101 joint values: physical unit unconfirmed.
"""
import json
from pathlib import Path

import numpy as np

SO101_DOF = 6
D_MAX = 7
SO101_EMB_ID = 0  # embodiment 0 = SO-101, 6 active dims (as in data/synthetic.py)
PUSHT_EMB_ID = 1  # embodiment 1 = pusht, 2 active dims
STATE_KEY, ACTION_KEY = "observation.state", "action"


def _read_episodes(root, state_key=STATE_KEY, action_key=ACTION_KEY) -> list:
    """-> [(episode_index, state [L,ds], action [L,da])] sorted by episode_index; frames must be contiguous."""
    import pyarrow as pa  # optional extra: pip install -e '.[data]'
    import pyarrow.parquet as pq

    files = sorted(Path(root, "data").glob("chunk-*/file-*.parquet"))
    if not files:
        raise FileNotFoundError(f"no data parquet files under {Path(root, 'data')}")
    t = pa.concat_tables([pq.read_table(f, columns=["episode_index", "frame_index", state_key, action_key])
                          for f in files])
    ep, fi = t["episode_index"].to_numpy(), t["frame_index"].to_numpy()
    st = np.asarray(t[state_key].to_pylist(), dtype=np.float64)
    ac = np.asarray(t[action_key].to_pylist(), dtype=np.float64)
    episodes = []
    for e in np.unique(ep):
        order = np.flatnonzero(ep == e)
        order = order[np.argsort(fi[order])]
        if not np.array_equal(fi[order], np.arange(len(order))):
            raise ValueError(f"episode {e} has non-contiguous frame_index")
        episodes.append((int(e), st[order], ac[order]))
    return episodes


def _split_episodes(n_ep: int, val_frac: float, seed: int) -> dict:
    perm = np.random.default_rng(seed).permutation(n_ep)
    n_val = max(1, round(val_frac * n_ep))
    if not 0 < n_val < n_ep:
        raise ValueError(f"val_frac={val_frac} leaves no train or no val episodes out of {n_ep}")
    return {"val": np.sort(perm[:n_val]), "train": np.sort(perm[n_val:])}


def _windows(episodes: list, H: int):
    """episodes: [(per-frame obs array [L,...], per-frame action array [L,da])] -> (obs [N,...], act [N,H,da])."""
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


def _video_offsets(root, camera: str, fps: float, episodes: list) -> list:
    """Row of frame 0 of each episode in the camera video, in `episodes` order.

    shortcut: exactly one video file per camera (LeRobot v3 files can hold several episodes each; per-file offsets
    not implemented), upgrade when a multi-file dataset is used.
    """
    import pyarrow.parquet as pq

    vids = sorted(Path(root, "videos", camera).glob("chunk-*/file-*.mp4"))
    if len(vids) != 1:
        raise ValueError(f"expected one video file for {camera}, found {len(vids)} under {Path(root, 'videos', camera)}")
    meta = pq.read_table(sorted(Path(root, "meta", "episodes").glob("chunk-*/file-*.parquet"))[0],
                         columns=["episode_index", "dataset_from_index", f"videos/{camera}/from_timestamp"]).to_pydict()
    by_ep = {e: (int(d), float(ts)) for e, d, ts in zip(meta["episode_index"], meta["dataset_from_index"],
                                                         meta[f"videos/{camera}/from_timestamp"])}
    out = []
    for e, _, _ in episodes:
        dfi, ts = by_ep[e]
        row = round(ts * fps)
        if row != dfi:
            raise ValueError(f"episode {e}: video row {row} from from_timestamp*fps is misaligned with "
                             f"dataset_from_index {dfi}")
        out.append(row)
    return out


def _read_fps(root) -> float:
    return float(json.loads(Path(root, "meta", "info.json").read_text())["fps"])


def train_norm_stats(root, val_frac: float = 0.2, seed: int = 0, state_key=STATE_KEY, action_key=ACTION_KEY) -> dict:
    """Per-dim mean/std over ALL frames of the train-split episodes (same split as load_chunks).

    Keys: state_mean, state_std, action_mean, action_std. Apply these to any split or new data (std floored at 1e-6).
    """
    episodes = _read_episodes(root, state_key, action_key)
    parts = _split_episodes(len(episodes), val_frac, seed)
    s_all = np.concatenate([episodes[i][1] for i in parts["train"]])
    a_all = np.concatenate([episodes[i][2] for i in parts["train"]])
    return {"state_mean": s_all.mean(0), "state_std": np.maximum(s_all.std(0), 1e-6),
            "action_mean": a_all.mean(0), "action_std": np.maximum(a_all.std(0), 1e-6)}


def load_chunks(root, horizon: int = 8, split: str = "train", val_frac: float = 0.2, seed: int = 0, *,
                state_key: str = STATE_KEY, action_key: str = ACTION_KEY, emb_id: int = SO101_EMB_ID,
                camera: str | None = None):
    """-> (obs [N,ds] f32, action [N,H,da] f32, mask [N,D_MAX] bool, emb [N] i64, video_rows [N] i64 or None).

    da = action dim of the dataset (6 for SO-101, 2 for pusht); the first da dims of the D_MAX padding are active.
    Both splits are normalised with the TRAIN-split statistics; the split is recomputed from `seed`.
    """
    if split not in ("train", "val"):
        raise ValueError(f"split must be 'train' or 'val', got {split!r}")
    episodes = _read_episodes(root, state_key, action_key)
    parts = _split_episodes(len(episodes), val_frac, seed)
    st = train_norm_stats(root, val_frac, seed, state_key, action_key)
    sel = [episodes[i] for i in parts[split]]
    obs, act = _windows([(s, a) for _, s, a in sel], horizon)
    rows = None
    if camera is not None:
        offs = _video_offsets(root, camera, _read_fps(root), sel)
        rows, _ = _windows([((o + np.arange(len(s)))[:, None].astype(np.int64), a)
                            for o, (_, s, a) in zip(offs, sel)], horizon)
        rows = rows[:, 0]
    obs = (obs - st["state_mean"]) / st["state_std"]
    act = (act - st["action_mean"]) / st["action_std"]
    mask = np.zeros((len(obs), D_MAX), dtype=bool)
    mask[:, :act.shape[-1]] = True
    emb = np.full(len(obs), emb_id, dtype=np.int64)
    return obs.astype(np.float32), act.astype(np.float32), mask, emb, rows


def load_state_chunks(root, horizon: int = 8, split: str = "train", val_frac: float = 0.2, seed: int = 0):
    """State-only SO-101 view: returns (obs [N,6], action [N,H,6], mask [N,D_MAX], emb [N])."""
    obs, act, mask, emb, _ = load_chunks(root, horizon, split, val_frac, seed)
    return obs, act, mask, emb


def pad_action(action: np.ndarray) -> np.ndarray:
    """[N,H,da] -> [N,H,D_MAX], zeros in the inactive dims (the heads expect D_MAX)."""
    return np.pad(action, ((0, 0), (0, 0), (0, D_MAX - action.shape[-1])))
