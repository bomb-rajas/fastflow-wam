from pathlib import Path

import numpy as np
import pytest

from fastflow_wam.data.lerobot_state import (
    D_MAX, SO101_EMB_ID, _split_episodes, _windows, load_state_chunks, pad_action,
)

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

REAL = Path(__file__).resolve().parents[1] / "data" / "svla_so101_pickplace"


def _write_tiny(root, lengths, seed=0, loud_eps=()):
    """Fabricated 6-joint parquet. Episodes in loud_eps have their observation.state scaled by 1000."""
    rng = np.random.default_rng(seed)
    ep, fi, st, ac = [], [], [], []
    for e, L in enumerate(lengths):
        for f in range(L):
            s = rng.normal(size=6) * (1000.0 if e in loud_eps else 1.0)
            ep.append(e); fi.append(f); st.append(s.tolist()); ac.append((2 * s + 1).tolist())
    t = pa.table({
        "episode_index": pa.array(ep, pa.int64()),
        "frame_index": pa.array(fi, pa.int64()),
        "observation.state": pa.array(st, pa.list_(pa.float32())),
        "action": pa.array(ac, pa.list_(pa.float32())),
    })
    p = Path(root, "data", "chunk-000")
    p.mkdir(parents=True)
    pq.write_table(t, p / "file-000.parquet")
    return root


def test_split_is_whole_episodes_disjoint_and_deterministic():
    a = _split_episodes(50, 0.2, seed=0)
    assert len(a["val"]) == 10 and len(a["train"]) == 40
    assert set(a["val"]).isdisjoint(a["train"])
    assert sorted(np.concatenate([a["val"], a["train"]])) == list(range(50))
    b = _split_episodes(50, 0.2, seed=0)
    assert np.array_equal(a["val"], b["val"])


def test_windows_never_cross_episode_end():
    H = 3
    eps = []
    for e, L in enumerate([5, 3, 2]):  # windows: 3, 1, 0 (len 2 < H is dropped)
        st = np.arange(L, dtype=float)[:, None] * np.ones((1, 6)) + 100 * e
        eps.append((st, st + 0.5))
    obs, act = _windows(eps, H)
    assert obs.shape == (4, 6) and act.shape == (4, H, 6)
    assert np.array_equal(obs[:, 0], [0, 1, 2, 100])
    # each window's targets are the H consecutive actions starting at its own frame
    assert np.array_equal(act[:, :, 0] - act[:, :1, 0], np.tile(np.arange(H), (4, 1)))
    with pytest.raises(ValueError):
        _windows(eps, 6)


def test_loader_shapes_mask_and_counts(tmp_path):
    root = _write_tiny(tmp_path, [10] * 5)
    H = 4
    tr = load_state_chunks(root, horizon=H, split="train", val_frac=0.4, seed=0)
    va = load_state_chunks(root, horizon=H, split="val", val_frac=0.4, seed=0)
    obs, act, mask, emb = tr
    assert obs.dtype == np.float32 and obs.shape == (3 * (10 - H + 1), 6)
    assert act.shape == (obs.shape[0], H, 6) and act.dtype == np.float32
    assert mask.shape == (obs.shape[0], D_MAX) and mask.dtype == bool
    assert mask[:, :6].all() and not mask[:, 6].any()
    assert np.all(emb == SO101_EMB_ID)
    assert va[0].shape[0] == 2 * (10 - H + 1)
    padded = pad_action(act)
    assert padded.shape == (obs.shape[0], H, D_MAX) and not padded[..., 6].any()


def test_normalisation_uses_train_split_only(tmp_path):
    # episodes 0..9 of 10; split with val_frac=0.2 -> the val episodes are the ones we scale.
    val_eps = set(_split_episodes(10, 0.2, seed=0)["val"].tolist())
    plain = load_state_chunks(_write_tiny(tmp_path / "a", [12] * 10), horizon=4, split="train", seed=0)
    root = _write_tiny(tmp_path / "b", [12] * 10, loud_eps=val_eps)
    loud = load_state_chunks(root, horizon=4, split="train", seed=0)
    assert np.array_equal(plain[0], loud[0]) and np.array_equal(plain[1], loud[1])
    # val episodes are ~1000x larger than train; normalised with train stats they stay huge (val-own stats would give ~1)
    val_obs = load_state_chunks(root, horizon=4, split="val", seed=0)[0]
    assert np.abs(val_obs).mean() > 50
    assert np.abs(loud[0]).mean() < 5


def test_real_data_loads_with_expected_shapes():
    if not (REAL / "data").exists():
        pytest.skip("real SO-101 data not downloaded (see README 'Real data')")
    H = 8
    obs, act, mask, emb = load_state_chunks(REAL, horizon=H, split="train")
    vobs, vact, vmask, _ = load_state_chunks(REAL, horizon=H, split="val")
    assert obs.shape[1] == 6 and act.shape[1:] == (H, 6)
    assert len(obs) > 3 * len(vobs) > 0  # 40 train vs 10 val episodes
    assert np.isfinite(obs).all() and np.isfinite(act).all() and np.isfinite(vobs).all()
    assert mask.sum(1).tolist() == [6] * len(obs) and emb.max() == SO101_EMB_ID
