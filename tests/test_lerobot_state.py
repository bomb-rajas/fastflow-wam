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


def _write_episodes(root, lengths, state_dim=6, action_dim=6, camera=None, fps=10, n_video_files=1):
    """LeRobot-v3-like fixture: data parquet, meta/info.json, meta/episodes, optional empty video file(s)."""
    import json
    rng = np.random.default_rng(0)
    ep, fi, st, ac = [], [], [], []
    for e, L in enumerate(lengths):
        for f in range(L):
            ep.append(e); fi.append(f)
            st.append(rng.normal(size=state_dim).tolist()); ac.append(rng.normal(size=action_dim).tolist())
    p = Path(root, "data", "chunk-000")
    p.mkdir(parents=True)
    pq.write_table(pa.table({
        "episode_index": pa.array(ep, pa.int64()), "frame_index": pa.array(fi, pa.int64()),
        "observation.state": pa.array(st, pa.list_(pa.float32())), "action": pa.array(ac, pa.list_(pa.float32())),
    }), p / "file-000.parquet")
    starts = np.concatenate([[0], np.cumsum(lengths)[:-1]])
    meta = {"episode_index": pa.array(range(len(lengths)), pa.int64()),
            "dataset_from_index": pa.array(starts, pa.int64())}
    if camera:
        meta[f"videos/{camera}/from_timestamp"] = pa.array(starts / fps, pa.float64())
        vd = Path(root, "videos", camera, "chunk-000")
        vd.mkdir(parents=True)
        for k in range(n_video_files):
            (vd / f"file-{k:03d}.mp4").write_bytes(b"")
    Path(root, "meta", "episodes", "chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(meta), Path(root, "meta", "episodes", "chunk-000", "file-000.parquet"))
    Path(root, "meta").mkdir(exist_ok=True)
    Path(root, "meta", "info.json").write_text(json.dumps({"fps": fps, "total_frames": int(sum(lengths))}))
    return root


def test_two_dim_action_pusht_like_mask_and_embedding(tmp_path):
    from fastflow_wam.data.lerobot_state import PUSHT_EMB_ID, load_chunks
    root = _write_episodes(tmp_path, [10] * 4, state_dim=2, action_dim=2)
    obs, act, mask, emb, rows = load_chunks(root, horizon=3, split="train", val_frac=0.25, seed=0)
    assert obs.shape[1] == 2 and act.shape[1:] == (3, 2)
    assert mask[:, :2].all() and not mask[:, 2:].any()
    assert rows is None and PUSHT_EMB_ID == 1
    assert np.all(load_chunks(root, horizon=3, emb_id=PUSHT_EMB_ID, val_frac=0.25)[3] == 1)


def test_video_rows_map_window_start_to_video_frame(tmp_path):
    from fastflow_wam.data.lerobot_state import _split_episodes, load_chunks
    lengths, H = [6, 5, 4], 2
    root = _write_episodes(tmp_path, lengths, camera="cam", fps=10)
    starts = [0, 6, 11]  # cumulative data offsets == video row offsets (from_timestamp * fps)
    for split in ("train", "val"):
        obs, act, mask, emb, rows = load_chunks(root, horizon=H, split=split, val_frac=1 / 3, seed=0, camera="cam")
        ep = _split_episodes(3, 1 / 3, 0)[split]
        expected = np.concatenate([starts[e] + np.arange(lengths[e] - H + 1) for e in ep])
        assert np.array_equal(rows, expected) and len(rows) == len(obs)


def test_video_offsets_fail_loudly_on_misalignment_and_multiple_files(tmp_path):
    from fastflow_wam.data.lerobot_state import load_chunks
    bad = _write_episodes(tmp_path / "a", [5, 5], camera="cam", fps=10)
    t = pq.read_table(bad / "meta/episodes/chunk-000/file-000.parquet")
    t = t.set_column(t.schema.get_field_index("videos/cam/from_timestamp"), "videos/cam/from_timestamp",
                     pa.array([0.0, 0.7], pa.float64()))  # 0.7 s * 10 fps = 7 != dataset_from_index 5
    pq.write_table(t, bad / "meta/episodes/chunk-000/file-000.parquet")
    with pytest.raises(ValueError, match="misaligned"):
        load_chunks(bad, horizon=2, camera="cam")
    two = _write_episodes(tmp_path / "b", [5, 5], camera="cam", n_video_files=2)
    with pytest.raises(ValueError, match="one video file"):
        load_chunks(two, horizon=2, camera="cam")


def _dataset_root(name):
    import os
    base = os.environ.get("FASTFLOW_DATASETS")  # folder holding the full LeRobot datasets (not committed)
    if base and Path(base, name, "data").exists():
        return Path(base, name)
    if Path(Path(__file__).resolve().parents[1], "data", name, "data").exists():
        return Path(Path(__file__).resolve().parents[1], "data", name)
    return None


def test_real_pusht_two_dim_actions_load():
    from fastflow_wam.data.lerobot_state import PUSHT_EMB_ID, load_chunks
    root = _dataset_root("pusht")
    if root is None:
        pytest.skip("pusht not found (set FASTFLOW_DATASETS to the datasets folder)")
    obs, act, mask, emb, rows = load_chunks(root, horizon=8, split="val", emb_id=PUSHT_EMB_ID)
    assert obs.shape[1] == 2 and act.shape[1:] == (8, 2)
    assert mask[:, :2].all() and not mask[:, 2:].any()
    assert np.all(emb == PUSHT_EMB_ID) and np.isfinite(act).all()


def test_real_svla_video_rows_in_range_and_video_present():
    import json
    from fastflow_wam.data.lerobot_state import load_chunks
    root = _dataset_root("svla_so101_pickplace")
    if root is None or not Path(root, "videos").exists():
        pytest.skip("svla_so101_pickplace video files not found (set FASTFLOW_DATASETS)")
    total = json.loads(Path(root, "meta", "info.json").read_text())["total_frames"]
    obs, act, mask, emb, rows = load_chunks(root, horizon=8, split="val", camera="observation.images.up")
    assert rows is not None and len(rows) == len(obs)
    assert rows.min() >= 0 and rows.max() < total
