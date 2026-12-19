"""World-action modes and test-time selectors at equal budget (CPU, seeded). One JointWAMNet per seed.

  --dataset synthetic | svla_so101_pickplace | pusht     --obs state | image     --seeds 0 1 2

Methods, all scored by RMSE of the chosen chunk vs the demonstrated chunk (normalised units, active dims):
  direct       mode A, one draw                        B / C   modes B and C, one draw each
  best-of-16   16 mode-A draws, pick min latent distance to goal (mode D scorer)
  CEM-16       init = one mode-A draw, pop 8 x 2 iters (16 scored candidates), elites 2, sigma0 0.5
  oracle-16    16 mode-A draws, pick the one closest to the demo (upper bound, uses the answer; not a method)
Goal = the demonstration's own future state (privileged goal: selection measures goal reaching, not imitation).
Success = RMSE < tau (synthetic 0.15, real 0.25; both fixed before running). CIs: Wilson over windows for success;
paired bootstrap of the mean RMSE difference vs direct, clustered by episode (real) or by window (synthetic).
McNemar exact p per method vs direct on per-window success: treats windows as independent, which they are not
within an episode, so p is optimistic on real data.
--tied-t (ablation): train with t_video = t_action (dual_timestep_loss tied_t=True) instead of independent times.
Hyperparameters were set once before any run and not tuned on the eval split.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fastflow_wam.data import lerobot_state  # noqa: E402
from fastflow_wam.data import synthetic  # noqa: E402
from fastflow_wam.data.video import cached_frames  # noqa: E402
from fastflow_wam.eval.metrics import mcnemar_exact, wilson_ci  # noqa: E402
from fastflow_wam.models.vision import ImageEncoder  # noqa: E402
from fastflow_wam.world import latent_cem, modes  # noqa: E402
from fastflow_wam.world.dual_timestep import JointWAMNet, dual_timestep_loss  # noqa: E402

SYN_H, SYN_D, SYN_Z, SYN_DISP = synthetic.H, synthetic.D_MAX, 4, 0.5  # future state = obs + DISP * mean_h(a[:Z])
DATASETS = {  # name -> (embodiment id, camera key or None, horizon)
    "synthetic": (None, None, SYN_H),
    "svla_so101_pickplace": (0, "observation.images.up", 8),
    "pusht": (1, "observation.image", 8),
}
BATCH, LR, P_END, SAMPLE_STEPS = 256, 2e-3, 0.3, 16
N_BEST, CEM_POP, CEM_ITERS, CEM_ELITES, CEM_SIGMA = 16, 8, 2, 2, 0.5
TAU = {"synthetic": 0.15, "svla_so101_pickplace": 0.25, "pusht": 0.25}
N_TRAIN_SYN, N_EVAL_SYN, VIS_DIM, IMG = 4096, 256, 128, 64
METHODS = ["direct", "mode B", "mode C", "best-of-16", "CEM-16", "oracle-16"]


def make_synthetic_world(n: int, seed: int) -> dict:
    """Bimodal demos from data/synthetic.py; the future state is obs + DISP * horizon-mean of the first Z action dims."""
    d = synthetic.make_dataset(n, seed)
    act = d["action"]
    z1 = (d["obs"] + SYN_DISP * act[:, :, :SYN_Z].mean(1)).astype(np.float32)
    return {"state": d["obs"], "act": act, "mask": d["mask"], "emb": d["emb_id"], "z1": z1,
            "ep": np.arange(n)}  # each window is its own cluster


def _episode_first_rows(root, ep_index_list) -> list:
    """Row of frame 0 of each episode in the decoded camera frames: dataset_from_index (one video file, as in
    lerobot_state._video_offsets, whose video-file check this environment cannot pass when videos/ is absent)."""
    import pyarrow.parquet as pq
    meta = pq.read_table(sorted(Path(root, "meta", "episodes").glob("chunk-*/file-*.parquet"))[0],
                         columns=["episode_index", "dataset_from_index"]).to_pydict()
    dfi = dict(zip(meta["episode_index"], meta["dataset_from_index"]))
    return [dfi[e] for e in ep_index_list]


def load_windows(root, H: int, split: str, seed: int = 0, val_frac: float = 0.2, emb_id: int = 0,
                 camera: str | None = None) -> dict:
    """LeRobot windows: state_t and action[t:t+H] -> future state_{t+H}. Windows whose t+H leaves the episode are
    dropped. Normalised with train-split statistics; actions padded to D_MAX with a binary mask."""
    episodes = lerobot_state._read_episodes(root)
    parts = lerobot_state._split_episodes(len(episodes), val_frac, seed)
    ns = lerobot_state.train_norm_stats(root, val_frac, seed)
    keep = [e for e in parts[split] if len(episodes[e][1]) > H]
    st_l, ac_l, z_l, ep_l, row_l = [], [], [], [], []
    offs = _episode_first_rows(root, [episodes[e][0] for e in keep]) if camera else None
    for j, e in enumerate(keep):
        _, st, ac = episodes[e]
        n = len(st) - H
        idx = np.arange(n)[:, None] + np.arange(H)
        st_l.append(st[:n]); ac_l.append(ac[idx]); z_l.append(st[H:H + n])
        ep_l.append(np.full(n, e))
        if offs is not None:
            row_l.append(offs[j] + np.arange(n))
    st = (np.concatenate(st_l) - ns["state_mean"]) / ns["state_std"]
    act = (np.concatenate(ac_l) - ns["action_mean"]) / ns["action_std"]
    z1 = (np.concatenate(z_l) - ns["state_mean"]) / ns["state_std"]
    mask = np.zeros((len(st), synthetic.D_MAX), dtype=bool)
    mask[:, :act.shape[-1]] = True
    out = {"state": st.astype(np.float32), "act": lerobot_state.pad_action(act).astype(np.float32),
           "mask": mask, "emb": np.full(len(st), emb_id, dtype=np.int64), "z1": z1.astype(np.float32),
           "ep": np.concatenate(ep_l)}
    if camera:
        out["rows"] = np.concatenate(row_l).astype(np.int64)
    return out


def paired_bootstrap_ci(diff, clusters, n_boot: int = 2000, seed: int = 0) -> tuple[float, float]:
    """95% percentile CI of the mean of `diff`, resampling whole clusters (e.g. episodes) with replacement."""
    diff = np.asarray(diff, dtype=np.float64)
    groups = [diff[np.asarray(clusters) == g] for g in np.unique(clusters)]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        means[b] = np.concatenate([groups[i] for i in pick]).mean()
    lo, hi = np.quantile(means, [0.025, 0.975])
    return float(lo), float(hi)


def _tensors(d: dict) -> dict:
    return {k: torch.as_tensor(v) for k, v in d.items()}


def train_net(net, d: dict, steps: int, obs_fn=None, extra_params=(), seed: int = 0, tied_t: bool = False) -> list:
    """Adam on dual_timestep_loss; every window is action-labelled here. Returns per-step total loss."""
    torch.manual_seed(seed)
    t = _tensors(d)
    obs_fn = obs_fn or (lambda idx: t["state"][idx])
    opt = torch.optim.Adam(list(net.parameters()) + list(extra_params), lr=LR)
    n, losses = len(t["state"]), []
    always = torch.ones(BATCH, dtype=torch.bool)
    for _ in range(steps):
        idx = torch.randint(0, n, (BATCH,))
        loss, _, _ = dual_timestep_loss(net, obs_fn(idx), t["act"][idx], t["z1"][idx], t["mask"][idx],
                                        t["emb"][idx], always, P_END, tied_t=tied_t)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.detach()))
    return losses


@torch.no_grad()
def run_methods(net, x, state, act, mask, emb, z1, seed: int) -> dict:
    """Per-window RMSE (normalised units, active dims) for every method. x: obs features, state: current state."""
    torch.manual_seed(seed + 1)
    W, H, D = act.shape
    mf = mask[:, None, :].to(act.dtype)
    n_act = H * mask.sum(1).to(act.dtype)

    def rmse(a):
        return (((a - act) ** 2) * mf).sum((1, 2)).div(n_act).sqrt()

    rep = lambda t: t.repeat_interleave(N_BEST, 0)  # noqa: E731
    cands = modes.mode_a_direct(net, rep(x), rep(mask), rep(emb), SAMPLE_STEPS).view(W, N_BEST, H, D)
    scorer = latent_cem.make_scorer(net, z1, SAMPLE_STEPS)
    cost = scorer(x, mask, emb, cands)
    init = modes.mode_a_direct(net, x, mask, emb, SAMPLE_STEPS)
    cem = latent_cem.latent_cem(lambda c: scorer(x, mask, emb, c), init, mask, pop=CEM_POP, iters=CEM_ITERS,
                                elites=CEM_ELITES, sigma0=CEM_SIGMA)
    cand_err = (((cands - act[:, None]) ** 2) * mf[:, None]).sum((2, 3)).div(n_act[:, None]).sqrt()
    out = {
        "direct": rmse(init),
        "mode B": rmse(modes.mode_b_joint(net, x, mask, emb, SAMPLE_STEPS)[0]),
        "mode C": rmse(modes.mode_c_imagine_infer(net, x, mask, emb, SAMPLE_STEPS)[0]),
        "best-of-16": rmse(latent_cem.best_of_n_select(cands, cost)),
        "CEM-16": rmse(cem),
        "oracle-16": cand_err.min(1).values,
    }
    z_hat = modes.mode_d_forward(net, x, act, mask, emb, SAMPLE_STEPS)
    out["_latent_rmse"] = float(((z_hat - z1) ** 2).mean().sqrt())
    out["_persistence_rmse"] = float(((state - z1) ** 2).mean().sqrt())
    return {k: (v.numpy() if torch.is_tensor(v) else v) for k, v in out.items()}


def make_obs(split: dict, enc, frames):
    """obs features for index tensor idx: state, plus the encoded camera frame when enc is given."""
    if enc is None:
        return lambda idx: split["state"][idx]
    return lambda idx: torch.cat([split["state"][idx], enc(frames[split["rows"][idx]])], dim=-1)


@torch.no_grad()
def encode_all(obs_fn, n: int):
    return torch.cat([obs_fn(torch.arange(s, min(s + 512, n))) for s in range(0, n, 512)])


def run_seed(seed: int, tr: dict, ev: dict, dataset: str, args, frames) -> dict:
    H, D, Z = tr["act"].shape[1], SYN_D, tr["z1"].shape[1]
    torch.manual_seed(seed)
    trt, evt = _tensors(tr), _tensors(ev)
    enc = ImageEncoder(size=IMG, dim=VIS_DIM) if frames is not None else None
    state_dim = trt["state"].shape[1]
    net = JointWAMNet(obs_dim=state_dim + (VIS_DIM if enc else 0), Z=Z, H=H, D=D)
    t0 = time.time()
    losses = train_net(net, tr, args.steps, obs_fn=make_obs(trt, enc, frames),
                       extra_params=list(enc.parameters()) if enc else (), seed=seed, tied_t=args.tied_t)
    train_s = time.time() - t0
    net.eval()
    if enc:
        enc.eval()
    x = encode_all(make_obs(evt, enc, frames), len(ev["state"]))
    res = run_methods(net, x, evt["state"], evt["act"], evt["mask"], evt["emb"], evt["z1"], seed)
    return {"losses": losses, "train_s": train_s, "res": res}


def summarise(res: dict, ev: dict, tau: float) -> list:
    """Rows: (method, mean RMSE, diff CI vs direct, successes k, n, Wilson CI, McNemar p vs direct) for one seed."""
    clusters = ev["ep"]
    direct = res["direct"]
    s_direct = direct < tau
    rows = []
    for m in METHODS:
        r = res[m]
        s = r < tau
        k = int(s.sum())
        lo_w, hi_w = wilson_ci(k, len(r))
        dlo, dhi = paired_bootstrap_ci(r - direct, clusters, n_boot=2000, seed=0) if m != "direct" else (0.0, 0.0)
        p = mcnemar_exact(int((s_direct & ~s).sum()), int((~s_direct & s).sum())) if m != "direct" else 1.0
        rows.append((m, float(r.mean()), (dlo, dhi), k, len(r), (lo_w, hi_w), p))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="synthetic")
    ap.add_argument("--obs", choices=["state", "image"], default="state")
    ap.add_argument("--root", type=Path, default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--tied-t", action="store_true", help="ablation: train with t_video = t_action")
    args = ap.parse_args()
    torch.set_num_threads(1)
    emb_id, camera, H = DATASETS[args.dataset]
    tau = TAU[args.dataset]
    root = args.root or ROOT / "data" / args.dataset
    frames = None
    if args.dataset == "synthetic":
        if args.obs == "image":
            sys.exit("synthetic data has no images; use --obs state")
    else:
        if not (root / "data").exists():
            print(f"dataset {args.dataset} not found under {root}. Nothing run.")
            return 0
        if args.obs == "image":
            cache = ROOT / "data" / "cache" / f"{args.dataset}_{camera}_{IMG}.npy"
            video = root / "videos" / camera / "chunk-000" / "file-000.mp4"
            if not cache.exists() and not video.exists():
                print(f"no frames for {camera} (no cache, no mp4). Nothing run.")
                return 0
            frames = torch.from_numpy(cached_frames(video, IMG, ROOT / "data" / "cache", f"{args.dataset}_{camera}"))
            frames = frames.permute(0, 3, 1, 2).contiguous()
    print(f"dataset={args.dataset} obs={args.obs} H={H} tau={tau} steps={args.steps} tied_t={args.tied_t} batch={BATCH} lr={LR} "
          f"p_end={P_END} samples={SAMPLE_STEPS} best_of={N_BEST} cem={CEM_POP}x{CEM_ITERS} seeds={args.seeds}")
    summary = {m: [] for m in METHODS}
    for seed in args.seeds:
        if args.dataset == "synthetic":
            tr = make_synthetic_world(N_TRAIN_SYN, seed)
            ev = make_synthetic_world(N_EVAL_SYN, seed + 1)
        else:
            tr = load_windows(root, H, "train", seed=0, emb_id=emb_id, camera=camera if frames is not None else None)
            ev = load_windows(root, H, "val", seed=0, emb_id=emb_id, camera=camera if frames is not None else None)
            keep = np.arange(0, len(ev["state"]), H)  # non-overlapping windows within each episode run
            ev = {k: v[keep] for k, v in ev.items()}
        out = run_seed(seed, tr, ev, args.dataset, args, frames)
        res = out["res"]
        print(f"\nseed={seed} train windows={len(tr['state'])} eval windows={len(ev['state'])} "
              f"last-loss={np.mean(out['losses'][-50:]):.4f} train={out['train_s']:.1f}s")
        print(f"  latent forward model (mode D) RMSE to demo future state: {res['_latent_rmse']:.4f}  "
              f"persistence (state_t as prediction): {res['_persistence_rmse']:.4f}")
        print(f"  {'method':<12}{'mean RMSE':>10}{'diff vs direct, 95% CI':>26}{'success':>10}{'Wilson95 (windows)':>24}"
              f"{'McNemar p':>11}")
        for m, mean, (dlo, dhi), k, n, (wlo, whi), p in summarise(res, ev, tau):
            diff = "-" if m == "direct" else f"[{dlo:+.4f}, {dhi:+.4f}]"
            pv = "-" if m == "direct" else f"{p:.4f}"
            print(f"  {m:<12}{mean:>10.4f}{diff:>26}{f'{k}/{n}':>10}{f'[{wlo:.3f}, {whi:.3f}]':>24}{pv:>11}")
            summary[m].append(mean)
    if len(args.seeds) > 1:
        print("\nmean RMSE over seeds (mean +- sd, ddof=1):")
        for m in METHODS:
            v = np.array(summary[m])
            print(f"  {m:<12}{v.mean():.4f} +- {v.std(ddof=1):.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
