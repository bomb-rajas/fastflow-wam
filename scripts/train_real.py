"""Train L2Head and one flow-type head on real LeRobot data; evaluate on held-out episodes (CPU, seeded).

  --dataset svla_so101_pickplace | pusht      --obs state | image      --seeds 0 [1 2 ...]
  --head flow | dit | l2   flow = FlowMatchingHead (MLP), dit = DiTFlowHead (AdaLN-Zero), l2 = L2Head only

obs=image adds a small conv encoder (trained end-to-end with each head) on one camera, decoded from the mp4 with
ffmpeg and cached at --img-size under data/cache/. The episode split (seed 0, 40/10 for SO-101) is fixed; seeds
vary only the network init and training draws. Hyperparameters were chosen once and NOT tuned on the val split.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fastflow_wam.data.lerobot_state import D_MAX, load_chunks, pad_action  # noqa: E402
from fastflow_wam.data.video import cached_frames  # noqa: E402
from fastflow_wam.eval.metrics import draw_rmse  # noqa: E402
from fastflow_wam.eval.multimodal import draw_split_excess  # noqa: E402
from fastflow_wam.models.dit import DiTFlowHead  # noqa: E402
from fastflow_wam.models.heads import FlowMatchingHead, L2Head  # noqa: E402
from fastflow_wam.models.vision import ImageEncoder  # noqa: E402

DATASETS = {  # name -> (embodiment id, camera key, active action dim names)
    "svla_so101_pickplace": (0, "observation.images.up",
                             ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]),
    "pusht": (1, "observation.image", ["motor_0", "motor_1"]),
}
SPLIT_SEED = 0
H = 8
BATCH, LR = 256, 2e-3
K, SAMPLE_STEPS = 8, 16
VIS_DIM = 128
FLOW_HEADS = {"flow": FlowMatchingHead, "dit": DiTFlowHead}


def train(head, obs_fn, act, mask, emb, n, params, steps, budget_s):
    opt = torch.optim.Adam(params, lr=LR)
    t0, done, loss = time.time(), 0, float("nan")
    while done < steps and time.time() - t0 < budget_s:
        idx = torch.randint(0, n, (BATCH,))
        step_loss = head.loss(obs_fn(idx), act[idx], mask[idx], emb[idx])
        opt.zero_grad()
        step_loss.backward()
        opt.step()
        done, loss = done + 1, float(step_loss.detach())
    return done, loss


@torch.no_grad()
def encode(obs_fn, n):
    return torch.cat([obs_fn(torch.arange(s, min(s + 512, n))) for s in range(0, n, 512)])


@torch.no_grad()
def evaluate(flow, l2, flow_obs, l2_obs, act, mask, emb, act_dim):
    """flow=None (--head l2) scores only L2. Each head is scored on the obs features it was trained on."""
    gt, mk = act.numpy(), mask.numpy()
    ls = l2.sample(l2_obs, mask, emb).numpy()[:, None]  # [n,1,H,D]
    out = {"l2": draw_rmse(ls, gt, mk).mean(), "dim_l2": np.sqrt(((ls - gt[:, None]) ** 2).mean((0, 1, 2)))}
    if flow is None:
        return out
    n = gt.shape[0]
    torch.manual_seed(SPLIT_SEED + 1)
    rep = lambda x: x.repeat_interleave(K, 0)  # noqa: E731
    fs = flow.sample(rep(flow_obs), rep(mask), rep(emb), steps=SAMPLE_STEPS).reshape(n, K, H, D_MAX).numpy()
    flow_draws = draw_rmse(fs, gt, mk)  # [n,K]
    out.update({
        "flow_mean_k": flow_draws.mean(),
        "flow_avg_pred": draw_rmse(fs.mean(1, keepdims=True), gt, mk).mean(),  # score the K-draw average chunk
        "flow_best_k": flow_draws.min(1).mean(),  # oracle: picks the draw closest to ground truth
        "dim_flow": np.sqrt(((fs - gt[:, None]) ** 2).mean((0, 1, 2))),
        "mm": draw_split_excess(fs, act_dim=act_dim),
    })
    return out


def run_seed(seed, data, args, steps_cap):
    torch.manual_seed(seed)
    tr, va = data["train"], data["val"]  # dicts: obs, act, mask, emb, rows, frames (image mode only)
    state_dim = tr["obs"].shape[1]
    out = {}
    heads, steps_run = {}, {}
    names = [("L2", L2Head)] + ([("flow", FLOW_HEADS[args.head])] if args.head != "l2" else [])
    for name, cls in names:  # L2 first: its init and draws do not depend on --head
        torch.manual_seed(seed)
        enc = None
        if args.obs == "image":
            enc = ImageEncoder(size=args.img_size, dim=VIS_DIM)
        head = cls(obs_dim=state_dim + (VIS_DIM if enc else 0), H=H, D=D_MAX)
        obs_fn = make_obs_fn(tr, enc)
        params = list(head.parameters()) + (list(enc.parameters()) if enc else [])
        steps_run[name] = train(head, obs_fn, tr["act"], tr["mask"], tr["emb"], len(tr["obs"]), params, steps_cap,
                                args.budget_s)
        head.eval()
        if enc:
            enc.eval()
        heads[name] = (head, make_obs_fn(va, enc))
    l2, l2_obs = heads["L2"]
    flow, flow_obs = heads.get("flow", (None, None))
    n_val = len(va["obs"])
    with torch.no_grad():
        v_l2 = encode(l2_obs, n_val)
        v_flow = encode(flow_obs, n_val) if flow is not None else None
    out["res"] = evaluate(flow, l2, v_flow, v_l2, va["act"], va["mask"], va["emb"], len(DATASETS[args.dataset][2]))
    out["steps_run"] = steps_run
    return out


def make_obs_fn(split, enc):
    """obs for indices idx: state, optionally concatenated with the encoded camera frame at the same frame."""
    state = split["obs"]
    if enc is None:
        return lambda idx: state[idx]
    frames, rows = split["frames"], split["rows"]
    return lambda idx: torch.cat([state[idx], enc(frames[rows[idx]])], dim=-1)


def load_split(root, dataset, split, args, frames_all):
    emb_id, camera, _ = DATASETS[dataset]
    obs, act, mask, emb, rows = load_chunks(root, horizon=H, split=split, val_frac=0.2, seed=SPLIT_SEED,
                                            emb_id=emb_id, camera=camera if args.obs == "image" else None)
    d = {"obs": torch.from_numpy(obs), "act": torch.from_numpy(pad_action(act)),
         "mask": torch.from_numpy(mask), "emb": torch.from_numpy(emb), "n_windows": len(obs)}
    if args.obs == "image":
        d["rows"] = torch.from_numpy(rows)
        d["frames"] = frames_all
    return d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", choices=sorted(DATASETS), default="svla_so101_pickplace")
    ap.add_argument("--obs", choices=["state", "image"], default="state")
    ap.add_argument("--head", choices=["flow", "l2", "dit"], default="flow",
                    help="flow = MLP flow matching, dit = AdaLN-Zero DiT flow matching, l2 = L2 only (both print L2)")
    ap.add_argument("--root", type=Path, default=None, help="dataset folder (default: data/<dataset>)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--img-size", type=int, default=64)
    ap.add_argument("--budget-s", type=float, default=150.0,
                    help="wall-clock guard per head in seconds; steps run are printed. Use --steps for step-matched runs")
    args = ap.parse_args()
    root = args.root or ROOT / "data" / args.dataset
    if not (root / "data").exists():
        print(f"dataset {args.dataset} not found under {root}. Nothing run.")
        return 0
    if args.obs == "image" and not (root / "videos").exists():
        print(f"no videos/ under {root}; image mode needs the mp4 files. Nothing run.")
        return 0
    t0 = time.time()
    frames_all = None
    if args.obs == "image":
        camera = DATASETS[args.dataset][1]
        raw = cached_frames(Path(root, "videos", camera, "chunk-000", "file-000.mp4"), args.img_size,
                            ROOT / "data" / "cache", f"{args.dataset}_{camera}")
        frames_all = torch.from_numpy(raw).permute(0, 3, 1, 2).contiguous()
    data = {s: load_split(root, args.dataset, s, args, frames_all) for s in ("train", "val")}
    if frames_all is not None:
        import json
        total = json.loads((root / "meta" / "info.json").read_text())["total_frames"]
        assert frames_all.shape[0] == total, f"decoded {frames_all.shape[0]} frames, info.json says {total}"
    dim_names = DATASETS[args.dataset][2]
    print(f"data={args.dataset} obs={args.obs} head={args.head} camera={DATASETS[args.dataset][1] if args.obs == 'image' else '-'} "
          f"H={H} K={K} sample_steps={SAMPLE_STEPS} split_seed={SPLIT_SEED} batch={BATCH} lr={LR} "
          f"steps_cap={args.steps} budget={args.budget_s:.0f}s/head seeds={args.seeds}")
    print(f"train windows={data['train']['n_windows']} val windows={data['val']['n_windows']} "
          f"(split by whole episodes, val_frac=0.2)")
    print()
    runs = []
    for seed in args.seeds:
        r = run_seed(seed, data, args, args.steps)
        runs.append(r)
        res, sr = r["res"], r["steps_run"]
        print("seed=%d steps: " % seed + ", ".join(f"{n} {sr[n][0]}/{args.steps} (last loss {sr[n][1]:.4f})" for n in sr))
        if args.head == "l2":
            print(f"  normalised chunk RMSE (val), L2: {res['l2']:.4f}")
            continue
        print(f"  {'normalised chunk RMSE (val)':<34}{args.head:>10}{'L2':>10}")
        print(f"  {'mean over K=8 draws':<34}{res['flow_mean_k']:>10.4f}{res['l2']:>10.4f}")
        print(f"  {'RMSE of mean of K=8 draws':<34}{res['flow_avg_pred']:>10.4f}{'-':>10}")
        print(f"  {'best-of-K=8 (oracle)':<34}{res['flow_best_k']:>10.4f}{'-':>10}")
        mm = res["mm"]
        print(f"  multimodality of {args.head} draws: 2-means gain {args.head}={mm['flow_gain']:.3f} "
              f"matched-Gaussian={mm['gauss_gain']:.3f} excess(median)={mm['excess_median']:+.3f}")
        print(f"  per-dim RMSE  " + "  ".join(f"{n}: {args.head} {f:.3f} L2 {l:.3f}"
                                             for n, f, l in zip(dim_names, res["dim_flow"], res["dim_l2"])))
    if len(runs) > 1:
        def ms(key):
            v = np.array([r["res"][key] for r in runs], dtype=float)
            return f"{v.mean():.4f}+-{v.std(ddof=1):.4f}"
        print()
        print(f"over {len(runs)} seeds (mean+-std, ddof=1):")
        if args.head == "l2":
            print(f"  L2 {ms('l2')}")
        else:
            print(f"  {args.head} mean-of-K {ms('flow_mean_k')}   L2 {ms('l2')}   {args.head} best-of-K {ms('flow_best_k')}")
            ex = np.array([r["res"]["mm"]["excess_median"] for r in runs])
            print(f"  multimodality excess(median) {ex.mean():+.3f}+-{ex.std(ddof=1):.3f}")
            print(f"  lower mean-of-K RMSE per seed: " + ", ".join(
                f"{s}:{'L2' if r['res']['l2'] < r['res']['flow_mean_k'] else args.head}"
                for s, r in zip(args.seeds, runs)))
    print(f"elapsed {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
