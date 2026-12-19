"""Train FlowMatchingHead and L2Head on SO-101 train episodes; evaluate on held-out episodes (CPU, seeded).

Hyperparameters were chosen once (same optimiser as scripts/smoke.py) and NOT tuned on the val split.
"""
import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from fastflow_wam.data.lerobot_state import D_MAX, SO101_DOF, load_state_chunks, pad_action  # noqa: E402
from fastflow_wam.eval.metrics import draw_rmse  # noqa: E402
from fastflow_wam.models.heads import FlowMatchingHead, L2Head  # noqa: E402

DATA = ROOT / "data" / "svla_so101_pickplace"
JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
SEED = 0
H = 8
BATCH, LR = 256, 2e-3
K, SAMPLE_STEPS = 8, 16
BUDGET_S = 50.0  # wall-clock cap per head; the printed step count shows what actually ran


def train(head, obs, act, mask, emb, steps):
    opt = torch.optim.Adam(head.parameters(), lr=LR)
    t0, done, loss = time.time(), 0, float("nan")
    while done < steps and time.time() - t0 < BUDGET_S:
        idx = torch.randint(0, obs.shape[0], (BATCH,))
        step_loss = head.loss(obs[idx], act[idx], mask[idx], emb[idx])
        opt.zero_grad()
        step_loss.backward()
        opt.step()
        done, loss = done + 1, float(step_loss.detach())
    return done, loss


@torch.no_grad()
def evaluate(flow, l2, obs, act, mask, emb):
    n = obs.shape[0]
    torch.manual_seed(SEED + 1)
    rep = lambda x: x.repeat_interleave(K, 0)  # noqa: E731
    fs = flow.sample(rep(obs), rep(mask), rep(emb), steps=SAMPLE_STEPS).reshape(n, K, H, D_MAX).numpy()
    ls = l2.sample(obs, mask, emb).numpy()[:, None]  # [n,1,H,D]
    gt, mk = act.numpy(), mask.numpy()
    flow_draws = draw_rmse(fs, gt, mk)  # [n,K]
    return {
        "flow_mean_k": flow_draws.mean(),
        "flow_avg_pred": draw_rmse(fs.mean(1, keepdims=True), gt, mk).mean(),  # score the K-draw average chunk
        "flow_best_k": flow_draws.min(1).mean(),  # oracle: picks the draw closest to ground truth
        "l2": draw_rmse(ls, gt, mk).mean(),
        "flow_joint": np.sqrt(((fs - gt[:, None]) ** 2)[..., :SO101_DOF].mean((0, 1, 2))),
        "l2_joint": np.sqrt(((ls - gt[:, None]) ** 2)[..., :SO101_DOF].mean((0, 1, 2))),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=3000)
    args = ap.parse_args()
    if not (DATA / "data").exists():
        print(f"SO-101 data not found at {DATA}. See README 'Real data' for the download command. Nothing run.")
        return 0
    t0 = time.time()
    tr_obs, tr_act, tr_mask, tr_emb = load_state_chunks(DATA, horizon=H, split="train", seed=SEED)
    va_obs, va_act, va_mask, va_emb = load_state_chunks(DATA, horizon=H, split="val", seed=SEED)
    train_t = [torch.from_numpy(x) for x in (tr_obs, pad_action(tr_act), tr_mask, tr_emb)]
    val_t = [torch.from_numpy(x) for x in (va_obs, pad_action(va_act), va_mask, va_emb)]

    heads, steps_run = {}, {}
    for name, cls in (("L2", L2Head), ("flow", FlowMatchingHead)):
        torch.manual_seed(SEED)
        head = cls(obs_dim=SO101_DOF, H=H, D=D_MAX)
        steps_run[name] = train(head, *train_t, args.steps)
        head.eval()
        heads[name] = head
    res = evaluate(heads["flow"], heads["L2"], *val_t)

    print(f"data=svla_so101_pickplace H={H} K={K} sample_steps={SAMPLE_STEPS} seed={SEED} "
          f"batch={BATCH} lr={LR} budget={BUDGET_S:.0f}s/head")
    print(f"train windows={len(tr_obs)} (40 episodes) val windows={len(va_obs)} (10 held-out episodes)")
    print(f"train steps run: flow {steps_run['flow'][0]}/{args.steps} (last loss {steps_run['flow'][1]:.4f}), "
          f"L2 {steps_run['L2'][0]}/{args.steps} (last loss {steps_run['L2'][1]:.4f})")
    print()
    print(f"{'normalised chunk RMSE (val)':<34}{'flow':>10}{'L2':>10}")
    print(f"{'mean over K=8 draws':<34}{res['flow_mean_k']:>10.4f}{res['l2']:>10.4f}")
    print(f"{'RMSE of mean of K=8 draws':<34}{res['flow_avg_pred']:>10.4f}{'-':>10}")
    print(f"{'best-of-K=8 (oracle)':<34}{res['flow_best_k']:>10.4f}{'-':>10}")
    print()
    print(f"{'per-joint RMSE (val)':<34}{'flow':>10}{'L2':>10}")
    for j, name in enumerate(JOINTS):
        print(f"{'  ' + name:<34}{res['flow_joint'][j]:>10.4f}{res['l2_joint'][j]:>10.4f}")
    print()
    winner = "L2" if res["l2"] < res["flow_mean_k"] else "flow"
    print(f"lower mean-of-K RMSE: {winner}")
    print(f"elapsed {time.time() - t0:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
