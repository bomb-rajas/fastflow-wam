"""Train L2 and flow-matching heads on the synthetic bimodal dataset and compare mode coverage (CPU, seeded)."""
import sys
import time

import numpy as np
import torch

from fastflow_wam.data.synthetic import make_dataset, bimodal_modes, H, D_MAX
from fastflow_wam.eval.metrics import mode_coverage, wilson_ci
from fastflow_wam.models.heads import FlowMatchingHead, L2Head

SEED = 0
N_TRAIN, N_EVAL, K = 4096, 256, 8
STEPS, BATCH, LR = 3000, 256, 2e-3
SAMPLE_STEPS, TOL = 16, 0.15


def train(head, d):
    torch.manual_seed(SEED)
    obs, act, mask, emb = [torch.tensor(d[k]) for k in ("obs", "action", "mask", "emb_id")]
    opt = torch.optim.Adam(head.parameters(), lr=LR)
    for _ in range(STEPS):
        idx = torch.randint(0, obs.shape[0], (BATCH,))
        loss = head.loss(obs[idx], act[idx], mask[idx], emb[idx])
        opt.zero_grad()
        loss.backward()
        opt.step()
    return float(loss.detach())


def evaluate(head, ev, is_flow):
    torch.manual_seed(SEED + 1)
    obs = torch.tensor(ev["obs"]).repeat_interleave(K, 0)
    mask = torch.tensor(ev["mask"]).repeat_interleave(K, 0)
    emb = torch.tensor(ev["emb_id"]).repeat_interleave(K, 0)
    out = head.sample(obs, mask, emb, steps=SAMPLE_STEPS) if is_flow else head.sample(obs, mask, emb)
    samples = out.numpy().reshape(N_EVAL, K, H, D_MAX)
    modes = bimodal_modes(ev["obs"], ev["mask"])
    return mode_coverage(samples, modes, ev["mask"], TOL)


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)  # seeds head initialisation
    print(f"device=cpu seed={SEED} torch={torch.__version__} steps={STEPS} batch={BATCH} tol={TOL}")
    t0 = time.time()
    train_d = make_dataset(N_TRAIN, seed=SEED)
    eval_d = make_dataset(N_EVAL, seed=SEED + 1)
    heads = {
        "L2 (direct regression)": (L2Head(obs_dim=4, H=H, D=D_MAX), False),
        f"flow matching (Euler, {SAMPLE_STEPS} steps)": (FlowMatchingHead(obs_dim=4, H=H, D=D_MAX), True),
    }
    rows = {}
    for name, (head, is_flow) in heads.items():
        final_loss = train(head, train_d)
        head.eval()
        cov = evaluate(head, eval_d, is_flow)
        lo, hi = wilson_ci(cov["within_tol_k"], cov["within_tol_n"])
        rows[name] = (cov, lo, hi)
        print(f"  trained {name}: final batch loss {final_loss:.4f}")
    print()
    print(f"{'head':<42}{'mode_cov':>9}{'mean_dist':>11}{'within_tol':>13}{'Wilson95 CI':>20}")
    for name, (cov, lo, hi) in rows.items():
        ws = f"{cov['within_tol_k']}/{cov['within_tol_n']}"
        print(f"{name:<42}{cov['coverage']:>9.3f}{cov['mean_nearest_dist']:>11.4f}{ws:>13}"
              f"{'[%.3f, %.3f]' % (lo, hi):>20}")
    print(f"elapsed {time.time() - t0:.1f}s")

    l2, flow = rows["L2 (direct regression)"][0], rows[next(k for k in rows if k.startswith("flow"))][0]
    ok = (flow["coverage"] >= 0.8 and l2["coverage"] <= 0.2
          and flow["coverage"] - l2["coverage"] >= 0.5
          and flow["mean_nearest_dist"] <= 0.5 * l2["mean_nearest_dist"])
    print("ASSERT flow beats L2 (coverage gap >= 0.5, flow mean_dist <= 0.5 x L2):", "PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
