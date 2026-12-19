"""Mode coverage of the heads too slow for smoke.py's 90 s budget: DiT flow matching and AR action tokens.

Same data, budget and metric as smoke.py (reuses its train/evaluate); prints only, no pass/fail assert.
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import torch  # noqa: E402

from smoke import DEVICE, N_EVAL, N_TRAIN, SAMPLE_STEPS, SEED, STEPS, TOL, evaluate, train  # noqa: E402
from fastflow_wam.data.synthetic import D_MAX, H, make_dataset  # noqa: E402
from fastflow_wam.eval.metrics import wilson_ci  # noqa: E402
from fastflow_wam.models.ar_head import ARTokenHead  # noqa: E402
from fastflow_wam.models.dit import DiTFlowHead  # noqa: E402


def main():
    torch.set_num_threads(1)
    torch.manual_seed(SEED)
    print(f"device={DEVICE} seed={SEED} torch={torch.__version__} steps={STEPS} batch=256 tol={TOL}")
    t0 = time.time()
    train_d, eval_d = make_dataset(N_TRAIN, seed=SEED), make_dataset(N_EVAL, seed=SEED + 1)
    heads = {
        f"DiT flow matching (Euler, {SAMPLE_STEPS} steps)": (DiTFlowHead(obs_dim=4, H=H, D=D_MAX).to(DEVICE), True),
        "AR action tokens (256 bins, KV-cached sampling)": (ARTokenHead(obs_dim=4, H=H, D=D_MAX).to(DEVICE), False),
    }
    print(f"{'head':<46}{'mode_cov':>9}{'mean_dist':>11}{'obs_ok':>10}{'Wilson95 CI (obs)':>20}")
    for name, (head, is_flow) in heads.items():
        final_loss = train(head, train_d)
        head.eval()
        cov = evaluate(head, eval_d, is_flow)
        lo, hi = wilson_ci(cov["obs_ok_k"], cov["obs_n"])
        print(f"  trained {name}: final batch loss {final_loss:.4f}")
        print(f"{name:<46}{cov['coverage']:>9.3f}{cov['mean_nearest_dist']:>11.4f}"
              f"{str(cov['obs_ok_k']) + '/' + str(cov['obs_n']):>10}{'[%.3f, %.3f]' % (lo, hi):>20}")
    print(f"elapsed {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
