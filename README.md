# FastFlow-WAM

Research code for cross-embodiment action heads in Vision-Language-Action / World-Action models; this phase implements a small verified slice (masked multi-embodiment action chunks, L2 and flow-matching heads, mode-coverage evaluation).

## Architecture

Implemented (Phase A):

```mermaid
flowchart LR
    DS["make_dataset(n, seed)<br/>obs[N,4], action[N,H=4,D=7], mask[N,7], emb_id[N]"] --> OBS["obs MLP"]
    EMB["EmbodimentConditioner<br/>learned per-embodiment embedding"] --> SUM(("+"))
    OBS --> SUM
    SUM --> NET["ChunkMLP v(x_t, t, cond)<br/>inactive dims zeroed in/out"]
    TIME["sinusoidal t-embedding"] --> NET
    NET --> FM["FlowMatchingHead<br/>OT path, u = x1 - x0, logit-normal t, Euler sampler"]
    NET --> L2["L2Head<br/>masked MSE regression"]
    FM --> EVAL["mode_coverage / wilson_ci"]
    L2 --> EVAL
```

Planned (not implemented): `primitives/` MHA+RoPE+KV cache, RMSNorm/SwiGLU, ViT patchifier, AdaLN-Zero DiT action expert, world-action modes A-D, LeRobot/RLDS adapters, training stack, statistics suite, demo.

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]' && .venv/bin/python -m pytest -q && .venv/bin/python scripts/smoke.py
```

## Feature checklist

Status: **done** = code written and a passing test covers it; **planned** = not implemented.

| Area | Feature | Status |
|---|---|---|
| Primitives | Sinusoidal time embedding | done (`tests/test_primitives.py`) |
| Primitives | MHA + RoPE + KV cache (verified vs non-cached) | planned |
| Primitives | RMSNorm / SwiGLU | planned |
| Primitives | ViT patchifier | planned |
| Models | Learned per-embodiment conditioner (ID embedding) | done (`tests/test_conditioner.py`) |
| Models | Velocity network `v(x_t, t, cond)` (MLP, not DiT) | done (`tests/test_masking.py`, `tests/test_flow.py`) |
| Models | AdaLN-Zero DiT action expert | planned |
| Action heads | Plain L2 regression | done (`tests/test_masking.py`, `tests/test_flow.py`) |
| Action heads | Flow matching (OT path, u = x1 - x0, logit-normal t, Euler) | done (`tests/test_flow.py`, `tests/test_masking.py`) |
| Action heads | Flow matching Heun sampler | planned |
| Action heads | DDPM / DDIM | planned |
| Action heads | Discrete AR action tokens | planned |
| Cross-embodiment | Pad to D_max with binary `action_mask` on noise, loss and targets (exact zero grad on inactive dims) | done (`tests/test_masking.py`) |
| Cross-embodiment | Conditioning ablations (naive pad / soft prompts / separate stems) | planned |
| Cross-embodiment | Per-embodiment normalization | planned |
| World-action | Modes A (direct readout), B, C (best-of-N value), D (latent CEM), adaptive gate | planned |
| World-action | Dual timestep (t_video, t_action) | planned |
| Data | Synthetic bimodal two-embodiment dataset (6-DoF / 7-DoF padded to 7) | done (`tests/test_data_eval.py`) |
| Data | LeRobotDataset v3 adapter, state-only (SO-101, episode split, train-only normalisation) | done (`tests/test_lerobot_state.py`) |
| Data | LeRobotDataset v3 adapter, images / multi-task | planned |
| Data | RLDS manifest adapter | planned |
| Data | Temperature mixture sampler p_i ∝ N_i^alpha · w_i | planned |
| Training | AMP, grad accumulation, checkpointing | planned |
| Training | DDP / FSDP wrappers | planned |
| Training | PEFT LoRA / QLoRA, differential LR | planned |
| Training | Forgetting probe | planned |
| Training | Hydra configs, W&B / JSONL tracker, run manifest | planned |
| Eval | Wilson 95% CI | done (`tests/test_data_eval.py`) |
| Eval | Mode coverage and mean distance to nearest mode | done (`tests/test_data_eval.py`) |
| Eval | Per-draw chunk RMSE over active dims (mean-of-K, best-of-K) | done (`tests/test_rmse.py`) |
| Eval | Two-proportion z, McNemar, bootstrap | planned |
| Eval | Power-analysis CLI | planned |
| Eval | Latency / VRAM profiler | planned |
| Eval | Ablation matrix runner | planned |
| Eval | BC compounding-error / DAgger diagnostic | planned |
| Eval | Gradio demo, feasibility memo | planned |

## Verified results

Command (run from the repo root, after the quickstart install):

```bash
.venv/bin/python scripts/smoke.py
```

Setup: seed 0, 3000 Adam steps (lr 2e-3, batch 256) per head, 4096 training and 256 held-out observations (seed 1), 8 samples per observation, flow sampled with 16 Euler steps, mode tolerance 0.15 (RMS over active dims). The device is printed in the header (the script uses CUDA if available, otherwise CPU; these numbers are from the CPU run).

Confidence intervals: the 8 draws of one observation share that observation, so they are clustered and not independent. The Wilson 95% CI is therefore computed over observations, n = 256. An observation counts as a success only if all 8 of its draws are within tol of one of the two modes (the "all draws" rule; the stricter of the two candidate rules). `mode_cov` is the separate per-observation mean over both modes.

L2 baseline: its coverage of 0.000 is by construction, not a general finding. The two modes are exactly +base and -base with equal probability, so the MSE-optimal prediction is their mean (0), and L2 regresses to that mean and hits neither mode. This is a designed failure case; it says nothing about L2 on unimodal or real data.

```
device=cpu seed=0 torch=2.16.0 steps=3000 batch=256 tol=0.15
  trained L2 (direct regression): final batch loss 0.3881
  trained flow matching (Euler, 16 steps): final batch loss 0.1507

head                                       mode_cov  mean_dist    obs_ok   Wilson95 CI (obs)
L2 (direct regression)                        0.000     0.5662     0/256      [0.000, 0.015]
flow matching (Euler, 16 steps)               0.996     0.0654   243/256      [0.915, 0.970]
elapsed 8.1s
ASSERT flow beats L2 (coverage gap >= 0.5, flow mean_dist <= 0.5 x L2): PASS
```

Elapsed time is from one run on the development machine; it is the only line that varies between runs (the rest was identical across two runs with the same seed). The script exits 0 when the assertion passes.

Test suite: `.venv/bin/python -m pytest -q -rs` gave `23 passed in 3.26s` on the development machine, 0 skipped (the real-data test ran because the data is present).

## Real data

Dataset: [`lerobot/svla_so101_pickplace`](https://huggingface.co/datasets/lerobot/svla_so101_pickplace), license apache-2.0. LeRobot v3.0 format, SO-101 arm, 6 joints with values within about ±100 (gripper 0..100), consistent with the LeRobot normalized range; physical unit unconfirmed. 50 episodes, 11939 frames, 30 fps, one task. Data is gitignored under `data/`.

Download (needs the `hf` CLI, and `pyarrow` from the `data` extra):

```bash
hf download lerobot/svla_so101_pickplace --repo-type dataset --include "data/*" --include "meta/*" --local-dir data/svla_so101_pickplace
.venv/bin/pip install -e '.[data]'
```

Run (state-only: no images; CPU; about 15 s here):

```bash
.venv/bin/python scripts/train_real.py
```

Output from the run on the development machine:

```
data=svla_so101_pickplace H=8 K=8 sample_steps=16 seed=0 batch=256 lr=0.002 budget=50s/head
train windows=9480 (40 episodes) val windows=2109 (10 held-out episodes)
train steps run: flow 3000/3000 (last loss 0.1246), L2 3000/3000 (last loss 0.0369)

normalised chunk RMSE (val)             flow        L2
mean over K=8 draws                   0.2875    0.1867
RMSE of mean of K=8 draws             0.2237         -
best-of-K=8 (oracle)                  0.1611         -

per-joint RMSE (val)                    flow        L2
  shoulder_pan                        0.1890    0.1275
  shoulder_lift                       0.2544    0.1932
  elbow_flex                          0.2503    0.1883
  wrist_flex                          0.4005    0.2811
  wrist_roll                          0.1854    0.1165
  gripper                             0.6427    0.3747

lower mean-of-K RMSE: L2
elapsed 15.0s
```

Protocol: `load_state_chunks` in `src/fastflow_wam/data/lerobot_state.py` splits whole episodes with a seeded permutation (40 train / 10 val). Windows are `observation.state[t]` to `action[t:t+8]`; windows that would cross an episode end are dropped, not padded. Normalisation (per-joint mean/std) is computed from train-split frames only, exposed as `train_norm_stats(root, val_frac, seed)` and applied to both splits. Hyperparameters (H=8, batch 256, lr 2e-3, 3000 steps, 16 Euler steps, K=8) were chosen once, before the run, and were not tuned on the val split. RMSE is in units of the train-split std, over the 6 active dims and all 8 horizon steps. "RMSE of mean of K=8 draws" averages the 8 flow samples into one chunk before scoring. "best-of-K" picks the draw closest to ground truth, so it is an oracle, not a deployable number.

Caveats:
- State-only: the policy sees joint state, not the camera images the dataset also contains.
- Single task, 50 episodes, 10 of them held out for evaluation: one run, one seed, no confidence intervals.
- 6 DoF only, so the 7th padded dim is always inactive.
- No embodiment-transfer claim: all data is one SO-101 arm, and the embedding id is only a placeholder.
- On this run L2 beats the flow head on every non-oracle row. Averaging the 8 flow draws lowers flow RMSE from 0.2875 to 0.2237 (so part of the gap is per-draw sampling noise), but it stays above L2's 0.1867. Only best-of-K, which uses ground truth, is below L2. We did not test why the remaining gap exists; no hyperparameter search was run.

## Layout

```
src/fastflow_wam/
  primitives/   sinusoidal time embedding
  models/       conditioner, ChunkMLP velocity net, FlowMatchingHead, L2Head
  data/         synthetic bimodal dataset; lerobot_state (SO-101 state-only loader)
  eval/         wilson_ci, mode_coverage, draw_rmse
scripts/smoke.py
scripts/train_real.py
tests/
```

## Related work (not reproduced here)

- Flow Matching Guide, arXiv:2412.06264
- Diffusion Policy, arXiv:2303.04137
- X-VLA, arXiv:2510.10274
- Fast-WAM, arXiv:2603.16666
