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
| Data | LeRobotDataset v3 adapter | planned |
| Data | RLDS manifest adapter | planned |
| Data | Temperature mixture sampler p_i ∝ N_i^alpha · w_i | planned |
| Training | AMP, grad accumulation, checkpointing | planned |
| Training | DDP / FSDP wrappers | planned |
| Training | PEFT LoRA / QLoRA, differential LR | planned |
| Training | Forgetting probe | planned |
| Training | Hydra configs, W&B / JSONL tracker, run manifest | planned |
| Eval | Wilson 95% CI | done (`tests/test_data_eval.py`) |
| Eval | Mode coverage and mean distance to nearest mode | done (`tests/test_data_eval.py`) |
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

Test suite: `.venv/bin/python -m pytest -q` gave `17 passed in 1.80s` on the development machine.

## Layout

```
src/fastflow_wam/
  primitives/   sinusoidal time embedding
  models/       conditioner, ChunkMLP velocity net, FlowMatchingHead, L2Head
  data/         synthetic bimodal multi-embodiment dataset
  eval/         wilson_ci, mode_coverage
scripts/smoke.py
tests/
```

## Related work (not reproduced here)

- Flow Matching Guide, arXiv:2412.06264
- Diffusion Policy, arXiv:2303.04137
- X-VLA, arXiv:2510.10274
- Fast-WAM, arXiv:2603.16666
