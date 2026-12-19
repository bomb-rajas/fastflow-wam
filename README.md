# FastFlow-WAM

Research code for action heads and world-action models over masked, padded action chunks (D_max = 7). Scope in one line: this is an action / world-action model. There is no language input or language conditioning anywhere in this repo; vision-language backbone work lives in `vla-finetune-lab`, not here.

Cross-embodiment masking (6-DoF and 7-DoF embodiments padded to 7 with a binary mask) is exercised only on the synthetic dataset. Real data (SO-101 and pusht) is single-embodiment per run: each run uses one embedding id and one dataset, and no cross-embodiment transfer is trained or measured.

## Architecture

Implemented; file list in [Layout](#layout).

```mermaid
flowchart LR
    DS["make_dataset(n, seed) or LeRobot state chunks<br/>obs[N,4 or 6], action[N,H,D_MAX=7], mask[N,7], emb_id[N]"] --> OBS["obs features"]
    IMG["ImageEncoder (image mode only)<br/>conv stem, 128-d, one camera"] -. concat .-> OBS
    EMB["EmbodimentConditioner<br/>learned per-embodiment embedding"] --> SUM(("+"))
    OBS --> SUM
    SUM --> NET["ChunkMLP v(x_t, t, cond)<br/>inactive dims zeroed in/out"]
    SUM --> DIT["DiTVelocity v(x_t, t, cond)<br/>tokens = chunk steps, AdaLN-Zero blocks"]
    TIME["sinusoidal t-embedding"] --> NET
    TIME --> DIT
    NET --> FM["FlowMatchingHead<br/>OT path, u = x1 - x0, logit-normal t, Euler sampler"]
    DIT --> DFM["DiTFlowHead<br/>same flow loss and sampler, DiT velocity net"]
    NET --> L2["L2Head<br/>masked MSE regression"]
    FM --> EVAL["draw_rmse / mode_coverage / wilson_ci / McNemar"]
    DFM --> EVAL
    L2 --> EVAL
```

Also implemented and tested, not in the diagram: a DDPM head (eps-prediction, DDIM sampler) and a discrete AR action-token head (causal MHA with KV cache).

World-action models (`src/fastflow_wam/world/`): `JointWAMNet` has an action stream (chunk, own flow time t_a) and a latent stream (future proprioceptive state, Z dims, own flow time t_v) on one shared trunk. Four read-out modes over one checkpoint: A direct readout, B joint denoising, C imagine-then-infer, D forward dynamics (score a candidate chunk by its predicted future latent). Selectors on top of mode A: best-of-16 by latent distance to a goal, and a latent CEM. The latent is the proprioceptive state, not image features. Training uses independent t_a, t_v (dual timestep) or, as an ablation, tied t_v = t_a.

Not implemented: RMSNorm/SwiGLU, ViT patchifier (the image encoder is a conv stem), RLDS adapter, training stack (AMP, DDP, checkpointing), language conditioning.

## Quickstart

```bash
python3 -m venv .venv && .venv/bin/pip install -e '.[dev]' && .venv/bin/python -m pytest -q && .venv/bin/python scripts/smoke.py
```

## Feature checklist

Status: **done** = code written and a passing test covers it; **planned** = not implemented.

| Area | Feature | Status |
|---|---|---|
| Primitives | Sinusoidal time embedding | done (`tests/test_primitives.py`) |
| Primitives | MHA + RoPE + KV cache (verified vs non-cached) | done (`tests/test_attention.py`) |
| Primitives | RMSNorm / SwiGLU | planned |
| Primitives | ViT patchifier | planned |
| Models | Learned per-embodiment conditioner (ID embedding) | done (`tests/test_conditioner.py`) |
| Models | Velocity network `v(x_t, t, cond)` (MLP, not DiT) | done (`tests/test_masking.py`, `tests/test_flow.py`) |
| Models | AdaLN-Zero DiT action expert (2 blocks, zero-init gates; flow-matching head; no VLM or temporal ensembling) | done (`tests/test_dit.py`) |
| Action heads | Plain L2 regression | done (`tests/test_masking.py`, `tests/test_flow.py`) |
| Action heads | Flow matching (OT path, u = x1 - x0, logit-normal t, Euler) | done (`tests/test_flow.py`, `tests/test_masking.py`) |
| Action heads | Flow matching Heun sampler | planned |
| Action heads | DDPM (eps-prediction, T=100 linear schedule) with DDIM sampler (eta 0 and 1) | done (`tests/test_ddpm.py`) |
| Action heads | Discrete AR action tokens (256 uniform bins, causal, KV-cached sampling) | done (`tests/test_ar_tokens.py`) |
| Cross-embodiment | Pad to D_max with binary `action_mask` on noise, loss and targets (exact zero grad on inactive dims) | done (`tests/test_masking.py`) |
| Cross-embodiment | Conditioning ablations (naive pad / soft prompts / separate stems) | planned |
| Cross-embodiment | Per-embodiment normalization | planned |
| World-action | Modes A (direct readout), B (joint video+action), C (imagine-then-infer), D (action-conditioned latent), best-of-16 and latent CEM selectors; adaptive gate planned | done for A-D and both selectors (`tests/test_world_modes.py`, `tests/test_world_selectors.py`); measured below |
| World-action | Dual timestep (independent t_video, t_action noise levels, MLP not DiT; t=0 is noise, t=1 is clean) | done (`tests/test_world_dual_timestep.py`); measured below |
| World-action | Tied-timestep ablation (`--tied-t`: t_video = t_action in training) | done (`tests/test_world_dual_timestep.py`); measured below |
| Action heads | AdaLN-Zero DiT flow head on real SO-101 state (`scripts/train_real.py --head dit`) | done (`tests/test_train_real_eval.py`); measured below |
| Data | Synthetic bimodal two-embodiment dataset (6-DoF / 7-DoF padded to 7) | done (`tests/test_data_eval.py`) |
| Data | LeRobotDataset v3 adapter, state-only (SO-101, episode split, train-only normalisation) | done (`tests/test_lerobot_state.py`) |
| Data | LeRobotDataset v3 adapter, single-camera video frames (ffmpeg decode, 64x64 cache) | done (`tests/test_video.py`, `tests/test_lerobot_state.py`) |
| Data | LeRobotDataset v3 adapter, multi-task | planned |
| Models | Small conv image encoder (4x4 patchify stem, not ViT+RoPE) | done (`tests/test_vision.py`) |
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
| Eval | Draw-based multimodality excess vs matched-spread Gaussian (flow draws only) | done (`tests/test_multimodal.py`) |
| Eval | Exact McNemar test and pooled two-proportion z test | done (`tests/test_significance.py`); McNemar p printed per method in `scripts/wam_modes_compare.py` |
| Eval | Paired episode-clustered bootstrap CI of the RMSE difference | done in `scripts/wam_modes_compare.py` (no unit test) |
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
  trained DDPM (eps-pred, DDIM eta=1, 16 steps): final batch loss 0.0650

head                                       mode_cov  mean_dist    obs_ok   Wilson95 CI (obs)
L2 (direct regression)                        0.000     0.5662     0/256      [0.000, 0.015]
flow matching (Euler, 16 steps)               0.996     0.0654   243/256      [0.915, 0.970]
DDPM (eps-pred, DDIM eta=1, 16 steps)         0.996     0.0520   212/256      [0.777, 0.869]
elapsed 23.5s
ASSERT flow beats L2 (coverage gap >= 0.5, flow mean_dist <= 0.5 x L2): PASS
```

Elapsed time is from one run on the development machine; it is the only line that varies between runs (the rest was identical across two runs with the same seed). The script exits 0 when the assertion passes.

Test suite: `.venv/bin/python -m pytest -q -rs` gave `77 passed, 2 skipped in 18.53s` in a venv with the `data` extra (pyarrow) and no dataset folder (the two real-data tests skip). A fresh clone with only the quickstart's `.[dev]` gave `68 passed, 2 skipped`: the pyarrow-dependent tests skip silently, so install `.[dev,data]` for the full count. Smoke: `.venv/bin/python scripts/smoke.py` exited 0 with `ASSERT flow beats L2 (coverage gap >= 0.5, flow mean_dist <= 0.5 x L2): PASS`.

Action-chunk heads too slow for the smoke budget are compared by `.venv/bin/python scripts/heads_compare.py` (same data, seed and metric; no assert). Output from one CPU run:

```
device=cpu seed=0 torch=2.16.0 steps=3000 batch=256 tol=0.15
head                                           mode_cov  mean_dist    obs_ok   Wilson95 CI (obs)
  trained DiT flow matching (Euler, 16 steps): final batch loss 0.1363
DiT flow matching (Euler, 16 steps)               0.996     0.0290   255/256      [0.978, 0.999]
  trained AR action tokens (256 bins, KV-cached sampling): final batch loss 2.3796
AR action tokens (256 bins, KV-cached sampling)    0.990     0.0683   186/256      [0.669, 0.778]
elapsed 343.0s
```

## World-action modes (measured)

Script: `scripts/wam_modes_compare.py`. Small MLP and conv encoder, not the DiT. 3000 steps, seeds 0-2, batch 256. Each eval window gets an equal budget of 16 scored candidates (best-of-16 and oracle-16 draw 16 mode-A chunks; CEM uses 8 x 2 iterations seeded from one draw). Success means RMSE < tau (0.15 synthetic, 0.25 real; fixed before running).

Goal caveat: the selectors score candidates against the demonstration's own future state (privileged goal). Selection therefore measures goal reaching, not imitation, and the numbers below are an upper bound for what a goal-conditioned selector could do, not a deployable policy.

Mean RMSE over seeds (mean ± sd, ddof=1), chunk RMSE in normalised units:

| Method | synthetic (bimodal, 256 windows) | svla state (263 windows) | svla image 64px (263 windows) |
|---|---|---|---|
| direct (1 mode-A draw) | 0.7115 ± 0.0246 | 0.3773 ± 0.0120 | 0.3061 ± 0.0037 |
| mode B (joint denoising) | 0.6559 ± 0.0336 | 0.3300 ± 0.0076 | 0.2781 ± 0.0005 |
| mode C (imagine-then-infer) | 0.6926 ± 0.0447 | 0.3279 ± 0.0064 | 0.2702 ± 0.0038 |
| best-of-16 (latent score) | 0.1503 ± 0.0090 | 0.2759 ± 0.0025 | 0.2591 ± 0.0061 |
| CEM-16 (latent) | 0.9138 ± 0.0166 | 0.6032 ± 0.0106 | 0.5680 ± 0.0006 |
| oracle-16 (uses the answer) | 0.1121 ± 0.0038 | 0.2228 ± 0.0052 | 0.2060 ± 0.0014 |

Findings from these runs:
- Best-of-16 beats direct in every seed on all three datasets. Paired episode-clustered bootstrap CIs of the difference exclude 0 (per-seed intervals are printed by the script).
- Modes B and C beat direct on the real data in every seed. On synthetic data their CIs cross 0 in 4 of the 6 seed-method pairs, so the gain there is small and not established.
- Latent CEM is much worse than direct in every run (0/263 and 0/256 successes). A diagnostic on synthetic seed 0 (one-off script, not committed) showed the CEM search barely lowers the latent cost (demo 0.0299, init 0.8511, CEM 0.8315), so the local search from one draw does not reach the mode the goal lies in. The scorer is not being exploited. Hyperparameters were not tuned on the eval split.
- The latent forward model is accurate on held-out windows (RMSE to the demo future state 0.08 synthetic, 0.16-0.18 real, vs 0.30 and 0.43 for persistence).

Dual vs tied timesteps (`--tied-t` ablation: training uses t_video = t_action; same seeds, 3000 steps). Mode-A readout (direct, one draw), mean RMSE over seeds (mean ± sd, ddof=1):

| training | synthetic (256 windows) | svla state (263 windows) |
|---|---|---|
| dual timestep (independent t_a, t_v) | 0.7115 ± 0.0246 | 0.3773 ± 0.0120 |
| tied timestep (t_v = t_a) | 0.7185 ± 0.0106 | 0.4302 ± 0.0110 |

Per-seed direct success (RMSE < tau) on svla: dual 56, 72, 62 of 263; tied 0, 1, 0 of 263. On synthetic the two are within one sd. On svla the tied model's mode-A readout is worse, but this does not isolate the effect of separate timesteps (see caveat below).

Caveat: tied training breaks the mode-A readout. Mode A holds t_v = 0 while t_a sweeps, a state a tied-trained net never saw (tied training only sees t_v = t_a), so the mode-A gap is confounded by a train/test mismatch. Mode B (joint denoising, both times move together) is the on-distribution comparison.

Tied-trained mode B and C from the same tied runs (svla state, 3 seeds, mean ± sd, ddof=1): mode B 0.3085 ± 0.0041, mode C 0.3529 ± 0.0139. Synthetic: mode B 0.6541 ± 0.0294, mode C 0.7455 ± 0.0780. Dual-trained, from the table above: svla mode B 0.3300 ± 0.0076, mode C 0.3279 ± 0.0064; synthetic mode B 0.6559 ± 0.0336, mode C 0.6926 ± 0.0447. On svla tied mode B is lower than dual (0.3085 vs 0.3300) and tied mode C is higher (0.3529 vs 0.3279); on synthetic the B and C differences are within one sd. Three seeds, not a tuned comparison. The `act_valid` fix in `dual_timestep_loss` does not change these runs: `wam_modes_compare.py` passes an all-true `act_valid`. Commands: `.venv/bin/python scripts/wam_modes_compare.py --dataset svla_so101_pickplace --obs state --seeds 0 1 2 [--tied-t]` and `... --dataset synthetic --seeds 0 1 2 [--tied-t]`.

Caveats: 3 seeds only, so sd is rough. Wilson CIs in the script treat windows as independent (windows from one episode are correlated); McNemar p-values in the script (exact, per method vs direct) also treat windows as independent, so they are optimistic on real data. The latent is the proprioceptive future state, not image features. pusht was not run because `data/pusht` is not in this checkout. Commands: `.venv/bin/python scripts/wam_modes_compare.py --dataset synthetic --seeds 0 1 2`, `... --dataset svla_so101_pickplace --obs state --seeds 0 1 2`, `... --dataset svla_so101_pickplace --obs image --seeds 0 1 2`. Training time per seed on one CPU thread: synthetic 35-98 s, svla state 18-28 s, svla image 326-534 s.

## Real data

Two LeRobot v3.0 datasets, each trained as its own run with its own embedding id (svla 0, pusht 1). No cross-embodiment training is done. Dataset folders are never committed; they live under `data/<name>` or in the folder passed with `--root`, and the tests read `FASTFLOW_DATASETS` when it is set.

- [`lerobot/svla_so101_pickplace`](https://huggingface.co/datasets/lerobot/svla_so101_pickplace), apache-2.0. SO-101 arm, 6 active dims (padded to 7), 50 episodes, 11939 frames, 30 fps. Camera used: `observation.images.up` (640x480 AV1). Joint unit unconfirmed (values within about ±100, gripper 0..100).
- [`lerobot/pusht`](https://huggingface.co/datasets/lerobot/pusht), 2-D action (padded to 7), 206 episodes, 25650 frames, 10 fps. Camera: `observation.image` (96x96 AV1). Action units and the names motor_0/motor_1 are placeholders, unconfirmed.

Download (neither command was run in this session; local copies of both datasets were used):

```bash
hf download lerobot/svla_so101_pickplace --repo-type dataset --include "data/*" --include "meta/*" --include "videos/observation.images.up/*" --local-dir data/svla_so101_pickplace
hf download lerobot/pusht --repo-type dataset --local-dir data/pusht
.venv/bin/pip install -e '.[data]'
```

Image mode decodes the mp4 with the `ffmpeg` binary (PATH, then `/opt/homebrew/bin`, `/usr/local/bin`); no Python video package is added. Frames are area-downscaled to 64x64 (aspect not kept), cached as uint8 `.npy` under `data/cache/`, and the decoded frame count is asserted equal to `total_frames` in `meta/info.json`. The encoder is a 4x4 stride-4 patchify conv plus two stride-2 convs and a linear map to 128 dims (`src/fastflow_wam/models/vision.py`), trained end-to-end with each head.

Commands (each row of the table below is one of these, with 3 seeds):

```bash
.venv/bin/python scripts/train_real.py --dataset svla_so101_pickplace --obs state --steps 3000 --seeds 0 1 2
.venv/bin/python scripts/train_real.py --dataset svla_so101_pickplace --obs state --steps 800 --seeds 0 1 2
.venv/bin/python scripts/train_real.py --dataset svla_so101_pickplace --obs image --steps 800 --seeds 0 1 2
.venv/bin/python scripts/train_real.py --dataset pusht --obs state --steps 3000 --seeds 0 1 2
.venv/bin/python scripts/train_real.py --dataset pusht --obs state --steps 800 --seeds 0 1 2
.venv/bin/python scripts/train_real.py --dataset pusht --obs image --steps 800 --seeds 0 1 2
```

Results, 3 seeds (0, 1, 2). Normalised chunk RMSE on held-out episodes (svla: 10 of 50 episodes; pusht: 41 of 206; split by whole episodes, seed 0), lower is better. Std is ddof=1 over training seeds only. The table is hand-summarised from the blocks below; the blocks are verbatim output of `scripts/train_real.py` (the logs are in a scratch folder and are not committed).

| dataset | obs | steps | flow mean-of-K | L2 | flow best-of-K (oracle) | lower mean-of-K | multimodality excess |
|---|---|---|---|---|---|---|---|
| svla | state | 3000 | 0.2859 ± 0.0061 | 0.1857 ± 0.0017 | 0.1622 ± 0.0018 | L2 (3/3) | +0.345 ± 0.025 |
| svla | state | 800 | 0.3407 ± 0.0075 | 0.2004 ± 0.0016 | 0.2069 ± 0.0023 | L2 (3/3) | +0.285 ± 0.020 |
| svla | image (up) | 800 | 0.3279 ± 0.0115 | 0.1943 ± 0.0035 | 0.1987 ± 0.0049 | L2 (3/3) | +0.231 ± 0.020 |
| pusht | state | 3000 | 0.5320 ± 0.0036 | 0.3799 ± 0.0034 | 0.2490 ± 0.0026 | L2 (3/3) | +0.347 ± 0.003 |
| pusht | state | 800 | 0.5630 ± 0.0073 | 0.3871 ± 0.0062 | 0.2659 ± 0.0024 | L2 (3/3) | +0.327 ± 0.001 |
| pusht | image (96→64) | 800 | 0.5421 ± 0.0508 | 0.3209 ± 0.0058 | 0.2679 ± 0.0184 | L2 (3/3) | +0.281 ± 0.007 |

DiT flow head (`--head dit`, AdaLN-Zero `DiTFlowHead`), svla state, 3000 steps, 3 seeds, all seeds step-matched at 3000/3000 (`--budget-s 1e9` so the 150 s wall-clock guard cannot truncate). L2 was retrained with the same seeds and reproduces the first table row exactly (0.1857 ± 0.0017). Command: `.venv/bin/python scripts/train_real.py --dataset svla_so101_pickplace --obs state --head dit --steps 3000 --seeds 0 1 2 --budget-s 1e9`.

| dataset | obs | steps | dit mean-of-K | L2 | dit best-of-K (oracle) | lower mean-of-K | multimodality excess |
|---|---|---|---|---|---|---|---|
| svla | state | 3000 | 0.2172 ± 0.0018 | 0.1857 ± 0.0017 | 0.1210 ± 0.0032 | L2 (3/3) | +0.390 ± 0.010 |

The MLP flow head at 3000 steps (first table row) is 0.2859 ± 0.0061, so the DiT head has lower mean-of-K RMSE than the MLP flow head here, but L2 is still lower in every seed. An earlier run under the 150 s guard was truncated on seeds 0 and 1 (1705 and 2675 of 3000 steps, mean-of-K 0.2285 ± 0.0105); it is superseded by the step-matched numbers above.

Seed 0, svla state 3000 (the original README run, reproduced exactly): flow 0.2875, L2 0.1867, mean of the 8 flow draws 0.2237, best-of-K 0.1611.

Verbatim "over 3 seeds" blocks (copied from the six runs; the per-seed lines above each block are in the logs):

```
## svla_state_3000
over 3 seeds (mean+-std, ddof=1):
  flow mean-of-K 0.2859+-0.0061   L2 0.1857+-0.0017   flow best-of-K 0.1622+-0.0018
  multimodality excess(median) +0.345+-0.025
  lower mean-of-K RMSE per seed: 0:L2, 1:L2, 2:L2
## svla_state_800
over 3 seeds (mean+-std, ddof=1):
  flow mean-of-K 0.3407+-0.0075   L2 0.2004+-0.0016   flow best-of-K 0.2069+-0.0023
  multimodality excess(median) +0.285+-0.020
  lower mean-of-K RMSE per seed: 0:L2, 1:L2, 2:L2
## svla_image_800
over 3 seeds (mean+-std, ddof=1):
  flow mean-of-K 0.3279+-0.0115   L2 0.1943+-0.0035   flow best-of-K 0.1987+-0.0049
  multimodality excess(median) +0.231+-0.020
  lower mean-of-K RMSE per seed: 0:L2, 1:L2, 2:L2
## pusht_state_3000
over 3 seeds (mean+-std, ddof=1):
  flow mean-of-K 0.5320+-0.0036   L2 0.3799+-0.0034   flow best-of-K 0.2490+-0.0026
  multimodality excess(median) +0.347+-0.003
  lower mean-of-K RMSE per seed: 0:L2, 1:L2, 2:L2
## pusht_state_800
over 3 seeds (mean+-std, ddof=1):
  flow mean-of-K 0.5630+-0.0073   L2 0.3871+-0.0062   flow best-of-K 0.2659+-0.0024
  multimodality excess(median) +0.327+-0.001
  lower mean-of-K RMSE per seed: 0:L2, 1:L2, 2:L2
## pusht_image_800
over 3 seeds (mean+-std, ddof=1):
  flow mean-of-K 0.5421+-0.0508   L2 0.3209+-0.0058   flow best-of-K 0.2679+-0.0184
  multimodality excess(median) +0.281+-0.007
  lower mean-of-K RMSE per seed: 0:L2, 1:L2, 2:L2
```

Multimodality excess: for each val observation, the 8 flow draws are split into two clusters (2-means) and the within-observation variance removed by the split is compared with that of 8 draws from a Gaussian with the same per-dim mean and std, over the active dims only. The Gaussian control depends on the dataset's active dim count: 0.195 on svla (6 dims), 0.246 on pusht (2 dims), constant across seeds. The excess is the median over observations of flow minus Gaussian, so excesses are only comparable within a dataset. It measures the trained flow model's sample distribution, not the data's conditional action distribution: positive excess says the flow draws are more clustered than a Gaussian, not that the demonstrations are multimodal. A data-side control (kNN neighbours in state space) was tried and rejected: on synthetic data it scored a unimodal set (0.908) above a bimodal one (0.886).

Vision (800-step rows only, same budget): on svla, adding the up-camera leaves the gap almost unchanged. L2 goes 0.2004 to 0.1943 (diff 0.006, about 1.7 std of the image runs' spread) and flow goes 0.3407 to 0.3279 (diff 0.013, about 1 std). The flow-minus-L2 gap goes 0.140 to 0.134; L2 still wins all 3 seeds. On pusht, vision helps L2 much more: 0.3871 to 0.3209. Flow barely moves (0.5630 to 0.5421) with a seed std of 0.05, so the gap widens from 0.176 to 0.221. These are 3-seed results on one split; the ranking did not change in any run, so vision does not reverse the L2 advantage here.

Why L2 wins on RMSE here: flow's draws are spread out and best-of-K is much lower than mean-of-K, so the draws contain good actions but any single draw is far from the target. Averaging the 8 draws recovers part of the gap (svla seed 0: 0.2875 to 0.2237) but it stays above L2. The scoring is RMSE of one chunk, which rewards the conditional mean; that favours L2 by construction. A mode-seeking downstream or a coverage metric would score the flow draws differently. Whether the demonstrations are actually multimodal is not established by these runs.

Protocol: `load_chunks` in `src/fastflow_wam/data/lerobot_state.py` splits whole episodes with a seeded permutation (val_frac 0.2, split seed 0). Windows are `observation.state[t]` (plus the camera frame at frame index `t` in image mode) to `action[t:t+8]`; windows that would cross an episode end are dropped. Normalisation (per-dim mean/std) comes from train-split frames only. H=8, batch 256, lr 2e-3, K=8 draws, 16 Euler steps. Hyperparameters were set once before the runs and not tuned on the val split. The 800-step cap was chosen after the first image run hit the 150 s per-head wall-clock guard (flow 997 steps, L2 1071); all six MLP rows reached their step cap (800/800 or 3000/3000), so the guard truncated nothing in those six MLP rows. The DiT runs are a separate case: seeds 0 and 1 were truncated (see the DiT section). RMSE is in units of the train-split std over active dims and horizon steps. "best-of-K" uses ground truth, so it is an oracle.

Caveats:
- Image mode uses one camera at 64x64 with a small encoder trained from scratch; no augmentation, no pretrained backbone, no tuning.
- 3 seeds, one fixed episode split, 10 val episodes for svla and 41 for pusht. The std is over training seeds only; the split is not resampled.
- The 3000-step and 800-step rows are different budgets; the vision comparison uses only the 800-step rows.
- The pusht image run used 96x96 source frames downscaled to 64x64; the svla image run used the 640x480 source downscaled to 64x64 (aspect not kept).
- Each dataset is its own run. The embedding id and the padding masks are exercised with D=6 (svla) and D=2 (pusht); cross-embodiment transfer is not tested.
- Joint and pusht action units are unconfirmed; so is the physical meaning of motor_0/motor_1.
- Not done: hyperparameter search, longer training, more val samples, a data-side multimodality measure.
- Single-task datasets; svla uses one camera; pusht has no T-block pose in its state, so state-only pusht runs are information-limited.

## Layout

```
src/fastflow_wam/
  primitives/   embeddings.py (sinusoidal time embedding); attention.py (MHA with RoPE and a functional KV cache)
  models/       conditioner.py; velocity.py (ChunkMLP); heads.py (FlowMatchingHead, L2Head); dit.py (DiTVelocity, DiTFlowHead);
                ddpm_head.py; ar_head.py (ARTokenHead); vision.py (ImageEncoder, conv stem)
  world/        dual_timestep.py (JointWAMNet, dual_timestep_loss, tied_t ablation); modes.py (modes A-D); latent_cem.py
  data/         synthetic.py (bimodal, 6/7-DoF padded); lerobot_state.py (state chunks, optional camera row map); video.py (ffmpeg decode + cache)
  eval/         metrics.py (wilson_ci, mode_coverage, draw_rmse, mcnemar_exact, two_proportion_z); multimodal.py (draw_split_excess)
scripts/smoke.py              L2 vs flow vs DDPM on synthetic data, asserts flow beats L2
scripts/heads_compare.py      DiT flow vs AR tokens on synthetic data (no assert)
scripts/train_real.py         --head flow | dit | l2 on LeRobot state or image data, held-out episodes
scripts/wam_modes_compare.py  world-action modes A-D and selectors; McNemar and bootstrap; --tied-t ablation
tests/
```

## Related work (not reproduced here)

- Flow Matching Guide, arXiv:2412.06264
- Diffusion Policy, arXiv:2303.04137
- X-VLA, arXiv:2510.10274
- Fast-WAM, arXiv:2603.16666
