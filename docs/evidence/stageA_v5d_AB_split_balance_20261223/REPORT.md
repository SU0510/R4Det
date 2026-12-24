# Stage A v5d-AB-split loss-balance calibration report (2026-12-23)

## Scope and protocol

- Config lineage: `TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_sample_logstd.py` -> `AB_split_occ.py` -> `balance1/2/3.py`.
- Final candidate: `configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_v5d_AB_split_balance3.py`.
- Calibration: 500 optimizer steps, seed 0, GPU4, fresh `pretrained_tj4d.pth` init, exact config, deterministic.
- Gradient attribution: fixed `[10188, 5281]` one batch at step0/250/499; step499 additionally verified on 4 batches (`probe_mb4`).
- Reported shares are median `rssm_all` gradient norms among `L_KL`, `L_forecast`, `L_post_recon`, `L_prior_recon`.

## Core-loss share trajectory (rssm_all, %)

| candidate | step | KL | forecast | post_recon | prior_recon |
|---|---:|---:|---:|---:|---:|
| AB-split base | 0 | 38.6 | 20.8 | 32.5 | 8.1 |
| AB-split base | 250 | 4.7 | 26.9 | 63.4 | 5.1 |
| AB-split base | 499 | 1.4 | 16.0 | 79.0 | 3.7 |
| balance1 (fc3.0/post1.25/prior0.75) | 0 | 37.8 | 30.5 | 19.9 | 11.9 |
| balance1 | 250 | 2.0 | 41.6 | 48.8 | 7.6 |
| balance1 | 499 | 3.1 | 49.9 | 30.7 | 16.3 |
| balance2 (fc2.5/post1.6/prior0.60) | 0 | 38.5 | 25.9 | 25.9 | 9.7 |
| balance2 | 250 | 2.7 | 35.5 | 54.2 | 7.7 |
| balance2 | 499 | 5.0 | 34.1 | 57.3 | 3.5 |
| **balance3 (fc2.5/post1.6/prior0.65)** | 0 | **38.21** | **25.68** | **25.70** | **10.42** |
| **balance3** | 250 | **2.62** | **39.93** | **50.17** | **7.28** |
| **balance3 (1 batch)** | 499 | **1.86** | **35.20** | **52.43** | **10.52** |
| **balance3 (4 batches)** | 499 | **2.02** | **37.19** | **50.46** | **10.33** |

## Balance3 channel/structure checks

- `prior_logstd` gradient: step0 KL 1.4936 vs prior_recon 0.0749; step250 KL 0.00956 vs prior_recon 0.02135; step499 KL 0.00685 vs prior_recon 0.01286. Both paths active.
- `prior_occ_head` vs `prior_occ_cont_head` at step499: 0.1180 vs 0.1191; occupancy and continuous heads both receive comparable gradient.
- Step499 per-channel prior_recon gradient: occ 0.2682, vel 0.0796, z 0.0757, rcs 0.0100; all non-zero (rcs remains weakest, unchanged from base).
- Forecast/prior-only paths remain active; balance3 does not introduce a single-term collapse at step250->499.

## 500-step smoke summary

- config: `balance3`; elapsed 1156.1 s; peak 22.024 GiB; `finite=true`.
- final step499: KL raw 0.2051, clamped_ratio 0.0, prior_std 0.8019, posterior_std 0.7634.
- mean losses: forecast 0.3480, post_recon 0.0677, prior_recon 0.0371, KL 0.1437.
- all logged per-loss values finite; no NaN/OOM.

## Decision

Select **balance3** as the final Stage A v5d-AB-split configuration:
- late KL/forecast/post shares are inside the calibrated healthy range;
- prior_recon is 10.3% (slightly above the nominal 6-9% band, but stable and far above balance2's 3.5% late collapse; v5c reference was 9.4%);
- 4-batch validation reproduces the one-batch step499 shares within ~2 percentage points;
- prior_logstd and both occupancy/continuous heads remain alive.

Artifacts: `v5d_AB_split_balance3_short500.json`, `probe/` (JSON+logs for step0/250/499), `probe_mb4/` (4-batch step499).
