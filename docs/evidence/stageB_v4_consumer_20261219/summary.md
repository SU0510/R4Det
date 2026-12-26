# Stage B v4 strong: smoke + split gradient attribution + strict history consumer

Date: 2026-12-19 (UTC+8)
GPU: GPU7 `GPU-a29849fe-add2-351c-878e-b6b103bb091e` (GPU5/6 training untouched)
Checkpoint: `/data/lurui/work_dirs/predpretrain_stageA_v4_global_l1_weighted_seed0_gpu5_20261218/epoch_2.pth`
Config: `configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v4_strong_18e.py`
Tool: `tools/probe_stageB_v4_consumer_20261219.py`

## 1. Changes exercised

- `MotionAlignedRSSMFusion`: opt-in `history_consumer` strict branch:
  pre-current `h_prev/z_prev -> identity transition -> prior_mu -> output_proj
  -> own per-channel spatial-RMS norm -> zero-init 1x1 gate residual`.
  No current-feat content is read by the branch; no encoder/posterior/alignment
  in the branch path.
- `R4Det.extract_feat`: captures pre-current history state, calls the strict
  branch, adds residual to the fused BEV feature before the detection head.
- Config: `future_write=None`, `bptt_steps=2`, `forecast_occ` + `posterior_occ`
  from Stage A v4, balanced no-free KL, `use_box3d_supervision=True`,
  `history_consumer.enabled=True`, `load_from` set to Stage A v4 ep2 for this run.

## 2. 1-batch smoke (bs=2, full depth loss)

| run | total loss | finite | peak memory | seconds | load notes |
|---|---:|---|---:|---:|---|
| pre-consumer (consumer off) | 4.5460 | True | 19.78 GiB | 3.18 | missing 0, unexpected 1 (`pts_bbox_head.sgcb_refiner._kpt_units`) |
| post-consumer (consumer on, zero gate) | 4.5583 | True | 21.21 GiB | 3.24 | missing 2 (`history_gate.weight/bias`, expected zero-init), unexpected same 1 |

Post-consumer residual norm = 0.0 (zero gate), gate grad norm = 0.8808
(non-zero, so the gate opens from the first detection backward). The slight
loss difference is from forward RNG/model-build state; no gate residual was
injected at step 0.

## 3. Split gradient attribution (bs=1; depth_net eval for bs1; depth loss
stubbed because it is non-RSSM)

Pre-consumer (consumer off):

| term | loss | prior_mu grad | transition grad | history_gate grad |
|---|---:|---:|---:|---:|
| L_KL | 0.00951 | 0.002264 | 0.003348 | n/a |
| L_forecast | 0.27372 | 0 | 0.030769 | n/a |
| L_post_recon | 0.01075 | 0 | 0.004698 | n/a |
| L_det_box | 4.73383 | 0 | 0.385795 | n/a |
| L_det_sgcb | 0.12869 | 0 | 0.043757 | n/a |
| L_props_latter | 0.02718 | 0 | 0.019446 | n/a |

Post-consumer, after 1 probe-only SGD gate step (`gate_lr=0.05`; gate param
norm after update 0.03584; not persisted):

| term | loss | prior_mu grad | transition grad | history_gate grad |
|---|---:|---:|---:|---:|
| L_KL | 0.00951 | 0.002264 | 0.003354 | 0 |
| L_forecast | 0.27372 | 0 | 0.030854 | 0 |
| L_post_recon | 0.01075 | 0 | 0.004709 | 0 |
| L_det_box | 4.71665 | 0.029709 | 0.278958 | 0.671910 |
| L_det_sgcb | 0.12770 | 0.002158 | 0.035895 | 0.062172 |
| L_props_latter | 0.03157 | 0.002343 | 0.022353 | 0.052870 |

Post-consumer key ratios (`L_det_box` / other, transition grad):
- vs `L_forecast`: 9.04x
- vs `L_post_recon`: 59.25x
- vs `L_KL`: 83.18x
- `prior_mu`: `L_det_box` 0.02971 vs `L_KL` 0.002264 (13.1x).
- `L_forecast` and `L_post_recon` still do not touch `prior_mu` (as in Stage A):
  they remain transition/posterior-side signals.

Strict branch invariance check (after gate opening):
- current-feature swap `max_abs_diff = 0.0`;
- residual norm = 0.3207, gate |mean| = 0.00333, |max| = 0.0336.
- peak memory bs1 grad probe: pre 11.17 GiB, post 11.88 GiB.

## 4. bs2 + checkpoint rerun (user request: use bptt2-style checkpointing)

The strict branch now runs through `_HistoryResidualCheckpoint` (forward under
`no_grad`; backward recomputes the branch and accumulates parameter/state grads
exactly like `_FutureStateCheckpoint`).  Config
`history_consumer.checkpoint=True`.

- post-consumer smoke bs2 (full depth loss):
  `total_loss=4.5583`, finite, peak **19.78 GiB**, 3.26s; missing 2 gate keys
  (zero-init), unexpected 1; residual norm 0.0.
- post-consumer gradient probe bs2 (`gate_warm_steps=1`, depth loss stubbed):
  peak **21.84 GiB** (same as pre-consumer bs2, no OOM), elapsed 19.0s.
  Gate warmup: loss 3.8151, gate grad norm 0.8388, gate param norm after
  0.04194. Invariance: current-feature swap max_abs_diff 0.0; residual norm
  1.0278, gate |mean| 0.00825 / |max| 0.1309.
- Post-consumer bs2 key terms:
  - `L_det_box`: loss 3.78363, prior_mu grad **0.064046**, transition
    **0.365992**, history_gate **0.694502**
  - `L_det`: prior_mu 0.067276, transition 0.386676, gate 0.728251
  - `L_det_sgcb`: prior_mu 0.003347
  - `L_props_latter`: prior_mu 0.000807
  - `L_KL`: prior_mu 0.001509
  - `L_forecast` / `L_post_recon`: prior_mu still 0
  - pre-consumer bs2 `L_det_box`: loss 3.80601, prior_mu 0.0, transition
    0.291397.

## 5. Caveats / next gates

- The checkpoint path now makes bs2 post-consumer smoke (19.78 GiB) and
  per-term gradient probe (21.84 GiB) fit; no bs2 OOM. Without checkpoint the
  post-consumer smoke was 21.21 GiB and the per-term probe OOMed at 22.46 GiB.
- The bs1 gradient probe uses `model.depth_net.eval()` only to avoid the
  `BatchNorm1d` 1x33 failure; depth loss is stubbed for the RSSM attribution.
  Ratios are mechanism/path evidence, not final AP.
- Zero-init gate deliberately has zero branch-parameter gradient at exact
  step 0; after one gate update the detection loss reaches `prior_mu` and
  `transition`. This is the intended zero-init residual behavior.
- No formal training was launched. Stage A v4 and GPU6 Stage B processes were
  not touched.
