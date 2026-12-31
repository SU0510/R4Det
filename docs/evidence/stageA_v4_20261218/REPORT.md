# Stage A v4 controlled weight-scaling + v3 ep2 diagnostics (2026-12-18)

Hardware: GPU7 (UUID `GPU-a29849fe-add2-351c-878e-b6b103bb091e`), deterministic seed 0.
Raw data/logs stay in `/data/lurui/work_dirs/stageA_v4_control_20261218/` and
`/data/lurui/work_dirs/stageA_v3_valdiag_20261218/`; compact outputs are copied
next to this file.

## 1. Controlled weight-scaling experiments

Base: v4 draft (v3 global masked-L1 + forecast 2.0, posterior block 1.0,
vel 2.0 / z 2.2 / rcs 1.0, KL no-free beta .1/.01, props_latter .05).
Each arm is a fresh 500-step short real-training run (same data order, optimizer,
seed) followed by 8-batch per-term gradient probes at step 250/499:

- `ctrl_fc2`: forecast loss weight 2.0 -> 4.0
- `ctrl_post2`: posterior block loss weight 1.0 -> 2.0 (all 4 channels)
- `ctrl_z2`: z weight 2.2 -> 4.4

Step0 linearity was verified on the same batch: all arm loss gradients equal the
baseline first-batch value times the configured channel multiplier (1.0000; the
only nonlinear total is `L_post_recon` under `ctrl_z2`, whose summed-channel
vector is not a scalar multiple of baseline).

### Results (8-batch paired mean-log geometric ratios vs baseline)

`abs_decay` = (g_arm(step)/g_arm(0)) / (g_base(step)/g_base(0));
`share` = normalized share relative to forecast at step / its step0 value.
Values in parentheses are paired t stats at step499.

| arm | term | abs_decay@250 | abs_decay@499 | norm_share@250 | norm_share@499 | raw_share@499 (base) |
|---|---|---:|---:|---:|---:|---:|
| ctrl_fc2 | forecast | 0.530 | 0.594 (-7.4) | 1.000 | 1.000 | 1.000 |
|  | post_occ | 0.855 | 0.752 (-5.7) | 1.612 | 1.266 | 2.059 (3.094) |
|  | post_vel | 0.896 | 0.502 (-5.0) | 1.689 | 0.845 | 0.197 (0.438) |
|  | post_z | 0.383 | 1.184 (+1.2) | 0.723 | 1.994 | 0.117 (0.096) |
|  | post_rcs | 0.544 | 0.552 (-5.9) | 1.026 | 0.929 | 0.097 (0.172) |
|  | post_recon | 0.808 | 0.686 (-7.1) | 1.525 | 1.156 | 2.114 (3.472) |
|  | KL | 0.741 | 1.248 (+3.2) | 1.398 | 2.101 | 0.267 (0.239) |
|  | props_latter | 1.403 | 1.276 (+1.5) | 2.646 | 2.150 | 0.141 (0.118) |
| ctrl_post2 | forecast | 0.802 | 0.728 (-3.5) | 1.000 | 1.000 | 1.000 |
|  | post_occ | 0.926 | 0.240 (-7.1) | 1.155 | 0.329 | 2.091 (3.094) |
|  | post_vel | 0.892 | 0.450 (-9.4) | 1.112 | 0.619 | 0.554 (0.438) |
|  | post_z | 0.336 | 1.458 (+7.0) | 0.419 | 2.004 | 0.452 (0.096) |
|  | post_rcs | 0.466 | 0.728 (-1.9) | 0.580 | 1.000 | 0.440 (0.172) |
|  | post_recon | 0.880 | 0.263 (-9.4) | 1.097 | 0.362 | 2.673 (3.472) |
|  | KL | 1.469 | 1.707 (+6.5) | 1.830 | 2.346 | 0.643 (0.239) |
|  | props_latter | 0.872 | 1.932 (+1.8) | 1.087 | 2.656 | 0.398 (0.118) |
| ctrl_z2 | forecast | 0.448 | 0.641 (-3.6) | 1.000 | 1.000 | 1.000 |
|  | post_occ | 0.404 | 0.346 (-6.9) | 0.902 | 0.539 | 2.099 (3.094) |
|  | post_vel | 0.627 | 0.414 (-7.1) | 1.399 | 0.647 | 0.331 (0.438) |
|  | post_z | 0.503 | 0.723 (-2.9) | 1.122 | 1.129 | 0.267 (0.096) |
|  | post_rcs | 0.243 | 0.566 (-7.2) | 0.541 | 0.883 | 0.173 (0.172) |
|  | KL | 1.371 | 1.133 (+2.0) | 3.061 | 1.769 | 0.482 (0.239) |
|  | props_latter | 0.684 | 1.305 (+1.4) | 1.526 | 2.037 | 0.210 (0.118) |

### Conclusion from controls

1. **Decay curves are not invariant per-loss constants.** Changing one weight
   produces statistically large paired changes in normalized decay and normalized
   share for both the scaled term and unscaled terms (e.g. `post2` occ abs-decay
   ratio 0.240 and z 1.458 at step499; `z2` changes forecast/occ/vel/rcs too).
2. **A simple universal "larger gradient share decays faster" law is not
   supported either.** `ctrl_post2` magnifies all four posterior channels
   equally yet gives opposite responses (occ 0.24x vs z 1.46x); `ctrl_z2`
   magnifies a tiny term but shifts forecast/occ/vel/rcs substantially. The
   optimum therefore depends on coupled optimizer/state trajectory AND
   loss-target geometry, not on initial gradient magnitude alone.
3. Short-run raw decay shares cannot be extrapolated to a 3-epoch run; weight
   calibration must use the actual long-run checkpoint state (v3 ep2 below)
   and then be re-checked on a fresh short run.

## 2. v3 ep2 diagnostics (checkpoint `epoch_2.pth`, 8-batch probe + full valdiag3)

Gradient shares vs forecast (8-batch median, shared RSSM core); ep1 -> ep2:

| term | ep1 share | ep2 share | ep2/ep1 | ep1 grad | ep2 grad |
|---|---:|---:|---:|---:|---:|
| forecast | 1.000 | 1.000 | 1.000 | 0.05173 | 0.03817 |
| post_occ | 0.563 | 0.620 | 1.101 | 0.02712 | 0.02467 |
| post_vel | 0.145 | 0.184 | 1.264 | 0.007545 | 0.007212 |
| post_z | 0.130 | 0.099 | 0.761 | 0.005885 | 0.004160 |
| post_rcs | 0.248 | 0.132 | 0.533 | 0.012367 | 0.004752 |
| post_recon total | 0.671 | 0.712 | 1.061 | 0.03475 | 0.02811 |
| KL | 0.233 | 0.165 | 0.708 | 0.011838 | 0.006649 |
| props_latter | 0.727 | **0.846** | 1.165 | 0.036867 | 0.034332 |

New/confirmed problems: props_latter is drifting toward forecast equality
(0.727 -> 0.846); post_occ remains high and rising (0.620); rcs/z/KL shares
fall; KL prior gradients decline (prior_mu .00156->.00105, prior_logstd
.00082->.00024).  Mitigating evidence: valdiag ep1 -> ep2 shows posterior
reconstruction strongly improving (post_occ IoU .762->.889; Doppler R2
.451->.618; post_recon weighted .0140->.00673), latent probes improving
(parity post_hz R2 .889->.921), KL clamp=0, posterior/prior std .759/.797 ->
.951/.972.  Forecast binary IoU/F1 and dynamic recall improve
(IoU .412->.456, F1 .575->.615, enter recall .571->.612), though weighted raw
forecast BCE mean rose .120->.134 (static .428 unchanged; relative improvement
72.0%->68.6%) — a calibration/history-frame watch item, not a collapse.

## 3. v4 final candidate and ep2-state attribution probe

Changes vs v3 in `configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_v4_global_l1_weighted.py`:

- separate `posterior_occ.occ_weight` support added (default 1.0); set 0.7
- vel 0.75 -> 1.8; z 0.75 -> 2.6; rcs 0.75 -> 1.5
- props_latter 0.05 -> 0.025
- KL beta_dyn/rep 0.10/0.01 -> 0.125/0.0125
- forecast 2.0, posterior block 1.0, global masked-L1, KL no-free unchanged

8-batch probe of this config on the v3 ep2 checkpoint (training-mode, weighted
losses) gives shares: forecast 1.000, post_occ 0.434, post_vel 0.440,
post_z 0.344, post_rcs 0.264, post_recon total 0.942, KL 0.206,
props_latter 0.423 — all in the intended long-run ranges.
Fresh 500-step validation: `finite=True`, elapsed 1048.65s, peak 20.801 GiB,
no NaN, `stat_clamped_ratio=0`, KL raw 8.074 -> 0.1395 (last; late window
median 0.217), prior/posterior std last 0.409/0.375, all train losses finite;
prior_mu/prior_logstd/transition grads remain nonzero at end (.00595/.00428/
.0191).  Fresh probe shares vs forecast:

| term | step0 | step250 | step499 | old v4 step499 |
|---|---:|---:|---:|---:|
| post_occ | 0.618 | 0.992 | 1.986 | 3.094 |
| post_vel | 0.365 | 0.114 | 0.507 | 0.438 |
| post_z | 0.314 | 0.078 | 0.206 | 0.096 |
| post_rcs | 0.333 | 0.068 | 0.296 | 0.172 |
| post_recon total | 0.802 | 0.985 | 2.298 | 3.472 |
| KL | 0.986 | 0.078 | 0.352 | 0.239 |
| props_latter | 0.010 | 0.102 | 0.107 | 0.118 |

Relative to old v4 at the same fresh 500-step horizon, occ/total shares are
~36%/34% lower, z/rcs/vel/KL are higher, props is not dominating; the fixed
ep2-state probe remains in target ranges. Accepted for formal 3-epoch v4 run
with post-launch monitoring at ep1/ep2.

## 4. Formal GPU5 launch verification (2026-12-18 19:18-19:20 UTC / 12-19 03:18-03:20 UTC+8)

- v3 finished 3 epochs: `epoch_3.pth` (1.196 GB, 19:17:58 UTC) + runtime
  receipt `rank_0_pid_1084482.json` status=completed, exit_code=0, 19:18:00 UTC;
  unit inactive/dead.
- Handoff watcher confirmed epoch_3.pth + completed receipt at 19:18:14 UTC;
  after 10s GPU release delay it started `predpretrain-v4-gpu5.service` at
  19:18:24 UTC. Unit active/running, MainPID `1804004`, cgroup
  `user@1001.service/app.slice/predpretrain-v4-gpu5.service`.
- Environment verified: `CUDA_VISIBLE_DEVICES=GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745`
  (GPU5), `TMPDIR=/tmp`, `OMP_NUM_THREADS=MKL_NUM_THREADS=4`,
  `PYTHONPATH=/data/lurui/source/r4det_predpretrain_v4_20261218`.
- Receipt `rank_0_pid_1804004.json`: status=running, anomaly_effective=false,
  argv includes `--seed 0 --deterministic`; `USING EVAL TOOLS OF TJ4D DATASET`
  printed; snapshot freshness PASS (base `fe4a969a89`).
- First finite train log `Epoch [1][50/5706]` at 19:20:24 UTC:
  time=1.994 s/iter, data_time=0.140, memory=21398 MiB, lr=2.000e-4;
  all 37 numeric fields finite (no NaN/Inf); `loss_rssm_kl=0.8889`,
  `loss_rssm_forecast=1.1113`, `loss_rssm_post_recon=0.4606`,
  `stat_clamped_ratio=0`. GPU5 used ~23.3 GB.
- Disk note: `/data` had 20 GB free (97%) at launch; monitor against v4
  checkpoints (~3.6 GB for 3 epochs) and Stage B concurrency.
