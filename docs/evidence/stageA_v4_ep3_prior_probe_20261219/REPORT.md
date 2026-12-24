# Stage A v4 ep3 prior-structure + prior-only rollout (2026-12-19)

Read-only probes on GPU7 against v4 `epoch_3.pth` and v4 snapshot
`/data/lurui/source/r4det_predpretrain_v4_20261218`.

Raw outputs:
`/data/lurui/work_dirs/stageA_v4_prior_probe_20261219/`
(`v4_ep3.json`, `v4_ep3_rollout.json`, logs, driver `ep3_probe_driver.log`).

## 1. Prior structure (200 batches, bs2, 4.08M sampled cells, seed0)

| metric | v4 ep2 | v4 ep3 |
|---|---:|---:|
| dead_fraction | 4.9e-7 | 0.0 |
| corr(mu_q, mu_p) | .8272 | .8981 |
| sample_corr mean | .9233 | .9759 |
| channels |r|>0.3 | 256/256 | 256/256 |
| mu_q_var / mu_p_var | .1915 / .1325 | .2014 / .1641 |
| prior_std / posterior_std | .9320 / .8984 | .9216 / .8917 |
| mu_diff_rms | .2459 | .1974 |

Ep3 prior is more tightly aligned to posterior than ep2 with no dead KL.

## 2. Prior-only rollout (64 starts, horizon 3, seed0)

Modes: **strict** (history state only, identity transition, no feature
alignment, no posterior), **aligned** (same prior-only dynamics, future
frame's fused feature used only for `_deform_align`; oracle diagnostic, not
deployment-causal).

v4 ep3:

| horizon | strict prior occ IoU | aligned prior occ IoU | posterior occ IoU | static-start IoU |
|---|---:|---:|---:|---:|
| H1 | .0718 | **.9348** | .9333 | .3018 |
| H2 | .0099 | **.9298** | .9340 | .2426 |
| H3 | .0025 | **.9302** | .9333 | .2227 |

| horizon | aligned vel MAE / R² / Pearson | posterior vel MAE / R² / Pearson |
|---|---:|---:|
| H1 | 1.145 ms / .828 / .922 | .997 ms / .883 / .941 |
| H2 | 1.282 ms / .787 / .912 | .989 ms / .884 / .941 |
| H3 | 1.445 ms / .735 / .895 | .989 ms / .886 / .942 |

- Strict history-only remains collapsed in occupancy (worse than static).
- Aligned prior occupancy now essentially matches posterior through H3
  (.930-.935 vs .933-.934); velocity MAE is 1.15-1.45ms vs posterior ~.99ms,
  and velocity Pearson/R² degrade with horizon (R² .828 -> .735 vs ~.885).
- Conclusion unchanged and stronger: prior trained by KL is useful under the
  alignment regime it was trained in; strict no-current-feature history is an
  OOD regime and cannot be assumed to transfer from Stage A directly.

## 3. Disk / scope

Probe finished 05:11:44 UTC (13:11:44 UTC+8); `/data` free fell to 21-22G
(~97%) by check time. Read-only on GPU7; no training/write changes.
