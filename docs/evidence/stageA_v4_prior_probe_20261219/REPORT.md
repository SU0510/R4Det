# Stage A v4 prior-structure + prior-only rollout probes (2026-12-19)

Read-only diagnostics on GPU7 against the v4 training snapshot
`/data/lurui/source/r4det_predpretrain_v4_20261218` and v4 `epoch_1.pth` /
`epoch_2.pth`; v3 `epoch_2.pth` is the reference arm. No training process,
weights, or state was modified.

Raw outputs / scripts:
`/data/lurui/work_dirs/stageA_v4_prior_probe_20261219/`
(`v3_ep2.json`, `v4_ep1.json`, `v4_ep2.json`,
`v4_ep1_rollout.json`, `v4_ep2_rollout.json`, probe scripts and logs).

## 1. Prior-structure probe (200 batches, bs2, 4.08M sampled cells, seed0)

Hook: `fusion.kl_loss`; `free_nats=0` for all three arms.

| metric | v3 ep2 | v4 ep1 | v4 ep2 |
|---|---:|---:|---:|
| dead_fraction | 0.0 | 0.0 | 4.9e-7 |
| corr(mu_q, mu_p) | 0.8219 | 0.7030 | 0.8272 |
| sample-level channel corr mean | 0.9537 | 0.7143 | 0.9233 |
| channels with |r| > 0.3 | 99.2% | 87.1% | 99.2% |
| mu_p var / mu_q var | .1494 / .2218 | .0544 / .1121 | .1325 / .1915 |
| prior_std / posterior_std | .9615 / .9241 | .6551 / .6263 | .9320 / .8984 |
| KL raw median / p95 | .00393 / .235 | .01187 / .355 | .00405 / .312 |

- No dead-KL fraction; v4 ep1 is early (corr .70, variance smaller), then
  ep2 recovers to nearly v3 ep2 (corr .827, sample corr .923, 99.2% channels
  |r|>0.3). `mu_p` carries sample-specific signal, not a constant field;
  prior/posterior std are healthy.

## 2. Prior-only multi-step rollout (64 starts, horizon 3, seed0)

Two rollout modes are recorded:
- **strict**: pre-current history state only; identity transition, no
  current/future feature alignment, no encoder/posterior/action
  (`use_action=False` in this config, so no action branch).
- **aligned (oracle alignment)**: same prior-only dynamics (no posterior
  correction), but each step's `_deform_align` uses that future frame's fused
  BEV feature only for alignment. This is an oracle-alignment diagnostic, not
  a deployment-causal input.

### v4 ep2 (selected horizons)

| horizon | strict occ IoU | aligned prior occ IoU | posterior occ IoU | static-start IoU |
|---|---:|---:|---:|---:|
| H1 | .0696 | .8843 | .9035 | .3018 |
| H2 | .0070 | .8710 | .9040 | .2426 |
| H3 | .0002 | .8704 | .9020 | .2227 |

| horizon | aligned vel MAE / R² / Pearson | posterior vel MAE / R² / Pearson |
|---|---:|---:|
| H1 | 1.311 ms / .806 / .899 | 1.334 ms / .822 / .925 |
| H2 | 1.361 ms / .786 / .889 | 1.325 ms / .823 / .925 |
| H3 | 1.439 ms / .760 / .877 | 1.331 ms / .823 / .925 |

- Forecast-head occupancy IoU (strict vs aligned): H1 .3648 vs .3648,
  H2 .0120 vs .3286, H3 .0001 vs .3392.
- Strict history-only prior collapses in occupancy after step 1 (and is worse
  than static-start baseline); aligned prior maintains .87–.88 occupancy IoU
  and velocity MAE 1.31–1.44 ms up to 3 steps, approaching posterior
  (occupancy gap ~.02; velocity Pearson gap .026–.048, R² gap .016–.063).
- v4 ep1 aligned prior is weaker: occupancy IoU .733/.730/.728,
  velocity MAE 1.989/2.074/2.168 ms, R² .524/.461/.416; v4 ep2 improved.
- Interpretation: KL-only prior is not dead and has learned useful dynamics
  when the input regime matches training (motion alignment present), but it
  does **not** work as a strict no-feature/no-alignment history predictor:
  without current-feature alignment the state drifts and occupancy/velocity
  collapse. The StageB strict history-consumer (identity transition, no
  current feat) is therefore an out-of-distribution regime for the StageA
  prior and must be trained/verified on its own; do not assume StageA prior
  transfer under strict history-only input.
