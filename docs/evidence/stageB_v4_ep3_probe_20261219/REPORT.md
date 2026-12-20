# StageB v4 strong final-checkpoint (v4 ep3) smoke + split gradients (2026-12-19)

Read-only probes on GPU7 (`GPU-a29849fe-add2-351c-878e-b6b103bb091e`),
`configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v4_strong_18e.py`, external
checkpoint Stage A v4 `epoch_3.pth`. No training process or weights were
modified.

Raw outputs/logs:
`/data/lurui/work_dirs/stageB_v4_ep3_probe_20261219/`.

## 1. Smoke (bs2, full depth loss, seed0)

| run | total loss | finite | peak | seconds | load |
|---|---:|---|---:|---:|---|
| pre-consumer (off) | 4.6444 | True | 19.78 GiB | 3.19 | missing 0, unexpected 1 (`sgcb_refiner._kpt_units`) |
| post-consumer (zero gate) | 4.6510 | True | 19.78 GiB | 3.24 | missing 2 (`history_gate.weight/bias`, zero-init by design), unexpected 1 |

Post-consumer zero-gate residual norm = 0.0, gate grad norm = 1.2068
(non-zero from first detection backward); `s_norm_norm=5237.06`.

## 2. Split gradient attribution (bs2 + history checkpoint, depth loss stubbed, seed0)

Pre-consumer, peak 21.86 GiB, 18.5s:
- `L_KL`: loss .00557, prior_mu .000656, transition .000890, gate 0.
- `L_forecast`: loss .47479, prior_mu 0, transition .06180.
- `L_post_recon`: loss .01398, prior_mu 0, transition .00742.
- `L_det`: loss 3.77161, prior_mu 0, transition .41930.
- `L_det_box`: loss 3.68427, prior_mu 0, transition .39500.
- `L_det_sgcb`: loss .08734, prior_mu 0, transition .02874.
- `L_props_latter`: loss .02826, prior_mu 0, transition .01730.

Post-consumer after 1 probe-only gate warmup step (gate_lr .05; gate param
norm .05717), peak 21.85 GiB, 18.9s:
- `L_KL`: loss .00557, prior_mu .000656, transition .000893, gate 0.
- `L_forecast`: loss .47478, prior_mu 0, transition .06178.
- `L_post_recon`: loss .01398, prior_mu 0, transition .00742.
- `L_det`: loss 3.72161, prior_mu .120328, transition .48362, gate .81382.
- `L_det_box`: loss 3.63796, prior_mu .111831, transition .45259, gate .76188.
- `L_det_sgcb`: loss .08365, prior_mu .008764, transition .03524, gate .06169.
- `L_props_latter`: loss .02794, prior_mu .00358, transition .02119, gate .04311.
- `L_props_former`: loss .02837, all listed grads 0.

Strict branch invariance (gate open): current-feature swap
`max_abs_diff=0.0`; residual norm 1.485; gate |mean|=.01116 / |max|=.18422.

## 3. Comparison to ep2 probe and caveats

- Prior_mu detection gradient is larger at ep3 than the ep2 snapshot
  (`L_det` prior .0673 -> .1203; `L_det_box` .0640 -> .1118), and prior_mu is
  now overwhelmingly task-driven (L_det_box prior .1118 vs KL prior .000656,
  ~170x). This is expected from the added consumer but is a watch item for
  prior/KL regularization balance.
- Smoke memory stays ~19.78 GiB; bs2 grad probe ~21.85 GiB, no OOM.
- These are mechanism/gradient-path checks only, not AP evidence; no formal
  StageB training was launched by this probe. At probe end `/data` had 22G
  free (97% used), StageB v1 remained active on GPU6.
