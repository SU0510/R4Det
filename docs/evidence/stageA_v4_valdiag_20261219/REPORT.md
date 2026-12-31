# Stage A v4 ep1/ep2 diagnostics + disk watch (2026-12-19 UTC+8)

Read-only diagnostics on GPU7 (`GPU-a29849fe-add2-351c-878e-b6b103bb091e`) against
the v4 training snapshot `/data/lurui/source/r4det_predpretrain_v4_20261218`
(config sha256 `d0206e07736442bcd09d54dbb2257ca94ddfdf0bfe8877bc99d0277283a53262`)
and the running v4 checkpoints in
`/data/lurui/work_dirs/predpretrain_stageA_v4_global_l1_weighted_seed0_gpu5_20261218`.

- Gradient-channel probe: 8 batches, seed 0, training-mode, 8-batch median,
  CORE RSSM parameters, shares relative to `L_forecast`.
- Validation diagnostic: `stageA_val_diag3.py --samples 0 --seed 0`, full
  2040 val frames (2028 scored, `hist_ok_fraction=0.995069` in all four arms).
- Smoke-first: v4 ep1 gradient 1 batch (22.9s) and valdiag 100 samples passed
  before full runs; full ep1 grad/val and ep2 grad/val then completed.
- Non-finite audit: 0 non-finite values in v4 ep1/ep2 grad and val JSONs.
- Raw outputs:
  `/data/lurui/work_dirs/stageA_v4_valdiag_20261219/`
  (`v4_ep{1,2}_grad_channels.json`, `v4_epoch{1,2}_val3.json`,
  `compare_v4_full.txt`, runners/logs).

## 1. Gradient-channel shares

| term | v3 ep1 | v3 ep2 | v4 ep1 | v4 ep2 | v4 target* |
|---|---:|---:|---:|---:|---:|
| L_forecast | 1.000 | 1.000 | 1.000 | 1.000 | 1.000 |
| L_post_occ | 0.563 | 0.620 | 0.975 | 0.319 | 0.434 |
| L_post_vel | 0.145 | 0.183 | 0.299 | 0.413 | 0.440 |
| L_post_z | 0.130 | 0.099 | 0.333 | 0.280 | 0.344 |
| L_post_rcs | 0.248 | 0.132 | 0.146 | 0.409 | 0.264 |
| L_post_recon | 0.671 | 0.712 | 1.150 | 0.886 | 0.942 |
| L_KL | 0.233 | 0.165 | 0.143 | 0.330 | 0.206 |
| L_props_latter | 0.727 | 0.846 | 0.318 | 0.582 | 0.423 |

`*` Fixed-state 8-batch probe of the v4 weights on the v3 ep2 checkpoint
(§359.3), not a formal-run invariant.

- v4 ep1 -> ep2: `occ` falls 0.975 -> 0.319; `vel` rises 0.299 -> 0.413;
  `z` 0.333 -> 0.280; `rcs` 0.146 -> 0.409; `KL` 0.143 -> 0.330;
  `props_latter` 0.318 -> 0.582. `L_forecast` absolute grad norm falls
  0.0694 -> 0.0384.
- At ep2 the four posterior channels are balanced in 0.28-0.41 (v3 ep2:
  0.10-0.62); `occ` no longer dominates. `props_latter` (0.582) and `KL`
  (0.330) are above the fixed-state target but below v3 ep2 props (0.846).
- Prior/transition gradients under `L_KL` remain nonzero in v4 ep2:
  `prior_mu=0.00139`, `prior_logstd=0.000302`, `transition=0.00195`
  (v3 ep2: 0.00105 / 0.000242 / 0.00141); no prior-dead signal.

## 2. Validation metrics (v4 ep1 -> ep2 vs v3 references)

| metric | v3 ep1 | v3 ep2 | v4 ep1 | v4 ep2 |
|---|---:|---:|---:|---:|
| forecast_mean (raw BCE) | 0.1200 | 0.1345 | 0.1179 | 0.1410 |
| relative_improvement vs static | 72.0% | 68.6% | 72.5% | 67.1% |
| post_occ IoU | 0.7622 | 0.8888 | 0.7583 | 0.9034 |
| post_occ F1 | 0.8645 | 0.9406 | 0.8621 | 0.9489 |
| post_recon_mean (raw) | 0.4231 | 0.3235 | 0.3756 | 0.2925 |
| post_recon_mean_weighted | 0.0140 | 0.00673 | 0.0147 | 0.00777 |
| KL raw mean | 0.0901 | 0.0769 | 0.0808 | 0.0674 |
| velocity Pearson (global occupied cells) | 0.697 | 0.803 | 0.812 | 0.916 |
| velocity R² | 0.451 | 0.618 | 0.607 | 0.793 |
| velocity MAE (ms) | 1.998 | 1.759 | 1.791 | 1.328 |
| forecast_occ IoU | 0.4116 | 0.4555 | 0.4387 | 0.4658 |
| forecast_occ F1 | 0.5749 | 0.6155 | 0.6003 | 0.6257 |

`post_recon_mean_weighted` differs across v4/v3 because the v4 weights
changed; raw `post_recon_mean` is the cross-config reference.

- Posterior reconstruction: v4 ep2 improves raw recon .3235 -> .2925 and
  post_occ IoU .8888 -> .9034 vs v3 ep2; weighted value is not comparable
  due to v4 weight changes.
- Latent probes: v4 ep2 > v3 ep2 everywhere:
  parity `post_hz R² .9497 vs .9205`, `post_h .9156 vs .8710`,
  `post_z .9280 vs .9054`, `hist_h .8548 vs .7862`; clip
  `post_hz .9109 vs .8458`, `hist_h .7189 vs .5545`.
- Forecast occupancy: IoU/F1, enter recall (.6483 vs .6116), persist recall
  (.9377 vs .9277), and all speed bins improve vs v3 ep2; exit FP is slightly
  higher (.3463 vs .3387) and bg FP slightly higher (.00427 vs .00416).
- KL: raw .0674 in v4 ep2, clamp ratio 0, posterior/prior std .929/.952;
  no collapse.
- **Watch item (history-frame BCE)**: overall raw `forecast_mean` rises
  .1179 -> .1410 and is above v3 ep2 .1345; current-frame weighted BCE
  decomposition (`forecast_bce_terms.model_mean`) improves .04346 -> .04083
  and every category (enter/exit/persist/bg) improves vs v3 ep2. Since the
  logged forecast loss averages history+current frames, the overall rise is
  concentrated in the history-frame component (inference; not separately
  split in this diagnostic). This is a calibration/component watch item, not
  a threshold-detection collapse; keep monitoring at ep3 / Stage B.

## 3. Disk watch and training state

- `/data` free space during diagnostics: 17G at 09:43 UTC+8, 16G at 09:46
  and 10:08, 20G at 10:35 (driver-log checkpoints), 29G (95%) at 10:37 after
  independent workspace cleanup; v4 and StageB checkpoints were not touched by
  this diagnostic.
- v4 formal training remained `active/running`, MainPID `1804004`; at
  10:36 UTC+8 epoch 3 was 2250/5706 with log ETA ~1h50m (expected finish
  ~12:26 UTC+8). ep1/ep2/epoch_3 checkpoints: only ep1 and ep2 on disk at
  diagnostic time; ep3 (~1.2 GB) still to be written.
- StageB GPU6 remained active/running; its workdir was 7.3G at 10:18 UTC+8.

## 4. Conclusion

v4 ep2 is healthy and materially improved over v3 ep2 on posterior
reconstruction, velocity, latent probes, and forecast occupancy/dynamic
metrics. Gradient allocation rebalanced from ep1's `occ`-heavy profile to a
balanced ep2 profile; no dead prior/transition signal. The remaining watch
items are history-frame forecast BCE (`forecast_mean`) and the somewhat high
`props_latter`/`KL` shares relative to the fixed-state target. No change to
the running v4 3-epoch training is made; continue monitoring ep3 and `/data`.

## 5. ep3 diagnostic and v4 completion (2026-12-19 12:27-12:52 UTC+8)

v4 formally finished: `epoch_3.pth` 1,196,318,656 bytes at 04:26 UTC,
receipt `rank_0_pid_1804004.json` status=completed/exit_code=0 at
04:26:43 UTC, unit inactive/dead. Ep3 read-only diagnostics ran on GPU7
after the writer confirmed checkpoint + completed receipt; all JSON values
finite (0 non-finite).

| metric | v3 ep2 | v4 ep1 | v4 ep2 | v4 ep3 |
|---|---:|---:|---:|---:|
| forecast_mean (raw BCE) | .1345 | .1179 | .1410 | **.1206** |
| relative_improvement | .686 | .725 | .671 | **.718** |
| post_occ IoU | .889 | .758 | .903 | **.936** |
| post_recon raw | .3235 | .3756 | .2925 | **.2484** |
| KL raw | .0769 | .0808 | .0674 | **.0421** |
| velocity global Pearson / R² / MAE | .803/.618/1.759 | .812/.607/1.791 | .916/.793/1.328 | **.935/.872/.964 ms** |
| forecast_occ IoU / F1 | .4555/.6155 | .4387/.6003 | .4658/.6257 | **.4833/.6382** |
| latent parity/clip post_hz R² | .9205/.8458 | .9377/.8823 | .9497/.9109 | **.9585/.9286** |

- ep3 gradient shares vs forecast: occ .124, vel .198, z .137, rcs .208,
  post total .393, KL .083, props .234. Relative shares compress because
  `L_forecast` absolute grad norm rose .0384 -> .0822 (2.14x); absolute
  non-forecast grads remain nonzero (post total .0267, KL .00622, props
  .01654). KL still drives `prior_mu/prior_logstd/transition` gradients
  .000777/.000113/.001316; no dead prior.
- ep3 val: `forecast_mean` recovers to .1206 (better than v3 ep2 .1345) and
  relative improvement .718; enter recall drops .6483 -> .5407 while exit FP
  improves .3463 -> .3262, persist .9377 -> .9337, bg FP .00427 -> .00260;
  `forecast_bce_terms.model_mean` .04083 -> .04372 (enter BCE worsened, exit/
  persist/bg improved). Watch this dynamic-threshold/direction trade-off at
  Stage B; not a collapse.
- `post_occ IoU/F1 .936/.966`, raw recon .2484, velocity R² .872 / MAE
  .964 ms, latent probes improve across ep3; KL raw .0421, clamp 0, std
  .944/.926.
- Disk at ep3 completion/diagnostic: 27G free (96%); StageB GPU6 active.
