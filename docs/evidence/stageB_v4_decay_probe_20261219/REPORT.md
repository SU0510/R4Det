# StageB v4 gradient-decay probe (2026-12-19)

Read-only/short-control probe following StageA v4 §359 methodology (fixed
8-batch per-term/per-channel probe at step0/mid/end; report in
`docs/evidence/stageB_v4_decay_probe_20261219/REPORT.md`).  No formal 18e
was launched.

## Protocol

- Warm start: Stage A v4 `epoch_3.pth` (sha256 `e92c925f...`), snapshot
  `/data/lurui/source/r4det_stageB_v4_20261219`, config
  `TJ4D-R4Det_rssmpretrain_stageB_v4_strong_18e.py` with only KL beta overrides:
  - base: `kl_beta_dyn=.125, kl_beta_rep=.0125`
  - KL2x: `.25/.025`
  - KL4x: `.5/.05`
- Training probe (`probe_decay_training.py`): 200 optimizer steps, bs2,
  accum=1, seed0, fixed base LR (same real forward/backward/optimizer as
  StageA short-check), saving states at step100/200 to `/dev/shm` only.
  All three arms completed rc=0; base 06:57–07:08 UTC, KL2x 06:49–07:00,
  KL4x 07:00–07:11.  (Actual StageB full training uses GA6; this probe uses
  the same fixed-microbatch convention as StageA short-check.)
- Gradient probe (`probe_grad_channels_stageB.py`, 8 fixed training batches,
  seed0, bs2, train-mode, depth loss stubbed): states step0 (ep3), step100,
  step200 for each arm.  Shared "core" = transition, encoder, posterior_mu,
  posterior_logstd, prior_mu, prior_logstd, align_h/z_deform_conv; terms are
  isolated by fresh forwards; posterior channels split by patched
  posterior_occ_loss.  Raw JSONs in
  `/data/lurui/work_dirs/stageB_v4_decay_probe_20261219/`.

## Decay results (core gradient; median of 8 batches)

All gradient norms below are relative to each arm's step0; KL step0 for
KL2x/KL4x uses the linear x2/x4 scaling of the KL term, other terms identical.

| term | base g200/g0 | KL2x g200/g0 | KL4x g200/g0 | KL4x share@200 vs fc | StageA target* |
|---|---:|---:|---:|---:|---:|
| L_forecast | .811 | 1.084 | .788 | 1.000 | 1.000 |
| L_post_occ | 11.86 | 20.17 | 11.21 | 1.406 | .434 |
| L_post_vel | 1.90 | 2.21 | 1.59 | .282 | .440 |
| L_post_z | 4.28 | 3.17 | 2.13 | .361 | .344 |
| L_post_rcs | .532 | .886 | 1.274 | .262 | .264 |
| L_KL | 5.74 | 5.17 | 3.95 | .758 | .206 |
| L_props_latter | 1.49 | .922 | .680 | .347 | .423 |
| L_det_box | .339 | .391 | .331 | 6.38 | — |
| L_det_sgcb | .209 | .275 | .205 | 1.75 | — |

`*` StageA v4 frozen-state target relative to forecast, used only as orientation;
StageB detection is the primary task.

Key observations:
- **Decay is strongly non-uniform**: detection core gradients fall to
  ~0.33–0.39x at step200, while posterior_occ grows ~11–20x, z ~2.1–4.3x,
  KL ~4–6x and forecast stays ~0.8–1.1x.  Auxiliary/detection balance thus
  drifts substantially over training; step0 shares are not sufficient.
- **KL4x is best among the three tested arms on channel balance**:
  z .361 vs target .344 (base .706, KL2x .391), rcs .262 vs target .264
  (base .106, KL2x .133), props .347 vs target .423 (base .740, KL2x .342);
  its posterior_occ share (1.406) is slightly below base (1.445) and well
  below KL2x (1.84); its detection/KL core ratio at step200 is ~8.4x vs
  KL2x ~15.2x and base ~23.8x.
- **KL4x is not perfect**: posterior_occ still grows ~14x in normalized share
  and ends at 1.406 vs StageA target .434; KL share .758 is far above .206;
  vel .282 is below .440; posterior_occ remains a clear drift item.  KL2x
  has slightly lower normalized KL share drift (4.77 vs 5.02) and retains
  slightly more absolute detection gradient at step200 (.391 vs .331), so
  the ranking is not uniform across every metric.
- `history_gate` L_det_box gradient: step0 1.241; step200 base .086, KL2x
  .191, KL4x .133 — gate sees real detection gradient and is not dead, but
  its gradient also decays strongly from initialization.

## Conclusion / gate

This decay probe **does not confirm that KL4x is a perfectly balanced final
configuration**.  It does show KL4x is the best of the three tested KL
settings on the channel-share drift (z/rcs/props/KL strength/occ control),
but posterior_occ drift and the non-uniform detection decay remain
unresolved, and the probe uses single seed / 200 fixed-microbatch optimizer
steps / no val AP.  Therefore: do **not** launch formal 18e yet.  Next
control should keep KL4x fixed and vary one auxiliary term (starting with
posterior_occ down-weighting or occ channel weight) and repeat the same
0/100/200(/500) 8-batch decay probe; only after the drift is controlled and
a val check is defined should formal training be considered.

No `/data` checkpoints were written; GPU5/7 probes are read-only; raw states
remain in `/dev/shm/stageB_decay_states/` for reuse (not in /data).
