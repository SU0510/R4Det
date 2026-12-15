# WM-2 P4: action-necessity pre-registration

Date: 2026-11-03

Parent results:

- `docs/evidence/wm2_compact_world_prediction_ep8_20261102.json`
- `docs/evidence/wm2_p3_object_delta_ep8_20261103.json`

P3 was `PARTIAL`: the object-centric delta improved over zero displacement,
but the improvement was reproduced by `mu_q` and shuffled-delta controls. The
pre-registered P3 rule permits one diagnostic refinement. This is that probe.

## Question

Does the lagged Doppler ego action causally improve the one-step WM-2 forecast,
or can the same forecast be obtained after zeroing or cross-sequence shuffling
the action?

This is a frozen-model counterfactual probe. No weights are trained.

## Fixed inputs and split

- checkpoint: `/data/lurui/work_dirs/wm2_compact_action_12e_seed0_20261102/epoch_8.pth`
- config: `configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_wm2_compact_action_20261102.py`
- the same 129 requested sequences as the ep8 latent probe, yielding 128 usable
  sequences and a 64/64 sequence-disjoint split.
- three forward passes through the identical data order:
  1. `actual`: the trained lagged Doppler action;
  2. `zero`: zero action at every frame;
  3. `shuffle`: the actual action from the next sequence at the same frame,
     with the last sequence wrapping to the first.

For every condition, predictions are scored against the **same actual-pass**
target `mu_q_actual(t+1)` and rival `mu_q_actual(t)`. The zero/shuffle target is
not allowed to redefine the problem. This prevents a counterfactual rollout
from judging itself against its own altered posterior.

## Metrics

The frozen latent-probe metric is reused:

- specific R2 for forecast and persistence;
- specific R2 gap;
- element win rate;
- raw and affine-calibrated RMSE ratios;
- calibration/evaluation fit only on the calibration half.

Action effects are paired deltas:

- `actual_gap - zero_gap`;
- `actual_gap - shuffle_gap`;
- `actual_win - zero_win`;
- `actual_win - shuffle_win`;
- actual RMSE ratio versus zero/shuffle.

## Decision rule

- `ACTION_NECESSARY`: actual improves specific-R2 gap over **both** zero and
  shuffle by at least `0.03`, and improves win rate over both by at least
  `0.02`, with lower raw RMSE ratio than both.
- `ACTION_WEAK`: actual improves gap by at least `0.02` or win rate by at least
  `0.02` over one counterfactual, but the full dual-control rule does not pass.
- `ACTION_NOT_NECESSARY`: otherwise.

No threshold is swept. A `ACTION_NOT_NECESSARY` or `ACTION_WEAK` result means
the current Doppler action cannot be used as the causal story for WM-2.

## Non-goals

- no action-encoder redesign;
- no current-frame dense Doppler canvas injection;
- no detector consumer or AP training;
- no multi-step rollout;
- no change to the checkpoint, sequence split, ridge/probe metric or thresholds.

## Evidence

One JSON under `docs/evidence/` with all three condition metrics, paired deltas,
state SHA before/after, config/checkpoint/probe hashes, split indices, action
availability statistics and the frozen verdict.
