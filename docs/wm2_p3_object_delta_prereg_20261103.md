# WM-2 P3: object-centric delta utility pre-registration

Date: 2026-11-03

Parent result: `docs/wm2_compact_action_rssm_prereg_20261102.md` and
`docs/evidence/wm2_compact_world_prediction_ep8_20261102.json`.

## Question

WM-2 showed that the posterior-conditioned one-step latent forecast beats
persistence in the latent probe. It did not show that the forecast contains
object-level motion information or that the discrepancy can help detection.

This probe asks one narrow question:

> Does `delta_t = future_pred_t - mu_q(t)` sampled around a ground-truth
> object contain information about that object's next-frame displacement that
> is not already present in `mu_q(t)`?

This is a frozen-model linear probe. No detector head, fusion weight or world
model weight is trained.

## Fixed inputs

- checkpoint: `/data/lurui/work_dirs/wm2_compact_action_12e_seed0_20261102/epoch_8.pth`
- config: `configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_wm2_compact_action_20261102.py`
- val split: 2040 sequences, 160 evenly spaced candidates, first 128 with at
  least one valid `t -> t+1` matched object pair, then sequence-disjoint
  `64 calibration / 64 evaluation` using the repository's `calibration_split`.
- `t -> t+1` is accepted only when the two TJ4D `image_idx` values are
  consecutive. No track IDs are available, so objects are associated by
  same-class greedy nearest center matching with `max_dist=2.5 m` and
  `max_size_ratio=0.35`.
- boxes outside the configured point-cloud range are excluded.

## Features

For every matched current-frame object, sample a `3 x 3` ROI around its
current BEV center from the compact `32 x 16 x 16` map.

- `delta`: mean `future_pred - mu_q`
- `mu_q`: mean current posterior map
- `future`: mean predicted next posterior map
- `delta_shuffled`: `delta` rows deterministically permuted across objects
  separately inside calibration and evaluation; this is the leakage control.
- `zero`: the trivial zero-displacement predictor.

The raw `delta` ROI channel energy is also computed for threshold-free object
discrimination:

- moving (`||target_xy|| >= 0.5 m`) versus static (`<= 0.1 m`);
- object ROI versus a random background cell in the same frame that is at
  least two cells away from every GT center.

Approximately one capture interval is assumed between adjacent frames because
TJ4D infos do not expose timestamps. The absolute metre thresholds are fixed
before looking at the result and are not swept.

## Readout and split

One fixed ridge readout maps the flattened 3x3x32 feature to `(dx, dy)` in
metres. Features are standardized on calibration only; ridge `alpha=1.0` is
fixed. The readout is fitted only on calibration sequences and scored only on
evaluation sequences. The same protocol is used for `delta`, `mu_q`, `future`,
`delta_shuffled` and `zero`.

Sequence-level paired bootstrap (1000 resamples, seed 0) reports 95% intervals
for evaluation MAE differences and direction cosine.

## Decision rule

Primary endpoint: displacement MAE on evaluation moving objects.

- `PASS`: `delta` reduces moving-object MAE by at least 10% relative to both
  `zero` and `delta_shuffled`, reduces MAE by at least 3% relative to `mu_q`,
  and has mean direction cosine at least 0.25 on moving objects.
- `PARTIAL`: the same MAE reduction versus `zero` is at least 5%, and either
  moving/static AUC is at least 0.58 or foreground/background AUC is at least
  0.55.
- `FAIL`: otherwise.

A PASS permits an object-level consumer design, not a detector training run.
A PARTIAL permits one diagnostic refinement chosen before the next run. A
FAIL closes this compact-delta consumer path; no AP training follows.

## Non-goals

- no detector consumer or AP run in this probe;
- no action-necessity conclusion (separate probe);
- no multi-step rollout;
- no predictor-weight, ridge-alpha or motion-threshold sweep;
- no claim that GT-ROI utility automatically transfers to detector candidates.

## Evidence

Write one JSON under `docs/evidence/` containing the exact config/checkpoint and
probe hashes, source commit, sequence split, matched-object counts, all metric
values, bootstrap intervals, controls, verdict and state SHA before/after.
