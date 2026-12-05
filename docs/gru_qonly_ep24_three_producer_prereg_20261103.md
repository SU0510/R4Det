# Matched-GRU Q-only ep24 three-producer preregistration

Status: **FROZEN BEFORE TRAINING OR EVALUATION** (2026-11-03, UTC)

## 1. Why this experiment

Phase 1 left the complete matched RSSM versus GRU package `UNRESOLVED`:
ep12-16 paired RSSM-minus-GRU is `+1.8499 / -0.1969 / -2.0423`, mean
`-0.1298`. The ep24 candidate mediation then found that most of the
RSSM-vs-GRU candidate loss is already present before NMS, especially in Car
and Truck raw geometry, while ranking explains the seed0 reversal.

The existing frozen-producer Q-only experiment is the only detector-side
selection change with three-producer positive evidence:
Overall 3D moderate Q-off to Q-on is
`+0.5933 / +0.4698 / +0.9258`, mean `+0.6630`, with all three producers
positive. It changes only candidate scores before top-k/NMS and leaves raw
geometry bit-identical.

This experiment asks:

> With the same Q-only recipe, is the matched GRU producer a better
> engineering base than the RSSM producer for the primary 3D moderate metric?

This is an AP-oriented engineering comparison, not evidence for a stochastic
RSSM mechanism.

## 2. Frozen treatment and control

- Producers are the matched corrected-dataflow GRU ep24 checkpoints for seed
  0/1/2. Their configurations and weights are frozen.
- Q training seed is fixed at 0 for every producer, matching the RSSM Q-only
  replication.
- Train only `pts_bbox_head.conv_iou.weight` and `.bias` for four cosine
  epochs. Every other parameter must remain bit-identical to the producer.
- Same aligned-IoU target, per-class quality branch, negative/geometry sample
  counts, `iou_score_fusion=True`, and fused classes `[Car, Truck]` as the RSSM
  Q-only control.
- Same 2040-frame TJ4D val split, `samples_per_gpu=4`, workers 2,
  deterministic seed 0, public `nms_pre=1000`, per-class NMS and
  `max_num=300`.
- Training GPUs are 5/6/7, one producer seed per GPU.

The control result is the existing RSSM Q-only ep4 evaluation, whose three
producer deltas and complete 81-metric receipts are already recorded.

## 3. Endpoints

Primary within-arm endpoint:

\[
\Delta_{\mathrm{GRU+Q},s}
= A_{\mathrm{GRU+Q},s}-A_{\mathrm{GRU\_Qoff},s}
\]

for `pts_bbox/KITTI/Overall_3D_moderate` at the fixed ep4 Q checkpoint.

Primary architecture endpoint:

\[
\Delta_{\mathrm{arch},s}
= A_{\mathrm{GRU+Q},s}-A_{\mathrm{RSSM+Q},s}.
\]

Report all three producer deltas, their equal-weight mean, sample standard
deviation and two-sided 95% t interval with `df=2`. The three producers are
the statistical units.

Secondary endpoints: Overall BEV/2D, Car/Truck strict, Ped/Cyclist loose,
all 81 AP values, raw-Q tensor invariance and Q-off/Q-on output changes.

## 4. Gates

### GRU Q-only deployment gate

1. all three producer Overall 3D deltas are non-negative;
2. their mean is at least `+0.20 AP`;
3. neither Ped nor Cyc 3D moderate strict drops by more than `0.50 AP`;
4. Overall 2D does not drop by more than `0.50 AP` in any producer;
5. all non-Q tensors are bit-identical and all 81 AP values are finite.

### Architecture selection

Choose the higher three-producer mean at ep24 between GRU+Q and RSSM+Q only if:

- the winner passes the deployment gate;
- the same Q recipe and evaluator were used;
- the advantage is not carried by one producer alone and the 95% interval is
  reported.

Otherwise retain both as unresolved engineering candidates. Do not cherry-pick
a producer seed.

## 5. Interpretation boundary

Q-only changes candidate scores and therefore top-k/NMS retention. It does not
repair raw missing geometry and cannot be attributed to RSSM. A positive
GRU+Q result supports choosing the GRU engineering base under candidate
selection; it does not prove that RSSM's latent recurrence is useless in every
setting.

No new recurrent/readout module is authorized by this experiment.

## 6. Reporting

Record the interval mean and full-run peak as not applicable: this is a
four-epoch frozen-producer readout experiment with a fixed ep4 endpoint, not a
new 24-epoch training curve. Retain all per-producer 81 metrics, source and
checkpoint hashes, runtime receipts, Q-off/Q-on summaries and all eval logs.
