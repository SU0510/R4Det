# Pedestrian candidate reranker feasibility preregistration

Status: **FROZEN BEFORE THE STAGE-A RUN** (2026-11-03, UTC)

## 1. Question and boundary

The phase-1 ep24 candidate audit found that Pedestrian raw geometry is already
available, but a large fraction of good pedestrian boxes are removed by the
pre-NMS top-k selection. The purpose of this probe is to answer one narrow
question before any network training:

> Can a frozen, low-cost Pedestrian candidate reranker recover the good boxes
> that the current detector score loses at top-k, without changing the raw
> geometry or the non-Pedestrian candidate identities?

This is a diagnostic counterfactual. It is not an official AP experiment and
does not add a recurrent, RSSM, JEPA, prior, or readout module.

## 2. Fixed input

- Checkpoint: corrected-dataflow N3/BPTT0 RSSM seed0 ep24:
  `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/epoch_24.pth`.
- Source: frozen `b403963` archive at
  `/data/lurui/work_dirs/phase1_candidate_match_ep24_20261103/source`.
- Split: TJ4D validation 2040 frames, sequence proxy `image_idx // 10000`.
  The proxy is a maximal-consecutive-index proxy, not a verified physical-scene
  identity. No frame from a held-out sequence proxy is used to fit that fold's
  reranker.
- Inference: one GPU, one sample at a time, no model update. GPU4 is used
  because GPU5/6/7 have running experiments.
- Candidate cache: the deployed per-level `nms_pre=1000` top-k union plus the
  top `4096` candidates by Pedestrian class score. Raw candidate count and
  deployed top-k identities are recorded. The cache is only an inference
  artifact; it does not alter detector output.

## 3. Candidate representations and controls

The reranker sees only candidate-local, GT-free features:

- four class scores, max score, Pedestrian-versus-other margin, Pedestrian
  score percentile, level id;
- decoded box `x,y,z,w,l,h,yaw`, range, absolute lateral offset, log
  dimensions, aspect ratios, and log-ratios to canonical Pedestrian size;
- finite-geometry validity.

The target is the maximum 3D IoU of that candidate with any Pedestrian GT in
the same frame. Training uses only the other sequence-proxy groups. No target,
GT box, sample id, or held-out frame appears in the feature vector.

Arms, fixed before execution:

1. `baseline`: deployed score top-k.
2. `ped_score_only`: within the same Pedestrian quota, rank by the detector's
   Pedestrian class score.
3. `ridge_rerank`: within the same quota, rank by a closed-form ridge IoU
   predictor. `alpha=1.0`; no hyperparameter sweep.
4. `oracle_iou`: within the same quota, rank by the target IoU. This is an
   upper bound only and is never deployable.

Two quota definitions are reported:

- `strict`: preserve every non-Pedestrian baseline candidate; replace only
  those baseline candidates whose argmax class is Pedestrian.
- `expanded`: preserve every non-Pedestrian baseline candidate; use the same
  Pedestrian slot count but allow a row whose Pedestrian class score is
  positive even if another class has the argmax. This tests whether the
  Pedestrian class head already contains enough evidence when the global
  max-score ranking suppresses it.

The `expanded` arm is a diagnostic, not a claim that changing the selected
class label is safe. Any deployable version must separately specify class
probability handling and NMS interaction.

## 4. Metrics and gates

All recall values use moderate Pedestrian GT and 3D IoU >= 0.25. The candidate
pool must retain at least 98.5% of the raw Pedestrian coverage before the
reranker is considered interpretable. The primary comparison is the
leave-one-sequence-out mean against `baseline`, not a training AP curve.

Stage-A numerical gates:

- Pedestrian mid-range recall (30--50 m) improves by >= 5.0 percentage points;
- Pedestrian far-range recall (>= 50 m) improves by >= 5.0 percentage points;
- Pedestrian score-to-IoU Spearman on candidates with IoU > 0.1 reaches >= 0.30;
- the fitted reranker beats `ped_score_only` by >= 1.0 percentage point in the
  primary Pedestrian coverage;
- every non-Pedestrian baseline candidate identity is preserved in both quota
  arms (exact guard).

The `oracle_iou` result is reported only to separate a predictor failure from a
quota/pool failure. It cannot satisfy a deployment gate.

## 5. Decision mapping

- `PASS`: all Stage-A gates pass; only then may a Q-only checkpoint replication
  be started. A separate preregistration is required before adding a trained
  reranker or changing the detector.
- `PREDICTOR_FAIL`: pool and oracle are adequate but the ridge arm misses the
  coverage or Spearman gate; stop this feature family and investigate
  candidate features, not AP.
- `QUOTA_FAIL`: oracle improves substantially but the fixed Pedestrian slot
  count is insufficient; stop fitting more score heads and design a separate
  class-aware budget experiment.
- `POOL_FAIL`: the cache does not reproduce the known raw Pedestrian coverage;
  no method conclusion is allowed until the cache is enlarged or audited.

No result from this probe is an AP result. A network module is not authorized
by a candidate-stage pass.
