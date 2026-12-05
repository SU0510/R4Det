# Pedestrian-only quality head preregistration

Status: **FROZEN BEFORE TRAINING** (2026-11-03, UTC)

## 1. Motivation

The Stage-A candidate audit showed that the current global score top-k retains
only about 54.4% of moderate Pedestrian GT. Raw candidate geometry exists for
nearly all of those GT, but a candidate-local ridge reranker cannot see enough
of the raw candidates without a large candidate cache. The next minimal
in-vivo test is therefore a Pedestrian-specific, per-anchor aligned-IoU quality
head that can score every raw anchor in the normal forward pass.

This is a head-only experiment. It does not modify the RSSM, ConvGRU, prior,
JEPA, predictor, backbone, detector geometry, NMS, or output budget.

## 2. Fixed experiment

- Producer: corrected N3/BPTT0 RSSM seed0 ep24
  `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/epoch_24.pth`.
- Base control: corrected Q-only frozen-producer 4e recipe.
  The only config delta is `iou_score_classes=[0]` instead of `[2, 3]`.
- Trainable parameters: only `pts_bbox_head.conv_iou.weight/bias`.
- Budget: 4 epochs, same optimizer, seed 0, frozen producer, GPU4 only.
- Data and evaluation: unchanged TJ4D train/val split and official evaluator.
- No checkpoint selection by AP. Record every epoch and the final epoch.

## 3. Mechanism and AP gates

The primary metric is official `pts_bbox/KITTI/Overall_3D_moderate`. Q-off
producer, the existing Car/Truck Q-only control, and this Ped-only arm are
reported separately; no result is called an RSSM contribution.

Mechanism gates:

- Pre-NMS Pedestrian moderate candidate recall improves by at least
  **+5.0 percentage points** over Q-off at the same checkpoint.
- Pedestrian score-to-IoU ordering improves over Q-off on the pre-NMS
  candidate subset; report the same-class IoU>0.1 diagnostic, but do not treat
  correlation alone as AP.
- Car/Cyclist/Truck candidate-stage coverage regression must be explained by
  the measured quota exchange; no silent claim of class isolation.

AP gates:

- Overall 3D moderate delta versus Q-off is at least **+0.15**.
- Pedestrian 3D moderate delta versus Q-off is at least **+0.50**.
- No Car/Cyclist/Truck 3D moderate guard metric falls by more than **0.50**
  relative to Q-off.
- If the arm passes, run the same recipe on producer seeds 1 and 2 before any
  claim of stability. If it fails, close the Ped-only quality route and do not
  sweep fusion exponent, class weights, or epochs.

## 4. Decision mapping

- `PASS`: mechanism and AP gates pass; proceed to a separate three-seed
  replication and then a Ped+Car/Truck fusion interaction study.
- `MECHANISM_ONLY`: Pedestrian recall/ranking passes but AP does not; do not
  add a larger network, investigate NMS/class competition.
- `AP_ONLY`: AP moves without candidate/ranking mechanism; treat as unstable
  and require seed replication before interpretation.
- `FAIL`: no candidate or AP gain; close this route.

The Stage-A `POOL_FAIL` remains a valid negative result: the accepted
deployment path is an in-network full-anchor quality scorer, not a cached
offline reranker over a tiny subset.
