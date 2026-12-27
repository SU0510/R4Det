# Q-only dense quality screen preregistration (2026-10-23)

## Question

Can a quality branch supervised by exact same-class decoded 3D IoU improve
Car/Truck candidate ordering while every box, class score, producer feature,
and protected-class score remains unchanged?

This is a two-epoch screen, not a converged method claim. It isolates Q from
the failed geometry package G and from all full-head updates.

## Fixed source and implementation

- Source checkpoint:
  `/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth`
- Source checkpoint SHA256:
  `45722f38fb19f6d49a39eafb7c384862ef1435b902c43219a007a9c4a1113fe1`
- Config:
  `configs/r4det/TJ4D-R4Det_quality_head_qonly_2e_20261023.py`
- Config SHA256 at preregistration:
  `6d76c881fa281745a5abb0fbb0f5d0ee21cabf9e6ea98914d9cce56bbfabec73`
- Data, augmentation, assignment, checkpoint evaluation and official AP
  implementation are inherited unchanged from the source training config.
- GPU: one free GPU, preferring 5/6/7; if all three remain occupied by the
  matched BPTT run, use GPU4 explicitly in the runtime receipt.

The implementation commit/tree and actual GPU are added to the runtime manifest
before launch. No source file may change after launch.

## Unique trainable variable

`quality_head_only=True` freezes every parameter except
`pts_bbox_head.conv_iou`.

- backbone, image/radar necks, depth/LSS, fusion and RSSM: frozen/eval;
- classification, box regression and direction: frozen/eval;
- source boxes, labels, class scores and producer features: unchanged;
- only the quality convolution changes optimizer parameters.

The branch is class-specific: one quality probability per anchor and class.

## Quality supervision

For a decoded box and a valid GT of class `c`, the target is the exact rotated
3D IoU with the maximum same-class GT. Cross-class overlaps do not become
positive quality. Ignore-labelled anchors are excluded.

Each training batch combines three groups with separate mean normalization:

1. original assignment positives, using their matched decoded GT;
2. the 32 highest class-score assigned-background anchors per class;
3. a deterministic 2,048-anchor background pool whose best same-class geometry
   is retained, so low-class-score but high-IoU boxes are represented.

The first two epochs use AdamW lr `5e-4`, cumulative-iters 2, cosine decay and
gradient clipping 10.

## Inference score

For Car and Truck only:

`score[c] = sqrt(class_prob[c] * quality_prob[c])`.

The same fused score is used before the original top-k and by the original
class-wise NMS. Pedestrian and Cyclist class scores are untouched. Box
geometry and labels never change. Q-off and Q-on are evaluated from the same
checkpoint.

## Required comparisons

- source checkpoint, Q-off;
- trained Q checkpoint, Q-off;
- trained Q checkpoint, Q-on (Car/Truck only);
- per-epoch Q-on official 81 metrics;
- Car/Truck pre-top-k geometric coverage and final TP/FP/duplicate counts;
- finite AP/NaN/OOM/runtime-contract checks.

## Decision gates

The screen passes only if all hold:

1. Q-on Overall 3D moderate exceeds Q-off by at least `+0.20 AP`;
2. Car or Truck 3D moderate strict gains at least `+0.20 AP`;
3. no class loses more than `0.25 AP`;
4. Pedestrian/Cyclist deployment output scores remain identical;
5. 81/81 metrics are finite and the evaluator completes all 2,040 frames.

A pass permits a separately preregistered 4-epoch or second-seed screen. A fail
stops this feature-only Q branch; it does not by itself disprove a later
explicit box-conditioned quality architecture.

Because this is a two-epoch interrupted screen, the uniform training record
will report the actual window span and `n`, not a fictitious ep12-16 window.

## Known limitation

This v1 branch reads the corresponding BEV feature and anchor/class identity;
decoded box geometry supplies the detached target but is not concatenated as an
explicit input. If v1 fails, that limitation must be separated from the value
of a future explicitly box-conditioned Q branch.
