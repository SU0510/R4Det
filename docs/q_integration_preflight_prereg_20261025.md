# Q integration preflight preregistration (2026-10-25)

## Question

Can the already screened per-class quality head be enabled in the complete
corrected-dataflow N3/BPTT0 detector training path without a numerical, gradient,
checkpoint, or score-fusion contract failure?

This is a **100-iteration wiring and numerical-integration preflight**, run on
GPU4 only. It is not an AP experiment, a long-run training result, or evidence
that Q should replace the mainline detector.

## Explicit non-goals

- No AP claim, epoch comparison, or checkpoint selection.
- No post-result tuning of Q classes, sampling counts, target, loss weight,
  fusion formula, optimizer, or learning rate.
- No multi-GPU run and no use of GPU5/6/7.
- No long training started automatically after this preflight.
- No claim that the short Q-only endpoint transfers to this fresh, fully
  trainable integration run.

## Fixed provenance

- Branch: `codex/q-quality-screen`
- Pre-launch repository HEAD:
  `0edc12b5ae41275cc8f39b6b3f6105d31d6c1299`
- Required dataflow-repair ancestor: `a502959` (verified ancestor of HEAD).
- Existing Q implementation commit:
  `6cf820e5dbb6ac78a82841daf74c6d3e8a9dcae8`
- Base recipe:
  `configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py`
- Preflight config:
  `configs/r4det/TJ4D-R4Det_q_integration_preflight_n3_bptt0_100it_20261025.py`
- Fixed config SHA256 for retry r2:
  `82aa2b687f6303f878ff4d815d3aee15ad9b2de1c2a211b9d9c15a54113ac4a5`.
  The launch receipt must reproduce this value; the source file must not change
  after launch.
- Pretrained initialization:
  `checkpoints/pretrained_tj4d.pth`, SHA256
  `5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b`.
- The pretrained checkpoint contains **zero** `conv_iou` or other quality
  tensors. The Q convolution and its counter therefore start fresh. This run is
  not a continuation of any Q-only checkpoint.
- Q-only reference evidence:
  `docs/evidence/quality_head_qonly_n3_bptt0_ep18_4e_20261024.json` (fixed ep4
  Overall 3D moderate `41.8175`, descriptive reference only).

## Fixed integration setting

- Full model training; neither `quality_head_only` nor `dense_head_only` is set.
- N3 sequence and `rssm_bptt_steps=0`.
- Q target `aligned_iou3d`, per-class channel layout, 32 negative samples and
  2048 geometry samples.
- Q score fusion enabled for Car and Truck (`iou_score_classes=[2, 3]`), matching
  the screened Q-only setting.
- `samples_per_gpu=2`, `workers_per_gpu=2`, deterministic seed 0, anomaly
  detection off.
- `IterBasedRunner(max_iters=100)`; checkpoint and log at iteration 100, text
  logging every 10 iterations, no validation inside this run.
- Work directory for retry r2:
  `/data/lurui/work_dirs/q_integration_preflight_n3_bptt0_100it_20261025_r2`.
- Launch command must set `CUDA_VISIBLE_DEVICES=4` and use
  `tools/train_vod_runtime.py` so a runtime receipt records the exact config
  hash and exit status.

## Pre-launch checks (completed before commit)

1. `a502959` is an ancestor of the launch HEAD.
2. GPU4 is free; GPU5/6/7 are not modified.
3. `pretrained_tj4d.pth` has no quality-head parameters.
4. Config resolution preserves N3, BPTT0, Q-on, 100 iterations, and no
   validation.
5. Contract suite passed: **166 passed** across
   `test_anchor3d_true_quality.py`, `test_centerhead_iou_decode.py`,
   `test_dataflow_contracts.py`, `test_pre_nms_match_quality.py`, and
   `test_dense_head_geomfix.py`.
6. The config and this preregistration are committed before launch.
7. Retry r2 additionally passed an isolated `IterBasedRunner` construction
   check with exactly `max_iters=100` and `max_epochs=None`.

## Launch attempt r1 and bounded amendment

Attempt r1 started at `2026-10-25T08:17:26Z` and failed before model training or
any optimizer iteration because MMConfig retained the base recipe's
`max_epochs=24` alongside the new `max_iters=100`. MMCV raised
`ValueError: IterBasedRunner: Only one of max_epochs or max_iters can be set`.
The preserved failed work dir is
`/data/lurui/work_dirs/q_integration_preflight_n3_bptt0_100it_20261025`; its
runtime receipt has `status=failed`, `exit_code=1`, and config SHA256
`6453615f5f313970cf2d34f960a160a071b0998c7d362cdbfac1b5fbf45c6162`.

Before retry, the only config change is the explicit declaration
`max_epochs=None` in the IterBasedRunner block, making the already intended
100-iteration budget unambiguous. No model, data, Q, optimizer, loss, or score
fusion setting changes. Retry r2 uses a new work dir and this amendment is
committed before launch. No result from r1 is interpreted.

## Acceptance criteria

The preflight passes only if all conditions hold:

1. The single rank runtime receipt is `completed` with exit code 0.
2. Training reaches iteration 100 and saves the iteration-100 checkpoint.
3. Every logged total loss, `loss_iou`, and gradient norm is finite.
4. `loss_iou` is present and nonzero, and the checkpoint records
   `_iou3d_supervised_batches > 0`.
5. The saved checkpoint contains `pts_bbox_head.conv_iou.weight` with shape
   `[48, 256, 1, 1]` and `pts_bbox_head.conv_iou.bias` with shape `[48]`.
6. A one-frame head-level deployment check shows that Q-off outputs are exactly
   equal to the corresponding base/Q-off boxes, scores, and labels. With Q on,
   outputs must remain finite and at least one declared Car/Truck score must
   change.
7. Code inspection and the passed contract tests confirm that fused Q scores
   are used before `nms_pre` top-k and by NMS, never only after top-k.
8. No OOM, NaN, traceback, shape mismatch, or dataflow contract error occurs.

GPU4 peak memory, wall time, and iteration throughput will be recorded as
engineering measurements, not performance gates.

## Decision

- **PASS**: Q is considered safe only for a separately preregistered matched
  full-detector comparison. Do not extend this run automatically and do not
  call the preflight an AP gain.
- **FAIL**: stop before any Q long run, preserve the receipt/log/checkpoint, and
  diagnose the exact failed invariant. Do not tune and relaunch under this
  preregistration.
