# TJ4D pre-NMS candidate coverage audit

- **Experiment ID:** `tj4d_pre_nms_candidate_audit_20261019`
- **Status:** prepared and preregistered; no GPU audit has been run yet.
- **Purpose:** determine whether the current AP ceiling is already fixed by candidate geometry before NMS, or whether sufficiently good candidates are being lost during ranking/NMS.
- **Primary tool:** `/home/lurui/workspace/R4Det/tools/audit_pre_nms_recall.py`
- **Source config:** `/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_formal24e_dense_bptt1.py`
- **Source checkpoint:** `/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth`
- **Split:** TJ4D validation set; GT is diagnostic only.

## What is measured

The tool mirrors the deployed `Anchor3DHead.get_bboxes_single` path and records three candidate sets:

1. `raw`: all decoded anchors before each level's `nms_pre` top-K filter;
2. `pre_nms`: the exact candidates retained by the deployed per-level `nms_pre`, before NMS;
3. `post_nms`: the actual deployed final boxes after NMS and direction correction.

For every GT instance it records:

- maximum geometry-only 3D IoU;
- maximum IoU among candidates whose argmax class equals the GT class;
- best candidate class and score;
- range and class;
- whether it passes its class-specific strict threshold.

Thresholds are diagnostic only:

- all candidates: IoU `0.25` and `0.50`;
- strict: Pedestrian/Cyclist `0.25`, Car/Truck `0.50`, matching the TJ4D/KITTI evaluation split used by this repository.

The report includes per-class summaries and two losses:

```text
raw → pre_nms: geometry lost by per-level top-K
pre_nms → post_nms: geometry lost by NMS/ranking
```

## Decision gate

| Audit result | Next mechanism |
|---|---|
| `raw` geometry recall is low | repair anchor/proposal geometry, z/size/yaw encoding, or assignment; do not start Transformer/readout work first |
| `raw` is good but `pre_nms` drops | repair `nms_pre`/top-K selection or ranking |
| `pre_nms` is good but `post_nms` drops | repair quality ranking/NMS or test pre-NMS query refinement |
| geometry is good but argmax-class coverage is poor | repair class/quality calibration or assignment |
| candidate coverage is good at all stages | investigate box parameterization/readout and detector regression; do not infer that fusion is the bottleneck |

The audit does not modify model weights, scores, NMS, or configuration. It produces no AP and cannot be used as a performance claim.

## Launch, after GPU5/6/7 are free

Run on exactly one available project GPU, not all three:

```bash
CUDA_VISIBLE_DEVICES=6 /home/lurui/envs/miniforge3/envs/r4det/bin/python \
  /home/lurui/workspace/R4Det/tools/audit_pre_nms_recall.py \
  --config /data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_formal24e_dense_bptt1.py \
  --checkpoint /data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth \
  --out-dir /data/lurui/work_dirs/pre_nms_candidate_audit_20261019 \
  --gpu-id 0 --workers 2
```

The logical `--gpu-id` is `0` because `CUDA_VISIBLE_DEVICES=6` remaps physical GPU6 to logical device 0. If GPU6 is occupied, use physical GPU5 or GPU7 instead, with the corresponding visibility value.

This is a read-only diagnostic, not a training experiment. If it is completed, record the full report, input hashes, per-class/per-range diagnostics, and the decision in `/home/lurui/workspace/R4Det/docs/training_runs_full.md`; do not fabricate the fixed ep12–16 training-window mean for this audit.

Machine-readable preregistration: `/home/lurui/workspace/R4Det/me_rssm/configs/experiment_pre_nms_audit_20261019.json`.
