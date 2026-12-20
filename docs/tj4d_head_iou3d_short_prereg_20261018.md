# TJ4D true 3D-IoU quality supervision short training preregistration

- **Experiment ID:** `tj4d_head_iou3d_short_20261018`
- **Date (UTC):** 2026-10-18
- **Status:** preregistered; short training to be launched on GPU 5/6/7.
- **Question:** Does replacing the detection-head XY-centerness quality target with a quality target computed from decoded prediction vs. GT aligned 3D IoU improve the frozen GP-MSF detector?

## Hypothesis

The old quality target is a 2D/center proxy and can disagree with the metric-critical 3D localization error. `aligned_iou3d` should provide a quality signal that is geometrically aligned with the final 3D box quality. This is a mechanism test, not a promise of AP gain.

## Frozen source and protocol

- Source checkpoint: `/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth`.
- Config: `/home/lurui/workspace/R4Det/me_rssm/configs/TJ4D-head_iou3d_short_20261018.py`.
- GPUs: only 5/6/7, 3-process DDP; deterministic seed `20261018`.
- Actual short horizon: 4 epochs, with validation and checkpoint at every epoch.
- The four-epoch result is explicitly a short-window probe and is not substituted for the formal fixed `ep12-16` five-epoch mean.

## Single intervention

```text
pts_bbox_head.iou_target_type:
    legacy_centerness -> aligned_iou3d
```

The aligned target uses decoded predicted boxes and GT boxes, preserves the original yaw residual handling, and supervises the existing IoU/quality branch. Classification, box regression, direction losses, anchor assignment, RSSM/GP-MSF, data, optimizer, schedule, and NMS remain unchanged.

## Explicitly disabled

- `iou_negative_samples=0`
- `iou_score_fusion=False`
- no readout
- no OCGR, candidate/anchor-box, Transformer, or fusion change
- no additional hyperparameter search or seed sweep

## Checks before interpreting AP

1. The runtime log must show the aligned target path is active.
2. `_iou3d_supervised_batches` must increase and `loss_iou` must remain finite.
3. The quality branch must receive finite nonzero gradients.
4. The source checkpoint must load without unexpected missing model parameters beyond the intended provenance buffer behavior.
5. Validation must complete for saved epochs and retain the full per-epoch log.

## Reporting and decision rule

Report all three, with exact value and epoch where relevant:

1. **Actual-window mean:** ep1-ep4 equal-weight mean, `n=4`.
2. **All-epoch peak:** highest single validation point among all epochs with validation records, `value @ epoch`.
3. **Best saved:** highest point among epochs whose checkpoint was actually saved, `value @ epoch`.

Also report Car/Truck/Pedestrian/Cyclist breakdown, classification/regression/direction/quality losses, quality-gradient/target diagnostics, and comparison with the frozen source. Loss reduction alone is not evidence of AP improvement. If AP is neutral/negative and the quality ranking does not improve, stop this branch rather than adding negative samples or score fusion as a rescue.

Machine-readable record: `me_rssm/configs/experiment_head_iou3d_short_20261018.json`.
