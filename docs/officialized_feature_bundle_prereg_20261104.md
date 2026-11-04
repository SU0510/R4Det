# Officialized SGDet3D stack without PDF/IGDR, with the initial head (2026-11-04)

Status: **FROZEN BEFORE TRAINING; WAITING FOR ACTIVE SEED42 TO RELEASE GPU5/6/7; THE CANCELED PREFIX REPLICATE QUEUE IS NOT A DEPENDENCY**

## Question

On the corrected N3/BPTT0 RSSM mainline, does enabling the shared
SGDet3D/R4Det feature and supervision paths recover AP without the
class-tradeoff pattern seen in head-only and geometry-only interventions, when
the two R4Det-specific modules PDF/BackwardProjection and IGDR are explicitly
excluded, the unused VLSAM instance-mask branch is removed, and the detector is
rolled back to the initial four-size/eight-anchor Anchor3DHead?

This is a **bundle screen**, not a per-module causal experiment. It tests the
officialized shared network as a whole. If it fails, no individual component is
thereby disproved.

## Defining exclusions

- **PDF / LACA / BackwardProjection** is disabled through
  `use_backward_projection=False`; its dependent latter FRPN branch is removed.
- **IGDR fusion** is disabled through the new explicit `use_igdr=False` switch.
  The 2D RoI mask head and `LoadVLSAMAnnotations` are also removed because the
  mask prediction is not consumed downstream once IGDR is off. The training-time
  second 2D inference pass used only to build IGDR inputs is skipped.
- **head-v2 extras** are removed: no Pedestrian multi-anchor mapping, direction
  ignore list, IoU/quality branch or shared stem. The head is restored to the
  original `TJ4D-R4Det_det3d_2x4_12e.py` four-size/eight-anchor contract.

## Fixed recipe

- Base source: `b403963099c1f092c95182bc72bbdde9c85e83f1`.
- Source patches:
  1. SRP computes the range-view foreground logit on history frames without
     adding history losses.
  2. `use_igdr` explicitly gates the IGDR module, head downsampler, and both
     training/test instance-fusion forward passes independently of the 2D mask
     head.
  3. The train pipeline drops `LoadVLSAMAnnotations` and no longer collects
     `gt_masks`, so disabling the mask head also removes its data-loading cost.
- Backbone/fusion: current mainline `ConcatConvFusion`.
- Temporal model: `MotionAlignedRSSMFusion`, N=3, `rssm_bptt_steps=0`.
- Head: initial R4Det four-size/eight-anchor `Anchor3DHead` from the official detection config.
- GPUs: 5/6/7, 3-rank DDP.
- Batch: 2 samples/GPU, gradient accumulation 2, DDP3, effective batch 12.
  The historical bs4 path is intentionally not restored because it previously
  destabilized this RSSM stack; bs2 x GA2 preserves the same effective batch.
- Dataloader: `workers_per_gpu=2`, matching the matched mainline control recipe.
- Optimization: R4Det's official detection-stage recipe — AdamW with peak
  `lr=2e-4`, `betas=(0.95, 0.99)`, `weight_decay=0.01`, no LR warmup,
  `CosineAnnealing` over the complete 18-epoch horizon,
  `min_lr_ratio=1e-5`, and gradient clipping `max_norm=35`.
- Schedule: 18 epochs, seed 0. The RSSM KL ramp is scaled with the horizon:
  `0 -> 1.0` over ep0-8 instead of ep0-10 over 24 epochs; the final KL weight
  remains `1.0`.
- Data: TJ4D train/val pipeline, with the unused VLSAM mask loader and `gt_masks` collection removed from training.
- Checkpoints: interval 2, last epoch must be `epoch_18.pth`.
- Preflight (2026-11-04): the exact config passed a real-data 2-step train +
  2-sample validation smoke on an idle GPU (`peak=18.64 GiB`, final
  `SMOKE: ALL OK`). This caught and fixed a bbox-only 2D RoI inference
  unpacking bug (`e86290e`); the queue will still rerun the same smoke on
  GPU5 after the active training releases the devices.

## Enabled shared modules and supervision

| module/loss | setting | note |
|---|---|---|
| GDC | `use_radar_depth=True` | radar-conditioned depth input |
| SRP | `use_sa_radarnet=True` | range-view path active on history and current frames |
| explicit 2D RPN | `img_rpn_head` enabled | RPN cls/bbox losses active |
| explicit 2D RoI bbox | `img_roi_head.with_bbox=True` | RoI bbox loss active |
| initial Anchor3DHead | four sizes × two rotations | 8 anchors; no v2 mapping/direction-ignore/IoU/shared-stem extras |
| depth probability | `loss_prob_weight=0.1` | matches the repository's official detection-stage depth recipe |
| depth absolute | `loss_abs_weight=0.01` | sparse LiDAR-depth Smooth L1 |
| depth dense/SAM2 | `loss_sam2_weight=0.02` | dense `my_gt_depth` Smooth L1 |
| depth relative | `relative_loss_weight=0.04` | inherited current-mainline foreground ranking term |
| FRPN former | `use_props_supervision=True` | active; latter depends on disabled PDF |
| range-view foreground | `use_msk2d_supervision=True` | MRF3Net supervision active |

## Other fixed boundaries

- The initial head restores its matching four-entry per-class assigner list.
  NMS/output budget, predictor and test-time behavior are otherwise unchanged.
- Optimization intentionally follows the official R4Det detection recipe and
  uses an 18-epoch horizon. The comparison with the 24-epoch matched baseline is
  therefore schedule/optimizer-confounded and is a screen gate, not a
  single-variable component estimate.
- No multi-seed or hyperparameter sweep.
- The corrected 2026-09-20 one-to-one VLSAM matching remains available but is
  not exercised because the mask branch is disabled.

## Historical evidence and non-duplication

- The current `no2d_igdr` mainline originated as a narrow 2026-09-21 ablation
  that disabled the whole 2D RPN/RoI instance branch together with IGDR. It was
  not introduced because the 2D branch was shown harmful; later RSSM work
  inherited this simpler stack.
- Full FG-FULL previously trained 2D RPN/RoI, mask and IGDR together, but also
  carried several foreground/depth losses and was not componentized.
- head-v2 previously improved the project baseline mainly through Car recall and
  loose AP, but this experiment intentionally rolls back to the original head to
  test the shared officialized network without project-specific head extras.
- This run differs from those runs by keeping the depth family and 2D bbox
  supervision while disabling PDF, IGDR, VLSAM masks and head-v2 extras.
- GDC was enabled in the official pretrain/det3d recipes but not in the current
  RSSM mainline. SRP was enabled in the official pretrained checkpoint recipe
  but not in the current RSSM mainline.

## Checkpoint provenance

- `checkpoints/pretrained_tj4d.pth` is the official R4Det/SGDet3D TJ4D model-zoo
  checkpoint, not a product of the local pipeline. Its embedded metadata names
  `type='SGDet3D'` and enables GDC, SRP, PDF, the 2D RPN/RoI/mask branch, FRPN
  and depth pretraining together.
- The checkpoint contains 6 `img_rpn_head.*` tensors and 20
  `img_roi_head.*` tensors. With the mask head disabled here, the 8 active
  bbox-RoI tensors are expected to load and the 12 mask tensors are ignored.
- The initial 8-anchor head has the same 32/56/16 output-channel layout as the
  official checkpoint, so its cls/reg/dir tensors should load without the
  head-v2 size mismatch.
- The old checkpoint is only a weight initialization: every target and loss is
  recomputed by the corrected local pipeline during the 18-epoch fine-tune.

## Reference

Matched corrected mainline seed0:

- ep12-16 Overall 3D moderate mean: `38.5453`
- full-run peak: `42.1409 @ ep9`
- ep12-16 Truck strict: `27.1600`
- ep12-16 Cyclist loose: `47.4391`
- ep12-16 Car strict: `52.6313`
- ep12-16 Ped loose: `26.9508`

## Frozen gates

Report both the ep12-16 five-epoch mean and the full-run peak. The ep12-16
window remains complete with per-epoch validation. Because this run now uses
the official 18e optimizer schedule, the frozen gates below are coarse
stop/go screens against the prior matched baseline, not causal schedule-matched
AP deltas. Primary gate:

1. Overall 3D moderate ep12-16 mean must be at least `39.5453` (`+1.00` over
   the matched baseline).

Guard gates:

2. Car strict, Truck strict, Cyclist loose, and Ped loose each drop by no more
   than `1.00` in the same ep12-16 window.
3. Overall 3D full-run peak must exceed `42.1409`.
4. No NaN/Inf, no OOM escape, and 2040 validation frames must be evaluated.
5. Model construction must show `igdr_fusion=None`, no BackwardProjection,
   no 2D mask head, and an initial head with exactly 8 anchors.

If the bundle fails, close it as a failed combination and do not claim any
individual module is negative. If it passes, the next step is a factorized
ablation, not another all-at-once addition.

## Runtime facts to record

- source commit/tree and config SHA256
- smoke pass/fail and peak memory
- per-epoch 81-key validation JSON
- per-epoch train losses including all four depth terms, KL stats, gradient norm
- final ep12-16 mean, full-run peak, best saved, last epoch
- smoke peak memory and the bbox-only 2D RoI regression test
