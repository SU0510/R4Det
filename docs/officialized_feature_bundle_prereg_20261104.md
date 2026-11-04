# Officialized SGDet3D stack without PDF and IGDR (2026-11-04)

Status: **FROZEN BEFORE TRAINING; QUEUED AFTER THE ACTIVE PREFIX REPLICATES**

## Question

On the corrected N3/BPTT0 RSSM mainline, does enabling the shared
SGDet3D/R4Det feature and supervision paths recover AP without the
class-tradeoff pattern seen in head-only and geometry-only interventions, when
the two R4Det-specific modules PDF/BackwardProjection and IGDR are explicitly
excluded?

This is a **bundle screen**, not a per-module causal experiment. It tests the
officialized shared network as a whole. If it fails, no individual component is
thereby disproved.

## Defining exclusions

- **PDF / LACA / BackwardProjection** is disabled through
  `use_backward_projection=False`; its dependent latter FRPN branch is removed.
- **IGDR fusion** is disabled through the new explicit `use_igdr=False` switch.
  The 2D RoI mask head stays active for its own auxiliary supervision, but its
  instance/mask features cannot enter the BEV detector. The training-time
  second 2D inference pass used only to build IGDR inputs is also skipped.

## Fixed recipe

- Base source: `b403963099c1f092c95182bc72bbdde9c85e83f1`.
- Source patches:
  1. SRP computes the range-view foreground logit on history frames without
     adding history losses.
  2. `use_igdr` explicitly gates the IGDR module, head downsampler, and both
     training/test instance-fusion forward passes independently of the 2D mask
     head.
- Backbone/fusion: current mainline `ConcatConvFusion`.
- Temporal model: `MotionAlignedRSSMFusion`, N=3, `rssm_bptt_steps=0`.
- Head: unchanged current head-v2.
- GPUs: 5/6/7, 3-rank DDP.
- Batch: 2 samples/GPU, gradient accumulation 2, effective batch 12.
- Schedule: 24 epochs, unchanged cosine/LR/KL schedule, seed 0.
- Data: unchanged TJ4D train/val pipeline.
- Checkpoints: interval 2, last epoch must be `epoch_24.pth`.

## Enabled shared modules and supervision

| module/loss | setting | note |
|---|---|---|
| GDC | `use_radar_depth=True` | radar-conditioned depth input |
| SRP | `use_sa_radarnet=True` | range-view path active on history and current frames |
| explicit 2D RPN | `img_rpn_head` enabled | RPN cls/bbox losses active |
| explicit 2D RoI bbox | `img_roi_head.with_bbox=True` | RoI bbox loss active |
| explicit 2D RoI mask | `img_roi_head.with_mask=True` | VLSAM mask loss active, but detached from BEV fusion because IGDR is off |
| depth probability | `loss_prob_weight=0.1` | matches the repository's official detection-stage depth recipe |
| depth absolute | `loss_abs_weight=0.01` | sparse LiDAR-depth Smooth L1 |
| depth dense/SAM2 | `loss_sam2_weight=0.02` | dense `my_gt_depth` Smooth L1 |
| depth relative | `relative_loss_weight=0.04` | inherited current-mainline foreground ranking term |
| FRPN former | `use_props_supervision=True` | active; latter depends on disabled PDF |
| range-view foreground | `use_msk2d_supervision=True` | MRF3Net supervision active |

## Other fixed boundaries

- No change to anchors, KL, predictor, NMS, output budget, test-time behavior,
  optimizer, LR, batch or schedule.
- No multi-seed or hyperparameter sweep.
- The 2D mask branch uses the corrected 2026-09-20 one-to-one VLSAM matching and
  the later aligned 2D/3D annotation filtering.

## Historical evidence and non-duplication

- The current `no2d_igdr` mainline originated as a narrow 2026-09-21 ablation
  that disabled the whole 2D RPN/RoI instance branch together with IGDR. It was
  not introduced because the 2D branch was shown harmful; later RSSM work
  inherited this simpler stack.
- Full FG-FULL previously trained 2D RPN/RoI, mask and IGDR together, but also
  carried several foreground/depth losses and was not componentized.
- This run differs by keeping the full 2D branch and depth family while
  explicitly disabling both PDF and IGDR.
- GDC was enabled in the official pretrain/det3d recipes but not in the current
  RSSM mainline. SRP was enabled in the official pretrained checkpoint recipe
  but not in the current RSSM mainline.

## Checkpoint provenance

- `checkpoints/pretrained_tj4d.pth` is the official R4Det/SGDet3D TJ4D model-zoo
  checkpoint, not a product of the local pipeline. Its embedded metadata names
  `type='SGDet3D'` and enables GDC, SRP, PDF, the 2D RPN/RoI/mask branch, FRPN
  and depth pretraining together.
- The checkpoint contains 6 `img_rpn_head.*` tensors and 20
  `img_roi_head.*` tensors. With the mask head enabled here, all active learned
  RPN/RoI tensors are expected to load under mmcv's non-strict semantics.
- The old checkpoint is only a weight initialization: every target and loss is
  recomputed by the corrected local pipeline during the 24-epoch fine-tune.

## Reference

Matched corrected mainline seed0:

- ep12-16 Overall 3D moderate mean: `38.5453`
- full-run peak: `42.1409 @ ep9`
- ep12-16 Truck strict: `27.1600`
- ep12-16 Cyclist loose: `47.4391`
- ep12-16 Car strict: `52.6313`
- ep12-16 Ped loose: `26.9508`

## Frozen gates

Report both the ep12-16 five-epoch mean and the full-run peak. Primary gate:

1. Overall 3D moderate ep12-16 mean must be at least `39.5453` (`+1.00` over
   the matched baseline).

Guard gates:

2. Car strict, Truck strict, Cyclist loose, and Ped loose each drop by no more
   than `1.00` in the same ep12-16 window.
3. Overall 3D full-run peak must exceed `42.1409`.
4. No NaN/Inf, no OOM escape, and 2040 validation frames must be evaluated.
5. Model construction must show `igdr_fusion=None`, no BackwardProjection, and
   an active 2D mask head.

If the bundle fails, close it as a failed combination and do not claim any
individual module is negative. If it passes, the next step is a factorized
ablation, not another all-at-once addition.

## Runtime facts to record

- source commit/tree and config SHA256
- smoke pass/fail and peak memory
- per-epoch 81-key validation JSON
- per-epoch train losses including all four depth terms, KL stats, gradient norm
- final ep12-16 mean, full-run peak, best saved, last epoch
