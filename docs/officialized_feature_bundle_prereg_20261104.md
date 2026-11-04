# Officialized feature-path bundle on the N3/BPTT0 mainline (2026-11-04)

Status: **FROZEN BEFORE TRAINING; QUEUED AFTER THE ACTIVE PREFIX REPLICATES**

## Question

On the corrected N3/no2d_igdr/BPTT0 RSSM mainline, does restoring the shared
SGDet3D/R4Det feature paths recover AP without the class-tradeoff pattern seen
in head-only and geometry-only interventions?

This is a **bundle screen**, not a per-module causal experiment. It asks whether
the officialized feature stack has enough promise to justify later factorized
ablations.

## Fixed recipe

- Base source: `b403963099c1f092c95182bc72bbdde9c85e83f1`.
- One source patch: SRP now computes the range-view foreground logit on history
  frames without adding history losses. Previously `curr_frame_supervision=False`
  made `rangeview_logit=None`, which is incompatible with `use_sa_radarnet=True`.
- Backbone/fusion: current mainline `ConcatConvFusion`.
- Temporal model: `MotionAlignedRSSMFusion`, N=3, `rssm_bptt_steps=0`.
- Head: unchanged current head-v2.
- GPUs: 5/6/7, 3-rank DDP.
- Batch: 2 samples/GPU, gradient accumulation 2, effective batch 12.
- Schedule: 24 epochs, unchanged cosine/LR/KL schedule, seed 0.
- Data: unchanged TJ4D train/val pipeline needed by the enabled 2D/range branches.
- Checkpoints: interval 2, last epoch must be `epoch_24.pth`.

## Enabled modules

| module | setting | note |
|---|---|---|
| GDC | `use_radar_depth=True` | enables radar-conditioned depth input only; inherited relative-depth supervision stays unchanged |
| SRP | `use_sa_radarnet=True` | range-view branch is forward-active on history and current frames |
| LACA | `use_backward_projection=True` | current repository path uses the all-cell BEV mask |
| explicit 2D RPN | `img_rpn_head` enabled | RPN cls/bbox losses active |
| explicit 2D RoI | `img_roi_head` bbox branch enabled | RoI bbox loss active |

## Unchanged supervision and explicit exclusions

- Depth supervision stays exactly as inherited from the current mainline:
  `use_depth_supervision=True`, with the existing relative-depth objective and
  loss weights unchanged. GDC only flips `depth_net.use_radar_depth` to True;
  probability/absolute/SAM2 depth losses remain zero as before.
- FRPN/BEV proposal supervision stays active exactly as inherited
  (`use_props_supervision=True`); this run does not remove it.
- Range-view foreground / `use_msk2d_supervision` stays active exactly as
  inherited; SRP needs the range-view path on every frame.
- IGDR: the RoI mask branch is intentionally disabled (`mask_head=None` and
  `mask_roi_extractor=None`), so `IGDRModule` is constructed but never receives
  instance features or performs fusion. The 2D branch is bbox-only.
- No new anchor, KL, predictor, NMS, output-budget, or test-time changes.
- No multi-seed or hyperparameter sweep.

## Historical evidence and non-duplication

- The current `no2d_igdr` mainline originated as a narrow 2026-09-21 ablation
  that disabled the whole 2D RPN/RoI instance branch together with IGDR. It was
  not introduced because the 2D branch had been shown harmful; later RSSM work
  inherited this simpler stack. The 3-seed `no2d_igdr` results therefore do not
  answer whether a bbox-only 2D branch helps.
- Explicit 2D RPN/RoI plus IGDR was trained in the full FG-FULL family. This run
  deliberately uses **bbox-only 2D RPN/RoI** and keeps IGDR inactive.
- In the original FG-FULL single seed, keeping the full 2D+IGDR bundle had
  higher ep12-16 Overall/Car/Truck but lower Cyclist/Ped than `no2d_igdr`;
  the effect was not adequately powered, and the bundle was not componentized.
- GDC was enabled in the official pretrain/det3d recipes but not in the current
  RSSM mainline. SRP and LACA were enabled in the official pretrained checkpoint
  recipe but not in the current RSSM mainline.
- The requested stack is therefore a new combination under the corrected local
  dataflow, not a rerun of FG-FULL or of the official SGDet3D training schedule.

## Checkpoint provenance and corrected dataflow

- `checkpoints/pretrained_tj4d.pth` is the official R4Det/SGDet3D TJ4D
  pretrained checkpoint from the model zoo, not a product of the local pipeline.
  Its embedded metadata names `type='SGDet3D'` and enables GDC, SRP, LACA, the
  2D RPN/RoI/mask branch, FRPN and depth pretraining together.
- The checkpoint contains 6 `img_rpn_head.*` tensors and 20
  `img_roi_head.*` tensors. With the bbox-only RoI head configured here, the
  checkpoint's mask-head tensors are expected unexpected keys under non-strict
  loading; they are not used.
- The 2026-09-20 VLSAM matching repair affected `gt_masks`/IGDR-mask labels, not
  the RPN/RoI bbox targets. That repair is immaterial here because the mask/IGDR
  path is disabled.
- The later Oct-2026 dataflow corrections do affect the 2D bbox branch: they fix
  resize/crop/flip/rotation transforms, keep 2D/3D/mask/center annotations on a
  shared validity mask, and pass the current single-frame metas to the 2D head.
  They also correct camera projection geometry consumed by GDC/LACA/SRP. The
  new run therefore trains from corrected targets and geometry; the old
  checkpoint is only a weight initialization.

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

If the bundle fails, close it as a failed combination and do not claim any
individual module is negative. If it passes, the next step is a factorized
ablation, not another all-at-once addition.

## Runtime facts to record

- source commit/tree and config SHA256
- smoke pass/fail and peak memory
- per-epoch 81-key validation JSON
- per-epoch train losses, KL stats, gradient norm, runtime/ETA
- final ep12-16 mean, full-run peak, best saved, last epoch
