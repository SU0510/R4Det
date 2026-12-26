# Probe 6 — training-set positive-sample coverage

CPU-only, read-only diagnostic. No GPU, no training, no writes outside this directory.

| item | value |
|---|---|
| generated | 2026-11-10 17:43:13 |
| snapshot | `/data/lurui/source/r4det_laca_sgcb_20261105` @ `ba680185216c` |
| config | `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py` |
| pre-registered protocol | `PROTOCOL.md` (written before the first number) |
| train annotations | `data/TJ4D/TJ4D_infos_train.pkl`, 5706 unique frames |
| GT in the four metric classes | 24081 |
| mmdet3d import | `/data/lurui/source/r4det_laca_sgcb_20261105/mmdet3d/__init__.py` (mmdet 2.28.2, mmcv 1.7.1, torch 2.0.1+cu118) |
| device / wall clock | CPU, 316s (`probe6_pos_coverage.py --out-dir /data/lurui/source/r4det_laca_sgcb_20261105/diagnostics_20261108/probe6_pos_coverage`) |

### Code provenance (files the口径 depends on)

| file | last commit touching it | sha256 (16) |
|---|---|---|
| `mmdet3d/core/evaluation/kitti_utils/eval.py` | b7c0c59 2026-11-05 03:33:14 +0000 | `0c0efa14d282f9d1` |
| `mmdet3d/models/dense_heads/train_mixins.py` | e6e2e13 2026-10-21 06:17:34 +0000 | `7cf80c0e4ed69e70` |
| `mmdet3d/models/dense_heads/anchor3d_head.py` | 459f3f2 2026-10-22 03:11:52 +0000 | `17b1495587c650a9` |
| `mmdet3d/core/anchor/anchor_3d_generator.py` | 84b0401 2026-10-20 13:23:35 +0000 | `5abec909439a5c29` |
| `mmdet3d/datasets/TJ4D_dataset.py` | b7c0c59 2026-11-05 03:33:14 +0000 | `1250f90f555bcadf` |
| `mmdet3d/core/bbox/iou_calculators/iou3d_calculator.py` | f07c0a2 2026-05-22 14:12:27 +0000 | `aed5726c48ace572` |
| `mmdet3d/core/bbox/structures/lidar_box3d.py` | f07c0a2 2026-05-22 14:12:27 +0000 | `62d83b5c36223861` |
| `configs/r4det/TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py` | b7c0c59 2026-11-05 03:33:14 +0000 | `26398f041d39a1f6` |
| `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py` | e271dbe 2026-11-05 05:41:12 +0000 | `e4b5e10f3d4653a0` |
| `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py` | untracked | `179905364d88b647` |

Every file above is clean in `git status` (only unrelated `balancev1` configs are modified and the `laca_sgcb` config is untracked, i.e. this file is its identity). The snapshot git HEAD moved during the session (`f4a479d1` when first inspected → `ba680185` at run time, CBM commits in between); none of the口径 files changed.

## 0. One-line answer

Moderate-set (≤70 m) coverage — cov_any / cov_hq: Pedestrian 99.8%/99.1%, Cyclist 100.0%/100.0%, Car 99.9%/99.8%, Truck 97.3%/86.2%. **There is no large training-side positive-sample hole for Pedestrian/Cyclist/Car (≥99.8% of GT get a positive anchor); the only systematic gap is Truck: in the identity frame 13.8% of moderate Truck GT have no anchor at IoU ≥ 0.5 and 2.7% have none at all (≥ min_pos_iou), driven by the single 10.76 m anchor being undersized for the ~19 m trailer mode that holds 82.6% of that residue.**

## 1. Metric definitions actually used (all read out of repo code)

### 1.1 Difficulty / the `moderate` bucket

`mmdet3d/core/evaluation/kitti_utils/eval.py:clean_data` (lines 29-115) does **not** use 2D box height, truncation or occlusion for TJ4D: those tests are commented out (lines 32-34, 84-86, 107-109). The live rule (`eval.py:47-57`) rewrites each GT difficulty from the camera-frame 3D range `d = sqrt(x^2+y^2+z^2)` of the KITTI `location` field:

| eval difficulty | GT set kept (`eval.py:87`: `ignore = difficulty > req or == -1`) |
|---|---|
| easy (0) | `0 < d <= 50` |
| **moderate (1)** | **`0 < d <= 70` — cumulative: easy ⊂ moderate** |
| hard (2) | all |

Two consequences that shape every table below: the main-metric "moderate" bucket is a **≤70 m range gate**, not a 50-70 m shell (the shell is reported separately), and this is a *distance* difficulty, so "moderate" difficulty and "distance" are the same axis — the `<20 / 20-40 / >40 m` split is the informative one. Stored `difficulty < 0` GT: **0**, so no GT is dropped by the `-1` gate.

### 1.2 Which IoU threshold the main metric uses per class

`eval.py:707-713` (`lap1=0.5` at index 0 → postfix `_strict`, `eval.py:780`; `lap2=0.25` at index 1 → `_loose`) and the overall mean `np.concatenate((mAP3d[:2,:,1], mAP3d[2:4,:,0]))` (`eval.py:806`) give, for `class_names = [Pedestrian, Cyclist, Car, Truck]` (official config line 7): **Pedestrian 0.25, Cyclist 0.25 (loose), Car 0.50, Truck 0.50 (strict)**. This matches the four metric keys in the project definition.

Self-check (`probe6_selfcheck.py`, log `probe6_selfcheck.log`): the exact training call `assign(anchors, gt, None, labels)` gives identical `gt_inds` to the `assign_wrt_overlaps(iou_calculator(...))` path used here (10/10 class-frame cases), and the class → anchor-size mapping is the identity 10/10 (each class's GT attain their highest IoU against their own size slot).

### 1.3 Positive assignment: head anchors + config assigners

| item | value |
|---|---|
| anchor tensor (run time) | `[1, 216, 248, 4, 2, 7]` → **107136 anchors/class** |
| anchor sizes (gen. order = class order) | `[[0.6, 0.8, 1.69], [0.78, 1.77, 1.6], [1.84, 4.56, 1.7], [2.66, 10.76, 3.47]]` — (dx,dy,dz) with dx = width |
| anchor rotations | `[0, 1.57]` |
| anchor BEV grid | 216 y-centers (−40..40 m) × 248 x-centers (0..70.4 m), PCM range `[0, -39.68, -4, 69.12, 39.68, 2]` |

| class | pos_iou_thr | neg_iou_thr | min_pos_iou | ignore_iof_thr | match_low_quality | gt_max_assign_all |
|---|---|---|---|---|---|---|
| Pedestrian | 0.35 | 0.20 | 0.20 | -1 | True | True |
| Cyclist | 0.35 | 0.20 | 0.20 | -1 | True | True |
| Car | 0.50 | 0.35 | 0.35 | -1 | True | True |
| Truck | 0.50 | 0.35 | 0.35 | -1 | True | True |

- Config: `…det3d_2x4_12e_official_9418d1.py:441-474`; `assigner_per_size=True` + `assign_per_class=True` (lines 385-387) ⇒ class *i* GT are matched **only** against size slot *i* (`train_mixins.py:138-155`).
- `match_low_quality` / `gt_max_assign_all` are unset in the config and take mmdet 2.28.2 defaults **True / True** (verified with `inspect.signature`).
- `FocalLoss` ⇒ head `sampling=False` (`anchor3d_head.py:199`) ⇒ `PseudoSampler`: every assigned positive reaches the loss.
- Assignment (`max_iou_assigner.assign_wrt_overlaps`): (a) anchor → its argmax GT if IoU ≥ `pos_iou_thr`; (b) for each GT whose best anchor IoU ≥ `min_pos_iou`, all anchors tied at that GT max are assigned to it. Derived definition used here:

  **covered (any) ⇔ max anchor IoU ≥ min_pos_iou** (0.20 Ped/Cyc, 0.35 Car/Truck); **high-quality covered ⇔ max anchor IoU ≥ pos_iou_thr** (0.35 / 0.50).

  The runner executes the real `assign_wrt_overlaps` and counts `gt_inds == gt+1`, so ties/overwrites are measured, not assumed: the empirical equivalence holds for **24081 / 24081 GT (100.00%)**.
- IoU = the assigner's own `BboxOverlapsNearest3D` → `bbox_overlaps_nearest_3d` (`iou3d_calculator.py:99-145`) → `LiDARInstance3DBoxes.nearest_bev` (`lidar_box3d.py:311-329`). That is **not** a rotated IoU: `nearest_bev` swaps (w,l) only when |yaw| > 45° and then treats the box as axis-aligned, so after the max over the two anchor yaws the number is **exactly invariant to yaw** (§10) and is a loose proxy for eval geometry. §9 quantifies how loose.

### 1.4 Reference frame, GT convention, and what is *not* modelled

- GT are taken through `TJ4DDataset.get_ann_info` (`TJ4D_dataset.py:203-208`), i.e. the exact training conversion `CameraInstance3DBoxes → LiDARInstance3DBoxes` with `inv(R0_rect @ Tr_velo_to_cam)`. Measured GT LiDAR dims (dx = length): Pedestrian (l,w,h) = (0.66, 0.63, 1.69); Cyclist (l,w,h) = (1.79, 0.76, 1.59); Car (l,w,h) = (4.52, 1.83, 1.63); Truck (l,w,h) = (10.02, 2.67, 3.71). Anchors carry dx = width with rotations {0°, 90°}; that is the same anchor set under the 90° relabelling, so GT and anchors go to the IoU calculator unswapped exactly as in training. No head output is involved, so the probe-4 head-output convention trap does not apply.
- **Identity-BDA (test-time) geometry.** `GlobalRotScaleTransFlipAll` is a no-op when `is_train=False` (`BEVAug3D.py:29-37`). Train-time BDA (rot ±22.5°, scale 0.95-1.05, trans ±1 m, dy-flip 50%) only perturbs the sample around this reference; §10 shows the rotation part cannot change the assigner IoU at all, and the scale/translation part is listed in §12 as a residual risk. The anchor grid is **not** augmented — BDA moves GT relative to a fixed grid.
- **`ObjectRangeFilter`** (`…9418d1.py:513`; body `transforms_3d.py:1070-1088`, strict `>`/`<` on the BEV center) deletes GT from the training sample but is absent from the eval pipeline (`…9418d1.py:533-541`), so such GT are scored and can never be learned (§6).
- **Unique frames.** All 5706 train `image_idx` are distinct; `seq_len=3` reuses a frame as current and as history, so counting each frame once is the right denominator. 5695 / 5706 frames contain ≥1 GT of the four classes.

## 2. Scale of the training GT

| class | all GT | easy (≤50 m) | **moderate (≤70 m)** | hard (all) | d>70 | 50-70 m shell |
|---|---|---|---|---|---|---|
| Pedestrian | 3257 | 2178 | **3244** | 3257 | 13 | 1066 |
| Cyclist | 5212 | 3886 | **5067** | 5212 | 145 | 1181 |
| Car | 11649 | 7151 | **10861** | 11649 | 788 | 3710 |
| Truck | 3963 | 2470 | **3617** | 3963 | 346 | 1147 |

Distance distribution (camera 3D range), `all GT / inside the moderate set`:

| class | <20 m | 20-40 m | >40 m |
|---|---|---|---|
| Pedestrian | 836 / 836 | 988 / 988 | 1433 / 1420 |
| Cyclist | 895 / 895 | 2064 / 2064 | 2253 / 2108 |
| Car | 1962 / 1962 | 3582 / 3582 | 6105 / 5317 |
| Truck | 355 / 355 | 1518 / 1518 | 2090 / 1744 |

## 3. Core table — positive-anchor coverage per class × difficulty

`cov_any` = ≥1 assigned positive anchor (max IoU ≥ `min_pos_iou`); `cov_hq` = max IoU ≥ `pos_iou_thr`; `anch/GT` = median assigned anchors per GT; `nearest` = median BEV distance from the GT center to its nearest assigned positive anchor; `single` = share of GT whose whole supervision is one anchor.

| class | difficulty | n GT | cov_any | cov_hq | max IoU (med) | anch/GT (med) | nearest (med) | single |
|---|---|---|---|---|---|---|---|---|
| Pedestrian | easy | 2178 | 99.72% | 98.67% | 0.588 | 4.0 | 0.13 m | 1.47% |
| Pedestrian | moderate | 3244 | 99.82% | 99.11% | 0.596 | 4.0 | 0.13 m | 0.99% |
| Pedestrian | hard | 3257 | 99.60% | 98.89% | 0.596 | 4.0 | 0.13 m | 0.98% |
| Cyclist | easy | 3886 | 100.00% | 100.00% | 0.691 | 7.0 | 0.13 m | 0.00% |
| Cyclist | moderate | 5067 | 100.00% | 99.96% | 0.687 | 7.0 | 0.13 m | 0.00% |
| Cyclist | hard | 5212 | 98.73% | 98.64% | 0.686 | 7.0 | 0.13 m | 0.12% |
| Car | easy | 7151 | 99.82% | 99.78% | 0.843 | 20.0 | 0.13 m | 0.04% |
| Car | moderate | 10861 | 99.88% | 99.83% | 0.833 | 20.0 | 0.13 m | 0.03% |
| Car | hard | 11649 | 96.66% | 96.34% | 0.831 | 20.0 | 0.13 m | 0.43% |
| Truck | easy | 2470 | 97.25% | 85.38% | 0.621 | 45.0 | 0.14 m | 0.65% |
| Truck | moderate | 3617 | 97.32% | 86.20% | 0.649 | 48.0 | 0.14 m | 0.44% |
| Truck | hard | 3963 | 94.10% | 82.16% | 0.649 | 46.0 | 0.14 m | 1.31% |

### 3.1 Moderate coverage by distance (the slices the main metric actually scores)

| class | bin | n GT | cov_any | cov_hq | max IoU (med) | anch/GT (med) | single |
|---|---|---|---|---|---|---|---|
| Pedestrian | <20 | 836 | 99.28% | 97.37% | 0.572 | 4.0 | 2.87% |
| Pedestrian | 20-40 | 988 | 100.00% | 99.29% | 0.594 | 4.0 | 0.81% |
| Pedestrian | >40 | 1420 | 100.00% | 100.00% | 0.609 | 4.0 | 0.00% |
| Pedestrian | 50-70 | 1066 | 100.00% | 100.00% | 0.610 | 4.0 | 0.00% |
| Cyclist | <20 | 895 | 100.00% | 100.00% | 0.701 | 7.0 | 0.00% |
| Cyclist | 20-40 | 2064 | 100.00% | 100.00% | 0.695 | 7.0 | 0.00% |
| Cyclist | >40 | 2108 | 100.00% | 99.91% | 0.674 | 8.0 | 0.00% |
| Cyclist | 50-70 | 1181 | 100.00% | 99.83% | 0.670 | 8.0 | 0.00% |
| Car | <20 | 1962 | 99.34% | 99.29% | 0.838 | 20.0 | 0.15% |
| Car | 20-40 | 3582 | 100.00% | 99.97% | 0.845 | 20.0 | 0.00% |
| Car | >40 | 5317 | 100.00% | 99.94% | 0.826 | 20.0 | 0.00% |
| Car | 50-70 | 3710 | 100.00% | 99.95% | 0.817 | 19.0 | 0.00% |
| Truck | <20 | 355 | 98.31% | 62.54% | 0.662 | 56.0 | 3.66% |
| Truck | 20-40 | 1518 | 97.10% | 89.20% | 0.612 | 36.0 | 0.20% |
| Truck | >40 | 1744 | 97.31% | 88.42% | 0.813 | 64.0 | 0.00% |
| Truck | 50-70 | 1147 | 97.47% | 87.97% | 0.845 | 65.0 | 0.00% |

## 4. Moderate GT with **no** positive anchor at all

| class | n moderate | uncovered | rate | max IoU med | max IoU p90 | max IoU max | med dist | outside anchor grid | in grid, low IoU | radar=0 |
|---|---|---|---|---|---|---|---|---|---|---|
| Pedestrian | 3244 | 6 | 0.18% | 0.000 | 0.000 | 0.000 | 4.5 m | 6 | 0 | 6 |
| Cyclist | 5067 | 0 | 0.00% | n/a | n/a | n/a | - | n/a | n/a | n/a |
| Car | 10861 | 13 | 0.12% | 0.018 | 0.249 | 0.295 | 6.1 m | 13 | 0 | 13 |
| Truck | 3617 | 97 | 2.68% | 0.205 | 0.301 | 0.348 | 39.0 m | 6 | 91 | 6 |

Where those uncovered GT sit (distance bin, only classes with any):

| class | <20 m | 20-40 m | >40 m |
|---|---|---|---|
| Pedestrian | 6 | 0 | 0 |
| Cyclist | 0 | 0 | 0 |
| Car | 13 | 0 | 0 |
| Truck | 6 | 44 | 47 |

Reading: every uncovered Pedestrian/Car GT is a **sub-20 m object whose center is outside the anchor grid**, with max anchor IoU **exactly 0** (no anchor is even within reach — i.e. behind/beside the ego, x < 0), and it is also deleted by `ObjectRangeFilter`. The absolute counts are what matter: 6 Ped + 13 Car over 5,706 frames. Truck is different: 91 / 97 are **inside** the grid and fail purely on IoU (median max IoU 0.205 against a 0.35 threshold) — an anchor-geometry problem, not a grid problem.

## 5. Why high-quality coverage is short: size mismatch vs yaw/grid

`size-blocked` = share of moderate GT whose IoU against an anchor with the class dims placed at the GT center **and rotated to the equivalent yaw** is already < `pos_iou_thr` — no grid position or yaw can fix that, only a different anchor size. `yaw/grid-blocked` = ideal IoU ≥ threshold but the actual two-yaw grid cannot reach it. `covered_when_ideal≥pos` is the consistency check.

| class | n mod | size-blocked | yaw/grid-blocked | ideal IoU med | covered when ideal≥pos | low-quality-only n (%) |
|---|---|---|---|---|---|---|
| Pedestrian | 3244 | **0.59%** | 0.31% | 0.704 | 99.69% | 23 (0.71%) |
| Cyclist | 5067 | **0.04%** | 0.00% | 0.819 | 100.00% | 2 (0.04%) |
| Car | 10861 | **0.03%** | 0.14% | 0.905 | 99.86% | 5 (0.05%) |
| Truck | 3617 | **13.49%** | 0.30% | 0.662 | 99.65% | 402 (11.11%) |

The `low-quality-only` group (assigned, but never at ≥ `pos_iou_thr`) is the interesting residue:

| class | n | med max IoU | GT l × w (med) | anchor l × w | nearest pos anchor (med) | nearest pos >3 m | anchors within 3 m (med) |
|---|---|---|---|---|---|---|---|
| Pedestrian | 23 | 0.319 | 0.35 × 0.42 | 0.80 × 0.60 | 0.16 m | 0.0% | 1 |
| Cyclist | 2 | 0.327 | 2.69 × 1.57 | 1.77 × 0.78 | 0.14 m | 0.0% | 7 |
| Car | 5 | 0.469 | 2.60 × 1.61 | 4.56 × 1.84 | 0.18 m | 0.0% | 6 |
| Truck | 402 | 0.459 | 19.06 × 3.25 | 10.76 × 2.66 | 0.23 m | 8.7% | 13 |

Truck GT length distribution (moderate set, n=3617), split by whether the GT is high-quality covered — the length axis is where the anchor misses:

| length bin (m) | 0-5 | 5-7 | 7-9 | 9-11 | 11-13 | 13-15 | 15-17 | 17-19 | 19-21 | 21-25 | 25-40 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| all Truck GT | 59 | 686 | 715 | 1140 | 182 | 185 | 70 | 211 | 302 | 48 | 19 |
| of which cov_hq | 0 | 662 | 715 | 1136 | 182 | 185 | 69 | 112 | 57 | 0 | 0 |

- Truck length percentiles (moderate): 5/50/95 = 6.67/10.02/19.30 m; 22.8% of moderate Trucks are longer than 14 m.
- Among the **non-hq** Trucks, 82.6% are > 14 m; among Trucks > 14 m, 50.1% are non-hq.
- The single Truck anchor is **2.66 × 10.76 m**: it sits between the small-truck mode (~7 m) and the trailer mode (~19 m), so the trailer mode can only reach the low-quality branch. This is the one place where the training target geometry is systematically wrong for a whole metric class — and Truck is the weakest class in the current runs (AP ≈ 35).

## 6. Structural drop by the training pipeline

| class | n moderate | dropped by `ObjectRangeFilter` | rate | also outside the anchor grid |
|---|---|---|---|---|
| Pedestrian | 3244 | 6 | 0.18% | 6 |
| Cyclist | 5067 | 0 | 0.00% | 0 |
| Car | 10861 | 34 | 0.31% | 34 |
| Truck | 3617 | 51 | 1.41% | 51 |

Small but real: these GT are scored by the metric and structurally untrainable (0.0-1.4% per class). Note the anchor grid is slightly **larger** than the filter box (x to 70.4 m vs 69.12 m, y to ±40 m vs ±39.68 m), so the filter, not the grid, is the binding constraint for part of this drop (Car 34 filtered vs 13 outside the grid).

## 7. Radar support stratification (moderate set)

`num_points_in_gt` = returns of the TJ4D 4D-radar cloud inside the GT box (the `velodyne` files are the 8-feature radar cloud, `radar2depth.py:29`; the count is computed by the converter after its image-projection filter).

| class | n mod | share radar=0 | cov_any radar=0 | cov_any radar≥1 | cov_hq radar=0 | cov_hq radar≥1 | med radar pts (covered) | med radar pts (uncovered) |
|---|---|---|---|---|---|---|---|---|
| Pedestrian | 3244 | 58.4% | 99.68% | 100.00% | 98.79% | 99.56% | 0 | 0 |
| Cyclist | 5067 | 38.7% | 100.00% | 100.00% | 100.00% | 99.94% | 2 | n/a |
| Car | 10861 | 23.5% | 99.49% | 100.00% | 99.33% | 99.99% | 4 | 0 |
| Truck | 3617 | 7.6% | 97.83% | 97.28% | 87.68% | 86.08% | 17 | 98 |

Training-side coverage is **not** radar-gated: radar=0 GT are covered at the same rate as radar≥1 GT (differences ≤ 0.5 pt except Truck, where the difference is noise-sized and in the opposite direction to probe 5). Probe 5's radar absence therefore acts on the *feature/score* side, not on target assignment.

## 8. Positive / negative overview per frame

| class | frames with GT | mean GT/frame | mean positives/frame | median | p90 | share of the 107,136 anchors positive | frames with GT but 0 positive |
|---|---|---|---|---|---|---|---|
| Pedestrian | 1188 | 2.74 | 12.6 | 12.0 | 24.0 | 0.0024% | 10 |
| Cyclist | 2790 | 1.87 | 13.4 | 10.0 | 24.0 | 0.0061% | 0 |
| Car | 3637 | 3.20 | 59.8 | 41.0 | 121.4 | 0.0356% | 28 |
| Truck | 2432 | 1.63 | 71.8 | 69.0 | 118.0 | 0.0286% | 102 |

Note the inversion for Truck: it has the **most** positive anchors per GT (median 48) and still the worst coverage. The 10.76 m anchor, when it fits, fits at many grid positions; when it does not fit, nothing fits. Anchor count per GT is therefore not a proxy for supervision quality here.

## 9. Sensitivity: the assigner IoU proxy vs true rotated BEV IoU

The head assigns with `nearest_bev` (axis-aligned footprint, §1.3). Repeating the same GT-anchor comparison with **true rotated BEV IoU** (`mmcv.box_iou_rotated`, spatial prefilter is exact via the circumradius bound) shows how much the proxy inflates coverage. Same frames, same GT, same anchor set, same identity frame — only the IoU definition changes. This is a labelled sensitivity, **not** the training 口径.

| class | cov_any (AABB, used) | cov_any (rotated) | cov_hq (AABB, used) | cov_hq (rotated) | rotated IoU med | rotated p10 |
|---|---|---|---|---|---|---|
| Pedestrian | 99.82% | 99.82% | 99.11% | 99.08% | 0.592 | 0.471 |
| Cyclist | 100.00% | 100.00% | 99.96% | 99.68% | 0.651 | 0.504 |
| Car | 99.88% | 99.87% | 99.83% | 95.09% | 0.809 | 0.620 |
| Truck | 97.32% | 95.99% | 86.20% | 83.22% | 0.630 | 0.457 |

The proxy is loose mostly on the **hq** side (Car −4.7 pt, Truck −3.0 pt) and nearly exact on `cov_any`. Conclusion: no class hides a large "never assigned" hole behind the proxy; the proxy mainly overstates how *well* an object is anchored.

## 10. Yaw: why the assigner is (almost) insensitive to it

| class | n mod | median residual to nearest 90° | p90 | >20° | >30° | >40° |
|---|---|---|---|---|---|---|
| Pedestrian | 3244 | 4.3° | 16.6° | 7.3% | 4.3% | 1.3% |
| Cyclist | 5067 | 4.9° | 29.7° | 15.6% | 9.9% | 3.5% |
| Car | 10861 | 3.0° | 20.6° | 10.4% | 5.8% | 2.0% |
| Truck | 3617 | 2.3° | 5.6° | 3.3% | 1.3% | 0.4% |

max anchor IoU vs GT yaw (class anchor dims at the GT center, class median GT dims, max over the two anchor yaws):

| class | 0° | 15° | 30° | 40° | 44° | 46° | 50° | 60° | 75° | 90° |
|---|---|---|---|---|---|---|---|---|---|---|
| Pedestrian | 0.790 | 0.790 | 0.790 | 0.790 | 0.790 | 0.790 | 0.790 | 0.790 | 0.790 | 0.790 |
| Cyclist | 0.958 | 0.958 | 0.958 | 0.958 | 0.958 | 0.958 | 0.958 | 0.958 | 0.958 | 0.958 |
| Car | 0.987 | 0.987 | 0.987 | 0.987 | 0.987 | 0.987 | 0.987 | 0.987 | 0.987 | 0.987 |
| Truck | 0.927 | 0.927 | 0.927 | 0.927 | 0.927 | 0.927 | 0.927 | 0.927 | 0.927 | 0.927 |

The sweep is **exactly constant in yaw** (0.790 / 0.958 / 0.987 / 0.927 for Ped/Cyc/Car/Truck): `nearest_bev` only swaps (w,l) on one side of 45° and otherwise drops the angle, so once the max over the two anchor yaws is taken the training assignment metric contains **no yaw information at all**. Two consequences:

- The reported coverage cannot be attributed to yaw geometry, and GT yaw is not a training-side coverage factor for these classes (residual >30°: Ped 4.3%, Cyc 9.9%, Car 5.8%, Truck 1.3%).
- The proxy is consequently **optimistic for diagonal objects**: a real rotated IoU (and the eval) sees the footprint inflation that `nearest_bev` ignores. This is consistent with the Car hq loss in §9 (−4.7 pt; 5.8% of moderate Car GT have a yaw residual >30°) and with part of the Truck loss.

## 11. Consistency check on the val split

| class | train n | train cov_any | train cov_hq | val n | val cov_any | val cov_hq |
|---|---|---|---|---|---|---|
| Pedestrian | 3244 | 99.82% | 99.11% | 997 | 100.00% | 99.90% |
| Cyclist | 5067 | 100.00% | 99.96% | 2143 | 99.91% | 99.91% |
| Car | 10861 | 99.88% | 99.83% | 4180 | 100.00% | 100.00% |
| Truck | 3617 | 97.32% | 86.20% | 1203 | 98.59% | 87.28% |

Val: 2040 frames (2020 with GT), 8917 GT. The Truck hq deficit reproduces on val (same sign, same size), so it is a property of the data + anchor design, not of the train split.

## 12. Conclusion, and what this does **not** show

**1. The probe-5 "score-layer death" is not a training-target hole for Pedestrian / Cyclist / Car.** cov_any is 99.82% / 100.00% / 99.88% and cov_hq 99.11% / 99.96% / 99.83% over the whole moderate set, essentially flat across the <20/20-40/>40 m bins (the only dip is Pedestrian <20 m at 99.28%, which is exactly the 6 out-of-grid GT), and the val split reproduces it. Objects of these three classes are, almost without exception, taught by an anchor whose IoU clears the assignment threshold. Whatever suppresses their class score at inference happens *after* assignment (feature separability / radar support / negative dominance), not because the object was never a positive.

**2. Truck is the real training-side defect, and it is a size defect.** cov_any 97.32%, cov_hq **86.20%** (lowest by 13 pt), and 97 moderate Truck GT get no positive at all — of which 91 are *inside* the anchor grid, failing purely on IoU. The decomposition is one-sided: size-blocked 13.49% vs yaw/grid-blocked 0.30%. The low-quality-only group (n=402) has median GT length 19.1 m against the 10.76 m anchor, and 82.6% of non-hq Trucks are longer than 14 m: the single Truck anchor sits between the ~7 m small-truck mode and the ~19 m trailer mode.

**3. Actionable consequence.** The cheapest mechanism-level fix for the weakest metric class is anchor geometry, not more capacity: add a long-trailer Truck size (or per-size scales) so the 19 m mode is covered at ≥0.5, and check the effect on Truck cov_hq before any AP run. Expected ceiling: up to +13.8 pt of Truck moderate GT moving from low-quality-only to high-quality supervision, and +2.7 pt from zero- to positive-supervision. This is a *target-side* claim only; the AP effect has to be measured.

**4. Two smaller structural leaks** worth knowing but not worth a module: 6 Ped + 13 Car moderate GT lie outside the anchor grid (x < 0, beside/behind the ego, <20 m) and are also deleted by `ObjectRangeFilter` — permanently unlearnable while still scored; and the `ObjectRangeFilter` drop rate for Truck is 1.41%.

**5. Coverage is not radar-gated.** radar=0 GT are covered at essentially the same rate as radar≥1 GT for every class, so probe 5's "radar missing ⇒ missed" path runs through features/scores, not through target assignment.

**6. The 口径 mismatch is quantified, not hidden.** Assignment uses an axis-aligned footprint IoU that carries no yaw information at all, while the metric uses a true rotated BEV IoU × height overlap. Under the true rotated geometry the same comparison gives cov_any 99.8-100% (Ped/Cyc/Car) and cov_hq 99.1 / 99.7 / 95.1% (Car drops 4.7 pt, Truck 3.0 pt). The qualitative conclusion is unchanged.

### Unresolved risks / evidence boundaries

- **Identity-BDA reference.** Train-time BDA moves GT relative to the fixed anchor grid (rot ±22.5°, scale ±5%, ±1 m translation, dy-flip 50%), so per-sample coverage fluctuates around these numbers. §10 shows the yaw part is irrelevant by construction (the assigner proxy is yaw-invariant); scale/translation shift IoU by O(5%) and could move borderline GT across the threshold. A per-iteration replay of the real 3-frame sequences was not run (cost), so the numbers are the distributional reference, not a per-step trace.
- **Anchor IoU ≠ eval IoU.** The primary numbers are correct *for the training rule* but they are not a statement about metric IoU; §9 gives the rotated sensitivity (mmcv rotated BEV IoU, not the eval numba kernel, and without the height-overlap factor).
- **z is ignored by the assigner** (`nearest_bev` drops z) and each class has one fixed anchor z. A true 3D IoU against anchors is dominated by that fixed-z offset and was therefore excluded — it would measure anchor z choice, not whether the object is taught.
- **History frames.** `seq_len=3` also runs the loss on history frames; they use the same assigner and grid, and they are the same unique frames, so the per-frame coverage argument carries over, but loss weighting between current and history frames was not audited here.
- **Radar count caveat.** `num_points_in_gt` is computed after the converter's image-projection filter, so it is "radar points in box that project into the image", not the raw in-box count; it also uses the same GT geometry as the annotation, not the post-BDA geometry.
- **Coverage is necessary, not sufficient.** A covered GT can still lose the score competition; this probe cannot separate "assigned but not learned" from "learned but out-voted" — that is precisely the probe-5 output-side question, and the two probes must be read together.
- **Truck fix not validated.** The long-trailer anchor recommendation is derived from target geometry only. Re-running the assigner with a denser Truck size set would give the exact new cov_hq (cheap, same harness), but the AP effect requires GPUs and a training run, which this probe does not touch.

