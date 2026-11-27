# Static-FP AP bound -- report (CPU-only, read-only measurement)

Protocol: `PROTOCOL.md` in this directory (pre-registered before any AP was computed). Script: `tools/probe_static_fp_ap_bound_20261123.py`. All numbers: `result.json`.
Run 2026-11-24 01:57:49 UTC+8 -> 2026-11-24 02:06:13 UTC+8 (UTC+8), wall 504 s.

## 1. Gate (applied mechanically)

- GO: V1 Overall delta >= +1.0, OR the best single V3/V4 variant has Overall delta >= +0.3 with no class AP dropping more than 0.5.
- NO-GO: V1 Overall delta < +0.5.
- IN-BETWEEN: anything else.

| label set | V1 Overall delta | best V3/V4 variant | Overall delta | worst class delta | no class < -0.5 | branch |
|---|---|---|---|---|---|---|
| geo (PRIMARY) | +1.430 | `V4_rule_downweight_f0.5[Cyclist]` | +0.015 | +0.000 | yes | **GO** |
| aut | +1.527 | `V4_rule_downweight_f0.5[Cyclist]` | -0.037 | -0.149 | yes | **GO** |
| geo_red | +1.376 | `V4_rule_downweight_f0.5[Cyclist]` | +0.064 | +0.000 | yes | **GO** |

- `geo`, literal reading "single-class-gated variant only": best `V4_rule_downweight_f0.5[Cyclist]` +0.015 (worst class +0.000) -> branch GO.
- `aut`, literal reading "single-class-gated variant only": best `V4_rule_downweight_f0.5[Cyclist]` -0.037 (worst class -0.149) -> branch GO.
- `geo_red`, literal reading "single-class-gated variant only": best `V4_rule_downweight_f0.5[Cyclist]` +0.064 (worst class +0.000) -> branch GO.

## 2. Result tables (3D moderate AP; first row = V0 absolute, other rows = delta vs V0)

### Label set `geo` (PRIMARY)

| variant | Pedestrian | Cyclist | Car | Truck | Overall |
|---|---|---|---|---|---|
| **V0 (absolute)** | 30.85 | 59.39 | 59.10 | 32.42 | **45.44** |
| V1_oracle_remove | +1.25 | +0.65 | +2.50 | +1.33 | **+1.43** |
| V2_oracle_remove_radar0 | +6.13 | +2.42 | +3.78 | +1.62 | **+3.49** |
| V3_rule_remove[all] | -1.55 | -0.06 | -19.56 | -13.64 | **-8.70** |
| V3_rule_remove[Pedestrian] | -1.55 | +0.00 | +0.00 | +0.00 | **-0.39** |
| V3_rule_remove[Cyclist] | +0.00 | -0.06 | +0.00 | +0.00 | **-0.01** |
| V3_rule_remove[Car] | +0.00 | +0.00 | -19.56 | +0.00 | **-4.89** |
| V3_rule_remove[Truck] | +0.00 | +0.00 | +0.00 | -13.64 | **-3.41** |
| V4_rule_downweight_f0.5[all] | -0.97 | +0.06 | -2.96 | -4.78 | **-2.16** |
| V4_rule_downweight_f0.5[Pedestrian] | -0.97 | +0.00 | +0.00 | +0.00 | **-0.24** |
| V4_rule_downweight_f0.5[Cyclist] | +0.00 | +0.06 | +0.00 | +0.00 | **+0.01** |
| V4_rule_downweight_f0.5[Car] | +0.00 | +0.00 | -2.96 | +0.00 | **-0.74** |
| V4_rule_downweight_f0.5[Truck] | +0.00 | +0.00 | +0.00 | -4.78 | **-1.20** |
| V4_rule_downweight_f0.1[all] | -1.49 | -0.05 | -12.55 | -8.99 | **-5.77** |
| V4_rule_downweight_f0.1[Pedestrian] | -1.49 | +0.00 | +0.00 | +0.00 | **-0.37** |
| V4_rule_downweight_f0.1[Cyclist] | +0.00 | -0.05 | +0.00 | +0.00 | **-0.01** |
| V4_rule_downweight_f0.1[Car] | +0.00 | +0.00 | -12.55 | +0.00 | **-3.14** |
| V4_rule_downweight_f0.1[Truck] | +0.00 | +0.00 | +0.00 | -8.99 | **-2.25** |

### Label set `aut` (sensitivity)

| variant | Pedestrian | Cyclist | Car | Truck | Overall |
|---|---|---|---|---|---|
| **V0 (absolute)** | 30.85 | 59.39 | 59.10 | 32.42 | **45.44** |
| V1_oracle_remove | +1.29 | +0.66 | +2.40 | +1.75 | **+1.53** |
| V2_oracle_remove_radar0 | +6.11 | +2.42 | +4.53 | +2.31 | **+3.84** |
| V3_rule_remove[all] | -1.56 | -0.61 | -19.90 | -14.62 | **-9.17** |
| V3_rule_remove[Pedestrian] | -1.56 | +0.00 | +0.00 | +0.00 | **-0.39** |
| V3_rule_remove[Cyclist] | +0.00 | -0.61 | +0.00 | +0.00 | **-0.15** |
| V3_rule_remove[Car] | +0.00 | +0.00 | -19.90 | +0.00 | **-4.97** |
| V3_rule_remove[Truck] | +0.00 | +0.00 | +0.00 | -14.62 | **-3.66** |
| V4_rule_downweight_f0.5[all] | -0.95 | -0.15 | -3.05 | -4.83 | **-2.25** |
| V4_rule_downweight_f0.5[Pedestrian] | -0.95 | +0.00 | +0.00 | +0.00 | **-0.24** |
| V4_rule_downweight_f0.5[Cyclist] | +0.00 | -0.15 | +0.00 | +0.00 | **-0.04** |
| V4_rule_downweight_f0.5[Car] | +0.00 | +0.00 | -3.05 | +0.00 | **-0.76** |
| V4_rule_downweight_f0.5[Truck] | +0.00 | +0.00 | +0.00 | -4.83 | **-1.21** |
| V4_rule_downweight_f0.1[all] | -1.51 | -0.57 | -12.80 | -9.41 | **-6.07** |
| V4_rule_downweight_f0.1[Pedestrian] | -1.51 | +0.00 | +0.00 | +0.00 | **-0.38** |
| V4_rule_downweight_f0.1[Cyclist] | +0.00 | -0.57 | +0.00 | +0.00 | **-0.14** |
| V4_rule_downweight_f0.1[Car] | +0.00 | +0.00 | -12.80 | +0.00 | **-3.20** |
| V4_rule_downweight_f0.1[Truck] | +0.00 | +0.00 | +0.00 | -9.41 | **-2.35** |

### Label set `geo_red` (sensitivity)

| variant | Pedestrian | Cyclist | Car | Truck | Overall |
|---|---|---|---|---|---|
| **V0 (absolute)** | 30.85 | 59.39 | 59.10 | 32.42 | **45.44** |
| V1_oracle_remove | +1.22 | +0.64 | +2.41 | +1.23 | **+1.38** |
| V2_oracle_remove_radar0 | +6.16 | +2.45 | +3.90 | +1.68 | **+3.55** |
| V3_rule_remove[all] | -1.56 | -0.02 | -19.40 | -13.68 | **-8.66** |
| V3_rule_remove[Pedestrian] | -1.56 | +0.00 | +0.00 | +0.00 | **-0.39** |
| V3_rule_remove[Cyclist] | +0.00 | -0.02 | +0.00 | +0.00 | **-0.00** |
| V3_rule_remove[Car] | +0.00 | +0.00 | -19.40 | +0.00 | **-4.85** |
| V3_rule_remove[Truck] | +0.00 | +0.00 | +0.00 | -13.68 | **-3.42** |
| V4_rule_downweight_f0.5[all] | -0.98 | +0.25 | -3.00 | -4.87 | **-2.15** |
| V4_rule_downweight_f0.5[Pedestrian] | -0.98 | +0.00 | +0.00 | +0.00 | **-0.25** |
| V4_rule_downweight_f0.5[Cyclist] | +0.00 | +0.25 | +0.00 | +0.00 | **+0.06** |
| V4_rule_downweight_f0.5[Car] | +0.00 | +0.00 | -3.00 | +0.00 | **-0.75** |
| V4_rule_downweight_f0.5[Truck] | +0.00 | +0.00 | +0.00 | -4.87 | **-1.22** |
| V4_rule_downweight_f0.1[all] | -1.51 | -0.01 | -12.56 | -9.29 | **-5.84** |
| V4_rule_downweight_f0.1[Pedestrian] | -1.51 | +0.00 | +0.00 | +0.00 | **-0.38** |
| V4_rule_downweight_f0.1[Cyclist] | +0.00 | -0.01 | +0.00 | +0.00 | **-0.00** |
| V4_rule_downweight_f0.1[Car] | +0.00 | +0.00 | -12.56 | +0.00 | **-3.14** |
| V4_rule_downweight_f0.1[Truck] | +0.00 | +0.00 | +0.00 | -9.29 | **-2.32** |

AP scale note: `eval.py::get_mAP` sums the 41-point precision envelope and divides by 40, so every AP here is 41/40 x the conventional 41-point mean (deltas scale the same way). This is the project's own convention and was left untouched.

Detections hit per class by the inference-time rule (static-major), label set `geo`:

| variant | Pedestrian | Cyclist | Car | Truck | total |
|---|---|---|---|---|---|
| V1_oracle_remove | 11895 | 13492 | 4817 | 3971 | 34175 |
| V2_oracle_remove_radar0 | 44545 | 56039 | 9408 | 6849 | 116841 |
| V3_rule_remove[all] | 11974 | 13574 | 5103 | 4029 | 34680 |
| V4_rule_downweight_f0.5[all] | 11974 | 13574 | 5103 | 4029 | 34680 |
| V4_rule_downweight_f0.1[all] | 11974 | 13574 | 5103 | 4029 | 34680 |

Absolute values of every cell: `result.json` -> `variants`.

## 3. TP casualties (true positives that are static-major)

| label set | class | evaluator TP | hit by rule | share | radar-empty TP | loose TP (moderate GT) | hit | share |
|---|---|---|---|---|---|---|---|---|
| geo | Pedestrian | 139 | 32 | 23.0% | 16 | 397 | 79 | 19.9% |
| geo | Cyclist | 408 | 15 | 3.7% | 53 | 2639 | 82 | 3.1% |
| geo | Car | 683 | 247 | 36.2% | 53 | 815 | 286 | 35.1% |
| geo | Truck | 121 | 50 | 41.3% | 1 | 133 | 53 | 39.9% |
| aut | Pedestrian | 139 | 31 | 22.3% | 16 | 397 | 80 | 20.2% |
| aut | Cyclist | 408 | 23 | 5.6% | 89 | 2639 | 106 | 4.0% |
| aut | Car | 683 | 252 | 36.9% | 81 | 815 | 294 | 36.1% |
| aut | Truck | 121 | 56 | 46.3% | 5 | 133 | 59 | 44.4% |
| geo_red | Pedestrian | 139 | 32 | 23.0% | 16 | 397 | 79 | 19.9% |
| geo_red | Cyclist | 408 | 14 | 3.4% | 56 | 2639 | 80 | 3.0% |
| geo_red | Car | 683 | 245 | 35.9% | 57 | 815 | 283 | 34.7% |
| geo_red | Truck | 121 | 50 | 41.3% | 2 | 133 | 53 | 39.9% |

## 4. Step A: baseline validity

- V0 (480 frames): Pedestrian 30.85, Cyclist 59.39, Car 59.10, Truck 32.42, Overall 45.44; no class at 0: True.
- Plausibility reference only (NOT a validation): the checkpoint named by the dump meta (`/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth`) has a recorded training-time val at epoch 16 of Pedestrian 29.10, Cyclist 60.70, Car 61.68, Truck 34.51, Overall 46.50 -- recorded training-time val of that work_dir on all 2040 frames with the official CUDA kernel; different frame set, so plausibility reference only, NOT a validation of V0.
- The project evaluator could NOT be driven as-is on this CPU-only process. Working-tree `eval.py`: `rotate_iou_cpu` returns IoU 0.0 for two identical boxes (1.0 expected); `d3_box_overlap` on CPU: AssertionError: local attention needs cuda!.
- Second defect, quantified: with only the vertex order repaired, the working-tree kernel still treats the KITTI width (column 3) as the along-heading extent, whereas the official kernel (`rotate_iou.py::_center_to_corner_format`, fed `[x, z, l, w, ry]` by `d3_box_overlap`) uses the length (column 2). V0 under that convention: Pedestrian 30.33, Cyclist 54.13, Car 36.71, Truck 10.42, Overall 32.90 (vs 45.44 with the official convention). Not used anywhere else.
- Substitute: the same `eval.py` logic run unmodified in-process (`kitti_eval` called with the dataset's default eval_types -> `eval_class` -> `clean_data` / `compute_statistics_jit` / `get_thresholds` / `fused_compute_statistics`); only the rotated-rectangle intersection area is replaced, by eval.py's own kernel fed in the official convention (length along heading) with vertices in counter-clockwise order. No repository file modified.
- Validated: substitute kernel vs shapely/GEOS (shapely 1.8.5 / GEOS) on all 624280 (detection, GT) pairs of V0: max |diff| 1.91e-06 m^2, mean 3.89e-09 m^2, 0 pairs differ by > 0.01 m^2.
- Validated: detection export goes through the dataset class's own `bbox2result_kitti` / `convert_valid_bboxes` on a stub self (2386375 values compared bit-exact with a verbatim copy; 143643 rows in, 140375 visible, 3268 dropped by the image-FOV + range filter).
- Validated: every GT box of the dump is a box of the info pkl after the dataset's own camera->LiDAR conversion (max abs diff 0.0e+00); the evaluator uses the full info-pkl GT (2100 GT of the 4 classes, of which 46 are not in the dump because the data pipeline dropped them; dump 2054); Overall == official `Overall_3D_moderate` == mean of the 4 class values; single-class gating == all-class gating per class (max abs diff 0.0e+00); the matching re-implementation used for TP casualties reproduces the evaluator TP/FP/FN counts on every frame (moderate: Pedestrian tp/fp/fn 139/49512/97; Cyclist tp/fp/fn 408/65877/97; Car tp/fp/fn 683/13750/303; Truck tp/fp/fn 121/9879/162).
- NOT validated: equality with the official CUDA rotated-IoU kernel (mmdet3d.ops boxes_overlap_bev): cannot run in a CPU-only process.
- NOT validated: equality with any recorded official AP: no official per-frame predictions exist for these 480 frames.
- NOT validated: the 2D / BEV / AOS metrics of the evaluator: not used.

## 5. Step B: labels, autopsy reproduction, footprint check

- Frames without an ego-motion entry (v_res undefined; per the autopsy convention no detection there is labelled static-major): 50 of 480 (15000 detection rows).
- Vectorised `aut` labels equal the verbatim autopsy expressions on 15965 evaluable rows (score >= 0.05).

Static labels over all evaluator-visible detections:

| label set | class | detections | evaluable | radar-empty | static-major | static-major / evaluable | score >= 0.3: n | static-major |
|---|---|---|---|---|---|---|---|---|
| geo | Pedestrian | 49651 | 16945 | 32706 | 11974 | 70.7% | 209 | 47 |
| geo | Cyclist | 66285 | 23278 | 43007 | 13574 | 58.3% | 588 | 41 |
| geo | Car | 14434 | 9776 | 4658 | 5103 | 52.2% | 845 | 283 |
| geo | Truck | 10005 | 7123 | 2882 | 4029 | 56.6% | 223 | 80 |
| aut | Pedestrian | 49651 | 16967 | 32684 | 12016 | 70.8% | 209 | 49 |
| aut | Cyclist | 66285 | 23361 | 42924 | 13693 | 58.6% | 588 | 45 |
| aut | Car | 14434 | 9498 | 4936 | 5160 | 54.3% | 845 | 286 |
| aut | Truck | 10005 | 7053 | 2952 | 4048 | 57.4% | 223 | 92 |
| geo_red | Pedestrian | 49651 | 16621 | 33030 | 11776 | 70.9% | 209 | 45 |
| geo_red | Cyclist | 66285 | 22756 | 43529 | 13228 | 58.1% | 588 | 40 |
| geo_red | Car | 14434 | 9319 | 5115 | 4830 | 51.8% | 845 | 279 |
| geo_red | Truck | 10005 | 6804 | 3201 | 3836 | 56.4% | 223 | 79 |


| score thr | footprint | FP | radar-empty | evaluable | static-major | static-major / all FP | static-major / evaluable | Car smaj/eval | Truck smaj/eval | reproduces archive |
|---|---|---|---|---|---|---|---|---|---|---|
| 0.05 | autopsy (verbatim) | 30610 | 17970 | 12640 | 8042 | 26.3% | 63.6% | 766/1479 | 417/652 | **NO** |
| 0.05 | evaluator footprint | 30610 | 17917 | 12693 | 7973 | 26.0% | 62.8% | 727/1596 | 401/694 | - |
| 0.10 | autopsy (verbatim) | 7045 | 3223 | 3822 | 2226 | 31.6% | 58.2% | 262/598 | 200/315 | **NO** |
| 0.10 | evaluator footprint | 7045 | 3140 | 3905 | 2240 | 31.8% | 57.4% | 257/656 | 194/333 | - |
| 0.20 | autopsy (verbatim) | 1379 | 419 | 960 | 434 | 31.5% | 45.2% | 82/233 | 88/162 | **NO** |
| 0.20 | evaluator footprint | 1379 | 402 | 977 | 409 | 29.7% | 41.9% | 78/253 | 82/168 | - |
| 0.30 | autopsy (verbatim) | 573 | 135 | 438 | 162 | 28.3% | 37.0% | 47/145 | 42/98 | **NO** |
| 0.30 | evaluator footprint | 573 | 114 | 459 | 154 | 26.9% | 33.6% | 46/156 | 39/101 | - |

Footprint check (detections with score >= 0.3; BEV IoU with the best same-class GT box):

| class | n | box-class footprint: IoU>0.1 / >0.25 / >0.5 | autopsy footprint: IoU>0.1 / >0.25 / >0.5 |
|---|---|---|---|
| Pedestrian | 197 | 0.680 / 0.518 / 0.066 | 0.675 / 0.508 / 0.066 |
| Cyclist | 497 | 0.853 / 0.789 / 0.439 | 0.897 / 0.747 / 0.068 |
| Car | 841 | 0.832 / 0.787 / 0.610 | 0.855 / 0.492 / 0.007 |
| Truck | 197 | 0.695 / 0.594 / 0.310 | 0.569 / 0.000 / 0.000 |

## 6. Input facts

- Dump: `/data/lurui/source/r4det_laca_sgcb_20261105/diagnostics_20261108/probe5_death_chain/probe5_dump.npz` (file time 2026-11-10 18:50:19 UTC+8).
- Checkpoint named by the dump meta: `/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth`; config `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py`.
- 480 frames, 143643 detection rows, all scores > 0 (min 1.33e-05, max 0.984); test cfg {"nms_pre": 1000, "max_num": 300, "nms_post": 300, "score_thr": 0.0, "nms_thr": 0.5, "use_rotate_nms": true}.
- Detection box sizes, median slot 3 x slot 4 of the LiDAR box tensor, all rows vs score >= 0.3 (slot 3 is the extent along yaw for the box class the evaluator uses): Pedestrian 0.68x0.68 / 0.80x0.76; Cyclist 0.76x1.81 / 0.76x1.77; Car 1.66x4.16 / 1.80x4.49; Truck 0.86x2.00 / 2.62x12.06.

## 7. Caveats that travel with every number

1. One fixed checkpoint, 480 frames. Absolute AP is not comparable to full-val numbers; only deltas within a column are meaningful.
2. The 480-frame subsample over-represents far (> 40 m) objects.
3. V1 / V2 use GT: upper bounds only, never deployable rules.
4. The checkpoint is whatever the dump meta names (`/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth`); the weights were not re-run and their provenance was not verified beyond the meta file.
5. 50 of the 480 frames have no ego-motion entry; there v_res is undefined and no detection is labelled static-major.

This section is generated by the script. Hand-written post-run notes (if any) follow below.

## Post-run notes (hand-written by the main thread, 2026-11-24 02:10 UTC+8)

1. **Defect found in acceptance and fixed.** In the first execution of this script, `derive_annos` applied
   the removal mask and the score factor together, so every V4 (downweight) row was in fact "remove, then
   uniformly scale the survivors", i.e. identical to V3. The first run's outputs are kept as
   `report_RUN1_SUPERSEDED_v4_equals_v3_bug.md` / `result_RUN1_SUPERSEDED_v4_equals_v3_bug.json` and must
   not be cited. `derive_annos` was changed so that removal and downweighting are exclusive (factor set ->
   no row is removed, only the hit rows' scores are multiplied), checked on synthetic arrays, and the script
   was re-run in full (505 s). After the re-run, V0 / V1 / V2 / V3 are identical to run 1 to the last digit,
   and V4 now differs from V3 and is monotone in f (0.5 milder than 0.1, both milder than removal). V0-V3
   and the TP-casualty tables never passed through the defective code. The tables in this report are the
   corrected run.
2. **"reproduces archive = NO" (section 5) is explained and is not a labelling discrepancy.** This probe
   counts only evaluator-visible detections (3268 rows are dropped by the dataset's own FOV/range export
   filter); the archived autopsy counted all rows. Re-running the archived autopsy script itself from a
   scratch directory reproduces its archived JSON exactly (34642 detections / 33622 FP / 8622 static-major,
   every per-class value equal).
3. **Checkpoint identity, verified by the main thread from `probe5_dump_meta.json`:**
   `sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth` = the v1 (LACA+SGCB) model at epoch 16 (recorded
   full-val trainer-val Overall 46.50). It is a strong checkpoint, not a weak one.
4. **Main-thread reading.** The pre-registered gate fires **oracle-headroom GO only** through the oracle arm (V1 +1.43 >= +1.0), not a method GO.
   The deployable-rule arm does not come close to its +0.3 line (best cell +0.015 / -0.037 / +0.064 on
   `geo` / `aut` / `geo_red`; the sign is not stable across label sets). Cause: on this dataset the
   Doppler-static label does not separate vehicle false positives from vehicle true positives, because
   36.2% of evaluator Car TPs and 41.3% of evaluator Truck TPs are themselves static-major (stationary
   vehicles). Even perfect removal of every static-major false positive is worth only +1.43 Overall
   (Car +2.50), so the AP-relevant headroom of this signal is small, and most of it sits in the two classes
   for which the signal is least discriminative. No GPU run was launched.
