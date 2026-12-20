# PROTOCOL - static-FP AP bound probe (pre-registered, written BEFORE computing any AP)

- Written: 2026-11-24 01:15 UTC+8 (2026-11-23 17:15 UTC)
- Script: `tools/probe_static_fp_ap_bound_20261123.py` (CPU only, `CUDA_VISIBLE_DEVICES=` empty)
- Outputs: `docs/evidence/static_fp_ap_bound_20261123/{PROTOCOL.md,result.json,report.md}`
- Status of this file: written first. Anything discovered while computing is reported in `report.md`,
  never back-propagated into this file.

## 0. Question

An archived headcount (training_runs_full.md section 226.8) says ~30% of high-score false positives sit on
Doppler-static radar structure. It only counted FPs. This probe measures what suppressing them does to the
main metric `pts_bbox/KITTI/Overall_3D_moderate` (mean of Pedestrian/Cyclist loose IoU 0.25 and
Car/Truck strict IoU 0.5, 3D AP, moderate = camera-frame distance d <= 70 m, cumulative range bucket).
It is a measurement, not a training experiment: no model or training code, no direction recommended.

## 1. Inputs (fixed)

- Detection/GT dump: `/data/lurui/source/r4det_laca_sgcb_20261105/diagnostics_20261108/probe5_death_chain/probe5_dump.npz`
  (+ `probe5_dump_meta.json`, `probe5_subsample_idx.txt`, `probe5_dump.py`). 480 val frames, a uniform
  subsample of the 2040-frame val set. Detections = post-NMS final output, `score_thr=0.0`, `max_num=300`.
- Static label source (reused): `tools/probe_dear_fp_autopsy_v2_20261117.py`, archived results
  `dear_fp_autopsy_v2_result.json`, `dear_fp_autopsy_thresholds.json`.
- Evaluator logic: `mmdet3d/core/evaluation/kitti_utils/eval.py` as called by
  `TJ4DDataset.evaluate` / `bbox2result_kitti` / `convert_valid_bboxes`
  (`mmdet3d/datasets/TJ4D_dataset.py`), 41-point interpolation.
- GT / calibration: `data/TJ4D/TJ4D_infos_val.pkl` read directly (never instantiate the dataset class).
- Radar: `data/TJ4D/training/velodyne/{sample_idx:06d}.bin`, shape (P, 8), as in the autopsy script.
- Ego motion: `data/TJ4D/tj4d_temporal_motion_lookup.json` (`frames[str(sample_idx)]['ego_vx'|'ego_vy']`).

Caveats that must travel with every number in the report:

1. The dump is a weak checkpoint, not the current mainline (whatever checkpoint the dump meta names).
2. The 480-frame subsample over-represents far (> 40 m) objects. Absolute AP on the subsample is NOT
   comparable to full-val numbers; only within-subsample deltas (variant minus V0) are meaningful.

## 2. Definitions (restated exactly as fixed by the main thread)

- Static label of a detection box (uses only radar input + the box, no GT):
  - radar points inside the rotated box;
  - static-residual speed `v_res = v3 + (ego_vx*x + ego_vy*y)/r` (ego-relative Doppler converted to the
    ground-static frame with the ego-motion lookup);
  - a point is "static" if `|v_res| <= 1 m/s`;
  - a box is "static-major" if >= 50% of the radar points inside it are static;
  - a box is "evaluable" if it has >= 1 radar point inside.
  - The computation is the autopsy script's computation, so the labels match the archived headcounts.
- V0: detections unchanged.
- V1 `oracle_remove`: remove every detection that is static-major AND is not a true positive at its class
  AP IoU threshold (Car/Truck 0.50, Ped/Cyc 0.25; "true positive" = has 3D IoU >= threshold with at least
  one same-class GT in that frame). True positives are never removed. Uses GT: UPPER BOUND only, never a
  deployable rule.
- V2 `oracle_remove_radar0`: like V1 but remove static-major OR radar-empty (0 radar points inside) non-TP
  detections. Secondary, for comparison with the archived "~30%" headcount.
- V3 `rule_remove`: remove EVERY static-major detection, true positives included. No GT used; computable at
  inference time from radar input alone. Gating sets: all classes together, and each single class alone (4 runs).
- V4 `rule_downweight`: do not remove; multiply the score by f for static-major detections, f in {0.5, 0.1}.
  Same gating sets as V3 (all, and each single class).
- All variants change ONLY the score list or remove detections; boxes are untouched.
- For every variant: per-class 3D moderate AP, Overall, delta versus V0.
- "TP casualties" (V3/V4): per class, how many true positives (at the class IoU threshold, moderate range)
  are static-major and therefore hit by the rule, as a count and as a share of all true positives.

## 3. Steps (fixed, no tuning)

- Step A - Baseline validity. 4-class 3D moderate AP and Overall on the 480 frames with detections
  unchanged (V0), using the project's evaluator or a faithful re-implementation of its logic. Show the
  baseline is sane (per-class numbers in a plausible range, no class at 0) and state explicitly what was
  validated against the official evaluator and what was not. If the official evaluator cannot be driven from
  the dump, say so plainly and describe the substitute.
- Step B - Label every detection: static-major (yes/no), evaluable (yes/no), radar-point count inside,
  static fraction. Only radar input + the box, no GT.
- Step C - Variants V1, V2, V3 (5 gating sets), V4 (2 factors x 5 gating sets) as defined in section 2.
- Step D - Decision gate, applied mechanically, branch stated.

## 4. Decision gate (pre-registered; exact text as given)

- GO: V1 Overall delta >= +1.0, OR the best single V3/V4 variant has Overall delta >= +0.3 with no class AP
  dropping more than 0.5.
- NO-GO: V1 Overall delta < +0.5.
- IN-BETWEEN: anything else. Just report it; the main thread decides.

Mechanical reading fixed here, before computing:
- "best single V3/V4 variant" = among all V3 and V4 variants (all-class gating and the 4 single-class
  gatings, both factors), the one with the largest Overall delta.
- "no class AP dropping more than 0.5" = every per-class delta of that variant >= -0.5.
- Order of tests: GO first; if GO does not fire and V1 Overall delta < +0.5 then NO-GO; otherwise IN-BETWEEN.
- "single V3/V4 variant" is also read literally (a single-class-gated variant alone); that reading is
  reported next to the main reading, because it can only be stricter.

## 5. Implementation decisions fixed before computing (driven by verified input facts)

These were fixed while verifying the inputs with my own eyes, before any AP was computed. None of them is a
tunable choice; each is either forced by the environment or a definitional clarification.

5.1 Evaluator substitute (Step A). The project's evaluator cannot run on a CPU-only process:
   `d3_box_overlap` imports the CUDA rotated-IoU module (`mmdet3d.ops` asserts CUDA), and the CPU kernel
   present in the working-tree `eval.py` (`rotate_iou_cpu`) returns 0 intersection for two identical boxes
   (verified: IoU 1.0 expected, 0.0 returned; vertex order is clockwise while the clipping inside-test
   assumes counter-clockwise). The substitute is: the working-tree `eval.py` logic run verbatim in-process
   (the real `kitti_eval` -> `do_eval` -> `eval_class` -> `clean_data` / `compute_statistics_jit` /
   `get_thresholds` / `fused_compute_statistics`), with only the rotated-rectangle intersection area
   replaced in-process by the same kernel called with vertices in counter-clockwise order. No file of the
   repository is modified. Validation that is possible: (i) the replacement kernel must agree with an
   independent implementation (shapely/GEOS) on boxes taken from this dump; (ii) the detection export must
   go through the dataset's own `convert_valid_bboxes` + `bbox2result_kitti` (called on a stub `self`,
   never instantiating the dataset). Validation that is NOT possible on CPU: equality with the official CUDA
   kernel (`boxes_overlap_bev`), and equality with any recorded full-val AP. This is stated in the report.

5.2 Detection export. The 300 rows per frame (all scores > 0, no padding rows present in the dump) are
   passed through the dataset's own export filter (image-FOV + `pcd_limit_range`), exactly as in
   `TJ4DDataset.evaluate`. Rows dropped by that filter do not exist for the evaluator and are not labelled.
   The working-tree export wraps yaw with `limit_yaw`; the snapshot that produced the dump subtracted pi.
   Both leave the rectangle unchanged, so 3D IoU is unaffected.

5.3 Point-in-box footprint (Step B). Two label sets are computed and carried through every variant:
   - `aut` (literal): the autopsy's `in_box_rot` copied verbatim (slot `b[4]` along yaw, `b[3]` across).
   - `geo` (protocol definition, PRIMARY): the same test on the footprint the evaluator and GT use
     (slot `b[3]` along yaw, `b[4]` across; this is `LiDARInstance3DBoxes.corners`, and the dump's GT boxes
     were produced by that class).
   Reason, fixed before computing: input inspection showed the dump's detection boxes carry the short side
   in slot 3 (Car median 1.66 x 4.16), so the autopsy footprint and the evaluator footprint are rotated by
   90 degrees relative to each other for every non-square box. Only `geo` implements the protocol's wording
   ("radar points inside the rotated box"); `aut` is kept because the instruction was to reuse the autopsy
   computation and to reproduce its headline numbers. Everything else (radar file, `v_res`, 1 m/s, 50%,
   BEV-only test with no height filter) is identical in both label sets.
   The gate is applied mechanically to both label sets and both branches are stated. If they differ, the
   report says so and claims a single branch only for `geo` (the pre-registered primary).

5.4 Frames with no ego-motion entry. If a frame has no lookup entry the autopsy script leaves `v_res`
   undefined and never labels a detection static-major in that frame. That convention is kept for both
   label sets; the number of such frames is reported.

5.5 True-positive flags (Step C) use the evaluator's own 3D overlap matrices (camera space, rotated-BEV
   intersection x height overlap / union volume):
   - `TP_loose` (V1/V2 exemption, as worded in the protocol): 3D IoU >= class threshold with at least one
     same-class GT in the frame, any range bucket.
   - TP casualties are reported twice, because the protocol wording "true positives ... moderate range" admits
     both: (a) `TP_loose` restricted to moderate-range GT (d <= 70 m by the evaluator's own bucketing);
     (b) `TP_evaluator`: the detections the evaluator itself counts as TP for that class at moderate
     difficulty (one-to-one matching of `compute_statistics_jit`, score threshold 0). (b) is what can
     actually cost AP. The re-implementation of the matching used for (b) must reproduce the evaluator's
   per-frame TP/FP/FN counts exactly, otherwise the run aborts.

5.6 Gating sets. The official evaluator scores each class on that class's detections only, so single-class
   gating can only change the gated class; "all classes together" is therefore expected to equal the union
   of the four single-class runs. Both are still run and the equality is asserted; if it fails, the run
   aborts and the report says so.

5.7 Robustness arm (not gated, reported in the report only). The model's radar input is
   `velodyne_reduced` (a subset of `training/velodyne`). Label set `geo_red` = `geo` footprint on the
   reduced cloud, carried through the same variants, to show whether the AP deltas depend on which cloud
   an inference-time rule would read.

## 6. Hard constraints honoured

- CPU only; no GPU visible; the two training jobs and their work_dirs untouched.
- No dataset-class instantiation; no `pts_hom.npy` written; nothing written under `/data`.
- Read-only for everything that already exists: no modification of any existing file, no `git add`, no commit.
- No training, no new dump, no model change.
- Times reported in UTC+8 and labelled as such.

## Addendum (2026-11-24 01:50 UTC+8) -- written after a 40- and a 120-frame DEBUG run of the
script, BEFORE the final 480-frame run and before any final number existed

The debug runs (outputs kept under /tmp, discarded) only exposed defects of the measuring
apparatus. They were not used to choose thresholds, label sets or variants; nothing in
sections 0-4 changes. Two clarifications are recorded here rather than by editing the text above:

A1. Section 5.1 said the substitute kernel is "the same kernel called with vertices in
    counter-clockwise order". That repair is not sufficient. `eval.py`'s CPU kernel also puts
    column 3 (the KITTI width, because `d3_box_overlap` feeds `[x, z, l, w, ry]`) along the
    heading, whereas the official kernel (`rotate_iou.py::_center_to_corner_format`, the CUDA
    path the snapshot used) puts column 2 (the length) along the heading. The debug run showed
    the difference is material (e.g. fewer evaluator-matched Car TPs, lower V0). The substitute
    is therefore amended to: eval.py's own kernel, fed in the official convention (columns 2/3
    swapped on the way in), vertices counter-clockwise. The substitute is cross-checked against
    shapely/GEOS in the official convention, and V0 is additionally reported once under
    eval.py's own (wrong) convention, only to quantify that defect.

A2. Section 5.3's parenthetical size (Car median 1.66 x 4.16) was read off the dump by hand before the
    script existed; the script recomputes the medians and prints them in report.md. The pre-registered
    choice is unchanged. It was re-verified in camera space under the official convention: for GT and
    detections alike, slot 3 is the extent along the box's own yaw / heading axis of its
    parameterisation (detections carry the short side there, i.e. a detection's yaw is its width axis;
    GT carry the long side). So `geo` is the footprint the evaluator uses, and `aut` is the same
    rectangle turned by 90 degrees for every non-square box.

A3. Section 5.2 is completed by a fact found while checking the inputs: the dump's GT array is
    a subset of the info-pkl GT (46 of 2100 four-class GT boxes on the 480 frames are dropped by
    the data pipeline). The evaluator gets the full info-pkl GT, exactly as `TJ4DDataset.evaluate`
    does; the autopsy reproduction keeps using the dump's GT, exactly as the archived script did.

A4. The evaluator call uses the dataset's default `eval_types` (`['bbox', 'bev', '3d']`), as
    `TJ4DDataset.evaluate` does; the working-tree function crashes with `eval_types=['3d']`
    alone when AOS is computable. Only 3D results are used.
