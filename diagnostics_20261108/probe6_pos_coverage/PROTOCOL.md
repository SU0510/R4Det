# Probe 6 protocol — training-set positive-sample coverage (pre-registered 2026-11-10)

Written **before** any statistic was computed. Every definition below is taken from
repo code in the snapshot `/data/lurui/source/r4det_laca_sgcb_20261105`
(commit `f4a479d1cd7481f9b60912cac33d438dc60cf32f`), not invented here.
CPU only, read-only on the snapshot except for this directory. No GPU, no training.

## 0. Question

The main metric is `pts_bbox/KITTI/Overall_3D_moderate` = mean of
`Car_3D_moderate_strict`, `Truck_3D_moderate_strict`,
`Pedestrian_3D_moderate_loose`, `Cyclist_3D_moderate_loose` (see §1.2).
Probe 5 showed that missed GT die at the **raw anchor classification-score layer**
(§215.3: bucket (1) 78-100%). Probe 6 asks the training-side precondition:
**was each such GT ever assigned at least one positive anchor during training?**
An object that never receives a positive anchor cannot be pushed up in class score,
so its inference-time score is structurally low.

## 1. Metric口径 (all citations are snapshot line numbers)

### 1.1 Difficulty — TJ4D's own eval implementation

`mmdet3d/core/evaluation/kitti_utils/eval.py`

- `clean_data()` — `eval.py:29`.
- Difficulty is **not** 2D box height / truncation / occlusion for TJ4D: those
  lines are commented out (`eval.py:32-34`, `eval.py:84-86`, `eval.py:107-109`).
  The active rule rewrites every GT's `difficulty` field from the **3D range of the
  KITTI `location` field in camera coordinates** (`eval.py:47-57`):

  ```
  difficulty >= 0  (else kept as -1 = "ignored GT")
  d = sqrt(x_cam^2 + y_cam^2 + z_cam^2)
  0  < d <= 50  -> difficulty = 0   (easy)
  50 < d <= 70  -> difficulty = 1   (moderate)
  otherwise     -> difficulty = 2   (hard)
  ```

- Per-class membership + ignore: `eval.py:74-82` (name must equal the class) and
  `eval.py:87` (`ignore = difficulty > requested_difficulty or difficulty == -1`).
  Consequence, used verbatim below:

  | eval difficulty | GT set |
  |---|---|
  | easy (0) | `0 < d <= 50` |
  | **moderate (1)** | **`0 < d <= 70` (cumulative: easy ⊂ moderate)** |
  | hard (2) | all (including d > 70 and d <= 0) |

  So "moderate" here is a **≤70 m range gate**, not a 50-70 m shell. The 50-70 m
  shell is reported separately everywhere it matters.
- `difficulty == -1` never enters any bucket. In this dataset **no** training GT
  carries -1 (checked at run time, recorded in the JSON), so no GT is dropped by
  this gate; only d > 70 leaves the moderate set.
- The rewrite is applied in place (`eval.py:47`), and the distance map is a pure
  function of range, so repeated application over `difficultys=[0,1,2]`
  (`eval.py:632`) is idempotent: effective difficulty == the distance bin above.
  Probe 6 therefore calls the repo's own `clean_data()` on each frame and reads the
  mutated array back, instead of re-implementing the rule.

### 1.2 Which IoU threshold belongs to which class in "Overall_3D_moderate"

`eval.py:707-713` builds `overlap_0_7` with `lap1=0.5` (index i=0, postfix
`_strict`, `eval.py:780`) and `overlap_0_5` with `lap2=0.25` (index i=1, postfix
`_loose`); all four classes share the same value per index. The "Overall" mean is
`np.concatenate((mAP3d[:2,:,1], mAP3d[2:4,:,0]))` (`eval.py:806`), i.e. per-class
index 1 (loose, 0.25) for the first two entries of `class_names` and index 0
(strict, 0.5) for the last two. With
`class_names = ['Pedestrian','Cyclist','Car','Truck']`
(`configs/r4det/TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py:7`):

| class | key used in the main metric | eval match IoU |
|---|---|---|
| Pedestrian | `Pedestrian_3D_moderate_loose` | 0.25 |
| Cyclist | `Cyclist_3D_moderate_loose` | 0.25 |
| Car | `Car_3D_moderate_strict` | 0.50 |
| Truck | `Truck_3D_moderate_strict` | 0.50 |

### 1.3 Positive assignment — head's own anchor grid + assigner

Training config chain: `…_laca_sgcb.py:27` → `…official_parity_N3_18e_rssm_bptt0.py:12`
→ `…det3d_2x4_12e_official_9418d1.py`. The head is `SGCBAnchor3DHead`
(`…laca_sgcb.py:65-66`), a subclass of `Anchor3DHead`; SGCB adds a post-hoc
`bbox_pred` delta refiner and does **not** touch anchor generation or target
assignment (assignment path is `AnchorTrainMixin.anchor_target_3d`, unchanged).

- Anchor generator (`…9418d1.py:374-384`): `Anchor3DRangeGenerator`,
  ranges `[[0,-40,z,-|70.4,40,z]…]` with 4 sizes / 4 z-bands, `rotations=[0,1.57]`,
  `reshape_out=False`. Sizes in generation order = class order:
  `Ped (0.6,0.8,1.69)`, `Cyc (0.78,1.77,1.60)`, `Car (1.84,4.56,1.70)`,
  `Truck (2.66,10.76,3.47)` (dims are `(dx,dy,dz)` in the generator;
  `anchor_3d_generator.py:156-215`, centers by `torch.linspace` over the range).
- Feature grid: `bev_h_=216`, `bev_w_=248` (`…9418d1.py:72-73,91-92`), so the
  generated tensor is `[1, 216(y), 248(x), 4(size), 2(rot), 7]`
  (`anchor_3d_generator.py:203-215`); **107,136 anchors per class**
  (53,568 positions × 2 rotations), 428,544 total. Verified at run time.
- Per-class assignment (`assigner_per_size=True`, `assign_per_class=True`,
  `…9418d1.py:385-387`; `train_mixins.py:138-155`): class `i` GT are matched
  **only** against size slot `i`'s anchors (`anchors[..., i, :, :]`).
- Assigners (`…9418d1.py:441-474`, order Ped / Cyc / Car / Truck):

  | class | pos_iou_thr | neg_iou_thr | min_pos_iou | ignore_iof_thr |
  |---|---|---|---|---|
  | Pedestrian | 0.35 | 0.2 | 0.2 | -1 |
  | Cyclist | 0.35 | 0.2 | 0.2 | -1 |
  | Car | 0.50 | 0.35 | 0.35 | -1 |
  | Truck | 0.50 | 0.35 | 0.35 | -1 |

  `match_low_quality` is **not** set in the config, and `mmdet` 2.28.2's default is
  `True`; `gt_max_assign_all` defaults to `True`. Confirmed by
  `inspect.signature(MaxIoUAssigner.__init__)` at run time and stored in the JSON.
- Sampler: `self.sampling = loss_cls type not in ['FocalLoss','GHMC']` →
  `False` for the configured `FocalLoss` (`anchor3d_head.py:199`), so
  `_init_assigner_sampler` installs `PseudoSampler` (`anchor3d_head.py:230-240`):
  **every assigned positive survives into the loss** (no random sub-sampling).
- Assignment semantics used (`mmdet/core/bbox/assigners/max_iou_assigner.py`,
  `assign_wrt_overlaps`, reproduced exactly by calling the built assigner):
  1. anchor assigned to `argmax_gt` if its max IoU `>= pos_iou_thr`;
  2. then, for every GT whose **best** anchor IoU `>= min_pos_iou`, **all anchors
     tied at that GT's max IoU** are (re)assigned to it (`match_low_quality` +
     `gt_max_assign_all`).
  Therefore (used as the definition of coverage, derived from the code, not
  redefined): **GT is covered ⇔ its max anchor IoU ≥ min_pos_iou** — 0.20 for
  Ped/Cyc, 0.35 for Car/Truck. "High-quality covered" additionally requires
  `max IoU ≥ pos_iou_thr` (0.35 / 0.50). Both are reported; the true
  `assign_wrt_overlaps` result is also run and reported as `n_assigned_anchors`
  per GT so ties/overwrites are captured rather than assumed.
- IoU definition: the assigner's own calculator `BboxOverlapsNearest3D`
  (`…9418d1.py:445` etc.) = `bbox_overlaps_nearest_3d`
  (`mmdet3d/core/bbox/iou_calculators/iou3d_calculator.py:99-145`) which uses
  `LiDARInstance3DBoxes.nearest_bev` (`lidar_box3d.py:311-329`). **Important**:
  `nearest_bev` replaces each rotated box by its **axis-aligned BEV bounding
  rectangle** and IoU is computed on those rectangles; z is dropped. It is
  reproduced by calling the built assigner's `iou_calculator`, not re-implemented.
- `ignore_iof_thr = -1` in all four assigners, so `gt_bboxes_ignore` handling is a
  no-op in `assign()`; hence `assign_wrt_overlaps(overlaps, labels)` with overlaps
  from `assigner.iou_calculator` is mathematically identical to the training call
  `assign(...)`. This equivalence is what makes the CPU reproduction exact.

### 1.4 GT box convention (the probe-4 trap)

- `TJ4DDataset.get_ann_info` (`TJ4D_dataset.py:203-208`) builds
  `(loc, dims, rotation_y)` as `CameraInstance3DBoxes` and converts with
  `np.linalg.inv(R0_rect @ Tr_velo_to_cam)` to `LiDARInstance3DBoxes`
  (`Box3DMode.CAM -> LIDAR`, `box_3d_mode.py:126-132`: dims become
  `(x_size, z_size, y_size)` and `yaw = -yaw - pi/2`).
- Empirically (verified at run time over the train set, medians):
  GT LiDAR tensor dims `(dx,dy,dz)` = Car `(4.21,1.61,1.54)`,
  Cyclist `(1.88,0.65,1.58)`, Pedestrian `(0.64,0.59,1.64)`
  → GT tensor stores **length on dx** (dims-as-returned order `l,w,h`, yaw already
  in LiDAR convention). Anchor sizes store **width on dx** (`Car 1.84=w, 4.56=l`)
  but come with two rotations `{0, π/2}`, which makes the anchor set invariant to
  the 90° relabelling: anchor(dx=w,dy=l,yaw=0) ≡ box(l along x) and
  anchor(dx=w,dy=l,yaw=π/2) ≡ box(l along y). Both GT and anchors are therefore
  fed to the same IoU calculator in the same frame with no swap applied by this
  probe — exactly as training does. No re-ordering is introduced here.
  (The probe-4 warning concerns comparing **head outputs** to GT; this probe never
  compares head outputs, only GT vs anchors.)
- The probe therefore needs no corner-chamfer workaround: it uses the head's own
  IoU calculator on the head's own anchor tensors.

### 1.5 Which frames are "trained", and the reference frame for geometry

- Train annotations: `data/TJ4D/TJ4D_infos_train.pkl` (5706 frames, all
  `image_idx` unique — verified at run time). `seq_len=3` sequences reuse each
  frame as current frame once and as history frame for its neighbours, so the set
  of distinct frames trained is the frame set itself: **statistics are over unique
  frames (no double counting)**. Frames with zero GT of the 4 classes are skipped
  by `filter_empty_gt` (`custom_3d.py:239-242`); they contribute no GT and are
  excluded from per-frame denominators (reported).
- Training-time geometry (`…9418d1.py:503-513`):
  `GlobalRotScaleTransFlipAll` (BDA: `rot_range=(-0.3925,0.3925)`,
  `scale 0.95-1.05`, `translation_std=(1,1,0)`, `flip_dy_ratio=0.5`,
  `…9418d1.py:63-69`) is applied to points **and GT**, then
  `PointsRangeFilter` + `ObjectRangeFilter` (`point_cloud_range`
  `[0,-39.68,-4,69.12,39.68,2]`, `…9418d1.py:12`; filter body
  `transforms_3d.py:1070-1088`, strict `>`/`<` on BEV **center**). Anchors are
  **not** augmented — the BDA moves the GT relative to a fixed anchor grid.
- **Reference frame used by probe 6 = the deterministic identity-BDA frame**
  (what the test pipeline uses: `is_train=False` forces rot/scale/trans/flip to
  identity, `BEVAug3D.py:29-37`). Two consequences, both reported rather than
  hidden:
  1. `ObjectRangeFilter` is evaluated on the identity-frame centers; a GT outside
     the BEV box is flagged `in_train_range=False` and, when it is also outside
     the anchor grid, is a *structural* coverage hole (never trained, and the eval
     test pipeline has no `ObjectRangeFilter`, `…9418d1.py:533-541`, so such GT
     stay in the metric).
  2. Per-sample train-time IoU varies with the BDA draw. Because the anchor set
     has only two yaws, the quantity that matters is the GT's yaw residual to the
     nearest multiple of 90°, which probe 6 reports per class, plus an
     exact-geometry yaw sweep using the same assigner IoU (AABB-of-rotated-box)
     that isolates the yaw mechanism from the grid quantization.
- Radar/lidar support proxy: `annos['num_points_in_gt']`, i.e. **points of the
  `velodyne_path` cloud inside the GT box** (`tools/data_converter/kitti_converter_TJ4Dradar.py:45-80`,
  computed after the `remove_outside_points` image-projection filter). In this
  dataset that cloud is the TJ4D 4D-radar cloud (8 features, ~2.5 k points/frame,
  loaded with `load_dim=8` and consumed as radar: `radar2depth.py:29`), so this
  field is the radar-in-box count used by probe 5, with the image-projection
  filter caveat. Zero extra point-cloud I/O is needed.

## 2. Statistics (fixed set, computed as specified — not tuned after seeing results)

Per class × difficulty (easy / moderate / hard) and per class × distance bin
(`<20`, `20-40`, `>40` m, camera range as in §1.1; plus the `50-70` shell):

1. GT count over unique train frames.
2. `coverage_any` = share of GT with `max anchor IoU >= min_pos_iou`
   (equivalently `n_assigned_anchors >= 1`, both reported).
3. `coverage_hq` = share of GT with `max anchor IoU >= pos_iou_thr`.
4. Positive-anchor density per GT: mean/median `n_assigned_anchors`,
   and share of GT with exactly 1 assigned anchor.
5. Uncovered GT: distribution of `max IoU` (median / p90 / max), distance
   distribution, and split by cause: (a) center outside the anchor grid / outside
   `ObjectRangeFilter` range, (b) inside grid but `max IoU < min_pos_iou`.
6. Radar support stratification: `coverage_any` / `coverage_hq` for
   `num_points_in_gt == 0` vs `>= 1`, plus share of zero-radar GT, per class
   (moderate set).
7. Positive/negative overview: mean positives per frame per class (over frames
   with ≥1 GT of that class), share of that class's 107,136 anchors that are
   positive, and GT count per frame.
8. Yaw mechanism: distribution of yaw residual to the nearest 90° per class
   (moderate set), and an analytic sweep of `max anchor IoU` vs yaw residual in
   `[0°, 45°]` using the class anchors and the class median GT dims, from which the
   residual angles at which `coverage_hq` / `coverage_any` break are read off.
9. Consistency check: the same coverage numbers on the **val** split
   (`TJ4D_infos_val.pkl`), to show the gap is a property of the training data
   distribution rather than a train-split accident.

## 3. Deliverables / boundaries

- Outputs in this directory: `PROTOCOL.md` (this file), `probe6_pos_coverage.py`
  (runner), `make_report.py`, `probe6_pos_coverage.json` (machine-readable, all
  tables + protocol block + run facts), `probe6_pos_coverage.md` (report),
  `probe6_run.log`.
- No GPU, no training, no writes outside this directory. Wall clock budget 2 h.
- Difficulty rule and assigner parameters are cited by file:line above; the runner
  re-asserts them at run time (`preflight` block in the JSON) so the numbers cannot
  silently drift from the code.

## 4. Addendum (transparency: what was added after the primary numbers, and why)

The primary tables (§2-§8 of the report) were computed exactly as pre-registered above.
Three additions were made afterwards. **None of them changes a pre-registered
definition or a primary number**; they are reported separately and labelled.

1. **`iou_ideal` (size-mismatch isolation).** One extra IoU per GT between the GT box
   and a class-size anchor placed at the GT center and rotated to the *equivalent* yaw
   (`gt_yaw + pi/2`, the same 90° relabelling the two-rotation anchor set relies on).
   This separates "the anchor size cannot reach `pos_iou_thr` no matter where it is
   placed" from "the two-yaw grid could not place it". First implementation used the
   same yaw as the GT and produced a meaningless ~0.25 for every class (the two boxes
   are crossed at the same yaw); it was corrected before any number was reported.
2. **Nearest-positive-anchor offset** (`min_pos_dist`, `n_pos_3m`): distance from the GT
   center to its nearest assigned positive anchor and the count within 3 m. This exists
   to test, against probe 5's 3 m radius, whether low-quality GT are supervised only by
   anchors at the box edge. It rejects that hypothesis (median offset 0.16-0.23 m).
3. **Rotated-BEV sensitivity (§9).** The pre-registered assigner IoU is `nearest_bev`,
   which turns out to be exactly yaw-invariant (§10). To quantify how optimistic that
   proxy is, the same GT-anchor max-IoU comparison is repeated with true rotated BEV IoU
   (`mmcv.box_iou_rotated`; the spatial circumradius prefilter is exact). This is a
   clearly separated sensitivity, not the training口径: the head really does assign with
   `nearest_bev`. A true 3D variant was rejected as misleading: every class has a single
   fixed anchor z, so 3D IoU would measure the anchor z choice rather than whether the
   object is taught.
