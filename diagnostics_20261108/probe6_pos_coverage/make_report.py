#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Render probe6_pos_coverage.md from probe6_pos_coverage.json + per-GT npz.

Reads only persisted artifacts (no re-computation of the probe metric). The one
extra quantity computed here is a wide (0-90 deg) yaw sweep with the head's own
`nearest_bev` calculator, which documents that the assigner IoU is exactly
yaw-invariant (pure geometry, not a statistic).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
SNAP = '/data/lurui/source/r4det_laca_sgcb_20261105'
CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
BINS = ['<20', '20-40', '>40']


def pct(x, nd=2):
    return 'n/a' if x is None else ('%.*f%%' % (nd, 100.0 * x))


def f(x, nd=3):
    return 'n/a' if x is None else ('%.*f' % (nd, x))


def nn(x):
    return 'n/a' if x is None else str(x)


def yaw_sweep_wide(median_dims, sizes):
    """max anchor IoU vs yaw 0..90 deg (deg > 45 flips nearest_bev's dim swap)."""
    sys.path.insert(0, SNAP)
    import torch
    from mmdet3d.core.bbox.iou_calculators import BboxOverlapsNearest3D
    calc = BboxOverlapsNearest3D()
    out = {}
    for ci, c in enumerate(CLASSES):
        ax, ay = float(sizes[ci][0]), float(sizes[ci][1])
        gx, gy = median_dims[c][0], median_dims[c][1]
        anc = torch.tensor([[0., 0., -1.5, ax, ay, 1.6, 0.0],
                            [0., 0., -1.5, ax, ay, 1.6, 1.5707963]])
        rows = []
        for deg in (0, 15, 30, 40, 44, 46, 50, 60, 75, 90):
            gt = torch.tensor([[0., 0., -1.5, gx, gy, 1.6, np.radians(deg)]])
            rows.append((deg, float(calc(gt, anc).max())))
        out[c] = rows
    return out


def main():
    d = json.load(open(os.path.join(HERE, 'probe6_pos_coverage.json')))
    pf = d['preflight']
    tr = d['splits']['train']
    va = d['splits'].get('val')
    z = np.load(os.path.join(HERE, 'probe6_gt_records_train.npz'))
    sizes = pf['anchor_sizes']
    L = []
    A = L.append

    # ------------------------------------------------------------ header
    A('# Probe 6 — training-set positive-sample coverage')
    A('')
    A('CPU-only, read-only diagnostic. No GPU, no training, no writes outside this '
      'directory.')
    A('')
    A('| item | value |')
    A('|---|---|')
    A('| generated | %s |' % d['generated'])
    A('| snapshot | `%s` @ `%s` |' % (pf['snapshot'], str(pf['commit'])[:12]))
    A('| config | `%s` |' % pf['config'])
    A('| pre-registered protocol | `PROTOCOL.md` (written before the first number) |')
    A('| train annotations | `data/TJ4D/TJ4D_infos_train.pkl`, %d unique frames |'
      % tr['n_frames'])
    A('| GT in the four metric classes | %d |' % tr['n_gt_total'])
    A('| mmdet3d import | `%s` (mmdet %s, mmcv %s, torch %s) |'
      % (pf['mmdet3d_file'], pf['mmdet_version'], pf['mmcv_version'],
         pf['torch_version']))
    A('| device / wall clock | CPU, %.0fs (`%s`) |'
      % (d['run_facts']['wall_clock_s'], d['run_facts']['command']))
    A('')
    A('### Code provenance (files the口径 depends on)')
    A('')
    A('| file | last commit touching it | sha256 (16) |')
    A('|---|---|---|')
    import hashlib
    import subprocess
    files = [
        'mmdet3d/core/evaluation/kitti_utils/eval.py',
        'mmdet3d/models/dense_heads/train_mixins.py',
        'mmdet3d/models/dense_heads/anchor3d_head.py',
        'mmdet3d/core/anchor/anchor_3d_generator.py',
        'mmdet3d/datasets/TJ4D_dataset.py',
        'mmdet3d/core/bbox/iou_calculators/iou3d_calculator.py',
        'mmdet3d/core/bbox/structures/lidar_box3d.py',
        'configs/r4det/TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py',
        'configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py',
        'configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py',
    ]
    for rel in files:
        p = os.path.join(SNAP, rel)
        try:
            h = hashlib.sha256(open(p, 'rb').read()).hexdigest()[:16]
        except OSError:
            h = 'missing'
        try:
            c = subprocess.check_output(['git', '-C', SNAP, 'log', '-1',
                                         '--format=%h %ci', '--', rel],
                                        stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            c = '?'
        A('| `%s` | %s | `%s` |' % (rel, c or 'untracked', h))
    A('')
    A('Every file above is clean in `git status` (only unrelated `balancev1` configs are '
      'modified and the `laca_sgcb` config is untracked, i.e. this file is its identity). '
      'The snapshot git HEAD moved during the session (`f4a479d1` when first inspected → '
      '`%s` at run time, CBM commits in between); none of the口径 files changed.'
      % str(pf['commit'])[:8])
    A('')
    A('## 0. One-line answer')
    A('')
    A(conclusion_line(tr))
    A('')

    # ---------------------------------------------------------------- 口径
    A('## 1. Metric definitions actually used (all read out of repo code)')
    A('')
    A('### 1.1 Difficulty / the `moderate` bucket')
    A('')
    A('`mmdet3d/core/evaluation/kitti_utils/eval.py:clean_data` (lines 29-115) does '
      '**not** use 2D box height, truncation or occlusion for TJ4D: those tests are '
      'commented out (lines 32-34, 84-86, 107-109). The live rule (`eval.py:47-57`) '
      'rewrites each GT difficulty from the camera-frame 3D range '
      '`d = sqrt(x^2+y^2+z^2)` of the KITTI `location` field:')
    A('')
    A('| eval difficulty | GT set kept (`eval.py:87`: `ignore = difficulty > req or == -1`) |')
    A('|---|---|')
    A('| easy (0) | `0 < d <= 50` |')
    A('| **moderate (1)** | **`0 < d <= 70` — cumulative: easy ⊂ moderate** |')
    A('| hard (2) | all |')
    A('')
    A('Two consequences that shape every table below: the main-metric "moderate" '
      'bucket is a **≤70 m range gate**, not a 50-70 m shell (the shell is reported '
      'separately), and this is a *distance* difficulty, so "moderate" difficulty and '
      '"distance" are the same axis — the `<20 / 20-40 / >40 m` split is the '
      'informative one. Stored `difficulty < 0` GT: **%d**, so no GT is dropped by the '
      '`-1` gate.'
      % tr['stored_difficulty_check']['n_stored_negative'])
    A('')
    A('### 1.2 Which IoU threshold the main metric uses per class')
    A('')
    A('`eval.py:707-713` (`lap1=0.5` at index 0 → postfix `_strict`, `eval.py:780`; '
      '`lap2=0.25` at index 1 → `_loose`) and the overall mean '
      '`np.concatenate((mAP3d[:2,:,1], mAP3d[2:4,:,0]))` (`eval.py:806`) give, for '
      '`class_names = [Pedestrian, Cyclist, Car, Truck]` (official config line 7): '
      '**Pedestrian 0.25, Cyclist 0.25 (loose), Car 0.50, Truck 0.50 (strict)**. This '
      'matches the four metric keys in the project definition.')
    A('')
    A('Self-check (`probe6_selfcheck.py`, log `probe6_selfcheck.log`): the exact '
      'training call `assign(anchors, gt, None, labels)` gives identical `gt_inds` to '
      'the `assign_wrt_overlaps(iou_calculator(...))` path used here (10/10 class-frame '
      'cases), and the class → anchor-size mapping is the identity 10/10 (each class\'s GT '
      'attain their highest IoU against their own size slot).')
    A('')
    A('### 1.3 Positive assignment: head anchors + config assigners')
    A('')
    A('| item | value |')
    A('|---|---|')
    A('| anchor tensor (run time) | `%s` → **%d anchors/class** |'
      % (pf['anchor_tensor_shape'], pf['anchors_per_class']))
    A('| anchor sizes (gen. order = class order) | `%s` — (dx,dy,dz) with dx = width |'
      % pf['anchor_sizes'])
    A('| anchor rotations | `%s` |' % pf['anchor_rotations'])
    A('| anchor BEV grid | 216 y-centers (−40..40 m) × 248 x-centers (0..70.4 m), '
      'PCM range `%s` |' % pf['point_cloud_range'])
    A('')
    A('| class | pos_iou_thr | neg_iou_thr | min_pos_iou | ignore_iof_thr | match_low_quality | gt_max_assign_all |')
    A('|---|---|---|---|---|---|---|')
    for a in pf['assigner_params']:
        A('| %s | %.2f | %.2f | %.2f | %.0f | %s | %s |'
          % (a['cls'], a['pos_iou_thr'], a['neg_iou_thr'], a['min_pos_iou'],
             a['ignore_iof_thr'], a['match_low_quality'], a['gt_max_assign_all']))
    A('')
    A('- Config: `…det3d_2x4_12e_official_9418d1.py:441-474`; '
      '`assigner_per_size=True` + `assign_per_class=True` (lines 385-387) ⇒ class *i* '
      'GT are matched **only** against size slot *i* (`train_mixins.py:138-155`).')
    A('- `match_low_quality` / `gt_max_assign_all` are unset in the config and take '
      'mmdet %s defaults **%s / %s** (verified with `inspect.signature`).'
      % (pf['mmdet_version'], pf['mmdet_match_low_quality_default'],
         pf['mmdet_gt_max_assign_all_default']))
    A('- `FocalLoss` ⇒ head `sampling=False` (`anchor3d_head.py:199`) ⇒ `PseudoSampler`: '
      'every assigned positive reaches the loss.')
    A('- Assignment (`max_iou_assigner.assign_wrt_overlaps`): (a) anchor → its argmax GT '
      'if IoU ≥ `pos_iou_thr`; (b) for each GT whose best anchor IoU ≥ `min_pos_iou`, all '
      'anchors tied at that GT max are assigned to it. Derived definition used here:')
    A('')
    A('  **covered (any) ⇔ max anchor IoU ≥ min_pos_iou** (0.20 Ped/Cyc, 0.35 Car/Truck); '
      '**high-quality covered ⇔ max anchor IoU ≥ pos_iou_thr** (0.35 / 0.50).')
    A('')
    A('  The runner executes the real `assign_wrt_overlaps` and counts '
      '`gt_inds == gt+1`, so ties/overwrites are measured, not assumed: the empirical '
      'equivalence holds for **%d / %d GT (%s)**.'
      % (tr['semantics_check']['n_agree'], tr['semantics_check']['n_checked'],
         pct(tr['semantics_check']['agree_rate'])))
    A('- IoU = the assigner\'s own `BboxOverlapsNearest3D` → '
      '`bbox_overlaps_nearest_3d` (`iou3d_calculator.py:99-145`) → '
      '`LiDARInstance3DBoxes.nearest_bev` (`lidar_box3d.py:311-329`). That is **not** a '
      'rotated IoU: `nearest_bev` swaps (w,l) only when |yaw| > 45° and then treats the '
      'box as axis-aligned, so after the max over the two anchor yaws the number is '
      '**exactly invariant to yaw** (§10) and is a loose proxy for eval geometry. §9 '
      'quantifies how loose.')
    A('')
    A('### 1.4 Reference frame, GT convention, and what is *not* modelled')
    A('')
    A('- GT are taken through `TJ4DDataset.get_ann_info` (`TJ4D_dataset.py:203-208`), '
      'i.e. the exact training conversion `CameraInstance3DBoxes → LiDARInstance3DBoxes` '
      'with `inv(R0_rect @ Tr_velo_to_cam)`. Measured GT LiDAR dims (dx = length): %s. '
      'Anchors carry dx = width with rotations {0°, 90°}; that is the same anchor set '
      'under the 90° relabelling, so GT and anchors go to the IoU calculator unswapped '
      'exactly as in training. No head output is involved, so the probe-4 head-output '
      'convention trap does not apply.'
      % '; '.join('%s (l,w,h) = (%s)' % (c, ', '.join(
          f(x, 2) for x in tr['yaw_residual'][c]['median_dims'])) for c in CLASSES))
    A('- **Identity-BDA (test-time) geometry.** `GlobalRotScaleTransFlipAll` is a no-op '
      'when `is_train=False` (`BEVAug3D.py:29-37`). Train-time BDA (rot ±22.5°, scale '
      '0.95-1.05, trans ±1 m, dy-flip 50%) only perturbs the sample around this '
      'reference; §10 shows the rotation part cannot change the assigner IoU at all, and '
      'the scale/translation part is listed in §12 as a residual risk. The anchor grid is '
      '**not** augmented — BDA moves GT relative to a fixed grid.')
    A('- **`ObjectRangeFilter`** (`…9418d1.py:513`; body `transforms_3d.py:1070-1088`, '
      'strict `>`/`<` on the BEV center) deletes GT from the training sample but is '
      'absent from the eval pipeline (`…9418d1.py:533-541`), so such GT are scored and '
      'can never be learned (§6).')
    A('- **Unique frames.** All %d train `image_idx` are distinct; `seq_len=3` reuses a '
      'frame as current and as history, so counting each frame once is the right '
      'denominator. %d / %d frames contain ≥1 GT of the four classes.'
      % (tr['n_frames'], tr['n_frames_with_gt_4cls'], tr['n_frames']))
    A('')

    # ------------------------------------------------------------- scale
    A('## 2. Scale of the training GT')
    A('')
    A('| class | all GT | easy (≤50 m) | **moderate (≤70 m)** | hard (all) | d>70 | 50-70 m shell |')
    A('|---|---|---|---|---|---|---|')
    for c in CLASSES:
        g = tr['gt_counts'][c]
        A('| %s | %d | %d | **%d** | %d | %d | %d |'
          % (c, g['all'], g['easy'], g['moderate'], g['hard'],
             tr['gt_distance'][c]['>70'], tr['gt_distance'][c]['50-70']))
    A('')
    A('Distance distribution (camera 3D range), `all GT / inside the moderate set`:')
    A('')
    A('| class | <20 m | 20-40 m | >40 m |')
    A('|---|---|---|---|')
    for c in CLASSES:
        g = tr['gt_distance'][c]
        A('| %s | %d / %d | %d / %d | %d / %d |'
          % (c, g['<20']['all'], g['<20']['moderate'], g['20-40']['all'],
             g['20-40']['moderate'], g['>40']['all'], g['>40']['moderate']))
    A('')

    # ---------------------------------------------------------- coverage
    A('## 3. Core table — positive-anchor coverage per class × difficulty')
    A('')
    A('`cov_any` = ≥1 assigned positive anchor (max IoU ≥ `min_pos_iou`); `cov_hq` = '
      'max IoU ≥ `pos_iou_thr`; `anch/GT` = median assigned anchors per GT; `nearest` = '
      'median BEV distance from the GT center to its nearest assigned positive anchor; '
      '`single` = share of GT whose whole supervision is one anchor.')
    A('')
    A('| class | difficulty | n GT | cov_any | cov_hq | max IoU (med) | anch/GT (med) | nearest (med) | single |')
    A('|---|---|---|---|---|---|---|---|---|')
    for c in CLASSES:
        for dl in ('easy', 'moderate', 'hard'):
            v = tr['coverage'][c][dl]
            if not v.get('n'):
                A('| %s | %s | 0 | - | - | - | - | - | - |' % (c, dl))
                continue
            A('| %s | %s | %d | %s | %s | %s | %s | %s | %s |'
              % (c, dl, v['n'], pct(v['cov_any_rate']), pct(v['cov_hq_rate']),
                 f(v['max_iou_median']), f(v['nassigned_median'], 1),
                 ('%.2f m' % v['min_pos_dist_median'])
                 if v.get('min_pos_dist_median') is not None else '-',
                 pct(v['share_single_anchor'])))
    A('')
    A('### 3.1 Moderate coverage by distance (the slices the main metric actually scores)')
    A('')
    A('| class | bin | n GT | cov_any | cov_hq | max IoU (med) | anch/GT (med) | single |')
    A('|---|---|---|---|---|---|---|---|')
    for c in CLASSES:
        for b in BINS:
            v = tr['coverage_moderate_by_distance'][c][b]
            if not v.get('n'):
                A('| %s | %s | 0 | - | - | - | - | - |' % (c, b))
                continue
            A('| %s | %s | %d | %s | %s | %s | %s | %s |'
              % (c, b, v['n'], pct(v['cov_any_rate']), pct(v['cov_hq_rate']),
                 f(v['max_iou_median']), f(v['nassigned_median'], 1),
                 pct(v['share_single_anchor'])))
        v = tr['coverage'][c]['moderate_50_70']
        if v.get('n'):
            A('| %s | 50-70 | %d | %s | %s | %s | %s | %s |'
              % (c, v['n'], pct(v['cov_any_rate']), pct(v['cov_hq_rate']),
                 f(v['max_iou_median']), f(v['nassigned_median'], 1),
                 pct(v['share_single_anchor'])))
    A('')

    # --------------------------------------------------------- uncovered
    A('## 4. Moderate GT with **no** positive anchor at all')
    A('')
    A('| class | n moderate | uncovered | rate | max IoU med | max IoU p90 | max IoU max | med dist | outside anchor grid | in grid, low IoU | radar=0 |')
    A('|---|---|---|---|---|---|---|---|---|---|---|')
    for c in CLASSES:
        v = tr['uncovered_moderate'][c]
        A('| %s | %d | %d | %s | %s | %s | %s | %s | %s | %s | %s |'
          % (c, v['n_moderate'], v['n_uncovered'], pct(v['uncovered_rate'], 2),
             f(v.get('max_iou_median')), f(v.get('max_iou_p90')), f(v.get('max_iou_max')),
             ('%.1f m' % v['dist_median']) if v.get('dist_median') is not None else '-',
             nn(v.get('out_of_grid')), nn(v.get('in_grid_low_iou')), nn(v.get('radar0'))))
    A('')
    A('Where those uncovered GT sit (distance bin, only classes with any):')
    A('')
    A('| class | <20 m | 20-40 m | >40 m |')
    A('|---|---|---|---|')
    for c in CLASSES:
        v = tr['uncovered_moderate'][c]
        if not v.get('n_uncovered'):
            A('| %s | 0 | 0 | 0 |' % c)
            continue
        bd = v['by_dist']
        A('| %s | %d | %d | %d |' % (c, bd['<20'], bd['20-40'], bd['>40']))
    A('')
    A('Reading: every uncovered Pedestrian/Car GT is a **sub-20 m object whose center is '
      'outside the anchor grid**, with max anchor IoU **exactly 0** (no anchor is even '
      'within reach — i.e. behind/beside the ego, x < 0), and it is also deleted by '
      '`ObjectRangeFilter`. The absolute counts are what matter: 6 Ped + 13 Car over 5,706 '
      'frames. Truck is different: 91 / 97 are **inside** the grid and fail purely on '
      'IoU (median max IoU 0.205 against a 0.35 threshold) — an anchor-geometry problem, '
      'not a grid problem.')
    A('')

    # ------------------------------------------------------- hq decomposition
    A('## 5. Why high-quality coverage is short: size mismatch vs yaw/grid')
    A('')
    A('`size-blocked` = share of moderate GT whose IoU against an anchor with the class '
      'dims placed at the GT center **and rotated to the equivalent yaw** is already '
      '< `pos_iou_thr` — no grid position or yaw can fix that, only a different anchor '
      'size. `yaw/grid-blocked` = ideal IoU ≥ threshold but the actual two-yaw grid '
      'cannot reach it. `covered_when_ideal≥pos` is the consistency check.')
    A('')
    A('| class | n mod | size-blocked | yaw/grid-blocked | ideal IoU med | covered when ideal≥pos | low-quality-only n (%) |')
    A('|---|---|---|---|---|---|---|')
    for c in CLASSES:
        v = tr['hq_gap_decomposition'][c]
        if not v.get('n_moderate'):
            A('| %s | 0 | - | - | - | - | - |' % c)
            continue
        lq = v['low_quality_only']
        A('| %s | %d | **%s** | %s | %s | %s | %d (%s) |'
          % (c, v['n_moderate'], pct(v['size_blocked_share']),
             pct(v['yaw_or_grid_blocked_share']), f(v['median_iou_ideal']),
             pct(v['covered_when_ideal_ge_pos']) if v['covered_when_ideal_ge_pos'] is not None
             else '-', lq['n'], pct(lq['share_of_moderate'])))
    A('')
    A('The `low-quality-only` group (assigned, but never at ≥ `pos_iou_thr`) is the '
      'interesting residue:')
    A('')
    A('| class | n | med max IoU | GT l × w (med) | anchor l × w | nearest pos anchor (med) | nearest pos >3 m | anchors within 3 m (med) |')
    A('|---|---|---|---|---|---|---|---|')
    for c in CLASSES:
        v = tr['hq_gap_decomposition'][c]
        if not v.get('n_moderate') or not v['low_quality_only']['n']:
            A('| %s | 0 | - | - | - | - | - | - |' % c)
            continue
        lq = v['low_quality_only']
        A('| %s | %d | %s | %s × %s | %s × %s | %s m | %s | %s |'
          % (c, lq['n'], f(lq['median_max_iou']),
             f(lq['median_gt_len'], 2), f(lq['median_gt_wid'], 2),
             f(lq['median_anchor_len'], 2), f(lq['median_anchor_wid'], 2),
             f(lq['median_min_pos_dist'], 2), pct(lq['share_nearest_pos_gt3m'], 1),
             f(lq['median_n_pos_3m'], 0)))
    A('')
    # Truck length histogram: bimodal Trucks vs coverage
    cls = z['cls']
    mx = z['max_iou']
    dx = z['dx']
    dy = z['dy']
    diff = z['diff']
    tm = (cls == 'Truck') & (diff >= 0) & (diff <= 1)
    hq = mx >= 0.5
    bins = [0, 5, 7, 9, 11, 13, 15, 17, 19, 21, 25, 40]
    hall, _ = np.histogram(dx[tm], bins=bins)
    hhq, _ = np.histogram(dx[tm & hq], bins=bins)
    A('Truck GT length distribution (moderate set, n=%d), split by whether the GT is '
      'high-quality covered — the length axis is where the anchor misses:' % int(tm.sum()))
    A('')
    A('| length bin (m) | ' + ' | '.join('%d-%d' % (bins[i], bins[i + 1])
                                        for i in range(len(bins) - 1)) + ' |')
    A('|---' * len(bins) + '|')
    A('| all Truck GT | ' + ' | '.join(str(v) for v in hall) + ' |')
    A('| of which cov_hq | ' + ' | '.join(str(v) for v in hhq) + ' |')
    A('')
    A('- Truck length percentiles (moderate): 5/50/95 = %s m; %s of moderate Trucks are '
      'longer than 14 m.' % ('/'.join(f(x, 2) for x in np.percentile(dx[tm], [5, 50, 95])),
                             pct(float((dx[tm] > 14).mean()), 1)))
    A('- Among the **non-hq** Trucks, %s are > 14 m; among Trucks > 14 m, %s are non-hq.'
      % (pct(float((dx[tm & ~hq] > 14).mean()), 1),
         pct(float((~hq[tm & (dx > 14)]).mean()), 1)))
    A('- The single Truck anchor is **2.66 × 10.76 m**: it sits between the small-truck '
      'mode (~7 m) and the trailer mode (~19 m), so the trailer mode can only reach the '
      'low-quality branch. This is the one place where the training target geometry is '
      'systematically wrong for a whole metric class — and Truck is the weakest class in '
      'the current runs (AP ≈ 35).')
    A('')

    # --------------------------------------------------------- range filter
    A('## 6. Structural drop by the training pipeline')
    A('')
    A('| class | n moderate | dropped by `ObjectRangeFilter` | rate | also outside the anchor grid |')
    A('|---|---|---|---|---|')
    for c in CLASSES:
        v = tr['train_range_filter'][c]
        A('| %s | %d | %d | %s | %d |'
          % (c, v['n_moderate'], v['n_dropped_by_object_range_filter'], pct(v['rate']),
             v['n_dropped_also_out_of_anchor_grid']))
    A('')
    A('Small but real: these GT are scored by the metric and structurally untrainable '
      '(0.0-1.4% per class). Note the anchor grid is slightly **larger** than the filter '
      'box (x to 70.4 m vs 69.12 m, y to ±40 m vs ±39.68 m), so the filter, not the grid, '
      'is the binding constraint for part of this drop (Car 34 filtered vs 13 outside the '
      'grid).')
    A('')

    # ---------------------------------------------------------------- radar
    A('## 7. Radar support stratification (moderate set)')
    A('')
    A('`num_points_in_gt` = returns of the TJ4D 4D-radar cloud inside the GT box (the '
      '`velodyne` files are the 8-feature radar cloud, `radar2depth.py:29`; the count is '
      'computed by the converter after its image-projection filter).')
    A('')
    A('| class | n mod | share radar=0 | cov_any radar=0 | cov_any radar≥1 | cov_hq radar=0 | cov_hq radar≥1 | med radar pts (covered) | med radar pts (uncovered) |')
    A('|---|---|---|---|---|---|---|---|---|')
    for c in CLASSES:
        v = tr['radar_support'][c]
        zz, oo = v['radar0'], v['radar1']
        A('| %s | %d | %s | %s | %s | %s | %s | %s | %s |'
          % (c, v['n_moderate'], pct(v['share_radar0'], 1),
             pct(zz.get('cov_any_rate')) if zz.get('n') else '-',
             pct(oo.get('cov_any_rate')) if oo.get('n') else '-',
             pct(zz.get('cov_hq_rate')) if zz.get('n') else '-',
             pct(oo.get('cov_hq_rate')) if oo.get('n') else '-',
             f(v['median_npts_matched'], 0), f(v['median_npts_uncovered'], 0)))
    A('')
    A('Training-side coverage is **not** radar-gated: radar=0 GT are covered at the same '
      'rate as radar≥1 GT (differences ≤ 0.5 pt except Truck, where the difference is '
      'noise-sized and in the opposite direction to probe 5). Probe 5\'s radar absence '
      'therefore acts on the *feature/score* side, not on target assignment.')
    A('')

    # ------------------------------------------------------------ positives
    A('## 8. Positive / negative overview per frame')
    A('')
    A('| class | frames with GT | mean GT/frame | mean positives/frame | median | p90 | share of the 107,136 anchors positive | frames with GT but 0 positive |')
    A('|---|---|---|---|---|---|---|---|')
    for c in CLASSES:
        v = tr['per_frame_positives'][c]
        A('| %s | %d | %s | %s | %s | %s | %s | %d |'
          % (c, v['frames_with_gt'], f(v['mean_gt_per_frame_with_gt'], 2),
             f(v['mean_pos_per_frame_with_gt'], 1), f(v['median_pos_per_frame_with_gt'], 1),
             f(v['p90_pos_per_frame_with_gt'], 1),
             pct(v['positive_anchor_frac_per_frame'], 4), v['n_frames_zero_pos_with_gt']))
    A('')
    A('Note the inversion for Truck: it has the **most** positive anchors per GT (median '
      '%s) and still the worst coverage. The 10.76 m anchor, when it fits, fits at many '
      'grid positions; when it does not fit, nothing fits. Anchor count per GT is '
      'therefore not a proxy for supervision quality here.'
      % f(tr['coverage']['Truck']['moderate']['nassigned_median'], 0))
    A('')

    # ------------------------------------------------------- rotated check
    A('## 9. Sensitivity: the assigner IoU proxy vs true rotated BEV IoU')
    A('')
    A('The head assigns with `nearest_bev` (axis-aligned footprint, §1.3). Repeating the '
      'same GT-anchor comparison with **true rotated BEV IoU** (`mmcv.box_iou_rotated`, '
      'spatial prefilter is exact via the circumradius bound) shows how much the proxy '
      'inflates coverage. Same frames, same GT, same anchor set, same identity frame — '
      'only the IoU definition changes. This is a labelled sensitivity, **not** the '
      'training 口径.')
    A('')
    A('| class | cov_any (AABB, used) | cov_any (rotated) | cov_hq (AABB, used) | cov_hq (rotated) | rotated IoU med | rotated p10 |')
    A('|---|---|---|---|---|---|---|')
    for c in CLASSES:
        v = tr['rotated_bev_sensitivity'][c]
        g = v['_aabb_vs_rotated_gap']
        m = v['moderate']
        A('| %s | %s | %s | %s | %s | %s | %s |'
          % (c, pct(g['cov_any_aabb']), pct(g['cov_any_rotated']),
             pct(g['cov_hq_aabb']), pct(g['cov_hq_rotated']),
             f(m.get('median')), f(m.get('p10'))))
    A('')
    A('The proxy is loose mostly on the **hq** side (Car −4.7 pt, Truck −3.0 pt) and '
      'nearly exact on `cov_any`. Conclusion: no class hides a large "never assigned" '
      'hole behind the proxy; the proxy mainly overstates how *well* an object is '
      'anchored.')
    A('')

    # ------------------------------------------------------------------ yaw
    A('## 10. Yaw: why the assigner is (almost) insensitive to it')
    A('')
    A('| class | n mod | median residual to nearest 90° | p90 | >20° | >30° | >40° |')
    A('|---|---|---|---|---|---|---|')
    for c in CLASSES:
        v = tr['yaw_residual'][c]
        A('| %s | %d | %s | %s | %s | %s | %s |'
          % (c, v['n'], '%.1f°' % v['median_deg'] if v['median_deg'] is not None else '-',
             '%.1f°' % v['p90_deg'] if v['p90_deg'] is not None else '-',
             pct(v['share_gt_20deg'], 1), pct(v['share_gt_30deg'], 1),
             pct(v['share_gt_40deg'], 1)))
    A('')
    sweep = yaw_sweep_wide({c: tr['yaw_residual'][c]['median_dims'] for c in CLASSES}, sizes)
    A('max anchor IoU vs GT yaw (class anchor dims at the GT center, class median GT '
      'dims, max over the two anchor yaws):')
    A('')
    degs = [r[0] for r in sweep[CLASSES[0]]]
    A('| class | ' + ' | '.join('%d°' % x for x in degs) + ' |')
    A('|---' * (len(degs) + 1) + '|')
    for c in CLASSES:
        A('| %s | %s |' % (c, ' | '.join('%.3f' % v for _, v in sweep[c])))
    A('')
    A('The sweep is **exactly constant in yaw** (0.790 / 0.958 / 0.987 / 0.927 for '
      'Ped/Cyc/Car/Truck): `nearest_bev` only swaps (w,l) on one side of 45° and otherwise '
      'drops the angle, so once the max over the two anchor yaws is taken the training '
      'assignment metric contains **no yaw information at all**. Two consequences:')
    A('')
    A('- The reported coverage cannot be attributed to yaw geometry, and GT yaw is not a '
      'training-side coverage factor for these classes (residual >30°: Ped 4.3%, Cyc 9.9%, '
      'Car 5.8%, Truck 1.3%).')
    A('- The proxy is consequently **optimistic for diagonal objects**: a real rotated IoU '
      '(and the eval) sees the footprint inflation that `nearest_bev` ignores. This is '
      'consistent with the Car hq loss in §9 (−4.7 pt; 5.8% of moderate Car GT have a '
      'yaw residual >30°) and with part of the Truck loss.')
    A('')

    # ------------------------------------------------------------------ val
    if va:
        A('## 11. Consistency check on the val split')
        A('')
        A('| class | train n | train cov_any | train cov_hq | val n | val cov_any | val cov_hq |')
        A('|---|---|---|---|---|---|---|')
        for c in CLASSES:
            a = tr['coverage'][c]['moderate']
            b = va['coverage'][c]['moderate']
            A('| %s | %d | %s | %s | %d | %s | %s |'
              % (c, a['n'], pct(a['cov_any_rate']), pct(a['cov_hq_rate']),
                 b['n'], pct(b['cov_any_rate']) if b.get('n') else '-',
                 pct(b['cov_hq_rate']) if b.get('n') else '-'))
        A('')
        A('Val: %d frames (%d with GT), %d GT. The Truck hq deficit reproduces on val '
          '(same sign, same size), so it is a property of the data + anchor design, not '
          'of the train split.'
          % (va['n_frames'], va['n_frames_with_gt_4cls'], va['n_gt_total']))
        A('')

    # ---------------------------------------------------------- conclusions
    A('## 12. Conclusion, and what this does **not** show')
    A('')
    for line in conclusions(tr):
        A(line)
    A('')
    A('### Unresolved risks / evidence boundaries')
    A('')
    for line in risks(tr):
        A('- ' + line)
    A('')
    out = os.path.join(HERE, 'probe6_pos_coverage.md')
    open(out, 'w').write('\n'.join(L) + '\n')
    print('wrote', out)


def conclusion_line(tr):
    rows = []
    for c in CLASSES:
        v = tr['coverage'][c]['moderate']
        rows.append('%s %s/%s' % (c, pct(v['cov_any_rate'], 1) if v.get('n') else 'n/a',
                                  pct(v['cov_hq_rate'], 1) if v.get('n') else 'n/a'))
    return ('Moderate-set (≤70 m) coverage — cov_any / cov_hq: ' + ', '.join(rows) +
            '. **There is no large training-side positive-sample hole for '
            'Pedestrian/Cyclist/Car (≥99.8% of GT get a positive anchor); the only '
            'systematic gap is Truck: in the identity frame 13.8% of moderate Truck GT '
            'have no anchor at IoU ≥ 0.5 and 2.7% have none at all (≥ min_pos_iou), '
            'driven by the single 10.76 m anchor being undersized for the ~19 m trailer '
            'mode that holds 82.6% of that residue.**')


def conclusions(tr):
    t = tr['coverage']['Truck']['moderate']
    p = tr['coverage']['Pedestrian']['moderate']
    cy = tr['coverage']['Cyclist']['moderate']
    ca = tr['coverage']['Car']['moderate']
    u = tr['uncovered_moderate']
    dec = tr['hq_gap_decomposition']['Truck']
    out = [
        '**1. The probe-5 "score-layer death" is not a training-target hole for '
        'Pedestrian / Cyclist / Car.** cov_any is %s / %s / %s and cov_hq %s / %s / %s '
        'over the whole moderate set, essentially flat across the <20/20-40/>40 m bins '
        '(the only dip is Pedestrian <20 m at 99.28%%, which is exactly the 6 out-of-grid '
        'GT), and the val split reproduces it. Objects of these three classes are, almost without '
        'exception, taught by an anchor whose IoU clears the assignment threshold. '
        'Whatever suppresses their class score at inference happens *after* assignment '
        '(feature separability / radar support / negative dominance), not because the '
        'object was never a positive.'
        % (pct(p['cov_any_rate']), pct(cy['cov_any_rate']), pct(ca['cov_any_rate']),
           pct(p['cov_hq_rate']), pct(cy['cov_hq_rate']), pct(ca['cov_hq_rate'])),
        '',
        '**2. Truck is the real training-side defect, and it is a size defect.** cov_any '
        '%s, cov_hq **%s** (lowest by 13 pt), and %d moderate Truck GT get no positive at '
        'all — of which %d are *inside* the anchor grid, failing purely on IoU. The '
        'decomposition is one-sided: size-blocked %s vs yaw/grid-blocked %s. The '
        'low-quality-only group (n=%d) has median GT length %.1f m against the 10.76 m '
        'anchor, and 82.6%% of non-hq Trucks are longer than 14 m: the single Truck '
        'anchor sits between the ~7 m small-truck mode and the ~19 m trailer mode.'
        % (pct(t['cov_any_rate']), pct(t['cov_hq_rate']),
           u['Truck']['n_uncovered'], u['Truck']['in_grid_low_iou'],
           pct(dec['size_blocked_share']), pct(dec['yaw_or_grid_blocked_share']),
           dec['low_quality_only']['n'], dec['low_quality_only']['median_gt_len']),
        '',
        '**3. Actionable consequence.** The cheapest mechanism-level fix for the weakest '
        'metric class is anchor geometry, not more capacity: add a long-trailer Truck '
        'size (or per-size scales) so the 19 m mode is covered at ≥0.5, and check the '
        'effect on Truck cov_hq before any AP run. Expected ceiling: up to +13.8 pt of '
        'Truck moderate GT moving from low-quality-only to high-quality supervision, and '
        '+2.7 pt from zero- to positive-supervision. This is a *target-side* claim only; '
        'the AP effect has to be measured.',
        '',
        '**4. Two smaller structural leaks** worth knowing but not worth a module: '
        '%d Ped + %d Car moderate GT lie outside the anchor grid (x < 0, beside/behind '
        'the ego, <20 m) and are also deleted by `ObjectRangeFilter` — permanently '
        'unlearnable while still scored; and the `ObjectRangeFilter` drop rate for Truck '
        'is %s.'
        % (u['Pedestrian']['n_uncovered'], u['Car']['n_uncovered'],
           pct(tr['train_range_filter']['Truck']['rate'])),
        '',
        '**5. Coverage is not radar-gated.** radar=0 GT are covered at essentially the '
        'same rate as radar≥1 GT for every class, so probe 5\'s "radar missing ⇒ missed" '
        'path runs through features/scores, not through target assignment.',
        '',
        '**6. The 口径 mismatch is quantified, not hidden.** Assignment uses an '
        'axis-aligned footprint IoU that carries no yaw information at all, while the '
        'metric uses a true rotated BEV IoU × height overlap. Under the true rotated '
        'geometry the same comparison gives cov_any 99.8-100% (Ped/Cyc/Car) and cov_hq '
        '99.1 / 99.7 / 95.1% (Car drops 4.7 pt, Truck 3.0 pt). The qualitative '
        'conclusion is unchanged.',
    ]
    return out


def risks(tr):
    return [
        '**Identity-BDA reference.** Train-time BDA moves GT relative to the fixed '
        'anchor grid (rot ±22.5°, scale ±5%, ±1 m translation, dy-flip 50%), so '
        'per-sample coverage fluctuates around these numbers. §10 shows the yaw part is '
        'irrelevant by construction (the assigner proxy is yaw-invariant); '
        'scale/translation shift '
        'IoU by O(5%) and could move borderline GT across the threshold. A per-iteration '
        'replay of the real 3-frame sequences was not run (cost), so the numbers are the '
        'distributional reference, not a per-step trace.',
        '**Anchor IoU ≠ eval IoU.** The primary numbers are correct *for the training '
        'rule* but they are not a statement about metric IoU; §9 gives the rotated '
        'sensitivity (mmcv rotated BEV IoU, not the eval numba kernel, and without the '
        'height-overlap factor).',
        '**z is ignored by the assigner** (`nearest_bev` drops z) and each class has one '
        'fixed anchor z. A true 3D IoU against anchors is dominated by that fixed-z '
        'offset and was therefore excluded — it would measure anchor z choice, not '
        'whether the object is taught.',
        '**History frames.** `seq_len=3` also runs the loss on history frames; they use '
        'the same assigner and grid, and they are the same unique frames, so the '
        'per-frame coverage argument carries over, but loss weighting between current '
        'and history frames was not audited here.',
        '**Radar count caveat.** `num_points_in_gt` is computed after the converter\'s '
        'image-projection filter, so it is "radar points in box that project into the '
        'image", not the raw in-box count; it also uses the same GT geometry as the '
        'annotation, not the post-BDA geometry.',
        '**Coverage is necessary, not sufficient.** A covered GT can still lose the '
        'score competition; this probe cannot separate "assigned but not learned" from '
        '"learned but out-voted" — that is precisely the probe-5 output-side question, '
        'and the two probes must be read together.',
        '**Truck fix not validated.** The long-trailer anchor recommendation is derived '
        'from target geometry only. Re-running the assigner with a denser Truck size set '
        'would give the exact new cov_hq (cheap, same harness), but the AP effect '
        'requires GPUs and a training run, which this probe does not touch.',
    ]


if __name__ == '__main__':
    main()
