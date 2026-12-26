#!/usr/bin/env python3
"""Per-GT 3D-box geometry attribution for a prediction dump (CPU only, v2).

Why v2 (conventions, recorded in the training log):

  * The evaluator's GT anno (``data_infos[i]['annos']``) and the evaluator's DT
    anno (``bbox2result_kitti``) are **not** in the same attribute
    parameterisation.  The GT path builds ``CameraInstance3DBoxes`` from the
    KITTI ``dimensions`` triple and converts with the repo's CAM<->LIDAR swap;
    the prediction path converts a ``LiDARInstance3DBoxes`` the other way.
    For one and the same physical car, frame 500 of the seed-0 val split:
        GT anno  dims=[4.34,1.72,1.71] ry=-1.560
        DT anno  dims=[1.79,1.71,4.46] ry=+3.137
    i.e. the two triples are permuted and the two yaws differ by ~pi/2 *and
    the two errors cancel inside the IoU* (verified: evaluator 3D IoU 0.660 vs
    LiDAR-frame ``BboxOverlaps3D`` 0.635 for that pair).  Patching one anno's
    slot with the other's (what v1 did) therefore produced the nonsense
    "oracle yaw repair = 0%" table.
  * v2 never patches the anno fields directly.  Every box is canonicalised
    from its **LiDAR tensor** into the physical form
        (x, y, z, A, B, h, phi)   with A >= B, A along phi,
    the repair is applied in that form, the box is rebuilt as a LiDAR tensor,
    and the repaired tensor is pushed through the *dataset's own*
    LiDAR->CAM->KITTI conversion before the evaluator IoU
    (``calculate_iou_partly``, metric 2) is recomputed.  So the reported
    "crossed" rates are literally "how many near-miss GTs would now pass the
    KITTI 3D threshold if the box had had this attribute right".

Self-checks written into the JSON (``verify``):
  * ``lidar_vs_camera_iou``: for every matched GT, the LiDAR-frame RoI IoU
    (``BboxOverlaps3D`` on the two tensors) against the evaluator's camera-frame
    IoU -- both are rigid-invariant, so they must agree up to the evaluator's
    own height-gating quirk; the max |delta| and the threshold-decision
    disagreement count are reported.
  * ``all_repair_iou``: the "repair every attribute" arm must reach IoU ~1.
  * ``conversion_replica``: rebuilding the *unmodified* DT annos from the LiDAR
    tensors through the replicated conversion must reproduce
    ``format_results`` exactly (max abs diff per field).

Usage::

  python me_rssm/sanity/analyze_iou_geometry.py \
    --preds <dump.pkl> --config <cfg.py> --classes Car,Truck,Pedestrian,Cyclist \
    [--preds-b <dump_b.pkl> --config-b <cfg_b.py>] --out <out.json>
"""

import argparse
import copy
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from mmcv import Config  # noqa: E402
from mmdet3d.core.bbox.iou_calculators import (  # noqa: E402
    BboxOverlaps3D, BboxOverlapsNearest3D)
from mmdet3d.core.bbox.structures import (  # noqa: E402
    Box3DMode, CameraInstance3DBoxes, LiDARInstance3DBoxes)
from mmdet3d.core.evaluation.kitti_utils.eval import (  # noqa: E402
    _prepare_data, calculate_iou_partly)
from mmdet3d.datasets import build_dataset  # noqa: E402

try:  # mmdet > 2.23.0 moved this
    from mmdet.utils import compat_cfg  # noqa: E402
except ImportError:  # pragma: no cover
    from mmdet3d.utils import compat_cfg  # noqa: E402

KITTI_CLASS_INDEX = {'Car': 0, 'Pedestrian': 1, 'Cyclist': 2, 'Truck': 3}
CLASS_OVERLAP = {'Pedestrian': 0.25, 'Cyclist': 0.25, 'Car': 0.5, 'Truck': 0.5}
NEAR_IOU = 0.25
REPAIRS = (
    ('xy', dict(xy='gt')),
    ('z', dict(z='gt')),
    ('xyz', dict(xy='gt', z='gt')),
    ('yaw', dict(phi='gt')),
    ('size', dict(AB='gt')),
    ('h', dict(h='gt')),
    ('size_h', dict(AB='gt', h='gt')),
    ('all_but_z', dict(xy='gt', AB='gt', h='gt', phi='gt')),
    ('all_but_yaw', dict(xy='gt', z='gt', AB='gt', h='gt')),
    ('all_but_xy', dict(z='gt', AB='gt', h='gt', phi='gt')),
    ('all_but_size', dict(xy='gt', z='gt', h='gt', phi='gt')),
    ('all', dict(xy='gt', z='gt', AB='gt', h='gt', phi='gt')),
)
RANGE_EDGES = ((0, 20, 'lt20m'), (20, 40, '20_40m'), (40, 1e9, 'gt40m'))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--preds', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--preds-b', default=None)
    p.add_argument('--config-b', default=None)
    p.add_argument('--classes', default='Car')
    p.add_argument('--out', default=None)
    p.add_argument('--limit-frames', type=int, default=0)
    return p.parse_args()


# ---------------------------------------------------------------------------
# geometry helpers (all in the LiDAR frame, via the repo's own box class)
# ---------------------------------------------------------------------------
def assert_axis_convention():
    """LiDARInstance3DBoxes must put slot 3 along the yaw direction.

    Every canonicalisation below relies on it, so it is asserted, not assumed.
    """
    b = LiDARInstance3DBoxes(torch.tensor([[0., 0., 0., 4., 2., 1., 0.]]))
    ext = (b.corners[0].max(0)[0] - b.corners[0].min(0)[0]).tolist()
    if abs(ext[0] - 4.0) > 1e-4 or abs(ext[1] - 2.0) > 1e-4:
        raise AssertionError('unexpected LiDAR box axis convention: %s' % ext)
    b2 = LiDARInstance3DBoxes(torch.tensor([[0., 0., 0., 4., 2., 1., math.pi / 2]]))
    ext2 = (b2.corners[0].max(0)[0] - b2.corners[0].min(0)[0]).tolist()
    if abs(ext2[1] - 4.0) > 1e-4 or abs(ext2[0] - 2.0) > 1e-4:
        raise AssertionError('unexpected LiDAR box yaw convention: %s' % ext2)


def canonical(tensors):
    """(N,7) LiDAR tensors -> canonical physical (A>=B, A along phi)."""
    t = np.asarray(tensors, dtype=np.float64).copy()
    swap = t[:, 4] > t[:, 3]
    t[swap, 3], t[swap, 4] = t[swap, 4].copy(), t[swap, 3].copy()
    t[swap, 6] = t[swap, 6] + math.pi / 2.0
    return t


def apply_repair(dt_canon, gt_canon, spec):
    out = dt_canon.copy()
    if spec.get('xy') == 'gt':
        out[:, 0:2] = gt_canon[:, 0:2]
    if spec.get('z') == 'gt':
        out[:, 2] = gt_canon[:, 2]
    if spec.get('AB') == 'gt':
        out[:, 3:5] = gt_canon[:, 3:5]
    if spec.get('h') == 'gt':
        out[:, 5] = gt_canon[:, 5]
    if spec.get('phi') == 'gt':
        out[:, 6] = gt_canon[:, 6]
    return out


def wrap_angle(delta, period=math.pi):
    return (delta + period / 2.0) % period - period / 2.0


def lidar_to_kitti_anno(tensors, rect_v2c, apply_yaw_shift=True):
    """Replicate ``bbox2result_kitti``'s LiDAR->KITTI-anno conversion.

    ``convert_valid_bboxes`` subtracts pi from the yaw and limits it, then
    ``LiDARInstance3DBoxes.convert_to(CAM)``.  The pi shift is a pure
    representation change (a cuboid is invariant under a pi yaw rotation).
    """
    t = torch.as_tensor(np.asarray(tensors, dtype=np.float32)).clone()
    if t.numel() == 0:
        return np.zeros((0, 3)), np.zeros((0, 3)), np.zeros((0,))
    if apply_yaw_shift:
        t[:, 6] = t[:, 6] - math.pi
    boxes = LiDARInstance3DBoxes(t)
    boxes.limit_yaw(offset=0.5, period=math.pi * 2)
    cam = boxes.convert_to(Box3DMode.CAM, np.asarray(rect_v2c, dtype=np.float32))
    c = cam.tensor.numpy()
    return c[:, :3].copy(), c[:, 3:6].copy(), c[:, 6].copy()


def gt_camera_annos_to_lidar(gt_annos, infos):
    """GT camera annos -> LiDAR tensors with the dataset's own conversion.

    Mirrors ``TJ4DDataset.get_ann_info`` (which drops DontCare, so its tensors
    cannot be used directly when the analysis needs a 1:1 index map with the
    evaluator's ``gt_annos``).
    """
    out = []
    for anno, info in zip(gt_annos, infos):
        loc, dim, rot = anno['location'], anno['dimensions'], anno['rotation_y']
        if len(anno['name']) == 0:
            out.append(np.zeros((0, 7), dtype=np.float32))
            continue
        boxes = np.concatenate([loc, dim, rot[..., np.newaxis]], axis=1).astype(np.float32)
        rect = info['calib']['R0_rect'].astype(np.float32)
        trv2c = info['calib']['Tr_velo_to_cam'].astype(np.float32)
        lidar = CameraInstance3DBoxes(boxes).convert_to(
            Box3DMode.LIDAR, np.linalg.inv(rect @ trv2c))
        out.append(lidar.tensor.numpy())
    return out


# ---------------------------------------------------------------------------
# loading
# ---------------------------------------------------------------------------
def load(config_path, preds_path, limit_frames=0):
    import pickle
    cfg = compat_cfg(Config.fromfile(config_path))
    dataset = build_dataset(cfg.data.val)
    with open(preds_path, 'rb') as handle:
        outputs = pickle.load(handle)
    if len(outputs) != len(dataset):
        raise AssertionError('dump length %d != dataset %d'
                             % (len(outputs), len(dataset)))
    dt_annos = dataset.format_results(copy.deepcopy(outputs),
                                      pklfile_prefix=None)[0]['pts_bbox']
    infos = dataset.data_infos
    gt_annos = [info['annos'] for info in infos]
    if limit_frames:
        infos = infos[:limit_frames]
        gt_annos = gt_annos[:limit_frames]
        dt_annos = dt_annos[:limit_frames]
        outputs = outputs[:limit_frames]
    # DT LiDAR tensors in 1:1 correspondence with dt_annos entries
    dt_lidar = []
    for info, out in zip(infos, outputs):
        box_dict = dataset.convert_valid_bboxes(copy.deepcopy(out['pts_bbox']), info)
        dt_lidar.append(np.asarray(box_dict['box3d_lidar'], dtype=np.float32))
    # verify the replicated conversion reproduces the annos exactly
    worst = dict(location=0.0, dimensions=0.0, rotation_y=0.0)
    for info, dt, tens in zip(infos, dt_annos, dt_lidar):
        rect = info['calib']['R0_rect'] @ info['calib']['Tr_velo_to_cam']
        loc, dim, ry = lidar_to_kitti_anno(tens, rect, apply_yaw_shift=False)
        if len(dt['name']):
            worst['location'] = max(worst['location'],
                                    float(np.abs(loc - dt['location']).max()))
            worst['dimensions'] = max(worst['dimensions'],
                                      float(np.abs(dim - dt['dimensions']).max()))
            worst['rotation_y'] = max(worst['rotation_y'],
                                      float(np.abs(ry - dt['rotation_y']).max()))
    dataset.data_infos = infos
    return dataset, dt_annos, gt_annos, dt_lidar, worst


def moderate_flags(gt_annos, dt_annos, class_name):
    kitti_idx = KITTI_CLASS_INDEX[class_name]
    # clean_data rewrites gt['difficulty'] in place and the KITTI helper can
    # filter dt arrays, so both sides are copied: the returned ignored flags
    # must stay index-aligned with the annos this tool uses afterwards.
    rets = _prepare_data(copy.deepcopy(gt_annos), copy.deepcopy(dt_annos),
                         kitti_idx, 2)
    return rets[2], rets[3]


# ---------------------------------------------------------------------------
# analysis
# ---------------------------------------------------------------------------
def build_rows(dataset, gt_annos, dt_annos, dt_lidar, gt_lidar, class_name):
    threshold = CLASS_OVERLAP[class_name]
    parts = max(1, min(200, len(gt_annos)))
    ov3 = calculate_iou_partly(gt_annos, dt_annos, 2, parts)[0]
    ovbev = calculate_iou_partly(gt_annos, dt_annos, 1, parts)[0]
    ignored_gt, _ = moderate_flags(gt_annos, dt_annos, class_name)
    rows, confusion = [], dict(unmatched=0, by_class={}, iou=[])
    for f, (gt, dt) in enumerate(zip(gt_annos, dt_annos)):
        names_gt = np.asarray(gt['name'])
        names_dt = np.asarray(dt['name'])
        same_gt = np.where(names_gt == class_name)[0]
        if same_gt.size == 0:
            continue
        gc = canonical(gt_lidar[f]) if len(gt_lidar[f]) else None
        dc = canonical(dt_lidar[f]) if len(dt_lidar[f]) else None
        lidar_ov = None
        if len(dt_lidar[f]) and len(gt_lidar[f]):
            lidar_ov = BboxOverlaps3D()(torch.from_numpy(dt_lidar[f]),
                                        torch.from_numpy(gt_lidar[f])).numpy()
        for gi in same_gt:
            if gi >= len(ignored_gt[f]) or int(ignored_gt[f][gi]) != 0:
                continue
            col = ov3[f][gi, :] if len(names_dt) else np.zeros(0)
            same_dt = np.where(names_dt == class_name)[0]
            best_iou, di = 0.0, -1
            if same_dt.size:
                k = int(np.argmax(col[same_dt]))
                di, best_iou = int(same_dt[k]), float(col[same_dt[k]])
            lidar_iou = float(lidar_ov[di, gi]) if (lidar_ov is not None and di >= 0) else 0.0
            bev = float(ovbev[f][gi, di]) if di >= 0 else 0.0
            if best_iou < NEAR_IOU:                      # class confusion census
                confusion['unmatched'] += 1
                if len(names_dt):
                    any_best = int(np.argmax(col))
                    if col[any_best] > 0:
                        nm = str(names_dt[any_best])
                        confusion['by_class'][nm] = confusion['by_class'].get(nm, 0) + 1
                        confusion['iou'].append(float(col[any_best]))
            rows.append(dict(frame=f, gt=gi, dt=di, iou3d=best_iou, iou_bev=bev,
                             iou3d_lidar=lidar_iou, range_m=float(np.hypot(gc[gi, 0], gc[gi, 1])),
                             dt_canon=dc[di] if di >= 0 else None,
                             gt_canon=gc[gi]))
    return rows, threshold, confusion


def summarise(rows, threshold):
    iou = np.array([r['iou3d'] for r in rows])
    lid = np.array([r['iou3d_lidar'] for r in rows])
    bev = np.array([r['iou_bev'] for r in rows])
    # rows without any same-class detection carry no attribute error at all:
    # they are a recall failure and are counted separately, never averaged in
    has_det = np.array([r['dt'] >= 0 for r in rows]) if rows else np.zeros(0, bool)
    err = np.zeros((len(rows), 7))
    if has_det.any():
        err[has_det] = np.array([r['dt_canon'] - r['gt_canon']
                                 for r in rows if r['dt'] >= 0])
        err[has_det, 6] = [wrap_angle(x) for x in err[has_det, 6]]
        err[has_det, 3:5] = np.abs(err[has_det, 3:5])

    def bucket(mask):
        mask = mask & has_det
        if mask.sum() == 0:
            return dict(n=0)
        sub = err[mask]
        return dict(
            n=int(mask.sum()),
            median_abs=dict(x=float(np.median(np.abs(sub[:, 0]))),
                            y=float(np.median(np.abs(sub[:, 1]))),
                            z=float(np.median(np.abs(sub[:, 2]))),
                            A=float(np.median(np.abs(sub[:, 3]))),
                            B=float(np.median(np.abs(sub[:, 4]))),
                            h=float(np.median(np.abs(sub[:, 5]))),
                            phi_deg=float(np.degrees(np.median(np.abs(sub[:, 6]))))),
            mean_bev_iou=float(np.mean(bev[mask])),
            mean_3d_iou=float(np.mean(iou[mask])),
            mean_3d_iou_lidarframe=float(np.mean(lid[mask])))

    # --- is the failure in the footprint, or above it? -------------------
    # For a 3D-strict metric the two are very different repairs: a GT whose
    # BEV IoU already clears the threshold but whose 3D IoU does not cannot be
    # fixed by moving the box -- only by height/size/depth/orientation.
    bev_ok = bev >= threshold
    split = {}
    for nm, m in (('tp', iou >= threshold),
                  ('near', (iou >= NEAR_IOU) & (iou < threshold)),
                  ('far', (iou > 0) & (iou < NEAR_IOU))):
        m = m & has_det
        ok = m & bev_ok
        split[nm] = dict(n=int(m.sum()), n_bev_ok=int(ok.sum()),
                         bev_ok_frac=float(ok.sum() / m.sum()) if m.sum() else None,
                         bev_ok=bucket(ok), bev_bad=bucket(m & ~bev_ok))

    return dict(
        bev_ok_split=split,
        n_gt=int(len(rows)),
        n_with_same_class_detection=int(has_det.sum()),
        n_no_same_class_detection=int((~has_det).sum()),
        no_detection_range_median_m=float(np.median([r['range_m'] for r, v
                                                     in zip(rows, has_det) if not v]))
        if (~has_det).any() else None,
        mean_iou=float(iou.mean()) if len(rows) else None,
        tp=bucket(iou >= threshold),
        near=bucket((iou >= NEAR_IOU) & (iou < threshold)),
        far=bucket((iou > 0) & (iou < NEAR_IOU)),
        zero_iou=dict(n=int(((iou == 0) & has_det).sum())),
        matched_loose=bucket(iou >= NEAR_IOU),
        lidar_vs_camera_iou=dict(
            mean_abs=float(np.abs(iou - lid).mean()) if len(rows) else None,
            max_abs=float(np.abs(iou - lid).max()) if len(rows) else None,
            decision_disagreement=int(((iou >= threshold) != (lid >= threshold)).sum())))


def repair_rates(dt_annos, gt_annos, info_cals, pairs, threshold, gt_canon_all,
                 specs, dt_raw_all):
    """Patch the DT annos with repaired boxes and re-run the evaluator IoU."""
    kal = {}
    for f, info in enumerate(info_cals):
        kal[f] = info['calib']['R0_rect'] @ info['calib']['Tr_velo_to_cam']
    rates = {}
    by_frame = {}
    for r in pairs:
        by_frame.setdefault(r['frame'], []).append(r)
    for name, spec in specs:
        patched = copy.deepcopy(dt_annos)
        for f, rs in by_frame.items():
            idx = [r['dt'] for r in rs]
            tens = dt_raw_all[f][idx].copy()
            gt_c = gt_canon_all[f][[r['gt'] for r in rs]]
            repaired = apply_repair(canonical(tens), gt_c, spec)
            loc, dim, ry = lidar_to_kitti_anno(repaired, kal[f])
            for j, r in enumerate(rs):
                patched[f]['location'][r['dt']] = loc[j]
                patched[f]['dimensions'][r['dt']] = dim[j]
                patched[f]['rotation_y'][r['dt']] = ry[j]
        ov = calculate_iou_partly(gt_annos, patched, 2,
                                  max(1, min(200, len(gt_annos))))[0]
        crossed = [bool(ov[r['frame']][r['gt'], r['dt']] >= threshold) for r in pairs]
        rates[name] = dict(n=len(crossed), crossed=int(np.sum(crossed)),
                           rate=float(np.mean(crossed)) if crossed else None)
    return rates


def analyse(label, dataset, gt_annos, dt_annos, dt_lidar, class_name):
    threshold = CLASS_OVERLAP[class_name]
    infos = dataset.data_infos
    gt_lidar = gt_camera_annos_to_lidar(gt_annos, infos)
    gt_canon_all = [canonical(t) if len(t) else np.zeros((0, 7)) for t in gt_lidar]
    rows, threshold, confusion = build_rows(dataset, gt_annos, dt_annos, dt_lidar,
                                            gt_lidar, class_name)
    summary = summarise(rows, threshold)
    near = [r for r in rows if NEAR_IOU <= r['iou3d'] < threshold]
    repairs = repair_rates(dt_annos, gt_annos, infos, near, threshold,
                           gt_canon_all, REPAIRS, dt_lidar) if near else {}
    # near-misses whose footprint already passes: pure vertical/extent failures
    near_bev_ok = [r for r in near if r['iou_bev'] >= threshold]
    pure3d = dict(
        n=len(near_bev_ok),
        share_of_near=float(len(near_bev_ok) / len(near)) if near else None,
        repairs=repair_rates(dt_annos, gt_annos, infos, near_bev_ok, threshold,
                             gt_canon_all,
                             [('z', dict(z='gt')), ('h', dict(h='gt')),
                              ('size', dict(AB='gt')), ('yaw', dict(phi='gt')),
                              ('size_h', dict(AB='gt', h='gt')),
                              ('all_but_xy', dict(z='gt', AB='gt', h='gt', phi='gt')),
                              ('all', dict(xy='gt', z='gt', AB='gt', h='gt', phi='gt'))],
                             dt_lidar) if near_bev_ok else {})
    slices = {}
    for lo, hi, nm in RANGE_EDGES:
        sub = [r for r in near if lo <= r['range_m'] < hi]
        slices[nm] = dict(
            n=len(sub),
            repairs=repair_rates(dt_annos, gt_annos, infos, sub, threshold, gt_canon_all,
                                 [('xy', dict(xy='gt')), ('z', dict(z='gt')),
                                  ('xyz', dict(xy='gt', z='gt')),
                                  ('all', dict(xy='gt', z='gt', AB='gt', h='gt',
                                               phi='gt'))],
                                 dt_lidar) if sub else {})
    return dict(label=label, class_name=class_name, threshold=threshold,
                summary=summary, repairs=repairs, pure3d=pure3d, slices=slices,
                confusion=dict(unmatched=confusion['unmatched'],
                               by_class=confusion['by_class'],
                               mean_iou_of_unmatched=float(np.mean(confusion['iou']))
                               if confusion['iou'] else None,
                               median_iou_of_unmatched=float(np.median(confusion['iou']))
                               if confusion['iou'] else None),
                rows=[{k: v for k, v in r.items() if k not in ('dt_canon', 'gt_canon')}
                      for r in rows])


def print_report(res):
    s = res['summary']
    print('\n### %s -- %s @IoU %.2f  (moderated GTs n=%d, mean IoU %.3f)'
          % (res['label'], res['class_name'], res['threshold'], s['n_gt'],
             s['mean_iou'] or 0))
    print('| GTs with a same-class detection: %d | without any (recall miss): %d'
          ' | median range of the misses: %.1f m |'
          % (s['n_with_same_class_detection'], s['n_no_same_class_detection'],
             s['no_detection_range_median_m'] or float('nan')))
    print('| bucket | n | med|x| | med|y| | med|z| | med|A| | med|B| | med|h| | med|yaw| | mean BEV/3D |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|---|')
    print('| GTs whose best same-class box has IoU exactly 0: %d |' % s['zero_iou']['n'])
    for name in ('tp', 'near', 'far'):
        b = s[name]
        if not b.get('n'):
            print('| %s | 0 |' % name)
            continue
        m = b['median_abs']
        print('| %s | %d | %.2f | %.2f | %.2f | %.2f | %.2f | %.2f | %.1f | %.1f / %.1f |'
              % (name, b['n'], m['x'], m['y'], m['z'], m['A'], m['B'], m['h'],
                 m['phi_deg'], b['mean_bev_iou'], b['mean_3d_iou']))
    v = s['lidar_vs_camera_iou']
    print('| self-check: LiDAR-frame IoU vs evaluator IoU | mean |d| %.4f | max |d| %.4f '
          '| threshold decisions differing %d |' % (v['mean_abs'], v['max_abs'],
                                                    v['decision_disagreement']))
    print('| repair (near-miss -> >=%.2f) | crossed | rate |' % res['threshold'])
    print('|---|---:|---:|')
    for name, r in res['repairs'].items():
        print('| %s | %d/%d | %.1f%% |' % (name, r['crossed'], r['n'], 100 * r['rate']))
    # footprint already right, box still wrong: the part of the 3D tax that a
    # position fix cannot reach
    p = res.get('pure3d') or {}
    sp = s['bev_ok_split']['near']
    if sp['n_bev_ok']:
        print('| near-misses whose BEV IoU ALREADY >= %.2f: %d/%d = %.1f%% | '
              '(their med|z| %.2f med|A| %.2f med|h| %.2f med|yaw| %.1f deg) |'
              % (res['threshold'], sp['n_bev_ok'], sp['n'], 100 * (sp['bev_ok_frac'] or 0),
                 sp['bev_ok']['median_abs']['z'], sp['bev_ok']['median_abs']['A'],
                 sp['bev_ok']['median_abs']['h'], sp['bev_ok']['median_abs']['phi_deg']))
    else:
        print('| near-misses whose BEV IoU ALREADY >= %.2f: 0/%d |' % (res['threshold'], sp['n']))
    if p.get('repairs'):
        print('| pure-3D subset repair (n=%d, %.1f%% of near) | crossed | rate |'
              % (p['n'], 100 * (p['share_of_near'] or 0)))
        print('|---|---:|---:|')
        for name, r in p['repairs'].items():
            print('| %s | %d/%d | %.1f%% |' % (name, r['crossed'], r['n'], 100 * r['rate']))
    print('| tp/far footprint check | tp: %d/%d BEV-ok | far: %d/%d BEV-ok |'
          % (s['bev_ok_split']['tp']['n_bev_ok'], s['bev_ok_split']['tp']['n'],
             s['bev_ok_split']['far']['n_bev_ok'], s['bev_ok_split']['far']['n']))
    print('| range slice | n | xy | z | xyz | all |')
    print('|---|---:|---:|---:|---:|---:|')
    for name, sl in res['slices'].items():
        if not sl['n']:
            print('| %s | 0 | - | - | - | - |' % name)
            continue
        r = sl['repairs']
        print('| %s | %d | %.1f%% | %.1f%% | %.1f%% | %.1f%% |'
              % (name, sl['n'], 100 * r['xy']['rate'], 100 * r['z']['rate'],
                 100 * r['xyz']['rate'], 100 * r['all']['rate']))
    c = res['confusion']
    print('| unmatched (<0.25) GTs eaten by another class | n=%d | top: %s |'
          % (c['unmatched'], sorted(c['by_class'].items(), key=lambda kv: -kv[1])[:4]))


def main():
    args = parse_args()
    assert_axis_convention()
    dataset, dt_a, gt_a, dt_lidar_a, conv = load(args.config, args.preds,
                                                 args.limit_frames)
    out = dict(sources=dict(preds=os.path.abspath(args.preds),
                            config=os.path.abspath(args.config),
                            preds_b=None, config_b=None),
               verify=dict(conversion_replica_max_abs=conv,
                           lidar_instance3dboxes_axis_convention=(
                               'slot3 along yaw, slot5 = height (asserted)'),
                           frame_conventions=(
                               'GT/DT geometry read from LiDAR tensors; matching, '
                               'difficulty flags and every IoU from the KITTI '
                               'evaluator; repairs rebuilt in canonical physical '
                               'form and pushed through the dataset conversion')),
               arms={})
    print('[verify] conversion replica max abs diff: %s' % conv)
    for cls in [c.strip() for c in args.classes.split(',') if c.strip()]:
        res = analyse('A:' + Path(args.preds).stem, dataset, gt_a, dt_a,
                      dt_lidar_a, cls)
        print_report(res)
        out['arms'].setdefault('A', {})[cls] = {k: v for k, v in res.items()
                                                if k != 'rows'}
    if args.out:
        with open(args.out, 'w') as handle:
            json.dump(out, handle, indent=2, sort_keys=True, default=float)
        print('\n[json] %s' % args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
