#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Probe 6 -- training-set positive-sample coverage (CPU only, read-only).

Pre-registered protocol: PROTOCOL.md in this directory (written before running).
Every rule (difficulty, anchors, assigner thresholds, GT convention) is taken from
repo code in the snapshot; see the line citations in PROTOCOL.md and the
``preflight`` block of the emitted JSON, re-asserted at run time.

Runs the head's own anchor generator and the config's own MaxIoUAssigner objects on
the identity-BDA (test-time) geometry of every unique training frame, and records for
every GT of the four metric classes whether it received >=1 positive anchor.

No GPU, no torch.cuda, no training, writes only inside this directory.
"""
import argparse
import collections
import inspect
import json
import os
import sys
import time

SNAP = '/data/lurui/source/r4det_laca_sgcb_20261105'
CFG_REL = 'configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'
BASE_CFG_REL = 'configs/r4det/TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py'
TRAIN_PKL = os.path.join(SNAP, 'data/TJ4D/TJ4D_infos_train.pkl')
VAL_PKL = os.path.join(SNAP, 'data/TJ4D/TJ4D_infos_val.pkl')

sys.path.insert(0, SNAP)
os.chdir(SNAP)  # required: the config reads os.getcwd() to load its _base_ config

import numpy as np                                    # noqa: E402
import torch                                          # noqa: E402
from mmcv import Config                               # noqa: E402
from mmdet.core import build_assigner                 # noqa: E402
from mmdet.core.bbox.assigners import MaxIoUAssigner  # noqa: E402
from mmcv.ops import box_iou_rotated                         # noqa: E402
from mmdet3d.core import (Box3DMode, build_prior_generator)  # noqa: E402
from mmdet3d.core.bbox.structures import CameraInstance3DBoxes  # noqa: E402
from mmdet3d.core.evaluation.kitti_utils.eval import clean_data  # noqa: E402
from mmdet3d.datasets import TJ4DDataset              # noqa: E402

# eval-side class -> clean_data() index.  eval.py:31 CLASS_NAMES is
# ['car','pedestrian','cyclist','truck'] while eval.py:714 class_to_name is
# {0:'Car',1:'Pedestrian',2:'Cyclist',3:'Truck'}; do_eval passes those ids into
# clean_data, so this mapping is the repo's own, not ours.
EVAL_CLS_INDEX = {'Car': 0, 'Pedestrian': 1, 'Cyclist': 2, 'Truck': 3}
DIFF_NAMES = {0: 'easy', 1: 'moderate', 2: 'hard'}


def now():
    return time.strftime('%Y-%m-%d %H:%M:%S')


def git_commit(path):
    import subprocess
    try:
        out = subprocess.check_output(['git', '-C', path, 'rev-parse', 'HEAD'],
                                      stderr=subprocess.DEVNULL)
        return out.decode().strip()
    except Exception:
        return None


def build_everything():
    cfg = Config.fromfile(os.path.join(SNAP, CFG_REL))
    base_cfg = Config.fromfile(os.path.join(SNAP, BASE_CFG_REL))
    class_names = list(cfg.class_names)                 # ['Pedestrian','Cyclist','Car','Truck']
    head_cfg = cfg.model.pts_bbox_head
    anchor_gen = build_prior_generator(head_cfg.anchor_generator)
    featmap = (cfg.bev_h_, cfg.bev_w_)
    anchor_tensor = anchor_gen.grid_anchors([featmap], device='cpu')[0]
    # layout [1, H, W, num_sizes, num_rot, 7] (anchor_3d_generator.py:203-215);
    # train_mixins.py:139 slices anchors[..., i, :, :] for assigner i.
    assert anchor_tensor.dim() == 6, anchor_tensor.shape
    n_sizes = anchor_tensor.size(3)
    n_rots = anchor_tensor.size(4)
    assert n_sizes == len(class_names) == 4, (n_sizes, class_names)
    anchors_per_class = []
    for i in range(n_sizes):
        a = anchor_tensor[..., i, :, :].reshape(-1, 7).contiguous()
        anchors_per_class.append(a)
    assigner_cfgs = cfg.model.train_cfg.pts.assigner
    assert len(assigner_cfgs) == 4
    assigners = [build_assigner(c) for c in assigner_cfgs]
    for asg in assigners:
        assert isinstance(asg, MaxIoUAssigner)
    return dict(cfg=cfg, base_cfg=base_cfg, class_names=class_names,
                anchor_gen=anchor_gen, featmap=featmap,
                anchor_tensor=anchor_tensor,
                anchors_per_class=anchors_per_class, assigners=assigners,
                n_sizes=n_sizes, n_rots=n_rots)


def build_dataset(ann_file):
    return TJ4DDataset(
        data_root=os.path.join(SNAP, 'data/TJ4D/'),
        ann_file=ann_file,
        split='training',
        modality=dict(use_lidar=True, use_camera=True),
        classes=('Pedestrian', 'Cyclist', 'Car', 'Truck'),
        box_type_3d='LiDAR',
        filter_empty_gt=True,
        test_mode=True,     # test_mode only affects prepare_*; get_ann_info is shared
        seq_len=3)


EMPTY_DT = {'name': np.array([], dtype='<U16'), 'bbox': np.zeros((0, 4), np.float32)}


def frame_records(ds, idx, class_names):
    """Return per-GT records for one frame, using only repo code for the rules."""
    info = ds.data_infos[idx]
    annos = info['annos']
    names = annos['name']
    # DontCare handling identical to TJ4DDataset.get_ann_info / remove_dontcare.
    keep = np.where(names != 'DontCare')[0]
    ann = ds.get_ann_info(idx)                      # repo's own CAM->LiDAR conversion
    gt_labels = np.asarray(ann['gt_labels_3d'])     # dataset CLASSES order; -1 = Other
    gt_tensor = np.asarray(ann['gt_bboxes_3d'].tensor, dtype=np.float32)  # (x,y,z,dx,dy,dz,ry)
    assert len(gt_labels) == len(keep), (len(gt_labels), len(keep))

    # camera-frame 3D range, exactly as eval.py:47-57 computes it
    loc = annos['location'][keep].astype(np.float64)
    rng = np.sqrt((loc ** 2).sum(axis=1))
    npts = annos['num_points_in_gt'][keep].astype(np.int64)
    stored_diff = annos['difficulty'][keep].astype(np.int64)

    # --- difficulty via the repo's own clean_data (eval.py:29-115) ---
    base_anno = dict(
        name=np.asarray(names)[keep],
        bbox=np.asarray(annos['bbox'])[keep].astype(np.float32),
        location=loc,
        difficulty=stored_diff.copy(),
        num_points_in_gt=npts,
        truncated=np.asarray(annos['truncated'])[keep],
        occluded=np.asarray(annos['occluded'])[keep],
    )
    diff_eval = {}
    ignored_by_class = {}
    n_valid = {}
    for cname in class_names:
        work = dict(base_anno)          # clean_data mutates 'difficulty' in place
        work['difficulty'] = base_anno['difficulty'].copy()
        nv, ignored_gt, _, _ = clean_data(work, EMPTY_DT, EVAL_CLS_INDEX[cname], 1)
        diff_eval[cname] = work['difficulty'].copy()
        ignored_by_class[cname] = np.asarray(ignored_gt)
        n_valid[cname] = nv
    # all four calls apply the same idempotent distance map; cross-check equality
    ref = diff_eval[class_names[0]]
    for cname in class_names[1:]:
        assert np.array_equal(ref, diff_eval[cname])
    diff = ref

    bevs = _in_range_bev(gt_tensor, (0.0, -39.68, 69.12, 39.68))
    rel_yaw = _rel_yaw_deg(gt_tensor[:, 6])
    x = gt_tensor[:, 0]
    y = gt_tensor[:, 1]
    in_grid = (x >= 0.0) & (x <= 70.4) & (np.abs(y) <= 40.0)

    recs = []
    rec_by_key = {}
    for i in range(len(gt_labels)):
        lab = int(gt_labels[i])
        if lab < 0:
            continue                      # 'Other' -> label -1 -> never a positive target
        r = dict(
            frame=int(idx), cls=class_names[lab], gt=int(i), diff=int(diff[i]),
            stored_diff=int(stored_diff[i]), dist=float(rng[i]), npts=int(npts[i]),
            in_range=bool(bevs[i]), in_grid=bool(in_grid[i]),
            rel_yaw=float(rel_yaw[i]),
            dx=float(gt_tensor[i, 3]), dy=float(gt_tensor[i, 4]),
            dz=float(gt_tensor[i, 5]), yaw=float(gt_tensor[i, 6]))
        recs.append(r)
        rec_by_key[(class_names[lab], int(i))] = r
    # cross-check: ignored==0 must be exactly (class match & moderate membership)
    for cname in class_names:
        expect = (np.asarray(names)[keep] == cname) & (diff <= 1)
        got = ignored_by_class[cname] == 0
        assert np.array_equal(expect, got), (idx, cname)
        assert n_valid[cname] == int(expect.sum())

    # --- assignment for every class present in this frame ---
    per_frame_pos = {}
    per_gt_assign = []
    for ci, cname in enumerate(class_names):
        sel = np.where(gt_labels == ci)[0]
        asg = ASSIGNERS[ci]
        anchors = ANCHORS[ci]
        if len(sel) == 0:
            per_frame_pos[cname] = 0
            continue
        gt = torch.as_tensor(gt_tensor[sel])
        labels = torch.full((len(sel),), ci, dtype=torch.long)
        with torch.no_grad():
            overlaps = asg.iou_calculator(gt, anchors)        # (k, 107136)
            res = asg.assign_wrt_overlaps(overlaps, labels)    # same math as assign()
        mx = overlaps.max(dim=1).values
        n_ge_pos = (overlaps >= asg.pos_iou_thr).sum(dim=1)
        n_ge_min = (overlaps >= asg.min_pos_iou).sum(dim=1)
        assigned = res.gt_inds
        per_frame_pos[cname] = int((assigned > 0).sum().item())
        ax, ay, az = SIZE_TRIPLES[ci]
        centers = anchors[:, :2]
        for j, gi in enumerate(sel):
            n_asg = int((assigned == (j + 1)).sum().item())
            pos_idx = (assigned == (j + 1)).nonzero(as_tuple=False).squeeze(1)
            if pos_idx.numel():
                d = torch.norm(centers[pos_idx] - gt[j, :2], dim=1)
                min_pos_dist = float(d.min())
                n_pos_3m = int((d <= 3.0).sum().item())
            else:
                min_pos_dist = None
                n_pos_3m = 0
            # Isolate the SIZE mismatch: class anchor dims centred on the GT and rotated to
            # the *equivalent* yaw.  Anchor dims are (dx=width, dy=length) while the GT
            # tensor stores (dx=length, dy=width), so the matching orientation is
            # gt_yaw + pi/2 (the same 90-deg relabelling that makes the two-rotation
            # anchor set cover both axes).  At the same yaw the two boxes would be
            # crossed and the number would be meaningless (~0.25 for every class).
            ideal = torch.tensor([[float(gt[j, 0]), float(gt[j, 1]), float(gt[j, 2]),
                                   ax, ay, az, float(gt[j, 6]) + np.pi / 2.0]])
            with torch.no_grad():
                iou_ideal = float(asg.iou_calculator(gt[j:j + 1], ideal)[0, 0])
            rot_bev = _rotated_bev_max_iou(
                ci, gt[j][[0, 1, 3, 4, 6]].contiguous())
            a = dict(
                frame=int(idx), cls=cname, gt=int(gi), max_iou_rotbev=rot_bev,
                max_iou=float(mx[j]), n_ge_pos=int(n_ge_pos[j]),
                n_ge_min=int(n_ge_min[j]), n_assigned=n_asg,
                min_pos_dist=min_pos_dist, n_pos_3m=n_pos_3m, iou_ideal=iou_ideal,
                pos_iou_thr=float(asg.pos_iou_thr), min_pos_iou=float(asg.min_pos_iou))
            per_gt_assign.append(a)
            rec_by_key[(cname, int(gi))].update(
                max_iou=a['max_iou'], n_ge_pos=a['n_ge_pos'], n_ge_min=a['n_ge_min'],
                n_assigned=a['n_assigned'], min_pos_dist=a['min_pos_dist'],
                n_pos_3m=a['n_pos_3m'], iou_ideal=a['iou_ideal'],
                max_iou_rotbev=a['max_iou_rotbev'])
    return recs, per_gt_assign, per_frame_pos


def _rotated_bev_max_iou(ci, gt_bev):
    """Exact max true rotated BEV IoU against the class anchors (spatial prefilter).

    An anchor can only intersect a GT if their center distance is <= the sum of the
    two circumradii, so restricting to that subset is exact (not an approximation).
    Used ONLY for the labelled sensitivity; the primary numbers stay on the head's
    own assigner IoU (see PROTOCOL.md ).
    """
    centers, radius, anc_bev = SEN[ci]
    d = torch.norm(centers - gt_bev[None, :2], dim=1)
    cand = (d <= radius + 0.5 * float(torch.sqrt(gt_bev[2] ** 2 + gt_bev[3] ** 2)) + 1e-6)
    idx = cand.nonzero(as_tuple=False).squeeze(1)
    if idx.numel() == 0:
        return 0.0
    return float(box_iou_rotated(gt_bev[None], anc_bev[idx], aligned=False).max())


def _in_range_bev(boxes, bev_range):
    """ObjectRangeFilter.test: LiDARInstance3DBoxes.in_range_bev, strict >/< on center."""
    x, y = boxes[:, 0], boxes[:, 1]
    return (x > bev_range[0]) & (y > bev_range[1]) & (x < bev_range[2]) & (y < bev_range[3])


def _rel_yaw_deg(yaw):
    """Residual to the nearest multiple of 90 deg, in [0, 45] deg."""
    r = (np.asarray(yaw, dtype=np.float64) + np.pi / 4.0) % (np.pi / 2.0) - np.pi / 4.0
    return np.abs(np.degrees(r))


ANCHORS = None
ASSIGNERS = None
SIZE_TRIPLES = None   # per-class anchor (dx, dy, dz) triple
SEN = None            # per-class (bev_centers, radius, bev5) for the rotated-IoU sensitivity


def run_split(ds, split_name, limit=None):
    n = len(ds)
    if limit:
        n = min(n, limit)
    recs = []
    assigns = []
    frame_stats = collections.defaultdict(list)
    frame_gt_counts = collections.defaultdict(list)
    n_frames_with_gt = 0
    t0 = time.time()
    for idx in range(n):
        r, a, pos = frame_records(ds, idx, CLASS_NAMES)
        if r or a:
            n_frames_with_gt += 1
        recs.extend(r)
        assigns.extend(a)
        for cname, v in pos.items():
            frame_stats[cname].append(v)
        for ci, cname in enumerate(CLASS_NAMES):
            frame_gt_counts[cname].append(sum(1 for x in r if x['cls'] == cname))
        if (idx + 1) % 500 == 0 or idx + 1 == n:
            print('[%s] %d/%d frames  %.1fs' % (split_name, idx + 1, n, time.time() - t0),
                  flush=True)
    return recs, assigns, frame_stats, frame_gt_counts, n_frames_with_gt, n


def to_arrays(recs, assigns):
    f = lambda k, dt: np.array([r[k] for r in recs], dtype=dt)
    A = dict(
        frame=f('frame', np.int64), cls=np.array([r['cls'] for r in recs], dtype=object),
        diff=f('diff', np.int64), dist=f('dist', np.float64), npts=f('npts', np.int64),
        in_range=f('in_range', bool), in_grid=f('in_grid', bool),
        rel_yaw=f('rel_yaw', np.float64), dx=f('dx', np.float64), dy=f('dy', np.float64),
        dz=f('dz', np.float64), yaw=f('yaw', np.float64),
        max_iou=f('max_iou', np.float64), n_ge_pos=f('n_ge_pos', np.int64),
        n_ge_min=f('n_ge_min', np.int64), n_assigned=f('n_assigned', np.int64),
        min_pos_dist=np.array([np.nan if r['min_pos_dist'] is None else r['min_pos_dist']
                               for r in recs], dtype=np.float64),
        n_pos_3m=f('n_pos_3m', np.int64), iou_ideal=f('iou_ideal', np.float64),
        max_iou_rotbev=f('max_iou_rotbev', np.float64),
    )
    return A


def stats_block(A, mask, min_pos_iou, pos_iou_thr):
    n = int(mask.sum())
    if n == 0:
        return dict(n=0)
    mx = A['max_iou'][mask]
    na = A['n_assigned'][mask]
    mg = A['n_ge_min'][mask]
    gp = A['n_ge_pos'][mask]
    any_cov = (na >= 1) | (mg >= 1)      # both reported; equal by construction
    hq = (mx >= pos_iou_thr) | (gp >= 1)
    return dict(
        n=n,
        cov_any=int(any_cov.sum()), cov_any_rate=float(any_cov.mean()),
        cov_hq=int(hq.sum()), cov_hq_rate=float(hq.mean()),
        cov_any_via_nassigned=int((na >= 1).sum()),
        max_iou_mean=float(mx.mean()), max_iou_median=float(np.median(mx)),
        max_iou_p10=float(np.percentile(mx, 10)), max_iou_p90=float(np.percentile(mx, 90)),
        nassigned_mean=float(na.mean()), nassigned_median=float(np.median(na)),
        nassigned_p90=float(np.percentile(na, 90)),
        share_single_anchor=float((na == 1).mean()),
        share_ge2_anchor=float((na >= 2).mean()),
        share_maxiou_lt_minpos=float((mx < min_pos_iou).mean()),
        share_minpos_le_maxiou_lt_pos=float(
            ((mx >= min_pos_iou) & (mx < pos_iou_thr)).mean()),
        min_pos_dist_median=float(np.nanmedian(A['min_pos_dist'][mask]))
        if np.isfinite(A['min_pos_dist'][mask]).any() else None,
        share_min_pos_dist_gt3=float(np.nanmean(
            A['min_pos_dist'][mask] > 3.0)) if np.isfinite(
                A['min_pos_dist'][mask]).any() else None)


def dist_bin(d):
    if d < 20:
        return '<20'
    if d <= 40:
        return '20-40'
    return '>40'


BIN_ORDER = ['<20', '20-40', '>40']


def bin_mask(dist_arr, b):
    """Boolean mask of a distance array falling in bin b (dtype-safe when empty)."""
    return np.array([dist_bin(v) == b for v in np.asarray(dist_arr)], dtype=bool)


def aggregate(A, split_name, class_names, min_pos, pos_thr, frame_stats,
              frame_gt_counts, n_frames_with_gt, n_frames, n_anchors_per_class):
    out = dict(split=split_name, n_frames=n_frames,
               n_frames_with_gt_4cls=n_frames_with_gt,
               n_gt_total=int(len(A['cls'])))
    # 1. GT counts per class x difficulty, and distance distribution
    counts, dists = {}, {}
    for c in class_names:
        cm = A['cls'] == c
        d = A['diff'][cm]
        counts[c] = dict(all=int(cm.sum()),
                         easy=int((d <= 0).sum()), moderate=int((d <= 1).sum()),
                         hard=int((d <= 2).sum()),
                         easy_only=int((d == 0).sum()), moderate_only=int((d == 1).sum()),
                         hard_only=int((d == 2).sum()),
                         n_ignored=int((d < 0).sum()))
        dists[c] = {}
        dd = A['dist'][cm]
        for b in BIN_ORDER:
            m = bin_mask(dd, b)
            dists[c][b] = dict(all=int(m.sum()), moderate=int((m & (d <= 1)).sum()))
        dists[c]['<=50'] = int(((dd > 0) & (dd <= 50)).sum())
        dists[c]['50-70'] = int(((dd > 50) & (dd <= 70)).sum())
        dists[c]['>70'] = int((dd > 70).sum())
    out['gt_counts'] = counts
    out['gt_distance'] = dists

    # 2/3/4. coverage per class x difficulty and per distance bin (moderate)
    cov, cov_dist, nassigned_dist = {}, {}, {}
    for ci, c in enumerate(class_names):
        mn, pt = min_pos[ci], pos_thr[ci]
        cm = A['cls'] == c
        cov[c] = {}
        for dl, pass_d in (('hard', 2), ('moderate', 1), ('easy', 0)):
            m = cm & (A['diff'] >= 0) & (A['diff'] <= pass_d)
            cov[c][dl] = stats_block(A, m, mn, pt)
        cov[c]['moderate_50_70'] = stats_block(
            A, cm & (A['diff'] >= 0) & (A['dist'] > 50) & (A['dist'] <= 70), mn, pt)
        cov_dist[c] = {}
        for b in BIN_ORDER:
            bm = bin_mask(A['dist'], b)
            cov_dist[c][b] = stats_block(A, cm & bm & (A['diff'] >= 0) & (A['diff'] <= 1),
                                         mn, pt)
        nassigned_dist[c] = {b: cov_dist[c][b].get('nassigned_median') for b in BIN_ORDER}

    out['coverage'] = cov
    out['coverage_moderate_by_distance'] = cov_dist

    # 5. uncovered moderate GT: max-iou distribution + cause split
    unc = {}
    for ci, c in enumerate(class_names):
        cm = (A['cls'] == c) & (A['diff'] >= 0) & (A['diff'] <= 1)
        bad = cm & (A['max_iou'] < min_pos[ci])
        nb = int(bad.sum())
        block = dict(n_moderate=int(cm.sum()), n_uncovered=nb,
                     uncovered_rate=float(nb / max(int(cm.sum()), 1)))
        if nb:
            mx = A['max_iou'][bad]
            block.update(
                max_iou_median=float(np.median(mx)),
                max_iou_p90=float(np.percentile(mx, 90)),
                max_iou_max=float(mx.max()),
                dist_median=float(np.median(A['dist'][bad])),
                dist_p90=float(np.percentile(A['dist'][bad], 90)),
                out_of_grid=int((~A['in_grid'][bad]).sum()),
                out_of_range_filter=int((~A['in_range'][bad]).sum()),
                in_grid_low_iou=int((A['in_grid'][bad] & (A['max_iou'][bad] < min_pos[ci])).sum()),
                by_dist={b: int(bin_mask(A['dist'][bad], b).sum())
                         for b in BIN_ORDER},
                radar0=int((A['npts'][bad] == 0).sum()))
        unc[c] = block
    out['uncovered_moderate'] = unc

    # 6. ObjectRangeFilter drop (structural: train pipeline deletes these GT)
    rf = {}
    for c in class_names:
        cm = (A['cls'] == c) & (A['diff'] >= 0) & (A['diff'] <= 1)
        n = int(cm.sum())
        dropped = int((cm & ~A['in_range']).sum())
        rf[c] = dict(n_moderate=n, n_dropped_by_object_range_filter=dropped,
                     rate=float(dropped / max(n, 1)),
                     n_dropped_also_out_of_anchor_grid=int(
                         (cm & ~A['in_range'] & ~A['in_grid']).sum()))
    out['train_range_filter'] = rf

    # 7. radar support stratification (unaugmented radar-in-box count)
    radar = {}
    for ci, c in enumerate(class_names):
        cm = (A['cls'] == c) & (A['diff'] >= 0) & (A['diff'] <= 1)
        mn, pt = min_pos[ci], pos_thr[ci]
        z = cm & (A['npts'] == 0)
        nz = cm & (A['npts'] >= 1)
        radar[c] = dict(
            n_moderate=int(cm.sum()), n_radar0=int(z.sum()),
            share_radar0=float(z.sum() / max(int(cm.sum()), 1)),
            radar0=stats_block(A, z, mn, pt), radar1=stats_block(A, nz, mn, pt),
            median_npts_matched=float(np.median(A['npts'][cm & (A['max_iou'] >= mn)]))
            if int((cm & (A['max_iou'] >= mn)).sum()) else None,
            median_npts_uncovered=float(np.median(A['npts'][cm & (A['max_iou'] < mn)]))
            if int((cm & (A['max_iou'] < mn)).sum()) else None)
    out['radar_support'] = radar

    # 8. per-frame positive/negative overview
    pf = {}
    for c in class_names:
        pos = np.array(frame_stats.get(c, []), dtype=np.float64)
        gts = np.array(frame_gt_counts.get(c, []), dtype=np.float64)
        withgt = gts > 0
        pf[c] = dict(
            frames_processed=int(len(pos)), frames_with_gt=int(withgt.sum()),
            mean_gt_per_frame_with_gt=float(gts[withgt].mean()) if withgt.any() else 0.0,
            mean_pos_per_frame_all=float(pos.mean()) if len(pos) else 0.0,
            mean_pos_per_frame_with_gt=float(pos[withgt].mean()) if withgt.any() else 0.0,
            median_pos_per_frame_with_gt=float(np.median(pos[withgt])) if withgt.any() else 0.0,
            p90_pos_per_frame_with_gt=float(np.percentile(pos[withgt], 90)) if withgt.any() else 0.0,
            n_anchors_per_class=int(n_anchors_per_class),
            positive_anchor_frac_per_frame=float(pos.mean() / n_anchors_per_class)
            if len(pos) else 0.0,
            n_frames_zero_pos=int((pos == 0).sum()),
            n_frames_zero_pos_with_gt=int((withgt & (pos == 0)).sum()))
    out['per_frame_positives'] = pf

    # 9. yaw residual distribution (moderate set)
    yaw = {}
    for c in class_names:
        cm = (A['cls'] == c) & (A['diff'] >= 0) & (A['diff'] <= 1)
        r = A['rel_yaw'][cm]
        yaw[c] = dict(n=int(cm.sum()),
                      median_deg=float(np.median(r)) if len(r) else None,
                      p90_deg=float(np.percentile(r, 90)) if len(r) else None,
                      share_gt_20deg=float((r > 20).mean()) if len(r) else None,
                      share_gt_30deg=float((r > 30).mean()) if len(r) else None,
                      share_gt_40deg=float((r > 40).mean()) if len(r) else None,
                      median_dims=[float(np.median(A['dx'][cm])),
                                   float(np.median(A['dy'][cm])),
                                   float(np.median(A['dz'][cm]))] if len(r) else None)
    out['yaw_residual'] = yaw

    # 8b. mechanism decomposition of the high-quality gap (size vs yaw/grid) and
    #     where the surviving positive anchors sit relative to the GT centre.
    lq = {}
    for ci, c in enumerate(class_names):
        cm = (A['cls'] == c) & (A['diff'] >= 0) & (A['diff'] <= 1)
        pt, mn = pos_thr[ci], min_pos[ci]
        n = int(cm.sum())
        block = dict(n_moderate=n)
        if n:
            ideal = A['iou_ideal'][cm]
            mx = A['max_iou'][cm]
            lowq = (mx >= mn) & (mx < pt)
            none = mx < mn
            block.update(
                size_blocked_share=float((ideal < pt).mean()),
                yaw_or_grid_blocked_share=float(((ideal >= pt) & (mx < pt)).mean()),
                covered_when_ideal_ge_pos=float((mx[ideal >= pt] >= pt).mean())
                if int((ideal >= pt).sum()) else None,
                n_ideal_ge_pos=int((ideal >= pt).sum()),
                median_iou_ideal=float(np.median(ideal)),
                p10_iou_ideal=float(np.percentile(ideal, 10)),
                n_low_quality_only=int(lowq.sum()),
                low_quality_only=dict(
                    n=int(lowq.sum()),
                    share_of_moderate=float(lowq.mean()),
                    median_max_iou=float(np.median(mx[lowq])) if lowq.any() else None,
                    median_min_pos_dist=float(np.nanmedian(
                        A['min_pos_dist'][cm][lowq])) if lowq.any() else None,
                    share_nearest_pos_gt3m=float(np.nanmean(
                        A['min_pos_dist'][cm][lowq] > 3.0)) if lowq.any() else None,
                    median_n_pos_3m=float(np.median(A['n_pos_3m'][cm][lowq]))
                    if lowq.any() else None,
                    share_n_pos_3m_zero=float((A['n_pos_3m'][cm][lowq] == 0).mean())
                    if lowq.any() else None,
                    median_gt_len=float(np.median(A['dx'][cm][lowq])) if lowq.any() else None,
                    median_gt_wid=float(np.median(A['dy'][cm][lowq])) if lowq.any() else None,
                    median_anchor_len=SIZE_TRIPLES[ci][1],
                    median_anchor_wid=SIZE_TRIPLES[ci][0],
                    median_rel_yaw=float(np.median(A['rel_yaw'][cm][lowq]))
                    if lowq.any() else None),
            )
        lq[c] = block
    out['hq_gap_decomposition'] = lq

    # 8c. labelled sensitivity: same GT-anchor comparison under TRUE rotated BEV IoU
    #     (eval-style geometry) instead of the assigner's nearest_bev AABB proxy.
    rot = {}
    for ci, c in enumerate(class_names):
        cm = A['cls'] == c
        block = {}
        for dl, pass_d in (('easy', 0), ('moderate', 1), ('hard', 2)):
            m = cm & (A['diff'] >= 0) & (A['diff'] <= pass_d)
            if not m.any():
                block[dl] = dict(n=0)
                continue
            r = A['max_iou_rotbev'][m]
            block[dl] = dict(
                n=int(m.sum()),
                rate_ge_min_pos=float((r >= min_pos[ci]).mean()),
                rate_ge_pos=float((r >= pos_thr[ci]).mean()),
                median=float(np.median(r)), p10=float(np.percentile(r, 10)),
                p90=float(np.percentile(r, 90)))
        m = cm & (A['diff'] >= 0) & (A['diff'] <= 1)
        block['_aabb_vs_rotated_gap'] = dict(
            cov_any_aabb=float((A['max_iou'][m] >= min_pos[ci]).mean()) if m.any() else None,
            cov_any_rotated=float((A['max_iou_rotbev'][m] >= min_pos[ci]).mean())
            if m.any() else None,
            cov_hq_aabb=float((A['max_iou'][m] >= pos_thr[ci]).mean()) if m.any() else None,
            cov_hq_rotated=float((A['max_iou_rotbev'][m] >= pos_thr[ci]).mean())
            if m.any() else None)
        rot[c] = block
    out['rotated_bev_sensitivity'] = rot

    # assigner-semantics self check: coverage_any <=> max_iou >= min_pos_iou
    ok = 0
    tot = 0
    for ci, c in enumerate(class_names):
        cm = A['cls'] == c
        if not cm.any():
            continue
        lhs = A['n_assigned'][cm] >= 1
        rhs = A['max_iou'][cm] >= min_pos[ci]
        ok += int((lhs == rhs).sum())
        tot += int(cm.sum())
    out['semantics_check'] = dict(n_checked=tot, n_agree=ok,
                                  agree_rate=float(ok / max(tot, 1)))
    return out


def yaw_sweep(class_names, sizes, assigners, median_dims):
    """max anchor IoU vs yaw residual, exact anchor dims + median GT dims, centred."""
    rows = {}
    for ci, c in enumerate(class_names):
        asg = assigners[ci]
        ax, ay = sizes[ci][0], sizes[ci][1]
        gx, gy = median_dims[c][0], median_dims[c][1]
        anc = torch.tensor([[0., 0., -1.5, ax, ay, 1.6, 0.0],
                            [0., 0., -1.5, ax, ay, 1.6, 1.5707963]])
        table = []
        for deg in range(0, 46, 3):
            gt = torch.tensor([[0., 0., -1.5, gx, gy, 1.6, np.radians(deg)]])
            iou = float(asg.iou_calculator(gt, anc).max())
            table.append(dict(deg=deg, max_iou=iou,
                              ge_pos=bool(iou >= asg.pos_iou_thr),
                              ge_min_pos=bool(iou >= asg.min_pos_iou)))
        rows[c] = dict(gt_dims_median=[gx, gy, median_dims[c][2]],
                       anchor_dims=[ax, ay], pos_iou_thr=asg.pos_iou_thr,
                       min_pos_iou=asg.min_pos_iou, sweep=table)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', default=os.path.dirname(os.path.abspath(__file__)))
    ap.add_argument('--limit', type=int, default=None, help='debug: first N frames')
    ap.add_argument('--splits', default='train,val')
    args = ap.parse_args()

    global ANCHORS, ASSIGNERS, CLASS_NAMES, SIZE_TRIPLES
    t_start = time.time()
    env = build_everything()
    CLASS_NAMES = env['class_names']
    ANCHORS = env['anchors_per_class']
    ASSIGNERS = env['assigners']

    sizes = env['cfg'].model.pts_bbox_head.anchor_generator.sizes
    SIZE_TRIPLES = [(float(sz[0]), float(sz[1]), float(sz[2])) for sz in sizes]
    global SEN
    SEN = []
    for ci, a in enumerate(ANCHORS):
        r = 0.5 * float(torch.sqrt(a[0, 3] ** 2 + a[0, 4] ** 2))
        SEN.append((a[:, :2].contiguous(),
                    r,
                    a[:, [0, 1, 3, 4, 6]].contiguous()))
    min_pos = [float(a.min_pos_iou) for a in ASSIGNERS]
    pos_thr = [float(a.pos_iou_thr) for a in ASSIGNERS]
    assert [float(a.neg_iou_thr) for a in ASSIGNERS] == [0.2, 0.2, 0.35, 0.35]
    assert min_pos == [0.2, 0.2, 0.35, 0.35]
    assert pos_thr == [0.35, 0.35, 0.5, 0.5]

    sig = inspect.signature(MaxIoUAssigner.__init__).parameters
    preflight = dict(
        snapshot=SNAP, commit=git_commit(SNAP), config=CFG_REL, base_config=BASE_CFG_REL,
        mmdet3d_file=sys.modules['mmdet3d'].__file__,
        mmdet_version=__import__('mmdet').__version__,
        mmcv_version=__import__('mmcv').__version__,
        torch_version=torch.__version__, cuda_available=torch.cuda.is_available(),
        class_names=CLASS_NAMES,
        point_cloud_range=list(env['base_cfg'].point_cloud_range),
        bev_hw=list(env['featmap']),
        anchor_ranges=env['cfg'].model.pts_bbox_head.anchor_generator.ranges,
        anchor_sizes=sizes,
        anchor_rotations=list(env['cfg'].model.pts_bbox_head.anchor_generator.rotations),
        anchor_tensor_shape=list(env['anchor_tensor'].shape),
        anchors_per_class=int(ANCHORS[0].shape[0]),
        anchors_total=int(env['anchor_tensor'].numel() // 7),
        assigner_params=[dict(cls=c, pos_iou_thr=float(a.pos_iou_thr),
                              neg_iou_thr=float(a.neg_iou_thr),
                              min_pos_iou=float(a.min_pos_iou),
                              ignore_iof_thr=float(a.ignore_iof_thr),
                              match_low_quality=bool(a.match_low_quality),
                              gt_max_assign_all=bool(a.gt_max_assign_all),
                              iou_calculator=type(a.iou_calculator).__name__)
                         for c, a in zip(CLASS_NAMES, ASSIGNERS)],
        mmdet_match_low_quality_default=bool(sig['match_low_quality'].default),
        mmdet_gt_max_assign_all_default=bool(sig['gt_max_assign_all'].default),
        sampling_flag=bool(env['cfg'].model.pts_bbox_head.get('loss_cls', {}).get(
            'type') not in ['FocalLoss', 'GHMC']),
        eval_difficulty=dict(function='mmdet3d/core/evaluation/kitti_utils/eval.py:clean_data',
                             lines='29-115 (distance rule 47-57, ignore 87)',
                             bins='easy 0<d<=50, moderate 0<d<=70, hard all'),
        eval_match_iou=dict(Pedestrian=0.25, Cyclist=0.25, Car=0.5, Truck=0.5,
                            source='eval.py:707-713,780,806'),
        reference_frame='identity BDA (test pipeline); ObjectRangeFilter applied to '
                        'identity-frame BEV centers',
        bda_aug_conf=dict(env['base_cfg'].bda_aug_conf),
    )
    print(json.dumps(preflight, indent=1, default=str), flush=True)

    results = dict(probe='probe6_pos_coverage', generated=now(), preflight=preflight,
                   protocol_file='PROTOCOL.md', splits={}, run_facts={})
    med = {}
    for split in [s for s in args.splits.split(',') if s]:
        ann_file = TRAIN_PKL if split == 'train' else VAL_PKL
        ds = build_dataset(ann_file)
        recs, assigns, frame_stats, frame_gt_counts, n_withgt, n_frames = run_split(
            ds, split, args.limit)
        A = to_arrays(recs, assigns)
        results['splits'][split] = aggregate(
            A, split, CLASS_NAMES, min_pos, pos_thr, frame_stats, frame_gt_counts,
            n_withgt, n_frames, ANCHORS[0].shape[0])
        for ci, c in enumerate(CLASS_NAMES):
            cm = A['cls'] == c
            med[c] = [float(np.median(A['dx'][cm])), float(np.median(A['dy'][cm])),
                      float(np.median(A['dz'][cm]))]
        np.savez_compressed(
            os.path.join(args.out_dir, 'probe6_gt_records_%s.npz' % split),
            cls=np.array(A['cls'], dtype=str), diff=A['diff'], dist=A['dist'],
            npts=A['npts'], in_range=A['in_range'], in_grid=A['in_grid'],
            max_iou=A['max_iou'], n_assigned=A['n_assigned'],
            n_ge_pos=A['n_ge_pos'], min_pos_dist=A['min_pos_dist'],
            iou_ideal=A['iou_ideal'], max_iou_rotbev=A['max_iou_rotbev'],
            dx=A['dx'], dy=A['dy'], dz=A['dz'], rel_yaw=A['rel_yaw'],
            yaw=A['yaw'], frame=A['frame'])
        results['splits'][split]['stored_difficulty_check'] = dict(
            n_gt=int(len(A['cls'])),
            n_stored_negative=int((np.array([r['stored_diff'] for r in recs]) < 0).sum())
            if recs else 0)
        del ds
        print('[%s] done in %.1fs' % (split, time.time() - t_start), flush=True)

    results['yaw_sweep'] = yaw_sweep(CLASS_NAMES, sizes, ASSIGNERS, med)
    results['run_facts'] = dict(wall_clock_s=round(time.time() - t_start, 1),
                                splits=results['splits'].keys(),
                                limit=args.limit,
                                gpu_used=False, device='cpu',
                                command=' '.join(sys.argv))
    out_json = os.path.join(args.out_dir, 'probe6_pos_coverage.json')
    with open(out_json, 'w') as f:
        json.dump(results, f, indent=1, default=str)
    print('wrote', out_json, 'in %.1fs' % (time.time() - t_start), flush=True)


if __name__ == '__main__':
    main()
