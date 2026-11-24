#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Static-FP AP bound probe -- CPU-only, read-only measurement (2026-11-23).

Question: the archived "FP autopsy" (training_runs_full.md section 226.8) counted
~30% of high-score false positives on Doppler-static radar structure.  What does
suppressing them do to `pts_bbox/KITTI/Overall_3D_moderate`?

Protocol (pre-registered, written before any AP was computed):
    docs/evidence/static_fp_ap_bound_20261123/PROTOCOL.md
Outputs:
    docs/evidence/static_fp_ap_bound_20261123/{result.json,report.md}

What this script does NOT do: no model, no training, no new dump, no dataset-class
instantiation, no modification of any existing file.  Nothing is written under
/data; the only scratch space is a temp dir under /tmp (removed at the end).

Inputs are project-owned files only (loaded from fixed local paths, never from
user input): the probe5 npz (np.load with allow_pickle=False), the TJ4D val
info pkl (the annotation file TJ4DDataset itself loads), radar .bin files and
the ego-motion lookup JSON.

Run:
    CUDA_VISIBLE_DEVICES= python tools/probe_static_fp_ap_bound_20261123.py
    (--xcheck <pairs.npz> is an internal sub-mode: numpy + shapely only.)
"""
import argparse
import contextlib
import copy
import io
import json
import os
import pickle
import shutil
import subprocess
import sys
import tempfile
import time
import types
import warnings
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace

sys.dont_write_bytecode = True
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMBA_NUM_THREADS',
           'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '4')

import numpy as np  # noqa: E402

REPO = '/home/lurui/workspace/R4Det'
DUMP_DIR = ('/data/lurui/source/r4det_laca_sgcb_20261105/'
            'diagnostics_20261108/probe5_death_chain/')
DUMP = DUMP_DIR + 'probe5_dump.npz'
DUMP_META = DUMP_DIR + 'probe5_dump_meta.json'
SUBSAMPLE = DUMP_DIR + 'probe5_subsample_idx.txt'
AUTOPSY = REPO + '/tools/probe_dear_fp_autopsy_v2_20261117.py'
AUTOPSY_RES = REPO + '/dear_fp_autopsy_v2_result.json'
AUTOPSY_THR = REPO + '/dear_fp_autopsy_thresholds.json'
OUT_DIR = REPO + '/docs/evidence/static_fp_ap_bound_20261123'
# same inputs as the autopsy script
VEL_RAW = REPO + '/data/TJ4D/training/velodyne'
VEL_RED = REPO + '/data/TJ4D/training/velodyne_reduced'
LOOKUP = REPO + '/data/TJ4D/tj4d_temporal_motion_lookup.json'
PKL = REPO + '/data/TJ4D/TJ4D_infos_val.pkl'
CKPT_LOG = ('/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/'
            '20261105_183556.log.json')

CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']          # dump label order
EVAL_IDX = {'Car': 0, 'Pedestrian': 1, 'Cyclist': 2, 'Truck': 3}   # eval.py
AP_IOU = {'Pedestrian': 0.25, 'Cyclist': 0.25, 'Car': 0.50, 'Truck': 0.50}
AP_TAG = {'Pedestrian': 'loose', 'Cyclist': 'loose', 'Car': 'strict',
          'Truck': 'strict'}
PCD_LIMIT_RANGE = [0, -40, -3, 70.4, 40, 0.0]   # TJ4DDataset.__init__ default
STATIC_V = 1.0                                   # m/s, autopsy
STATIC_FRAC = 0.5                                # autopsy
AUTOPSY_MATCH_IOU = 0.1                          # autopsy
LABEL_SETS = OrderedDict([
    ('geo', dict(footprint='geo', vel=VEL_RAW)),
    ('aut', dict(footprint='aut', vel=VEL_RAW)),
    ('geo_red', dict(footprint='geo', vel=VEL_RED)),
])
PRIMARY = 'geo'
GATE_SETS = ['all'] + CLASSES
VARIANT_SPECS = (
    [('V1_oracle_remove', 'V1', 'all', None),
     ('V2_oracle_remove_radar0', 'V2', 'all', None)]
    + [('V3_rule_remove[%s]' % g, 'V3', g, None) for g in GATE_SETS]
    + [('V4_rule_downweight_f%g[%s]' % (f, g), 'V3', g, f)
       for f in (0.5, 0.1) for g in GATE_SETS])


def now_utc8():
    return (datetime.now(timezone.utc) + timedelta(hours=8)).strftime(
        '%Y-%m-%d %H:%M:%S UTC+8')


def log(msg):
    print('[%s] %s' % (now_utc8(), msg), flush=True)


@contextlib.contextmanager
def hush():
    """Silence tqdm / progress prints of the project's code."""
    with contextlib.redirect_stdout(io.StringIO()), \
            contextlib.redirect_stderr(io.StringIO()):
        yield


# --------------------------------------------------------------------------
# 1. Rotated-rectangle intersection kernel (CPU substitute)
# --------------------------------------------------------------------------
import mmdet3d.core.evaluation.kitti_utils.eval as E  # noqa: E402
import numba  # noqa: E402


@numba.jit(nopython=True)
def _rotate_iou_kernel_ccw(boxes, query_boxes, result, N, K, criterion):
    """Body of eval.py `_rotate_iou_kernel` (working tree), with ONE change:
    the corner vertices are reversed to counter-clockwise order so that the
    Sutherland-Hodgman inside-test of `_polygon_intersection_area` is
    consistent.  Uses eval.py's own two numba helpers unchanged."""
    for n in range(N):
        corners_n = E._rotated_rect_corners(boxes[n])[::-1].copy()
        area_n = boxes[n, 2] * boxes[n, 3]
        for k in range(K):
            corners_k = E._rotated_rect_corners(query_boxes[k])[::-1].copy()
            area_k = query_boxes[k, 2] * query_boxes[k, 3]
            inter = E._polygon_intersection_area(corners_n, corners_k)
            if criterion == 2:
                result[n, k] = inter
            else:
                if criterion == -1:
                    union = area_n + area_k - inter
                elif criterion == 0:
                    union = area_n
                elif criterion == 1:
                    union = area_k
                else:
                    union = 1.0
                if union > 0:
                    result[n, k] = inter / union
                else:
                    result[n, k] = 0.0


def rotate_iou_ccw(boxes, query_boxes, criterion=-1, official=True):
    """CPU substitute for the CUDA kernel the official evaluator calls
    (`rotate_iou.rotate_iou_gpu_eval` <- `mmdet3d.ops.iou3d.boxes_overlap_bev`).

    Input / output convention = the official one: rows are
    [cx, cy, extent_a, extent_b, angle] with `extent_a` (column 2) lying
    along `angle` (`rotate_iou.py::_center_to_corner_format` builds the
    corner rectangle as [cx - w/2, cy - l/2, cx + w/2, cy + l/2, angle] from
    [cx, cy, w, l, angle]; `d3_box_overlap` feeds [x, z, l, w, ry], i.e. the
    KITTI length along ry).

    Implementation: eval.py's own numba kernel `_rotate_iou_kernel` (which
    treats column 3 as the along-angle extent and emits clockwise corners),
    fed with columns 2/3 swapped and with the vertices reversed to
    counter-clockwise.  `official=False` keeps eval.py's own (swapped)
    convention and is only used to quantify what a winding-only repair of the
    working-tree kernel would compute."""
    boxes = np.ascontiguousarray(boxes, dtype=np.float64)
    query_boxes = np.ascontiguousarray(query_boxes, dtype=np.float64)
    if official:
        boxes = boxes[:, [0, 1, 3, 2, 4]]
        query_boxes = query_boxes[:, [0, 1, 3, 2, 4]]
    N, K = boxes.shape[0], query_boxes.shape[0]
    result = np.zeros((N, K), dtype=np.float64)
    if N and K:
        _rotate_iou_kernel_ccw(boxes, query_boxes, result, N, K, criterion)
    return result.astype(np.float32)


def rect_iou(A, G, criterion=-1):
    """BEV IoU of rectangles given as rows (cx, cy, length along angle,
    width across angle, angle)."""
    return rotate_iou_ccw(np.c_[A[:, 0], A[:, 1], A[:, 3], A[:, 2], A[:, 4]],
                          np.c_[G[:, 0], G[:, 1], G[:, 3], G[:, 2], G[:, 4]],
                          criterion)


def d3_box_overlap_substitute(boxes, qboxes, criterion=-1):
    """Body of eval.py `d3_box_overlap` (working tree, lines 318-323), minus
    its `from .rotate_iou import rotate_iou_gpu_eval` line (that import needs
    CUDA) and with `rotate_iou_cpu` -> `rotate_iou_ccw` (official=True)."""
    rinc = rotate_iou_ccw(boxes[:, [0, 2, 3, 5, 6]],
                          qboxes[:, [0, 2, 3, 5, 6]], 2)
    E.d3_box_overlap_kernel(boxes, qboxes, rinc, criterion)
    return rinc


def d3_box_overlap_winding_only(boxes, qboxes, criterion=-1):
    """Same, but with eval.py's own along-angle convention (no column swap):
    what a repair of the vertex order alone would compute."""
    rinc = rotate_iou_ccw(boxes[:, [0, 2, 3, 5, 6]],
                          qboxes[:, [0, 2, 3, 5, 6]], 2, official=False)
    E.d3_box_overlap_kernel(boxes, qboxes, rinc, criterion)
    return rinc


def bev_box_overlap_substitute(boxes, qboxes, criterion=-1):
    """Body of eval.py `bev_box_overlap` as in the snapshot that produced the
    training-time numbers (`riou = rotate_iou_gpu_eval(boxes, qboxes,
    criterion); return riou`), with the CUDA call replaced by the substitute
    kernel.  Only needed because the dataset calls kitti_eval with its default
    eval_types ['bbox', 'bev', '3d']; BEV results are not reported."""
    return rotate_iou_ccw(boxes, qboxes, criterion)


def install_kernel_substitute(facts):
    a = np.array([[5.0, 3.0, 4.0, 2.0, 0.3]])
    facts['working_tree_rotate_iou_cpu__identity_box_iou'] = float(
        E.rotate_iou_cpu(a, a)[0, 0])
    try:
        b = np.array([[5.0, -1.0, 20.0, 4.0, 2.0, 1.7, 0.3]])
        E.d3_box_overlap(b, b)
        facts['working_tree_d3_box_overlap_on_cpu'] = 'ran'
    except BaseException as exc:  # noqa: BLE001 - recorded, not hidden
        facts['working_tree_d3_box_overlap_on_cpu'] = '%s: %s' % (
            type(exc).__name__, str(exc)[:120])
    E.rotate_iou_cpu = rotate_iou_ccw
    E.d3_box_overlap = d3_box_overlap_substitute
    E.bev_box_overlap = bev_box_overlap_substitute
    b = np.array([[5.0, -1.0, 20.0, 4.0, 2.0, 1.7, 0.3],
                  [5.0, -1.0, 20.0, 4.0, 2.0, 1.7, 0.3 + np.pi / 2]])
    m = E.d3_box_overlap(b, b)
    # 4.0 (along ry) x 1.7 footprint turned by 90 degrees: inter = 1.7^2,
    # union = 2 * 4.0 * 1.7 - 1.7^2
    ref = (1.7 * 1.7) / (2 * 4.0 * 1.7 - 1.7 * 1.7)
    facts['substitute_d3_box_overlap'] = OrderedDict(
        identical_box_iou=float(m[0, 0]),
        quarter_turn_same_dims_iou=float(m[0, 1]),
        quarter_turn_reference=ref)
    assert abs(m[0, 0] - 1.0) < 1e-6, m
    assert abs(m[0, 1] - ref) < 1e-5, m
    # convention self-test: along-angle extent is column 2 (l for KITTI boxes)
    c = np.array([[5.0, -1.0, 20.0, 4.0, 2.0, 1.7, 0.0],
                  [5.0, -1.0, 20.0, 4.0, 2.0, 1.7, 0.0]])
    c[1, 0] += 2.0            # shift 2 m along camera x = along ry = l axis
    m2 = E.d3_box_overlap(c, c)
    # l=4 shifted by 2 along l -> overlap 2 x 1.7 ; if w were along ry the
    # boxes would be disjoint (w = 1.7 < 2 m)
    assert abs(m2[0, 1] - (2.0 * 1.7) / (2 * 4.0 * 1.7 - 2.0 * 1.7)) < 1e-5, m2
    facts['substitute_convention_self_test_iou'] = float(m2[0, 1])


# --------------------------------------------------------------------------
# 2. Detection export through the dataset's own code (stub self, no instance)
# --------------------------------------------------------------------------
def load_dataset_class():
    """Import TJ4DDataset without instantiating it.  On a CPU-only process the
    first import of `mmdet3d.datasets` fails inside `mmdet3d.ops` (asserts
    CUDA); a second attempt succeeds because already-imported submodules stay
    cached.  Returns None if the class cannot be imported at all."""
    last = None
    for _ in range(3):
        try:
            from mmdet3d.datasets.TJ4D_dataset import TJ4DDataset
            return TJ4DDataset
        except AssertionError as exc:
            last = exc
    log('TJ4DDataset import unavailable (%s); verbatim copy only' % last)
    return None


def convert_valid_bboxes_copy(box_dict, info, pcd_limit_range):
    """VERBATIM copy of TJ4DDataset.convert_valid_bboxes (working tree
    mmdet3d/datasets/TJ4D_dataset.py lines 806-866), `self.pcd_limit_range`
    -> `pcd_limit_range`.  Additionally returns the boolean valid mask."""
    import torch
    from mmdet3d.core.bbox import Box3DMode, points_cam2img
    box_preds = box_dict['boxes_3d']
    scores = box_dict['scores_3d']
    labels = box_dict['labels_3d']
    sample_idx = info['image']['image_idx']
    # Predictions already contain the direction-classifier result. Keep
    # the full heading and only normalize it; subtracting pi here mirrors
    # an obsolete half-heading decode and exports every box backwards.
    box_preds.limit_yaw(offset=0.5, period=np.pi * 2)

    if len(box_preds) == 0:
        return dict(
            bbox=np.zeros([0, 4]),
            box3d_camera=np.zeros([0, 7]),
            box3d_lidar=np.zeros([0, 7]),
            scores=np.zeros([0]),
            label_preds=np.zeros([0, 4]),
            sample_idx=sample_idx), np.zeros(0, bool)

    rect = info['calib']['R0_rect'].astype(np.float32)
    Trv2c = info['calib']['Tr_velo_to_cam'].astype(np.float32)
    P2 = info['calib']['P2'].astype(np.float32)
    img_shape = info['image']['image_shape']
    P2 = box_preds.tensor.new_tensor(P2)

    box_preds_camera = box_preds.convert_to(Box3DMode.CAM, rect @ Trv2c)

    box_corners = box_preds_camera.corners
    box_corners_in_image = points_cam2img(box_corners, P2)
    # box_corners_in_image: [N, 8, 2]
    minxy = torch.min(box_corners_in_image, dim=1)[0]
    maxxy = torch.max(box_corners_in_image, dim=1)[0]
    box_2d_preds = torch.cat([minxy, maxxy], dim=1)
    # Post-processing
    # check box_preds_camera
    image_shape = box_preds.tensor.new_tensor(img_shape)
    valid_cam_inds = ((box_2d_preds[:, 0] < image_shape[1]) &
                      (box_2d_preds[:, 1] < image_shape[0]) &
                      (box_2d_preds[:, 2] > 0) & (box_2d_preds[:, 3] > 0))
    # check box_preds
    limit_range = box_preds.tensor.new_tensor(pcd_limit_range)
    valid_pcd_inds = ((box_preds.center > limit_range[:3]) &
                      (box_preds.center < limit_range[3:]))
    valid_inds = valid_cam_inds & valid_pcd_inds.all(-1)
    mask = valid_inds.numpy().astype(bool)

    if valid_inds.sum() > 0:
        return dict(
            bbox=box_2d_preds[valid_inds, :].numpy(),
            box3d_camera=box_preds_camera[valid_inds].tensor.numpy(),
            box3d_lidar=box_preds[valid_inds].tensor.numpy(),
            scores=scores[valid_inds].numpy(),
            label_preds=labels[valid_inds].numpy(),
            sample_idx=sample_idx), mask
    else:
        return dict(
            bbox=np.zeros([0, 4]),
            box3d_camera=np.zeros([0, 7]),
            box3d_lidar=np.zeros([0, 7]),
            scores=np.zeros([0]),
            label_preds=np.zeros([0, 4]),
            sample_idx=sample_idx), mask


EMPTY_ANNO = dict(
    name=np.array([]), truncated=np.array([]), occluded=np.array([]),
    alpha=np.array([]), bbox=np.zeros([0, 4]), dimensions=np.zeros([0, 3]),
    location=np.zeros([0, 3]), rotation_y=np.array([]), score=np.array([]),
    sample_idx=np.zeros([0], np.int64))


def bbox2result_kitti_copy(net_outputs, class_names, infos, pcd_limit_range):
    """VERBATIM copy of the anno-building loop of TJ4DDataset.bbox2result_kitti
    (working tree lines 583-661), with convert_valid_bboxes replaced by the
    copy above.  Returns (det_annos, valid_masks)."""
    det_annos, masks = [], []
    for idx, pred_dicts in enumerate(net_outputs):
        annos = []
        info = infos[idx]
        sample_idx = info['image']['image_idx']
        image_shape = info['image']['image_shape'][:2]
        box_dict, mask = convert_valid_bboxes_copy(pred_dicts, info,
                                                   pcd_limit_range)
        masks.append(mask)
        anno = {
            'name': [],
            'truncated': [],
            'occluded': [],
            'alpha': [],
            'bbox': [],
            'dimensions': [],
            'location': [],
            'rotation_y': [],
            'score': []
        }
        if len(box_dict['bbox']) > 0:
            box_2d_preds = box_dict['bbox']
            box_preds = box_dict['box3d_camera']
            scores = box_dict['scores']
            box_preds_lidar = box_dict['box3d_lidar']
            label_preds = box_dict['label_preds']

            for box, box_lidar, bbox, score, label in zip(
                    box_preds, box_preds_lidar, box_2d_preds, scores,
                    label_preds):
                bbox[2:] = np.minimum(bbox[2:], image_shape[::-1])
                bbox[:2] = np.maximum(bbox[:2], [0, 0])
                anno['name'].append(class_names[int(label)])
                anno['truncated'].append(0.0)
                anno['occluded'].append(0)
                anno['alpha'].append(
                    -np.arctan2(-box_lidar[1], box_lidar[0]) + box[6])
                anno['bbox'].append(bbox)
                anno['dimensions'].append(box[3:6])
                anno['location'].append(box[:3])
                anno['rotation_y'].append(box[6])
                anno['score'].append(score)

            anno = {k: np.stack(v) for k, v in anno.items()}
            annos.append(anno)
        else:
            anno = {
                'name': np.array([]),
                'truncated': np.array([]),
                'occluded': np.array([]),
                'alpha': np.array([]),
                'bbox': np.zeros([0, 4]),
                'dimensions': np.zeros([0, 3]),
                'location': np.zeros([0, 3]),
                'rotation_y': np.array([]),
                'score': np.array([]),
            }
            annos.append(anno)

        annos[-1]['sample_idx'] = np.array(
            [sample_idx] * len(annos[-1]['score']), dtype=np.int64)
        det_annos += annos
    return det_annos, masks


def export_detections(frames, infos, DS):
    """V0 KITTI-format detections via the dataset's own functions."""
    import torch
    from mmdet3d.core.bbox.structures import LiDARInstance3DBoxes

    def outs():
        return [dict(
            boxes_3d=LiDARInstance3DBoxes(
                torch.from_numpy(np.ascontiguousarray(f['det7']))),
            scores_3d=torch.from_numpy(f['score']),
            labels_3d=torch.from_numpy(f['label'])) for f in frames]

    annos, masks = bbox2result_kitti_copy(outs(), list(CLASSES), infos,
                                          PCD_LIMIT_RANGE)
    facts = OrderedDict(copy_only=True, dataset_class_used=False,
                        dataset_class_instantiated=False)
    if DS is not None:
        import inspect
        sig_default = inspect.signature(
            DS.__init__).parameters['pcd_limit_range'].default
        facts['dataset_default_pcd_limit_range'] = list(sig_default)
        assert list(sig_default) == PCD_LIMIT_RANGE, sig_default
        assert list(DS.CLASSES) == CLASSES
        # stub self: only the attributes the two methods read; the methods
        # themselves are the dataset class's own (bound to the stub)
        stub = SimpleNamespace(
            data_infos=infos, pcd_limit_range=list(PCD_LIMIT_RANGE))
        stub.convert_valid_bboxes = types.MethodType(
            DS.convert_valid_bboxes, stub)
        with hush():
            real = DS.bbox2result_kitti(stub, outs(), list(DS.CLASSES), None,
                                        None)
        n_cmp = 0
        for a, b in zip(annos, real):
            assert set(a) == set(b), (set(a), set(b))
            for k in a:
                assert a[k].shape == b[k].shape, (k, a[k].shape, b[k].shape)
                if a[k].size:
                    assert np.array_equal(a[k], b[k]), (
                        k, float(np.abs(a[k].astype(np.float64) - b[k]).max()))
                    n_cmp += a[k].size
        facts.update(copy_only=False, dataset_class_used=True,
                     values_compared_bit_exact=int(n_cmp))
    return annos, masks, facts


# --------------------------------------------------------------------------
# 3. Evaluator wrapper (the project's kitti_eval, unmodified logic)
# --------------------------------------------------------------------------
def kitti_eval_3d(gt_proto, dt_annos, classes):
    """Run the project's evaluator (eval.kitti_eval) exactly as
    TJ4DDataset.evaluate calls it (default eval_types ['bbox', 'bev', '3d'],
    'aos' appended by the evaluator itself); only 3D results are used."""
    with hush():
        _, rd = E.kitti_eval(copy.deepcopy(gt_proto), dt_annos,
                             list(classes))
    return {k: float(v) for k, v in rd.items()}


def class_block(rd, cls):
    tag = AP_TAG[cls]
    return OrderedDict(
        moderate=rd['KITTI/%s_3D_moderate_%s' % (cls, tag)],
        moderate_strict=rd['KITTI/%s_3D_moderate_strict' % cls],
        moderate_loose=rd['KITTI/%s_3D_moderate_loose' % cls],
        easy=rd['KITTI/%s_3D_easy_%s' % (cls, tag)],
        hard=rd['KITTI/%s_3D_hard_%s' % (cls, tag)])


def evaluate(gt_proto, dt_annos, classes):
    """{cls: block} for the given classes + 'Overall' (the official key when
    all classes are given; asserted equal to the mean of the 4 class main
    values)."""
    rd = kitti_eval_3d(gt_proto, dt_annos, classes)
    res = OrderedDict((c, class_block(rd, c)) for c in classes)
    if len(classes) == len(CLASSES):
        res['Overall'] = rd['KITTI/Overall_3D_moderate']
        assert abs(res['Overall'] - np.mean(
            [res[c]['moderate'] for c in CLASSES])) < 1e-9
        res['_rd'] = rd
    return res


def derive_annos(base, hit, factor):
    """hit: bool array aligned with base rows. Removal and downweighting are
    exclusive: factor None -> remove hit rows; factor set -> keep every row and
    multiply the score of the hit rows only (uniform scaling would leave AP
    unchanged, which is not what V4 is defined as)."""
    out = {k: v.copy() for k, v in base.items()}
    if hit is None or not out['score'].size:
        return out
    if factor is None:
        keep = ~hit
        if keep.any():
            out = {k: v[keep] for k, v in out.items()}
        else:
            out = {k: v.copy() for k, v in EMPTY_ANNO.items()}
    else:
        out['score'][hit] = (out['score'][hit] * factor).astype(base['score'].dtype)
    return out


# --------------------------------------------------------------------------
# 4. Labels: radar points inside the box, static-residual fraction
# --------------------------------------------------------------------------
def load_radar(vel_dir, sample_idx):
    path = os.path.join(vel_dir, '%06d.bin' % sample_idx)
    return np.fromfile(path, dtype=np.float32).reshape(-1, 8)


def ego_velocity(lk, sample_idx):
    e = lk.get(str(sample_idx))
    return e if (e and 'ego_vx' in e) else None


def residual_speed(pts, ego):
    """Autopsy formula: v_res = v3 + (ego_vx*x + ego_vy*y)/r."""
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    r = np.sqrt(x ** 2 + y ** 2).clip(1e-6)
    return pts[:, 3] + (ego['ego_vx'] * x + ego['ego_vy'] * y) / r


def inside_footprint(pts, det7, footprint):
    """(n_det, n_pts) boolean: radar point inside the BEV rectangle.
    dx = coordinate along yaw, dy = across yaw (same rotation as the
    autopsy's in_box_rot).
      'aut': |dx| <= b[4]/2, |dy| <= b[3]/2   (autopsy in_box_rot)
      'geo': |dx| <= b[3]/2, |dy| <= b[4]/2   (LiDARInstance3DBoxes.corners =
             the footprint of the evaluator and of the dump's GT boxes)"""
    b = np.ascontiguousarray(det7, dtype=np.float64)
    x, y = pts[:, 0].astype(np.float64), pts[:, 1].astype(np.float64)
    cs, sn = np.cos(b[:, 6])[:, None], np.sin(b[:, 6])[:, None]
    ex, ey = x[None, :] - b[:, 0][:, None], y[None, :] - b[:, 1][:, None]
    dx = ex * cs + ey * sn
    dy = -ex * sn + ey * cs
    h3, h4 = (b[:, 3] / 2)[:, None], (b[:, 4] / 2)[:, None]
    if footprint == 'aut':
        return (np.abs(dx) <= h4) & (np.abs(dy) <= h3)
    assert footprint == 'geo'
    return (np.abs(dx) <= h3) & (np.abs(dy) <= h4)


def label_frame(pts, det7, ego, footprint):
    m = inside_footprint(pts, det7, footprint)
    n_in = m.sum(1)
    if ego is None:
        # autopsy convention: no ego motion -> v_res undefined -> a box is
        # evaluable but never static-major
        n_st = np.zeros(len(n_in), np.int64)
        fs = np.zeros(len(n_in))
    else:
        static_pt = np.abs(residual_speed(pts, ego)) <= STATIC_V
        n_st = (m & static_pt[None, :]).sum(1)
        fs = np.divide(n_st, n_in, out=np.zeros(len(n_in)), where=n_in > 0)
    return OrderedDict(
        n_in=n_in, n_static=n_st, evaluable=n_in >= 1, radar_empty=n_in == 0,
        static_major=(n_in > 0) & (fs >= STATIC_FRAC),
        static_fraction=fs, vres_defined=ego is not None)


# --------------------------------------------------------------------------
# 5. Verbatim autopsy functions
#    source: tools/probe_dear_fp_autopsy_v2_20261117.py (copied unchanged;
#    only the nested helpers of poly_iou were lifted to module level)
# --------------------------------------------------------------------------
def corners(b):
    x, y, w, l, yaw = b[0], b[1], b[3], b[4], b[6]
    dx, dy = l / 2, w / 2
    cs, sn = np.cos(yaw), np.sin(yaw)
    return np.array([
        [x + dx*cs - dy*sn, y + dx*sn + dy*cs],
        [x + dx*cs + dy*sn, y + dx*sn - dy*cs],
        [x - dx*cs + dy*sn, y - dx*sn - dy*cs],
        [x - dx*cs - dy*sn, y - dx*sn + dy*cs]])


def _clip(poly, clip_pts):
    def inside(p, a, b):
        return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]) >= 0

    def intersect(p1, p2, a, b):
        d1 = ((b[0]-a[0])*(p1[1]-a[1]) - (b[1]-a[1])*(p1[0]-a[0]))
        d2 = ((b[0]-a[0])*(p2[1]-a[1]) - (b[1]-a[1])*(p2[0]-a[0]))
        t = d1 / (d1 - d2 + 1e-12)
        return (p1[0] + t*(p2[0]-p1[0]), p1[1] + t*(p2[1]-p1[1]))
    out = []
    n = len(clip_pts)
    for i in range(n):
        a, b = clip_pts[i], clip_pts[(i+1) % n]
        poly2 = []
        for j in range(len(poly)):
            cur, prev = poly[j], poly[j-1]
            if inside(cur, a, b):
                if not inside(prev, a, b):
                    poly2.append(intersect(prev, cur, a, b))
                poly2.append(cur)
            elif inside(prev, a, b):
                poly2.append(intersect(prev, cur, a, b))
        poly = poly2
        if not poly:
            return 0.0
    if len(poly) < 3:
        return 0.0
    s = 0.0
    for i in range(len(poly)):
        s += (poly[i][0]*poly[(i+1) % len(poly)][1]
              - poly[(i+1) % len(poly)][0]*poly[i][1])
    return abs(s) / 2


def _area(p):
    return sum(p[i][0]*p[(i+1) % len(p)][1]
               - p[(i+1) % len(p)][0]*p[i][1] for i in range(len(p)))


def poly_iou(b1, b2):
    c1, c2 = corners(b1), corners(b2)
    if _area(c1.tolist()) < 0:
        c1 = c1[::-1]
    if _area(c2.tolist()) < 0:
        c2 = c2[::-1]
    inter = _clip(c1.tolist(), c2.tolist())
    a1 = abs(_area(c1.tolist()))
    a2 = abs(_area(c2.tolist()))
    return inter / max(a1 + a2 - inter, 1e-9)


def in_box_rot(xy, b):
    x, y, w, l, yaw = b[0], b[1], b[3], b[4], b[6]
    cs, sn = np.cos(yaw), np.sin(yaw)
    dx = (xy[:, 0]-x)*cs + (xy[:, 1]-y)*sn
    dy = -(xy[:, 0]-x)*sn + (xy[:, 1]-y)*cs
    return (np.abs(dx) <= l/2) & (np.abs(dy) <= w/2)


def autopsy_per_detection(frames, lk):
    """The autopsy's own per-detection expressions, run once for every
    detection with score >= 0.05: matched = same-class poly_iou > 0.1,
    n_in / fs with its in_box_rot."""
    rows = []
    for f in frames:
        det, lab, sc, gt, glab = (f['det7'], f['label'], f['score'], f['gt7'],
                                  f['gtlab'])
        pts = f['pts']
        xy = pts[:, :2]
        ego = ego_velocity(lk, f['sample_idx'])
        vres = residual_speed(pts, ego) if ego is not None else None
        matched = np.zeros(len(det), bool)
        n_in = np.zeros(len(det), np.int64)
        fs = np.zeros(len(det))
        for i in np.where(sc >= 0.05)[0]:
            for j in np.where(glab == int(lab[i]))[0]:
                if poly_iou(det[i], gt[j]) > AUTOPSY_MATCH_IOU:
                    matched[i] = True
                    break
            m = in_box_rot(xy, det[i])
            n_in[i] = int(m.sum())
            if int(m.sum()) != 0 and vres is not None:
                fs[i] = float(np.mean(np.abs(vres[m]) <= 1.0))
        rows.append(OrderedDict(
            matched=matched, n_in=n_in, fs=fs, fs_defined=vres is not None,
            far=np.hypot(det[:, 0].astype(np.float64),
                         det[:, 1].astype(np.float64)) > 40))
    return rows


def count_like_autopsy(frames, rows, thr, n_in, fs, fs_defined):
    """The autopsy v2 counting loop, parametrised by the in-box statistics."""
    S = OrderedDict(det=0, fp=0, fp_radar0=0, fp_eval=0, static_major=0,
                    static_any=0, far=0)
    pc = OrderedDict((c, OrderedDict(fp=0, radar0=0, static_major=0, eval=0))
                     for c in CLASSES)
    for k, f in enumerate(frames):
        R = rows[k]
        for i in np.where(f['score'] >= thr)[0]:
            S['det'] += 1
            if R['matched'][i]:
                continue
            S['fp'] += 1
            v = pc[CLASSES[int(f['label'][i])]]
            v['fp'] += 1
            if R['far'][i]:
                S['far'] += 1
            if int(n_in[k][i]) == 0:
                S['fp_radar0'] += 1
                v['radar0'] += 1
                continue
            S['fp_eval'] += 1
            v['eval'] += 1
            if fs_defined[k]:
                if fs[k][i] >= STATIC_FRAC:
                    S['static_major'] += 1
                    v['static_major'] += 1
                if fs[k][i] > 0:
                    S['static_any'] += 1
    for c in pc:
        pc[c]['static_major_share_of_evaluable'] = round(
            pc[c]['static_major'] / max(pc[c]['eval'], 1), 4)
    S['static_major_share_of_all_fp'] = round(
        S['static_major'] / max(S['fp'], 1), 4)
    S['static_major_share_of_evaluable'] = round(
        S['static_major'] / max(S['fp_eval'], 1), 4)
    return S, pc


# --------------------------------------------------------------------------
# 6. Evaluator-style matching (for TP casualties), validated per frame
# --------------------------------------------------------------------------
def match_like_evaluator(ov, ignored_gt, ignored_det, min_overlap):
    """Python re-implementation of the GT loop of eval.compute_statistics_jit
    (compute_fp=True, score threshold 0).  Returns per-detection status
    (1 = evaluator TP, 2 = assigned to an ignored GT, 0 = counts as FP,
    -1 = other class) and tp/fp/fn, which the caller asserts against the
    numba function."""
    n_det = ov.shape[0]
    assigned = np.zeros(n_det, bool)
    status = np.full(n_det, 0, np.int64)
    status[ignored_det == -1] = -1
    tp = fn = 0
    for i in range(len(ignored_gt)):
        if ignored_gt[i] == -1:
            continue
        det_idx = -1
        valid = False
        max_overlap = 0.0
        assigned_ignored = False
        for j in range(n_det):
            if ignored_det[j] == -1 or assigned[j]:
                continue
            o = ov[j, i]
            if o > min_overlap and (o > max_overlap or assigned_ignored) \
                    and ignored_det[j] == 0:
                max_overlap, det_idx = o, j
                valid, assigned_ignored = True, False
            elif o > min_overlap and (not valid) and ignored_det[j] == 1:
                det_idx, valid, assigned_ignored = j, True, True
        if (not valid) and ignored_gt[i] == 0:
            fn += 1
        elif valid and (ignored_gt[i] == 1 or ignored_det[det_idx] == 1):
            assigned[det_idx] = True
            status[det_idx] = 2
        elif valid:
            tp += 1
            assigned[det_idx] = True
            status[det_idx] = 1
    fp = int(((status == 0) & ~assigned).sum())
    return status, tp, fp, fn


# --------------------------------------------------------------------------
# 7. Independent IoU cross-check sub-mode (numpy + shapely only)
# --------------------------------------------------------------------------
def xcheck_main(npz_path):
    import shapely
    from shapely.geometry import Polygon
    z = np.load(npz_path)
    A, B, K = z['A'], z['B'], z['K']
    cache = {}

    def poly(b):
        key = b.tobytes()
        p = cache.get(key)
        if p is None:
            c, s = np.cos(b[4]), np.sin(b[4])
            dx, dy = b[2] / 2, b[3] / 2      # official: column 2 along angle
            p = Polygon([(b[0]+dx*c-dy*s, b[1]+dx*s+dy*c),
                         (b[0]+dx*c+dy*s, b[1]+dx*s-dy*c),
                         (b[0]-dx*c+dy*s, b[1]-dx*s-dy*c),
                         (b[0]-dx*c-dy*s, b[1]-dx*s+dy*c)])
            cache[key] = p
        return p
    inter = np.empty(len(A))
    for i in range(len(A)):
        inter[i] = poly(A[i]).intersection(poly(B[i])).area
    d = np.abs(inter - K)
    print(json.dumps(OrderedDict(
        reference='shapely %s / GEOS' % shapely.__version__,
        n_pairs=int(len(A)), max_abs_diff_m2=float(d.max()),
        mean_abs_diff_m2=float(d.mean()),
        n_pairs_diff_gt_0p01_m2=int((d > 0.01).sum()),
        kernel_area_sum_m2=float(K.sum()),
        geos_area_sum_m2=float(inter.sum()))))


# --------------------------------------------------------------------------
# 8. Helpers
# --------------------------------------------------------------------------
def to_py(o):
    if isinstance(o, dict):
        return OrderedDict((str(k), to_py(v)) for k, v in o.items())
    if isinstance(o, (list, tuple)):
        return [to_py(v) for v in o]
    if isinstance(o, np.ndarray):
        return to_py(o.tolist())
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.integer):
        return int(o)
    if isinstance(o, np.floating):
        return float(o)
    return o


def gate_branch(v1_delta, cands):
    """cands: list of (name, overall_delta, {cls: delta}).  Returns
    (branch, go_via_V1, go_via_rule, best)."""
    best = max(cands, key=lambda t: t[1])
    go_v1 = bool(v1_delta >= 1.0)
    go_rule = bool(best[1] >= 0.3 and min(best[2].values()) >= -0.5)
    if go_v1 or go_rule:
        branch = 'GO'
    elif v1_delta < 0.5:
        branch = 'NO-GO'
    else:
        branch = 'IN-BETWEEN'
    return branch, go_v1, go_rule, best


def archived_match(thr, S, pc, arch_v2, thr_json):
    """[recomputed, archived, equal] for the autopsy headcount numbers."""
    if thr == 0.05:
        st = arch_v2['stats']
        pcx = arch_v2['per_class']
        tot = OrderedDict(
            (a, [int(S[a]), int(st[b])]) for a, b in [
                ('det', 'det'), ('fp', 'fp'), ('fp_radar0', 'fp_radar0'),
                ('fp_eval', 'fp_eval'), ('static_major', 'static_major'),
                ('static_any', 'static_any'), ('far', 'far')])
        per = OrderedDict((c, OrderedDict(
            (a, [int(pc[c][a]), int(pcx[c][b])]) for a, b in [
                ('fp', 'fp'), ('radar0', 'radar0'), ('eval', 'eval'),
                ('static_major', 'static_major')])) for c in CLASSES)
        eq = all(v[0] == v[1] for v in tot.values()) and all(
            v[0] == v[1] for c in per.values() for v in c.values())
        return OrderedDict(total=tot, per_class=per, equal=bool(eq))
    arch = thr_json.get('%.1f' % thr, {})
    if not arch:
        return None
    got = OrderedDict(fp=int(S['fp']), radar0=int(S['fp_radar0']),
                      eval=int(S['fp_eval']), static_major=int(S['static_major']))
    want = OrderedDict(fp=arch.get('fp'), radar0=arch.get('radar0'),
                       eval=arch.get('ev'), static_major=arch.get('smaj'))
    return OrderedDict(recomputed=got, archived=want,
                       equal=bool(all(got[k] == want[k] for k in got)))


# --------------------------------------------------------------------------
# 9. Main
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--xcheck', default=None,
                    help='internal: cross-check a pairs npz with shapely')
    ap.add_argument('--limit', type=int, default=0,
                    help='debug only: use the first N frames')
    ap.add_argument('--out-dir', default=OUT_DIR)
    args = ap.parse_args()
    if args.xcheck:
        xcheck_main(args.xcheck)
        return
    t_start = time.time()
    warnings.filterwarnings('ignore')
    os.makedirs(args.out_dir, exist_ok=True)
    tmpdir = tempfile.mkdtemp(prefix='static_fp_ap_')
    try:
        run(args.limit, t_start, tmpdir, args.out_dir)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)


def run(limit, t_start, tmpdir, out_dir):
    import torch
    torch.set_num_threads(4)
    out = OrderedDict()
    out['meta'] = OrderedDict(
        started_utc8=now_utc8(),
        script='tools/probe_static_fp_ap_bound_20261123.py',
        protocol='docs/evidence/static_fp_ap_bound_20261123/PROTOCOL.md',
        cuda_visible_devices=os.environ['CUDA_VISIBLE_DEVICES'],
        torch_cuda_available=bool(torch.cuda.is_available()),
        numpy=np.__version__, torch=torch.__version__)
    assert not out['meta']['torch_cuda_available']
    try:
        out['meta']['repo_head'] = subprocess.check_output(
            ['git', '-C', REPO, 'rev-parse', '--short', 'HEAD']).decode().strip()
    except Exception:  # noqa: BLE001
        pass
    if limit:
        out['meta']['debug_limit_frames'] = int(limit)

    ev = OrderedDict()
    install_kernel_substitute(ev)
    out['evaluator'] = ev

    # ------------------------------------------------------------ inputs
    with open(DUMP_META) as fh:
        meta = json.load(fh)
    z = np.load(DUMP, allow_pickle=False)
    sub = np.loadtxt(SUBSAMPLE).astype(int)
    assert len(z['sample_idx']) == len(sub)
    with open(PKL, 'rb') as fh:           # TJ4D val info pkl (project file)
        pk = pickle.load(fh, encoding='latin1')
    with open(LOOKUP) as fh:
        lk = json.load(fh)['frames']
    n = min(len(sub), limit) if limit else len(sub)
    sub = sub[:n]
    infos = [copy.deepcopy(pk[i]) for i in sub]
    frames = []
    for k in range(n):
        frames.append(dict(
            sample_idx=int(z['sample_idx'][k]),
            det7=z['final7_f%05d' % k].astype(np.float32),
            score=z['finalsc_f%05d' % k].astype(np.float32),
            label=z['finallab_f%05d' % k].astype(np.int64),
            gt7=z['gt7_f%05d' % k].astype(np.float32),
            gtlab=z['gtlab_f%05d' % k].astype(np.int64)))
    del z
    n_rows = sum(len(f['det7']) for f in frames)
    inf = OrderedDict(frames=n, detection_rows=int(n_rows))
    for c, cls in enumerate(CLASSES):
        rows = np.concatenate([f['det7'][f['label'] == c] for f in frames])
        hi = np.concatenate([f['det7'][(f['label'] == c) & (f['score'] >= 0.3)]
                             for f in frames])
        inf.setdefault('det_size_medians', OrderedDict())[cls] = dict(
            all=[round(float(np.median(rows[:, 3])), 3),
                 round(float(np.median(rows[:, 4])), 3)],
            hi=([round(float(np.median(hi[:, 3])), 3),
                 round(float(np.median(hi[:, 4])), 3)] if len(hi) else None))
    for c, cls in enumerate(CLASSES):
        inf['detections_%s' % cls] = int(sum(int((f['label'] == c).sum())
                                             for f in frames))
        inf['detections_score_ge_0p3_%s' % cls] = int(sum(
            int(((f['label'] == c) & (f['score'] >= 0.3)).sum())
            for f in frames))
        inf['gt_dump_%s' % cls] = int(sum(int((f['gtlab'] == c).sum())
                                          for f in frames))
    inf.update(
        rows_with_score_le_0=int(sum(int((f['score'] <= 0).sum())
                                     for f in frames)),
        score_min=float(min(f['score'].min() for f in frames)),
        score_max=float(max(f['score'].max() for f in frames)),
        frames_with_fewer_than_300_rows=int(sum(len(f['det7']) < 300
                                                for f in frames)),
        subsample_strictly_increasing=bool(np.all(np.diff(sub) > 0)))
    diff = np.concatenate([i['annos']['difficulty'] for i in infos])
    inf['gt_pkl_difficulty_hist'] = OrderedDict(
        (str(k), int(v)) for k, v in zip(*np.unique(diff, return_counts=True)))
    nh = {}
    for i in infos:
        for nm in i['annos']['name']:
            nh[str(nm)] = nh.get(str(nm), 0) + 1
    inf['gt_pkl_names'] = OrderedDict(sorted(nh.items()))
    no_ego = [f['sample_idx'] for f in frames
              if ego_velocity(lk, f['sample_idx']) is None]
    inf['frames_without_ego_motion_entry'] = dict(
        n=len(no_ego), sample_idx=no_ego)
    inf['detections_in_frames_without_ego_motion'] = int(sum(
        len(frames[k]['det7']) for k in range(n)
        if ego_velocity(lk, frames[k]['sample_idx']) is None))
    out['inputs'] = OrderedDict(
        dump=DUMP, dump_meta=DUMP_META, subsample_txt=SUBSAMPLE,
        info_pkl=PKL, radar_raw=VEL_RAW, radar_reduced=VEL_RED,
        ego_lookup=LOOKUP, autopsy_script=AUTOPSY,
        autopsy_result_json=AUTOPSY_RES, autopsy_thresholds_json=AUTOPSY_THR,
        checkpoint_named_by_dump_meta=meta.get('checkpoint'),
        config_named_by_dump_meta=meta.get('config'),
        dump_meta_test_cfg=meta.get('test_cfg'),
        dump_meta_gt_per_class_480=meta.get('gt_per_class'),
        dump_file_mtime_utc8=(datetime.fromtimestamp(
            os.path.getmtime(DUMP), timezone.utc) + timedelta(hours=8)
        ).strftime('%Y-%m-%d %H:%M:%S UTC+8'),
        facts=inf)
    log('inputs loaded: %d frames, %d detection rows' % (n, n_rows))

    # frame <-> info alignment, GT provenance (dump GT == dataset conversion)
    from mmdet3d.core.bbox.structures import CameraInstance3DBoxes, Box3DMode
    gt_diff = 0.0
    n_pkl_4 = n_dump = 0
    for f, info in zip(frames, infos):
        assert int(info['image']['image_idx']) == f['sample_idx']
        an = info['annos']
        g = np.concatenate([an['location'], an['dimensions'],
                            an['rotation_y'][..., np.newaxis]],
                           axis=1).astype(np.float32)
        rect = info['calib']['R0_rect'].astype(np.float32)
        tr = info['calib']['Tr_velo_to_cam'].astype(np.float32)
        lid = CameraInstance3DBoxes(g).convert_to(Box3DMode.LIDAR,
                                                  np.linalg.inv(rect @ tr))
        keep = np.array([nm in CLASSES for nm in an['name']])
        assert keep.sum() >= len(f['gt7']), (keep.sum(), len(f['gt7']))
        # every dump GT row must be one of the info-pkl GT boxes (same class,
        # centre within 1 cm after the dataset's own camera->LiDAR conversion)
        if len(f['gt7']):
            src = lid.tensor[:, :7].numpy()[keep]
            src_cls = np.array([CLASSES.index(s) for s in an['name'] if s in CLASSES])
            for row, c in zip(f['gt7'], f['gtlab']):
                d = np.linalg.norm(src[:, :3] - row[:3], axis=1)
                d[src_cls != c] = np.inf
                j = int(np.argmin(d))
                assert d[j] < 1e-2, (d[j],)
                gt_diff = max(gt_diff, float(np.abs(src[j, 3:] - row[3:]).max()))
        # dump GT (pipeline output) is the leading subset of the info-pkl GT
        # of the 4 classes; the evaluator uses the full info['annos']
        n_pkl_4 += int(keep.sum())
        n_dump += len(f['gt7'])
    assert gt_diff < 1e-3, gt_diff
    inf['gt_dump_vs_dataset_conversion_max_abs_diff'] = gt_diff
    inf['gt_4class_in_info_pkl'] = int(n_pkl_4)
    inf['gt_4class_in_dump'] = int(n_dump)
    inf['gt_in_info_pkl_but_not_in_dump'] = int(n_pkl_4 - n_dump)
    # TJ4DDataset.evaluate: gt_annos = [info['annos'] for info in data_infos]
    gt_proto = [copy.deepcopy(i['annos']) for i in infos]

    # -------------------------------------------------- detection export
    DS = load_dataset_class()
    annos_v0, vis_masks, exp_facts = export_detections(frames, infos, DS)
    n_vis = sum(int(m.sum()) for m in vis_masks)
    exp_facts.update(
        rows_in=int(n_rows), rows_visible_to_evaluator=int(n_vis),
        rows_dropped_by_export_filter=int(n_rows - n_vis),
        filter='image-FOV + pcd_limit_range %s (convert_valid_bboxes)'
               % PCD_LIMIT_RANGE)
    out['evaluator']['detection_export'] = exp_facts
    log('export: %d rows in, %d visible to the evaluator; %s' % (
        n_rows, n_vis, dict(exp_facts)))

    # -------------------------------- overlaps (the call the evaluator makes)
    with hush():
        overlaps, _, _, _ = E.calculate_iou_partly(
            annos_v0, copy.deepcopy(gt_proto), 2, min(200, n))
    assert len(overlaps) == n

    # ------------------------- kernel cross-check vs shapely/GEOS (subprocess)
    A_l, B_l, K_l = [], [], []
    for k in range(n):
        a, g = annos_v0[k], gt_proto[k]
        if len(a['score']) == 0 or len(g['name']) == 0:
            continue
        d5 = np.concatenate([a['location'][:, [0, 2]],
                             a['dimensions'][:, [0, 2]],
                             a['rotation_y'][:, None]], 1).astype(np.float64)
        g5 = np.concatenate([g['location'][:, [0, 2]],
                             g['dimensions'][:, [0, 2]],
                             g['rotation_y'][:, None]], 1).astype(np.float64)
        kk = rotate_iou_ccw(d5, g5, 2)     # what d3_box_overlap calls inside
        A_l.append(np.repeat(d5, len(g5), axis=0))
        B_l.append(np.tile(g5, (len(d5), 1)))
        K_l.append(kk.reshape(-1))
    pairs_path = os.path.join(tmpdir, 'pairs.npz')
    np.savez(pairs_path, A=np.concatenate(A_l), B=np.concatenate(B_l),
             K=np.concatenate(K_l))
    del A_l, B_l, K_l
    r = subprocess.run([sys.executable, os.path.abspath(__file__), '--xcheck',
                        pairs_path], stdout=subprocess.PIPE,
                       stderr=subprocess.PIPE, universal_newlines=True)
    assert r.returncode == 0, r.stderr[-3000:]
    ev['kernel_cross_check'] = OrderedDict(json.loads(
        r.stdout.strip().splitlines()[-1]))
    ev['kernel_cross_check']['scope'] = (
        'every (detection, GT) BEV pair of V0 on these frames; intersection '
        'area in m^2; substitute kernel vs shapely/GEOS')
    ev['not_validated'] = [
        'equality with the official CUDA rotated-IoU kernel '
        '(mmdet3d.ops boxes_overlap_bev): cannot run in a CPU-only process',
        'equality with any recorded official AP: no official per-frame '
        'predictions exist for these %d frames' % n,
        'the 2D / BEV / AOS metrics of the evaluator: not used']
    log('kernel xcheck vs GEOS: %s' % dict(ev['kernel_cross_check']))

    # ------------------------------------------------------------- labels
    label_sets = OrderedDict()
    for ls_name, cfg in LABEL_SETS.items():
        per_frame = []
        for f in frames:
            if cfg['vel'] == VEL_RAW:
                if 'pts' not in f:
                    f['pts'] = load_radar(VEL_RAW, f['sample_idx'])
                pts = f['pts']
            else:
                pts = load_radar(cfg['vel'], f['sample_idx'])
            per_frame.append(label_frame(pts, f['det7'],
                                         ego_velocity(lk, f['sample_idx']),
                                         cfg['footprint']))
        label_sets[ls_name] = per_frame
    checks = OrderedDict()
    lab_summary = OrderedDict()
    for ls_name, pf in label_sets.items():
        cfg = LABEL_SETS[ls_name]
        per_cls = OrderedDict()
        for c, cls in enumerate(CLASSES):
            cnt = OrderedDict(detections=0, static_major=0, radar_empty=0,
                              evaluable=0, det_score_ge_0p3=0,
                              static_major_score_ge_0p3=0)
            for k, f in enumerate(frames):
                m = vis_masks[k] & (f['label'] == c)
                hi = m & (f['score'] >= 0.3)
                lab = pf[k]
                cnt['detections'] += int(m.sum())
                cnt['static_major'] += int(lab['static_major'][m].sum())
                cnt['radar_empty'] += int(lab['radar_empty'][m].sum())
                cnt['evaluable'] += int(lab['evaluable'][m].sum())
                cnt['det_score_ge_0p3'] += int(hi.sum())
                cnt['static_major_score_ge_0p3'] += int(
                    lab['static_major'][hi].sum())
            cnt['static_major_share_of_evaluable'] = round(
                cnt['static_major'] / max(cnt['evaluable'], 1), 4)
            per_cls[cls] = cnt
        lab_summary[ls_name] = OrderedDict(
            footprint=cfg['footprint'], radar=cfg['vel'], per_class=per_cls)
    out['labels'] = lab_summary

    # vectorised 'aut' labels == verbatim autopsy expressions, row by row
    aut_rows = autopsy_per_detection(frames, lk)
    n_chk = 0
    for k, f in enumerate(frames):
        R = aut_rows[k]
        lab = label_sets['aut'][k]
        for i in np.where(f['score'] >= 0.05)[0]:
            assert int(R['n_in'][i]) == int(lab['n_in'][i]), (k, i)
            if int(R['n_in'][i]):
                assert abs(R['fs'][i] - lab['static_fraction'][i]) < 1e-12
                assert bool(R['fs'][i] >= STATIC_FRAC) == bool(
                    lab['static_major'][i])
                n_chk += 1
    checks['aut_vectorised_equals_verbatim_autopsy_rows'] = n_chk
    log('labels done; verbatim equality on %d evaluable rows' % n_chk)

    # ------------------------------------------- autopsy headcount + recount
    with open(AUTOPSY_RES) as fh:
        arch_v2 = json.load(fh)
    with open(AUTOPSY_THR) as fh:
        thr_json = json.load(fh)
    geo_n_in = [label_sets['geo'][k]['n_in'] for k in range(n)]
    geo_fs = [label_sets['geo'][k]['static_fraction'] for k in range(n)]
    geo_def = [label_sets['geo'][k]['vres_defined'] for k in range(n)]
    reproduction, recount = OrderedDict(), OrderedDict()
    for thr in (0.05, 0.1, 0.2, 0.3):
        key = '%.2f' % thr
        S, pc = count_like_autopsy(frames, aut_rows, thr,
                                   [R['n_in'] for R in aut_rows],
                                   [R['fs'] for R in aut_rows],
                                   [R['fs_defined'] for R in aut_rows])
        reproduction[key] = OrderedDict(
            recomputed=OrderedDict(total=S, per_class=pc),
            vs_archived=None if limit else archived_match(
                thr, S, pc, arch_v2, thr_json))
        S2, pc2 = count_like_autopsy(frames, aut_rows, thr, geo_n_in, geo_fs,
                                     geo_def)
        recount[key] = OrderedDict(total=S2, per_class=pc2)
    checks['autopsy_headcount'] = OrderedDict(
        definition='score >= thr; same-class poly_iou > 0.1 = matched (the '
                   'autopsy matching is kept in BOTH columns); FP split into '
                   'radar-empty / evaluable; static-major among evaluable',
        footprint_aut_verbatim=reproduction,
        footprint_geo_recount=recount)
    log('autopsy headcount (verbatim footprint) reproduced: %s' % [
        (k, v['vs_archived'] and v['vs_archived'].get('equal'))
        for k, v in reproduction.items()])

    # ------------------------------------------------------- footprint check
    fc = OrderedDict()
    for c, cls in enumerate(CLASSES):
        a_l, b_l = [], []
        for f in frames:
            sel = (f['label'] == c) & (f['score'] >= 0.3)
            g = np.where(f['gtlab'] == c)[0]
            if not sel.any() or not len(g):
                continue
            d = f['det7'][sel].astype(np.float64)
            G = f['gt7'][g].astype(np.float64)
        # rect rows for rect_iou: (cx, cy, extent along yaw, extent across, yaw)
            g5 = np.c_[G[:, 0], G[:, 1], G[:, 3], G[:, 4], G[:, 6]]
            a_l.append(rect_iou(             # slot 3 along yaw (box class /
                np.c_[d[:, 0], d[:, 1], d[:, 3], d[:, 4], d[:, 6]],   # evaluator)
                g5).max(1))
            b_l.append(rect_iou(             # slot 4 along yaw (autopsy)
                np.c_[d[:, 0], d[:, 1], d[:, 4], d[:, 3], d[:, 6]],
                g5).max(1))
        a = np.concatenate(a_l) if a_l else np.zeros(0)
        b = np.concatenate(b_l) if b_l else np.zeros(0)
        fc[cls] = OrderedDict(
            detections_score_ge_0p3=int(len(a)),
            box_class_footprint=OrderedDict(
                [('iou_gt_%s' % t, round(float((a > t).mean()), 4))
                 for t in (0.1, 0.25, 0.5)] + [('mean_iou', round(float(a.mean()), 4))]),
            autopsy_footprint=OrderedDict(
                [('iou_gt_%s' % t, round(float((b > t).mean()), 4))
                 for t in (0.1, 0.25, 0.5)] + [('mean_iou', round(float(b.mean()), 4))]))
    checks['footprint'] = OrderedDict(
        what='for each detection with score >= 0.3: BEV IoU with the best '
             'same-class GT box, computed with the footprint of the box class '
             'used by the evaluator and GT (slot 3 along yaw) and with the '
             'autopsy footprint for the detection (slot 4 along yaw)',
        per_class=fc)

    # ------------------------------------------------------------ TP flags
    tp = OrderedDict()
    for cls in CLASSES:
        thr = AP_IOU[cls]
        gtl, dtl, igt, idt, dc, _, nvalid = E._prepare_data(
            copy.deepcopy(gt_proto), annos_v0, EVAL_IDX[cls], 1)
        loose_l, loosem_l, eval_l = [], [], []
        tot = [0, 0, 0]
        for k in range(n):
            status, tp_c, fp_c, fn_c = match_like_evaluator(
                overlaps[k], igt[k], idt[k], thr)
            ref = E.compute_statistics_jit(
                overlaps[k], gtl[k], dtl[k], igt[k], idt[k], dc[k], 2,
                min_overlap=thr, thresh=0.0, compute_fp=True)
            assert (tp_c, fp_c, fn_c) == (int(ref[0]), int(ref[1]), int(ref[2])), \
                (cls, k, (tp_c, fp_c, fn_c), ref[:3])
            tot[0] += tp_c
            tot[1] += fp_c
            tot[2] += fn_c
            same_d = annos_v0[k]['name'] == cls
            nv = int(same_d.sum())
            same_g = np.array([nm == cls for nm in gt_proto[k]['name']], bool)
            same_gm = same_g & (igt[k] == 0)
            if same_d.any() and same_g.any():
                best = overlaps[k][np.ix_(same_d, same_g)].max(1)
            else:
                best = np.full(nv, -1.0)
            if same_d.any() and same_gm.any():
                best_m = overlaps[k][np.ix_(same_d, same_gm)].max(1)
            else:
                best_m = np.full(nv, -1.0)
            n_vis_k = len(annos_v0[k]['score'])
            # flags over ALL evaluator-visible rows of the frame (False for
            # other classes), so they can be combined with label arrays
            full = [np.zeros(n_vis_k, bool) for _ in range(3)]
            full[0][same_d], full[1][same_d] = best >= thr, best_m >= thr
            full[2][same_d] = status[same_d] == 1
            loose_l.append(full[0])
            loosem_l.append(full[1])
            eval_l.append(full[2])
        tp[cls] = OrderedDict(iou=thr, tp_loose=loose_l, tp_loose_mod=loosem_l,
                              tp_eval=eval_l,
                              evaluator_counts=OrderedDict(
                                  tp=tot[0], fp=tot[1], fn=tot[2],
                                  num_valid_gt=int(nvalid),
                                  reimplementation_matches_every_frame=True))
        log('TP flags %s: evaluator moderate counts tp/fp/fn = %s' % (
            cls, tuple(tot)))

    # -------------------------------------------------------------- variants
    res_v0 = evaluate(gt_proto, annos_v0, CLASSES)
    rd_v0 = res_v0.pop('_rd')
    out['baseline'] = OrderedDict(
        v0_480_frames=OrderedDict(
            (c, round(res_v0[c]['moderate'], 4)) for c in CLASSES),
        v0_overall=round(res_v0['Overall'], 4),
        v0_all_difficulties=OrderedDict((c, dict(res_v0[c])) for c in CLASSES),
        v0_bev_and_2d_for_reference=OrderedDict(
            (c, OrderedDict(
                bev_moderate=rd_v0['KITTI/%s_BEV_moderate_%s' % (c, AP_TAG[c])],
                bbox_moderate=rd_v0['KITTI/%s_2D_moderate_%s' % (c, AP_TAG[c])],
                bev_overall=rd_v0['KITTI/Overall_BEV_moderate'],
                bbox_overall=rd_v0['KITTI/Overall_2D_moderate']))
            for c in CLASSES),
        no_class_at_zero=bool(all(res_v0[c]['moderate'] > 0 for c in CLASSES)))
    # side number: what a winding-only repair of the working-tree kernel
    # (its own w/l convention) would report for V0
    E.d3_box_overlap = d3_box_overlap_winding_only
    E.rotate_iou_cpu = (lambda b, q, criterion=-1: rotate_iou_ccw(
        b, q, criterion, official=False))
    res_v0_wt = evaluate(gt_proto, annos_v0, CLASSES)
    E.d3_box_overlap = d3_box_overlap_substitute
    E.rotate_iou_cpu = rotate_iou_ccw
    out['baseline']['v0_with_working_tree_wl_convention'] = OrderedDict(
        note='V0 recomputed with eval.py\'s own along-angle convention (no '
             'column swap) after repairing only the vertex order; shown to '
             'quantify the second defect of the working-tree CPU kernel, '
             'not used anywhere else',
        values=OrderedDict((c, round(res_v0_wt[c]['moderate'], 4))
                           for c in CLASSES),
        overall=round(res_v0_wt['Overall'], 4))
    log('V0: %s Overall %.4f' % (' '.join(
        '%s=%.4f' % (c, res_v0[c]['moderate']) for c in CLASSES),
        res_v0['Overall']))
    ref = OrderedDict()
    if os.path.isfile(CKPT_LOG):
        with open(CKPT_LOG) as fh:
            vals = [json.loads(l) for l in fh if l.startswith('{')]
        vals = [v for v in vals if v.get('mode') == 'val']
        if vals:
            last = vals[-1]
            ref = OrderedDict(log=CKPT_LOG, epoch=last.get('epoch'))
            ref['values'] = OrderedDict(
                [(c, last.get('pts_bbox/KITTI/%s_3D_moderate_%s' % (c, AP_TAG[c])))
                 for c in CLASSES] + [
                    ('Overall', last.get('pts_bbox/KITTI/Overall_3D_moderate'))])
            ref['note'] = ('recorded training-time val of that work_dir on '
                           'all %s frames with the official CUDA kernel; '
                           'different frame set, so plausibility reference '
                           'only, NOT a validation of V0' % last.get(
                               'sample_idx', 2040))
    out['baseline']['full_val_reference_of_named_checkpoint'] = ref

    name_vis = [np.array([CLASSES[int(c)] for c in frames[k]['label']],
                         dtype=object)[vis_masks[k]] for k in range(n)]
    variants_out, gate_out, cas_out = OrderedDict(), OrderedDict(), OrderedDict()
    max_ident = 0.0
    for ls_name, pf in label_sets.items():
        sm = [pf[k]['static_major'][vis_masks[k]] for k in range(n)]
        r0 = [pf[k]['radar_empty'][vis_masks[k]] for k in range(n)]

        def hits_for(kind, gate):
            hs = []
            for k in range(n):
                h = (sm[k] | r0[k]) if kind == 'V2' else sm[k].copy()
                if kind in ('V1', 'V2'):
                    for cls in CLASSES:
                        h = h & ~tp[cls]['tp_loose'][k]
                if gate != 'all':
                    h = h & (name_vis[k] == gate)
                hs.append(h)
            return hs

        results = OrderedDict()
        base = OrderedDict((c, res_v0[c]['moderate']) for c in CLASSES)
        results['V0'] = dict(table=base, overall=res_v0['Overall'])
        for name, kind, gate, factor in VARIANT_SPECS:
            hits = hits_for(kind, gate)
            touched = CLASSES if gate == 'all' else [gate]
            dt = [derive_annos(a, h, factor) for a, h in zip(annos_v0, hits)]
            res = evaluate(gt_proto, dt, touched)
            table = OrderedDict((c, res[c]['moderate'] if c in touched
                                 else base[c]) for c in CLASSES)
            results[name] = dict(
                table=table, overall=float(np.mean(list(table.values()))),
                hit=OrderedDict(
                    (cls, int(sum(int(h[name_vis[k] == cls].sum())
                                  for k, h in enumerate(hits))))
                    for cls in CLASSES))
        for kind in ('V3_rule_remove', 'V4_rule_downweight_f0.5',
                     'V4_rule_downweight_f0.1'):
            for cls in CLASSES:
                max_ident = max(max_ident, abs(
                    results[kind + '[all]']['table'][cls]
                    - results['%s[%s]' % (kind, cls)]['table'][cls]))
        assert max_ident < 1e-9, max_ident

        dsum = OrderedDict()
        for name, r in results.items():
            dsum[name] = OrderedDict(
                absolute=OrderedDict((c, round(r['table'][c], 4))
                                     for c in CLASSES),
                overall_absolute=round(r['overall'], 4),
                delta=OrderedDict(
                    (c, round(r['table'][c] - base[c], 4)) for c in CLASSES),
                overall_delta=round(r['overall'] - res_v0['Overall'], 4),
                hit_detections=r.get('hit'))
        cands = [(nm, dsum[nm]['overall_delta'],
                  {c: dsum[nm]['delta'][c] for c in CLASSES})
                 for nm in results if nm != 'V0' and not nm.startswith(('V1', 'V2'))]
        v1d = dsum['V1_oracle_remove']['overall_delta']
        branch, go_v1, go_rule, best = gate_branch(v1d, cands)
        br2, _, go2, best2 = gate_branch(
            v1d, [t for t in cands if not t[0].endswith('[all]')])
        variants_out[ls_name] = dsum
        gate_out[ls_name] = OrderedDict(
            is_primary=(ls_name == PRIMARY),
            V1_overall_delta=round(v1d, 4), V1_go_condition_holds=go_v1,
            best_V3_V4_variant=OrderedDict(
                name=best[0], overall_delta=round(best[1], 4),
                worst_class_delta=round(min(best[2].values()), 4),
                no_class_drops_more_than_0p5=bool(min(best[2].values()) >= -0.5),
                go_condition_holds=go_rule),
            branch=branch,
            literal_single_class_gated_only=OrderedDict(
                best_variant=best2[0], overall_delta=round(best2[1], 4),
                worst_class_delta=round(min(best2[2].values()), 4),
                go_condition_holds=go2, branch=br2))
        log('gate[%s]: %s | V1 dOverall=%+.4f | best rule %s %+.4f (worst '
            'class %+.4f)' % (ls_name, branch, v1d, best[0], best[1],
                              min(best[2].values())))

        cas = OrderedDict()
        for cls in CLASSES:
            te = np.concatenate(tp[cls]['tp_eval'])
            tl = np.concatenate(tp[cls]['tp_loose_mod'])
            # TP flags are False on rows of other classes, so no class mask
            # is needed for the intersections
            smc = np.concatenate(sm)
            r0c = np.concatenate(r0)
            n_e, n_l = int(te.sum()), int(tl.sum())
            cas[cls] = OrderedDict(
                tp_evaluator=n_e,
                tp_evaluator_static_major=int((te & smc).sum()),
                tp_evaluator_static_major_share=round(
                    float((te & smc).sum() / max(n_e, 1)), 4),
                tp_evaluator_radar_empty=int((te & r0c).sum()),
                tp_loose_moderate=n_l,
                tp_loose_moderate_static_major=int((tl & smc).sum()),
                tp_loose_moderate_static_major_share=round(
                    float((tl & smc).sum() / max(n_l, 1)), 4))
        cas_out[ls_name] = cas

    out['tp_counts_moderate'] = OrderedDict(
        (cls, OrderedDict(iou=tp[cls]['iou'],
                          **dict(tp[cls]['evaluator_counts'])))
        for cls in CLASSES)
    out['tp_casualties'] = OrderedDict(
        definition=OrderedDict(            tp_evaluator='detections the evaluator itself counts as TP for '
                         'that class at moderate difficulty (one-to-one '
                         'matching, IoU > class threshold, score > 0): the '
                         'detections whose removal can cost AP',
            tp_loose_moderate='detections with 3D IoU >= class threshold and '
                              '>= 1 same-class moderate-range (d <= 70 m) GT',
            static_major='hit by the inference-time rule (V3 / V4)'),
        per_label_set=cas_out)
    out['variants'] = variants_out
    out['checks'] = checks
    out['gate'] = OrderedDict(
        text=['GO: V1 Overall delta >= +1.0, OR the best single V3/V4 variant '
              'has Overall delta >= +0.3 with no class AP dropping more than '
              '0.5.',
              'NO-GO: V1 Overall delta < +0.5.',
              'IN-BETWEEN: anything else.'],
        primary_label_set=PRIMARY,
        branch_primary=gate_out[PRIMARY]['branch'],
        per_label_set=gate_out,
        single_class_gating_equals_all_class_gating_max_abs_diff=max_ident)

    out['meta']['finished_utc8'] = now_utc8()
    out['meta']['wall_seconds'] = round(time.time() - t_start, 1)
    out = to_py(out)
    with open(os.path.join(out_dir, 'result.json'), 'w') as fh:
        json.dump(out, fh, indent=1)
    write_report(out, out_dir)
    log('done in %.0f s; branch (primary %s) = %s' % (
        time.time() - t_start, PRIMARY, out['gate']['branch_primary']))


def write_report(out, out_dir):
    cls_order = CLASSES + ['Overall']
    L = []
    A = L.append
    A('# Static-FP AP bound -- report (CPU-only, read-only measurement)')
    A('')
    A('Protocol: `PROTOCOL.md` in this directory (pre-registered before any '
      'AP was computed). Script: `tools/probe_static_fp_ap_bound_20261123.py`. '
      'All numbers: `result.json`.')
    A('Run %s -> %s (UTC+8), wall %.0f s.' % (
        out['meta']['started_utc8'], out['meta']['finished_utc8'],
        out['meta']['wall_seconds']))
    A('')
    A('## 1. Gate (applied mechanically)')
    A('')
    for t in out['gate']['text']:
        A('- ' + t)
    A('')
    A('| label set | V1 Overall delta | best V3/V4 variant | Overall delta | '
      'worst class delta | no class < -0.5 | branch |')
    A('|---|---|---|---|---|---|---|')
    for ls, g in out['gate']['per_label_set'].items():
        b = g['best_V3_V4_variant']
        A('| %s%s | %+.3f | `%s` | %+.3f | %+.3f | %s | **%s** |' % (
            ls, ' (PRIMARY)' if g['is_primary'] else '',
            g['V1_overall_delta'], b['name'], b['overall_delta'],
            b['worst_class_delta'],
            'yes' if b['no_class_drops_more_than_0p5'] else 'NO', g['branch']))
    A('')
    for ls, g in out['gate']['per_label_set'].items():
        s = g['literal_single_class_gated_only']
        A('- `%s`, literal reading "single-class-gated variant only": best '
          '`%s` %+.3f (worst class %+.3f) -> branch %s.' % (
              ls, s['best_variant'], s['overall_delta'], s['worst_class_delta'],
              s['branch']))
    A('')
    A('## 2. Result tables (3D moderate AP; first row = V0 absolute, other '
      'rows = delta vs V0)')
    A('')
    for ls in LABEL_SETS:
        A('### Label set `%s`%s' % (ls, ' (PRIMARY)' if ls == PRIMARY
                                    else ' (sensitivity)'))
        A('')
        A('| variant | Pedestrian | Cyclist | Car | Truck | Overall |')
        A('|---|---|---|---|---|---|')
        v = out['variants'][ls]
        b0 = v['V0']['absolute']
        A('| **V0 (absolute)** | ' + ' | '.join('%.2f' % b0[c]
                                                 for c in CLASSES) +
          ' | **%.2f** |' % v['V0']['overall_absolute'])
        for name, r in v.items():
            if name == 'V0':
                continue
            A('| %s | ' % name + ' | '.join('%+.2f' % r['delta'][c]
                                            for c in CLASSES) +
              ' | **%+.2f** |' % r['overall_delta'])
        A('')
    A('AP scale note: `eval.py::get_mAP` sums the 41-point precision envelope '
      'and divides by 40, so every AP here is 41/40 x the conventional 41-point '
      'mean (deltas scale the same way). This is the project\'s own '
      'convention and was left untouched.')
    A('')
    A('Detections hit per class by the inference-time rule (static-major), '
      'label set `%s`:' % PRIMARY)
    A('')
    A('| variant | Pedestrian | Cyclist | Car | Truck | total |')
    A('|---|---|---|---|---|---|')
    for name in ('V1_oracle_remove', 'V2_oracle_remove_radar0',
                 'V3_rule_remove[all]', 'V4_rule_downweight_f0.5[all]',
                 'V4_rule_downweight_f0.1[all]'):
        h = out['variants'][PRIMARY][name]['hit_detections']
        A('| %s | %s | %d |' % (name, ' | '.join(str(h[c]) for c in CLASSES),
                              sum(h[c] for c in CLASSES)))
    A('')
    A('Absolute values of every cell: `result.json` -> `variants`.')
    A('')
    A('## 3. TP casualties (true positives that are static-major)')
    A('')
    A('| label set | class | evaluator TP | hit by rule | share | radar-empty '
      'TP | loose TP (moderate GT) | hit | share |')
    A('|---|---|---|---|---|---|---|---|---|')
    for ls, per in out['tp_casualties']['per_label_set'].items():
        for cls in CLASSES:
            c = per[cls]
            A('| %s | %s | %d | %d | %.1f%% | %d | %d | %d | %.1f%% |' % (
                ls, cls, c['tp_evaluator'], c['tp_evaluator_static_major'],
                100 * c['tp_evaluator_static_major_share'],
                c['tp_evaluator_radar_empty'], c['tp_loose_moderate'],
                c['tp_loose_moderate_static_major'],
                100 * c['tp_loose_moderate_static_major_share']))
    A('')
    A('## 4. Step A: baseline validity')
    A('')
    b = out['baseline']
    f0 = out['inputs']['facts']
    A('- V0 (%d frames): ' % f0['frames'] + ', '.join(
        '%s %.2f' % (c, b['v0_480_frames'][c]) for c in CLASSES) +
      ', Overall %.2f; no class at 0: %s.' % (b['v0_overall'],
                                              b['no_class_at_zero']))
    ref = b['full_val_reference_of_named_checkpoint']
    if ref:
        A('- Plausibility reference only (NOT a validation): the checkpoint '
          'named by the dump meta (`%s`) has a recorded training-time val at '
          'epoch %s of %s -- %s.' % (
              out['inputs']['checkpoint_named_by_dump_meta'], ref.get('epoch'),
              ', '.join('%s %.2f' % (c, ref['values'][c]) for c in cls_order),
              ref.get('note')))
    ev = out['evaluator']
    A('- The project evaluator could NOT be driven as-is on this CPU-only '
      'process. Working-tree `eval.py`: `rotate_iou_cpu` returns IoU %.1f for '
      'two identical boxes (1.0 expected); `d3_box_overlap` on CPU: %s.' % (
          ev['working_tree_rotate_iou_cpu__identity_box_iou'],
          ev['working_tree_d3_box_overlap_on_cpu']))
    wt = b.get('v0_with_working_tree_wl_convention')
    if wt:
        A('- Second defect, quantified: with only the vertex order repaired, '
          'the working-tree kernel still treats the KITTI width (column 3) as '
          'the along-heading extent, whereas the official kernel '
          '(`rotate_iou.py::_center_to_corner_format`, fed `[x, z, l, w, ry]` '
          'by `d3_box_overlap`) uses the length (column 2). V0 under that '
          'convention: %s, Overall %.2f (vs %.2f with the official '
          'convention). Not used anywhere else.' % (
              ', '.join('%s %.2f' % (c, wt['values'][c]) for c in CLASSES),
              wt['overall'], b['v0_overall']))
    A('- Substitute: the same `eval.py` logic run unmodified in-process '
      '(`kitti_eval` called with the dataset\'s default eval_types -> '
      '`eval_class` -> `clean_data` / `compute_statistics_jit` / '
      '`get_thresholds` / `fused_compute_statistics`); only the rotated-'
      'rectangle intersection area is replaced, by eval.py\'s own kernel fed '
      'in the official convention (length along heading) with vertices in '
      'counter-clockwise order. No repository file modified.')
    xc = ev['kernel_cross_check']
    A('- Validated: substitute kernel vs shapely/GEOS (%s) on all %s '
      '(detection, GT) pairs of V0: max |diff| %.2e m^2, mean %.2e m^2, %s '
      'pairs differ by > 0.01 m^2.' % (
          xc['reference'], xc['n_pairs'], xc['max_abs_diff_m2'],
          xc['mean_abs_diff_m2'], xc['n_pairs_diff_gt_0p01_m2']))
    ex = ev['detection_export']
    A('- Validated: detection export goes through the dataset class\'s own '
      '`bbox2result_kitti` / `convert_valid_bboxes` on a stub self (%s values '
      'compared bit-exact with a verbatim copy; %s rows in, %s visible, %s '
      'dropped by the image-FOV + range filter).' % (
          ex.get('values_compared_bit_exact'), ex['rows_in'],
          ex['rows_visible_to_evaluator'], ex['rows_dropped_by_export_filter']))
    f = out['inputs']['facts']
    A('- Validated: every GT box of the dump is a box of the info pkl after '
      'the dataset\'s own camera->LiDAR conversion (max abs diff %.1e); the '
      'evaluator uses the full info-pkl GT (%s GT of the 4 classes, of which '
      '%s are not in the dump because the data pipeline dropped them; dump '
      '%s); Overall == official `Overall_3D_moderate` == mean of the 4 class '
      'values; single-class gating == all-class gating per class (max abs '
      'diff %.1e); the matching re-implementation used for TP casualties '
      'reproduces the evaluator TP/FP/FN counts on every frame (moderate: %s).'
      % (
          f['gt_dump_vs_dataset_conversion_max_abs_diff'],
          f['gt_4class_in_info_pkl'], f['gt_in_info_pkl_but_not_in_dump'],
          f['gt_4class_in_dump'],
          out['gate']['single_class_gating_equals_all_class_gating_max_abs_diff'],
          '; '.join('%s tp/fp/fn %d/%d/%d' % (
              c, v['tp'], v['fp'], v['fn'])
              for c, v in out['tp_counts_moderate'].items())))
    for t in ev['not_validated']:
        A('- NOT validated: %s.' % t)
    A('')
    A('## 5. Step B: labels, autopsy reproduction, footprint check')
    A('')
    A('- Frames without an ego-motion entry (v_res undefined; per the autopsy '
      'convention no detection there is labelled static-major): %d of %d '
      '(%s detection rows).' % (
          f['frames_without_ego_motion_entry']['n'], f['frames'],
          f['detections_in_frames_without_ego_motion']))
    A('- Vectorised `aut` labels equal the verbatim autopsy expressions on %s '
      'evaluable rows (score >= 0.05).' %
      out['checks']['aut_vectorised_equals_verbatim_autopsy_rows'])
    A('')
    A('Static labels over all evaluator-visible detections:')
    A('')
    A('| label set | class | detections | evaluable | radar-empty | '
      'static-major | static-major / evaluable | score >= 0.3: n | '
      'static-major |')
    A('|---|---|---|---|---|---|---|---|---|')
    for ls, per in out['labels'].items():
        if ls in ('footprint_check',):
            continue
        for cls in CLASSES:
            c = per['per_class'][cls]
            A('| %s | %s | %d | %d | %d | %d | %.1f%% | %d | %d |' % (
                ls, cls, c['detections'], c['evaluable'], c['radar_empty'],
                c['static_major'], 100 * c['static_major_share_of_evaluable'],
                c['det_score_ge_0p3'], c['static_major_score_ge_0p3']))
    A('')
    A('')
    A('| score thr | footprint | FP | radar-empty | evaluable | static-major | '
      'static-major / all FP | static-major / evaluable | Car smaj/eval | '
      'Truck smaj/eval | reproduces archive |')
    A('|---|---|---|---|---|---|---|---|---|---|---|')
    ha = out['checks']['autopsy_headcount']
    for thr in ('0.05', '0.10', '0.20', '0.30'):
        for col, lab_ in (('footprint_aut_verbatim', 'autopsy (verbatim)'),
                          ('footprint_geo_recount', 'evaluator footprint')):
            key = 'footprint_aut_verbatim'
            r = (ha[key][thr] if col == key
                 else ha['footprint_geo_recount'][thr])
            S = r['recomputed']['total'] if col == key else r['total']
            pc = r['recomputed']['per_class'] if col == key else r['per_class']
            arc = r.get('vs_archived') if col == key else None
            ok = '-' if arc is None else (
                'yes' if arc.get('equal') else '**NO**')
            A('| %s | %s | %d | %d | %d | %d | %.1f%% | %.1f%% | %d/%d | %d/%d | %s |' % (
                thr, lab_, S['fp'], S['fp_radar0'], S['fp_eval'],
                S['static_major'],
                100 * S['static_major'] / max(S['fp'], 1),
                100 * S['static_major'] / max(S['fp_eval'], 1),
                pc['Car']['static_major'], pc['Car']['eval'],
                pc['Truck']['static_major'], pc['Truck']['eval'], ok))
    A('')
    A('Footprint check (detections with score >= 0.3; BEV IoU with the best '
      'same-class GT box):')
    A('')
    A('| class | n | box-class footprint: IoU>0.1 / >0.25 / >0.5 | autopsy '
      'footprint: IoU>0.1 / >0.25 / >0.5 |')
    A('|---|---|---|---|')
    for cls in CLASSES:
        c = out['checks']['footprint']['per_class'][cls]
        a_, b_ = c['box_class_footprint'], c['autopsy_footprint']
        if c['detections_score_ge_0p3'] == 0:
            A('| %s | 0 | - | - |' % cls)
            continue
        A('| %s | %d | %.3f / %.3f / %.3f | %.3f / %.3f / %.3f |' % (
            cls, c['detections_score_ge_0p3'], a_['iou_gt_0.1'],
            a_['iou_gt_0.25'], a_['iou_gt_0.5'], b_['iou_gt_0.1'],
            b_['iou_gt_0.25'], b_['iou_gt_0.5']))
    A('')
    A('## 6. Input facts')
    A('')
    i_ = out['inputs']
    A('- Dump: `%s` (file time %s).' % (i_['dump'], i_['dump_file_mtime_utc8']))
    A('- Checkpoint named by the dump meta: `%s`; config `%s`.' % (
        i_['checkpoint_named_by_dump_meta'], i_['config_named_by_dump_meta']))
    A('- %d frames, %d detection rows, all scores > 0 (min %.2e, max %.3f); '
      'test cfg %s.' % (
          f['frames'], f['detection_rows'], f['score_min'], f['score_max'],
          json.dumps(dict(i_['dump_meta_test_cfg']))))
    dm = f.get('det_size_medians', {})
    if dm:
        A('- Detection box sizes, median slot 3 x slot 4 of the LiDAR box '
          'tensor, all rows vs score >= 0.3 (slot 3 is the extent along yaw '
          'for the box class the evaluator uses): ' + '; '.join(
              '%s %.2fx%.2f / %s' % (
                  cls, m['all'][0], m['all'][1],
                  '%.2fx%.2f' % tuple(m['hi']) if m['hi'] else '-')
              for cls, m in dm.items()) + '.')
    A('')
    A('## 7. Caveats that travel with every number')
    A('')
    A('1. One fixed checkpoint, %d frames. Absolute AP is not comparable to '
      'full-val numbers; only deltas within a column are meaningful.' %
      f0['frames'])
    A('2. The %d-frame subsample over-represents far (> 40 m) objects.' %
      f0['frames'])
    A('3. V1 / V2 use GT: upper bounds only, never deployable rules.')
    A('4. The checkpoint is whatever the dump meta names (`%s`); the weights '
      'were not re-run and their provenance was not verified beyond the meta '
      'file.' % out['inputs']['checkpoint_named_by_dump_meta'])
    A('5. %d of the %d frames have no ego-motion entry; there v_res is '
      'undefined and no detection is labelled static-major.' % (
          f0['frames_without_ego_motion_entry']['n'], f0['frames']))
    A('')
    A('This section is generated by the script. Hand-written post-run notes '
      '(if any) follow below.')
    with open(os.path.join(out_dir, 'report.md'), 'w') as fh:
        fh.write('\n'.join(L) + '\n')


if __name__ == '__main__':
    main()
