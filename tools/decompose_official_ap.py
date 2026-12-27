#!/usr/bin/env python3
"""Reproduce KITTI AP and decompose its official matching errors.

The script is intentionally read-only with respect to model inference.  It
consumes already-written ``kittipts_bbox.pkl`` files, rebuilds the official
score thresholds, and evaluates each 2D/BEV/3D AP point with the repository's
own ``compute_statistics_jit`` and ``clean_data`` rules.  CUDA is not required:
the same rotated-IoU geometry is evaluated with the CPU numba fallback.

Besides the 81 AP values, it records for every class/difficulty/overlap:

* the official 41-point precision/recall curve and its TP/FP/FN counts;
* an all-score matching breakdown into TP, duplicate FP, background FP,
  ignored-GT assignments and DontCare-suppressed detections;
* final-output transitions between candidate budgets, including whether newly
  visible boxes become official TPs and where their scores sit in the tail.

The transition is deliberately limited to final NMS outputs.  It cannot claim
which extra pre-NMS candidates were deleted by NMS: those candidate identities
were not persisted by the budget runs.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import pickle
import sys
import time
from pathlib import Path

import numba
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mmdet3d.core.evaluation.kitti_utils import eval as kitti  # noqa: E402
from tools.pre_nms_geometry import pairwise_iou64  # noqa: E402

CLASS_NAMES = ("Pedestrian", "Cyclist", "Car", "Truck")
KITTI_CLASS_IDS = {"Car": 0, "Pedestrian": 1, "Cyclist": 2, "Truck": 3}
METRICS = (("2D", 0), ("BEV", 1), ("3D", 2))
DIFFICULTIES = ("easy", "moderate", "hard")
OVERLAPS = ("strict", "loose")
PRIMARY = "pts_bbox/KITTI/Overall_3D_moderate"

STATUS_IGNORED_CLASS = -1
STATUS_BELOW_SCORE = 0
STATUS_TP = 1
STATUS_IGNORED_GT = 2
STATUS_DONTCARE = 3
STATUS_DUPLICATE_FP = 4
STATUS_BACKGROUND_FP = 5


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gt-info", required=True,
                        help="TJ4D info pkl containing per-frame 'annos'")
    parser.add_argument("--run", action="append", required=True,
                        metavar="LABEL=KITTI_PKL",
                        help="one completed KITTI result pkl; repeatable")
    parser.add_argument("--reference", action="append", default=[],
                        metavar="LABEL=REPORT_JSON",
                        help="completed report.json used for exact AP replay")
    parser.add_argument("--compare", action="append", default=[],
                        metavar="SOURCE:TARGET",
                        help="final-output transition to decompose; repeatable")
    parser.add_argument("--out", required=True)
    return parser.parse_args()


def write_json(path, value, compact=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    text = json.dumps(value, sort_keys=True, allow_nan=False,
                      separators=(",", ":") if compact else None,
                      indent=None if compact else 2)
    temp.write_text(text + "\n")
    temp.replace(path)


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_pairs(values, delimiter="="):
    parsed = {}
    for value in values:
        if delimiter not in value:
            raise ValueError("expected LABEL%sPATH: %s" % (delimiter, value))
        label, path = value.split(delimiter, 1)
        if not label or not path or label in parsed:
            raise ValueError("invalid or duplicate mapping: " + value)
        parsed[label] = str(Path(path).resolve())
    return parsed


def load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle)


@numba.njit(cache=True)
def _gpu_cross_point(p1, p2, p0):
    return np.float32((p1[0] - p0[0]) * (p2[1] - p0[1]) -
                      (p2[0] - p0[0]) * (p1[1] - p0[1]))


@numba.njit(cache=True)
def _gpu_segment_intersection(p1, p0, q1, q0):
    """Float32 port of the iou3d CUDA segment-intersection helper."""
    eps = np.float32(1e-8)
    if not (min(p1[0], p0[0]) <= max(q1[0], q0[0]) and
            min(q1[0], q0[0]) <= max(p1[0], p0[0]) and
            min(p1[1], p0[1]) <= max(q1[1], q0[1]) and
            min(q1[1], q0[1]) <= max(p1[1], p0[1])):
        return False, np.float32(0), np.float32(0)

    s1 = _gpu_cross_point(q0, p1, p0)
    s2 = _gpu_cross_point(p1, q1, p0)
    s3 = _gpu_cross_point(p0, q1, q0)
    s4 = _gpu_cross_point(q1, p1, q0)
    if not (s1 * s2 > 0 and s3 * s4 > 0):
        return False, np.float32(0), np.float32(0)

    s5 = _gpu_cross_point(q1, p1, p0)
    if abs(s5 - s1) > eps:
        x = (s5 * q0[0] - s1 * q1[0]) / (s5 - s1)
        y = (s5 * q0[1] - s1 * q1[1]) / (s5 - s1)
    else:
        a0 = p0[1] - p1[1]
        b0 = p1[0] - p0[0]
        c0 = p0[0] * p1[1] - p1[0] * p0[1]
        a1 = q0[1] - q1[1]
        b1 = q1[0] - q0[0]
        c1 = q0[0] * q1[1] - q1[0] * q0[1]
        denominator = a0 * b1 - a1 * b0
        if abs(denominator) <= eps:
            return False, np.float32(0), np.float32(0)
        x = (b0 * c1 - b1 * c0) / denominator
        y = (a1 * c0 - a0 * c1) / denominator
    return True, np.float32(x), np.float32(y)


@numba.njit(cache=True)
def _gpu_point_in_box(box, point):
    margin = np.float32(1e-5)
    center_x = (box[0] + box[2]) / np.float32(2)
    center_y = (box[1] + box[3]) / np.float32(2)
    angle_cos = np.cos(np.float32(-box[4]))
    angle_sin = np.sin(np.float32(-box[4]))
    dx = point[0] - center_x
    dy = point[1] - center_y
    rot_x = dx * angle_cos + dy * angle_sin + center_x
    rot_y = -dx * angle_sin + dy * angle_cos + center_y
    return (rot_x > box[0] - margin and rot_x < box[2] + margin and
            rot_y > box[1] - margin and rot_y < box[3] + margin)


@numba.njit(cache=True)
def _gpu_rotate_point(point, center_x, center_y, angle_cos, angle_sin):
    dx = point[0] - center_x
    dy = point[1] - center_y
    return (np.float32(dx * angle_cos + dy * angle_sin + center_x),
            np.float32(-dx * angle_sin + dy * angle_cos + center_y))


@numba.njit(cache=True)
def _gpu_box_overlap(box_a, box_b):
    """Float32 port of iou3d_kernel.cu::box_overlap for corner boxes."""
    a_x1, a_y1, a_x2, a_y2 = box_a[:4]
    b_x1, b_y1, b_x2, b_y2 = box_b[:4]
    center_ax = (a_x1 + a_x2) / np.float32(2)
    center_ay = (a_y1 + a_y2) / np.float32(2)
    center_bx = (b_x1 + b_x2) / np.float32(2)
    center_by = (b_y1 + b_y2) / np.float32(2)
    a_cos = np.cos(np.float32(box_a[4]))
    a_sin = np.sin(np.float32(box_a[4]))
    b_cos = np.cos(np.float32(box_b[4]))
    b_sin = np.sin(np.float32(box_b[4]))
    ca = np.empty((4, 2), dtype=np.float32)
    cb = np.empty((4, 2), dtype=np.float32)
    ca[0, 0] = a_x1; ca[0, 1] = a_y1
    ca[1, 0] = a_x2; ca[1, 1] = a_y1
    ca[2, 0] = a_x2; ca[2, 1] = a_y2
    ca[3, 0] = a_x1; ca[3, 1] = a_y2
    cb[0, 0] = b_x1; cb[0, 1] = b_y1
    cb[1, 0] = b_x2; cb[1, 1] = b_y1
    cb[2, 0] = b_x2; cb[2, 1] = b_y2
    cb[3, 0] = b_x1; cb[3, 1] = b_y2
    for k in range(4):
        ca[k, 0], ca[k, 1] = _gpu_rotate_point(
            ca[k], center_ax, center_ay, a_cos, a_sin)
        cb[k, 0], cb[k, 1] = _gpu_rotate_point(
            cb[k], center_bx, center_by, b_cos, b_sin)

    points = np.empty((24, 2), dtype=np.float32)
    center_x = np.float32(0)
    center_y = np.float32(0)
    count = 0
    for i in range(4):
        for j in range(4):
            found, x, y = _gpu_segment_intersection(
                ca[(i + 1) % 4], ca[i], cb[(j + 1) % 4], cb[j])
            if found and count < len(points):
                points[count, 0] = x
                points[count, 1] = y
                center_x += x
                center_y += y
                count += 1
    for k in range(4):
        if _gpu_point_in_box(box_a, cb[k]) and count < len(points):
            points[count] = cb[k]
            center_x += cb[k, 0]
            center_y += cb[k, 1]
            count += 1
        if _gpu_point_in_box(box_b, ca[k]) and count < len(points):
            points[count] = ca[k]
            center_x += ca[k, 0]
            center_y += ca[k, 1]
            count += 1
    if count == 0:
        return np.float32(0)
    center_x /= np.float32(count)
    center_y /= np.float32(count)

    # The CUDA kernel sorts polygon vertices by angle.  Insertion sort keeps
    # the same ordering without relying on a Python object sort.
    for end in range(1, count):
        k = end
        while k > 0:
            a0 = np.arctan2(points[k - 1, 1] - center_y,
                             points[k - 1, 0] - center_x)
            a1 = np.arctan2(points[k, 1] - center_y,
                             points[k, 0] - center_x)
            if a0 <= a1:
                break
            tmp0 = points[k - 1, 0]
            tmp1 = points[k - 1, 1]
            points[k - 1] = points[k]
            points[k, 0] = tmp0
            points[k, 1] = tmp1
            k -= 1
    area = np.float32(0)
    for k in range(1, count - 1):
        area += ((points[k, 0] - points[0, 0]) *
                 (points[k + 1, 1] - points[0, 1]) -
                 (points[k + 1, 0] - points[0, 0]) *
                 (points[k, 1] - points[0, 1]))
    return np.abs(area) / np.float32(2)


@numba.njit(cache=True)
def _gpu_bev_iou32(prediction, target):
    """Evaluate camera BEV IoU with the repository CUDA kernel's float32 math."""
    result = np.zeros((len(prediction), len(target)), dtype=np.float32)
    boxes = np.empty((len(prediction), 5), dtype=np.float32)
    queries = np.empty((len(target), 5), dtype=np.float32)
    for i, box in enumerate(prediction):
        half_w = box[3] / np.float32(2)
        half_l = box[4] / np.float32(2)
        boxes[i, 0] = box[0] - half_w
        boxes[i, 1] = box[1] - half_l
        boxes[i, 2] = box[0] + half_w
        boxes[i, 3] = box[1] + half_l
        boxes[i, 4] = box[6]
    for i, box in enumerate(target):
        half_w = box[3] / np.float32(2)
        half_l = box[4] / np.float32(2)
        queries[i, 0] = box[0] - half_w
        queries[i, 1] = box[1] - half_l
        queries[i, 2] = box[0] + half_w
        queries[i, 3] = box[1] + half_l
        queries[i, 4] = box[6]
    for i in range(len(prediction)):
        area_a = ((boxes[i, 2] - boxes[i, 0]) *
                  (boxes[i, 3] - boxes[i, 1]))
        for j in range(len(target)):
            area_b = ((queries[j, 2] - queries[j, 0]) *
                      (queries[j, 3] - queries[j, 1]))
            overlap = _gpu_box_overlap(boxes[i], queries[j])
            denominator = np.float32(area_a + area_b - overlap)
            if denominator < np.float32(1e-8):
                denominator = np.float32(1e-8)
            result[i, j] = overlap / denominator
    return result


def boxes7(anno, metric):
    """Convert camera KITTI annos to pairwise_iou64's box layout.

    TJ4D ``annos`` and the exported prediction pkl are already in the KITTI
    camera frame.  The official evaluator uses camera ``(x, z)`` as its BEV
    plane, camera ``y`` as height, dimensions ``(x_size, y_size, z_size)``,
    and a clockwise rotation whose sign is opposite to the standard ``(x, y)``
    rotation used by ``pairwise_iou64``.  Map those quantities to
    ``[x, y, z, w, l, h, yaw]`` without applying a LiDAR calibration transform.
    """
    location = np.asarray(anno["location"], dtype=np.float64)
    dimensions = np.asarray(anno["dimensions"], dtype=np.float64)
    rotation_y = np.asarray(anno["rotation_y"], dtype=np.float64)
    if metric == 1:
        # A unit height and coincident vertical centres reduce pairwise 3D IoU
        # exactly to the official camera BEV IoU.
        vertical = np.zeros(len(location), dtype=np.float64)
        height = np.ones(len(location), dtype=np.float64)
    else:
        # In camera coordinates y points down.  Negating it makes pairwise's
        # upward vertical axis reproduce the evaluator's bottom-centre rule.
        vertical = -location[:, 1]
        height = dimensions[:, 1]
    return np.stack((location[:, 0], location[:, 2], vertical,
                     dimensions[:, 0], dimensions[:, 2], height,
                     -rotation_y), axis=1)


def _gpu_bev_boxes(anno):
    """Build the five-coordinate camera BEV layout consumed by iou3d CUDA."""
    location = np.asarray(anno["location"], dtype=np.float32)
    dimensions = np.asarray(anno["dimensions"], dtype=np.float32)
    rotation_y = np.asarray(anno["rotation_y"], dtype=np.float32)
    # _gpu_bev_iou32 receives [x, z, 0, w, l, 1, rotation_y].  Its angle is
    # the evaluator's camera-frame clockwise yaw, not the pairwise sign used
    # by boxes7 below.
    return np.stack((location[:, 0], location[:, 2],
                     np.zeros(len(location), dtype=np.float32),
                     dimensions[:, 0], dimensions[:, 2],
                     np.ones(len(location), dtype=np.float32),
                     rotation_y), axis=1)


def frame_overlap(gt_anno, dt_anno, metric):
    """Return overlap in official dt x gt orientation."""
    if metric == 0:
        return np.asarray(
            kitti.image_box_overlap(dt_anno["bbox"], gt_anno["bbox"]),
            dtype=np.float64)

    if metric == 1:
        return _gpu_bev_iou32(
            _gpu_bev_boxes(dt_anno), _gpu_bev_boxes(gt_anno)).astype(
                np.float64)
    gt_boxes = boxes7(gt_anno, metric)
    dt_boxes = boxes7(dt_anno, metric)
    return pairwise_iou64(dt_boxes, gt_boxes)[0].astype(np.float64)


def calculate_overlaps(gt_annos, dt_annos, metric):
    assert len(gt_annos) == len(dt_annos)
    return [frame_overlap(gt, dt, metric)
            for gt, dt in zip(gt_annos, dt_annos)]


def prepare_class_data(gt_annos, dt_annos, class_id, difficulty):
    # _prepare_data mutates difficulty in the official evaluator too.  A copy
    # keeps the loaded reference annotations pristine for later transitions.
    return kitti._prepare_data(copy.deepcopy(gt_annos), dt_annos,
                               KITTI_CLASS_IDS[CLASS_NAMES[class_id]],
                               difficulty)


def official_thresholds(overlaps, prepared, metric, min_overlap):
    (gt_data, dt_data, ignored_gt, ignored_dt,
     dontcare, _, num_valid_gt) = prepared
    scores = []
    for index in range(len(overlaps)):
        result = kitti.compute_statistics_jit(
            overlaps[index], gt_data[index], dt_data[index],
            ignored_gt[index], ignored_dt[index], dontcare[index], metric,
            min_overlap=min_overlap, thresh=0.0, compute_fp=False)
        scores.extend(result[4].tolist())
    if num_valid_gt == 0:
        return np.zeros((0,), dtype=np.float64), 0
    return np.asarray(
        kitti.get_thresholds(np.asarray(scores), num_valid_gt),
        dtype=np.float64), num_valid_gt


def official_curve(overlaps, prepared, metric, min_overlap):
    thresholds, valid_gt = official_thresholds(
        overlaps, prepared, metric, min_overlap)
    (gt_data, dt_data, ignored_gt, ignored_dt,
     dontcare, _, _) = prepared
    counts = np.zeros((41, 3), dtype=np.int64)
    for point, threshold in enumerate(thresholds[:41]):
        tp = fp = fn = 0
        for index in range(len(overlaps)):
            result = kitti.compute_statistics_jit(
                overlaps[index], gt_data[index], dt_data[index],
                ignored_gt[index], ignored_dt[index], dontcare[index], metric,
                min_overlap=min_overlap, thresh=float(threshold),
                compute_fp=True)
            tp += int(result[0])
            fp += int(result[1])
            fn += int(result[2])
        counts[point] = (tp, fp, fn)

    precision = np.zeros((41,), dtype=np.float64)
    recall = np.zeros((41,), dtype=np.float64)
    used = len(thresholds[:41])
    for point in range(used):
        tp, fp, fn = counts[point]
        precision[point] = tp / (tp + fp) if tp + fp else 0.0
        recall[point] = tp / (tp + fn) if tp + fn else 0.0
    if used:
        precision[:used] = np.maximum.accumulate(precision[:used][::-1])[::-1]
        recall[:used] = np.maximum.accumulate(recall[:used][::-1])[::-1]

    # This is the repository's own get_mAP rule: sum 41 sampled points / 40.
    ap = float(precision.sum() / 40.0 * 100.0)
    curve = []
    for point in range(used):
        tp, fp, fn = (int(value) for value in counts[point])
        curve.append(dict(
            point=point, score=float(thresholds[point]), tp=tp, fp=fp, fn=fn,
            raw_precision=tp / (tp + fp) if tp + fp else 0.0,
            raw_recall=tp / (tp + fn) if tp + fn else 0.0,
            precision=float(precision[point]), recall=float(recall[point])))
    best = max(range(used), key=lambda i: (
        (2 * counts[i, 0] / max(2 * counts[i, 0] + counts[i, 1]
                                + counts[i, 2], 1)),
        counts[i, 0], -counts[i, 1])) if used else None
    return dict(ap=ap, valid_gt=valid_gt, thresholds=thresholds.tolist(),
                counts=counts.tolist(), curve=curve,
                best_f1_point=best)


@numba.njit(nopython=True)
def trace_statistics(overlaps, gt_data, dt_data, ignored_gt, ignored_dt,
                     dontcare, metric, min_overlap, threshold):
    """Mirror compute_statistics_jit while recording per-detection outcomes."""
    det_size = dt_data.shape[0]
    gt_size = gt_data.shape[0]
    scores = dt_data[:, -1]
    assigned = np.zeros(det_size, dtype=np.bool_)
    below = np.zeros(det_size, dtype=np.bool_)
    status = np.full(det_size, STATUS_IGNORED_CLASS, dtype=np.int8)
    for det in range(det_size):
        if ignored_dt[det] == 0:
            status[det] = STATUS_BELOW_SCORE
            if scores[det] < threshold:
                below[det] = True

    tp = fp = fn = ignored_assignments = 0
    no_detection = -10000000
    for gt in range(gt_size):
        if ignored_gt[gt] == -1:
            continue
        det_idx = -1
        valid_detection = no_detection
        max_overlap = 0.0
        assigned_ignored = False
        for det in range(det_size):
            if ignored_dt[det] == -1 or assigned[det] or below[det]:
                continue
            overlap = overlaps[det, gt]
            if (overlap > min_overlap and
                    (overlap > max_overlap or assigned_ignored) and
                    ignored_dt[det] == 0):
                max_overlap = overlap
                det_idx = det
                valid_detection = 1
                assigned_ignored = False
            elif (overlap > min_overlap and valid_detection == no_detection
                  and ignored_dt[det] == 1):
                det_idx = det
                valid_detection = 1
                assigned_ignored = True

        if valid_detection == no_detection and ignored_gt[gt] == 0:
            fn += 1
        elif (valid_detection != no_detection and
              (ignored_gt[gt] == 1 or ignored_dt[det_idx] == 1)):
            assigned[det_idx] = True
            status[det_idx] = STATUS_IGNORED_GT
            ignored_assignments += 1
        elif valid_detection != no_detection:
            tp += 1
            assigned[det_idx] = True
            status[det_idx] = STATUS_TP

    dontcare_suppressed = 0
    if metric == 0:
        for dc in range(dontcare.shape[0]):
            for det in range(det_size):
                if (assigned[det] or ignored_dt[det] != 0 or below[det]):
                    continue
                overlap = kitti.image_box_overlap(
                    dt_data[det:det + 1, :4], dontcare[dc:dc + 1], 0)[0, 0]
                if overlap > min_overlap:
                    assigned[det] = True
                    status[det] = STATUS_DONTCARE
                    dontcare_suppressed += 1

    duplicate_fp = background_fp = 0
    for det in range(det_size):
        if (assigned[det] or ignored_dt[det] != 0 or below[det]):
            continue
        duplicate = False
        for gt in range(gt_size):
            if ignored_gt[gt] == 0 and overlaps[det, gt] > min_overlap:
                duplicate = True
                break
        if duplicate:
            duplicate_fp += 1
            status[det] = STATUS_DUPLICATE_FP
        else:
            background_fp += 1
            status[det] = STATUS_BACKGROUND_FP
    fp = duplicate_fp + background_fp
    return (tp, fp, fn, duplicate_fp, background_fp, ignored_assignments,
            dontcare_suppressed, status)


def aggregate_trace(overlaps, prepared, metric, min_overlap, threshold,
                    keep_status=False):
    (gt_data, dt_data, ignored_gt, ignored_dt,
     dontcare, _, valid_gt) = prepared
    totals = np.zeros(7, dtype=np.int64)
    statuses = [] if keep_status else None
    for index in range(len(overlaps)):
        result = trace_statistics(
            overlaps[index], gt_data[index], dt_data[index],
            ignored_gt[index], ignored_dt[index], dontcare[index], metric,
            min_overlap, threshold)
        totals[:7] += np.asarray(result[:7], dtype=np.int64)
        if keep_status:
            statuses.append(result[7].copy())

        official = kitti.compute_statistics_jit(
            overlaps[index], gt_data[index], dt_data[index],
            ignored_gt[index], ignored_dt[index], dontcare[index], metric,
            min_overlap=min_overlap, thresh=threshold, compute_fp=True)
        if (int(result[0]), int(result[1]), int(result[2])) != tuple(
                int(value) for value in official[:3]):
            raise AssertionError(
                "trace disagreed with official matcher at frame %d: %r vs %r"
                % (index, result[:3], official[:3]))
    keys = ("tp", "fp", "fn", "duplicate_fp", "background_fp",
            "ignored_gt_assignments", "dontcare_suppressed")
    report = {key: int(value) for key, value in zip(keys, totals)}
    report["valid_gt"] = int(valid_gt)
    report["threshold"] = float(threshold)
    if keep_status:
        report["_statuses"] = statuses
    return report


def flatten_metrics(ap_by_metric):
    metrics = {}
    for metric_name, _ in METRICS:
        ap = ap_by_metric[metric_name]["class"]
        for class_id, class_name in enumerate(CLASS_NAMES):
            for difficulty_id, difficulty in enumerate(DIFFICULTIES):
                for overlap_id, overlap in enumerate(OVERLAPS):
                    key = "KITTI/%s_%s_%s_%s" % (
                        class_name, metric_name, difficulty, overlap)
                    metrics[key] = round(float(ap[class_id, difficulty_id,
                                                  overlap_id]), 4)
        overall = np.concatenate(
            (ap[:2, :, 1], ap[2:4, :, 0])).mean(axis=0)
        for difficulty_id, difficulty in enumerate(DIFFICULTIES):
            key = "KITTI/Overall_%s_%s" % (metric_name, difficulty)
            metrics[key] = round(float(overall[difficulty_id]), 4)
    return {"pts_bbox/" + key: value for key, value in metrics.items()}


def compare_metrics(actual, expected):
    keys = sorted(set(actual) | set(expected))
    differences = {
        key: {"actual": actual.get(key), "expected": expected.get(key)}
        for key in keys if actual.get(key) != expected.get(key)}
    return {"exact": not differences, "n_expected": len(expected),
            "n_actual": len(actual), "n_mismatches": len(differences),
            "mismatches": differences}


def evaluate_run(label, kitti_path, gt_annos, reference_path=None):
    started = time.monotonic()
    dt_annos = load_pickle(kitti_path)
    if len(dt_annos) != len(gt_annos):
        raise AssertionError("%s: %d detections vs %d GT frames" % (
            label, len(dt_annos), len(gt_annos)))
    overlaps = {name: calculate_overlaps(gt_annos, dt_annos, metric)
                for name, metric in METRICS}
    prepared = {
        (class_id, difficulty): prepare_class_data(
            gt_annos, dt_annos, class_id, difficulty)
        for class_id in range(len(CLASS_NAMES))
        for difficulty in range(3)}

    ap_by_metric = {}
    curves = {}
    all_score = {}
    best_f1_breakdown = {}
    kept_status = {}
    for metric_name, metric in METRICS:
        class_ap = np.zeros((4, 3, 2), dtype=np.float64)
        for class_id, class_name in enumerate(CLASS_NAMES):
            for difficulty_id, difficulty in enumerate(DIFFICULTIES):
                for overlap_id, overlap in enumerate(OVERLAPS):
                    min_overlap = 0.5 if overlap == "strict" else 0.25
                    key = "%s/%s/%s/%s" % (
                        metric_name, class_name, difficulty, overlap)
                    curve = official_curve(
                        overlaps[metric_name], prepared[(class_id,
                                                       difficulty_id)],
                        metric, min_overlap)
                    curves[key] = curve
                    class_ap[class_id, difficulty_id, overlap_id] = curve["ap"]

                    trace = aggregate_trace(
                        overlaps[metric_name], prepared[(class_id,
                                                       difficulty_id)],
                        metric, min_overlap, -1.0, keep_status=True)
                    statuses = trace.pop("_statuses")
                    all_score[key] = trace
                    if metric_name == "3D":
                        kept_status[(class_id, difficulty_id, overlap_id)] = (
                            statuses)

                    point = curve["best_f1_point"]
                    if point is not None:
                        threshold = curve["thresholds"][point]
                        breakdown = aggregate_trace(
                            overlaps[metric_name], prepared[(class_id,
                                                           difficulty_id)],
                            metric, min_overlap, threshold)
                        breakdown["point"] = point
                        best_f1_breakdown[key] = breakdown
        ap_by_metric[metric_name] = {"class": class_ap}

    metrics = flatten_metrics(ap_by_metric)
    report = dict(
        label=label, kitti_pkl=str(Path(kitti_path).resolve()),
        kitti_sha256=sha256_file(kitti_path), n_frames=len(dt_annos),
        n_detections=int(sum(len(a["name"]) for a in dt_annos)),
        metrics=metrics, overall_3d_moderate=metrics[PRIMARY],
        curves=curves, all_score_matching=all_score,
        best_f1_matching=best_f1_breakdown,
        elapsed_seconds=time.monotonic() - started)
    if reference_path:
        reference = json.loads(Path(reference_path).read_text())
        expected = reference.get("metrics", reference)
        report["reference"] = dict(
            path=str(Path(reference_path).resolve()),
            sha256=sha256_file(reference_path),
            comparison=compare_metrics(metrics, expected))
    return report, dt_annos, kept_status


def detection_signature(anno, index):
    return tuple(np.asarray(anno[key][index]).tobytes() for key in (
        "name", "bbox", "dimensions", "location", "rotation_y", "score"))


def signature_index(anno):
    return {detection_signature(anno, index): index
            for index in range(len(anno["name"]))}


def role_counts(statuses, class_id, difficulty_id, overlap_id, frame_index,
                indices, det_anno):
    per_frame_statuses = statuses[(class_id, difficulty_id, overlap_id)]
    if not 0 <= frame_index < len(per_frame_statuses):
        raise AssertionError(
            "status frame index %d outside [0, %d)" % (
                frame_index, len(per_frame_statuses)))
    status = np.asarray(per_frame_statuses[frame_index])
    if status.ndim != 1 or len(status) != len(det_anno["name"]):
        raise AssertionError(
            "status shape %r != one-dimensional detection count %d" % (
                status.shape, len(det_anno["name"])))
    names = {STATUS_IGNORED_CLASS: "ignored_class",
             STATUS_BELOW_SCORE: "below_score",
             STATUS_TP: "tp", STATUS_IGNORED_GT: "ignored_gt",
             STATUS_DONTCARE: "dontcare_suppressed",
             STATUS_DUPLICATE_FP: "duplicate_fp",
             STATUS_BACKGROUND_FP: "background_fp"}
    counts = {}
    for index in indices:
        key = names[int(status[index])]
        counts[key] = counts.get(key, 0) + 1
    return counts


def score_summary(values, all_scores):
    values = np.asarray(values, dtype=np.float64)
    all_scores = np.sort(np.asarray(all_scores, dtype=np.float64))
    if not len(values):
        return {"n": 0}
    ranks = np.searchsorted(all_scores, values, side="right") / max(
        len(all_scores), 1)
    return dict(
        n=int(len(values)), min=float(values.min()),
        median=float(np.median(values)), q10=float(np.quantile(values, 0.1)),
        q90=float(np.quantile(values, 0.9)), max=float(values.max()),
        score_lt_001=int(np.sum(values < 0.01)),
        score_lt_005=int(np.sum(values < 0.05)),
        score_lt_010=int(np.sum(values < 0.10)),
        median_percentile=float(np.median(ranks)),
        fraction_bottom_decile=float(np.mean(ranks <= 0.10)))


def decompose_transition(source_label, target_label, source_annos,
                         target_annos, source_status, target_status):
    assert len(source_annos) == len(target_annos)
    for label, statuses, annos in (
            (source_label, source_status, source_annos),
            (target_label, target_status, target_annos)):
        for key, per_frame_statuses in statuses.items():
            if len(per_frame_statuses) != len(annos):
                raise AssertionError(
                    "%s status %r has %d frames, expected %d" % (
                        label, key, len(per_frame_statuses), len(annos)))
    per_class = {name: dict(
        shared=0, new=0, lost=0, new_roles={}, lost_roles={},
        new_tp_scores=[], lost_tp_scores=[]) for name in CLASS_NAMES}
    all_target_scores = {name: [] for name in CLASS_NAMES}
    all_source_scores = {name: [] for name in CLASS_NAMES}
    exact_frames = 0
    frames_with_changes = 0

    for frame_index, (source, target) in enumerate(
            zip(source_annos, target_annos)):
        source_index = signature_index(source)
        target_index = signature_index(target)
        source_keys = set(source_index)
        target_keys = set(target_index)
        shared = source_keys & target_keys
        new = target_keys - source_keys
        lost = source_keys - target_keys
        exact_frames += int(not new and not lost)
        frames_with_changes += int(bool(new or lost))

        for index in range(len(source["name"])):
            all_source_scores[str(source["name"][index])].append(
                float(source["score"][index]))
        for index in range(len(target["name"])):
            all_target_scores[str(target["name"][index])].append(
                float(target["score"][index]))

        for key in shared:
            name = str(source["name"][source_index[key]])
            per_class[name]["shared"] += 1
        for key in new:
            index = target_index[key]
            name = str(target["name"][index])
            per_class[name]["new"] += 1
            roles = role_counts(
                target_status, CLASS_NAMES.index(name), 1, 0, frame_index,
                [index], target)
            for role, value in roles.items():
                per_class[name]["new_roles"][role] = (
                    per_class[name]["new_roles"].get(role, 0) + value)
            if roles.get("tp"):
                per_class[name]["new_tp_scores"].append(
                    float(target["score"][index]))
        for key in lost:
            index = source_index[key]
            name = str(source["name"][index])
            per_class[name]["lost"] += 1
            roles = role_counts(
                source_status, CLASS_NAMES.index(name), 1, 0, frame_index,
                [index], source)
            for role, value in roles.items():
                per_class[name]["lost_roles"][role] = (
                    per_class[name]["lost_roles"].get(role, 0) + value)
            if roles.get("tp"):
                per_class[name]["lost_tp_scores"].append(
                    float(source["score"][index]))

    for name in CLASS_NAMES:
        per_class[name]["new_tp_score_summary"] = score_summary(
            per_class[name].pop("new_tp_scores"), all_target_scores[name])
        per_class[name]["lost_tp_score_summary"] = score_summary(
            per_class[name].pop("lost_tp_scores"), all_source_scores[name])

    return dict(
        source=source_label, target=target_label, n_frames=len(source_annos),
        exact_final_output_frames=exact_frames,
        frames_with_output_changes=frames_with_changes, by_class=per_class,
        scope=("final NMS outputs only; pre-NMS identities beyond the source "
               "budget were not persisted, so NMS-deleted candidates cannot "
               "be separated from candidates never selected"),
        new_boxes_are_final_survivors=True)


def main():
    args = parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=False)
    gt_infos = load_pickle(args.gt_info)
    gt_annos = [info["annos"] for info in gt_infos]
    runs = parse_pairs(args.run)
    references = parse_pairs(args.reference)
    for label in references:
        if label not in runs:
            raise ValueError("reference without matching run: " + label)

    reports = {}
    outputs = {}
    statuses = {}
    for label, path in runs.items():
        print("[decompose]", label, path, flush=True)
        report, det_annos, run_status = evaluate_run(
            label, path, gt_annos, references.get(label))
        reports[label] = report
        outputs[label] = det_annos
        statuses[label] = run_status
        if "reference" in report:
            comparison = report["reference"]["comparison"]
            print("[decompose] AP replay", label,
                  "exact=" + str(comparison["exact"]),
                  "mismatches=" + str(comparison["n_mismatches"]),
                  "AP=" + str(report["overall_3d_moderate"]), flush=True)

    transitions = {}
    for value in args.compare:
        source, target = value.split(":", 1)
        if source not in outputs or target not in outputs:
            raise ValueError("unknown transition run: " + value)
        transitions["%s_to_%s" % (source, target)] = decompose_transition(
            source, target, outputs[source], outputs[target],
            statuses[source], statuses[target])

    summary = {
        "status": "complete", "scope": "read-only replay of existing KITTI pkl",
        "gt_info": str(Path(args.gt_info).resolve()),
        "gt_info_sha256": sha256_file(args.gt_info), "n_frames": len(gt_annos),
        "runs": {label: dict(
            overall_3d_moderate=report["overall_3d_moderate"],
            n_detections=report["n_detections"],
            reference_exact=(report.get("reference", {}).get(
                "comparison", {}).get("exact")),
            reference_mismatches=(report.get("reference", {}).get(
                "comparison", {}).get("n_mismatches")),
            kitti_pkl=report["kitti_pkl"]) for label, report in reports.items()},
        "transitions": transitions,
        "metric_note": ("AP values are official repository KITTI AP40 values; "
                        "all-match TP/FP/FN are a separate score-free matching "
                        "diagnostic and are not AP."),
    }
    write_json(out / "official_ap_and_decomposition.json", reports)
    write_json(out / "summary.json", summary)
    write_json(out / "curves.json", {
        label: report["curves"] for label, report in reports.items()})
    write_json(out / "status.json", dict(status="complete", elapsed=str(
        time.time()), output=str(out)))
    print("[decompose] COMPLETE", out / "summary.json", flush=True)


if __name__ == "__main__":
    main()
