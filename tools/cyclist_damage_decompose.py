#!/usr/bin/env python3
"""Pairwise damage decomposition between two full-val prediction pickles.

Read-only, CPU-only.  Consumes two ``*_pts_bbox.pkl`` files produced by
``tools/test_vod.py --out`` on the *same* 2040-frame val split (same GT infos),
and pairs them per GT annotation so that a class's regression can be split into
two independent axes:

  * geometry: delta of the per-GT best-pred IoU between the two arms,
  * confidence: delta of that same prediction's score.

The point is to distinguish "the boxes moved" from "the boxes are still in place
but the detector no longer believes in them" before spending GPU time on a
structural arm.  A third, identity-free block counts detections per frame above
fixed score thresholds, which separates "fewer detections survive NMS" from
"the same detections score lower" without relying on GT matching.

Usage:
  python tools/cyclist_damage_decompose.py \
      --pred-base /data/.../base_ep16_pts_bbox.pkl \
      --pred-arm  /data/.../arm_ep16_pts_bbox.pkl \
      --tag arm1_ep16
"""

import argparse
import pickle
from collections import defaultdict

import numpy as np
import torch

from mmdet3d.core.bbox.structures import Box3DMode
from mmdet3d.core.evaluation.kitti_utils.eval import d3_box_overlap

CLASSES = ("Pedestrian", "Cyclist", "Car", "Truck")
PCD_LIMIT = np.array([0, -40, -3, 70.4, 40, 0.0], dtype=np.float32)
SCORE_THRESHOLDS = (0.1, 0.2, 0.3, 0.5)
KBUDGET = (1, 3, 5)   # top-k-by-score boxes per frame/class


def moderate_mask(annos):
    trunc = np.array(annos["truncated"])
    occ = np.array(annos["occluded"])
    bbox = np.array(annos["bbox"])
    height = bbox[:, 3] - bbox[:, 1] if len(bbox) else np.zeros(0)
    return (trunc <= 0.35) & (occ <= 1) & (height >= 25.0)


def frame_preds(pred, info, class_index):
    """Return (cam_boxes[N,7], scores[N]) for one frame and one class."""
    pb = pred["pts_bbox"]["boxes_3d"]
    scores = pred["pts_bbox"]["scores_3d"]
    labels = pred["pts_bbox"]["labels_3d"]
    if len(pb) == 0:
        return np.zeros((0, 7)), np.zeros((0,))
    pb.limit_yaw(offset=0.5, period=np.pi * 2)
    rect = info["calib"]["R0_rect"].astype(np.float32)
    tr = info["calib"]["Tr_velo_to_cam"].astype(np.float32)
    cam = pb.convert_to(Box3DMode.CAM, rect @ tr)
    center_lidar = pb.center.numpy()
    lim = torch.tensor(PCD_LIMIT)
    valid = ((center_lidar > lim[:3].numpy()) &
             (center_lidar < lim[3:].numpy())).all(-1)
    sel = (labels.numpy() == class_index) & valid
    return cam.tensor.numpy()[sel], scores.numpy()[sel]


def band(iou):
    return np.where(iou >= 0.5, 2, np.where(iou >= 0.25, 1, 0))


BAND_NAMES = ("miss", "near", "tp")


def gt_boxes(annos):
    if not len(annos["name"]):
        return np.zeros((0, 7))
    return np.concatenate([
        np.array(annos["location"], dtype=np.float64),
        np.array(annos["dimensions"], dtype=np.float64),
        np.array(annos["rotation_y"], dtype=np.float64)[:, None],
    ], axis=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred-base", required=True)
    parser.add_argument("--pred-arm", required=True)
    parser.add_argument("--infos", default="/data/TJ4D/TJ4D_infos_val.pkl")
    parser.add_argument("--tag", default="pair")
    args = parser.parse_args()

    pbase = pickle.load(open(args.pred_base, "rb"))
    parm = pickle.load(open(args.pred_arm, "rb"))
    infos = pickle.load(open(args.infos, "rb"))
    assert len(pbase) == len(parm) == len(infos), (
        len(pbase), len(parm), len(infos))

    # per-class state
    trans = {cls: defaultdict(int) for cls in CLASSES}   # (b_band, a_band) -> n
    pair_iou = {cls: ([], []) for cls in CLASSES}        # (base_best, arm_best)
    pair_score = {cls: ([], []) for cls in CLASSES}      # (base_sc, arm_sc)
    det_counts = {cls: {t: [] for t in SCORE_THRESHOLDS} for cls in CLASSES}
    det_scores = {cls: [] for cls in CLASSES}
    top1 = {cls: [] for cls in CLASSES}
    # score-budget-matched view: per-GT best IoU using only the top-k scoring
    # boxes of the frame.  Removes "the arm simply emits fewer candidates" as
    # an explanation for the measured IoU drop.
    budget = {cls: {k: {0: defaultdict(int), 1: defaultdict(int)}
                    for k in KBUDGET} for cls in CLASSES}

    for frame, info in enumerate(infos):
        annos = info["annos"]
        names = np.array(annos["name"])
        mod = moderate_mask(annos)
        gtb_all = gt_boxes(annos)
        for ci, cls in enumerate(CLASSES):
            gidx = [i for i in np.where(names == cls)[0] if mod[i]]
            if not gidx:
                continue
            gtb = gtb_all[gidx]
            for pred, slot in ((pbase[frame], 0), (parm[frame], 1)):
                dtb, dsc = frame_preds(pred, info, ci)
                if len(dtb) == 0:
                    ious = np.zeros(len(gidx))
                    scs = np.zeros(len(gidx))
                else:
                    iou = d3_box_overlap(
                        dtb.astype(np.float32), gtb.astype(np.float32), -1.0)
                    ious = iou.max(axis=0)
                    scs = dsc[iou.argmax(axis=0)]
                if slot == 0:
                    b_iou, b_sc = ious, scs
                else:
                    a_iou, a_sc = ious, scs
                order = np.argsort(-dsc)
                for k in KBUDGET:
                    sel = order[:k]
                    if len(sel):
                        iou_k = d3_box_overlap(
                            dtb[sel].astype(np.float32),
                            gtb.astype(np.float32), -1.0).max(axis=0)
                    else:
                        iou_k = np.zeros(len(gidx))
                    for g in range(len(gidx)):
                        budget[cls][k][slot][int(band(iou_k[g]))] += 1
            for g in range(len(gidx)):
                trans[cls][(int(band(b_iou[g])), int(band(a_iou[g])))] += 1
                pair_iou[cls][0].append(b_iou[g])
                pair_iou[cls][1].append(a_iou[g])
                pair_score[cls][0].append(b_sc[g])
                pair_score[cls][1].append(a_sc[g])

        # identity-free detection census (all difficulty tiers); entries are
        # appended base-then-arm per frame, hence the arr[slot::2] slicing below
        for ci, cls in enumerate(CLASSES):
            for pred in (pbase[frame], parm[frame]):
                _, dsc = frame_preds(pred, info, ci)
                for t in SCORE_THRESHOLDS:
                    det_counts[cls][t].append(int((dsc >= t).sum()))
                det_scores[cls].append(dsc)
                top1[cls].append(float(dsc.max()) if len(dsc) else 0.0)

    print("=" * 78)
    print("band transition matrix, moderate tier, base -> arm   tag=%s" % args.tag)
    print("=" * 78)
    for cls in CLASSES:
        n = sum(trans[cls].values())
        if not n:
            continue
        print("%s  (n=%d)" % (cls, n))
        print("        arm:  %8s %8s %8s" % ("tp", "near", "miss"))
        for b in (2, 1, 0):
            row = [trans[cls][(b, a)] for a in (2, 1, 0)]
            print("  base %-5s %8d %8d %8d" % (BAND_NAMES[b], *row))

    print()
    print("=" * 78)
    print("geometry vs confidence, among base TP (moderate)")
    print("=" * 78)
    print("%-11s %5s %10s %10s %10s %10s %10s"
          % ("class", "n", "TP->TP", "TP->near", "TP->miss",
             "dIoU(TP->TP)", "dScore(TP->TP)"))
    for cls in CLASSES:
        n_tp = trans[cls][(2, 2)] + trans[cls][(2, 1)] + trans[cls][(2, 0)]
        if not n_tp:
            continue
        b_iou, a_iou = np.array(pair_iou[cls][0]), np.array(pair_iou[cls][1])
        b_sc, a_sc = np.array(pair_score[cls][0]), np.array(pair_score[cls][1])
        keep = band(b_iou) == 2
        d_iou = (a_iou - b_iou)[keep]
        d_sc = (a_sc - b_sc)[keep]
        print("%-11s %5d %10d %10d %10d %+10.3f %+10.3f"
              % (cls, n_tp, trans[cls][(2, 2)], trans[cls][(2, 1)],
                 trans[cls][(2, 0)], np.median(d_iou), np.median(d_sc)))

    print()
    print("=" * 78)
    print("lost-TP quadrant split (base TP -> arm below 0.5)")
    print("=" * 78)
    print("%-11s %5s %8s %8s %8s %8s"
          % ("class", "lost", "geoOnly", "scoreOnly", "both", "neither"))
    for cls in CLASSES:
        b_iou, a_iou = np.array(pair_iou[cls][0]), np.array(pair_iou[cls][1])
        b_sc, a_sc = np.array(pair_score[cls][0]), np.array(pair_score[cls][1])
        lost = (band(b_iou) == 2) & (band(a_iou) < 2)
        if not lost.any():
            continue
        d_iou = (a_iou - b_iou)[lost]
        d_sc = (a_sc - b_sc)[lost]
        geo_only = int(((d_iou < -0.05) & (d_sc >= -0.10)).sum())
        sc_only = int(((d_iou >= -0.05) & (d_sc < -0.10)).sum())
        both = int(((d_iou < -0.05) & (d_sc < -0.10)).sum())
        neither = int(lost.sum()) - geo_only - sc_only - both
        print("%-11s %5d %8d %8d %8d %8d"
              % (cls, int(lost.sum()), geo_only, sc_only, both, neither))

    print()
    print("=" * 78)
    print("score-budget-matched bands, per-GT best IoU within top-k boxes")
    print("=" * 78)
    print("%-11s %2s | %-22s | %-22s | %6s"
          % ("class", "k", "base tp/near/miss", "arm tp/near/miss", "dTP"))
    for cls in CLASSES:
        for k in KBUDGET:
            b = budget[cls][k][0]
            a = budget[cls][k][1]
            if not sum(b.values()):
                continue
            print("%-11s %2d | %6d %6d %6d        | %6d %6d %6d        | %+6d"
                  % (cls, k, b[2], b[1], b[0], a[2], a[1], a[0], a[2] - b[2]))

    print()
    print("=" * 78)
    print("identity-free detection census (mean per frame, all tiers)")
    print("=" * 78)
    print("%-11s %-6s %s   %-16s %-16s"
          % ("class", "arm", "  ".join("n>%.1f" % t for t in SCORE_THRESHOLDS),
             "score p50/p75/p95", "top1 p50"))
    for cls in CLASSES:
        n_frames = len(det_counts[cls][SCORE_THRESHOLDS[0]]) // 2
        if not n_frames:
            continue
        for slot, name in ((0, "base"), (1, "arm")):
            counts = []
            for t in SCORE_THRESHOLDS:
                arr = np.array(det_counts[cls][t])
                counts.append(arr[slot::2].mean())
            scores = np.concatenate(
                [s if len(s) else np.zeros(1) for s in det_scores[cls][slot::2]])
            t1 = np.array(top1[cls][slot::2])
            print("%-11s %-6s %s   %-16s %-16s"
                  % (cls, name, "  ".join("%6.2f" % c for c in counts),
                     "%.3f/%.3f/%.3f" % (np.percentile(scores, 50),
                                         np.percentile(scores, 75),
                                         np.percentile(scores, 95)),
                     "%.3f" % np.median(t1)))


if __name__ == "__main__":
    main()
