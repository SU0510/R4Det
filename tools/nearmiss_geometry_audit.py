#!/usr/bin/env python3
"""Near-miss geometry audit on a saved full-val prediction pickle.

Read-only diagnostic over a *_pts_bbox.pkl (2040-frame predictions saved by
tools/test_vod.py --out) plus TJ4D_infos_val.pkl GT annos:

1. per-GT best-pred IoU using the evaluator's own d3_box_overlap and the
   dataset's own lidar->camera conversion (limit_yaw + convert_to CAM),
2. band classification per class/difficulty: TP (IoU>=0.5) / near-miss
   (0.25<=IoU<0.5) / miss (<0.25),
3. single-component substitution ablation on near-miss pairs: replacing only
   BEV center / depth / height / size / yaw with GT and recomputing IoU to see
   which component alone crosses the 0.5 line (the binding constraint),
4. score distribution of near-miss best preds vs TPs.

Camera box layout everywhere: [x, y, z, l, h, w, ry].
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


def moderate_mask(annos):
    trunc = np.array(annos["truncated"])
    occ = np.array(annos["occluded"])
    bbox = np.array(annos["bbox"])
    height = bbox[:, 3] - bbox[:, 1] if len(bbox) else np.zeros(0)
    return (trunc <= 0.35) & (occ <= 1) & (height >= 25.0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--infos", default="/data/TJ4D/TJ4D_infos_val.pkl")
    parser.add_argument("--tag", default="ep18")
    args = parser.parse_args()

    preds = pickle.load(open(args.pred, "rb"))
    infos = pickle.load(open(args.infos, "rb"))
    assert len(preds) == len(infos)

    stats = {}
    near_pairs = defaultdict(list)  # cls -> (pred_box, gt_box, score)

    for frame, (pred, info) in enumerate(zip(preds, infos)):
        annos = info["annos"]
        gt_names = np.array(annos["name"])
        gt_boxes = np.concatenate([
            np.array(annos["location"], dtype=np.float64),
            np.array(annos["dimensions"], dtype=np.float64),
            np.array(annos["rotation_y"], dtype=np.float64)[:, None],
        ], axis=1) if len(gt_names) else np.zeros((0, 7))
        mod = moderate_mask(annos)

        pb = pred["pts_bbox"]["boxes_3d"]
        scores = pred["pts_bbox"]["scores_3d"]
        labels = pred["pts_bbox"]["labels_3d"]
        if len(pb) == 0:
            pred_cam = np.zeros((0, 7))
            pred_scores = np.zeros((0,))
            pred_labels = np.zeros((0,), dtype=np.int64)
        else:
            pb.limit_yaw(offset=0.5, period=np.pi * 2)
            rect = info["calib"]["R0_rect"].astype(np.float32)
            tr = info["calib"]["Tr_velo_to_cam"].astype(np.float32)
            cam = pb.convert_to(Box3DMode.CAM, rect @ tr)
            # replicate dataset validity filter (image-visible + pcd range)
            center_lidar = pb.center.numpy()
            lim = torch.tensor(PCD_LIMIT)
            valid = ((center_lidar > lim[:3].numpy()) &
                     (center_lidar < lim[3:].numpy())).all(-1)
            pred_cam = cam.tensor.numpy()[valid]
            pred_scores = scores.numpy()[valid]
            pred_labels = labels.numpy()[valid]

        for ci, cls in enumerate(CLASSES):
            gsel = np.where(gt_names == cls)[0]
            for tier, mask in (("mod", mod), ("all", np.ones(len(gt_names), bool))):
                key = (cls, tier)
                s = stats.setdefault(key, {
                    "gt": 0, "tp": 0, "near": 0, "miss": 0,
                    "tp_scores": [], "near_scores": []})
                gt_idx = [i for i in gsel if mask[i]]
                s["gt"] += len(gt_idx)
                if not len(gt_idx):
                    continue
                gtb = gt_boxes[gt_idx]
                if len(pred_cam):
                    psel = pred_labels == ci
                    dtb = pred_cam[psel]
                    dsc = pred_scores[psel]
                else:
                    dtb = np.zeros((0, 7))
                    dsc = np.zeros((0,))
                if len(dtb) == 0:
                    s["miss"] += len(gt_idx)
                    continue
                iou = d3_box_overlap(
                    dtb.astype(np.float32), gtb.astype(np.float32), -1.0)
                best = iou.max(axis=0)
                bidx = iou.argmax(axis=0)
                for gi in range(len(gt_idx)):
                    b = best[gi]
                    sc = dsc[bidx[gi]]
                    if b >= 0.5:
                        s["tp"] += 1
                        s["tp_scores"].append(sc)
                    elif b >= 0.25:
                        s["near"] += 1
                        s["near_scores"].append(sc)
                        if tier == "mod":
                            near_pairs[cls].append(
                                (dtb[bidx[gi]].copy(), gtb[gi].copy(), float(sc)))
                    else:
                        s["miss"] += 1

    print("=" * 78)
    print("band decomposition (per-GT best-pred IoU)  tag=%s" % args.tag)
    print("=" * 78)
    hdr = ("%-11s %-4s %6s %5s %5s %5s  %7s %7s %7s" %
           ("class", "tier", "gt", "tp", "near", "miss",
            "rec@.5", "rec@.25", "ub@.5"))
    print(hdr)
    for cls in CLASSES:
        for tier in ("mod", "all"):
            s = stats[(cls, tier)]
            if s["gt"] == 0:
                continue
            r5 = s["tp"] / s["gt"]
            r25 = (s["tp"] + s["near"]) / s["gt"]
            ub = (s["tp"] + s["near"]) / s["gt"]
            print("%-11s %-4s %6d %5d %5d %5d  %7.3f %7.3f %7.3f" %
                  (cls, tier, s["gt"], s["tp"], s["near"], s["miss"],
                   r5, r25, ub))

    print()
    print("=" * 78)
    print("score distribution (median / mean / p25): near-miss vs TP")
    print("=" * 78)
    for cls in CLASSES:
        s = stats[(cls, "mod")]
        ns = np.array(s["near_scores"]) if s["near_scores"] else np.zeros(0)
        ts = np.array(s["tp_scores"]) if s["tp_scores"] else np.zeros(0)
        fmt = lambda a: ("%.3f/%.3f/%.3f" % (np.median(a), a.mean(),
                                             np.percentile(a, 25))
                         if len(a) else "-")
        print("%-11s near(n=%3d): %-24s TP(n=%3d): %s" %
              (cls, len(ns), fmt(ns), len(ts), fmt(ts)))

    print()
    print("=" * 78)
    print("near-miss single-component substitution (moderate pairs)")
    print("=" * 78)
    for cls in CLASSES:
        pairs = near_pairs[cls]
        if not pairs:
            print("%-11s no near-miss pairs" % cls)
            continue
        pb = np.stack([p[0] for p in pairs]).astype(np.float32)
        gb = np.stack([p[1] for p in pairs]).astype(np.float32)
        gb[:, :2] = 0.0  # d3_box_overlap ignores 2D fields; keep placeholder
        gb[:, 2] = 0.0
        # real gt camera boxes: re-store with proper fields
        gb = np.stack([p[1] for p in pairs]).astype(np.float32)
        n = len(pairs)

        def diag(boxes):
            return np.array([d3_box_overlap(
                boxes[i:i + 1], gb[i:i + 1], -1.0)[0, 0] for i in range(n)])

        base = diag(pb)
        def crossed(boxes):
            return (diag(boxes) >= 0.5).sum()
        res = {"orig>=0.5": (base >= 0.5).sum()}
        subs = {
            "center(x,z)": lambda p, g: stack(p, g, {"x": 0, "z": 2}),
            "depth(z)": lambda p, g: stack(p, g, {"z": 2}),
            "height(y)": lambda p, g: stack(p, g, {"y": 1}),
            "size(l,h,w)": lambda p, g: stack(p, g, {"l": 3, "h": 4, "w": 5}),
            "yaw(ry)": lambda p, g: stack(p, g, {"ry": 6}),
            "center+size": lambda p, g: stack(
                p, g, {"x": 0, "z": 2, "l": 3, "h": 4, "w": 5}),
            "all": lambda p, g: g.copy(),
        }
        for name, fn in subs.items():
            res[name] = crossed(fn(pb, gb))
        errs = {
            "|dxy|_bev(m)": np.hypot(pb[:, 0] - gb[:, 0], pb[:, 2] - gb[:, 2]),
            "|dz|_depth(m)": np.abs(pb[:, 2] - gb[:, 2]),
            "|dy|_height(m)": np.abs(pb[:, 1] - gb[:, 1]),
            "size_err(%)": (np.abs(pb[:, 3:6] - gb[:, 3:6]).sum(1) /
                            gb[:, 3:6].sum(1) * 100),
            "|dyaw|(deg)": np.degrees(np.abs(
                np.arctan2(np.sin(pb[:, 6] - gb[:, 6]),
                           np.cos(pb[:, 6] - gb[:, 6])))),
        }
        print("%-11s n=%d  cross-0.5 counts: %s" %
              (cls, n, "  ".join("%s=%d(%.0f%%)" % (k, v, 100 * v / n)
                                 for k, v in res.items())))
        print("%-11s err medians: %s" % (cls, "  ".join(
            "%s=%.2f" % (k, np.median(v)) for k, v in errs.items())))


def stack(pred, gt, fields):
    out = pred.copy()
    idx = {"x": 0, "y": 1, "z": 2, "l": 3, "h": 4, "w": 5, "ry": 6}
    for name, i in ((k, idx[k]) for k in fields):
        out[:, i] = gt[:, i]
    return out


if __name__ == "__main__":
    main()
