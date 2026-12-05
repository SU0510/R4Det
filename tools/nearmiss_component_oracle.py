#!/usr/bin/env python3
"""Component-wise geometry oracle on a saved full-val prediction pickle.

For every moderate GT whose best same-class prediction lands in the near-miss
band (0.25 <= IoU3D < 0.5), replace one component of that prediction's box
with GT (size / BEV center / depth / height / yaw / all) and re-run the
official TJ4D evaluator on the modified outputs.  Reports the exact 81-key AP
delta per variant.  All box surgery happens in camera coordinates using the
evaluator's own conventions; predictions are converted back to
LiDARInstance3DBoxes for the official evaluate() path.

Camera layout: [x, y, z, l, h, w, ry].  Predictions use a +90-degree yaw label
convention with l/w swapped relative to GT annos; the substitution maps GT
components into the prediction convention so geometry is what changes.
"""

import argparse
import copy
import os
import pickle
import sys

# Must flip the legacy flag BEFORE any mmdet3d import: the evaluator silently
# downgrades otherwise (the use_old_version-late trap documented in
# training_runs_full.md section 104.38.3; ~ -2.4 Overall on this stack).
sys.path.insert(0, "/data/lurui/source/r4det_b403963_20261022/tools")
import training_old_version  # noqa: E402

training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

import numpy as np  # noqa: E402
import torch  # noqa: E402

from mmdet3d.core.bbox.structures import (
    Box3DMode, CameraInstance3DBoxes, LiDARInstance3DBoxes)
from mmdet3d.core.evaluation.kitti_utils.eval import d3_box_overlap
from mmdet3d.datasets import build_dataloader, build_dataset
from mmcv import Config

CLASSES = ("Pedestrian", "Cyclist", "Car", "Truck")
PCD = np.array([0, -40, -3, 70.4, 40, 0.0], dtype=np.float32)
MAIN = "pts_bbox/KITTI/Overall_3D_moderate"


def moderate_mask(annos):
    trunc = np.array(annos["truncated"])
    occ = np.array(annos["occluded"])
    bbox = np.array(annos["bbox"])
    return ((trunc <= 0.35) & (occ <= 1) &
            ((bbox[:, 3] - bbox[:, 1]) >= 25.0))


def collect_near_pairs(preds, infos, band="near"):
    """Return frame -> {cls: [(pred_row_idx, gt_camera_box, pred_camera_box)]}.

    band="near" keeps GTs whose best pred IoU is in [0.25, 0.5); band="miss"
    keeps GTs whose best pred IoU is < 0.25 (a pred of that class exists).
    """
    assert band in ("near", "miss")
    lo, hi = ((0.25, 0.5) if band == "near" else (-1.0, 0.25))
    plan = []
    for pred, info in zip(preds, infos):
        annos = info["annos"]
        names = np.array(annos["name"])
        gt = np.concatenate([
            np.array(annos["location"], dtype=np.float64),
            np.array(annos["dimensions"], dtype=np.float64),
            np.array(annos["rotation_y"], dtype=np.float64)[:, None],
        ], axis=1) if len(names) else np.zeros((0, 7))
        mod = moderate_mask(annos) if len(names) else np.zeros(0, bool)
        pb = pred["pts_bbox"]["boxes_3d"]
        if len(pb) == 0:
            plan.append({})
            continue
        pb.limit_yaw(offset=0.5, period=np.pi * 2)
        rect = info["calib"]["R0_rect"].astype(np.float32)
        tr = info["calib"]["Tr_velo_to_cam"].astype(np.float32)
        cam = pb.convert_to(Box3DMode.CAM, rect @ tr)
        center = pb.center.numpy()
        valid = ((center > PCD[:3]) & (center < PCD[3:])).all(-1)
        pred_cam_all = cam.tensor.numpy()
        pred_cam = pred_cam_all[valid]
        keep_idx = np.where(valid)[0]
        labels = pred["pts_bbox"]["labels_3d"].numpy()[valid]
        per_class = {}
        for ci, cls in enumerate(CLASSES):
            gsel = [i for i in range(len(names))
                    if names[i] == cls and mod[i]]
            if not gsel:
                continue
            gtb = gt[gsel]
            dtb = pred_cam[labels == ci]
            rows = keep_idx[labels == ci]
            if len(dtb) == 0:
                continue
            iou = d3_box_overlap(dtb.astype(np.float32),
                                 gtb.astype(np.float32), -1.0)
            best = iou.max(axis=0)
            bidx = iou.argmax(axis=0)
            hits = []
            for gi in range(len(gsel)):
                if lo <= best[gi] < hi:
                    hits.append((int(rows[bidx[gi]]),
                                 gtb[gi].copy(), dtb[bidx[gi]].copy(),
                                 float(best[gi])))
            if hits:
                # one pred row may be the best match of several GTs; replacing
                # it for one GT would steal the other's box, so keep only the
                # highest-IoU pair per pred row
                by_row = {}
                for row, gt_row, pred_row, iou in hits:
                    if row not in by_row or iou > by_row[row][3]:
                        by_row[row] = (row, gt_row, pred_row, iou)
                deduped = list(by_row.values())
                per_class[ci] = deduped
        plan.append(per_class)
    return plan


def substitute(pred_cam_row, gt_row, comp):
    """Return a pred-convention camera row with one GT component injected.

    Under use_old_version() the converted prediction camera yaw is directly
    aligned with GT rotation_y (verified: TP |dyaw| median ~4-6 deg, Car
    180-deg front/back flips are geometric identity), so components copy
    directly with no l/w swap.
    """
    out = pred_cam_row.copy()
    if comp == "size":
        out[3:6] = gt_row[3:6]
    elif comp == "bev_center":
        out[0], out[2] = gt_row[0], gt_row[2]
    elif comp == "depth":
        out[2] = gt_row[2]
    elif comp == "height":
        out[1] = gt_row[1]
    elif comp == "yaw":
        out[6] = gt_row[6]
    elif comp == "all":
        out[:] = gt_row
    else:
        raise ValueError(comp)
    return out


def merge_plans(a, b):
    merged = []
    for pa, pb in zip(a, b):
        frame = {}
        for ci, hits in list(pa.items()) + list(pb.items()):
            by_row = {h[0]: h for h in hits}
            frame[ci] = list(by_row.values())
        merged.append(frame)
    return merged


def apply_plan(preds, plan, infos, comp, only_class=None):
    out_preds = copy.deepcopy(preds)
    n_hits = 0
    for frame, per_class in enumerate(plan):
        if not per_class:
            continue
        info = infos[frame]
        rect = info["calib"]["R0_rect"].astype(np.float32)
        tr = info["calib"]["Tr_velo_to_cam"].astype(np.float32)
        rt_inv = np.linalg.inv(rect @ tr)
        boxes = out_preds[frame]["pts_bbox"]["boxes_3d"]
        tensor = boxes.tensor.clone()
        for ci, hits in per_class.items():
            if only_class is not None and ci != only_class:
                continue
            rows = np.array([h[0] for h in hits])
            new_cam = np.stack([
                substitute(h[2], h[1], comp) for h in hits])
            cam_boxes = CameraInstance3DBoxes(
                torch.tensor(new_cam, dtype=torch.float32),
                box_dim=7, origin=(0.5, 1.0, 0.5))
            lidar_boxes = cam_boxes.convert_to(Box3DMode.LIDAR, rt_inv)
            tensor[rows] = lidar_boxes.tensor.to(tensor.dtype)
            n_hits += len(rows)
        out_preds[frame]["pts_bbox"]["boxes_3d"] = LiDARInstance3DBoxes(
            tensor, box_dim=7)
    return out_preds, n_hits


def evaluate(pred_list, cfg):
    dataset = build_dataset(cfg.data.test)
    kwargs = {"metric": "bbox"}
    return dataset.evaluate(pred_list, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pred", required=True)
    parser.add_argument("--infos", default="/data/TJ4D/TJ4D_infos_val.pkl")
    parser.add_argument("--config", required=True)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    preds = pickle.load(open(args.pred, "rb"))
    infos = pickle.load(open(args.infos, "rb"))
    cfg = Config.fromfile(args.config)
    cfg.data.test.test_mode = True

    print("collecting near-miss pairs ...", flush=True)
    plan = collect_near_pairs(preds, infos, "near")
    total = {ci: sum(len(per_class[ci]) for per_class in plan if ci in per_class)
             for ci in range(4)}
    print("near pairs:", {CLASSES[ci]: total[ci] for ci in range(4)})
    print("collecting miss-band pairs ...", flush=True)
    miss_plan = collect_near_pairs(preds, infos, "miss")
    miss_total = {ci: sum(len(per_class[ci]) for per_class in miss_plan
                          if ci in per_class) for ci in range(4)}
    print("miss pairs (pred exists):",
          {CLASSES[ci]: miss_total[ci] for ci in range(4)})

    variants = [("original", None, None, None)]
    for comp in ("all", "size", "bev_center", "depth", "height", "yaw"):
        variants.append((comp, comp, None, plan))
    for ci in range(4):
        variants.append(("class_%s_all" % CLASSES[ci], "all", ci, plan))
    for ci in range(4):
        variants.append(("miss_class_%s_all" % CLASSES[ci], "all", ci,
                         miss_plan))
    variants.append(("miss_all_all", "all", None, miss_plan))
    variants.append(("near_plus_miss_all", "all", None,
                     merge_plans(plan, miss_plan)))

    report = {}
    base = None
    for name, comp, only, use_plan in variants:
        if comp is None:
            modified, nhits = preds, 0
        else:
            modified, nhits = apply_plan(preds, use_plan, infos, comp, only)
        res = evaluate(modified, cfg)
        if base is None:
            base = res
        report[name] = {"hits": nhits, "overall": res[MAIN],
                        "delta": res[MAIN] - base[MAIN],
                        "per_class": {
                            "%s_3D_mod_%s" % (c, t):
                                res["pts_bbox/KITTI/%s_3D_moderate_%s" % (c, t)]
                            for c, t in [("Car", "strict"), ("Truck", "strict"),
                                         ("Pedestrian", "loose"),
                                         ("Cyclist", "loose")]}}
        print("%-22s hits=%4d Overall=%8.4f Δ=%+7.4f" %
              (name, nhits, res[MAIN], report[name]["delta"]), flush=True)
        if comp is not None:
            deltas = {k: v - base["pts_bbox/KITTI/%s" %
                                   k.replace("_3D_mod_", "_3D_moderate_")]
                      for k, v in report[name]["per_class"].items()}
            print("    per-class Δ: " + "  ".join(
                "%s%+.2f" % (k.split("_")[0], d) for k, d in deltas.items()))

    if args.out:
        pickle.dump(report, open(args.out, "wb"))
        print("wrote", args.out)


if __name__ == "__main__":
    main()
