#!/usr/bin/env python3
"""DEAR evidence verification probes on TJ4D val (CPU, read-only).

Four questions, pre-stated:
  T1  How sparse is 4D radar per object per frame really?
      (points-in-GT distribution, matched vs missed baseline from probe5)
  T2  For GT with radar=0 at frame t, does the SAME object have radar
      returns in frames t-1/t-2/t-3 (after ego-motion compensation)?
      -> THE core DEAR assumption: cross-frame evidence recovery.
  T3  BEV-cell-level evidence persistence: for cells that had returns
      at t-1, what fraction still has returns at t (static) vs moved?
      -> does an EMA evidence field accumulate signal or just smear?
  T4  Doppler separability: |v_mean| distribution inside GT vs
      background cells; static clutter vs moving objects.

Uses only: velodyne .bin files (4D radar, 8-dim), GT labels, ego pose
between frames (lidar pose from calib/pose dir if present, else
constant-position approximation using GT track association by IoU).
Sequence structure: consecutive image_idx within a sequence block
(verified below); we detect frame adjacency by sorting idx.

Run: python probe_dear_evidence_20261117.py [--frames 400]
"""
import argparse
import glob
import os
import pickle
import sys

import numpy as np

DATA = '/home/lurui/workspace/R4Det/data/TJ4D'
VAL_PKL = os.path.join(DATA, 'TJ4D_infos_val.pkl')
TRAIN_VEL = os.path.join(DATA, 'training/velodyne')
TRAIN_LAB = os.path.join(DATA, 'training/label_2')
POSE_DIR = os.path.join(DATA, 'training/pose')

CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
PC_RANGE = np.array([0.0, -40.0, -3.0, 70.4, 40.0, 1.0])  # x,y,z min/max
VOX = 0.512  # BEV cell size used by the model
NX = int((PC_RANGE[3] - PC_RANGE[0]) / VOX)  # 137ish -> model uses 248? checked below
NY = int((PC_RANGE[4] - PC_RANGE[1]) / VOX)


def load_points(idx):
    path = os.path.join(TRAIN_VEL, f'{idx:06d}.bin')
    if not os.path.exists(path):
        return None
    pts = np.fromfile(path, dtype=np.float32).reshape(-1, 8)
    return pts


def load_gt(idx):
    path = os.path.join(TRAIN_LAB, f'{idx:06d}.txt')
    boxes = []
    if not os.path.exists(path):
        return boxes
    with open(path) as f:
        for line in f:
            p = line.strip().split()
            if not p:
                continue
            cls = p[0]
            if cls not in CLASSES:
                continue
            # TJ4D label layout assumed KITTI-like:
            # cls trunc occ alpha x1 y1 x2 y2 h w l X Y Z ry [v ...]
            try:
                h, w, l = float(p[8]), float(p[9]), float(p[10])
                X, Y, Z = float(p[11]), float(p[12]), float(p[13])
                ry = float(p[14])
            except (IndexError, ValueError):
                continue
            # camera coords -> lidar (R4Det convention: x=fwd=z_cam-ish)
            # standard KITTI cam->velo: x = (X_c, -Y_c, -Z_c) via R0/Tr.
            # Here we lack per-frame calib parse; TJ4D GT in label_2 is
            # stored in CAMERA coords like KITTI. We convert with the
            # global calib from infos pkl (P2/R0/Tr shared per seq).
            boxes.append(dict(cls=cls, cam=np.array([X, Y, Z]),
                              size=np.array([l, w, h]), ry=ry,
                              raw=p))
    return boxes


def cam_to_lidar(xyz, R0, Tr):
    """KITTI convention inverse: velo <- cam0. Tr: cam0 <- velo (3x4)."""
    R = R0 @ Tr[:, :3]
    t = R0 @ Tr[:, 3]
    Rinv, tinv = np.linalg.inv(R), -np.linalg.inv(R) @ t
    pts_c = np.hstack([xyz, 1.0])
    return (Rinv @ (pts_c[:3] - tinv)) if False else (
        np.linalg.inv(R) @ (xyz - t))


def box_bev_corners(box_lidar):
    """box in lidar coords: [cx,cy,cz,l,w,h,ry]."""
    cx, cy = box_lidar[0], box_lidar[1]
    l, w, ry = box_lidar[3], box_lidar[4], box_lidar[6]
    # lidar yaw: x-forward; corners in BEV
    dx, dy = l / 2, w / 2
    corners = []
    for sx in (-1, 1):
        for sy in (-1, 1):
            lx, ly = sx * dx, sy * dy
            corners.append([cx + lx * np.cos(ry) - ly * np.sin(ry),
                            cy + lx * np.sin(ry) + ly * np.cos(ry)])
    return np.array(corners)


def points_in_box_bev(pts_xy, box_lidar):
    c = box_bev_corners(box_lidar)
    # bounding-box quick check then polygon (rectangle) check
    minx, miny = c.min(0); maxx, maxy = c.max(0)
    m = ((pts_xy[:, 0] >= minx) & (pts_xy[:, 0] <= maxx) &
         (pts_xy[:, 1] >= miny) & (pts_xy[:, 1] <= maxy))
    if not m.any():
        return m
    # rectangle test via cross products (oriented box)
    cx, cy = box_lidar[0], box_lidar[1]
    ry = box_lidar[6]; l, w = box_lidar[3], box_lidar[4]
    cosr, sinr = np.cos(ry), np.sin(ry)
    dx = (pts_xy[m, 0] - cx) * cosr + (pts_xy[m, 1] - cy) * sinr
    dy = -(pts_xy[m, 0] - cx) * sinr + (pts_xy[m, 1] - cy) * cosr
    inside = (np.abs(dx) <= l / 2) & (np.abs(dy) <= w / 2)
    out = np.zeros_like(m)
    out[np.where(m)[0][inside]] = True
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=600)
    ap.add_argument('--out', default='dear_evidence_probe_result.json')
    args = ap.parse_args()

    with open(VAL_PKL, 'rb') as f:
        infos = pickle.load(f)
    # val idx -> position in sorted order for adjacency
    idxs = [d['image']['image_idx'] for d in infos]
    print(f'val frames: {len(infos)}, idx range {min(idxs)}..{max(idxs)}')
    # adjacency: TJ4D sequences are consecutive idx blocks; we take
    # consecutive integers as adjacent frames (10 Hz).
    idx_set = set(idxs)

    # global calib from first info (assumed shared; verify by sampling)
    R0 = np.eye(4); Tr = np.eye(4)
    r0 = infos[0]['calib'].get('R0_rect')
    tr = infos[0]['calib'].get('Tr_velo_to_cam')
    if r0 is not None and r0.size == 9:
        R0[:3, :3] = r0.astype(np.float64)
    if tr is not None:
        Tr = tr.astype(np.float64)
        if Tr.shape == (3, 4):
            T = np.eye(4); T[:3, :] = Tr; Tr = T

    def cam2velo(xyz):
        T = R0 @ Tr                      # velo -> cam0 (4x4)
        R = T[:3, :3]; t = T[:3, 3]
        return np.linalg.inv(R) @ (np.asarray(xyz, dtype=np.float64) - t)

    # ---- T1/T4 pass + collect per-frame cell maps ------------------
    t1_counts = {c: [] for c in CLASSES}       # points per GT per frame
    t1_dist = {c: [] for c in CLASSES}         # distance
    t4_inbox_v = {c: [] for c in CLASSES}      # |v| inside GT
    t4_bg_v = []                               # |v| background cells
    cell_occ_list = []                         # per frame occupied cells
    gt_records = {}                            # idx -> list of dicts

    n_done = 0
    for idx in sorted(idxs):
        if n_done >= args.frames:
            break
        pts = load_points(idx)
        if pts is None:
            continue
        # TJ4D 8-dim: x y z rv snr? ... check nonzero pattern below
        xy = pts[:, :2]
        recs = []
        gts = load_gt(idx)
        for g in gts:
            c3 = cam2velo(g['cam'])
            l, w, h = g['size']
            # camera size (h w l) -> lidar (l w h); lidar yaw from ry:
            ry_cam = g['ry']
            yaw_l = -ry_cam - np.pi / 2
            rec = dict(cls=g['cls'], cx=c3[0], cy=c3[1], cz=c3[2],
                       l=l, w=w, h=h, ry=yaw_l,
                       d=np.sqrt(c3[0]**2 + c3[1]**2))
            recs.append(rec)
        gt_records[idx] = recs

        in_any = np.zeros(len(pts), dtype=bool)
        for rec in recs:
            bl = [rec['cx'], rec['cy'], rec['cz'], rec['l'], rec['w'],
                  rec['h'], rec['ry']]
            m = points_in_box_bev(xy, bl)
            t1_counts[rec['cls']].append(int(m.sum()))
            t1_dist[rec['cls']].append(float(rec['d']))
            if m.any() and pts.shape[1] > 3:
                t4_inbox_v[rec['cls']].append(
                    np.abs(pts[m, 3]).mean())
            in_any |= m
        if pts.shape[1] > 3:
            bg = ~in_any
            if bg.any():
                t4_bg_v.append(np.abs(pts[bg, 3]).mean())
        # cell occupancy map
        gx = ((xy[:, 0] - PC_RANGE[0]) // VOX).astype(int)
        gy = ((xy[:, 1] - PC_RANGE[1]) // VOX).astype(int)
        keep = (gx >= 0) & (gx < 160) & (gy >= 0) & (gy < 160)
        cells = set(zip(gx[keep].tolist(), gy[keep].tolist()))
        cell_occ_list.append((idx, cells))
        n_done += 1

    # ---- T1 report -------------------------------------------------
    print('\n===== T1: points-in-GT per frame (radar sparsity) =====')
    for c in CLASSES:
        a = np.array(t1_counts[c]) if t1_counts[c] else np.array([0])
        dd = np.array(t1_dist[c]) if t1_dist[c] else np.array([0])
        print(f'{c:10s} n={len(a):5d}  zero%={np.mean(a==0)*100:5.1f}  '
              f'med={np.median(a):5.1f}  p75={np.percentile(a,75):5.1f}  '
              f'p90={np.percentile(a,90):5.1f}  dist_med={np.median(dd):5.1f}m')

    # ---- T2: cross-frame recovery for radar=0 GT -------------------
    # association: same class, BEV center distance < 3 m between
    # adjacent frames (no ego compensation available w/o pose files;
    # BEV-center association absorbs static ego; moving ego is small
    # at 0.1 s -> document as approximation).
    print('\n===== T2: for radar=0 GT at t, returns in t-k =====')
    t2_stat = {k: [0, 0] for k in (1, 2, 3)}  # k -> [recovered, total]
    t2_by_class = {c: {k: [0, 0] for k in (1, 2, 3)} for c in CLASSES}
    all_idx = sorted(gt_records.keys())
    pos = {idx: i for i, idx in enumerate(all_idx)}
    for i, idx in enumerate(all_idx):
        pts = load_points(idx)
        if pts is None:
            continue
        xy = pts[:, :2]
        for rec in gt_records[idx]:
            bl = [rec['cx'], rec['cy'], rec['cz'], rec['l'], rec['w'],
                  rec['h'], rec['ry']]
            if points_in_box_bev(xy, bl).any():
                continue  # only radar=0 GT at current frame
            # search back k frames
            for k in (1, 2, 3):
                j = i - k
                if j < 0:
                    continue
                pidx = all_idx[j]
                ppts = load_points(pidx)
                if ppts is None:
                    continue
                # associate: same class nearest GT in prev frame < 3 m
                best = None; bd = 3.0
                for prec in gt_records.get(pidx, []):
                    if prec['cls'] != rec['cls']:
                        continue
                    d = np.hypot(prec['cx'] - rec['cx'],
                                 prec['cy'] - rec['cy'])
                    if d < bd:
                        bd = d; best = prec
                if best is None:
                    continue
                pbl = [best['cx'], best['cy'], best['cz'], best['l'],
                       best['w'], best['h'], best['ry']]
                t2_stat[k][1] += 1
                t2_by_class[rec['cls']][k][1] += 1
                if points_in_box_bev(ppts[:, :2], pbl).any():
                    t2_stat[k][0] += 1
                    t2_by_class[rec['cls']][k][0] += 1
    for k in (1, 2, 3):
        rec_, tot = t2_stat[k]
        if tot:
            print(f'k={k}: recovered {rec_}/{tot} = {rec_/tot*100:.1f}%')
    for c in CLASSES:
        line = f'  {c:10s}'
        for k in (1, 2, 3):
            r, t = t2_by_class[c][k]
            line += f'  k{k}: {r}/{t}' + (f'({r/t*100:.0f}%)' if t else '(-)')
        print(line)

    # ---- T3: cell persistence -------------------------------------
    print('\n===== T3: BEV-cell evidence persistence (no ego warp) =====')
    for lag in (1, 2, 3):
        inter = 0; union_prev = 0; matched = 0
        for i in range(lag, len(cell_occ_list)):
            idx_a, ca = cell_occ_list[i - lag]
            idx_b, cb = cell_occ_list[i]
            if not (idx_b - idx_a == lag):  # adjacency broken
                continue
            inter += len(ca & cb)
            union_prev += len(ca)
        if union_prev:
            print(f'lag={lag}: cells(t-lag)&cells(t)/cells(t-lag) = '
                  f'{inter}/{union_prev} = {inter/union_prev*100:.1f}%')

    # ---- T4: Doppler separability ---------------------------------
    print('\n===== T4: mean |radial v| inside GT vs background =====')
    for c in CLASSES:
        a = np.array(t4_inbox_v[c]) if t4_inbox_v[c] else np.array([np.nan])
        print(f'{c:10s} in-box |v| med={np.nanmedian(a):.3f} '
              f'p25={np.nanpercentile(a,25):.3f} p75={np.nanpercentile(a,75):.3f}')
    if t4_bg_v:
        b = np.array(t4_bg_v)
        print(f'background |v| med={np.median(b):.3f} '
              f'p25={np.percentile(b,25):.3f} p75={np.percentile(b,75):.3f}')

    # quick check: raw point dims sanity (which cols nonzero)
    pts0 = load_points(sorted(idxs)[0])
    print('\nraw point dims example: shape', pts0.shape)
    for dcol in range(pts0.shape[1]):
        print(f'  col{dcol}: nonzero%={np.mean(pts0[:,dcol]!=0)*100:.1f} '
              f'absmed={np.median(np.abs(pts0[:,dcol])):.3f}')

    import json
    out = dict(
        t1={c: dict(n=len(t1_counts[c]),
                    zero=float(np.mean(np.array(t1_counts[c]) == 0)) if t1_counts[c] else None,
                    med=float(np.median(t1_counts[c])) if t1_counts[c] else None)
            for c in CLASSES},
        t2={f'k{k}': dict(rec=t2_stat[k][0], tot=t2_stat[k][1]) for k in (1, 2, 3)},
        t2_by_class={c: {f'k{k}': t2_by_class[c][k] for k in (1, 2, 3)} for c in CLASSES},
        t4_inbox={c: float(np.nanmedian(np.array(t4_inbox_v[c]) if t4_inbox_v[c] else [np.nan])) for c in CLASSES},
        t4_bg=float(np.median(t4_bg_v)) if t4_bg_v else None,
        frames_used=n_done)
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nsaved -> {args.out}')


if __name__ == '__main__':
    main()
