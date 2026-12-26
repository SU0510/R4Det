#!/usr/bin/env python3
"""FP autopsy: are final-output FPs sitting on Doppler-static radar cells?

Direction-A value claim test, zero training. For each of the 480 probe5
frames: load final detections (300x7: x,y,z,w,l,h,? + score/label via
probe5 meta convention -- checked below), match to GT (IoU>0.1 same
class = TP-ish, else FP), then for each FP check the radar points inside
its BEV box: static-residual |v_res| <= 1 m/s fraction.

If most FPs have high static-cell support -> static-prior gating has a
real target population. If FPs sit on empty radar cells -> static prior
cannot suppress them (no radar evidence at all).

Also reports: FP radar-empty rate, FP distance strata.
"""
import json
import os
import pickle

import numpy as np

DUMP = ('/data/lurui/source/r4det_laca_sgcb_20261105/'
        'diagnostics_20261108/probe5_death_chain/probe5_dump.npz')
VAL_PKL = '/home/lurui/workspace/R4Det/data/TJ4D/TJ4D_infos_val.pkl'
VEL = '/home/lurui/workspace/R4Det/data/TJ4D/training/velodyne'
LAB = '/home/lurui/workspace/R4Det/data/TJ4D/training/label_2'
LOOKUP = ('/home/lurui/workspace/R4Det/data/TJ4D/'
          'tj4d_temporal_motion_lookup.json')
CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']

d = np.load(DUMP, allow_pickle=True)
idxs = [int(s) for s in d['sample_idx']]
# figure out final7 columns: inspect one frame's value ranges
f0 = d['final7_f00000']
print('final7 col stats (frame 0):')
for c in range(7):
    print(f'  col{c}: min {f0[:,c].min():8.3f} max {f0[:,c].max():8.3f} '
          f'med {np.median(f0[:,c]):8.3f}')

with open(VAL_PKL, 'rb') as f:
    infos = pickle.load(f)
calib_by_idx = {dd['image']['image_idx']: dd['calib'] for dd in infos}
with open(LOOKUP) as f:
    lk = json.load(f)['frames']


def frame_calib(idx):
    c = calib_by_idx.get(idx)
    R0 = np.eye(4); Tr = np.eye(4)
    r0 = c.get('R0_rect'); tr = c.get('Tr_velo_to_cam')
    R0[:3, :3] = np.array(r0, dtype=np.float64)
    tr = np.array(tr, dtype=np.float64)
    if tr.shape == (3, 4):
        Tr[:3, :] = tr
    else:
        Tr = tr.copy()
    return R0, Tr


def load_gt_lidar(idx):
    R0, Tr = frame_calib(idx)
    T = R0 @ Tr; R, t = T[:3, :3], T[:3, 3]
    out = []
    p = os.path.join(LAB, f'{idx:06d}.txt')
    if not os.path.exists(p):
        return out
    for line in open(p):
        q = line.split()
        if not q or q[0] not in CLASSES:
            continue
        h, w, l = float(q[8]), float(q[9]), float(q[10])
        X, Y, Z, ry = (float(q[11]), float(q[12]), float(q[13]),
                       float(q[14]))
        c = np.linalg.inv(R) @ (np.array([X, Y, Z]) - t)
        out.append(dict(cls=q[0], cx=float(c[0]), cy=float(c[1]),
                        l=l, w=w, h=h, yaw=-ry - np.pi / 2))
    return out


def in_box(xy, g, scale=1.0):
    cosr, sinr = np.cos(g['yaw']), np.sin(g['yaw'])
    dx = (xy[:, 0] - g['cx']) * cosr + (xy[:, 1] - g['cy']) * sinr
    dy = -(xy[:, 0] - g['cx']) * sinr + (xy[:, 1] - g['cy']) * cosr
    return ((np.abs(dx) <= g['l'] / 2 * scale)
            & (np.abs(dy) <= g['w'] / 2 * scale))


def bev_iou(det, gt):
    """approx rotated-BEV IoU via corner overlap of axis-aligned approx"""
    ax1 = [det['cx'] - det['l'] / 2, det['cx'] + det['l'] / 2,
           det['cy'] - det['w'] / 2, det['cy'] + det['w'] / 2]
    ax2 = [gt['cx'] - gt['l'] / 2, gt['cx'] + gt['l'] / 2,
           gt['cy'] - gt['w'] / 2, gt['cy'] + gt['w'] / 2]
    iw = min(ax1[1], ax2[1]) - max(ax1[0], ax2[0])
    ih = min(ax1[3], ax2[3]) - max(ax1[2], ax2[2])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    a1 = (ax1[1] - ax1[0]) * (ax1[3] - ax1[2])
    a2 = (ax2[1] - ax2[0]) * (ax2[3] - ax2[2])
    return inter / max(a1 + a2 - inter, 1e-9)


# column convention guess from stats printed above; adjust after inspect
COL = dict(x=0, y=1, z=2, w=3, l=4, h=5, s=6)
# probe5 dump may store [x,y,z,w,l,h,score]; label from separate key?
has_label = 'final_lab_f00000' in d.files
print('has separate label key:', has_label, '| keys sample:',
      [k for k in d.files if 'f00000' in k])

stats = dict(total_det=0, fp=0, fp_eval=0, fp_radar0=0,
             fp_static_major=0, fp_static_any=0, fp_far=0)
per_class_fp = {c: 0 for c in CLASSES}
per_class_fp_static = {c: 0 for c in CLASSES}
score_bins = []

for fi, idx in enumerate(idxs):
    key = f'final7_f{fi:05d}'
    if key not in d.files:
        continue
    det = d[key]
    pts = np.fromfile(os.path.join(VEL, f'{idx:06d}.bin'),
                      dtype=np.float32).reshape(-1, 8)
    e = lk.get(str(idx))
    gts = load_gt_lidar(idx)
    xy = pts[:, :2]
    r = np.sqrt(xy[:, 0] ** 2 + xy[:, 1] ** 2).clip(1e-6)
    if e is not None and 'ego_vx' in e:
        vres = pts[:, 3] + (e['ego_vx'] * xy[:, 0]
                            + e['ego_vy'] * xy[:, 1]) / r
    else:
        vres = None
    for row in det:
        s = row[COL['s']]
        if s < 0.05:      # below any usable threshold
            continue
        # assign class by nearest anchor convention unavailable; treat as
        # class-agnostic FP test (box matched against ANY class GT)
        dd = dict(cx=row[0], cy=row[1], l=row[4], w=row[3],
                  yaw=0.0)  # yaw unknown in dump; axis-aligned approx
        matched = False
        for g in gts:
            if bev_iou(dd, g) > 0.1:
                matched = True
                break
        stats['total_det'] += 1
        if matched:
            continue
        stats['fp'] += 1
        dist = float(np.hypot(row[0], row[1]))
        if dist > 40:
            stats['fp_far'] += 1
        m = in_box(xy, dd)
        n_in = int(m.sum())
        if n_in == 0:
            stats['fp_radar0'] += 1
            score_bins.append((s, dist, 0.0))
            continue
        stats['fp_eval'] += 1
        if vres is not None:
            frac_static = float(np.mean(np.abs(vres[m]) <= 1.0))
            if frac_static >= 0.5:
                stats['fp_static_major'] += 1
            if frac_static > 0:
                stats['fp_static_any'] += 1
            score_bins.append((s, dist, frac_static))

print('\n===== FP autopsy (score>=0.05, class-agnostic IoU>0.1 match) =====')
t, fp = stats['total_det'], stats['fp']
print(f"detections {t}, unmatched (FP) {fp} ({fp/max(t,1)*100:.1f}%)")
print(f"FP with radar=0 in box      : {stats['fp_radar0']}/{fp} "
      f"= {stats['fp_radar0']/max(fp,1)*100:.1f}%")
ev = stats['fp_eval']
print(f"FP evaluable (has radar pts): {ev}")
print(f"FP static-major (>=50% pts static): "
      f"{stats['fp_static_major']}/{max(ev,1)} "
      f"= {stats['fp_static_major']/max(ev,1)*100:.1f}%")
print(f"FP static-any  (>0 static pts)   : "
      f"{stats['fp_static_any']}/{max(ev,1)} "
      f"= {stats['fp_static_any']/max(ev,1)*100:.1f}%")
print(f"FP at >40m: {stats['fp_far']}/{fp} = "
      f"{stats['fp_far']/max(fp,1)*100:.1f}%")
sb = np.array(score_bins) if score_bins else np.zeros((0, 3))
if len(sb):
    print(f"FP score med {np.median(sb[:,0]):.3f}  dist med "
          f"{np.median(sb[:,1]):.1f} m  static-frac med "
          f"{np.median(sb[:,2]):.2f}")

with open('dear_fp_autopsy_result.json', 'w') as f:
    json.dump(dict(stats=stats,
                   note=('class-agnostic; yaw approximated as 0 for '
                         'detections (dump stores 7 cols without yaw); '
                         'IoU is axis-aligned approximation')), f, indent=2)
print('saved -> dear_fp_autopsy_result.json')
