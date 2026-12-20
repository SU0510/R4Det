#!/usr/bin/env python3
"""FP autopsy v2: exact, using probe5 dump's own labels/scores/GT.

For every final detection with score>=0.05: same-class rotated-BEV
match to GT (LiDAR-style corner IoU>0.1). Unmatched = FP. For each FP,
radar points inside its box -> static-residual |v_res|<=1 fraction.

v_res = v3 + (ego_vx*x + ego_vy*y)/r   (ego-relative Doppler -> static)
"""
import json
import os

import numpy as np

DUMP = ('/data/lurui/source/r4det_laca_sgcb_20261105/'
        'diagnostics_20261108/probe5_death_chain/probe5_dump.npz')
VEL = '/home/lurui/workspace/R4Det/data/TJ4D/training/velodyne'
LOOKUP = ('/home/lurui/workspace/R4Det/data/TJ4D/'
          'tj4d_temporal_motion_lookup.json')
CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']

d = np.load(DUMP, allow_pickle=True)
N = len(d['sample_idx'])
with open(LOOKUP) as f:
    lk = json.load(f)['frames']

# box layout: TJ4D head convention (x,y,z,w,l,h,yaw) -- verify by
# comparing gt7 col dims with label sizes (w<l for cars)
g7 = d['gt7_f00000']; print('gt7 col ranges:')
for c in range(7):
    print(f'  col{c}: {g7[:,c].min():8.2f} .. {g7[:,c].max():8.2f}')


def corners(b):
    x, y, w, l, yaw = b[0], b[1], b[3], b[4], b[6]
    dx, dy = l / 2, w / 2
    cs, sn = np.cos(yaw), np.sin(yaw)
    return np.array([
        [x + dx*cs - dy*sn, y + dx*sn + dy*cs],
        [x + dx*cs + dy*sn, y + dx*sn - dy*cs],
        [x - dx*cs + dy*sn, y - dx*sn - dy*cs],
        [x - dx*cs - dy*sn, y - dx*sn - dy*cs]])


def poly_iou(b1, b2):
    c1, c2 = corners(b1), corners(b2)
    # Sutherland-Hodgman polygon clip
    def clip(poly, clip_pts):
        def inside(p, a, b):
            return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0]) >= 0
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
    def intersect(p1, p2, a, b):
        d1 = ((b[0]-a[0])*(p1[1]-a[1]) - (b[1]-a[1])*(p1[0]-a[0]))
        d2 = ((b[0]-a[0])*(p2[1]-a[1]) - (b[1]-a[1])*(p2[0]-a[0]))
        t = d1 / (d1 - d2 + 1e-12)
        return (p1[0] + t*(p2[0]-p1[0]), p1[1] + t*(p2[1]-p1[1]))
    # ensure CCW orientation for both
    def area(p):
        s = sum(p[i][0]*p[(i+1) % len(p)][1]
                - p[(i+1) % len(p)][0]*p[i][1] for i in range(len(p)))
        return s
    if area(c1.tolist()) < 0: c1 = c1[::-1]
    if area(c2.tolist()) < 0: c2 = c2[::-1]
    inter = clip(c1.tolist(), c2.tolist())
    a1 = abs(area(c1.tolist())); a2 = abs(area(c2.tolist()))
    return inter / max(a1 + a2 - inter, 1e-9)


def in_box_rot(xy, b):
    x, y, w, l, yaw = b[0], b[1], b[3], b[4], b[6]
    cs, sn = np.cos(yaw), np.sin(yaw)
    dx = (xy[:, 0]-x)*cs + (xy[:, 1]-y)*sn
    dy = -(xy[:, 0]-x)*sn + (xy[:, 1]-y)*cs
    return (np.abs(dx) <= l/2) & (np.abs(dy) <= w/2)


S = dict(det=0, fp=0, fp_radar0=0, fp_eval=0,
         static_major=0, static_any=0, far=0)
percls = {c: dict(fp=0, radar0=0, static_major=0, eval=0) for c in CLASSES}
rows = []
for fi in range(N):
    key = lambda k: f'{k}_f{fi:05d}'
    det = d[key('final7')]
    lab = d[key('finallab')]
    sc = d[key('finalsc')]
    gt = d[key('gt7')]
    glab = d[key('gtlab')]
    idx = int(d['sample_idx'][fi])
    pts = np.fromfile(os.path.join(VEL, f'{idx:06d}.bin'),
                      dtype=np.float32).reshape(-1, 8)
    xy = pts[:, :2]
    r = np.sqrt(xy[:, 0]**2 + xy[:, 1]**2).clip(1e-6)
    e = lk.get(str(idx))
    vres = (pts[:, 3] + (e['ego_vx']*xy[:, 0] + e['ego_vy']*xy[:, 1]) / r
            if e and 'ego_vx' in e else None)
    for i in range(len(det)):
        s = float(sc[i].max()) if sc.ndim > 1 else float(sc[i])
        if s < 0.05:
            continue
        c = int(lab[i])
        matched = False
        for j in range(len(gt)):
            if int(glab[j]) != c:
                continue
            if poly_iou(det[i], gt[j]) > 0.1:
                matched = True
                break
        S['det'] += 1
        if matched:
            continue
        S['fp'] += 1
        cn = CLASSES[c]
        percls[cn]['fp'] += 1
        dist = float(np.hypot(det[i, 0], det[i, 1]))
        if dist > 40:
            S['far'] += 1
        m = in_box_rot(xy, det[i])
        if int(m.sum()) == 0:
            S['fp_radar0'] += 1
            percls[cn]['radar0'] += 1
            rows.append((s, dist, 0.0, cn))
            continue
        S['fp_eval'] += 1
        percls[cn]['eval'] += 1
        if vres is not None:
            fs = float(np.mean(np.abs(vres[m]) <= 1.0))
            if fs >= 0.5:
                S['static_major'] += 1
                percls[cn]['static_major'] += 1
            if fs > 0:
                S['static_any'] += 1
            rows.append((s, dist, fs, cn))

print('\n===== FP autopsy v2 (score>=0.05, same-class rot IoU>0.1) =====')
fp = S['fp']
print(f"detections {S['det']}  FP {fp} ({fp/max(S['det'],1)*100:.1f}%)")
print(f"FP radar-empty          : {S['fp_radar0']}/{fp} = "
      f"{S['fp_radar0']/max(fp,1)*100:.1f}%")
ev = S['fp_eval']
print(f"FP static-major(>=50%)  : {S['static_major']}/{max(ev,1)} = "
      f"{S['static_major']/max(ev,1)*100:.1f}%  (of evaluable FPs)")
print(f"FP static-any(>0)       : {S['static_any']}/{max(ev,1)} = "
      f"{S['static_any']/max(ev,1)*100:.1f}%")
print(f"FP of all FPs static-major+radar0-compatible upper bound: "
      f"{(S['static_major'])/max(fp,1)*100:.1f}%")
print(f"FP >40m: {S['far']}/{fp} = {S['far']/max(fp,1)*100:.1f}%")
print('\nper class (fp / radar0 / static_major / evaluable):')
for c in CLASSES:
    v = percls[c]
    print(f"  {c:10s} {v['fp']:6d} {v['radar0']:6d} "
          f"{v['static_major']:6d} {v['eval']:6d}")
rr = np.array([(a, b, cc) for a, b, cc, _ in rows]) if rows else np.zeros((0, 3))
if len(rr):
    print(f"\nFP score med {np.median(rr[:,0]):.3f} dist med "
          f"{np.median(rr[:,1]):.1f} static-frac med {np.median(rr[:,2]):.2f}")

json.dump(dict(stats=S, per_class=percls),
          open('dear_fp_autopsy_v2_result.json', 'w'), indent=2)
print('saved -> dear_fp_autopsy_v2_result.json')
