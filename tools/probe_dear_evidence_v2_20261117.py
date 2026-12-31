#!/usr/bin/env python3
"""DEAR evidence probe v2: ego-compensated, multi-sequence windows.

Fixes over v1:
  - samples ~50 windows of 6 consecutive frames evenly across the FULL
    val set (v1's first-500 hit one sequence; Ped n=1 artifact)
  - ego-compensates t-k points/GT into frame-t ego coords using the
    per-frame Doppler ego velocity in tj4d_temporal_motion_lookup.json
    (static object at prev ego-coord p appears at p - v_ego*dt now)
  - T2 reports distance strata (<=40m / >40m) and uses only pairs with
    idx gap 1 and lookup delta_t available
  - T4 uses STATIC-RESIDUAL Doppler: v_res = v_rad - (vx*x+vy*y)/r
    (v3 in raw points is ego-relative; static clutter -> ~0 residual,
    moving objects -> |v_res| large). Reports separability both in-box
    and background.
  - T3 persistence reported raw AND ego-compensated (integer cell shift)

Run: python -I probe_dear_evidence_v2_20261117.py [--windows 50]
"""
import argparse
import json
import os
import pickle

import numpy as np

DATA = '/home/lurui/workspace/R4Det/data/TJ4D'
VAL_PKL = os.path.join(DATA, 'TJ4D_infos_val.pkl')
VEL = os.path.join(DATA, 'training/velodyne')
LAB = os.path.join(DATA, 'training/label_2')
LOOKUP = os.path.join(DATA, 'tj4d_temporal_motion_lookup.json')
CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
PC_RANGE = (0.0, -40.0, 70.4, 40.0)
VOX = 0.512
MAXC = 160


def load_points(idx):
    p = os.path.join(VEL, f'{idx:06d}.bin')
    if not os.path.exists(p):
        return None
    return np.fromfile(p, dtype=np.float32).reshape(-1, 8)


def load_gt_lidar(idx, R0, Tr):
    """GT boxes in lidar coords: [cx,cy,l,w,ry,cls]."""
    p = os.path.join(LAB, f'{idx:06d}.txt')
    out = []
    if not os.path.exists(p):
        return out
    with open(p) as f:
        for line in f:
            q = line.strip().split()
            if not q or q[0] not in CLASSES:
                continue
            try:
                h, w, l = float(q[8]), float(q[9]), float(q[10])
                X, Y, Z, ry = float(q[11]), float(q[12]), float(q[13]), float(q[14])
            except (IndexError, ValueError):
                continue
            T = R0 @ Tr
            R, t = T[:3, :3], T[:3, 3]
            c = np.linalg.inv(R) @ (np.array([X, Y, Z]) - t)
            out.append(dict(cls=q[0], cx=float(c[0]), cy=float(c[1]),
                            l=l, w=w, yaw=-ry - np.pi / 2))
    return out


def in_box(xy, g):
    cosr, sinr = np.cos(g['yaw']), np.sin(g['yaw'])
    dx = (xy[:, 0] - g['cx']) * cosr + (xy[:, 1] - g['cy']) * sinr
    dy = -(xy[:, 0] - g['cx']) * sinr + (xy[:, 1] - g['cy']) * cosr
    return (np.abs(dx) <= g['l'] / 2) & (np.abs(dy) <= g['w'] / 2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--windows', type=int, default=60)
    ap.add_argument('--out', default='dear_evidence_probe_v2_result.json')
    args = ap.parse_args()

    with open(VAL_PKL, 'rb') as f:
        infos = pickle.load(f)
    with open(LOOKUP) as f:
        lk = json.load(f)['frames']
    idxs = sorted(d['image']['image_idx'] for d in infos)
    idx_set = set(idxs)
    # PER-FRAME calib (TJ4D sequences have their own extrinsics; v2's
    # single-calib bug produced misplaced boxes -> T1 zero% 85-100%)
    calib_by_idx = {d['image']['image_idx']: d['calib'] for d in infos}

    def frame_calib(idx):
        c = calib_by_idx.get(idx)
        R0 = np.eye(4); Tr = np.eye(4)
        if c is None:
            return R0, Tr
        r0 = c.get('R0_rect'); tr = c.get('Tr_velo_to_cam')
        if r0 is not None and np.array(r0).size == 9:
            R0[:3, :3] = np.array(r0, dtype=np.float64)
        if tr is not None:
            tr = np.array(tr, dtype=np.float64)
            if tr.shape == (3, 4):
                Tr[:3, :] = tr
            elif tr.shape == (4, 4):
                Tr = tr.copy()
        return R0, Tr

    # windows: start points evenly spaced, keep 6 consecutive in idx_set
    # with lookup entry for the pairs we need
    starts = np.linspace(0, len(idxs) - 7, args.windows).astype(int)
    frames = {}
    for s in starts:
        w = [i for i in idxs[s:s + 6]]
        if len(w) < 6:
            continue
        frames[w[3]] = w  # anchor = 4th frame, 3 back available
    anchors = sorted(frames)
    print(f'windows: {len(anchors)}, anchors span {anchors[0]}..{anchors[-1]}')

    # ---- collect ---------------------------------------------------
    pts_cache = {}
    gt_cache = {}

    def P(i):
        if i not in pts_cache:
            pts_cache[i] = load_points(i)
        return pts_cache[i]

    def G(i):
        if i not in gt_cache:
            R0i, Tri = frame_calib(i)
            gt_cache[i] = load_gt_lidar(i, R0i, Tri)
        return gt_cache[i]

    def ego_shift(cur, prev):
        """translation to move prev-ego coords into cur-ego coords:
        static object p_prev appears at p_prev - v_ego*dt."""
        e = lk.get(str(cur))
        if e is None or 'delta_t' not in e:
            return None
        return np.array([e['ego_vx'] * e['delta_t'],
                         e['ego_vy'] * e['delta_t']])

    t1 = {c: [] for c in CLASSES}
    t1_d = {c: [] for c in CLASSES}
    t4_res_in = {c: [] for c in CLASSES}
    t4_res_bg = []
    npts_all = []

    for a in anchors:
        pts = P(a)
        if pts is None:
            continue
        npts_all.append(len(pts))
        xy = pts[:, :2]
        # static-residual Doppler per point
        r = np.sqrt(xy[:, 0] ** 2 + xy[:, 1] ** 2).clip(1e-6)
        vres = pts[:, 3] + (lk[str(a)]['ego_vx'] * xy[:, 0]
                            + lk[str(a)]['ego_vy'] * xy[:, 1]) / r \
            if str(a) in lk and 'ego_vx' in lk[str(a)] else None
        inany = np.zeros(len(pts), bool)
        for g in G(a):
            m = in_box(xy, g)
            t1[g['cls']].append(int(m.sum()))
            t1_d[g['cls']].append(float(np.hypot(g['cx'], g['cy'])))
            if m.any() and vres is not None:
                t4_res_in[g['cls']].append(
                    float(np.mean(np.abs(vres[m]))))
            inany |= m
        if vres is not None:
            t4_res_bg.extend(np.abs(vres[~inany]).tolist())

    print('\n===== T1: radar points inside GT per frame (all val windows)')
    for c in CLASSES:
        a = np.array(t1[c]) if t1[c] else np.array([0])
        d = np.array(t1_d[c]) if t1_d[c] else np.array([0])
        far = a[d > 40]
        print(f'{c:10s} n={len(a):5d} zero%={np.mean(a==0)*100:5.1f} '
              f'med={np.median(a):5.1f} p75={np.percentile(a,75):5.1f} '
              f'p90={np.percentile(a,90):5.1f} | >40m: n={len(far):4d} '
              f'zero%={np.mean(far==0)*100 if len(far) else 0:5.1f} '
              f'med={np.median(far) if len(far) else 0:5.1f}')
    print(f'points/frame: med={np.median(npts_all):.0f} '
          f'p10={np.percentile(npts_all,10):.0f} '
          f'p90={np.percentile(npts_all,90):.0f}')

    # ---- T2: ego-compensated cross-frame recovery --------------------
    print('\n===== T2 (ego-compensated): radar=0 GT at t -> returns at t-k')
    t2 = {k: [0, 0] for k in (1, 2, 3)}
    t2c = {c: {k: [0, 0] for k in (1, 2, 3)} for c in CLASSES}
    t2d = {'near': {k: [0, 0] for k in (1, 2, 3)},
           'far': {k: [0, 0] for k in (1, 2, 3)}}
    t2u = [0, 0]  # union over k=1..3: recovered-at-any-k / eligible
    for a in anchors:
        pts = P(a)
        if pts is None:
            continue
        xy = pts[:, :2]
        for g in G(a):
            if in_box(xy, g).any():
                continue
            d = float(np.hypot(g['cx'], g['cy']))
            any_elig = False; any_rec = False
            for k in (1, 2, 3):
                prev = a - k
                if prev not in idx_set:
                    continue
                sh = ego_shift(a, prev)
                if sh is None:
                    continue
                ppts = P(prev)
                if ppts is None:
                    continue
                # associate GT in prev frame (compensated into cur coords)
                best, bd = None, 3.0
                for pg in G(prev):
                    if pg['cls'] != g['cls']:
                        continue
                    pcx, pcy = pg['cx'] - sh[0] * 0, pg['cy']  # placeholder
                # NOTE: cumulative shift over k frames: use lookup of each
                # intermediate frame (a-j -> a-j+1). Simpler: sum shifts.
                tot = np.zeros(2)
                ok = True
                for j in range(k, 0, -1):
                    e = lk.get(str(a - j + 1))
                    if e is None or 'delta_t' not in e:
                        ok = False
                        break
                    tot += [e['ego_vx'] * e['delta_t'],
                            e['ego_vy'] * e['delta_t']]
                if not ok:
                    continue
                for pg in G(prev):
                    if pg['cls'] != g['cls']:
                        continue
                    dd = np.hypot(pg['cx'] - tot[0] - g['cx'],
                                  pg['cy'] - tot[1] - g['cy'])
                    if dd < bd:
                        bd, best = dd, pg
                if best is None:
                    continue
                gprev = dict(best, cx=best['cx'] - tot[0],
                             cy=best['cy'] - tot[1])
                m = in_box(ppts[:, :2], gprev)
                t2[k][1] += 1
                t2c[g['cls']][k][1] += 1
                t2d['far' if d > 40 else 'near'][k][1] += 1
                if m.any():
                    t2[k][0] += 1
                    t2c[g['cls']][k][0] += 1
                    t2d['far' if d > 40 else 'near'][k][0] += 1
                # union bookkeeping (m computed for this k)
                any_elig = True
                if m.any():
                    any_rec = True
            if any_elig:
                t2u[1] += 1
                if any_rec:
                    t2u[0] += 1
    if t2u[1]:
        print(f'UNION k1-3: {t2u[0]}/{t2u[1]} = {t2u[0]/t2u[1]*100:.1f}%')
    for k in (1, 2, 3):
        rr, tt = t2[k]
        if tt:
            print(f'k={k}: {rr}/{tt} = {rr/tt*100:.1f}%  '
                  f"(near: {t2d['near'][k][0]}/{t2d['near'][k][1]}, "
                  f"far: {t2d['far'][k][0]}/{t2d['far'][k][1]})")
    for c in CLASSES:
        line = f'  {c:10s}'
        for k in (1, 2, 3):
            r, t = t2c[c][k]
            line += f'  k{k}:{r}/{t}' + (f'({r/t*100:.0f}%)' if t else '(-)')
        print(line)

    # ---- T3: cell persistence raw vs ego-compensated -----------------
    print('\n===== T3: occupied-cell persistence lag=1 (raw vs ego-comp)')
    pairs = [(a - 1, a) for a in anchors if a - 1 in idx_set]
    inter_r = un_r = inter_c = un_c = 0
    for p_, a in pairs:
        pp, cp = P(p_), P(a)
        if pp is None or cp is None:
            continue
        e = lk.get(str(a))
        if e is None or 'delta_t' not in e:
            continue
        sx = int(round(e['ego_vx'] * e['delta_t'] / VOX))
        sy = int(round(e['ego_vy'] * e['delta_t'] / VOX))

        def cells(pxy, ox=0, oy=0):
            gx = ((pxy[:, 0] - PC_RANGE[0]) // VOX).astype(int) + ox
            gy = ((pxy[:, 1] - PC_RANGE[1]) // VOX).astype(int) + oy
            k = (gx >= 0) & (gx < MAXC) & (gy >= 0) & (gy < MAXC)
            return set(zip(gx[k].tolist(), gy[k].tolist()))
        c_prev = cells(pp[:, :2])
        c_cur = cells(cp[:, :2])
        c_prev_shift = cells(pp[:, :2], -sx, -sy)
        inter_r += len(c_prev & c_cur); un_r += len(c_prev)
        inter_c += len(c_prev_shift & c_cur); un_c += len(c_prev_shift)
    if un_r and un_c:
        print(f'raw      : {inter_r}/{un_r} = {inter_r/un_r*100:.1f}%')
        print(f'ego-comp : {inter_c}/{un_c} = {inter_c/un_c*100:.1f}%')

    # ---- T4: static-residual Doppler separability ---------------------
    print('\n===== T4: static-residual |v_res| in-box vs background')
    for c in CLASSES:
        a = np.array(t4_res_in[c]) if t4_res_in[c] else np.array([np.nan])
        print(f'{c:10s} |v_res| med={np.nanmedian(a):6.3f} '
              f'p25={np.nanpercentile(a,25):6.3f} '
              f'p75={np.nanpercentile(a,75):6.3f} '
              f'frac>1m/s={np.nanmean(a > 1.0)*100 if len(a) else 0:5.1f}%')
    if t4_res_bg:
        b = np.array(t4_res_bg)
        print(f'background |v_res| med={np.median(b):.3f} '
              f'frac>1m/s={np.mean(b>1.0)*100:.1f}% (per-frame mean based)')

    out = dict(
        windows=len(anchors),
        t1={c: dict(n=len(t1[c]),
                    zero_pct=float(np.mean(np.array(t1[c]) == 0) * 100) if t1[c] else None,
                    med=float(np.median(t1[c])) if t1[c] else None)
            for c in CLASSES},
        t2={f'k{k}': dict(rec=t2[k][0], tot=t2[k][1]) for k in (1, 2, 3)},
        t2_union=dict(rec=t2u[0], tot=t2u[1]),
        t2_by_class={c: {f'k{k}': t2c[c][k] for k in (1, 2, 3)} for c in CLASSES},
        t2_by_dist={s: {f'k{k}': t2d[s][k] for k in (1, 2, 3)} for s in ('near', 'far')},
        t3=dict(raw_pct=inter_r / un_r * 100 if un_r else None,
                egocomp_pct=inter_c / un_c * 100 if un_c else None),
        t4_inbox={c: float(np.nanmedian(np.array(t4_res_in[c]) if t4_res_in[c] else [np.nan])) for c in CLASSES},
        t4_bg=float(np.median(t4_res_bg)) if t4_res_bg else None,
    )
    with open(args.out, 'w') as f:
        json.dump(out, f, indent=2)
    print(f'\nsaved -> {args.out}')


if __name__ == '__main__':
    main()
