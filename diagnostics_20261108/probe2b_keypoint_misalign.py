#!/usr/bin/env python
"""Probe 2b (offline, CPU-only): keypoint misalignment quantification.

For every dumped val frame (raw npz chunks from probe2), compares per class:
  (i)  anchor constant-mode keypoint BEV coords:
         anchor_centre + kp_offsets_m[mode]        (what SGCB samples around
         today; kp_offsets_m is the constant per-(size,rot) pattern)
  (ii) decoded-footprint keypoint BEV coords:
         decoded_centre + R(decoded_yaw) @ (local_units * (w/2, l/2))
         computed from the decoded (parent + SGCB-refined path) box w,l,yaw.
BEV distance |i - ii| per keypoint; aggregated per class over all dumped
frames x anchors x 9 keypoints: mean / median / P90, fraction > 0.5 m, and a
per-keypoint-type split (centre / 4 corners / 4 edge midpoints).

This is the direct evidence base for the decoded-footprint upgrade arm (A).
"""
import argparse
import glob
import json
import os
import re

import numpy as np

CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
# centre, 4 corners (+-1,+-1), 4 edge mids (+-1,0),(0,+-1) in half-extent units
KEY_TYPES = (['centre'] + ['corner'] * 4 + ['mid'] * 4)


class Reservoir:
    def __init__(self, cap=300_000):
        self.cap = cap
        self.data = np.empty(cap, dtype=np.float64)
        self.n_seen = 0
        self.n_stored = 0
        self.sum = 0.0
        self.rng = np.random.default_rng(20261110)

    def add(self, v):
        v = np.asarray(v, dtype=np.float64).ravel()
        if v.size == 0:
            return
        self.sum += float(v.sum())
        t_start = self.n_seen
        self.n_seen += v.size
        room = self.cap - self.n_stored
        if room > 0:
            take = min(room, v.size)
            self.data[self.n_stored:self.n_stored + take] = v[:take]
            self.n_stored += take
            v = v[take:]
            t_start = self.n_seen - v.size
        if v.size == 0:
            return
        j = self.rng.integers(0, t_start + v.size, size=v.size)
        mask = j < self.cap
        self.data[j[mask]] = v[mask]

    def stats(self):
        if self.n_stored == 0:
            return None
        d = self.data[:self.n_stored]
        return dict(mean=self.sum / max(self.n_seen, 1),
                    median=float(np.median(d)),
                    p90=float(np.percentile(d, 90)),
                    p99=float(np.percentile(d, 99)),
                    n=int(self.n_seen))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--diag-dir', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    meta = np.load(os.path.join(args.diag_dir, 'raw_meta.npz'),
                   allow_pickle=True)
    anchors = meta['anchors_f32']                 # (N, 7)
    kp_off = meta['kp_offsets_m']                 # (M=8, 9, 2) metres
    N = anchors.shape[0]

    files = sorted(glob.glob(
        os.path.join(args.diag_dir, 'raw_frames_*.npz')))
    assert files, 'no raw_frames_*.npz found'

    LOCAL = np.array([[0, 0], [1, 1], [1, -1], [-1, 1], [-1, -1],
                      [1, 0], [-1, 0], [0, 1], [0, -1]], dtype=np.float32)

    n_classes = len(CLASS_NAMES)
    cnt = np.zeros(n_classes, dtype=np.int64)
    frac05_cnt = np.zeros(n_classes, dtype=np.int64)
    res_all = [Reservoir() for _ in range(n_classes)]
    res_by_type = {c: {t: Reservoir(150_000) for t in
                       ('centre', 'corner', 'mid')} for c in range(n_classes)}
    n_frames = 0

    for fn in files:
        z = np.load(fn, allow_pickle=True)
        fids = sorted({int(m.group(1)) for k in z.files
                       for m in [re.match(r'f(\d{5})_', k)] if m})
        for fid in fids:
            p = f'f{fid:05d}_'
            decoff = z[p + 'decoff_f16'].astype(np.float32)   # (N, 7)
            mode = z[p + 'mode_u8'].astype(np.int64)          # (N,)
            dec = anchors + decoff                            # decoded boxes

            # anchor constant-mode keypoints (i)
            akpt = anchors[:, None, :2] + kp_off[mode]        # (N, 9, 2)

            # decoded-footprint keypoints (ii)
            cx, cy, w, l, yaw = (dec[:, 0], dec[:, 1], dec[:, 3],
                                 dec[:, 4], dec[:, 6])
            lx = LOCAL[:, 0][None, :] * (0.5 * w)[:, None]    # (N, 9)
            ly = LOCAL[:, 1][None, :] * (0.5 * l)[:, None]
            co, si = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
            wx = lx * co - ly * si
            wy = lx * si + ly * co
            dkpt = np.stack([cx[:, None] + wx, cy[:, None] + wy], -1)

            dist = np.linalg.norm(akpt - dkpt, axis=-1)       # (N, 9)
            cls_of_anchor = mode // 2                          # (N,) class id
            for c in range(n_classes):
                m = cls_of_anchor == c
                dc = dist[m]
                cnt[c] += dc.size
                frac05_cnt[c] += int((dc > 0.5).sum())
                res_all[c].add(dc)
                for ki, t in enumerate(KEY_TYPES):
                    res_by_type[c][t].add(dc[:, ki])
            n_frames += 1

    report = dict(frames=n_frames, files=files, classes={})
    for c, name in enumerate(CLASS_NAMES):
        st = res_all[c].stats()
        report['classes'][name] = dict(
            n_keypoints=int(cnt[c]),
            mean=st['mean'], median=st['median'], p90=st['p90'],
            p99=st['p99'],
            frac_gt_0p5m=frac05_cnt[c] / max(cnt[c], 1),
            by_type={t: res_by_type[c][t].stats()
                     for t in ('centre', 'corner', 'mid')},
        )
    with open(args.out, 'w') as fp:
        json.dump(report, fp, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
