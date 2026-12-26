#!/usr/bin/env python
"""Probe 2d (offline, CPU): gate vs foreground proximity + applied |gate*delta|.

Resolves the gate paradox from probe-2 raw arrays alone (no GPU): buckets
anchors by BEV distance from the anchor centre to the nearest same-class GT
centre, and reports gate stats and the actually-applied correction
|gate*delta| per bucket. Also reports |gate*delta| on assigner positives.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
BUCKETS = [(0.0, 1.0), (1.0, 2.0), (2.0, 4.0), (4.0, 1e9)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--diag-dir', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-frames', type=int, default=240)
    args = ap.parse_args()

    meta = np.load(os.path.join(args.diag_dir, 'raw_meta.npz'),
                   allow_pickle=True)
    anchors = meta['anchors_f32']
    files = sorted(glob.glob(
        os.path.join(args.diag_dir, 'raw_frames_*.npz')))

    nc = len(CLASS_NAMES)
    acc = {c: {f'{lo}-{hi}': dict(gsum=0.0, n=0, hi01=0, hi03=0,
                                  corr_sum=0.0)
               for lo, hi in BUCKETS} for c in range(nc)}
    pos = {c: dict(gsum=0.0, n=0, corr_sum=0.0, corrT_sum=0.0)
           for c in range(nc)}

    n_frames = 0
    for fn in files:
        if n_frames >= args.max_frames:
            break
        z = np.load(fn, allow_pickle=True)
        fids = sorted({int(m.group(1)) for k in z.files
                       for m in [re.match(r'f(\d{5})_', k)] if m})
        for fid in fids:
            if n_frames >= args.max_frames:
                break
            p = f'f{fid:05d}_'
            gate = z[p + 'gate_f16'].astype(np.float32)
            delta = z[p + 'delta_f16'].astype(np.float32)
            mode = z[p + 'mode_u8'].astype(np.int64)
            gt = z[p + 'gt7_f32']
            glab = z[p + 'gt_lab_u8']
            pos_a = z[p + 'pos_a_i32'].astype(np.int64)
            pos_cls = z[p + 'pos_cls_u8'].astype(np.int64)
            cls_of_anchor = mode // 2
            corr = gate[:, None] * delta              # applied correction
            corrT = np.linalg.norm(corr[:, :3], axis=1)
            for c in range(nc):
                gtc = gt[glab == c, :2] if len(gt) else np.zeros((0, 2))
                sel = np.nonzero(cls_of_anchor == c)[0]
                if sel.size == 0:
                    continue
                ac = anchors[sel][:, :2]
                if gtc.shape[0]:
                    d = np.sqrt(
                        ((ac[:, None, :] - gtc[None, :, :]) ** 2).sum(-1)
                    ).min(1)
                else:
                    d = np.full(sel.size, 1e9, dtype=np.float32)
                g = gate[sel]
                ct = corrT[sel]
                for lo, hi in BUCKETS:
                    m = (d >= lo) & (d < hi)
                    if not m.any():
                        continue
                    b = acc[c][f'{lo}-{hi}']
                    b['gsum'] += float(g[m].sum())
                    b['n'] += int(m.sum())
                    b['hi01'] += int((g[m] > 0.1).sum())
                    b['hi03'] += int((g[m] > 0.3).sum())
                    b['corr_sum'] += float(ct[m].sum())
                # positives
                pm = pos_cls == c
                if pm.any():
                    pa = pos_a[pm]
                    pos[c]['gsum'] += float(gate[pa].sum())
                    pos[c]['n'] += int(pa.size)
                    pos[c]['corr_sum'] += float(corrT[pa].sum())
                    pos[c]['corrT_sum'] += float(np.linalg.norm(
                        corr[pa, :3], axis=1).sum())
            n_frames += 1

    report = dict(frames=n_frames, classes={})
    for c, name in enumerate(CLASS_NAMES):
        entry = {}
        for lo, hi in BUCKETS:
            b = acc[c][f'{lo}-{hi}']
            if b['n']:
                entry[f'dist_{lo:g}-{hi:g}m'] = dict(
                    n=b['n'],
                    gate_mean=b['gsum'] / b['n'],
                    frac_gt01=b['hi01'] / b['n'],
                    frac_gt03=b['hi03'] / b['n'],
                    applied_abs_corrT_mean=b['corr_sum'] / b['n'],
                )
        if pos[c]['n']:
            entry['positives'] = dict(
                n=pos[c]['n'],
                gate_mean=pos[c]['gsum'] / pos[c]['n'],
                applied_abs_corrT_mean=pos[c]['corr_sum'] / pos[c]['n'],
            )
        report['classes'][name] = entry
    with open(args.out, 'w') as fp:
        json.dump(report, fp, indent=2)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
