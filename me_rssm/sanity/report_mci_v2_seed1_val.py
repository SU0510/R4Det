#!/usr/bin/env python3
"""Report each new MCI-v2 seed1 val (runtime/anomaly-off resume) vs MCI-v2 seed0.

Loop mode appends one block per new epoch to a report log. --once prints the
current table. Read-only.
"""
import glob
import json
import os
import sys
import time

S1 = '/data/lurui/work_dirs/fgfull_N4_no2d_igdr_mci_v2_2x4_24e_seed1'
S0 = '/data/lurui/work_dirs/fgfull_N4_no2d_igdr_mci_v2_2x4_24e_seed0'
K = 'pts_bbox/KITTI/Overall_3D_moderate'
METRICS = [
    ('3D_mod', 'pts_bbox/KITTI/Overall_3D_moderate'),
    ('3D_easy', 'pts_bbox/KITTI/Overall_3D_easy'),
    ('3D_hard', 'pts_bbox/KITTI/Overall_3D_hard'),
    ('BEV_mod', 'pts_bbox/KITTI/Overall_BEV_moderate'),
    ('2D_mod', 'pts_bbox/KITTI/Overall_2D_moderate'),
]
CLASSES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']


def rows(wd):
    out = {}
    for p in sorted(glob.glob(os.path.join(wd, '*.log.json')), key=os.path.getmtime):
        for line in open(p):
            line = line.strip()
            if not line:
                continue
            try:
                r = json.loads(line)
            except ValueError:
                continue
            if r.get('mode') == 'val' and r.get('epoch') is not None:
                out[int(r['epoch'])] = r
    return dict(sorted(out.items()))


def block(e, r1, r0):
    v1 = r1[e].get(K)
    v0 = r0.get(e, {}).get(K)
    ts = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())
    d = f'{v1 - v0:+.4f}' if (v1 is not None and v0 is not None) else 'n/a'
    lines = [f'{ts} ep{e}: seed1={v1:.4f} seed0={v0:.4f} delta={d}' if v0 is not None
             else f'{ts} ep{e}: seed1={v1:.4f} seed0=n/a']
    for name, key in METRICS:
        a = r1[e].get(key)
        b = r0.get(e, {}).get(key)
        lines.append(f'  {name:8} s1={a:.4f} s0={b:.4f} d={a - b:+.4f}'
                     if (a is not None and b is not None) else f'  {name:8} s1={a}')
    for c in CLASSES:
        key = f'pts_bbox/KITTI/{c}_3D_moderate_strict'
        a = r1[e].get(key)
        b = r0.get(e, {}).get(key)
        lines.append(f'  {c:10} s1={a:.4f} s0={b:.4f} d={a - b:+.4f}'
                     if (a is not None and b is not None) else f'  {c:10} s1={a}')
    return '\n'.join(lines)


def table(r1, r0):
    out = [f"{'ep':>2} {'seed1':>8} {'seed0':>8} {'delta':>8}"]
    for e in sorted(r1):
        v1 = r1[e].get(K)
        v0 = r0.get(e, {}).get(K)
        out.append(f"{e:>2} {v1:>8.4f} {('%.4f' % v0) if v0 is not None else '--':>8} "
                   f"{('%+.4f' % (v1 - v0)) if v0 is not None else '':>8}")
    return '\n'.join(out)


def main():
    out_path = sys.argv[1] if len(sys.argv) > 1 else None
    if '--once' in sys.argv:
        r1, r0 = rows(S1), rows(S0)
        print(table(r1, r0))
        return
    seen = -1
    if out_path and os.path.exists(out_path):
        # resume from current max so we don't duplicate
        try:
            seen = max(rows(S1))
        except ValueError:
            seen = -1
    last_lines = None
    while True:
        r1, r0 = rows(S1), rows(S0)
        if r1:
            e = max(r1)
            if e != seen:
                text = block(e, r1, r0)
                if out_path:
                    with open(out_path, 'a') as fh:
                        fh.write(text + '\n\n')
                print(text, flush=True)
                seen = e
        time.sleep(60)


if __name__ == '__main__':
    main()
