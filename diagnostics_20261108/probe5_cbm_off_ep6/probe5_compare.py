"""probe5: build the paired cbm-on / cbm-off table from the two eval logs.

Reads only text logs; prints and dumps a JSON with the on/off/Delta columns.
Deltas are defined as cbm_on - cbm_off (positive = CBM helps).

Usage:
  python probe5_compare.py <on.log> <off.log> [--trainer-log <launch.log>]
"""
import argparse
import ast
import json
import os
import re

CLASSES = ['Car', 'Cyclist', 'Truck', 'Pedestrian']
LEVELS = ['easy', 'moderate', 'hard']


def parse_eval_dict(path):
    """Last '{'pts_bbox/...' dict printed by test_vod.py = dataset.evaluate()."""
    best = None
    with open(path, 'r', errors='replace') as f:
        for line in f:
            line = line.strip()
            if line.startswith("{'pts_bbox/"):
                try:
                    best = ast.literal_eval(line)
                except (ValueError, SyntaxError):
                    continue
    if best is None:
        raise SystemExit(f'no result dict found in {path}')
    return best


def parse_trainer_val(path, epoch):
    """The 'Epoch(val) [N][...]' line of the training log -> metric dict."""
    pat = re.compile(r'Epoch\(val\) \[' + str(epoch) + r'\]\[\d+\]\t(.*)$')
    with open(path, 'r', errors='replace') as f:
        for line in f:
            m = pat.search(line.strip())
            if not m:
                continue
            out = {}
            for part in m.group(1).split(', '):
                k, _, v = part.rpartition(': ')
                out[k.strip()] = float(v)
            return out
    raise SystemExit(f'no Epoch(val) [{epoch}] line in {path}')


def get(d, key):
    return d.get(key)


def fmt(v):
    return '  n/a ' if v is None else f'{v:7.4f}'


def delta(a, b):
    if a is None or b is None:
        return None
    return a - b


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('on_log')
    ap.add_argument('off_log')
    ap.add_argument('--trainer-log', default=None)
    ap.add_argument('--epoch', type=int, default=6)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    on = parse_eval_dict(a.on_log)
    off = parse_eval_dict(a.off_log)
    tr = (parse_trainer_val(a.trainer_log, a.epoch)
          if a.trainer_log else None)

    keys = sorted(set(on) & set(off))
    only_on = sorted(set(on) - set(off))
    res = {
        'n_keys_compared': len(keys),
        'keys_only_in_on': only_on,
        'keys_only_in_off': sorted(set(off) - set(on)),
        'deltas': {k: delta(on[k], off[k]) for k in keys},
        'arm_on': on, 'arm_off': off,
        'trainer_val': tr,
        'trainer_minus_harness_on': (
            {k: delta(tr[k], on.get(k)) for k in tr if k in on} if tr else None),
    }
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1, sort_keys=True)

    hdr = ('| metric | cbm-on | cbm-off | on-off |'
           + (' trainer-val | harp-trainer |' if tr else ''))
    print(hdr)
    print('|---|---|---|---|' + ('---|---|' if tr else ''))

    def row(name, key):
        o, f_ = on.get(key), off.get(key)
        line = (f'| {name} | {fmt(o)} | {fmt(f_)} | '
                f'{("%+7.4f" % delta(o, f_)) if delta(o, f_) is not None else "  n/a "} |')
        if tr:
            t = tr.get(key)
            line += (f' {fmt(t)} | '
                     f'{("%+7.4f" % delta(t, o)) if delta(t, o) is not None else "  n/a "} |')
        print(line)

    print('\n### headline (3D strict / loose, moderate)')
    row('Overall 3D moderate', 'pts_bbox/KITTI/Overall_3D_moderate')
    row('Overall BEV moderate', 'pts_bbox/KITTI/Overall_BEV_moderate')
    row('Overall 2D moderate', 'pts_bbox/KITTI/Overall_2D_moderate')
    row('Overall 3D easy', 'pts_bbox/KITTI/Overall_3D_easy')
    row('Overall 3D hard', 'pts_bbox/KITTI/Overall_3D_hard')

    for lvl in LEVELS:
        print(f'\n### per class, {lvl}')
        for cls in CLASSES:
            row(f'{cls} 3D {lvl} strict',
                f'pts_bbox/KITTI/{cls}_3D_{lvl}_strict')
            row(f'{cls} 3D {lvl} loose',
                f'pts_bbox/KITTI/{cls}_3D_{lvl}_loose')
            row(f'{cls} BEV {lvl} strict',
                f'pts_bbox/KITTI/{cls}_BEV_{lvl}_strict')

    print('\n### 2D image-plane guardrail (img_bbox, unaffected by head)')
    for lvl in ['moderate']:
        for cls in CLASSES:
            row(f'{cls} img 2D {lvl} strict',
                f'img_bbox/KITTI/{cls}_2D_{lvl}_strict')


if __name__ == '__main__':
    main()
