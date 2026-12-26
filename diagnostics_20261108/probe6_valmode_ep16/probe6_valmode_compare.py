"""probe6 experiment A: single-GPU standalone eval vs three-GPU DDP trainer val.

Parses ONE harness log (the {'pts_bbox/...'} dict printed by tools/test_vod.py)
and ONE trainer launch.log 'Epoch(val) [N][...]' line, prints the full
per-key table (trainer - standalone) and dumps JSON.
Deltas are trainer_val - standalone_eval (positive = DDP val reads higher).

Usage:
  python probe6_valmode_compare.py <harness.log> <trainer launch.log> \
      --epoch 16 --out table.json
"""
import argparse
import ast
import json
import re

CLASSES = ['Car', 'Cyclist', 'Truck', 'Pedestrian']
LEVELS = ['easy', 'moderate', 'hard']


def parse_eval_dict(path):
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


def delta(a, b):
    return None if (a is None or b is None) else a - b


def fmt(v):
    return '  n/a ' if v is None else f'{v:7.4f}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('harness_log')
    ap.add_argument('trainer_log')
    ap.add_argument('--epoch', type=int, default=16)
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    sa = parse_eval_dict(a.harness_log)
    tr = parse_trainer_val(a.trainer_log, a.epoch)

    keys = sorted(set(tr) & set(sa))
    res = {
        'n_keys_compared': len(keys),
        'trainer_only': sorted(set(tr) - set(sa)),
        'standalone_only': sorted(set(sa) - set(tr)),
        'deltas_trainer_minus_standalone': {k: delta(tr[k], sa[k]) for k in keys},
        'trainer_val': tr,
        'standalone_eval': sa,
    }
    if a.out:
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1, sort_keys=True)

    print('| metric | trainer-DDP val | standalone 1GPU | trainer-standalone |')
    print('|---|---|---|---|')

    def row(name, key):
        t, s = tr.get(key), sa.get(key)
        d = delta(t, s)
        print(f'| {name} | {fmt(t)} | {fmt(s)} | '
              f'{("%+7.4f" % d) if d is not None else "  n/a "} |')

    print('\n### headline (moderate)')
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


if __name__ == '__main__':
    main()
