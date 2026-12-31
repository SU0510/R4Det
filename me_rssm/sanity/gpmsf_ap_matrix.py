#!/usr/bin/env python3
"""Fine-grained AP-matrix readout for the GP-MSF / BPTT comparison.

Reads only existing ``curve_report.json`` (window means) of already-recorded
runs -- no training, no val, no GPU -- and prints the window-mean matrix the
per-class Overall table hides:

  * every class x {2D, BEV, 3D} x {loose=IoU0.25, strict=IoU0.5} at moderate,
  * the easy/moderate/hard breakdown of the 3D numbers,
  * the modality ladder (2D -> BEV -> 3D) that locates the lost AP in the
    depth/height/orientation axis,
  * delta vs the same-seed baseline and vs the 3-seed baseline mean.

Usage:
  python me_rssm/sanity/gpmsf_ap_matrix.py \
    --run bptt0=<dir> --run armA=<dir> \
    --run base_s0=<dir> --run base_s1=<dir> --run base_s2=<dir> \
    --window 12 16 --same-seed base_s0 --baseline-seeds base_s0 base_s1 base_s2
"""

import argparse
import json
import sys
from pathlib import Path

PK = 'pts_bbox/KITTI/'
CLASSES = ('Car', 'Truck', 'Pedestrian', 'Cyclist')
LEVELS = (('2D', '2D'), ('BEV', 'BEV'), ('3D', '3D'))
DIFFS = ('easy', 'moderate', 'hard')
MODES = (('loose', 'loose'), ('strict', 'strict'))


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', action='append', default=[],
                   help='label=<work_dir>')
    p.add_argument('--window', nargs=2, type=int, default=[12, 16])
    p.add_argument('--same-seed', default=None)
    p.add_argument('--baseline-seeds', nargs='+', default=[])
    p.add_argument('--out', default=None)
    return p.parse_args()


def load_window(run_dir, window):
    """Window mean per AP key, preferring curve_report.json."""
    run_dir = Path(run_dir)
    report = run_dir / 'curve_report.json'
    if report.exists():
        data = json.load(open(report))
        win = data.get('window')
        if win and win.get('mean') and win.get('start') == window[0] \
                and win.get('end') == window[1]:
            return win['mean'], dict(source=str(report), epochs=win.get('epochs'))
        curve = data.get('full_epoch_curve')
        if curve:
            rows = [r for r in curve
                    if isinstance(r.get('epoch'), int) and
                    window[0] <= r['epoch'] <= window[1] and
                    PK + 'Car_3D_moderate_strict' in r]
            if rows:
                keys = [k for k in rows[0] if k.startswith(PK)]
                mean = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
                return mean, dict(source=str(report), epochs=sorted(r['epoch'] for r in rows))
    # fallback: raw log.json val rows
    rows = []
    for path in sorted(run_dir.glob('*.log.json')):
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            if row.get('mode') == 'val' and PK + 'Car_3D_moderate_strict' in row:
                rows.append(row)
    rows = [r for r in rows if window[0] <= r['epoch'] <= window[1]]
    if not rows:
        raise SystemExit('no window rows for %s' % run_dir)
    keys = [k for k in rows[0] if k.startswith(PK)]
    mean = {k: sum(r[k] for r in rows) / len(rows) for k in keys}
    return mean, dict(source=str(run_dir), epochs=sorted(r['epoch'] for r in rows))


def key(cls, level, diff, mode):
    return '%s%s_%s_%s_%s' % (PK, cls, level, diff, mode)


def main():
    args = parse_args()
    runs, metas = {}, {}
    for spec in args.run:
        label, _, path = spec.partition('=')
        runs[label], metas[label] = load_window(path, args.window)
    if not runs:
        raise SystemExit('no runs given')
    labels = list(runs)
    same = args.same_seed
    group = [l for l in args.baseline_seeds if l in runs]
    group_mean = None
    if group:
        group_mean = {k: sum(runs[l][k] for l in group) / len(group)
                      for k in runs[group[0]] if k in runs[group[0]]}

    out = {'window': args.window, 'runs': {l: metas[l] for l in labels},
           'tables': {}}
    primary = labels[0]

    def emit(title, rows):
        print('\n== %s ==' % title)
        header = '| metric | ' + ' | '.join(labels) + ' |'
        if same and same in labels:
            header += ' d(%s-%s) |' % (primary, same)
        if group_mean:
            header += ' d(vs seedmean) |'
        print(header)
        print('|---|' + '---:|' * (len(labels) + (1 if same and same in labels else 0)
                                   + (1 if group_mean else 0)))
        for name, k in rows:
            vals = [runs[l].get(k) for l in labels]
            cells = ['%.2f' % v if v is not None else 'n/a' for v in vals]
            d1 = d2 = None
            if same and same in labels and k in runs[same] and vals[0] is not None:
                d1 = vals[0] - runs[same][k]
                cells.append('%+.2f' % d1)
            elif same and same in labels:
                cells.append('n/a')
            if group_mean:
                d2 = vals[0] - group_mean[k] if k in group_mean and vals[0] is not None else None
                cells.append('n/a' if d2 is None else '%+.2f' % d2)
            print('| %s | ' % name + ' | '.join(cells) + ' |')
            out['tables'].setdefault(title, []).append(
                dict(metric=name, key=k, values=dict(zip(labels, vals)),
                     delta_vs_same_seed=d1, delta_vs_seedmean=d2))

    # Table 1: per class, moderate, level x mode
    rows = []
    for cls in CLASSES:
        for level, _ in LEVELS:
            for mode, _ in MODES:
                rows.append(('%s_%s_mod_%s' % (cls, level, mode),
                             key(cls, level, 'moderate', mode)))
        rows.append(('--', key(cls, '3D', 'moderate', 'strict')))
    emit('T1 per-class x {2D,BEV,3D} x {loose,strict}, moderate', rows)

    # Table 2: 3D difficulty breakdown
    rows = []
    for cls in CLASSES:
        for mode, _ in MODES:
            for diff in DIFFS:
                rows.append(('%s_3D_%s_%s' % (cls, diff[:3], mode),
                             key(cls, '3D', diff, mode)))
        rows.append(('--', key(cls, '3D', 'moderate', 'strict')))
    emit('T2 3D x {easy,moderate,hard} x {loose,strict}', rows)

    # Table 3: modality ladder (gaps are the diagnosis, values are context)
    print('\n== T3 modality ladder (same-diff gaps; larger gap = more loss in that axis) ==')
    print('| quantity | ' + ' | '.join(labels) + ' |')
    print('|---|' + '---:|' * len(labels))
    ladder_rows = []
    for diff in DIFFS:
        for mode, _ in MODES:
            rows3 = []
            for cls in CLASSES:
                two = runs[labels[0]].get(key(cls, '2D', diff, mode))
                bev = runs[labels[0]].get(key(cls, 'BEV', diff, mode))
                three = runs[labels[0]].get(key(cls, '3D', diff, mode))
                if None in (two, bev, three):
                    continue
                for l in labels:
                    rows3.append((cls, diff, mode, l,
                                  runs[l][key(cls, '2D', diff, mode)],
                                  runs[l][key(cls, 'BEV', diff, mode)],
                                  runs[l][key(cls, '3D', diff, mode)]))
                    ladder_rows.append(rows3[-1])
    for cls in CLASSES:
        for diff in ('moderate',):
            for mode, _ in MODES:
                print('| %s %s %s: 2D / BEV / 3D | ' % (cls, diff, mode) +
                      ' | '.join('%.1f / %.1f / %.1f' % (
                          runs[l][key(cls, '2D', diff, mode)],
                          runs[l][key(cls, 'BEV', diff, mode)],
                          runs[l][key(cls, '3D', diff, mode)]) for l in labels) + ' |')
                print('| %s %s %s: (BEV-3D) gap | ' % (cls, diff, mode) +
                      ' | '.join('%.1f' % (
                          runs[l][key(cls, 'BEV', diff, mode)] -
                          runs[l][key(cls, '3D', diff, mode)]) for l in labels) + ' |')
    out['tables']['T3_modality_ladder'] = [
        dict(cls=c, diff=d, mode=m, label=l, ap_2d=a, ap_bev=b, ap_3d=t)
        for (c, d, m, l, a, b, t) in ladder_rows]

    # Table 4: overall
    rows = [('Overall_3D_moderate', PK + 'Overall_3D_moderate'),
            ('Overall_BEV_moderate', PK + 'Overall_BEV_moderate'),
            ('Overall_2D_moderate', PK + 'Overall_2D_moderate'),
            ('Overall_3D_easy', PK + 'Overall_3D_easy'),
            ('Overall_3D_hard', PK + 'Overall_3D_hard')]
    emit('T4 overall', rows)

    if args.out:
        with open(args.out, 'w') as handle:
            json.dump(out, handle, indent=2, sort_keys=True)
        print('\n[json] %s' % args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
