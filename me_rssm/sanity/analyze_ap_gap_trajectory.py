#!/usr/bin/env python3
"""Per-epoch AP trajectory + geometric-gap decomposition (CPU only, no inference).

Answers two questions that the window/peak table cannot:

  1. **Where inside the metric did the gain land?**  by splitting every epoch's
     strict AP into ``BEV`` (footprint-only match) and ``3D`` (footprint +
     height/size/yaw) and tracking the difference ``bev_minus_3d`` -- the
     "3D strict tax" that a height/size/depth fix would have to pay down;
  2. **When did it land / is it a stable effect?**  by pairing every GP-MSF arm
     with every same-recipe baseline run at the *same* epoch and reporting the
     per-seed deltas, not just the difference of two window means.

Repo fact this tool relies on (``mmdet3d/core/evaluation/kitti_utils/eval.py``
lines 843-849): the KITTI evaluator in this tree is patched so that

    *_strict  == IoU 0.5 for all four classes   (official 0.7/0.5/0.5/0.7 is commented out)
    *_loose   == IoU 0.25 for all four classes
    Overall_* == mean(Car_strict, Truck_strict, Pedestrian_loose, Cyclist_loose)

so one Car point is worth exactly 0.25 Overall points, and "strict" here is NOT
the KITTI-official Car 0.7 -- a label/height fix that only matters above 0.5
cannot show up in these curves.

Read-only: parses ``*.log.json`` val records already on disk.
"""
import argparse
import json
import sys
from pathlib import Path
from statistics import mean

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpmsf_unified_caliber import val_rows, PK  # noqa: E402

# class -> the metric suffixes that make up its contribution to Overall_*
MEMBER = {
    'Car': '_strict',
    'Truck': '_strict',
    'Pedestrian': '_loose',
    'Cyclist': '_loose',
}
GAP_CLASSES = ('Car', 'Truck', 'Pedestrian', 'Cyclist')


def series(run_dir, metric):
    rows = val_rows(run_dir)
    key = PK + metric
    return {e: rows[e][key] for e in sorted(rows) if key in rows[e]}


def pearson(xs, ys):
    if len(xs) < 3:
        return None
    mx, my = mean(xs), mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    dx = sum((x - mx) ** 2 for x in xs) ** 0.5
    dy = sum((y - my) ** 2 for y in ys) ** 0.5
    return None if dx == 0 or dy == 0 else num / (dx * dy)


def block(run_dir, win):
    out = dict(run='%s' % run_dir, epochs=[], metrics={}, derived={})
    for cls in GAP_CLASSES:
        # the exact metric that carries this class' 25% share of Overall_*
        for view in ('BEV', '3D'):
            m = '%s_%s_moderate%s' % (cls, view, MEMBER[cls])
            out['metrics'][m] = series(run_dir, m)
        mb = out['metrics']['%s_BEV_moderate%s' % (cls, MEMBER[cls])]
        m3 = out['metrics']['%s_3D_moderate%s' % (cls, MEMBER[cls])]
        tax = {e: mb[e] - m3[e] for e in mb if e in m3}
        out['derived']['%s_member_3d_tax' % cls] = tax
        out['derived']['%s_member_3d_tax_win_mean' % cls] = (
            mean([tax[e] for e in win if e in tax]) if any(e in tax for e in win) else None)
        for view in ('BEV', '3D'):
            m = '%s_%s_moderate_strict' % (cls, view)
            out['metrics'][m] = series(run_dir, m)
        bevs = out['metrics']['%s_BEV_moderate_strict' % cls]
        d3s = out['metrics']['%s_3D_moderate_strict' % cls]
        gap = {e: bevs[e] - d3s[e] for e in bevs if e in d3s}
        out['derived']['%s_bev_minus_3d_strict' % cls] = gap
        out['derived']['%s_bev_minus_3d_strict_win_mean' % cls] = (
            mean([gap[e] for e in win if e in gap]) if any(e in gap for e in win) else None)
    for m in ('Overall_3D_moderate', 'Overall_BEV_moderate', 'Overall_2D_moderate',
              'Car_3D_moderate_loose', 'Car_2D_moderate_strict'):
        out['metrics'][m] = series(run_dir, m)
    o3 = out['metrics']['Overall_3D_moderate']
    ob = out['metrics']['Overall_BEV_moderate']
    og = {e: ob[e] - o3[e] for e in o3 if e in ob}
    out['derived']['Overall_bev_minus_3d_moderate'] = og
    out['derived']['Overall_bev_minus_3d_moderate_win_mean'] = (
        mean([og[e] for e in win if e in og]) if any(e in og for e in win) else None)
    out['epochs'] = sorted(o3)
    # how independent is the strict-3D signal from the BEV signal inside one run?
    out['derived']['car_within_run_r_bev_vs_3d'] = pearson(
        list(out['metrics']['Car_BEV_moderate_strict'].values()),
        list(out['metrics']['Car_3D_moderate_strict'].values()))
    out['derived']['car_within_run_r_bev_vs_gap'] = pearson(
        list(out['metrics']['Car_BEV_moderate_strict'].values()),
        [out['derived']['Car_bev_minus_3d_strict'][e] for e in out['epochs']
         if e in out['derived']['Car_bev_minus_3d_strict']])
    return out


def paired(arm, bases, metric):
    """Per-epoch arm-vs-each-baseline deltas on epochs common to all runs."""
    a = series(arm, metric)
    bs = [series(b, metric) for b in bases]
    common = sorted(set(a) & set.intersection(*[set(s) for s in bs])) if bs else []
    rows = []
    for e in common:
        deltas = [a[e] - s[e] for s in bs]
        rows.append(dict(epoch=e, arm=a[e], bases=[s[e] for s in bs],
                         base_mean=mean([s[e] for s in bs]),
                         delta_vs_base_mean=a[e] - mean([s[e] for s in bs]),
                         deltas=deltas, delta_min=min(deltas), delta_max=max(deltas),
                         wins=sum(d > 0 for d in deltas)))
    return rows


def fmt(v, nd=2):
    return '-' if v is None else ('%.*f' % (nd, v))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--arm', action='append', required=True, help='label=dir')
    ap.add_argument('--base', action='append', required=True, help='label=dir')
    ap.add_argument('--window', nargs=2, type=int, default=[12, 16])
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    arm_lab, base_lab = {}, {}
    for spec in args.arm:
        lab, d = spec.split('=', 1)
        arm_lab[lab] = d
    for spec in args.base:
        lab, d = spec.split('=', 1)
        base_lab[lab] = d

    win = list(range(args.window[0], args.window[1] + 1))
    report = dict(window=dict(start=args.window[0], end=args.window[1], epochs=win),
                  arms={}, bases={}, paired={},
                  evaluator_note=('strict=IoU0.5 / loose=IoU0.25 for all classes; '
                                  'Overall=mean(Car_st,Truck_st,Ped_loose,Cyc_loose)'))

    for lab, d in base_lab.items():
        report['bases'][lab] = block(d, win)
    for lab, d in arm_lab.items():
        report['arms'][lab] = block(d, win)

    base_dirs = list(base_lab.values())
    for lab, d in arm_lab.items():
        report['paired'][lab] = {}
        for m in ('Overall_3D_moderate', 'Car_3D_moderate_strict',
                  'Car_BEV_moderate_strict', 'Truck_3D_moderate_strict',
                  'Pedestrian_3D_moderate_loose', 'Cyclist_3D_moderate_loose'):
            report['paired'][lab][m] = paired(d, base_dirs, m)

    # ---------------- console markdown ----------------
    print('\n## window %d-%d (equal weight)' % (args.window[0], args.window[1]))
    print('\n| run | Car BEV st | Car 3D st | Car gap | Overall 3D | Overall gap | '
          'Truck 3D st | Ped 3D lo | Cyc 3D lo |')
    print('|---|---:|---:|---:|---:|---:|---:|---:|---:|')
    for tag, book in (('base', report['bases']), ('arm', report['arms'])):
        for lab, b in book.items():
            wm = lambda m: mean([b['metrics'][m][e] for e in win if e in b['metrics'][m]]) \
                if any(e in b['metrics'][m] for e in win) else None
            print('| %s %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
                tag, lab, fmt(wm('Car_BEV_moderate_strict')), fmt(wm('Car_3D_moderate_strict')),
                fmt(b['derived']['Car_bev_minus_3d_strict_win_mean']),
                fmt(wm('Overall_3D_moderate')),
                fmt(b['derived']['Overall_bev_minus_3d_moderate_win_mean']),
                fmt(wm('Truck_3D_moderate_strict')),
                fmt(wm('Pedestrian_3D_moderate_loose')),
                fmt(wm('Cyclist_3D_moderate_loose'))))

    print('\n### per-class 3D tax on the metric that actually feeds Overall_* '
          '(BEV - 3D, window %d-%d)' % (args.window[0], args.window[1]))
    print('\n| run | ' + ' | '.join(
        '%s 3D | %s BEV | %s tax' % (c, c, c) for c in GAP_CLASSES) + ' |')
    print('|---|' + '---:|' * (3 * len(GAP_CLASSES)))
    for tag, book in (('base', report['bases']), ('arm', report['arms'])):
        for lab, b in book.items():
            cells = []
            for cls in GAP_CLASSES:
                suf = MEMBER[cls]
                wm = lambda m: mean([b['metrics'][m][e] for e in win if e in b['metrics'][m]]) \
                    if any(e in b['metrics'][m] for e in win) else None
                cells += [fmt(wm('%s_3D_moderate%s' % (cls, suf))),
                          fmt(wm('%s_BEV_moderate%s' % (cls, suf))),
                          fmt(b['derived']['%s_member_3d_tax_win_mean' % cls])]
            print('| %s %s | %s |' % (tag, lab, ' | '.join(cells)))

    for lab, per in report['paired'].items():
        rows = per['Car_3D_moderate_strict']
        print('\n### %s - Car_3D_moderate_strict per-epoch vs each baseline' % lab)
        print('\n| ep | arm | base mean | delta | per-seed deltas | wins |')
        print('|---:|---:|---:|---:|---|---:|')
        for r in rows:
            print('| %d | %s | %s | %+.*f | %s | %d/3 |' % (
                r['epoch'], fmt(r['arm']), fmt(r['base_mean']), 2, r['delta_vs_base_mean'],
                ' / '.join('%+.2f' % d for d in r['deltas']), r['wins']))

    print('\n### Car BEV->3D strict tax, per epoch (window %d-%d in bold)' % (win[0], win[-1]))
    print('\n| ep | ' + ' | '.join(list(report['bases']) + list(report['arms'])) + ' |')
    print('|---:|' + '---:|' * (len(report['bases']) + len(report['arms'])))
    allep = sorted(set().union(*[set(b['derived']['Car_bev_minus_3d_strict'])
                                 for b in report['bases'].values()],
                               *[set(b['derived']['Car_bev_minus_3d_strict'])
                                 for b in report['arms'].values()]))
    for e in allep:
        cells = []
        for b in list(report['bases'].values()) + list(report['arms'].values()):
            v = b['derived']['Car_bev_minus_3d_strict'].get(e)
            s = fmt(v)
            cells.append('**%s**' % s if e in win else s)
        print('| %d | %s |' % (e, ' | '.join(cells)))

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=float) + '\n')
    print('\n[json] %s' % out)


if __name__ == '__main__':
    main()
