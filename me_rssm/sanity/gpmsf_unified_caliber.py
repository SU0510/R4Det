#!/usr/bin/env python3
"""Unified record caliber for every arm in one table (AGENTS.md rule 5).

For each run directory and metric it reports exactly the three quantities the
project requires, and never collapses them into one ambiguous "BEST":

  * ``window_mean``  -- fixed-window mean, default ep12..16 (5 epochs, equal
    weight); the actual span and sample count are echoed so an incomplete
    window can never be quoted as if it were complete;
  * ``all_epoch_peak`` -- highest single val point over *every* epoch that has
    a val record, whether or not a checkpoint was kept, reported as
    value + epoch;
  * ``best_saved`` -- highest val point among epochs whose checkpoint exists on
    disk, reported as value + epoch, for checkpoint-availability only.

Rows are read from ``*.log.json`` val records (resumed runs write one file per
segment, so the later segment wins for a repeated epoch) or from
``curve_report.json`` when present and newer.
"""
import argparse
import json
from pathlib import Path

PK = 'pts_bbox/KITTI/'
DEFAULT_METRICS = (
    'Overall_3D_moderate', 'Overall_BEV_moderate', 'Overall_2D_moderate',
    'Car_3D_moderate_strict', 'Car_BEV_moderate_strict', 'Car_2D_moderate_strict',
    'Car_3D_moderate_loose',
    'Truck_3D_moderate_strict', 'Truck_BEV_moderate_strict', 'Truck_2D_moderate_strict',
    'Pedestrian_3D_moderate_loose', 'Pedestrian_3D_moderate_strict',
    'Cyclist_3D_moderate_loose', 'Cyclist_3D_moderate_strict',
)


def val_rows(run_dir):
    """{epoch: row} from log.json val records; later files override earlier ones."""
    rows = {}
    for path in sorted(Path(run_dir).glob('*.log.json')):
        for line in open(path):
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            if row.get('mode') == 'val' and PK + 'Car_3D_moderate_strict' in row:
                rows[int(row['epoch'])] = row
    if not rows:
        raise SystemExit('no val rows in %s' % run_dir)
    return rows


def saved_epochs(run_dir):
    return sorted(int(p.stem.split('_')[-1]) for p in Path(run_dir).glob('epoch_*.pth'))


def summarise(run_dir, metrics, win):
    rows = val_rows(run_dir)
    epochs = sorted(rows)
    win_ep = [e for e in epochs if win[0] <= e <= win[1]]
    saved = saved_epochs(run_dir)
    out = dict(run_dir=str(run_dir), epochs=epochs,
               window=dict(start=win[0], end=win[1], epochs=win_ep,
                           n=len(win_ep), complete=len(win_ep) == (win[1] - win[0] + 1)),
               saved_checkpoint_epochs=saved, metrics={})
    for name in metrics:
        key = PK + name
        have = [e for e in epochs if key in rows[e]]
        if not have:
            continue
        peak_ep = max(have, key=lambda e: rows[e][key])
        saved_have = [e for e in have if e in saved]
        best_ep = max(saved_have, key=lambda e: rows[e][key]) if saved_have else None
        out['metrics'][name] = dict(
            window_mean=(sum(rows[e][key] for e in win_ep) / len(win_ep)) if win_ep else None,
            all_epoch_peak=dict(value=rows[peak_ep][key], epoch=peak_ep),
            best_saved=(dict(value=rows[best_ep][key], epoch=best_ep)
                        if best_ep is not None else None))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--run', action='append', required=True, help='label=dir')
    ap.add_argument('--window', nargs=2, type=int, default=[12, 16])
    ap.add_argument('--metrics', nargs='+', default=list(DEFAULT_METRICS))
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    table = {}
    for spec in args.run:
        label, _, path = spec.partition('=')
        table[label] = summarise(path, args.metrics, args.window)
        w = table[label]['window']
        print('\n== %s ==  epochs=%s  saved=%s  window ep%d-%d (n=%d, complete=%s)'
              % (label, table[label]['epochs'], table[label]['saved_checkpoint_epochs'],
                 w['start'], w['end'], w['n'], w['complete']))
        print('| metric | window mean | all-epoch peak (value@epoch) | '
              'best saved (value@epoch, checkpoint availability only) |')
        print('|---|---:|---|---|')
        for name, m in table[label]['metrics'].items():
            bs = m['best_saved']
            bs_txt = '%.4f@ep%d' % (bs['value'], bs['epoch']) if bs else 'n/a'
            wm = m['window_mean']
            print('| %s | %s | %.4f@ep%d | %s |'
                  % (name, ('%.4f' % wm) if wm is not None else 'n/a',
                     m['all_epoch_peak']['value'], m['all_epoch_peak']['epoch'], bs_txt))
    if args.out:
        with open(args.out, 'w') as handle:
            json.dump(dict(window=args.window, runs=table), handle, indent=2,
                      sort_keys=True)
        print('\n[json] %s' % args.out)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
