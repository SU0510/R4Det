#!/usr/bin/env python
"""Status + budget gate readout for the C3 24e run (no verdict, no restart).

The C3 endpoint lives in docs/c3_height_binning_prereg_20261026.md and needs the
ep12-16 / ep12-18 dual caliber, which only exists late in the run.  This script
only answers the two questions an overnight monitor can answer early:

  * is the run alive and moving (epoch/iter/eta/loss finite)?
  * is it inside the prereg budget gate (s/iter <= +25% of 1.0, memory <= 20 GB,
    grad_norm < 50)?

Everything is append-only and deduplicated by val epoch, so the cron can run it
every 10 minutes without growing the ledger.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st
import subprocess
from datetime import datetime, timezone

DEFAULT_RUN = ('/data/lurui/work_dirs/'
               'fgfull_N3_no2d_igdr_bptt0_c3height24e_seed0_20261026')
BASE_S_PER_ITER = 1.0      # A6a measured 0.99-1.03 s/iter on the same 3 cards
MAX_S_PER_ITER = 1.25      # prereg: <= +25%
MAX_MEMORY_MB = 20000      # prereg: <= 20 GB per card
MAX_GRAD = 50.0


def latest_log(run_dir):
    logs = [p for p in glob.glob(os.path.join(run_dir, '*.log'))
            if not p.endswith('.json')]
    return max(logs, key=os.path.getmtime) if logs else None


def load_val_curve(run_dir):
    cands = glob.glob(os.path.join(run_dir, '*.log.json'))
    if not cands:
        return {}, None
    path = max(cands, key=os.path.getsize)
    curve = {}
    with open(path) as handle:
        for line in handle:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if str(rec.get('mode', '')).startswith('val'):
                curve[int(rec['epoch'])] = rec
    return curve, path


def train_stats(log_path):
    """Last training iteration plus mean s/iter over the recent window."""
    if not log_path:
        return None
    raw = subprocess.run(['grep', '-a', 'Epoch \\[', log_path],
                         capture_output=True, text=True).stdout.splitlines()
    tail = [ln for ln in raw if 'Epoch(val)' not in ln][-100:]
    rows = []
    for line in tail:
        match = re.search(r'Epoch \[(\d+)\]\[(\d+)/(\d+)\]', line)
        if not match:
            continue
        def grab(pattern, cast=float):
            found = re.search(pattern, line)
            return cast(found.group(1)) if found else float('nan')
        rows.append(dict(
            epoch=int(match.group(1)), step=int(match.group(2)),
            total=int(match.group(3)),
            loss=grab(r'loss: ([\d.]+)'),
            grad=grab(r'grad_norm: ([\d.]+)'),
            bbox3d=grab(r'loss_bbox3d: ([\d.]+)'),
            iou=grab(r'loss_iou: ([\d.]+)'),
            time=grab(r'time: ([\d.]+)'),
            memory=grab(r'memory: ([\d.]+)'),
            eta=(re.search(r'eta: ([\d:]+)', line) or [None, '?'])[1]
            if re.search(r'eta: ([\d:]+)', line) else '?'))
    if not rows:
        return None
    last = rows[-1]
    times = [r['time'] for r in rows if r['time'] == r['time']]
    last['s_per_iter'] = st.mean(times) if times else float('nan')
    return last


def run_alive(pattern):
    """Match the config name, not the work dir: the cron line redirects into the
    work dir, so a path match would count the monitor's own shell as the run."""
    pids = subprocess.run(['pgrep', '-af', pattern],
                          capture_output=True, text=True).stdout.strip()
    skip = ('c3height_watch.py', 'watch_c3_run.sh', 'pgrep')
    return [ln for ln in pids.splitlines()
            if pattern in ln and not any(s in ln for s in skip)]


def gates(stats):
    out = []
    if stats is None:
        return ['no train line yet']
    if stats['s_per_iter'] == stats['s_per_iter']:
        verdict = 'PASS' if stats['s_per_iter'] <= MAX_S_PER_ITER else 'BREACH'
        out.append(f"s/iter {stats['s_per_iter']:.2f} "
                   f"({stats['s_per_iter'] / BASE_S_PER_ITER - 1:+.0%}) {verdict}")
    if stats['memory'] == stats['memory']:
        out.append(f"mem {stats['memory']:.0f} MB "
                   + ('PASS' if stats['memory'] <= MAX_MEMORY_MB else 'BREACH'))
    if stats['grad'] == stats['grad']:
        out.append(f"grad {stats['grad']:.1f} "
                   + ('PASS' if stats['grad'] < MAX_GRAD else 'BREACH'))
    if stats['loss'] == stats['loss']:
        out.append('loss finite' if stats['loss'] == stats['loss'] else 'LOSS NaN')
    return out


def overall(rec):
    return rec.get('pts_bbox/KITTI/Overall_3D_moderate')


def append_ledger(path, line, key):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    existing = []
    if os.path.exists(path):
        with open(path) as handle:
            existing = [ln.rstrip('\n') for ln in handle]
    if not existing:
        existing = ['# C3 高度分箱 24e 正式 run 夜间值守台账', '',
                    '> 由 `me_rssm/sanity/watch_c3_run.sh`（cron 每 10 分钟）调用 '
                    '`c3height_watch.py` 追加；只记状态与预注册预算门，不做裁决。',
                    '> 崩溃后由同一 watchdog 用 `--resume-from latest.pth` 续训，'
                    '连续失败 4 次则停手并报警。', '']
    tokens = key.split()
    same = [ln for ln in existing
            if ln.startswith('- ') and all(t in ln for t in tokens)]
    if same and same[-1] == line:
        return False
    existing.append(line)
    with open(path, 'w') as handle:
        handle.write('\n'.join(existing) + '\n')
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', default=DEFAULT_RUN)
    parser.add_argument('--ledger', default=os.path.join(
        DEFAULT_RUN, 'night_watch_20261026.md'))
    parser.add_argument('--proc-pattern', default='c3height_20261026.py',
                        help='unique substring of the training command line')
    args = parser.parse_args()

    curve, curve_path = load_val_curve(args.run_dir)
    stats = train_stats(latest_log(args.run_dir))
    procs = run_alive(args.proc_pattern)
    stamp = datetime.now(timezone.utc).strftime('%H:%MZ')

    print('time:', datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
    if stats:
        bbox3d = (f" bbox3d={stats['bbox3d']:.3f}"
                  if stats['bbox3d'] == stats['bbox3d'] else '')
        print(f"train: ep{stats['epoch']} iter {stats['step']}/{stats['total']} "
              f"loss={stats['loss']:.3f}{bbox3d} "
              f"iou={stats['iou']:.4f} eta={stats['eta']} | "
              + (f"alive({len(procs)})" if procs else 'EXITED'))
    else:
        print('train: no iteration line yet | '
              + (f"alive({len(procs)})" if procs else 'EXITED'))
    print('gates: ' + ' | '.join(gates(stats)))
    if curve:
        print('val: ' + ', '.join(
            f"ep{e} {overall(curve[e]):.3f}" for e in sorted(curve)))
    else:
        print('val: none yet')

    val_epoch = max(curve) if curve else 0
    state = 'alive' if procs else 'EXITED'
    if stats:
        bbox3d = (f" bbox3d {stats['bbox3d']:.3f}"
                  if stats['bbox3d'] == stats['bbox3d'] else '')
        line = (f"- {stamp} | {state} | train ep{stats['epoch']} "
                f"iter {stats['step']}/{stats['total']} | val<=ep{val_epoch}> | "
                f"loss {stats['loss']:.3f}{bbox3d} "
                f"iou {stats['iou']:.4f} grad {stats['grad']:.1f} | "
                f"{stats['s_per_iter']:.2f} s/it {stats['memory']:.0f} MB | "
                f"{'PASS' if (stats['s_per_iter'] <= MAX_S_PER_ITER and stats['memory'] <= MAX_MEMORY_MB) else 'BUDGET BREACH'}")
    else:
        line = (f"- {stamp} | {state} | no train line | val<=ep{val_epoch}>")
    wrote = append_ledger(args.ledger, line, key=f'| {state} | val<=ep{val_epoch}>')
    print('ledger:', 'appended' if wrote else 'duplicate, skipped')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
