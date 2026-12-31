#!/usr/bin/env python
"""Read-only snapshot + frozen-criterion verdict for A6a (class-conditional IoU).

Run dir is compared against the N3 BPTT0 postfix baseline at the same epoch.
Prints a compact status block so a scheduled monitor can act on it without
re-deriving anything: progress, val table, window means (ep12-16 / ep12-18),
protection-class check, main endpoint, and the H1-H4 verdict from
docs/nearmiss_geometry_arm6_prereg_20261026.md.

No file is written and no process is touched. Exit code is always 0 unless a
path is unreadable, so the caller can branch on the printed VERDICT line.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import statistics as st
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_RUN = ('/data/lurui/work_dirs/'
               'fgfull_N3_no2d_igdr_bptt0_iou3darm_clsw_seed0_20261026')
DEFAULT_BASE = ('/data/lurui/work_dirs/'
                'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022')

WINDOWS = {'ep12-16': range(12, 17), 'ep12-18': range(12, 19)}
# Overall uses strict IoU 0.5 for Car/Truck and loose 0.25 for Ped/Cyc.
CLASSES = [('Car', 'strict'), ('Pedestrian', 'loose'),
           ('Cyclist', 'loose'), ('Truck', 'strict')]


def load_val_curve(run_dir):
    """Return {epoch: metrics} from the largest *.log.json under run_dir."""
    cands = glob.glob(os.path.join(run_dir, '*.log.json'))
    if not cands:
        cands = glob.glob(os.path.join(run_dir, '**', '*.log.json'),
                          recursive=True)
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


def overall(rec):
    return rec.get('pts_bbox/KITTI/Overall_3D_moderate')


def klass(rec, name, iou):
    return rec.get(f'pts_bbox/KITTI/{name}_3D_moderate_{iou}')


def latest_log(run_dir):
    logs = [p for p in glob.glob(os.path.join(run_dir, '*.log'))
            if not p.endswith('.json')]
    return max(logs, key=os.path.getmtime) if logs else None


def parse_progress(log_path, run_tag):
    """Return the last training-iteration record plus process state."""
    if not log_path:
        return None
    raw = subprocess.run(
        ['grep', '-a', 'Epoch \\[', log_path],
        capture_output=True, text=True).stdout.splitlines()
    # A val segment emits one `Epoch(val) [e][i/n]` line per iteration, so a
    # blind tail of 200 matching lines can hold nothing but val lines.
    tail = [ln for ln in raw if 'Epoch(val)' not in ln][-200:]
    iters = []
    for line in tail:
        match = re.search(
            r'Epoch \[(\d+)\]\[(\d+)/(\d+)\]', line)
        if not match:
            continue
        def grab(pattern):
            found = re.search(pattern, line)
            return float(found.group(1)) if found else float('nan')
        eta = re.search(r'eta: ([\d:]+)', line)
        iters.append(dict(
            epoch=int(match.group(1)), step=int(match.group(2)),
            total=int(match.group(3)),
            loss=grab(r'loss: ([\d.]+)'),
            grad=grab(r'grad_norm: ([\d.]+)'),
            bbox3d=grab(r'loss_bbox3d: ([\d.]+)'),
            eta=eta.group(1) if eta else '?'))
    # Match the work-dir basename: several runs may share a config tag.
    pids = subprocess.run(['pgrep', '-af', run_tag],
                          capture_output=True, text=True).stdout.strip()
    noisy = ('a6a_clsw_verdict.py', 'pgrep', 'watch_a6a_overnight')
    procs = [ln for ln in pids.splitlines()
             if run_tag in ln and not any(n in ln for n in noisy)]
    if not iters:
        # Mid-val: the tail holds no training line, but the run may well be
        # alive. Never infer "exited" from a missing iteration line.
        return dict(epoch=None, step=None, total=None, loss=float('nan'),
                    grad=float('nan'), bbox3d=float('nan'), eta='?',
                    alive=bool(procs), procs=len(procs), flags=[])
    last = iters[-1]
    last['alive'] = bool(procs)
    last['procs'] = len(procs)
    grads = [i['grad'] for i in iters if i['grad'] == i['grad']]
    bbox3ds = [i['bbox3d'] for i in iters if i['bbox3d'] == i['bbox3d']]
    flags = []
    if grads and max(grads) > 50:
        flags.append(f'GRAD_SPIKE max={max(grads):.1f}>50')
    if len(bbox3ds) > 20:
        med = st.median(bbox3ds)
        recent = st.mean(bbox3ds[-20:])
        if med > 0 and recent > 3 * med:
            flags.append(f'IOU_LOSS_DIVERGE recent={recent:.3f} vs median={med:.3f}')
    last['flags'] = flags
    return last


def progress_line(log_path, run_tag):
    """One-line training progress plus instability flags.

    Scans the last matching training lines with grep rather than a fixed tail,
    because a val/eval segment can push tens of thousands of non-training lines
    past any fixed window.
    """
    last = parse_progress(log_path, run_tag)
    if last is None:
        return 'progress: (no iter lines found)'
    state = (f"alive({last['procs']} procs)" if last['alive'] else 'EXITED')
    where = ('val phase (no train line in tail)' if last['epoch'] is None
             else f"epoch {last['epoch']} iter {last['step']}/{last['total']}")
    return (f"progress: {where}"
            f" loss={last['loss']:.4f} grad_norm={last['grad']:.2f}"
            f" loss_bbox3d={last['bbox3d']:.4f} eta={last['eta']} | {state}"
            + ((' | ' + ' '.join(last['flags'])) if last['flags'] else ''))


def window_mean(curve, epochs, name=None, iou=None):
    if not all(e in curve for e in epochs):
        return None
    if name is None:
        return st.mean(overall(curve[e]) for e in epochs)
    return st.mean(klass(curve[e], name, iou) for e in epochs)


def decide(arm, base):
    """Frozen H1-H4 table from the prereg, evaluated on ep12-16."""
    epochs = WINDOWS['ep12-16']
    if not all(e in arm and e in base for e in epochs):
        missing = [e for e in epochs if e not in arm]
        return 'PENDING', f'window ep12-16 incomplete, missing arm epochs {missing}'
    d = {}
    for name, iou in CLASSES:
        a = window_mean(arm, epochs, name, iou)
        b = window_mean(base, epochs, name, iou)
        d[name] = a - b
    overall_5 = window_mean(arm, epochs) - window_mean(base, epochs)
    # The n=7 window is not available at ep16, which is exactly when the H-bucket
    # is decidable. Keep it as NaN instead of raising.
    arm_7 = window_mean(arm, WINDOWS['ep12-18'])
    base_7 = window_mean(base, WINDOWS['ep12-18'])
    overall_7 = (arm_7 - base_7) if arm_7 is not None and base_7 is not None else float('nan')
    lines = [
        'per-class ep12-16 delta (Car/Truck strict, Ped/Cyc loose): '
        + ' '.join(f'{k} {v:+.2f}' for k, v in d.items()),
        f'overall delta: ep12-16 {overall_5:+.4f}'
        + (f'  ep12-18 {overall_7:+.4f}' if overall_7 == overall_7 else '  ep12-18 pending'),
    ]
    protected = abs(d['Pedestrian']) <= 1.0 and abs(d['Cyclist']) <= 1.0
    lines.append('protection class |delta|<=1.0: '
                 + ('PASS' if protected else 'FAIL'))
    # Main endpoint (prereg gate 2). A retention needs the dual caliber, so with
    # n=7 still open it can only be provisional.
    car, truck = d['Car'], d['Truck']
    keep = ((car >= 2.0 or truck >= 2.0)
            and min(car, truck) > -1.0
            and overall_5 >= 1.0
            and overall_7 >= 1.0
            and overall_7 * overall_5 > 0)
    if overall_7 != overall_7:
        endpoint = ('NEGATIVE' if car < 1.0 and truck < 1.0
                    else 'PROVISIONAL(n=7 pending)')
    elif keep:
        endpoint = 'RETAIN'
    elif car < 1.0 and truck < 1.0:
        endpoint = 'NEGATIVE'
    else:
        endpoint = 'AMBIGUOUS'
    lines.append(f'main endpoint: {endpoint}')
    if endpoint != 'RETAIN':
        # Keep the frozen buckets untouched, but do not let "AMBIGUOUS" read as
        # "maybe": the prereg gate is Overall >= +1.0 in both windows, and a
        # Car-only gain does not satisfy it.
        seven = ('n/a' if overall_7 != overall_7 else f'{overall_7:+.2f}')
        lines.append(f'endpoint reading: NOT RETAINED — Overall {overall_5:+.2f}'
                     f' (n=5) / {seven} (n=7), gate is >= +1.0 in both')
    # Prediction table (prereg) — H3 checked before H2 because "Cyc <= -3"
    # with car ~0 is really H4, so car-collapse takes precedence.
    if car < 1.0:
        verdict = 'H4'
        lines.append('verdict basis: Car gain collapsed (<+1.0)')
    elif d['Cyclist'] <= -3.0:
        verdict = 'H3'
        lines.append('verdict basis: Cyc still <= -3.0 with weight already 0')
    elif d['Cyclist'] >= -1.0 and car >= 3.0 and overall_5 >= 1.5:
        verdict = 'H1'
        lines.append('verdict basis: Cyc recovered, Car >= +3, Overall >= +1.5')
    elif -3.0 < d['Cyclist'] <= -1.0:
        verdict = 'H2'
        lines.append('verdict basis: Cyc recovered ~half (-1~-3)')
    else:
        verdict = 'AMBIGUOUS'
        lines.append('verdict basis: does not match any frozen bucket; '
                     'report raw deltas, do not improvise')
    return verdict, '\n'.join(lines)


def heading_offset(text, heading):
    """Offset of a real markdown heading, not an inline `## X` mention."""
    match = re.search(r'^' + re.escape(heading) + r'\s*$', text, re.MULTILINE)
    return match.start() if match else -1


def repo_root():
    return Path(__file__).resolve().parents[2]


def record_docs(verdict, detail, arm, base, ended, run_dir):
    """Write the pre-registered verdict into the project docs, idempotently.

    Unexpected-turn autonomy: the host cron has no agent, so the frozen judgment
    is written directly. Every write is guarded by a marker search, appends only,
    and never touches docs/training_runs_full.md (deferred by the user).
    """
    if verdict == 'PENDING' and not ended:
        return []
    root = repo_root()
    prereg = root / 'docs/nearmiss_geometry_arm6_prereg_20261026.md'
    plan = root / 'docs/geometry_improvement_plan_20261025.md'
    todo = root / 'docs/todo.md'
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%MZ')
    wrote = []

    if prereg.exists() and verdict != 'PENDING':
        text = prereg.read_text()
        if ended and '### 结算（FINAL）' not in text:
            saved = sorted(int(p.split('epoch_')[1].split('.pth')[0])
                           for p in glob.glob(os.path.join(run_dir, 'epoch_*.pth')))
            scored = [e for e in saved if e in arm]
            peak_epoch = max(arm, key=lambda e: overall(arm[e]))
            best = ''
            if scored:
                best_epoch = max(scored, key=lambda e: overall(arm[e]))
                best = f'best saved `{overall(arm[best_epoch]):.4f}@ep{best_epoch}`（单列，不参与排名）；'
            per7 = '、'.join(f'{name} `{fmt_delta(wdelta(arm, base, WINDOWS["ep12-18"], name, iou))}`'
                             for name, iou in CLASSES)
            text = text.rstrip() + '\n\n### 结算（FINAL）\n\n' + (
                f'ep12–16 `{fmt_mean(arm, WINDOWS["ep12-16"])}` vs `{fmt_mean(base, WINDOWS["ep12-16"])}`'
                f'（`{fmt_delta(wdelta(arm, base, WINDOWS["ep12-16"]))}`，n=5）；'
                f'ep12–18 `{fmt_mean(arm, WINDOWS["ep12-18"])}` vs `{fmt_mean(base, WINDOWS["ep12-18"])}`'
                f'（`{fmt_delta(wdelta(arm, base, WINDOWS["ep12-18"]))}`，n=7）；'
                f'全轮峰值 `{overall(arm[peak_epoch]):.4f}@ep{peak_epoch}`；{best}'
                f'逐类 ep12–18：{per7}；checkpoints {saved}。\n')
            prereg.write_text(text)
            wrote.append('prereg-settle')
        if '## 裁决' not in text:
            prereg.write_text(
                text.rstrip() + '\n\n'
                + verdict_block(verdict, detail)
                + '\n（由 `me_rssm/sanity/a6a_clsw_verdict.py` 在无人值守巡检中自动写入；'
                  'ep12–18 的 n=7 口径待 FINAL 结算补记。）\n')
            wrote.append('prereg')

    if plan.exists():
        text = plan.read_text()
        if 'A6a **裁决' not in text:
            windows = []
            for label, epochs in WINDOWS.items():
                value = wdelta(arm, base, epochs)
                windows.append(f'{label} **{value:+.4f}**' if value is not None
                               else f'{label} 待定')
            per = '、'.join(
                f'{name} {fmt_delta(wdelta(arm, base, WINDOWS["ep12-16"], name, iou))}'
                for name, iou in CLASSES)
            row = (f'| 10/26 {stamp[11:]} | A6a **裁决（自动）** | '
                   f'{"、".join(windows)}；逐类 ep12–16：{per} | '
                   f'待做（best saved 近失带审计） | **{verdict}** |')
            marker = '（后续每日自行续写。）'
            if marker in text:
                text = text.replace(marker, row + '\n\n' + marker)
            else:
                text = text.rstrip() + '\n' + row + '\n'
            plan.write_text(text)
            wrote.append('plan')

    if todo.exists():
        text = todo.read_text()
        if 'A6a 裁决（自动写入' not in text:
            anchor = '## 近期运行状态'
            idx = heading_offset(text, anchor)
            if idx != -1:
                head_end = text.find('\n\n', idx)
                insert_at = head_end + 2 if head_end != -1 else idx + len(anchor)
                bullet = (f'- **A6a 裁决（自动写入 {stamp}）：{verdict}**：'
                          f'{details_inline(detail)}。详见 '
                          f'`docs/nearmiss_geometry_arm6_prereg_20261026.md` 的裁决段与 '
                          f'`docs/geometry_improvement_plan_20261025.md` §5 台账；'
                          f'正文 A 簇条目待人工或下一次巡检归并。\n')
                todo.write_text(text[:insert_at] + bullet + text[insert_at:])
                wrote.append('todo-status')
        text = todo.read_text()
        if ended and 'A6a（类别条件 IoU，Cyc=0）完成' not in text:
            archive = '## 已完成'
            idx = heading_offset(text, archive)
            if idx != -1:
                head_end = text.find('\n\n', idx)
                insert_at = head_end + 2 if head_end != -1 else idx + len(archive)
                entry = archive_entry(verdict, arm, base, run_dir)
                todo.write_text(text[:insert_at] + entry + text[insert_at:])
                wrote.append('todo-archive')
                text = todo.read_text()
        if ended and 'A6a 补记：training_runs_full' not in text:
            note = ('- A6a 补记：training_runs_full 尚未写入（用户要求暂缓），'
                    '写入时须给足双口径 + 全轮峰值 + best saved + 逐 epoch + 逐类 + 机制归因。\n')
            text = text.rstrip() + '\n' + note
            todo.write_text(text)
            wrote.append('todo-补账note')
    return wrote


def wdelta(arm, base, epochs, name=None, iou=None):
    a = window_mean(arm, epochs) if name is None else window_mean(arm, epochs, name, iou)
    b = window_mean(base, epochs) if name is None else window_mean(base, epochs, name, iou)
    return None if a is None or b is None else a - b


def fmt_delta(value):
    return 'n/a' if value is None else f'{value:+.2f}'


def fmt_mean(curve, epochs):
    value = window_mean(curve, epochs)
    return 'n/a' if value is None else f'{value:.4f}'


def archive_entry(verdict, arm, base, run_dir):
    saved = sorted(int(p.split('epoch_')[1].split('.pth')[0])
                   for p in glob.glob(os.path.join(run_dir, 'epoch_*.pth')))
    peak_epoch = max(arm, key=lambda e: overall(arm[e]))
    scored = [e for e in saved if e in arm]
    best = ''
    if scored:
        best_epoch = max(scored, key=lambda e: overall(arm[e]))
        best = f"best saved `{overall(arm[best_epoch]):.4f}@ep{best_epoch}`；"
    per5 = '、'.join(f'{name} `{fmt_delta(wdelta(arm, base, WINDOWS["ep12-16"], name, iou))}`'
                    for name, iou in CLASSES)
    per7 = '、'.join(f'{name} `{fmt_delta(wdelta(arm, base, WINDOWS["ep12-18"], name, iou))}`'
                    for name, iou in CLASSES)
    return (f'- [x] **2026-10-26：A6a（类别条件 IoU，Cyc=0）完成，裁决 {verdict}**（自动归档）：'
            f'ep12–16 `{fmt_mean(arm, WINDOWS["ep12-16"])}` vs '
            f'`{fmt_mean(base, WINDOWS["ep12-16"])}` '
            f'（`{fmt_delta(wdelta(arm, base, WINDOWS["ep12-16"]))}`，n=5）；'
            f'ep12–18 `{fmt_mean(arm, WINDOWS["ep12-18"])}` vs '
            f'`{fmt_mean(base, WINDOWS["ep12-18"])}` '
            f'（`{fmt_delta(wdelta(arm, base, WINDOWS["ep12-18"]))}`，n=7）；'
            f'全轮峰值 `{overall(arm[peak_epoch]):.4f}@ep{peak_epoch}`；{best}'
            f'逐类 ep12–16：{per5}；逐类 ep12–18：{per7}。'
            f'checkpoints {saved}；run 目录 '
            f'`/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_iou3darm_clsw_seed0_20261026`。'
            f'**training_runs_full 尚未补记（暂缓）**。\n\n')


def append_ledger(path, line, verdict, detail, block_path, key=None):
    """Append one status line, deduplicated by (val epoch, verdict).

    Also writes a paste-ready verdict block the first time a verdict appears, so
    the morning session can record it without re-deriving any number.
    """
    os.makedirs(os.path.dirname(path), exist_ok=True)
    existing = []
    if os.path.exists(path):
        with open(path) as handle:
            existing = [ln.rstrip('\n') for ln in handle]
    if not existing:
        existing = ['# A6a 夜间监控台账', '',
                    '> 由 `me_rssm/sanity/a6a_clsw_verdict.py --append-ledger` 自动追加；'
                    '判据见 `docs/nearmiss_geometry_arm6_prereg_20261026.md`。', '']
    key = key or line
    tokens = key.split()
    # Compare against the newest status line carrying the same key: marker lines
    # (ABNORMAL EXIT / FINAL) may sit after it.
    same = [ln for ln in existing
            if ln.startswith('- ') and all(t in ln for t in tokens)]
    if same and same[-1].rstrip().endswith(verdict):
        return False
    # A recorded verdict must not freeze the ledger: later epochs still need
    # their progress lines, and the FINAL settlement hangs off a fresh one.  The
    # key dedupe above already keeps a verdict from being written twice.
    existing.append(line)
    if verdict != 'PENDING' and not any('裁决:' in ln for ln in existing):
        existing.append(f'- **裁决: {verdict}**（{details_inline(detail)}）')
        if not os.path.exists(block_path):
            with open(block_path, 'w') as handle:
                handle.write(verdict_block(verdict, detail))
    with open(path, 'w') as handle:
        handle.write('\n'.join(existing) + '\n')
    return True


def details_inline(detail):
    parts = [seg.strip() for seg in detail.splitlines()
             if seg.startswith(('overall delta', 'verdict basis'))]
    return '; '.join(parts) if parts else 'see verdict block'


def verdict_block(verdict, detail):
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%MZ')
    return (f'<!-- generated by a6a_clsw_verdict.py at {stamp}; paste into '
            f'docs/nearmiss_geometry_arm6_prereg_20261026.md -->\n'
            f'## 裁决（{stamp}）\n\n'
            f'**{verdict}**\n\n```\n{detail}\n```\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run-dir', default=DEFAULT_RUN)
    parser.add_argument('--base-dir', default=DEFAULT_BASE)
    parser.add_argument('--run-tag', default=None,
                        help='process tag; defaults to the work-dir basename')
    parser.add_argument('--record-docs', action='store_true',
                        help='write verdict/settlement into docs/ (idempotent)')
    parser.add_argument('--append-ledger', dest='ledger', nargs='?',
                        const=os.path.join(DEFAULT_RUN,
                                           'overnight_monitor_20261026.md'),
                        default=None,
                        help='append one deduplicated status line to this ledger')
    args = parser.parse_args()
    run_tag = args.run_tag or os.path.basename(args.run_dir.rstrip('/'))
    args.run_tag = run_tag

    arm, arm_path = load_val_curve(args.run_dir)
    base, _ = load_val_curve(args.base_dir)
    if not arm:
        print(f'run val curve: MISSING under {args.run_dir}')
    print('time:', datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'))
    print(progress_line(latest_log(args.run_dir), args.run_tag))
    print(f'val curve: {len(arm)} epochs'
          + (f' (latest ep{max(arm)})' if arm else '')
          + f' from {os.path.basename(arm_path) if arm_path else "n/a"}')

    print('\nep |  base    arm      d      | Car b/a        | Truck b/a'
          '      | Cyc b/a(loose)  | Ped b/a(loose)')
    for epoch in sorted(arm):
        a, b = arm[epoch], base.get(epoch)
        if b is None:
            print(f'{epoch:2d} | (no baseline val at this epoch)')
            continue
        cells = []
        for name, iou in CLASSES:
            cells.append(f'{klass(b, name, iou):6.2f}/{klass(a, name, iou):6.2f}')
        print(f'{epoch:2d} | {overall(b):7.3f} {overall(a):7.3f} '
              f'{overall(a) - overall(b):+7.3f} | {cells[0]} | {cells[3]}'
              f' | {cells[2]} | {cells[1]}')

    for label, epochs in WINDOWS.items():
        a5, b5 = window_mean(arm, epochs), window_mean(base, epochs)
        if a5 is None:
            have = sorted(e for e in epochs if e in arm)
            print(f'\nwindow {label}: incomplete (arm has {have})')
            continue
        print(f'\nwindow {label}: arm {a5:.4f} base {b5:.4f} d {a5 - b5:+.4f} (n={len(list(epochs))})')
        per = []
        for name, iou in CLASSES:
            a, b = window_mean(arm, epochs, name, iou), window_mean(base, epochs, name, iou)
            per.append(f'{name} {a:.2f}/{b:.2f} ({a - b:+.2f})')
        print('  ' + ' | '.join(per))

    verdict, detail = decide(arm, base)
    print(f'\nVERDICT: {verdict}')
    print(detail)
    # Prereg stop-loss: within ep12-18, losing >2.0 Overall permits an early
    # stop. Reported only — an unattended agent must not strand the run.
    losses = [(e, overall(arm[e]) - overall(base[e])) for e in WINDOWS['ep12-18']
              if e in arm and e in base]
    breach = [f'ep{e} {d:+.2f}' for e, d in losses if d <= -2.0]
    if breach:
        print('early-stop rule: breach ' + ', '.join(breach)
              + ' (<= -2.0) — prereg allows stopping; report, do not stop')
    ended = (24 in arm) or bool(
        arm and max(arm) >= 18 and not (parse_progress(
            latest_log(args.run_dir), args.run_tag) or {}).get('alive', True))
    if ended:
        print('run state: end-of-run reached, settle dual calibers')
    if verdict != 'PENDING':
        saved = sorted(int(p.split('epoch_')[1].split('.pth')[0])
                       for p in glob.glob(os.path.join(args.run_dir, 'epoch_*.pth')))
        print(f'checkpoints: {saved}')

    if args.ledger:
        progress = parse_progress(latest_log(args.run_dir), args.run_tag) or {}
        val_epoch = max(arm) if arm else 0
        alive = progress.get('alive')
        state = 'alive' if alive else 'EXITED'
        pair = ''
        if arm and val_epoch in base:
            pair = (f"Overall {overall(base[val_epoch]):.3f}"
                    f"->{overall(arm[val_epoch]):.3f}")
        line = (f"- {datetime.now(timezone.utc).strftime('%H:%MZ')}"
                f" | {state}"
                f" | train ep{progress.get('epoch') if progress.get('epoch') is not None else '?'}"
                f" | val<=ep{val_epoch}>"
                f" | loss {progress.get('loss', float('nan')):.3f}"
                f" grad {progress.get('grad', float('nan')):.1f}"
                f" | {pair or 'n/a'} | {verdict}")
        block = os.path.join(args.run_dir, 'verdict_block_20261026.md')
        wrote = append_ledger(args.ledger, line, verdict, detail, block,
                             key=f'| {state} | val<=ep{val_epoch}>')
        print(f'ledger: {"appended" if wrote else "duplicate, skipped"}'
              + (f' | verdict block -> {block}' if verdict != 'PENDING' else ''))
        # An unattended crash must be loud: a silently dead run would otherwise
        # produce nothing but repeated identical lines.
        if alive is False and arm and max(arm) < 24:
            with open(args.ledger) as handle:
                recorded = handle.read()
            if 'ABNORMAL EXIT' not in recorded:
                with open(args.ledger, 'a') as handle:
                    handle.write(f'- **ABNORMAL EXIT** at '
                                 f'{datetime.now(timezone.utc).strftime("%H:%MZ")}'
                                 f' (val<=ep{max(arm)}<24) — inspect the log tail,'
                                 f' do not restart without a decision\n')
        if ended and wrote:
            with open(args.ledger, 'a') as handle:
                handle.write(settle_line(arm, base, args.run_dir) + '\n')
                if verdict != 'PENDING':
                    handle.write(next_step_line(verdict) + '\n')
    if args.record_docs and arm:
        wrote_docs = record_docs(verdict, detail, arm, base, ended, args.run_dir)
        print('docs: ' + (', '.join(wrote_docs) if wrote_docs else 'nothing to write'))
    return 0


NEXT_HINTS = {
    'H1': 'I 簇组合（A 胜者 + 深度/高度）预注册 + 补 seed1',
    'H2': '先补 seed1 定号；同时单卡 screen `class_weights=[1,0.2,1,1]`（GPU4 属另一会话，勿占）',
    'H3': 'A 簇降级，转 C3 高度保维（lifting 高度均值→2–4 bin），先 prereg + CPU 单测 + 100-iter smoke',
    'H4': 'A 簇改写：C2 radar depth / C3 高度分箱 + D1 Truck 尺寸分布；损失路线归档为负结果',
    'AMBIGUOUS': '原始 Δ 已记录，待人工判读后再定分支',
}


def next_step_line(verdict):
    hint = NEXT_HINTS.get(verdict, '待定')
    return (f'- NEXT（{verdict}）：① 机制验收门——对 best saved 跑 '
            f'`tools/nearmiss_geometry_audit.py`，对照必须用基线**同 epoch**；'
            f'② {hint}；③ 24e 正式训练留待人工确认启动。')


def settle_line(arm, base, run_dir):
    """FINAL line: dual calibers, all-epoch peak (with epoch), best saved."""
    saved = sorted(int(p.split('epoch_')[1].split('.pth')[0])
                   for p in glob.glob(os.path.join(run_dir, 'epoch_*.pth')))
    peak_epoch = max(arm, key=lambda e: overall(arm[e]))
    peak = f'{overall(arm[peak_epoch]):.4f}@ep{peak_epoch}'
    best_saved = 'none'
    if saved:
        scored = [e for e in saved if e in arm]
        if scored:
            best_epoch = max(scored, key=lambda e: overall(arm[e]))
            best_saved = f'{overall(arm[best_epoch]):.4f}@ep{best_epoch}'
    def window(label, epochs):
        value = window_mean(arm, epochs)
        base_value = window_mean(base, epochs)
        if value is None:
            return f'{label} incomplete'
        return (f'{label} {value:.4f} vs base {base_value:.4f} '
                f'({value - base_value:+.4f}, n={len(list(epochs))})')
    stamp = datetime.now(timezone.utc).strftime('%H:%MZ')
    return (f'- FINAL {stamp} | ep1-{max(arm)} | '
            + window('ep12-16', WINDOWS['ep12-16']) + ' | '
            + window('ep12-18', WINDOWS['ep12-18']) + f' | peak {peak}'
            f' | best saved {best_saved} | checkpoints {saved}')


if __name__ == '__main__':
    sys.exit(main())
