"""probe7 — unified standalone re-eval summary.

Parses each probe7_<tag>.log (tools/test_vod.py standalone eval dict) and the
matching trainer log line 'Epoch(val) [N][...]', builds one table row per
checkpoint:  trainer-val | unified standalone eval | delta (trainer - standalone).

Usage:
  python probe7_summarize.py --out-dir <probe7 dir>

Outputs: probe7_unified_table.txt and probe7_unified_table.json
"""
import argparse
import ast
import json
import os
import re

# tag -> (arm, epoch, trainer_log, ckpt_name, note)
TASKS = {
    'v1_ep14': ('v1', 14,
                '/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/20261105_183556.log',
                'epoch_14.pth', 'requested ep12 missing; closest available is ep14'),
    'v1_ep16': ('v1', 16,
                '/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/20261105_183556.log',
                'epoch_16.pth', ''),
    'maskv2_ep12': ('mask_v2', 12,
                    '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105/train.log',
                    'epoch_12.pth', ''),
    'maskv2_ep18': ('mask_v2', 18,
                    '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_mask_v2_seed0_20261105/train.log',
                    'epoch_18.pth',
                    'stands in for requested ep16 (ep16 missing, closest ep18); '
                    'also closest available for ep14 slot (tie 12/18, ep12 taken)'),
    '3card_ep18': ('3card', 18,
                   '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_3card_seed0_20261112/launch.log',
                   'epoch_18.pth',
                   'ep12/14/16 all missing; only available ckpt is ep18'),
    'cbmfix_ep16': ('cbmfix', 16,
                    '/data/lurui/work_dirs/official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbmfix_seed0_20261110/launch.log',
                    'epoch_16.pth',
                    'ep12/14 missing; only available ckpt is ep16'),
}

# probe6 arm-A anchor: 3card ep16 measured with the same standalone path
# (tools/test_vod.py --eval bbox, single GPU) on 2026-11-15-earlier probe.
PROBE6_ANCHOR = {
    'arm': '3card', 'ckpt': 'epoch_16.pth', 'epoch': 16,
    'trainer_val': 44.0604, 'standalone': 44.2592,
    'provenance': 'probe6 arm A (same test_vod.py standalone path, GPU4, 2026-11-08..15 window)',
}

HEADLINE = [
    'pts_bbox/KITTI/Overall_3D_moderate',
    'pts_bbox/KITTI/Overall_BEV_moderate',
    'pts_bbox/KITTI/Overall_2D_moderate',
    'pts_bbox/KITTI/Overall_3D_easy',
    'pts_bbox/KITTI/Overall_3D_hard',
]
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
    return best


def parse_trainer_val(path, epoch):
    pat = re.compile(r'Epoch\(val\) \[' + str(epoch) + r'\]\[\d+\]\t(.*)$')
    found = None
    with open(path, 'r', errors='replace') as f:
        for line in f:
            m = pat.search(line.strip())
            if not m:
                continue
            out = {}
            for part in m.group(1).split(', '):
                k, _, v = part.rpartition(': ')
                try:
                    out[k.strip()] = float(v)
                except ValueError:
                    pass
            found = out  # last occurrence wins (resume duplicates)
    return found


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-dir', required=True)
    a = ap.parse_args()

    rows = []
    for tag, (arm, epoch, tlog, ckpt, note) in TASKS.items():
        log = os.path.join(a.out_dir, f'probe7_{tag}.log')
        status = os.path.join(a.out_dir, f'probe7_{tag}.status')
        st = open(status).read().strip() if os.path.exists(status) else 'NO_STATUS'
        sa = parse_eval_dict(log) if os.path.exists(log) else None
        tr = parse_trainer_val(tlog, epoch)
        row = {
            'tag': tag, 'arm': arm, 'ckpt': ckpt, 'epoch': epoch,
            'status': st, 'note': note,
            'trainer_val': tr.get('pts_bbox/KITTI/Overall_3D_moderate') if tr else None,
            'standalone': sa.get('pts_bbox/KITTI/Overall_3D_moderate') if sa else None,
            'standalone_img2d_overall': sa.get('img_bbox/KITTI/Overall_2D_moderate') if sa else None,
            'trainer_val_full': tr, 'standalone_full': sa,
        }
        d = None
        if row['trainer_val'] is not None and row['standalone'] is not None:
            d = row['trainer_val'] - row['standalone']
        row['delta_trainer_minus_standalone'] = d
        rows.append(row)

    # per-arm window means over measured points
    arms = {}
    for row in rows:
        if row['standalone'] is None:
            continue
        arms.setdefault(row['arm'], []).append(row)
    window = {}
    for arm, rs in arms.items():
        eps = sorted(r['epoch'] for r in rs)
        window[arm] = {
            'n_points': len(rs),
            'epochs_measured': eps,
            'span': f"ep{eps[0]}-ep{eps[-1]}",
            'window_mean_3D_moderate': sum(r['standalone'] for r in rs) / len(rs),
            'trainer_val_mean_3D_moderate': (
                sum(r['trainer_val'] for r in rs if r['trainer_val'] is not None) /
                max(1, len([r for r in rs if r['trainer_val'] is not None]))),
            'caveat': '3-point span ep12-16 NOT complete; actual measured points only',
        }

    json_out = {'rows': rows, 'window_means': window, 'probe6_anchor_3card_ep16': PROBE6_ANCHOR}
    with open(os.path.join(a.out_dir, 'probe7_unified_table.json'), 'w') as f:
        json.dump(json_out, f, indent=1, sort_keys=True)

    lines = []
    lines.append('probe7 unified re-eval (test_vod.py standalone, single GPU; '
                 'rev2: serial on GPU4 per coordinator decision D after GPU5/6/7 '
                 'were occupied by the writeback_concat training)')
    lines.append('metric: pts_bbox/KITTI/Overall_3D_moderate; delta = trainer - standalone')
    lines.append('')
    lines.append('| arm | ckpt | trainer-val | unified eval | delta | '
                 'img_bbox 2D overall (guard) | status | note |')
    lines.append('|---|---|---|---|---|---|---|---|')
    for row in rows:
        t = 'n/a' if row['trainer_val'] is None else f"{row['trainer_val']:.4f}"
        s = 'n/a' if row['standalone'] is None else f"{row['standalone']:.4f}"
        d = 'n/a' if row['delta_trainer_minus_standalone'] is None \
            else f"{row['delta_trainer_minus_standalone']:+.4f}"
        g = 'n/a' if row.get('standalone_img2d_overall') is None \
            else f"{row['standalone_img2d_overall']:.4f}"
        lines.append(f"| {row['arm']} | {row['ckpt']} | {t} | {s} | {d} | {g} | "
                     f"{row['status']} | {row['note']} |")
    lines.append('')
    lines.append(f"| 3card (anchor) | epoch_16.pth | {PROBE6_ANCHOR['trainer_val']:.4f} | "
                 f"{PROBE6_ANCHOR['standalone']:.4f} | "
                 f"{PROBE6_ANCHOR['trainer_val'] - PROBE6_ANCHOR['standalone']:+.4f} | "
                 f"OK | {PROBE6_ANCHOR['provenance']} |")
    lines.append('')
    lines.append('## per-arm unified window means (equal weight over measured points)')
    lines.append('')
    for arm, w in window.items():
        lines.append(f"- {arm}: n={w['n_points']} ({w['span']}) "
                     f"window_mean={w['window_mean_3D_moderate']:.4f} "
                     f"trainer_mean={w['trainer_val_mean_3D_moderate']:.4f} "
                     f"[{w['caveat']}]")
    lines.append('')
    lines.append('## per-checkpoint detail: headline metrics')
    for row in rows:
        sa, tr = row['standalone_full'], row['trainer_val_full']
        if not sa:
            continue
        lines.append(f"### {row['arm']} {row['ckpt']} (tag={row['tag']})")
        lines.append('| metric | trainer-val | standalone | delta |')
        lines.append('|---|---|---|---|')
        for k in HEADLINE:
            t = tr.get(k) if tr else None
            s = sa.get(k)
            d = (t - s) if (t is not None and s is not None) else None
            lines.append(f"| {k} | {'n/a' if t is None else f'{t:.4f}'} | "
                         f"{'n/a' if s is None else f'{s:.4f}'} | "
                         f"{'n/a' if d is None else f'{d:+.4f}'} |")
        lines.append('')
        lines.append('per-class (3D/BEV, strict+loose, standalone):')
        for lvl in LEVELS:
            for cls in CLASSES:
                for kind in ['3D', 'BEV']:
                    for match in ['strict', 'loose']:
                        k = f'pts_bbox/KITTI/{cls}_{kind}_{lvl}_{match}'
                        if k in sa:
                            t = tr.get(k) if tr else None
                            d = (t - sa[k]) if t is not None else None
                            lines.append(
                                f"  {cls} {kind} {lvl} {match}: "
                                f"trainer={'n/a' if t is None else f'{t:.4f}'} "
                                f"standalone={sa[k]:.4f} "
                                f"delta={'n/a' if d is None else f'{d:+.4f}'}")
        lines.append('')

    txt = '\n'.join(lines)
    with open(os.path.join(a.out_dir, 'probe7_unified_table.txt'), 'w') as f:
        f.write(txt)
    print(txt)


if __name__ == '__main__':
    main()
