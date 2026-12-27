#!/usr/bin/env python3
"""Collect the v2 holdout funnel: per-arm AUC (ep10, from curve json) +
holdout AP paired Delta (actual/dpx from eval summaries) -> funnel.json.

Usage: collect_dpx_v2_funnel_20261202.py <heads_dir> <eval_root> <out_json>
Arm table entries follow the frozen r2 exploration_matrix_v2.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

CLASS_KEYS = ('Pedestrian_3D_moderate_strict', 'Cyclist_3D_moderate_strict',
              'Car_3D_moderate_strict', 'Truck_3D_moderate_strict')
# frozen r2 matrix (trained head -> eval arms); filled by the executor
ARM_TABLE = {
    # name: (jitter_level, objective, fusion_eval_mode, gated, cache)
    'v2_sig0_B1':      ('sigma0', 'B1', 'dpx', '', 'fixed'),
    'v2_sig0_B1pair':  ('sigma0', 'B1+pair', 'dpx', '', 'fixed'),
    'v2_sig0_pair':    ('sigma0', 'pair', 'dpx', '', 'fixed'),
    # jitter arms appended by the executor with their level
}


def per_class(ev):
    return {k.split('_')[0]: float(ev['pts_bbox/KITTI/' + k])
            for k in CLASS_KEYS}


def main():
    heads_dir, eval_root, out_json = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
    rows = []
    for curve_p in sorted(Path(heads_dir).glob('curve_*.json')):
        name = curve_p.stem[len('curve_'):]
        curve = json.load(open(curve_p))
        ep10 = curve[-1]
        row = dict(
            name=name, level=ep10.get('level', ''), objective=ep10['target'],
            pair_k=ep10.get('pair_k'),
            drop_occ=ep10.get('drop_occ'),
            auc_ep10=ep10['auc_micro'],
            auc_per_class_ep10=ep10['auc_per_class'],
            pairs_per_frame=ep10.get('pairs_per_frame'),
            capped_frame_frac=ep10.get('capped_frame_frac'))
        ev_dir = eval_root / ('holdout_' + name)
        summ = ev_dir / 'summary.json'
        if summ.exists():
            s = json.load(open(summ))
            ev = s['eval']
            row['holdout_ap'] = {
                arm: dict(overall=float(ev[arm]['pts_bbox/KITTI/'
                                              'Overall_3D_moderate']),
                          per_class=per_class(ev[arm]))
                for arm in ev}
            if 'actual' in ev and 'dpx' in ev:
                a = row['holdout_ap']
                row['delta_ap'] = a['dpx']['overall'] - a['actual']['overall']
                row['delta_per_class'] = {
                    c: a['dpx']['per_class'][c] - a['actual']['per_class'][c]
                    for c in a['actual']['per_class']}
        rows.append(row)
    rows.sort(key=lambda r: r.get('delta_ap', -999))
    out = dict(funnel=rows,
               ruler='holdout AP paired Delta (dpx - actual, 571 frames) '
                     'primary; ep10 holdout AUC auxiliary; val untouched')
    Path(out_json).write_text(json.dumps(out, indent=1))
    for r in rows:
        print('%-24s lvl=%-7s obj=%-8s AUC=%.4f dAP=%s' % (
            r['name'], r.get('level', ''), r['objective'], r['auc_ep10'],
            ('%+.4f' % r['delta_ap']) if 'delta_ap' in r else 'n/a'))
    print('[funnel] ->', out_json)


if __name__ == '__main__':
    main()
