#!/usr/bin/env python3
"""Combine per-checkpoint analysis summaries into the epoch-robustness
comparison (ep14 vs ep16) table. Zero GPU."""
from __future__ import annotations
import json
import sys
from pathlib import Path

ROOT = Path('/home/lurui/workspace/R4Det/docs/evidence/'
            'basq_q_anatomy_ep16_20261201')
CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')


def load(tag):
    return json.loads((ROOT / tag / 'analysis_summary.json').read_text())


def get(d, *keys):
    for k in keys:
        d = d[k]
    return d


def fmt(v, nd=4):
    if v is None:
        return 'n/a'
    return f'{v:+.{nd}f}' if isinstance(v, float) else str(v)


def main():
    a, b = load('ep14'), load('ep16')
    out = {'ep14': a, 'ep16': b, 'divergences': []}
    lines = ['# Epoch robustness: ep14 vs ep16 (BASQ v1, same probe/protocol)',
             '',
             '## Oracle upper bound (Overall_3D_moderate and per-class 3D)']
    for key in ('pts_bbox/KITTI/Overall_3D_moderate',):
        for ep, r in (('ep14', a), ('ep16', b)):
            o = r['oracle']
            lines.append(f'  {ep}: actual={o["actual"][key]} '
                         f'oracle={o["oracle_iou"][key]} '
                         f'gain={o["oracle_iou"][key]-o["actual"][key]:+.4f}')
    lines.append('  per-class 3D moderate gains:')
    for k in sorted(a['oracle']['actual']):
        if '_3D_moderate' not in k:
            continue
        g14 = b14 = None
        o14, o16 = a['oracle'], b['oracle']
        g14 = o14['oracle_iou'][k] - o14['actual'][k]
        g16 = o16['oracle_iou'][k] - o16['actual'][k]
        flag = ' <-- DIVERGENT(>0.5)' if abs(g14 - g16) > 0.5 else ''
        lines.append(f'    {k:42s} ep14={g14:+.4f} ep16={g16:+.4f}{flag}')
        if abs(g14 - g16) > 0.5:
            out['divergences'].append(
                dict(item=f'oracle gain {k}', ep14=g14, ep16=g16))
    lines.append('')
    lines.append('## Delta-q correlations (argmax subset | all candidates)')
    for cname in CLASS_NAMES:
        for section in ('argmax_subset', 'all_candidates'):
            v14 = a['dq_correlation'][cname][section]
            v16 = b['dq_correlation'][cname][section]
            for metric in ('corr_dq_iou', 'partial_corr_dq_iou_given_raw'):
                x14, x16 = v14[metric], v16[metric]
                if x14 is None or x16 is None:
                    continue
                flag = (' <-- DIVERGENT(>0.1)'
                        if abs(x14 - x16) > 0.1 else '')
                if flag:
                    out['divergences'].append(
                        dict(item=f'{cname} {section} {metric}',
                             ep14=x14, ep16=x16))
                lines.append(f'  {cname:10s} [{section}] {metric}: '
                             f'ep14={fmt(x14)} ep16={fmt(x16)}{flag}')
    lines.append('')
    lines.append('## Shuffle sensitivity')
    for cname in CLASS_NAMES:
        v14, v16 = a['shuffle_sensitivity'][cname], \
            b['shuffle_sensitivity'][cname]
        lines.append(f'  {cname:10s} corr: ep14={fmt(v14.get("corr_dq_dqs"))} '
                     f'ep16={fmt(v16.get("corr_dq_dqs"))} | '
                     f'diff_rms: ep14={fmt(v14.get("elementwise_diff_rms"))} '
                     f'ep16={fmt(v16.get("elementwise_diff_rms"))} | '
                     f'shortcut: ep14={v14.get("shortcut_redundant")} '
                     f'ep16={v16.get("shortcut_redundant")}')
    lines.append('')
    lines.append('## Gate anatomy (all anchors)')
    for cname in CLASS_NAMES:
        g14, g16 = a['gate_anatomy'][cname], b['gate_anatomy'][cname]
        lines.append(
            f'  {cname:10s} gate_mean: ep14={g14.get("gate_mean")} '
            f'ep16={g16.get("gate_mean")} | '
            f'gate~IoU: ep14={fmt(g14.get("gate_iou_sp_corr"))} '
            f'ep16={fmt(g16.get("gate_iou_sp_corr"))} | '
            f'gate~|delta|: ep14={fmt(g14.get("gate_adelta_corr"))} '
            f'ep16={fmt(g16.get("gate_adelta_corr"))} | '
            f'open_rate: ep14={g14.get("open_rate_overall")} '
            f'ep16={g16.get("open_rate_overall")}')
    lines.append('')
    lines.append('## gate*delta deployment effect (post-NMS)')
    for cname in CLASS_NAMES:
        e14, e16 = a['gate_delta_deployment_effect'].get(cname), \
            b['gate_delta_deployment_effect'].get(cname)
        if not e14 or not e16:
            continue
        lines.append(
            f'  {cname:10s} d_center: ep14={e14["d_center_mean"]}/'
            f'{e14["d_center_max"]} ep16={e16["d_center_mean"]}/'
            f'{e16["d_center_max"]} | dIoU_all: ep14='
            f'{e14["mean_iou_gain_all"]:+.6f} ep16='
            f'{e16["mean_iou_gain_all"]:+.6f} | '
            f'improved/worsened: ep14={e14["improved_rate"]}/'
            f'{e14["worsened_rate"]} ep16={e16["improved_rate"]}/'
            f'{e16["worsened_rate"]}')
    txt = '\n'.join(lines) + '\n'
    (ROOT / 'epoch_robustness_ep14_vs_ep16.txt').write_text(txt)
    (ROOT / 'epoch_robustness_ep14_vs_ep16.json').write_text(
        json.dumps(out, indent=2, allow_nan=False))
    print(txt)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
