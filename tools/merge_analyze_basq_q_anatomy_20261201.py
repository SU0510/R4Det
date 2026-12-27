#!/usr/bin/env python3
"""Offline merge + analysis for the BASQ quality-branch anatomy probe.

Zero-GPU. Reads the 4 shard directories of one checkpoint run, merges the
pooled moment accumulators, streams the per-frame jsonl dumps, and produces:
  1. per-class corr(delta-q, max IoU) + partial corr controlling raw score;
  2. delta-q magnitude by raw-score bin;
  3. shuffle sensitivity corr(delta-q, delta-q_shuffled) + elementwise RMS;
  4. SGCB geometric gate anatomy (histograms, open rate, gate-vs-IoU,
     gate-vs-|delta|);
  5. post-NMS deployment effect of gate*delta (box change + IoU direction);
  6. optional post-NMS oracle upper bound: official KITTI eval of the deployed
     scores vs IoU-rescored (same boxes) -- run from the snapshot root so the
     mmdet3d KITTI eval pipeline matches the training-val protocol.

Run: cd /data/lurui/source/r4det_sgcbq_20261125 && python <this file> ...
"""
from __future__ import annotations
import argparse
import contextlib
import io
import json
import math
import os
import sys
from pathlib import Path

import numpy as np

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
BINS = ((0.0, 0.2), (0.2, 0.5), (0.5, 1.0))
EPS = 1e-4          # IoU-change tolerance for improved/worsened buckets
TIE_EPS = 1e-9      # rank tiebreak on oracle scores


def cov(acc, n, a, b):
    key = f'{a}|{b}' if a <= b else f'{b}|{a}'
    if key not in acc['p']:
        key = f'{b}|{a}' if a <= b else f'{a}|{b}'
    sa = acc['s'][a] / n
    sb = acc['s'][b] / n
    return acc['p'][key] / n - sa * sb


def corr(acc, a, b):
    n = acc['n']
    if n < 3:
        return None
    va = cov(acc, n, a, a)
    vb = cov(acc, n, b, b)
    if va <= 1e-12 or vb <= 1e-12:
        return None
    return cov(acc, n, a, b) / math.sqrt(va * vb)


def partial_corr(acc, x, y, z):
    """corr(x, y | z) from pooled second moments."""
    n = acc['n']
    if n < 5:
        return None
    rxy = corr(acc, x, y)
    rxz = corr(acc, x, z)
    ryz = corr(acc, y, z)
    if None in (rxy, rxz, ryz):
        return None
    denom = math.sqrt((1 - rxz ** 2) * (1 - ryz ** 2))
    if denom < 1e-12:
        return None
    return (rxy - rxz * ryz) / denom


def merge_acc(states):
    out = dict(n=0, s={}, p={})
    for st in states:
        out['n'] += st['n']
        for k, v in st['s'].items():
            out['s'][k] = out['s'].get(k, 0.0) + v
        for k, v in st['p'].items():
            out['p'][k] = out['p'].get(k, 0.0) + v
    return out


def merge_group(atoms):
    """atoms: list of GateAnatomy.state() dicts."""
    def z(c, g):
        return merge_acc([a['per_group'][str(c)][g] for a in atoms])

    def za(c):
        return merge_acc([a['per_class_all'][str(c)] for a in atoms])
    out = dict(
        per_group={str(c): {g: z(c, g) for g in ('pos50', 'mid25', 'bg')}
                   for c in range(4)},
        per_class_all={str(c): za(c) for c in range(4)},
        hist={}, hist_all={}, open_count={})
    for c in range(4):
        out['hist'][str(c)] = {g: [sum(a['hist'][str(c)][g][b] for a in atoms)
                                   for b in range(32)]
                               for g in ('pos50', 'mid25', 'bg')}
        out['hist_all'][str(c)] = [sum(a['hist_all'][str(c)][b] for a in atoms)
                                   for b in range(32)]
        out['open_count'][str(c)] = {
            g: sum(a['open_count'][str(c)][g] for a in atoms)
            for g in ('pos50', 'mid25', 'bg')}
    return out


def merge_cand(atoms):
    out = dict(argmax={}, allcand={})
    for section in ('argmax', 'allcand'):
        for c in range(4):
            out[section][str(c)] = merge_acc(
                [a[section][str(c)] for a in atoms])
    return out


def hist_quantiles(hist, lo=0.0, hi=1.0):
    total = sum(hist)
    if total == 0:
        return {}
    edges = np.linspace(lo, hi, len(hist) + 1)
    centers = (edges[:-1] + edges[1:]) / 2
    cum = np.cumsum(hist) / total
    out = {}
    for q in (0.05, 0.25, 0.5, 0.75, 0.95):
        idx = int(np.searchsorted(cum, q))
        out[str(q)] = round(float(centers[min(idx, len(centers) - 1)]), 4)
    out['mean_approx'] = round(float((centers * np.asarray(hist)).sum()
                                     / total), 5)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--run-dir', required=True,
                    help='evidence subdir holding shard*/ (e.g. .../ep16)')
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--num-shards', type=int, default=4)
    ap.add_argument('--no-oracle', action='store_true')
    ap.add_argument('--tag', default='')
    args = ap.parse_args()

    run = Path(args.run_dir)
    shard_dirs = sorted(p for p in run.glob('shard*') if p.is_dir())
    assert len(shard_dirs) == args.num_shards, \
        f'expected {args.num_shards} shard dirs, found {len(shard_dirs)}'
    summaries = []
    for d in shard_dirs:
        s = json.loads((d / 'shard_summary.json').read_text())
        assert s['status'] == 'complete', d
        summaries.append(s)
    n_frames = sum(s['n_frames'] for s in summaries)
    all_indices = sorted(i for s in summaries for i in s['dataset_indices'])
    assert all_indices == list(range(len(all_indices))), \
        'shard coverage is not the full val set'

    gate = merge_group([s['gate_anatomy'] for s in summaries])
    cand = merge_cand([s['cand'] for s in summaries]) \
        if summaries[0].get('cand') else None
    with_shuffle = cand is not None

    report = dict(tag=args.tag, config=args.config, checkpoint=args.checkpoint,
                  n_frames=n_frames,
                  sdelta_residual_max=max(s['sdelta_residual_max']
                                          for s in summaries))

    # ---------------- delta-q field stats -----------------------------------
    field = dict(dq_rms_mean=[], dq_absmax=[], dq_s_rms_mean=[], dq_s_absmax=[])
    bin_stats = {(c, b): [] for c in range(4) for b in range(len(BINS))}
    post_effect = {c: dict(d_center=[], d_size=[], d_yaw=[], d_iou=[],
                           n=0, improved=0, worsened=0)
                   for c in range(4)}
    oracle_rows = {}
    jsonl_files = [d / 'frames.jsonl' for d in shard_dirs]
    for path in jsonl_files:
        with open(path) as stream:
            for line in stream:
                row = json.loads(line)
                field['dq_rms_mean'].append(row['dq_rms'])
                field['dq_absmax'].append(row['dq_absmax'])
                if 'dq_s_rms' in row:
                    field['dq_s_rms_mean'].append(row['dq_s_rms'])
                    field['dq_s_absmax'].append(row['dq_s_absmax'])
                cands = row['cands']
                cls = np.asarray(cands['cls'])
                raw = np.asarray(cands['raw'])
                dq = np.abs(np.asarray(cands['dq']))
                for c in range(4):
                    m = cls == c
                    if not m.any():
                        continue
                    for b, (lo, hi) in enumerate(BINS):
                        sel = m & (raw >= lo) & (raw < hi if b < 2 else raw <= hi)
                        if sel.any():
                            bin_stats[(c, b)].append(dq[sel])
                post = row['post']
                labels = np.asarray(post['label'])
                for c in range(4):
                    m = labels == c
                    if not m.any():
                        continue
                    pe = post_effect[c]
                    pe['n'] += int(m.sum())
                    pe['d_center'] += list(np.asarray(post['d_center'])[m])
                    pe['d_size'] += list(np.asarray(post['d_size'])[m])
                    pe['d_yaw'] += list(np.asarray(post['d_yaw'])[m])
                    gain = (np.asarray(post['iou_s'])[m]
                            - np.asarray(post['iou_pre'])[m])
                    pe['d_iou'] += list(gain)
                    pe['improved'] += int((gain > EPS).sum())
                    pe['worsened'] += int((gain < -EPS).sum())
                if not args.no_oracle:
                    oracle_rows[row['dataset_index']] = (
                        post['box'], post['score'], post['label'],
                        post['iou_s'])
    report['field'] = dict(
        dq_rms_mean=float(np.mean(field['dq_rms_mean'])),
        dq_absmax_max=float(np.max(field['dq_absmax'])),
        **({'dq_s_rms_mean': float(np.mean(field['dq_s_rms_mean'])),
            'dq_s_absmax_max': float(np.max(field['dq_s_absmax']))}
           if field['dq_s_rms_mean'] else {}))

    # ---------------- 1/2: delta-q vs IoU correlations ----------------------
    dq_corr = {}
    if cand is not None:
        for c in range(4):
            entry = {}
            for section, acc in (('argmax_subset', cand['argmax'][str(c)]),
                                 ('all_candidates', cand['allcand'][str(c)])):
                entry[section] = dict(
                    n=acc['n'],
                    corr_dq_iou=corr(acc, 'dq', 'iou'),
                    partial_corr_dq_iou_given_raw=partial_corr(
                        acc, 'dq', 'iou', 'raw'),
                    corr_raw_iou=corr(acc, 'raw', 'iou'))
            dq_corr[CLASS_NAMES[c]] = entry
        report['dq_correlation'] = dq_corr

        # ---------------- 2b: delta-q magnitude by raw-score bin ------------
        dq_bins = {}
        for c in range(4):
            rows = {}
            for b, (lo, hi) in enumerate(BINS):
                vals = np.concatenate(bin_stats[(c, b)]) \
                    if bin_stats[(c, b)] else np.zeros(0)
                rows[f'[{lo},{hi})' if b < 2 else f'[{lo},{hi}]'] = dict(
                    count=int(len(vals)),
                    rms=round(float(np.sqrt((vals ** 2).mean())), 5)
                    if len(vals) else None,
                    p50=round(float(np.percentile(vals, 50)), 5)
                    if len(vals) else None,
                    p90=round(float(np.percentile(vals, 90)), 5)
                    if len(vals) else None,
                    p99=round(float(np.percentile(vals, 99)), 5)
                    if len(vals) else None,
                    max=round(float(vals.max()), 5) if len(vals) else None)
            dq_bins[CLASS_NAMES[c]] = rows
        report['dq_magnitude_by_score_bin'] = dq_bins

    # ---------------- 3: shuffle sensitivity --------------------------------
    if with_shuffle:
        shuffle = {}
        for c in range(4):
            acc = cand['allcand'][str(c)]
            n = acc['n']
            entry = dict(n=n)
            if n:
                entry['corr_dq_dqs'] = corr(acc, 'dq', 'dq_s')
                entry['elementwise_diff_rms'] = round(
                    math.sqrt(acc['s']['diff2'] / n), 5)
                entry['shortcut_redundant'] = bool(
                    (entry['corr_dq_dqs'] is not None
                     and entry['corr_dq_dqs'] > 0.95)
                    or entry['elementwise_diff_rms'] < 0.05)
            shuffle[CLASS_NAMES[c]] = entry
        report['shuffle_sensitivity'] = shuffle
        report['shuffle_verdict'] = dict(
            criterion='corr>0.95 OR elementwise diff RMS<0.05 => shortcut B',
            per_class={k: v.get('shortcut_redundant')
                       for k, v in shuffle.items()})

    # ---------------- 4: gate anatomy ---------------------------------------
    gate_out = {}
    for c in range(4):
        acc = gate['per_class_all'][str(c)]
        n = acc['n']
        entry = dict(n=n)
        if n:
            entry.update(
                gate_mean=round(acc['s']['gate'] / n, 5),
                open_rate_overall=round(
                    sum(gate['open_count'][str(c)].values()) / n, 6),
                gate_iou_sp_corr=corr(acc, 'gate', 'iou_sp'),
                gate_iou_any_corr=corr(acc, 'gate', 'iou_any'),
                gate_adelta_corr=corr(acc, 'gate', 'adelta'),
                adelta_mean=round(acc['s']['adelta'] / n, 4),
                hist_quantiles=hist_quantiles(gate['hist_all'][str(c)]))
        groups = {}
        for g in ('pos50', 'mid25', 'bg'):
            ga = gate['per_group'][str(c)][g]
            if ga['n']:
                groups[g] = dict(
                    n=ga['n'],
                    gate_mean=round(ga['s']['gate'] / ga['n'], 5),
                    open_rate=round(gate['open_count'][str(c)][g]
                                    / ga['n'], 5),
                    gate_quantiles=hist_quantiles(gate['hist'][str(c)][g]))
        entry['groups'] = groups
        gate_out[CLASS_NAMES[c]] = entry
    report['gate_anatomy'] = gate_out

    # ---------------- 5: post-NMS deployment effect -------------------------
    effect = {}
    for c in range(4):
        pe = post_effect[c]
        if not pe['n']:
            continue
        d_iou = np.asarray(pe['d_iou'])
        changed = d_iou[np.abs(d_iou) > EPS]
        effect[CLASS_NAMES[c]] = dict(
            n=pe['n'],
            d_center_mean=round(float(np.mean(pe['d_center'])), 5),
            d_center_max=round(float(np.max(pe['d_center'])), 5),
            d_size_mean=round(float(np.mean(pe['d_size'])), 5),
            d_size_max=round(float(np.max(pe['d_size'])), 5),
            d_yaw_mean=round(float(np.mean(pe['d_yaw'])), 5),
            d_yaw_max=round(float(np.max(pe['d_yaw'])), 5),
            improved_rate=round(pe['improved'] / pe['n'], 5),
            worsened_rate=round(pe['worsened'] / pe['n'], 5),
            mean_iou_gain_all=round(float(d_iou.mean()), 6),
            mean_iou_gain_changed=round(float(changed.mean()), 6)
            if len(changed) else None)
    report['gate_delta_deployment_effect'] = effect

    # ---------------- 6: post-NMS oracle upper bound ------------------------
    if not args.no_oracle:
        sys.path.insert(0, os.getcwd())
        import torch
        from mmcv import Config
        from mmdet3d.datasets import build_dataset
        from mmdet3d.core.bbox.structures.lidar_box3d import \
            LiDARInstance3DBoxes
        try:
            from mmdet.utils import compat_cfg
        except ImportError:
            from mmdet3d.utils import compat_cfg
        cfg = compat_cfg(Config.fromfile(args.config))
        cfg.data.val.test_mode = True
        dataset = build_dataset(cfg.data.val)
        assert len(oracle_rows) == len(dataset), \
            (len(oracle_rows), len(dataset))

        def build_results(score_mode):
            results = []
            for idx in range(len(dataset)):
                box, score, label, iou_s = oracle_rows[idx]
                box_t = torch.tensor(box, dtype=torch.float32).reshape(-1, 7)
                if score_mode == 'actual':
                    sc = torch.tensor(score, dtype=torch.float32)
                else:
                    rank = np.arange(len(score), dtype=np.float64)
                    vals = np.asarray(iou_s, dtype=np.float64) - TIE_EPS * rank
                    sc = torch.tensor(
                        np.clip(vals, 0.0, 1.0), dtype=torch.float32)
                results.append(dict(pts_bbox=dict(
                    boxes_3d=LiDARInstance3DBoxes(box_t),
                    scores_3d=sc,
                    labels_3d=torch.tensor(label, dtype=torch.long))))
            return results

        eval_out = {}
        for mode in ('actual', 'oracle_iou'):
            results = build_results(mode)
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                ap_dict = dataset.evaluate(results, metric='kitti')
            eval_out[mode] = ap_dict
            (run / f'eval_stdout_{mode}.txt').write_text(buf.getvalue())
        report['oracle'] = eval_out
        delta = {k: round(eval_out['oracle_iou'][k]
                          - eval_out['actual'][k], 4)
                 for k in eval_out['actual']
                 if 'moderate' in k and isinstance(eval_out['actual'][k],
                                                   (int, float))}
        report['oracle_gain_moderate'] = delta

    (run / 'analysis_summary.json').write_text(
        json.dumps(report, indent=2, allow_nan=False))

    # ---------------- human-readable txt -------------------------------------
    lines = [f'# BASQ quality anatomy analysis -- tag={args.tag}',
             f'n_frames={n_frames}  sdelta_residual_max='
             f'{report["sdelta_residual_max"]:.2e}',
             f'field: {json.dumps(report["field"])}', '']
    if dq_corr:
        lines.append('## 1/2. delta-q vs IoU (pre-NMS top-1000 candidates)')
        for cname, e in dq_corr.items():
            for section, v in e.items():
                lines.append(f'  {cname:10s} [{section}] n={v["n"]} '
                             f'corr(dq,iou)={fmt(v["corr_dq_iou"])} '
                             f'partial(dq,iou|raw)='
                             f'{fmt(v["partial_corr_dq_iou_given_raw"])} '
                             f'corr(raw,iou)={fmt(v["corr_raw_iou"])}')
        lines.append('')
        lines.append('## 2b. |delta-q| by raw-score bin (argmax class)')
        for cname, rows in report['dq_magnitude_by_score_bin'].items():
            for b, v in rows.items():
                lines.append(f'  {cname:10s} {b:10s} n={v["count"]:7d} '
                             f'rms={fmt(v["rms"])} p50={fmt(v["p50"])} '
                             f'p90={fmt(v["p90"])} max={fmt(v["max"])}')
    if with_shuffle:
        lines.append('')
        lines.append('## 3. shuffle sensitivity (radar_occ + sgcb aux permuted)')
        for cname, v in shuffle.items():
            lines.append(f'  {cname:10s} n={v["n"]} corr={fmt(v.get("corr_dq_dqs"))} '
                         f'diff_rms={fmt(v.get("elementwise_diff_rms"))} '
                         f'shortcut={v.get("shortcut_redundant")}')
    lines.append('')
    lines.append('## 4. SGCB gate anatomy (all anchors, proxy class = size idx)')
    for cname, e in gate_out.items():
        lines.append(f'  {cname:10s} n={e["n"]} gate_mean={e.get("gate_mean")} '
                     f'gate~IoU corr={fmt(e.get("gate_iou_sp_corr"))} '
                     f'gate~|delta| corr={fmt(e.get("gate_adelta_corr"))} '
                     f'q={e.get("hist_quantiles", {}).get("0.5")}')
        for g, v in e.get('groups', {}).items():
            lines.append(f'      {g:6s} n={v["n"]:8d} mean={v["gate_mean"]} '
                         f'open_rate={v["open_rate"]} '
                         f'p50={v["gate_quantiles"].get("0.5")} '
                         f'p95={v["gate_quantiles"].get("0.95")}')
    lines.append('')
    lines.append('## 5. gate*delta deployment effect on post-NMS boxes')
    for cname, v in effect.items():
        lines.append(f'  {cname:10s} n={v["n"]} d_center={v["d_center_mean"]}'
                     f'/{v["d_center_max"]} d_size={v["d_size_mean"]}'
                     f'/{v["d_size_max"]} d_yaw={v["d_yaw_mean"]}'
                     f'/{v["d_yaw_max"]} improved={v["improved_rate"]} '
                     f'worsened={v["worsened_rate"]} '
                     f'dIoU_all={v["mean_iou_gain_all"]}')
    if 'oracle' in report:
        lines.append('')
        lines.append('## 6. post-NMS oracle upper bound (official KITTI eval)')
        keys = sorted(k for k in report['oracle']['actual']
                      if 'moderate' in k)
        for k in keys:
            a = report['oracle']['actual'][k]
            b = report['oracle']['oracle_iou'][k]
            lines.append(f'  {k:40s} actual={a:.4f} oracle={b:.4f} '
                         f'gain={b - a:+.4f}')
    (run / 'analysis_output.txt').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))
    print('WROTE', run / 'analysis_summary.json')
    return 0


def fmt(v):
    return 'n/a' if v is None else f'{v:+.4f}' if isinstance(v, float) else str(v)


if __name__ == '__main__':
    raise SystemExit(main())
