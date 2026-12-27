#!/usr/bin/env python3
"""Brightness-AP correlation probe (2026-12-18, CPU, read-only).

Gate for the "dark image / img_backbone unfreeze" direction:
correlate per-sequence val AP (official per-seq caliber, §313.3 JSONs) with
per-sequence image luminance statistics computed from the raw val images.

Read-only: reads /data/TJ4D val infos + PNGs and the existing per-seq AP JSONs.
No GPU, no model forward.

Usage:
  python tools/probe_brightness_ap_20261218.py \
      --val-infos /data/TJ4D/TJ4D_infos_val.pkl --data-root /data/TJ4D \
      --per-seq trunk_ep13=docs/evidence/generalization_gap_20261212/val_per_seq_trunk_ep13.json \
                base_ep18=docs/evidence/generalization_gap_20261212/val_per_seq_base_ep18.json \
      --out /data/lurui/work_dirs/brightness_ap_20261218/brightness_ap.json
"""
import argparse
import json
import os
import time

import numpy as np
from PIL import Image
from scipy import stats


AP_FIELDS = [
    'Overall_3D_moderate',
    'Car_3D_moderate_strict',
    'Cyclist_3D_moderate_loose',
    'Truck_3D_moderate_strict',
    'Pedestrian_3D_moderate_loose',
]


def frame_luminance_stats(path):
    """Exact 256-bin histogram statistics of one grayscale image (no sorting)."""
    with Image.open(path) as im:
        a = np.asarray(im.convert('L'))
    hist = np.bincount(a.ravel(), minlength=256).astype(np.float64)
    n = float(a.size)
    probs = hist / n
    vals = np.arange(256, dtype=np.float64)
    mean = float((vals * probs).sum())
    std = float(np.sqrt(((vals - mean) ** 2 * probs).sum()))
    cdf = np.cumsum(probs)
    out = dict(mean=mean, std=std,
               p10=float(np.searchsorted(cdf, 0.10)),
               p50=float(np.searchsorted(cdf, 0.50)),
               p90=float(np.searchsorted(cdf, 0.90)),
               dark40=float(probs[:40].sum()),
               dark60=float(probs[:60].sum()),
               bright200=float(probs[200:].sum()))
    return out


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3 or np.ptp(x[mask]) == 0 or np.ptp(y[mask]) == 0:
        return dict(n=int(mask.sum()), rho=None, p=None)
    r, p = stats.spearmanr(x[mask], y[mask])
    return dict(n=int(mask.sum()), rho=float(r), p=float(p))


def pearson(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3 or np.ptp(x[mask]) == 0 or np.ptp(y[mask]) == 0:
        return dict(n=int(mask.sum()), r=None, p=None)
    r, p = stats.pearsonr(x[mask], y[mask])
    return dict(n=int(mask.sum()), r=float(r), p=float(p))


def loo_spearman(x, y):
    """Leave-one-out range of Spearman rho (robustness on n=11)."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    xs, ys = x[mask], y[mask]
    if len(xs) < 4:
        return None
    rs = []
    for i in range(len(xs)):
        a = np.delete(xs, i)
        b = np.delete(ys, i)
        if np.ptp(a) == 0 or np.ptp(b) == 0:
            continue
        rs.append(float(stats.spearmanr(a, b)[0]))
    if not rs:
        return None
    return dict(min=float(min(rs)), max=float(max(rs)), n=int(len(rs)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--val-infos', default='/data/TJ4D/TJ4D_infos_val.pkl')
    ap.add_argument('--data-root', default='/data/TJ4D')
    ap.add_argument('--per-seq', nargs='+', required=True,
                    help='label=path to per-seq AP JSON (val_per_sequence_20261212 format)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--max-frames', type=int, default=0, help='smoke only: truncate frames')
    ns = ap.parse_args()
    os.environ.setdefault('OMP_NUM_THREADS', '4')
    os.environ.setdefault('MKL_NUM_THREADS', '4')

    import pickle
    t0 = time.time()
    infos = pickle.load(open(ns.val_infos, 'rb'))
    image_files = [os.path.join(ns.data_root, i['image']['image_path']) for i in infos]
    image_idxs = [int(i['image']['image_idx']) for i in infos]
    if ns.max_frames:
        image_files = image_files[:ns.max_frames]
        image_idxs = image_idxs[:ns.max_frames]
    # sequence runs = runs of consecutive image_idx (same definition as §313.3)
    bounds = [0]
    for f in range(len(image_idxs) - 1):
        if image_idxs[f + 1] - image_idxs[f] != 1:
            bounds.append(f + 1)
    bounds.append(len(image_idxs))
    ranges = [(bounds[i], bounds[i + 1]) for i in range(len(bounds) - 1)]
    print(f'[seq] {len(ranges)} runs over {len(image_files)} frames', flush=True)

    # per-frame luminance stats (sequential; ~1 min for 2040 imgs)
    frame_rows = []
    for k, path in enumerate(image_files):
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        row = frame_luminance_stats(path)
        row['frame'] = k
        row['image_idx'] = image_idxs[k]
        frame_rows.append(row)
        if (k + 1) % 200 == 0:
            print(f'[img] {k + 1}/{len(image_files)} ({time.time() - t0:.1f}s)', flush=True)

    # aggregate per sequence
    seq_rows = []
    for si, (a, b) in enumerate(ranges):
        rows = frame_rows[a:b]
        means = np.array([r['mean'] for r in rows])
        stds = np.array([r['std'] for r in rows])
        seq_rows.append(dict(
            seq=si, frames=[image_idxs[a], image_idxs[b - 1]], n=b - a,
            mean_brightness=float(means.mean()),
            median_brightness=float(np.median(means)),
            min_frame_brightness=float(means.min()),
            max_frame_brightness=float(means.max()),
            between_frame_std=float(means.std()),
            mean_contrast=float(stds.mean()),
            dark60=float(np.mean([r['dark60'] for r in rows])),
            dark40=float(np.mean([r['dark40'] for r in rows])),
            bright200=float(np.mean([r['bright200'] for r in rows])),
        ))

    labels = {}
    if ns.max_frames:
        # smoke mode: subset of frames may cut inside a sequence; skip AP pairing
        print('[smoke] --max-frames set; AP pairing/correlation skipped', flush=True)
    else:
        for spec in ns.per_seq:
            label, path = spec.split('=', 1)
            d = json.load(open(path))
            sd = {int(s['seq']): s for s in d['sequences']}
            assert len(sd) == len(seq_rows), (label, len(sd), len(seq_rows))
            # verify ranges match recomputed runs
            for s in seq_rows:
                js = sd[s['seq']]
                assert js['frames'] == s['frames'] and js['n'] == s['n'], (label, s['seq'], js['frames'], s['frames'])
            labels[label] = (path, sd)

    # attach APs + GT counts to seq rows
    for s in seq_rows:
        for label, (path, sd) in labels.items():
            js = sd[s['seq']]
            for k in AP_FIELDS:
                s[f'{label}__{k}'] = js.get(k)
            for c, v in js.get('n_gt', {}).items():
                s[f'gt_{c}'] = v

    # correlation tables: brightness mean vs each AP field, per label
    corr = {}
    x_bright = [s['mean_brightness'] for s in seq_rows]
    for label in labels:
        corr[label] = {}
        for k in AP_FIELDS:
            y = [s.get(f'{label}__{k}') for s in seq_rows]
            corr[label][k] = dict(
                spearman=spearman(x_bright, y),
                pearson=pearson(x_bright, y),
                loo_spearman=loo_spearman(x_bright, y),
            )
        # robustness: drop seq with Car AP > 100 (known small-subset artifact)
        keep = [i for i, s in enumerate(seq_rows) if (s.get(f'{label}__Car_3D_moderate_strict') or 0) <= 100]
        for k in AP_FIELDS:
            y = [seq_rows[i].get(f'{label}__{k}') for i in keep]
            x = [x_bright[i] for i in keep]
            corr[label][k]['spearman_no_car_gt100'] = spearman(x, y)

    # composition confound: brightness vs log1p GT counts and vs frame count
    comp = {}
    for c in ('Car', 'Cyclist', 'Truck', 'Pedestrian'):
        g = [s.get(f'gt_{c}') for s in seq_rows]
        comp[c] = dict(
            spearman_vs_brightness=spearman(x_bright, g),
            pearson_vs_brightness=pearson(x_bright, g),
            seq_gt=dict(zip([s['seq'] for s in seq_rows], g)),
        )

    # median split over sequences: low-brightness vs high-brightness half
    order = sorted(range(len(seq_rows)), key=lambda i: seq_rows[i]['mean_brightness'])
    mid = len(order) // 2
    low_idx, high_idx = order[:mid], order[mid:]
    split = {}
    for label in labels:
        split[label] = {}
        for k in AP_FIELDS:
            lo = [seq_rows[i].get(f'{label}__{k}') for i in low_idx]
            hi = [seq_rows[i].get(f'{label}__{k}') for i in high_idx]
            lo = [v for v in lo if v is not None]
            hi = [v for v in hi if v is not None]
            split[label][k] = dict(
                low_brightness_mean=float(np.mean(lo)) if lo else None,
                high_brightness_mean=float(np.mean(hi)) if hi else None,
                diff_low_minus_high=float(np.mean(lo) - np.mean(hi)) if lo and hi else None,
                low_seqs=[seq_rows[i]['seq'] for i in low_idx],
                high_seqs=[seq_rows[i]['seq'] for i in high_idx],
            )

    report = dict(
        probe='brightness_ap_20261218',
        generated_utc=time.strftime('%Y-%m-%d %H:%M:%S', time.gmtime()),
        val_infos=ns.val_infos,
        data_root=ns.data_root,
        per_seq_jsons={k: v[0] for k, v in labels.items()},
        n_frames=len(frame_rows),
        n_sequences=len(seq_rows),
        brightness_definition='mean grayscale luminance (PIL convert L, 0-255) per frame, averaged over sequence frames',
        brightness_global=dict(
            frame_mean_min=float(min(r['mean'] for r in frame_rows)),
            frame_mean_max=float(max(r['mean'] for r in frame_rows)),
            frame_mean_mean=float(np.mean([r['mean'] for r in frame_rows])),
            frame_mean_median=float(np.median([r['mean'] for r in frame_rows])),
        ),
        sequences=seq_rows,
        correlations=corr,
        composition_confound=comp,
        median_split=split,
        elapsed_s=round(time.time() - t0, 2),
    )
    os.makedirs(os.path.dirname(os.path.abspath(ns.out)), exist_ok=True)
    with open(ns.out, 'w') as fh:
        json.dump(report, fh, indent=2)

    # console keylines
    print(f'[global] frame brightness mean={report["brightness_global"]["frame_mean_mean"]:.2f} '
          f'min={report["brightness_global"]["frame_mean_min"]:.2f} max={report["brightness_global"]["frame_mean_max"]:.2f}')
    print('[seq] id n mean_bright trunk_Overall base_Overall trunk_Car base_Car')
    for s in seq_rows:
        print(f'  {s["seq"]:2d} {s["n"]:3d} {s["mean_brightness"]:7.2f} '
              f'{s.get("trunk_ep13__Overall_3D_moderate", float("nan")):7.2f} '
              f'{s.get("base_ep18__Overall_3D_moderate", float("nan")):7.2f} '
              f'{s.get("trunk_ep13__Car_3D_moderate_strict", float("nan")):7.2f} '
              f'{s.get("base_ep18__Car_3D_moderate_strict", float("nan")):7.2f}')
    for label in labels:
        print(f'[corr {label}]')
        for k, v in corr[label].items():
            sp, pe, loo = v['spearman'], v['pearson'], v['loo_spearman']
            print(f'  {k:34s} rho={sp["rho"]:+.3f} p={sp["p"]:.3g} r={pe["r"]:+.3f} p={pe["p"]:.3g} '
                  f'loo_rho=[{loo["min"]:+.2f},{loo["max"]:+.2f}]')
    print('[done]', ns.out, f'{time.time() - t0:.1f}s')


if __name__ == '__main__':
    raise SystemExit(main())
