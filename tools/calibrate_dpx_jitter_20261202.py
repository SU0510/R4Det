#!/usr/bin/env python3
"""Jitter-cache health self-check + sigma* W1 calibration (v2 screen, 2026-12-02).

Frozen-r2 calibration rule (breakpoint_fixes.1): target distribution =
val_split cache per-box iou_s histogram (READ-ONLY distribution statistics,
leak scope declared in the prereg and accepted by ruling (1)); jitter
distribution = jittered train-FIT frames' recomputed iou_s histogram;
choose sigma* = argmin W1 over the dumped superset levels L1-L4 (the dumped
diagonal of the frozen sigma grid; sigma_s/sigma_theta coupled per level).

Health self-check (task item 3): per-level iou_s median must sit
systematically below the original train cache median (0.9005) and decrease
monotonically L1->L4, else STOP and report (no jitter arms).

W1 pass interpretation (documented): let W1_orig = W1(train-fit original,
val). Jitter calibration FAILS the ep2 kill gate iff W1_L* >= W1_orig (the
best available jitter level does not move the train distribution toward val
at all). The ratio W1_L*/W1_orig is reported verbatim for the main thread.
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np

CACHE = Path('/data/lurui/work_dirs/dpx_feature_cache_20261201')
JIT = CACHE / 'train_split_jitter'
ORIG = CACHE / 'train_split_fixed'
VAL = CACHE / 'val_split'
SPLIT = Path('/home/lurui/workspace/R4Det/docs/evidence/'
             'dpx_screen_20261201/split_fit_holdout_seed0.json')
OUT = Path('/home/lurui/workspace/R4Det/docs/evidence/'
           'dpx_v2_screen_20261202/jitter_calibration.json')
LEVELS = ('L1', 'L2', 'L3', 'L4')
BINS = np.linspace(0.0, 1.0, 101)   # 0.01-wide bins
NOMINAL_MEDIAN = 0.9005             # original train cache median (r1 audit)


def iou_arrays(cache_dir, sids_filter=None):
    """Returns (pooled per-box iou_s, per-frame max-iou array, n_frames)."""
    vals, fmax = [], []
    n = 0
    for p in sorted(Path(cache_dir).glob('frame_*.npz')):
        sid = p.stem[len('frame_'):]
        if sids_filter is not None and sid not in sids_filter:
            continue
        with np.load(p, allow_pickle=False) as d:
            a = d['iou_s']
        vals.append(a)
        if len(a):
            fmax.append(float(a.max()))
        n += 1
    pooled = np.concatenate(vals) if vals else np.array([])
    return pooled, (np.array(fmax) if fmax else np.array([])), n


def w1(a, b):
    ha, _ = np.histogram(a, bins=BINS)
    hb, _ = np.histogram(b, bins=BINS)
    ca, cb = np.cumsum(ha) / max(ha.sum(), 1), np.cumsum(hb) / max(hb.sum(), 1)
    return float(np.abs(ca - cb).sum() * (BINS[1] - BINS[0]))


def main():
    fit = set(json.load(open(SPLIT))['fit'])
    val_iou, val_fmax, n_val = iou_arrays(VAL)
    orig_iou, orig_fmax, n_orig = iou_arrays(ORIG, fit)
    print('[calib] val %d frames %d boxes | orig-fit %d frames %d boxes'
          % (n_val, len(val_iou), n_orig, len(orig_iou)), flush=True)
    res = dict(levels={}, n_frames={}, max_iou_median={}, w1_to_val={})
    for lv in LEVELS:
        d = JIT / lv
        # the dump writes ONE shard_summary.json at the out-dir root with
        # per-level jitter_stats inside (not one per level dir)
        if not (JIT / 'shard_summary.json').exists():
            print('[calib] dump incomplete (no shard_summary at %s) — STOP'
                  % JIT, flush=True)
            print('[calib] RESULT: NOT_READY', flush=True)
            return 2
        arr, fmax, n = iou_arrays(d, fit)
        if n < 5135:
            print('[calib] level %s has %d/5135 fit frames — STOP'
                  % (lv, n), flush=True)
            print('[calib] RESULT: NOT_READY', flush=True)
            return 2
        res['levels'][lv] = n
        res['n_frames'][lv] = n
        res['max_iou_median'][lv] = float(np.median(fmax))
        res['w1_to_val'][lv] = w1(arr, val_iou)
        print('[calib] %s: fit frames %d, per-frame max-iou median %.4f, '
              'pooled mean %.4f, W1_to_val %.4f'
              % (lv, n, res['max_iou_median'][lv], float(arr.mean()),
                 res['w1_to_val'][lv]), flush=True)
    res['val'] = dict(n_frames=n_val, n_boxes=int(len(val_iou)),
                      max_iou_median=float(np.median(val_fmax)),
                      pooled_mean=float(val_iou.mean()))
    res['orig_fit'] = dict(n_frames=n_orig, n_boxes=int(len(orig_iou)),
                           max_iou_median=float(np.median(orig_fmax)),
                           pooled_mean=float(orig_iou.mean()),
                           w1_to_val=w1(orig_iou, val_iou))
    meds = [res['max_iou_median'][lv] for lv in LEVELS]
    mono = all(meds[k] < meds[k - 1] for k in range(1, len(meds)))
    below = all(m < NOMINAL_MEDIAN for m in meds)
    res['health'] = dict(
        max_iou_median_monotone_decreasing=mono,
        all_below_original_max_iou_median=below,
        original_max_iou_median_reference=NOMINAL_MEDIAN,
        max_iou_median_by_level=dict(zip(LEVELS, meds)),
        orig_fit_max_iou_median=res['orig_fit']['max_iou_median'],
        val_max_iou_median=res['val']['max_iou_median'])
    w1o = res['orig_fit']['w1_to_val']
    best = min(LEVELS, key=lambda lv: res['w1_to_val'][lv])
    res['sigma_star'] = dict(level=best,
                             w1_ratio_best_vs_orig=res['w1_to_val'][best] / w1o,
                             calibration_failed=bool(
                                 res['w1_to_val'][best] >= w1o),
                             note='sigma* = argmin W1 over dumped levels '
                                  '(per-box iou_s histogram, 0.01 bins, vs '
                                  'val_split); fail iff best W1 >= original '
                                  'W1. Health medians are per-frame max-iou '
                                  '(the 0.9005 ruler).')
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(res, indent=1))
    print('[calib] health: max-iou-median mono=%s below=%.4f-ruler=%s | '
          'W1 orig %.4f, best %s %.4f (ratio %.3f)'
          % (mono, NOMINAL_MEDIAN, below, w1o, best,
             res['w1_to_val'][best], res['w1_to_val'][best] / w1o), flush=True)
    if not (mono and below):
        print('[calib] RESULT: HEALTH_FAIL', flush=True)
        return 3
    if res['sigma_star']['calibration_failed']:
        print('[calib] RESULT: CALIBRATION_FAIL', flush=True)
        return 4
    print('[calib] RESULT: OK sigma*=%s' % best, flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
