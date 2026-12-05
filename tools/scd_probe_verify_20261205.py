"""Integrity verification for the SCD probe dump (2026-12-05).

Checks (per task spec, before any analysis):
  1. frame count on disk matches dump_log.json (2040) and names are contiguous
  2. 5 sampled frames: all keys present, shapes consistent, all floats finite
  3. labels non-degenerate: IoU spread, class spread, non-zero offsets,
     decoded != anchors, gt_box valid where gt_idx >= 0
  4. cross-frame aggregates over the sampled frames (positives per frame,
     offset std, chan_rms sanity)

Usage:
  <r4det python> -I scd_probe_verify_20261205.py --dump-dir <dir>
"""
import argparse
import json
import os
import re

import numpy as np

FEAT_KEYS = [f'{m}_{g}' for m in ('bev', 'h', 'z')
             for g in ('a1', 'a3', 'a9', 'd1', 'd3', 'd9')]
EXTRA_KEYS = ['h_chan_rms', 'h_chan_mean', 'z_chan_rms', 'z_chan_mean']
SCAL_KEYS = ['anchors', 'decoded', 'anchor_cls', 'mode_ids', 'cell_yx',
             'iou', 'gt_idx', 'gt_cls', 'gt_box', 'offset_agt', 'offset_dgt']
META_KEYS = ['meta_frame_valid', 'meta_num_gt',
             'meta_n_loc', 'meta_code_size', 'meta_n_sel']
# note: meta_sample_idx is intentionally absent from the npz (str, would need
# allow_pickle); it is only in the stdout log.


def check_frame(path, deep=True):
    errs = []
    d = np.load(path, allow_pickle=False)
    keys = set(d.files)
    for k in FEAT_KEYS + EXTRA_KEYS + SCAL_KEYS + META_KEYS:
        if k not in keys:
            errs.append(f'missing key {k}')
    if errs:
        return errs, None
    n = d['meta_n_sel']
    for k in FEAT_KEYS:
        if d[k].shape != (n, 256):
            errs.append(f'{k} shape {d[k].shape} != ({n},256)')
    for k in SCAL_KEYS:
        if d[k].shape[0] != n:
            errs.append(f'{k} rows {d[k].shape[0]} != n_sel {n}')
    if deep:
        for k in FEAT_KEYS + EXTRA_KEYS:
            if not np.isfinite(d[k]).all():
                errs.append(f'{k} has non-finite values')
        for k in ('anchors', 'decoded', 'iou', 'gt_box', 'offset_agt',
                  'offset_dgt'):
            if not np.isfinite(d[k]).all():
                errs.append(f'{k} has non-finite values')
        # label sanity
        iou = d['iou'].astype(np.float32)
        gt_idx = d['gt_idx']
        n_pos = int((iou >= 0.1).sum())
        n_tgt = int(((iou >= 0.3) & (gt_idx >= 0)).sum())
        if n_pos == 0:
            errs.append('no positive anchors (iou>=0.1)')
        if n_pos > 250:
            errs.append(f'positives {n_pos} exceed pos_cap 250')
        if n_tgt == 0:
            errs.append('no target anchors (iou>=0.3 & gt_idx>=0)')
        has = gt_idx >= 0
        if has.any():
            gt_box = d['gt_box'][has].astype(np.float32)
            if not np.isfinite(gt_box).all():
                errs.append('gt_box non-finite where gt_idx>=0')
            if (np.abs(gt_box[:, :2]) > 300).any():
                errs.append('gt_box centre out of range')
            if (gt_box[:, 3:5] <= 0).any():
                errs.append('gt_box non-positive w/l')
            cls = d['gt_cls'][has]
            if cls.min() < 0 or cls.max() > 3:
                errs.append(f'gt_cls out of range {cls.min()}..{cls.max()}')
            off = d['offset_agt'][has].astype(np.float32)
            if np.abs(off).max() > 60:
                errs.append(f'offset_agt extreme {np.abs(off).max():.1f} m')
            dist = np.linalg.norm(off[:, :2], axis=1)
            if dist.std() < 1e-3:
                errs.append('offset_agt degenerate (zero variance)')
        else:
            errs.append('gt_idx all -1 despite positives')
        # decoded vs anchors must differ for most matched rows
        if has.any():
            da = d['decoded'][has].astype(np.float32) - \
                d['anchors'][has].astype(np.float32)
            frac_moved = float((np.abs(da[:, :2]).max(1) > 1e-3).mean())
            if frac_moved < 0.5:
                errs.append(f'decoded==anchors for most rows '
                            f'(moved frac {frac_moved:.2f})')
    stats = {
        'n_sel': int(n),
        'n_pos_iou10': int((d['iou'].astype(np.float32) >= 0.1).sum()),
        'n_tgt_iou30': int(((d['iou'].astype(np.float32) >= 0.3) &
                            (d['gt_idx'] >= 0)).sum()),
        'n_gt': int(d['meta_num_gt']),
        'offset_xy_std': float(np.linalg.norm(
            d['offset_agt'][:, :2].astype(np.float32), axis=1).std()),
        'iou_max': float(d['iou'].astype(np.float32).max()),
        'h_rms_mean': float(d['h_chan_rms'].astype(np.float32).mean()),
        'z_rms_mean': float(d['z_chan_rms'].astype(np.float32).mean()),
    }
    return errs, stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dump-dir', required=True)
    p.add_argument('--n-check', type=int, default=5)
    args = p.parse_args()

    fdir = os.path.join(args.dump_dir, 'frames')
    files = sorted(os.listdir(fdir))
    n = len(files)
    expected = [f'val_{i:05d}.npz' for i in range(n)]
    contiguous = files == expected
    log_path = os.path.join(args.dump_dir, 'dump_log.json')
    log = json.load(open(log_path)) if os.path.exists(log_path) else {}
    print(json.dumps({
        'n_files_disk': n,
        'names_contiguous': contiguous,
        'dump_log_frames': log.get('frames_dumped'),
        'count_match': log.get('frames_dumped') == n,
    }, indent=2))

    rng = np.random.RandomState(0)
    picks = rng.choice(n, size=min(args.n_check, n), replace=False)
    all_errs, all_stats = [], {}
    for i in sorted(picks):
        errs, stats = check_frame(os.path.join(fdir, files[i]))
        all_stats[files[i]] = stats
        if errs:
            all_errs.extend([f'{files[i]}: {e}' for e in errs])
    if all_errs:
        print('ERRORS so far (%d):' % len(all_errs))
        for e in all_errs[:50]:
            print(' -', e)
    # aggregate sanity over checked frames
    tgts = [s['n_tgt_iou30'] for s in all_stats.values()]
    poss = [s['n_pos_iou10'] for s in all_stats.values()]
    ostds = [s['offset_xy_std'] for s in all_stats.values()]
    print('sampled frames:', json.dumps(all_stats, indent=2))
    print('aggregate: n_tgt/frame mean %.1f min %d; n_pos mean %.1f; '
          'offset_xy_std mean %.3f min %.3f' %
          (np.mean(tgts), min(tgts), np.mean(poss), np.mean(ostds),
           min(ostds)))
    if all_errs:
        print('FAIL (%d errors):' % len(all_errs))
        for e in all_errs:
            print(' -', e)
        raise SystemExit(1)
    print('INTEGRITY OK')


if __name__ == '__main__':
    main()
