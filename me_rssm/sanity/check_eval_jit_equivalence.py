#!/usr/bin/env python
"""Prove the restored ``@numba.jit`` eval is metric-equivalent to the HEAD one.

Context (docs/training_runs_full.md 104.27 / 104.28)
----------------------------------------------------
``tools/eval_tools/TJ4D-eval.py`` is copied over
``mmdet3d/core/evaluation/kitti_utils/eval.py`` at every training start
(``tools/train_vod.py:139``).  ``f07c0a2`` shipped ``image_box_overlap``,
``d3_box_overlap_kernel``, ``compute_statistics_jit`` and
``fused_compute_statistics`` with ``@numba.jit(nopython=True)``; ``256f0c8``
rewrote the file and dropped all four, leaving the KITTI AP matching as pure
Python (~85% of ``kitti_eval``).  They are restored verbatim; this script is the
acceptance evidence that restoring them does not move the reported AP.

Why an exact decision audit and not a tolerance
-----------------------------------------------
``overlaps`` is consumed ONLY through comparisons (``overlap > min_overlap`` and
the argmax ``overlap > max_overlap`` in ``compute_statistics_jit``).  A tolerance
argument ("max|dIoU| << min|IoU-threshold|") is *not* safe here: on the full val
set the smallest observed margin is 1.79e-07, only ~1.5x the largest observed
difference (1.19e-07).  So the script enumerates EVERY (frame, metric, dt, gt)
pair and counts actual threshold-comparison flips and argmax-index changes.

Root cause of the residual difference (measured, not assumed)
-------------------------------------------------------------
``gt_boxes`` is float64 and ``dt_boxes`` is float32.  Python's ``min``/``max``
return the winning operand unchanged, so when the float32 operand wins, ``iw`` /
``ih`` stay float32 and ``iw*ih`` is evaluated in float32; numba unifies the
operands to float64 and multiplies in float64.  Example (n=13,k=139 of the
frozen fixture): ``iw*ih`` = 2196.420166015625 (numpy/f32) vs
2196.4201475679874 (numba/f64).  The jitted value is the more accurate one.

Stages
------
A  elementwise IoU bound over ALL parted overlaps, metrics 0/1/2
B  exact threshold-flip + argmax-change enumeration over the full val set
C  ``compute_statistics_jit`` decision equality (tp/fp/fn/thresholds) on a
   strided frame sample, every class / difficulty / metric / overlap
D  end-to-end ``kitti_eval`` on the full val set: AP dict, ap_str, wall time

Usage
-----
    python me_rssm/sanity/check_eval_jit_equivalence.py [--frames N] [--out J]
    # N = 0 (default) evaluates all val frames
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import os
import pickle
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
os.chdir(REPO)

from mmdet3d import training_old_version  # noqa: E402

training_old_version.use_old_version()

import numpy as np  # noqa: E402
from mmcv import Config  # noqa: E402
from mmdet3d.datasets import build_dataset  # noqa: E402
import mmdet3d.core.evaluation.kitti_utils.eval as NEW  # noqa: E402

DEFAULT_CFG = ('/data/lurui/work_dirs/gpmsf_formal24e_dense_bptt0_seed0/'
               'TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_'
               'gpmsf_formal24e_dense_bptt0.py')
DEFAULT_DUMP = ('/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed0/'
                'c_failpred_ep14_dump.pkl')
EVAL_SRC = 'tools/eval_tools/TJ4D-eval.py'
# kitti_eval hard-codes lap1/lap2 for every class and metric (lines 843-849).
THRESHOLDS = (0.25, 0.5)
BASELINE_PATH = '/tmp/rt/eval_baseline_head.py'


def load_un_jitted_module():
    """Materialise HEAD's (un-jitted) eval as an importable module."""
    src = subprocess.check_output(['git', 'show', 'HEAD:%s' % EVAL_SRC], cwd=REPO).decode()
    os.makedirs(os.path.dirname(BASELINE_PATH), exist_ok=True)
    with open(BASELINE_PATH, 'w', encoding='utf-8') as fh:
        fh.write(src)
    spec = importlib.util.spec_from_file_location('kitti_eval_baseline', BASELINE_PATH)
    mod = importlib.util.module_from_spec(spec)
    sys.modules['kitti_eval_baseline'] = mod
    spec.loader.exec_module(mod)
    # bev_box_overlap / d3_box_overlap use a relative import
    mod.__package__ = 'mmdet3d.core.evaluation.kitti_utils'
    return mod


def sha256(text):
    import hashlib
    return hashlib.sha256(text.encode()).hexdigest()


def build_fixture(cfg_path, dump_path, frames):
    cfg = Config.fromfile(cfg_path)
    cfg.data.val.pop('samples_per_gpu', None)
    cfg.data.val.pop('workers_per_gpu', None)
    ds = build_dataset(cfg.data.val)
    gt = [info['annos'] for info in ds.data_infos]
    with open(dump_path, 'rb') as fh:
        dump = pickle.load(fh)
    det = ds.bbox2result_kitti([dump[i]['pts_bbox'] for i in range(len(dump))], ds.CLASSES)
    if frames:
        gt, det = gt[:frames], det[:frames]
    return list(ds.CLASSES), gt, det


def mad(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape:
        return float('inf')
    return 0.0 if a.size == 0 else float(np.max(np.abs(a - b)))


def stage_a_b(NEW, OLD, gt, det, report):
    num_parts = min(200, len(gt))
    overlap_new = {}
    bounds = {}
    flips_total = argmax_total = 0
    for metric in (0, 1, 2):
        t = time.time(); o_new = NEW.calculate_iou_partly(det, gt, metric, num_parts)
        t_new = time.time() - t
        t = time.time(); o_old = OLD.calculate_iou_partly(det, gt, metric, num_parts)
        t_old = time.time() - t
        part_d = [mad(a, b) for a, b in zip(o_new[1], o_old[1])]
        frame_d = [mad(a, b) for a, b in zip(o_new[0], o_old[0])]

        flips = {str(x): 0 for x in THRESHOLDS}
        n_pairs = n_equal = n_pos = 0
        argmax_cols = argmax_changes = 0
        gmin_margin = np.inf
        n_margin_1e4 = n_margin_1e5 = 0
        for a_list, b_list in zip(o_new[0], o_old[0]):
            a = np.asarray(a_list, dtype=np.float64)
            b = np.asarray(b_list, dtype=np.float64)
            if a.shape != b.shape:
                raise AssertionError('parted overlap shape mismatch %s %s' % (a.shape, b.shape))
            n_pairs += a.size
            n_equal += int(np.count_nonzero(a == b))
            n_pos += int(np.count_nonzero(a > 0))
            for x in THRESHOLDS:
                flips[str(x)] += int(np.count_nonzero((a > x) != (b > x)))
            pos = a[a > 0]
            if pos.size:
                d = np.min(np.abs(pos[:, None] - np.asarray(THRESHOLDS)[None, :]), axis=1)
                gmin_margin = min(gmin_margin, float(d.min()))
                n_margin_1e4 += int((d < 1e-4).sum())
                n_margin_1e5 += int((d < 1e-5).sum())
            if a.shape[1]:
                for c in range(a.shape[1]):
                    ca, cb = a[:, c] > min(THRESHOLDS), b[:, c] > min(THRESHOLDS)
                    if not (ca.any() or cb.any()):
                        continue
                    argmax_cols += 1
                    if ca.any() and cb.any():
                        if int(np.argmax(np.where(ca, a[:, c], -1))) != \
                           int(np.argmax(np.where(cb, b[:, c], -1))):
                            argmax_changes += 1
                    elif ca.any() != cb.any():
                        argmax_changes += 1
        flips_total += sum(flips.values())
        argmax_total += argmax_changes
        bounds[str(metric)] = dict(
            max_diff_parted=float(max(part_d) if part_d else 0.0),
            max_diff_per_frame=float(max(frame_d) if frame_d else 0.0),
            n_pairs=int(n_pairs), n_pairs_bitwise_equal=int(n_equal),
            n_pairs_overlap_gt0=int(n_pos),
            min_abs_margin_to_threshold=(None if not np.isfinite(gmin_margin) else gmin_margin),
            n_pairs_margin_below_1e4=n_margin_1e4,
            n_pairs_margin_below_1e5=n_margin_1e5,
            threshold_flips=flips, n_threshold_flips=int(sum(flips.values())),
            argmax_columns=int(argmax_cols), argmax_index_changes=int(argmax_changes),
            seconds_new=round(t_new, 2), seconds_old=round(t_old, 2))
        overlap_new[metric] = o_new[0]
        print(f'[A/B] metric={metric} pairs={n_pairs} bitwise_equal={n_equal} '
              f'max|d|={bounds[str(metric)]["max_diff_per_frame"]:.3e} '
              f'flips={flips} argmax_changes={argmax_changes}/{argmax_cols} '
              f'new={t_new:.2f}s old={t_old:.2f}s', flush=True)
    report['stageAB_iou_and_decisions'] = bounds
    report['total_threshold_flips'] = int(flips_total)
    report['total_argmax_index_changes'] = int(argmax_total)
    return overlap_new


def stage_c(NEW, OLD, classes, gt, det, overlap_new, report, stride):
    stats = dict(n_calls=0, n_decision_mismatch=0, n_threshold_mismatch=0,
                 max_diff_tp_fp_fn=0, max_diff_thresholds=0.0, max_prep_diff=0.0)
    for current_class in range(len(classes)):
        for difficulty in range(3):
            prep_new = NEW._prepare_data(gt, det, current_class, difficulty)
            prep_old = OLD._prepare_data(gt, det, current_class, difficulty)
            prep_diff = 0.0
            for la, lb in zip(prep_new[:6], prep_old[:6]):
                for a, b in zip(la, lb):
                    prep_diff = max(prep_diff, mad(a, b))
            for a, b in zip(prep_new[6:], prep_old[6:]):
                prep_diff = max(prep_diff, mad(a, b))
            for i in range(0, len(gt), stride):
                for metric in (0, 1, 2):
                    for mo in THRESHOLDS:
                        rn = NEW.compute_statistics_jit(
                            overlap_new[metric][i], prep_new[0][i], prep_new[1][i],
                            prep_new[2][i], prep_new[3][i], prep_new[4][i], metric,
                            min_overlap=float(mo), thresh=0.0, compute_fp=False)
                        ro = OLD.compute_statistics_jit(
                            overlap_new[metric][i], prep_old[0][i], prep_old[1][i],
                            prep_old[2][i], prep_old[3][i], prep_old[4][i], metric,
                            min_overlap=float(mo), thresh=0.0, compute_fp=False)
                        stats['n_calls'] += 1
                        if not (rn[0] == ro[0] and rn[1] == ro[1] and rn[2] == ro[2]):
                            stats['n_decision_mismatch'] += 1
                            stats['max_diff_tp_fp_fn'] = max(
                                stats['max_diff_tp_fp_fn'],
                                max(abs(rn[k] - ro[k]) for k in (0, 1, 2)))
                        d = mad(rn[4], ro[4])
                        stats['max_diff_thresholds'] = max(stats['max_diff_thresholds'], d)
                        stats['n_threshold_mismatch'] += int(d > 0)
            stats['max_prep_diff'] = max(stats['max_prep_diff'], prep_diff)
        print(f'[C] class={classes[current_class]} calls={stats["n_calls"]} '
              f'decision_mismatch={stats["n_decision_mismatch"]} '
              f'thresh_mismatch={stats["n_threshold_mismatch"]}', flush=True)
    report['stageC_decisions'] = stats
    return stats


def stage_d(NEW, OLD, classes, gt, det, report):
    t = time.time()
    ap_str_old, ap_old = OLD.kitti_eval(gt, det, classes, eval_types=['bbox', 'bev', '3d'])
    t_old = time.time() - t
    t = time.time()
    ap_str_new, ap_new = NEW.kitti_eval(gt, det, classes, eval_types=['bbox', 'bev', '3d'])
    t_cold = time.time() - t
    t = time.time()
    ap_str_new2, ap_new2 = NEW.kitti_eval(gt, det, classes, eval_types=['bbox', 'bev', '3d'])
    t_warm = time.time() - t

    keys = sorted(set(ap_old) | set(ap_new))
    worst, bad, n_exact = 0.0, [], 0
    for k in keys:
        a, b = float(ap_old.get(k, np.nan)), float(ap_new.get(k, np.nan))
        d = abs(a - b)
        if d == 0.0:
            n_exact += 1
        else:
            bad.append({'key': k, 'old': a, 'new': b, 'abs_diff': d})
        worst = max(worst, d)
    report['stageD_kitti_eval'] = dict(
        n_keys=len(keys), n_keys_bitwise_equal=n_exact, n_keys_diff_above_1e12=len(bad),
        max_abs_ap_diff=worst, worst_keys=bad[:10],
        ap_string_identical=(ap_str_old == ap_str_new == ap_str_new2),
        seconds_old=round(t_old, 2), seconds_new_cold=round(t_cold, 2),
        seconds_new_warm=round(t_warm, 2),
        speedup_warm=round(t_old / max(t_warm, 1e-9), 2))
    print(f'[D] keys={len(keys)} bitwise_equal={n_exact}/{len(keys)} max|dAP|={worst:.3e} '
          f'str_equal={ap_str_old == ap_str_new == ap_str_new2}', flush=True)
    print(f'[D] old={t_old:.1f}s new_cold={t_cold:.1f}s new_warm={t_warm:.1f}s '
          f'speedup={t_old / max(t_warm, 1e-9):.1f}x', flush=True)
    if bad:
        print('[D] MISMATCH:', bad[:10], flush=True)
    return worst, bad, ap_str_old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--frames', type=int, default=0, help='0 = all val frames')
    ap.add_argument('--stride', type=int, default=8, help='stage C frame stride')
    ap.add_argument('--cfg', default=DEFAULT_CFG)
    ap.add_argument('--dump', default=DEFAULT_DUMP)
    ap.add_argument('--out', default=None)
    args = ap.parse_args()

    os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
    t0 = time.time()
    OLD = load_un_jitted_module()
    classes, gt, det = build_fixture(args.cfg, args.dump, args.frames)
    print(f'[setup] fixture ready in {time.time() - t0:.1f}s frames={len(gt)} '
          f'classes={classes}', flush=True)

    report = {
        'frames': len(gt), 'classes': classes, 'thresholds': list(THRESHOLDS),
        'stage_c_stride': args.stride,
        'eval_source_sha256': sha256(open(EVAL_SRC, encoding='utf-8').read()),
        'baseline_sha256': sha256(subprocess.check_output(
            ['git', 'show', 'HEAD:%s' % EVAL_SRC], cwd=REPO).decode()),
        'cfg': args.cfg, 'dump': args.dump,
    }
    overlap_new = stage_a_b(NEW, OLD, gt, det, report)
    stats = stage_c(NEW, OLD, classes, gt, det, overlap_new, report, args.stride)
    worst, bad, _ = stage_d(NEW, OLD, classes, gt, det, report)

    ok = (report['total_threshold_flips'] == 0
          and report['total_argmax_index_changes'] == 0
          and stats['n_decision_mismatch'] == 0
          and stats['n_threshold_mismatch'] == 0
          and worst == 0.0 and not bad)
    report['verdict'] = {
        'no_threshold_flips': report['total_threshold_flips'] == 0,
        'no_argmax_changes': report['total_argmax_index_changes'] == 0,
        'decisions_identical': stats['n_decision_mismatch'] == 0,
        'ap_bitwise_identical': worst == 0.0 and not bad,
        'pass': bool(ok)}
    out = args.out or '/tmp/rt/eval_jit_equivalence_%d.json' % len(gt)
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    with open(out, 'w') as fh:
        json.dump(report, fh, indent=2, default=float)
    print('[done] report ->', out, flush=True)
    print('[verdict]', 'PASS' if ok else 'FAIL', flush=True)
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
