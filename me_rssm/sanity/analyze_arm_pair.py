#!/usr/bin/env python3
"""Paired per-GT comparison of two GP-MSF arms (CPU only, v1).

Answers the question the AP-gap battery cannot: *which GTs changed, and how?*
Given two prediction dumps from the same checkpoint / same val split (e.g.
``reference`` vs ``no_i2r``, produced by ``probe_gpmsf_attribution.py``) this
tool re-derives the per-GT matching of ``analyze_iou_geometry.py`` for both
dumps and reports the **paired** transitions:

  * TP->FN and FN->TP counts per class (best-IoU same-class matching, the same
    proxy §110.3 used; not the evaluator's greedy score assignment -- see
    ``caveat`` in the JSON);
  * the "BEV-ok but 3D-fail" census per arm and how many of those GTs switch
    to 3D-pass in the other arm (the §110.3 repairable subset);
  * paired per-attribute error deltas (z, A, B, h, phi) on the common matched
    set, as delta of absolute error, with improved/worsened/tied counts;
  * the same broken down by pre-registered strata: radar support
    (``annos.num_points_in_gt`` -- TJ4D point clouds are 8-D 4D-radar points,
    not LiDAR: 8 bytes/feature, ~2.5k pts/frame) x range bin.

Identity self-check: run with ``--preds-b`` equal to ``--preds-a`` and every
delta must be exactly 0 and every off-diagonal switch count 0; the tool asserts
this rather than assuming it.

Read-only: no GPU, no training artefact is modified.

Usage::

  # 1. strata table only (no dump needed) -- pre-registration numbers
  python me_rssm/sanity/analyze_arm_pair.py --strata-only \
      --config-a <run>/<cfg>.py --out strata.json

  # 2. identity self-check of the analysis path
  python me_rssm/sanity/analyze_arm_pair.py \
      --config-a <cfg>.py --config-b <cfg>.py \
      --preds-a <dump.pkl> --preds-b <dump.pkl> --limit-frames 120 \
      --classes Car --out identity_check.json

  # 3. real arm comparison
  python me_rssm/sanity/analyze_arm_pair.py \
      --config-a <cfg>.py --config-b <cfg>.py \
      --preds-a <dir>/preds_reference.pkl --preds-b <dir>/preds_no_i2r.pkl \
      --ap-a <dir>/ap_reference.json --ap-b <dir>/ap_no_i2r.json \
      --classes Car,Truck,Pedestrian,Cyclist --out pair_no_i2r.json
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from analyze_iou_geometry import (  # noqa: E402
    CLASS_OVERLAP, NEAR_IOU, build_rows, gt_camera_annos_to_lidar, load,
    wrap_angle)

ATTRS = ('z', 'A', 'B', 'h', 'phi')
SUPPORT_EDGES = ((0, 0, 'pts0'), (1, 2, 'pts1_2'), (3, 9, 'pts3_9'),
                 (10, 29, 'pts10_29'), (30, 10 ** 9, 'pts30p'))
RANGE_EDGES = ((0, 20, 'lt20m'), (20, 40, '20_40m'), (40, 1e9, 'gt40m'))
STRATA_CAVEAT = (
    'GT 支持度用 annos.num_points_in_gt（TJ4D 点云为 8 维 4D 雷达点，'
    '~2.5k 点/帧，见 .bin 字节数）；分层在阵上预登记，不看 AP 选层。'
    'TP/FN 判定用 best-IoU 同类匹配（与 §110.3 同一代理），'
    '不是评测器的按分数贪心指派；因此绝对 TP/FN 数与 AP 不完全等价，'
    '配对差值仍是同一代理下的同口径比较。')


def parse_args():
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--preds-a', default=None)
    p.add_argument('--preds-b', default=None)
    p.add_argument('--config-a', required=True)
    p.add_argument('--config-b', default=None)
    p.add_argument('--ap-a', default=None)
    p.add_argument('--ap-b', default=None)
    p.add_argument('--classes', default='Car')
    p.add_argument('--limit-frames', type=int, default=0)
    p.add_argument('--strata-only', action='store_true')
    p.add_argument('--out', default=None)
    return p.parse_args()


# ---------------------------------------------------------------------------
# strata helpers
# ---------------------------------------------------------------------------
def bucket(value, edges):
    for lo, hi, name in edges:
        if lo <= value <= hi:
            return name
    return edges[-1][2]


def gt_table(infos):
    """Per-GT rows from the val infos: class, radar support, camera-frame range."""
    out = []
    for f, info in enumerate(infos):
        annos = info['annos']
        names = np.asarray(annos['name'])
        npts = np.asarray(annos['num_points_in_gt'])
        loc = np.asarray(annos['location'], dtype=np.float64)
        if names.size != npts.size:
            raise AssertionError('frame %d: name/npts length mismatch' % f)
        for gi in range(names.size):
            rng = float(np.hypot(loc[gi, 0], loc[gi, 2])) if loc.size else float('nan')
            out.append(dict(frame=f, gt=gi, name=str(names[gi]),
                            n_pts=int(npts[gi]), range_m=rng,
                            support_bin=bucket(int(npts[gi]), SUPPORT_EDGES),
                            range_bin=bucket(rng, RANGE_EDGES)))
    return out


def strata_table(gt_rows):
    table = {}
    for r in gt_rows:
        for key in ((r['name'], r['support_bin']),
                    (r['name'], r['support_bin'], r['range_bin'])):
            cell = table.setdefault('|'.join(key), dict(
                cls=key[0], support=key[1],
                range_bin=key[2] if len(key) > 2 else None, n=0))
            cell['n'] += 1
    return table


# ---------------------------------------------------------------------------
# paired analysis
# ---------------------------------------------------------------------------
def err_arrays(dt_canon, gt_canon):
    """|error| per attribute for one matched (dt, gt) canonical pair."""
    return dict(z=abs(dt_canon[2] - gt_canon[2]),
                A=abs(dt_canon[3] - gt_canon[3]),
                B=abs(dt_canon[4] - gt_canon[4]),
                h=abs(dt_canon[5] - gt_canon[5]),
                phi=abs(wrap_angle(dt_canon[6] - gt_canon[6])))


def pair_class(rows_a, rows_b, gt_lookup, class_name, support_table):
    thr = CLASS_OVERLAP[class_name]
    key_a = {(r['frame'], r['gt']): r for r in rows_a}
    key_b = {(r['frame'], r['gt']): r for r in rows_b}
    missing = set(key_a) ^ set(key_b)
    pairs = []
    for key in sorted(set(key_a) & set(key_b)):
        ra, rb = key_a[key], key_b[key]
        g = gt_lookup.get(key)
        if g is None:
            continue
        rec = dict(frame=key[0], gt=key[1], iou3d_a=ra['iou3d'], iou3d_b=rb['iou3d'],
                   bev_a=ra['iou_bev'], bev_b=rb['iou_bev'],
                   n_det_a=ra['dt'] >= 0, n_det_b=rb['dt'] >= 0,
                   n_pts=g['n_pts'], support_bin=g['support_bin'],
                   range_bin=g['range_bin'], range_m=g['range_m'])
        rec['pass_a'] = rec['iou3d_a'] >= thr
        rec['pass_b'] = rec['iou3d_b'] >= thr
        rec['bev_ok_a'] = rec['bev_a'] >= thr
        rec['bev_ok_b'] = rec['bev_b'] >= thr
        rec['near_a'] = rec['iou3d_a'] < NEAR_IOU
        if rec['n_det_a'] and rec['n_det_b'] and ra['dt_canon'] is not None \
                and rb['dt_canon'] is not None:
            ea = err_arrays(ra['dt_canon'], ra['gt_canon'])
            eb = err_arrays(rb['dt_canon'], rb['gt_canon'])
            rec['err_a'] = {k: float(v) for k, v in ea.items()}
            rec['err_b'] = {k: float(v) for k, v in eb.items()}
            rec['d_abs'] = {k: float(eb[k] - ea[k]) for k in ATTRS}
        pairs.append(rec)
    support = support_table.get(class_name, {})
    return dict(threshold=thr, n_pairs=len(pairs), n_key_mismatch=len(missing),
                switches=switch_counts(pairs),
                bev_ok_3d_fail=bev_census(pairs),
                err_delta_all=err_delta_summary([p for p in pairs if 'd_abs' in p]),
                err_delta_near_bev_ok=err_delta_summary(
                    [p for p in pairs if 'd_abs' in p and p['near_a'] and p['bev_ok_a']]),
                by_support=strata_breakdown(pairs, 'support_bin', support),
                by_range=strata_breakdown(pairs, 'range_bin'),
                caveat=STRATA_CAVEAT)


def switch_counts(pairs):
    out = dict(n=len(pairs), both_pass=0, both_fail=0, tp_to_fn=0, fn_to_tp=0)
    for p in pairs:
        if p['pass_a'] and p['pass_b']:
            out['both_pass'] += 1
        elif not p['pass_a'] and not p['pass_b']:
            out['both_fail'] += 1
        elif p['pass_a'] and not p['pass_b']:
            out['tp_to_fn'] += 1
        else:
            out['fn_to_tp'] += 1
    out['net'] = out['fn_to_tp'] - out['tp_to_fn']
    return out


def bev_census(pairs):
    n_a = sum(1 for p in pairs if p['bev_ok_a'] and not p['pass_a'])
    n_b = sum(1 for p in pairs if p['bev_ok_b'] and not p['pass_b'])
    repaired = sum(1 for p in pairs
                   if p['bev_ok_a'] and not p['pass_a'] and p['pass_b'])
    lost = sum(1 for p in pairs
               if p['bev_ok_b'] and not p['pass_b'] and p['pass_a'])
    return dict(arm_a=n_a, arm_b=n_b, repaired_by_b=repaired, lost_by_b=lost)


def err_delta_summary(pairs):
    if not pairs:
        return dict(n=0)
    out = dict(n=len(pairs),
               mean_abs_a={}, mean_abs_b={}, median_d_abs={},
               improved={}, worsened={}, tied={}, max_abs_delta=None)
    for k in ATTRS:
        da = np.array([p['err_a'][k] for p in pairs])
        db = np.array([p['err_b'][k] for p in pairs])
        d = np.array([p['d_abs'][k] for p in pairs])
        out['mean_abs_a'][k] = float(da.mean())
        out['mean_abs_b'][k] = float(db.mean())
        out['median_d_abs'][k] = float(np.median(d))
        out['improved'][k] = int((d < -1e-9).sum())
        out['worsened'][k] = int((d > 1e-9).sum())
        out['tied'][k] = int((np.abs(d) <= 1e-9).sum())
    out['max_abs_delta'] = float(max(abs(p['d_abs'][k]) for p in pairs for k in ATTRS))
    return out


def strata_breakdown(pairs, field, support_filter=None):
    out = {}
    for p in pairs:
        if support_filter is not None:
            lo_hi = {'pts0': (0, 0), 'pts1_2': (1, 2), 'pts3_9': (3, 9),
                     'pts10_29': (10, 29), 'pts30p': (30, 10 ** 9)}[p['support_bin']]
            if not (lo_hi[0] <= p['n_pts'] <= lo_hi[1]):
                continue
        cell = out.setdefault(p[field], dict(n=0, both_pass=0, tp_to_fn=0,
                                             fn_to_tp=0, n_with_det=0,
                                             sum_d_abs={k: 0.0 for k in ATTRS}))
        cell['n'] += 1
        if p['pass_a'] and p['pass_b']:
            cell['both_pass'] += 1
        elif p['pass_a']:
            cell['tp_to_fn'] += 1
        elif p['pass_b']:
            cell['fn_to_tp'] += 1
        if 'd_abs' in p:
            cell['n_with_det'] += 1
            for k in ATTRS:
                cell['sum_d_abs'][k] += p['d_abs'][k]
    for cell in out.values():
        n = cell['n_with_det']
        cell['mean_d_abs'] = ({k: cell['sum_d_abs'][k] / n for k in ATTRS}
                              if n else None)
        del cell['sum_d_abs']
    return out


def ap_echo(path_a, path_b):
    if not (path_a and path_b):
        return None
    a = json.load(open(path_a))
    b = json.load(open(path_b))
    keys = sorted(k for k in a if 'KITTI' in k and 'moderate' in k)
    return {k: dict(a=a.get(k), b=b.get(k),
                    delta=(None if not isinstance(a.get(k), (int, float))
                           else b.get(k, float('nan')) - a[k]))
            for k in keys if isinstance(a.get(k), (int, float))}


def main():
    args = parse_args()
    classes = [c.strip() for c in args.classes.split(',') if c.strip()]
    out = dict(sources=dict(preds_a=os.path.abspath(args.preds_a) if args.preds_a else None,
                            preds_b=os.path.abspath(args.preds_b) if args.preds_b else None,
                            config_a=os.path.abspath(args.config_a),
                            config_b=os.path.abspath(args.config_b or args.config_a),
                            limit_frames=args.limit_frames or None),
               caveat=STRATA_CAVEAT)

    if args.strata_only:
        from mmcv import Config
        from mmdet3d.datasets import build_dataset
        try:
            from mmdet.utils import compat_cfg
        except ImportError:  # pragma: no cover
            from mmdet3d.utils import compat_cfg
        dataset = build_dataset(compat_cfg(Config.fromfile(args.config_a)).data.val)
        gt_rows = gt_table(dataset.data_infos)
        out['strata'] = strata_table(gt_rows)
        out['n_gt'] = len(gt_rows)
        print('[strata] %d GTs over %d val frames' % (len(gt_rows), len(dataset.data_infos)))
        print('| class | support | n |')
        for key, cell in sorted(out['strata'].items()):
            if cell['range_bin'] is None:
                print('| %s | %s | %d |' % (cell['cls'], cell['support'], cell['n']))
        if args.out:
            json.dump(out, open(args.out, 'w'), indent=2, sort_keys=True, default=float)
            print('[json] %s' % args.out)
        return 0

    if not (args.preds_a and args.preds_b):
        raise SystemExit('--preds-a and --preds-b are required unless --strata-only')
    identity = (os.path.abspath(args.preds_a) == os.path.abspath(args.preds_b)
                and os.path.abspath(args.config_a) == os.path.abspath(args.config_b or args.config_a))
    out['identity_self_check'] = identity

    ds_a, dt_a, gt_a, dt_lidar_a, conv_a = load(args.config_a, args.preds_a, args.limit_frames)
    if identity:
        out['verify_conversion_replica_max_abs'] = conv_a
        ds_b, dt_b, gt_b, dt_lidar_b = ds_a, dt_a, gt_a, dt_lidar_a
    else:
        ds_b, dt_b, gt_b, dt_lidar_b, _ = load(args.config_b or args.config_a,
                                               args.preds_b, args.limit_frames)
    if len(gt_a) != len(gt_b):
        raise AssertionError('frame count mismatch: %d vs %d' % (len(gt_a), len(gt_b)))
    gt_lookup = {}
    for r in gt_table(ds_a.data_infos[:len(gt_a)]):
        gt_lookup[(r['frame'], r['gt'])] = r
    gt_lidar = gt_camera_annos_to_lidar(gt_a, ds_a.data_infos)
    support_by_class = {}
    for r in gt_lookup.values():
        cell = support_by_class.setdefault(r['name'], {}).setdefault(r['support_bin'], 0)
        support_by_class[r['name']][r['support_bin']] = cell + 1

    out['by_class'] = {}
    failures = []
    for cls in classes:
        rows_a, _, _ = build_rows(ds_a, gt_a, dt_a, dt_lidar_a, gt_lidar, cls)
        if identity:
            rows_b = rows_a
        else:
            rows_b, _, _ = build_rows(ds_b, gt_b, dt_b, dt_lidar_b, gt_lidar, cls)
        res = pair_class(rows_a, rows_b, gt_lookup, cls, support_by_class)
        out['by_class'][cls] = res
        sw = res['switches']
        print('| %-10s | n=%4d | both_pass %4d | both_fail %4d | A->fail %3d | B->pass %3d | net %+d |'
              % (cls, sw['n'], sw['both_pass'], sw['both_fail'],
                 sw['tp_to_fn'], sw['fn_to_tp'], sw['net']))
        bc = res['bev_ok_3d_fail']
        print('|   bev-ok&3d-fail: A %d -> B %d (repaired %d, lost %d) | key mismatch %d |'
              % (bc['arm_a'], bc['arm_b'], bc['repaired_by_b'], bc['lost_by_b'],
                 res['n_key_mismatch']))
        if identity:
            if res['n_key_mismatch'] or sw['tp_to_fn'] or sw['fn_to_tp']:
                failures.append('%s: non-diagonal switch matrix' % cls)
            for blk in ('err_delta_all', 'err_delta_near_bev_ok'):
                d = res[blk]
                if d.get('n') and d.get('max_abs_delta', 0.0) > 0.0:
                    failures.append('%s/%s: max|delta|=%.3g' % (cls, blk, d['max_abs_delta']))
    out['ap_echo'] = ap_echo(args.ap_a, args.ap_b)
    if identity:
        out['identity_verdict'] = ('PASS' if not failures else 'FAIL: ' + '; '.join(failures))
        print('[identity] %s' % out['identity_verdict'])
    if args.out:
        json.dump(out, open(args.out, 'w'), indent=2, sort_keys=True, default=float)
        print('[json] %s' % args.out)
    if identity and failures:
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
