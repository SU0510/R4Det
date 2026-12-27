#!/usr/bin/env python3
"""Canonical re-scoring of the residual-intervention dumps (docs 104.38).

Why this exists
---------------
The first full battery of ``probe_rssm_residual_intervention.py`` (2026-10-15
16:45-19:0x UTC) called ``training_old_version.use_old_version()`` *inside*
``main()``, i.e. **after** its module-level sibling imports had already pulled in
``mmdet3d.core.bbox.structures.{base_box3d,lidar_box3d,box_3d_mode}``.  Those
three modules snapshot ``training_old_version.get_old_version()`` **at import
time**, so the whole battery ran on the NEW box3d implementation.  Two
consequences were measured (docs 104.38.3):

* the dataloader's GT payload changed -> batch fingerprints differ from the
  stage-0 battery in 507/510 batches, while every prediction array stays
  bit-identical (the model never consumes GT at test time);
* the evaluator's ``convert_valid_bboxes`` (``-pi`` yaw hack / ``limit_yaw`` /
  ``convert_to``) produced different KITTI-format detections -> the reported AP
  moved (ep16 reference: 39.5118 instead of 42.2445).

This tool re-scores the *saved, unmodified* ``predictions.pkl`` dumps in a fresh
process that pins the flag **before any mmdet3d import** -- exactly the call
order the training pipeline uses (``tools/train_vod.py`` lines 3-5).  Nothing
else changes: same config, same
``dataset.evaluate(outputs, **eval_kwargs_from_cfg(cfg, 'bbox'))`` call, same
calibration-disjoint index subsets as the probe used.

Usage
-----
    CUDA_VISIBLE_DEVICES=4 python3 me_rssm/sanity/rescore_residual_intervention.py \
        --config configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py \
        --run-dir /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed1/residual_intervention_ep16
"""

import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

# --- the whole point of this file: pin the legacy flag FIRST -----------------
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import training_old_version  # noqa: E402

training_old_version.use_old_version()

import numpy as np  # noqa: E402
import torch  # noqa: E402  (import order only; no CUDA work happens here)

PRIMARY = 'pts_bbox/KITTI/Overall_3D_moderate'
PER_CLASS = {
    'Car': 'pts_bbox/KITTI/Car_3D_moderate_strict',
    'Truck': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
    'Pedestrian': 'pts_bbox/KITTI/Pedestrian_3D_moderate_loose',
    'Cyclist': 'pts_bbox/KITTI/Cyclist_3D_moderate_loose',
}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--run-dir', required=True,
                        help='probe out-dir (contains report.json + arm dirs)')
    parser.add_argument('--out', default=None,
                        help='canonical report path (default <run-dir>/canonical_report.json)')
    parser.add_argument('--arms', default='all',
                        help="'all' or comma-separated arm names")
    parser.add_argument('--expected', default=None,
                        help='optional canonical_report.json to compare against')
    return parser.parse_args()


def fnv_or_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def legacy_box3d_flags():
    """The three import-time snapshots that decide the box3d implementation."""
    import mmdet3d.core.bbox.structures.base_box3d as base_module
    import mmdet3d.core.bbox.structures.box_3d_mode as mode_module
    import mmdet3d.core.bbox.structures.lidar_box3d as lidar_module
    return dict(
        root=training_old_version.get_old_version(),
        base_box3d=getattr(base_module, 'TRAINING_OLD_VERSION', None),
        lidar_box3d=getattr(lidar_module, 'TRAINING_OLD_VERSION', None),
        box_3d_mode=getattr(mode_module, 'TRAINING_OLD_VERSION', None))


def main():
    args = parse_args()
    run_dir = Path(args.run_dir)
    report_path = run_dir / 'report.json'
    with open(report_path) as handle:
        probe_report = json.load(handle)

    import mmcv
    from mmcv import Config
    from mmdet3d.datasets import build_dataset
    from me_rssm.sanity.eval_dump_c import eval_kwargs_from_cfg
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:  # pragma: no cover
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    flags = legacy_box3d_flags()
    if not all(value is True for value in flags.values()):
        raise SystemExit('box3d legacy flags wrong: %r' % flags)

    cfg = compat_cfg(Config.fromfile(args.config))
    setup_multi_processes(cfg)
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    eval_dataset = build_dataset(cfg.data.val)  # mirrors the probe's subset path
    original_infos = list(dataset.data_infos)
    kwargs = eval_kwargs_from_cfg(cfg, 'bbox')

    plan = probe_report['plan']
    total = int(plan['total'])
    calib = set(int(i) for i in plan['calibration']['indices'])
    eval_indices = [i for i in range(total) if i not in calib]
    full_indices = list(range(total))

    arms = sorted(path.name for path in run_dir.iterdir()
                  if (path / 'predictions.pkl').exists())
    if args.arms != 'all':
        wanted = {arm.strip() for arm in args.arms.split(',') if arm.strip()}
        arms = [arm for arm in arms if arm in wanted]
    if not arms:
        raise SystemExit('no arm dumps found under %s' % run_dir)
    print('[rescore] %d arms, %d eval indices (calib %d), flags=%s'
          % (len(arms), len(eval_indices), len(calib), flags), flush=True)

    out_dir = run_dir / 'canonical'
    out_dir.mkdir(exist_ok=True)
    rows, started = {}, time.time()
    for arm in arms:
        arm_dir = run_dir / arm
        outputs = mmcv.load(str(arm_dir / 'predictions.pkl'))
        in_run = None
        summary_path = arm_dir / 'summary.json'
        if summary_path.exists():
            with open(summary_path) as handle:
                in_run = json.load(handle)
        is_full = (in_run is not None and in_run.get('n') == total)
        if is_full:
            ap = dataset.evaluate(outputs, **kwargs)
        else:
            eval_dataset.data_infos = [original_infos[i] for i in eval_indices]
            ap = eval_dataset.evaluate(outputs, **kwargs)
        with open(out_dir / (arm + '.json'), 'w') as handle:
            json.dump(ap, handle, indent=2, sort_keys=True)
        row = dict(
            n=len(outputs), full_split=bool(is_full),
            canonical_primary=ap.get(PRIMARY),
            canonical_per_class={k: ap.get(v) for k, v in PER_CLASS.items()},
            canonical_3d_easy=ap.get('pts_bbox/KITTI/Overall_3D_easy'),
            canonical_3d_hard=ap.get('pts_bbox/KITTI/Overall_3D_hard'),
            canonical_bev_moderate=ap.get('pts_bbox/KITTI/Overall_BEV_moderate'),
            ap_json=str(out_dir / (arm + '.json')))
        if in_run is not None:
            row['in_run_primary'] = in_run.get('primary_3d_moderate')
            row['in_run_minus_canonical'] = (
                None if row['in_run_primary'] is None
                else row['in_run_primary'] - row['canonical_primary'])
            row['prediction_sha'] = in_run.get('prediction_sha')
        rows[arm] = row
        print('[rescore] %-30s canonical=%s in_run=%s delta=%s'
              % (arm, row['canonical_primary'], row.get('in_run_primary'),
                 row.get('in_run_minus_canonical')), flush=True)

    out_path = Path(args.out) if args.out else run_dir / 'canonical_report.json'
    payload = dict(
        scope='canonical (legacy box3d) re-score of residual-intervention dumps',
        status='complete', config=str(Path(args.config).resolve()),
        run_dir=str(run_dir.resolve()), probe_report_sha=fnv_or_sha(report_path),
        legacy_box3d_flags=flags,
        eval_module_sha=fnv_or_sha(
            ROOT / 'mmdet3d/core/evaluation/kitti_utils/eval.py'),
        dataset_module_sha=fnv_or_sha(ROOT / 'mmdet3d/datasets/TJ4D_dataset.py'),
        eval_indices_count=len(eval_indices), total=total,
        seconds=time.time() - started, arms=rows)
    with open(out_path, 'w') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
    print('[rescore] report -> %s' % out_path, flush=True)

    if args.expected:
        with open(args.expected) as handle:
            expected = json.load(handle)
        diff = []
        for arm, row in expected['arms'].items():
            mine = rows.get(arm)
            if mine is None:
                diff.append((arm, 'missing', None)); continue
            for key in ('canonical_primary', 'full_split', 'n'):
                if mine[key] != row[key]:
                    diff.append((arm, key, (row[key], mine[key])))
        print('[rescore] vs expected: %s' % ('IDENTICAL' if not diff else diff))
        if diff:
            raise SystemExit(2)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
