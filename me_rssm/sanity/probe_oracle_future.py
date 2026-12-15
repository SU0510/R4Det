#!/usr/bin/env python3
"""A-4: measure the AP ceiling of an oracle future posterior.

Read-only counterfactual.  For each validation sequence i, the deployed
detector at current frame i uses z_i.  The oracle arm replaces that z with the
posterior mean z_{i+1} from the immediately following sequence, while keeping
the current frame's BEV feature and current-frame detection target unchanged.

This is intentionally non-deployable: it asks whether future latent information
would help the detector at all.  It is not a predictor and cannot be reported
as model performance.

The validation sequences are evaluated in reverse order.  Sample i+1 is
therefore processed immediately before sample i; its posterior is cached for
one step.  Only pairs with consecutive image_idx are substituted.  Scene
boundaries fall back to the deployed z and are counted in the report.

Usage:
  CUDA_VISIBLE_DEVICES=4 python me_rssm/sanity/probe_oracle_future.py \
    --config configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py \
    --checkpoint /data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/epoch_24.pth \
    --out-dir /data/lurui/work_dirs/oracle_future_a4_seed0_20261031

Smoke:
  ... --limit 8
"""

import argparse
import inspect
import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from me_rssm.sanity.probe_history_necessity import (  # noqa: E402
    fingerprint, sha256_file,
)

PRIMARY = 'pts_bbox/KITTI/Overall_3D_moderate'
PER_CLASS = {
    'Car': 'pts_bbox/KITTI/Car_3D_moderate_strict',
    'Truck': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
    'Pedestrian': 'pts_bbox/KITTI/Pedestrian_3D_moderate_loose',
    'Cyclist': 'pts_bbox/KITTI/Cyclist_3D_moderate_loose',
}


class IndexSubset(torch.utils.data.Dataset):
    """Keep the inner dataset's history construction while changing order."""

    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)
        self.CLASSES = dataset.CLASSES
        self.flag = np.zeros(len(self.indices), dtype=np.uint8)
        self.test_mode = getattr(dataset, 'test_mode', True)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--limit', type=int,
                        help='prefix smoke; deliberately skips AP')
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--mode', choices=('both', 'reference', 'future'),
                        default='both')
    parser.add_argument('--alpha', type=float, default=1.0,
                        help='future latent interpolation weight')
    return parser.parse_args()


def image_index(info):
    return int(info['image']['image_idx'])


def is_consecutive_pair(infos, index):
    """Return true iff index+1 is the next captured frame."""
    if index < 0 or index + 1 >= len(infos):
        return False
    return image_index(infos[index + 1]) - image_index(infos[index]) == 1


def interpolate_future_z(current_z, future_z, alpha):
    """Blend the current posterior towards its next-frame posterior."""
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError('alpha must be in [0,1]: %r' % alpha)
    if current_z.shape != future_z.shape:
        raise ValueError(
            'current/future z shape mismatch: %s vs %s'
            % (tuple(current_z.shape), tuple(future_z.shape)))
    return (1.0 - float(alpha)) * current_z + float(alpha) * future_z


class OracleState:
    """One-sample future-z cache and counterfactual bookkeeping."""

    def __init__(self, mode, infos, indices, alpha=1.0):
        if mode not in ('reference', 'future'):
            raise ValueError('bad mode: ' + mode)
        if not 0.0 <= float(alpha) <= 1.0:
            raise ValueError('alpha must be in [0,1]: %r' % alpha)
        self.mode = mode
        self.alpha = float(alpha)
        self.infos = infos
        self.indices = indices
        self.role = None
        self.batch_offset = 0
        self.current_index = None
        self.future_z = None
        self.used_future = []
        self.pair_available = []
        self.oracle_feature_delta = []

    def begin_sample(self):
        self.current_index = self.indices[self.batch_offset]

    def finish_current(self, feat, out):
        pair_ok = is_consecutive_pair(self.infos, self.current_index)
        use_future = (
            self.mode == 'future' and pair_ok and self.future_z is not None)
        next_out = out
        if use_future:
            current_z = out[4]
            blend_z = interpolate_future_z(
                current_z, self.future_z, self.alpha)
            oracle_feat = feat + self.fusion.output_proj(blend_z)
            next_out = (oracle_feat,) + out[1:]
            self.oracle_feature_delta.append(float(
                (oracle_feat - out[0]).detach().float().square().mean().sqrt()))
        self.pair_available.append(bool(pair_ok))
        self.used_future.append(bool(use_future))
        # The next reverse-order sample is index-1; this is its future z.
        self.future_z = out[4].detach().clone()
        return next_out

    def summary(self):
        used = np.asarray(self.used_future, dtype=bool)
        avail = np.asarray(self.pair_available, dtype=bool)
        delta = np.asarray(self.oracle_feature_delta, dtype=np.float64)
        return dict(
            n_samples=int(used.size),
            pair_available=int(avail.sum()),
            pair_fraction=float(avail.mean()) if avail.size else 0.0,
            future_used=int(used.sum()),
            future_fraction=float(used.mean()) if used.size else 0.0,
            oracle_feature_delta_mean=(
                float(delta.mean()) if delta.size else None),
            oracle_feature_delta_median=(
                float(np.median(delta)) if delta.size else None),
        )


def install_oracle_hook(model, mode, infos, indices, alpha=1.0):
    fusion = model.temporal_fusion
    if type(fusion).__name__ != 'MotionAlignedRSSMFusion':
        raise ValueError(
            'A-4 is fixed to standard MotionAlignedRSSMFusion, got %s'
            % type(fusion).__name__)
    if not hasattr(fusion, 'output_proj'):
        raise ValueError('fusion has no output_proj')
    state = OracleState(mode, infos, indices, alpha=alpha)
    state.fusion = fusion
    original_forward = fusion.forward
    original_extract = model.extract_feat
    extract_sig = inspect.signature(original_extract)

    def forward_wrapped(feat, **kwargs):
        if state.role != 'current':
            return original_forward(feat, **kwargs)
        out = original_forward(feat, **kwargs)
        return state.finish_current(feat, out)

    def extract_wrapped(*args, **kwargs):
        bound = extract_sig.bind(*args, **kwargs)
        bound.apply_defaults()
        state.role = (
            'current' if bound.arguments['feat_or_dict'] == 1 else 'history')
        try:
            return original_extract(*args, **kwargs)
        finally:
            state.role = None

    fusion.forward = forward_wrapped
    model.extract_feat = extract_wrapped

    def restore():
        if 'forward' in fusion.__dict__:
            del fusion.__dict__['forward']
        if 'extract_feat' in model.__dict__:
            del model.__dict__['extract_feat']

    return state, restore


def main():
    args = parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('4', '5', '6', '7'):
        raise SystemExit(
            'set CUDA_VISIBLE_DEVICES to exactly one of 4,5,6,7')
    if not torch.cuda.is_available():
        raise SystemExit('CUDA unavailable')

    import training_old_version
    training_old_version.use_old_version()
    import mmcv
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    from me_rssm.sanity.eval_dump_c import eval_kwargs_from_cfg
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)

    raw_cfg = Config.fromfile(args.config)
    workers = args.workers
    cfg = compat_cfg(raw_cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    infos = dataset.data_infos
    if args.limit is not None:
        dataset.data_infos = dataset.data_infos[:args.limit]
        infos = dataset.data_infos
    if not len(dataset):
        raise ValueError('empty validation dataset')

    cfg.model.meta_info = dict(project_name=Path(args.config).stem,
                               figures_path=str(out_dir / 'figures'))
    (out_dir / 'figures').mkdir(exist_ok=True)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(
        model, args.checkpoint, map_location='cpu', strict=True)
    epoch = checkpoint.get('meta', {}).get('epoch')
    del checkpoint
    model.CLASSES = dataset.CLASSES
    model.eval()
    parallel = MMDataParallel(model, device_ids=[0])
    parallel.cuda(0).eval()

    indices = list(range(len(dataset) - 1, -1, -1))
    loader_dataset = IndexSubset(dataset, indices)
    loader = build_dataloader(
        loader_dataset, samples_per_gpu=1, workers_per_gpu=workers,
        dist=False, shuffle=False, seed=0)

    sources = [args.config, args.checkpoint, cfg.data.val.ann_file,
               __file__, ROOT / 'mmdet3d/models/detectors/R4Det.py',
               ROOT / 'mmdet3d/models/fusion_layers/rssm_fusion.py',
               ROOT / 'mmdet3d/models/dense_heads/anchor3d_head.py',
               ROOT / 'me_rssm/sanity/probe_history_necessity.py']
    state_sha = fingerprint(model.state_dict())
    report = dict(
        status='running', scope='A-4 oracle future posterior ceiling',
        config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        checkpoint_epoch=epoch, cuda_visible_devices=visible,
        limit=args.limit, samples_per_gpu=1,
        n_dataset=len(dataset), evaluation_order='reverse',
        primary=PRIMARY, alpha=args.alpha, requested_mode=args.mode,
        arms=dict(),
        sources={str(Path(p).resolve()): sha256_file(p) for p in sources},
    )

    def save_report():
        with open(out_dir / 'report.json', 'w') as handle:
            json.dump(report, handle, indent=2, sort_keys=True)

    try:
        modes = ('reference', 'future') if args.mode == 'both' else (args.mode,)
        for mode in modes:
            state, restore = install_oracle_hook(
                model, mode, infos, indices, alpha=args.alpha)
            outputs = []
            started = time.time()
            try:
                for data in loader:
                    state.begin_sample()
                    with torch.no_grad():
                        results = parallel(
                            return_loss=False, rescale=True, **data)
                    outputs.extend(results)
                    state.batch_offset += len(results)
            finally:
                restore()
            if len(outputs) != len(dataset):
                raise AssertionError('prediction/dataset length mismatch')
            if fingerprint(model.state_dict()) != state_sha:
                raise AssertionError('parameters or buffers changed')
            restored = [None] * len(dataset)
            for original_index, result in zip(indices, outputs):
                restored[original_index] = result
            row = dict(
                mode=mode, seconds=time.time() - started,
                n=len(outputs), state=state.summary(),
                primary_3d_moderate=None, per_class=None, ap=None)
            if args.limit is None:
                ap = dataset.evaluate(
                    restored, **eval_kwargs_from_cfg(cfg, 'bbox'))
                row['ap'] = ap
                row['primary_3d_moderate'] = ap.get(PRIMARY)
                row['per_class'] = {k: ap.get(v) for k, v in PER_CLASS.items()}
                with open(out_dir / (mode + '_ap.json'), 'w') as handle:
                    json.dump(ap, handle, indent=2, sort_keys=True)
            mmcv.dump(restored, str(out_dir / (mode + '_predictions.pkl')))
            report['arms'][mode] = row
            save_report()
            del outputs, restored
            torch.cuda.empty_cache()
        if args.limit is None and 'reference' in report['arms'] \
                and 'future' in report['arms']:
            ref = report['arms']['reference']['ap']
            fut = report['arms']['future']['ap']
            deltas = {}
            for key, value in ref.items():
                if isinstance(value, (int, float)) and \
                        isinstance(fut.get(key), (int, float)):
                    deltas[key] = fut[key] - value
            deltas['--primary--'] = (
                report['arms']['future']['primary_3d_moderate']
                - report['arms']['reference']['primary_3d_moderate'])
            report['ap_delta_future_minus_reference'] = deltas
        report['status'] = (
            'smoke_complete_no_ap' if args.limit is not None
            else 'full_val_complete')
        report['state_sha_unchanged'] = (
            fingerprint(model.state_dict()) == state_sha)
        save_report()
    except BaseException as error:
        report['status'] = 'failed'
        report['error'] = type(error).__name__ + ': ' + str(error)
        save_report()
        raise

    print('\n[A-4 oracle future] ' + report['status'])
    for mode in ('reference', 'future'):
        if mode not in report['arms']:
            continue
        row = report['arms'][mode]
        print('  %-9s 3D_mod=%s  state=%s' % (
            mode,
            'n/a' if row['primary_3d_moderate'] is None
            else format(row['primary_3d_moderate'], '.4f'),
            row['state']))
    if 'ap_delta_future_minus_reference' in report:
        print('  delta primary = %+.4f' % report[
            'ap_delta_future_minus_reference']['--primary--'])
    print('[json] ' + str(out_dir / 'report.json'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
