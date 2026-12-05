#!/usr/bin/env python3
"""Read-only probe for the deployable posterior-delta detector readout.

For every consecutive validation pair, this probe captures the model-generated
delta prediction at frame t and the next-frame posterior z_{t+1}.  It reports
the normalized delta error, cosine alignment, and whether the bounded
``z_t + alpha * delta_hat`` blend is closer to the oracle blend than
persistence (zero delta).  No parameters are updated and no detector AP is
claimed by this script.

The validation set is replayed in reverse order so the next sample's posterior
is available from the preceding forward.  Only image_idx-consecutive pairs are
scored; boundaries are counted and skipped.

Usage:
  CUDA_VISIBLE_DEVICES=4 python \
    me_rssm/sanity/probe_posterior_delta_readout.py \
    --config configs/r4det/...posterior_delta_readout_20261031.py \
    --checkpoint /data/lurui/work_dirs/.../epoch_8.pth \
    --out-dir /data/lurui/work_dirs/.../delta_probe_ep8
"""

import argparse
import inspect
import json
import math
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
from me_rssm.sanity.probe_oracle_future import (  # noqa: E402
    IndexSubset, is_consecutive_pair,
)


class DeltaCaptureState:
    """Capture one current-frame delta and score it against the cached future."""

    def __init__(self, fusion, infos, indices, alpha):
        self.fusion = fusion
        self.infos = infos
        self.indices = indices
        self.alpha = float(alpha)
        self.role = None
        self.batch_offset = 0
        self.current_index = None
        self.future_z = None
        self.pair_available = []
        self.used_future = []
        self.records = []
        self.current_capture = None

    def begin_sample(self):
        self.current_index = self.indices[self.batch_offset]
        self.current_capture = None

    def capture_current(self, feat, out):
        h_t, z_t = out[3], out[4]
        mu_p = self.fusion.prior_mu(h_t)
        delta_hat = self.fusion._delta_predict(h_t, mu_p)
        base_output = feat + self.fusion.output_proj(z_t)
        readout_delta = out[0] - base_output
        self.current_capture = dict(
            z=z_t.detach(),
            delta=delta_hat.detach(),
            readout_delta_rms=float(
                readout_delta.detach().float().square().mean().sqrt()),
        )

    def finish_current(self):
        if self.current_capture is None:
            raise RuntimeError('current delta was not captured')
        pair_ok = is_consecutive_pair(self.infos, self.current_index)
        if pair_ok and self.future_z is not None:
            current = self.current_capture
            record = delta_metrics(
                current['delta'], self.future_z - current['z'],
                self.alpha)
            record.update(
                image_idx=int(
                    self.infos[self.current_index]['image']['image_idx']),
                readout_delta_rms=current['readout_delta_rms'],
            )
            self.records.append(record)
        self.pair_available.append(bool(pair_ok))
        self.used_future.append(bool(pair_ok and self.future_z is not None))
        self.future_z = self.current_capture['z']
        self.current_capture = None

    def summary(self):
        available = np.asarray(self.pair_available, dtype=bool)
        used = np.asarray(self.used_future, dtype=bool)
        if not self.records:
            return dict(
                n_samples=int(available.size),
                pair_available=int(available.sum()),
                pair_fraction=float(available.mean()) if available.size else 0.0,
                future_used=int(used.sum()),
                future_fraction=float(used.mean()) if used.size else 0.0,
                n_scored=0,
            )

        target_sq = sum(r['_target_sq'] for r in self.records)
        pred_err_sq = sum(r['_pred_err_sq'] for r in self.records)
        pred_sq = sum(r['_pred_sq'] for r in self.records)
        elements = sum(r['_elements'] for r in self.records)
        return dict(
            n_samples=int(available.size),
            pair_available=int(available.sum()),
            pair_fraction=float(available.mean()) if available.size else 0.0,
            future_used=int(used.sum()),
            future_fraction=float(used.mean()) if used.size else 0.0,
            n_scored=len(self.records),
            ratio=math.sqrt(pred_err_sq / max(target_sq, 1e-30)),
            target_rms=math.sqrt(target_sq / max(elements, 1)),
            pred_rms=math.sqrt(pred_sq / max(elements, 1)),
            cosine_mean=float(np.mean([r['cosine'] for r in self.records])),
            cosine_median=float(np.median(
                [r['cosine'] for r in self.records])),
            future_win=float(np.mean([
                float(r['future_win']) for r in self.records])),
            readout_delta_rms_mean=float(np.mean([
                r['readout_delta_rms'] for r in self.records])),
        )


def delta_metrics(pred_delta, target_delta, alpha):
    """Return scale-normalized metrics for one predicted posterior delta."""
    if pred_delta.shape != target_delta.shape:
        raise ValueError(
            'prediction/target shape mismatch: %s vs %s'
            % (tuple(pred_delta.shape), tuple(target_delta.shape)))
    if not math.isfinite(float(alpha)) or not 0.0 <= float(alpha) <= 1.0:
        raise ValueError('alpha must be finite and in [0,1]: %r' % alpha)
    pred = pred_delta.detach().float().reshape(-1)
    target = target_delta.detach().float().reshape(-1)
    diff = pred - target
    target_sq = float(target.square().sum())
    pred_err_sq = float(diff.square().sum())
    pred_sq = float(pred.square().sum())
    denom = float(pred.norm() * target.norm())
    cosine = float(torch.dot(pred, target) / denom) if denom > 0 else 0.0
    # alpha cancels from the comparison, but keep it explicit so the reported
    # decision is tied to the registered readout rather than a generic metric.
    future_win = (float(alpha) ** 2) * pred_err_sq < (
        float(alpha) ** 2) * target_sq
    return dict(
        ratio=math.sqrt(pred_err_sq / max(target_sq, 1e-30)),
        cosine=cosine,
        future_win=bool(future_win),
        _target_sq=target_sq,
        _pred_err_sq=pred_err_sq,
        _pred_sq=pred_sq,
        _elements=int(target.numel()),
    )


def public_record(record):
    return {k: v for k, v in record.items() if not k.startswith('_')}


def install_capture_hook(model, state):
    fusion = model.temporal_fusion
    if type(fusion).__name__ != 'PosteriorDeltaReadoutRSSMFusion':
        raise ValueError(
            'probe requires PosteriorDeltaReadoutRSSMFusion, got %s'
            % type(fusion).__name__)
    original_forward = fusion.forward
    original_extract = model.extract_feat
    extract_sig = inspect.signature(original_extract)

    def forward_wrapped(feat, **kwargs):
        out = original_forward(feat, **kwargs)
        if state.role == 'current':
            state.capture_current(feat, out)
        return out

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

    return restore


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--workers', type=int, default=2)
    return parser.parse_args()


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
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=False)
    cfg = compat_cfg(Config.fromfile(args.config))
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

    cfg.model.meta_info = dict(
        project_name=Path(args.config).stem,
        figures_path=str(out_dir / 'figures'))
    (out_dir / 'figures').mkdir(exist_ok=True)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(
        model, args.checkpoint, map_location='cpu', strict=True)
    epoch = checkpoint.get('meta', {}).get('epoch')
    del checkpoint
    model.CLASSES = dataset.CLASSES
    model.eval()
    parallel = MMDataParallel(model, device_ids=[0]).cuda(0).eval()
    aux = model.module if hasattr(model, 'module') else model
    fusion = aux.temporal_fusion
    alpha = float(getattr(fusion, 'delta_alpha'))

    indices = list(range(len(dataset) - 1, -1, -1))
    loader = build_dataloader(
        IndexSubset(dataset, indices), samples_per_gpu=1,
        workers_per_gpu=args.workers, dist=False, shuffle=False, seed=0)
    state = DeltaCaptureState(fusion, infos, indices, alpha)
    state_sha = fingerprint(model.state_dict())
    report = dict(
        status='running',
        scope='posterior-delta prediction quality; no AP claim',
        config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        checkpoint_epoch=epoch,
        cuda_visible_devices=visible,
        n_dataset=len(dataset),
        evaluation_order='reverse',
        alpha=alpha,
        sources={
            str(Path(path).resolve()): sha256_file(path)
            for path in (
                args.config,
                args.checkpoint,
                cfg.data.val.ann_file,
                __file__,
                ROOT / 'mmdet3d/models/detectors/R4Det.py',
                ROOT / 'mmdet3d/models/fusion_layers/rssm_fusion.py',
                ROOT / 'me_rssm/posterior_delta_readout_rssm.py',
            )
        },
    )

    def save_report():
        with open(out_dir / 'report.json', 'w') as handle:
            json.dump(report, handle, indent=2, sort_keys=True)

    restore = install_capture_hook(parallel.module, state)
    started = time.time()
    try:
        for data in loader:
            state.begin_sample()
            with torch.no_grad():
                results = parallel(
                    return_loss=False, rescale=True, **data)
            if len(results) != 1:
                raise AssertionError(
                    'delta probe requires samples_per_gpu=1')
            state.finish_current()
            state.batch_offset += 1
    finally:
        restore()

    if state.batch_offset != len(dataset):
        raise AssertionError('delta probe did not consume every sample')
    if fingerprint(model.state_dict()) != state_sha:
        raise AssertionError('parameters or buffers changed')
    report['seconds'] = time.time() - started
    report['summary'] = state.summary()
    report['records'] = [public_record(r) for r in state.records]
    report['state_sha_unchanged'] = True
    report['status'] = (
        'smoke_complete_no_gate' if args.limit is not None
        else 'full_val_complete')
    save_report()
    print('\n[posterior-delta probe] ' + report['status'])
    for key in ('n_scored', 'ratio', 'cosine_mean', 'future_win',
                'target_rms', 'pred_rms', 'readout_delta_rms_mean'):
        print('  %-24s %s' % (key, report['summary'].get(key)))
    print('[json] ' + str(out_dir / 'report.json'))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
