#!/usr/bin/env python3
"""Frozen WM-2 latent prediction probe (preregistered M2-1).

The probe replays val sequences through the compact action-conditioned RSSM,
captures the one-step prediction generated at frame t, and compares it with

    target     mu_q(t+1)
    rival      persistence mu_q(t)

on a sequence-disjoint calibration/evaluation split. It is read-only and does
not change model weights.
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PASS_GAP = 0.02
PASS_WIN = 0.55
PARTIAL_GAP_ABS = 0.02
PARTIAL_WIN = 0.50
PARTIAL_RMSE_RATIO = 1.10


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--num-samples', type=int, default=128)
    parser.add_argument('--calibration-count', type=int, default=64)
    parser.add_argument('--workers', type=int, default=1)
    return parser.parse_args()


def decide_verdict(gap, win, raw_rmse_ratio):
    if gap > PASS_GAP and win >= PASS_WIN:
        return 'PASS'
    if (abs(gap) <= PARTIAL_GAP_ABS and win >= PARTIAL_WIN
            and raw_rmse_ratio <= PARTIAL_RMSE_RATIO):
        return 'PARTIAL'
    return 'FAIL'


def _checkpoint_safe_skip_keys():
    return frozenset({
        'cross_attention.offset_bounds',
        'cross_attention.z_refs',
        'cross_attention._pos_enc',
        'proposal_layer_former.ce_loss.pos_weight',
        'rangeview_foreground.ce_loss.pos_weight',
    })


def main():
    args = parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('3', '4', '5', '6', '7'):
        raise SystemExit(
            'set CUDA_VISIBLE_DEVICES to one of 3,4,5,6,7 for this probe')
    if args.num_samples < 2 * args.calibration_count:
        raise SystemExit('num-samples must be at least 2 * calibration-count')

    import training_old_version
    training_old_version.use_old_version()

    import mmcv
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    from me_rssm.sanity.probe_history_necessity import fingerprint
    from me_rssm.sanity.probe_prior_prediction import (
        IndexSubset,
        affine_calibration,
        calibration_split,
        explained_variance,
        mean_map,
        win_rate,
    )

    raw_cfg = Config.fromfile(args.config)
    raw_workers = raw_cfg.data.get('val', {}).get(
        'workers_per_gpu', raw_cfg.data.get('workers_per_gpu', 2))
    cfg = compat_cfg(raw_cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    total = len(dataset)
    step = max(1, total // args.num_samples)
    seeds = list(range(0, total, step))[:args.num_samples]
    keep = set(range(len(seeds)))
    print('[subset] %d/%d val sequences' % (len(seeds), total))

    cfg.model.meta_info = dict(
        project_name=Path(args.config).stem,
        figures_path='/tmp/wm2_compact_predict_figures',
    )
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    state = checkpoint.get('state_dict', checkpoint)
    state = {
        ('.'.join(key.split('.')[1:]) if key.startswith('module.') else key):
        value for key, value in state.items()
    }
    load_result = model.load_state_dict(state, strict=False)
    if load_result.missing_keys:
        raise SystemExit(
            'checkpoint is missing learned keys: %s'
            % sorted(load_result.missing_keys))
    safe_skip = _checkpoint_safe_skip_keys()
    extra = set(load_result.unexpected_keys) - safe_skip
    if extra:
        raise SystemExit('unsafe unexpected checkpoint keys: %s' % sorted(extra))

    model.CLASSES = dataset.CLASSES
    model.eval()
    parallel = MMDataParallel(model, device_ids=[0])
    parallel.cuda(0).eval()
    fusion = model.temporal_fusion
    if not hasattr(fusion, '_pending_prediction'):
        raise SystemExit('checkpoint/config is not a WM-2 compact model')

    state_sha_before = fingerprint(model.state_dict())
    records = {}
    book = {'frame': 0, 'offset': 0}
    original_forward = fusion.forward

    def forward_wrapped(feat, **kwargs):
        result = original_forward(feat, **kwargs)
        batch = feat.shape[0]
        mu_q = fusion._last_mu_q
        mu_p = fusion._last_mu_p
        future = fusion._pending_prediction
        future_valid = fusion._pending_valid
        if mu_q is None or mu_p is None or future is None:
            raise RuntimeError('WM-2 fusion did not expose probe tensors')
        for batch_index in range(batch):
            index = book['offset'] + batch_index
            if index not in keep:
                continue
            records.setdefault(index, {})[book['frame']] = {
                'mu_q': mu_q[batch_index].detach().float().cpu(),
                'mu_p': mu_p[batch_index].detach().float().cpu(),
                'future_pred': future[batch_index].detach().float().cpu(),
                'future_valid': bool(future_valid[batch_index].item()),
            }
        book['frame'] += 1
        return result

    fusion.forward = forward_wrapped
    loader = build_dataloader(
        IndexSubset(dataset, seeds),
        samples_per_gpu=1,
        workers_per_gpu=args.workers or raw_workers,
        dist=False,
        shuffle=False,
        seed=0,
    )
    started = time.time()
    batch_offset = 0
    try:
        for data in loader:
            book['offset'] = batch_offset
            book['frame'] = 0
            with torch.no_grad():
                results = parallel(return_loss=False, rescale=True, **data)
            batch_offset += len(results)
    finally:
        fusion.forward = original_forward

    state_sha_after = fingerprint(model.state_dict())
    if state_sha_before != state_sha_after:
        raise SystemExit('probe mutated model weights')

    usable = []
    for index, frames in records.items():
        if any(t + 1 in frames for t in frames):
            usable.append(index)
    usable.sort()
    if len(usable) < 2 * args.calibration_count:
        raise SystemExit(
            'need at least %d usable sequences, got %d'
            % (2 * args.calibration_count, len(usable)))
    calibration, evaluation = calibration_split(
        usable, args.calibration_count)

    def sequence_pairs(indices):
        prior, rival, target = [], [], []
        for index in indices:
            frames = records[index]
            for frame in sorted(frames):
                if frame + 1 not in frames:
                    continue
                entry = frames[frame]
                if not entry['future_valid']:
                    continue
                prior.append(entry['future_pred'])
                rival.append(entry['mu_q'])
                target.append(frames[frame + 1]['mu_q'])
        return prior, rival, target

    cal_prior, cal_rival, cal_target = sequence_pairs(calibration)
    ev_prior, ev_rival, ev_target = sequence_pairs(evaluation)
    if not cal_prior or not ev_prior:
        raise SystemExit('empty calibration or evaluation pairs')

    cal_prior = torch.stack(cal_prior).double()
    cal_rival = torch.stack(cal_rival).double()
    cal_target = torch.stack(cal_target).double()
    ev_prior = torch.stack(ev_prior).double()
    ev_rival = torch.stack(ev_rival).double()
    ev_target = torch.stack(ev_target).double()

    target_mean = mean_map(cal_target)
    prior_mean = mean_map(cal_prior)
    rival_mean = mean_map(cal_rival)
    prior_r2 = explained_variance(
        ev_prior, ev_target, prior_mean, target_mean)
    rival_r2 = explained_variance(
        ev_rival, ev_target, rival_mean, target_mean)
    gap = prior_r2 - rival_r2
    element_win = win_rate(
        ev_prior, ev_target, ev_rival, prior_mean, target_mean, rival_mean)
    prior_rmse = (ev_prior - ev_target).square().mean().sqrt()
    rival_rmse = (ev_rival - ev_target).square().mean().sqrt()
    raw_rmse_ratio = float(prior_rmse / rival_rmse.clamp_min(1e-30))

    prior_gain, prior_offset = affine_calibration(cal_prior, cal_target)
    rival_gain, rival_offset = affine_calibration(cal_rival, cal_target)
    cal_prior_eval = prior_gain * ev_prior + prior_offset
    cal_rival_eval = rival_gain * ev_rival + rival_offset
    cal_prior_mean = prior_gain * prior_mean + prior_offset
    cal_rival_mean = rival_gain * rival_mean + rival_offset
    calibrated_prior_r2 = explained_variance(
        cal_prior_eval, ev_target, cal_prior_mean, target_mean)
    calibrated_rival_r2 = explained_variance(
        cal_rival_eval, ev_target, cal_rival_mean, target_mean)
    calibrated_gap = calibrated_prior_r2 - calibrated_rival_r2
    calibrated_prior_rmse = (
        cal_prior_eval - ev_target).square().mean().sqrt()
    calibrated_rival_rmse = (
        cal_rival_eval - ev_target).square().mean().sqrt()
    calibrated_rmse_ratio = float(
        calibrated_prior_rmse / calibrated_rival_rmse.clamp_min(1e-30))

    verdict = decide_verdict(gap, element_win, raw_rmse_ratio)
    result = {
        'config': os.path.abspath(args.config),
        'checkpoint': os.path.abspath(args.checkpoint),
        'num_samples_requested': args.num_samples,
        'num_samples_processed': len(seeds),
        'num_usable_sequences': len(usable),
        'calibration_sequences': len(calibration),
        'evaluation_sequences': len(evaluation),
        'calibration_pairs': len(cal_prior),
        'evaluation_pairs': len(ev_prior),
        'horizon': 1,
        'target': 'mu_q(t+1)',
        'prior': 'one-step cached prior(h_hat(t+1))',
        'rival': 'persistence mu_q(t)',
        'metrics': {
            'specific_r2_prior': prior_r2,
            'specific_r2_persist': rival_r2,
            'specific_r2_gap': gap,
            'element_win_rate': element_win,
            'raw_rmse_ratio': raw_rmse_ratio,
            'calibrated_specific_r2_prior': calibrated_prior_r2,
            'calibrated_specific_r2_persist': calibrated_rival_r2,
            'calibrated_specific_r2_gap': calibrated_gap,
            'calibrated_rmse_ratio': calibrated_rmse_ratio,
        },
        'thresholds': {
            'pass_gap': PASS_GAP,
            'pass_win': PASS_WIN,
            'partial_gap_abs': PARTIAL_GAP_ABS,
            'partial_win': PARTIAL_WIN,
            'partial_rmse_ratio': PARTIAL_RMSE_RATIO,
        },
        'verdict': verdict,
        'state_sha_before': state_sha_before,
        'state_sha_after': state_sha_after,
        'state_sha_unchanged': state_sha_before == state_sha_after,
        'elapsed_seconds': time.time() - started,
        'progress': len(seeds),
    }
    output = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, 'w') as handle:
        json.dump(result, handle, indent=2)
    mmcv.print_log(json.dumps(result, indent=2), logger='mmdet')
    print('[json]', output)


if __name__ == '__main__':
    main()

