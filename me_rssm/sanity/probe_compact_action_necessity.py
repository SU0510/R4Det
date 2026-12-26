#!/usr/bin/env python3
"""WM-2 P4: counterfactual action-necessity probe.

Run the frozen ep8 WM-2 model three times over the same validation sequences:
actual lagged Doppler action, zero action, and cross-sequence shuffled action.
All three forecasts are scored against the same actual-pass target.

Preregistration: docs/wm2_p4_action_necessity_prereg_20261103.md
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--num-samples', type=int, default=129)
    parser.add_argument('--calibration-count', type=int, default=64)
    parser.add_argument('--workers', type=int, default=1)
    return parser.parse_args()


def _verdict(actual, zero, shuffled):
    gap_zero = actual['specific_r2_gap'] - zero['specific_r2_gap']
    gap_shuffle = (
        actual['specific_r2_gap'] - shuffled['specific_r2_gap'])
    win_zero = actual['element_win_rate'] - zero['element_win_rate']
    win_shuffle = (
        actual['element_win_rate'] - shuffled['element_win_rate'])
    lower_rmse = (
        actual['raw_rmse_ratio'] < zero['raw_rmse_ratio']
        and actual['raw_rmse_ratio'] < shuffled['raw_rmse_ratio'])
    if (gap_zero >= 0.03 and gap_shuffle >= 0.03
            and win_zero >= 0.02 and win_shuffle >= 0.02 and lower_rmse):
        return 'ACTION_NECESSARY'
    if (gap_zero >= 0.02 or gap_shuffle >= 0.02
            or win_zero >= 0.02 or win_shuffle >= 0.02):
        return 'ACTION_WEAK'
    return 'ACTION_NOT_NECESSARY'


def main():
    args = parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('3', '4', '5', '6', '7'):
        raise SystemExit(
            'set CUDA_VISIBLE_DEVICES to one of 3,4,5,6,7 for this probe')

    from me_rssm.sanity.probe_history_necessity import (
        fingerprint, sha256_file)
    from me_rssm.sanity.probe_prior_prediction import (
        IndexSubset,
        affine_calibration,
        calibration_split,
        explained_variance,
        mean_map,
        win_rate,
    )
    from me_rssm.sanity.probe_compact_world_prediction import (
        _checkpoint_safe_skip_keys,
    )

    import training_old_version
    training_old_version.use_old_version()
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg, setup_multi_processes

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
        figures_path='/tmp/wm2_action_necessity_figures',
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
    extra = set(load_result.unexpected_keys) - _checkpoint_safe_skip_keys()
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
    sources = {str(Path(path).resolve()): sha256_file(path)
               for path in (args.config, args.checkpoint, __file__)}
    loader = build_dataloader(
        IndexSubset(dataset, seeds),
        samples_per_gpu=1,
        workers_per_gpu=args.workers or raw_workers,
        dist=False,
        shuffle=False,
        seed=0,
    )
    original_forward = fusion.forward
    original_action = fusion._current_action
    actual_actions = {}
    action_solved = []
    action_measured = []
    book = {'frame': 0, 'offset': 0, 'mode': 'actual',
            'current_solved': None, 'current_measured': None}

    def actual_action_recorder(feat, velocity=None):
        result = original_action(feat, velocity=velocity)
        book['current_solved'] = result[1]
        book['current_measured'] = result[2]
        return result

    donor_map = {
        seed: seeds[(index + 1) % len(seeds)]
        for index, seed in enumerate(seeds)
    }

    def counterfactual_action(feat, velocity=None):
        batch = feat.shape[0]
        actions = []
        solved = []
        for batch_index in range(batch):
            index = book['offset'] + batch_index
            seed = seeds[index]
            if book['mode'] == 'zero':
                actions.append(feat.new_zeros(2))
                solved.append(feat.new_zeros((), dtype=torch.bool))
                continue
            donor = donor_map[seed]
            action, was_solved = actual_actions.get(
                (donor, int(book['frame'])),
                (np.zeros(2, dtype=np.float32), False))
            actions.append(torch.as_tensor(
                action, device=feat.device, dtype=feat.dtype))
            solved.append(torch.as_tensor(
                was_solved, device=feat.device, dtype=torch.bool))
        return (
            torch.stack(actions),
            torch.stack(solved),
            feat.new_zeros(()),
        )

    def run_pass(mode):
        records = {}
        book['mode'] = mode
        book['frame'] = 0
        book['offset'] = 0
        book['current_solved'] = None
        book['current_measured'] = None

        def collect(feat, **kwargs):
            result = original_forward(feat, **kwargs)
            batch = feat.shape[0]
            mu_q = fusion._last_mu_q
            future = fusion._pending_prediction
            valid = fusion._pending_valid
            if mu_q is None or future is None or valid is None:
                raise RuntimeError('WM-2 fusion did not expose probe tensors')
            if mode == 'actual':
                if book['current_solved'] is not None:
                    action_solved.extend(
                        book['current_solved'].detach().cpu().tolist())
                    action_measured.append(
                        float(book['current_measured'].detach().cpu().item()))
                previous = fusion._previous_action
            for batch_index in range(batch):
                index = book['offset'] + batch_index
                if index not in keep:
                    continue
                if mode == 'actual':
                    was_solved = False
                    if book['current_solved'] is not None:
                        was_solved = bool(
                            book['current_solved'][batch_index].item())
                    actual_actions[(seeds[index], int(book['frame']))] = (
                        previous[batch_index].detach().float().cpu().numpy(),
                        was_solved,
                    )
                records.setdefault(seeds[index], {})[int(book['frame'])] = dict(
                    mu_q=mu_q[batch_index].detach().float().cpu(),
                    future=future[batch_index].detach().float().cpu(),
                    valid=bool(valid[batch_index].item()),
                )
            book['frame'] += 1
            return result

        fusion.forward = collect
        if mode == 'actual':
            fusion._current_action = actual_action_recorder
        else:
            fusion._current_action = counterfactual_action
        fusion.reset_state()
        batch_offset = 0
        for data in loader:
            book['offset'] = batch_offset
            book['frame'] = 0
            book['current_solved'] = None
            book['current_measured'] = None
            with torch.no_grad():
                results = parallel(return_loss=False, rescale=True, **data)
            batch_offset += len(results)
        return records

    started = time.time()
    try:
        actual_records = run_pass('actual')
        zero_records = run_pass('zero')
        shuffled_records = run_pass('shuffle')
    finally:
        fusion.forward = original_forward
        fusion._current_action = original_action
        fusion.reset_state()

    state_sha_after = fingerprint(model.state_dict())
    if state_sha_before != state_sha_after:
        raise SystemExit('probe mutated model weights')

    usable = []
    for seed, frames in actual_records.items():
        if any(t + 1 in frames and frames[t]['valid'] for t in frames):
            usable.append(seed)
    usable.sort()
    if len(usable) < 2 * args.calibration_count:
        raise SystemExit(
            'need at least %d usable sequences, got %d'
            % (2 * args.calibration_count, len(usable)))
    usable = usable[:2 * args.calibration_count]
    calibration, evaluation = calibration_split(
        usable, args.calibration_count)

    def rows(condition, indices):
        prior, rival, target = [], [], []
        for seed in indices:
            frames = condition.get(seed, {})
            actual = actual_records.get(seed, {})
            for frame in sorted(frames):
                if frame + 1 not in actual or not frames[frame]['valid']:
                    continue
                if frame + 1 not in frames:
                    continue
                prior.append(frames[frame]['future'])
                rival.append(actual[frame]['mu_q'])
                target.append(actual[frame + 1]['mu_q'])
        return prior, rival, target

    def evaluate(condition):
        cal_prior, cal_rival, cal_target = rows(condition, calibration)
        ev_prior, ev_rival, ev_target = rows(condition, evaluation)
        if not cal_prior or not ev_prior:
            raise SystemExit('empty calibration/evaluation pairs')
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
            ev_prior, ev_target, ev_rival,
            prior_mean, target_mean, rival_mean)
        prior_rmse = (ev_prior - ev_target).square().mean().sqrt()
        rival_rmse = (ev_rival - ev_target).square().mean().sqrt()
        raw_ratio = float(prior_rmse / rival_rmse.clamp_min(1e-30))
        prior_gain, prior_offset = affine_calibration(cal_prior, cal_target)
        rival_gain, rival_offset = affine_calibration(cal_rival, cal_target)
        cal_prior_eval = prior_gain * ev_prior + prior_offset
        cal_rival_eval = rival_gain * ev_rival + rival_offset
        cal_target_mean = target_mean
        cal_prior_mean = prior_gain * prior_mean + prior_offset
        cal_rival_mean = rival_gain * rival_mean + rival_offset
        calibrated_prior_r2 = explained_variance(
            cal_prior_eval, ev_target, cal_prior_mean, cal_target_mean)
        calibrated_rival_r2 = explained_variance(
            cal_rival_eval, ev_target, cal_rival_mean, cal_target_mean)
        calibrated_prior_rmse = (
            cal_prior_eval - ev_target).square().mean().sqrt()
        calibrated_rival_rmse = (
            cal_rival_eval - ev_target).square().mean().sqrt()
        return dict(
            calibration_pairs=len(cal_prior),
            evaluation_pairs=len(ev_prior),
            specific_r2_prior=float(prior_r2),
            specific_r2_persist=float(rival_r2),
            specific_r2_gap=float(gap),
            element_win_rate=float(element_win),
            raw_rmse_ratio=raw_ratio,
            calibrated_specific_r2_prior=float(calibrated_prior_r2),
            calibrated_specific_r2_persist=float(calibrated_rival_r2),
            calibrated_specific_r2_gap=float(
                calibrated_prior_r2 - calibrated_rival_r2),
            calibrated_rmse_ratio=float(
                calibrated_prior_rmse
                / calibrated_rival_rmse.clamp_min(1e-30)),
        )

    conditions = {
        'actual': evaluate(actual_records),
        'zero': evaluate(zero_records),
        'shuffle': evaluate(shuffled_records),
    }
    verdict = _verdict(
        conditions['actual'], conditions['zero'], conditions['shuffle'])
    paired = {
        'gap_actual_minus_zero': (
            conditions['actual']['specific_r2_gap']
            - conditions['zero']['specific_r2_gap']),
        'gap_actual_minus_shuffle': (
            conditions['actual']['specific_r2_gap']
            - conditions['shuffle']['specific_r2_gap']),
        'win_actual_minus_zero': (
            conditions['actual']['element_win_rate']
            - conditions['zero']['element_win_rate']),
        'win_actual_minus_shuffle': (
            conditions['actual']['element_win_rate']
            - conditions['shuffle']['element_win_rate']),
        'raw_rmse_actual_minus_zero': (
            conditions['actual']['raw_rmse_ratio']
            - conditions['zero']['raw_rmse_ratio']),
        'raw_rmse_actual_minus_shuffle': (
            conditions['actual']['raw_rmse_ratio']
            - conditions['shuffle']['raw_rmse_ratio']),
    }
    payload = dict(
        config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        probe=str(Path(__file__).resolve()),
        sources=sources,
        num_samples_requested=args.num_samples,
        num_sequences_usable=len(usable),
        calibration_sequences=len(calibration),
        evaluation_sequences=len(evaluation),
        calibration_seed_indices=[int(x) for x in calibration],
        evaluation_seed_indices=[int(x) for x in evaluation],
        action_solved_mean=float(np.mean(action_solved)) if action_solved else None,
        action_measured_mean=(
            float(np.mean(action_measured)) if action_measured else None),
        conditions=conditions,
        paired=paired,
        verdict=verdict,
        state_sha_before=state_sha_before,
        state_sha_after=state_sha_after,
        state_sha_unchanged=state_sha_before == state_sha_after,
        elapsed_seconds=time.time() - started,
    )
    output = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, 'w') as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))
    print('[json]', output)


if __name__ == '__main__':
    main()
