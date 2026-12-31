#!/usr/bin/env python3
"""WM-2 P3: object-centric utility probe for compact latent deltas.

The probe is read-only. It samples

    delta_t = future_pred_t - mu_q(t)

around ground-truth object centres and tests whether a sequence-disjoint linear
readout can predict the t -> t+1 displacement better than zero, mu_q and a
shuffled-delta control.

Preregistration: docs/wm2_p3_object_delta_prereg_20261103.md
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

MOTION_THRESHOLD = 0.5
STATIC_THRESHOLD = 0.1
MATCH_MAX_DIST = 2.5
MATCH_SIZE_RATIO = 0.35
ROI_RADIUS = 1
MIN_MOVING_OBJECTS = 32
MIN_PER_SPLIT = 64
RIDGE_ALPHA = 1.0
BOOTSTRAP_SAMPLES = 1000
BOOTSTRAP_SEED = 0


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--num-samples', type=int, default=160)
    parser.add_argument('--calibration-count', type=int, default=64)
    parser.add_argument('--workers', type=int, default=1)
    return parser.parse_args()


def _checkpoint_safe_skip_keys():
    return frozenset({
        'cross_attention.offset_bounds',
        'cross_attention.z_refs',
        'cross_attention._pos_enc',
        'proposal_layer_former.ce_loss.pos_weight',
        'rangeview_foreground.ce_loss.pos_weight',
    })


def _center_indices(centers_xy, pc_range, latent_size):
    centers = np.asarray(centers_xy, dtype=np.float64).reshape(-1, 2)
    height, width = int(latent_size[0]), int(latent_size[1])
    x_min, y_min, _, x_max, y_max, _ = [float(v) for v in pc_range]
    xi = np.floor((centers[:, 0] - x_min) / (x_max - x_min) * height)
    yi = np.floor((centers[:, 1] - y_min) / (y_max - y_min) * width)
    inside = (
        (centers[:, 0] >= x_min) & (centers[:, 0] < x_max)
        & (centers[:, 1] >= y_min) & (centers[:, 1] < y_max))
    return xi.astype(np.int64), yi.astype(np.int64), inside


def _roi_slices(height, width, xi, yi, radius):
    r0 = max(0, int(xi) - int(radius))
    r1 = min(int(height), int(xi) + int(radius) + 1)
    c0 = max(0, int(yi) - int(radius))
    c1 = min(int(width), int(yi) + int(radius) + 1)
    return r0, r1, c0, c1


def sample_roi(feature, centers_xy, pc_range, radius=ROI_RADIUS):
    """Mean ROI feature for each centre; feature is (C, H, W)."""
    array = np.asarray(feature, dtype=np.float32)
    if array.ndim != 3:
        raise ValueError('feature must have shape (C, H, W)')
    channels, height, width = array.shape
    xi, yi, inside = _center_indices(centers_xy, pc_range, (height, width))
    out = np.zeros((len(xi), channels), dtype=np.float32)
    for index, (x, y) in enumerate(zip(xi, yi)):
        if not inside[index]:
            continue
        r0, r1, c0, c1 = _roi_slices(height, width, x, y, radius)
        out[index] = array[:, r0:r1, c0:c1].mean(axis=(1, 2))
    return out, inside


def sample_roi_energy(feature, centers_xy, pc_range, radius=ROI_RADIUS):
    energy = np.linalg.norm(np.asarray(feature, dtype=np.float32), axis=0)
    values, inside = sample_roi(
        energy[None], centers_xy, pc_range, radius=radius)
    return values[:, 0], inside


def _background_cells(centers_xy, pc_range, latent_size, count, rng,
                      min_distance=2):
    height, width = int(latent_size[0]), int(latent_size[1])
    center_x, center_y, inside = _center_indices(
        centers_xy, pc_range, latent_size)
    centers = np.stack([center_x[inside], center_y[inside]], axis=1)
    out = []
    for _ in range(int(count)):
        for _attempt in range(100):
            cell = np.array([rng.integers(0, height), rng.integers(0, width)])
            if len(centers) == 0:
                out.append(cell)
                break
            if np.min(np.linalg.norm(
                    centers - cell[None], axis=1)) >= min_distance:
                out.append(cell)
                break
    return out


def binary_auc(scores, labels):
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.int64)
    positives = labels == 1
    negatives = labels == 0
    n_pos = int(positives.sum())
    n_neg = int(negatives.sum())
    if n_pos == 0 or n_neg == 0:
        return float('nan')
    order = np.argsort(scores, kind='mergesort')
    ranks = np.empty(len(scores), dtype=np.float64)
    sorted_scores = scores[order]
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        ranks[order[start:end]] = 0.5 * (start + end - 1) + 1.0
        start = end
    rank_sum = ranks[positives].sum()
    return float((rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def _ridge_fit(features, targets, alpha=RIDGE_ALPHA):
    features = np.asarray(features, dtype=np.float64)
    targets = np.asarray(targets, dtype=np.float64)
    mean = features.mean(axis=0)
    std = features.std(axis=0)
    std = np.where(std > 1e-8, std, 1.0)
    z = (features - mean) / std
    target_mean = targets.mean(axis=0)
    centered = targets - target_mean
    gram = z.T @ z + alpha * np.eye(z.shape[1], dtype=np.float64)
    rhs = z.T @ centered
    weights = np.linalg.solve(gram, rhs)
    return dict(mean=mean, std=std, weights=weights, target_mean=target_mean)


def _ridge_predict(model, features):
    features = np.asarray(features, dtype=np.float64)
    z = (features - model['mean']) / model['std']
    return z @ model['weights'] + model['target_mean']


def displacement_metrics(predictions, targets):
    predictions = np.asarray(predictions, dtype=np.float64).reshape(-1, 2)
    targets = np.asarray(targets, dtype=np.float64).reshape(-1, 2)
    errors = np.linalg.norm(predictions - targets, axis=1)
    pred_norm = np.linalg.norm(predictions, axis=1)
    target_norm = np.linalg.norm(targets, axis=1)
    valid = (pred_norm > 1e-8) & (target_norm > 1e-8)
    cosine = np.full(len(targets), np.nan, dtype=np.float64)
    if valid.any():
        cosine[valid] = np.sum(
            predictions[valid] * targets[valid], axis=1) / (
                pred_norm[valid] * target_norm[valid])
    return dict(
        n=int(len(targets)),
        mae=float(errors.mean()) if len(errors) else float('nan'),
        median_error=float(np.median(errors)) if len(errors) else float('nan'),
        cosine=float(np.nanmean(cosine)) if valid.any() else float('nan'),
    )


def _sequence_bootstrap(sequence_ids, deltas, cosines=None):
    unique = np.asarray(sorted(set(int(x) for x in sequence_ids)))
    if len(unique) < 2:
        return dict(lower=None, upper=None)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = []
    cosine_means = []
    grouped = {seq: [] for seq in unique}
    grouped_cos = {seq: [] for seq in unique}
    for row, seq in enumerate(sequence_ids):
        grouped[int(seq)].append(float(deltas[row]))
        if cosines is not None and np.isfinite(cosines[row]):
            grouped_cos[int(seq)].append(float(cosines[row]))
    for _ in range(BOOTSTRAP_SAMPLES):
        draw = rng.choice(unique, size=len(unique), replace=True)
        values = [v for seq in draw for v in grouped[int(seq)]]
        means.append(float(np.mean(values)) if values else np.nan)
        if cosines is not None:
            cvalues = [v for seq in draw for v in grouped_cos[int(seq)]]
            cosine_means.append(
                float(np.mean(cvalues)) if cvalues else np.nan)
    return dict(
        lower=float(np.nanpercentile(means, 2.5)),
        upper=float(np.nanpercentile(means, 97.5)),
        cosine_lower=(float(np.nanpercentile(cosine_means, 2.5))
                      if cosines is not None else None),
        cosine_upper=(float(np.nanpercentile(cosine_means, 97.5))
                      if cosines is not None else None),
    )


def _gt_for_index(dataset, index):
    ann = dataset.get_ann_info(index)
    boxes = ann['gt_bboxes_3d'].tensor.detach().cpu().double().numpy()
    labels = np.asarray(ann['gt_labels_3d']).reshape(-1)
    keep = labels >= 0
    return boxes[keep], labels[keep]


def _valid_pair(dataset, current, following):
    if current < 0 or following >= len(dataset.data_infos):
        return False
    low = dataset.data_infos[current]['image']['image_idx']
    high = dataset.data_infos[following]['image']['image_idx']
    return int(high) - int(low) == 1


def _verdict(metrics):
    improvement_zero = metrics['improvement_vs_zero']
    improvement_shuffle = metrics['improvement_vs_shuffle']
    improvement_mu = metrics['improvement_vs_mu_q']
    cosine = metrics['delta']['cosine']
    pass_gate = (
        improvement_zero >= 0.10
        and improvement_shuffle >= 0.10
        and improvement_mu >= 0.03
        and cosine >= 0.25)
    partial_gate = (
        improvement_zero >= 0.05
        and (metrics['moving_static_auc'] >= 0.58
             or metrics['foreground_background_auc'] >= 0.55))
    if pass_gate:
        return 'PASS'
    if partial_gate:
        return 'PARTIAL'
    return 'FAIL'


def main():
    args = parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('3', '4', '5', '6', '7'):
        raise SystemExit(
            'set CUDA_VISIBLE_DEVICES to one of 3,4,5,6,7 for this probe')

    from me_rssm.sanity.probe_history_necessity import (
        fingerprint, sha256_file)
    from me_rssm.sanity.probe_prior_prediction import (
        IndexSubset, calibration_split)
    from me_rssm.sanity.probe_doppler_action_data import match_tracks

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
        figures_path='/tmp/wm2_object_delta_figures',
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
    sources = {str(Path(path).resolve()): sha256_file(path) for path in (
        args.config, args.checkpoint, __file__)}
    pc_range = [float(v) for v in fusion.pc_range]
    rows = []
    book = {'frame': 0, 'offset': 0}
    original_forward = fusion.forward

    def forward_wrapped(feat, **kwargs):
        result = original_forward(feat, **kwargs)
        batch = feat.shape[0]
        mu_q = fusion._last_mu_q
        future = fusion._pending_prediction
        future_valid = fusion._pending_valid
        if mu_q is None or future is None or future_valid is None:
            raise RuntimeError('WM-2 fusion did not expose forecast tensors')
        delta = future - mu_q
        frame = int(book['frame'])
        for batch_index in range(batch):
            index = book['offset'] + batch_index
            if index not in keep:
                continue
            seed = seeds[index]
            current = seed - int(dataset.seq_len) + 1 + frame
            following = current + 1
            if (not bool(future_valid[batch_index].item())
                    or not _valid_pair(dataset, current, following)):
                continue
            boxes, labels = _gt_for_index(dataset, current)
            next_boxes, next_labels = _gt_for_index(dataset, following)
            pairs = match_tracks(
                boxes, labels, next_boxes, next_labels,
                max_dist=MATCH_MAX_DIST, max_size_ratio=MATCH_SIZE_RATIO)
            if not pairs:
                continue
            centres = boxes[:, :2]
            delta_np = delta[batch_index].detach().float().cpu().numpy()
            mu_np = mu_q[batch_index].detach().float().cpu().numpy()
            future_np = future[batch_index].detach().float().cpu().numpy()
            delta_feat, inside = sample_roi(delta_np, centres, pc_range)
            mu_feat, _ = sample_roi(mu_np, centres, pc_range)
            future_feat, _ = sample_roi(future_np, centres, pc_range)
            delta_energy, _ = sample_roi_energy(delta_np, centres, pc_range)
            rng = np.random.default_rng(int(seed) * 1009 + frame)
            background = _background_cells(
                centres, pc_range, fusion.latent_size, 4, rng=rng)
            background_centres = []
            x_min, y_min, _, x_max, y_max, _ = pc_range
            for cell in background:
                x = x_min + (float(cell[0]) + 0.5) * (
                    x_max - x_min) / float(fusion.latent_size[0])
                y = y_min + (float(cell[1]) + 0.5) * (
                    y_max - y_min) / float(fusion.latent_size[1])
                background_centres.append((x, y))
            bg_energy = []
            if background_centres:
                bg_energy, _ = sample_roi_energy(
                    delta_np, background_centres, pc_range, radius=0)
            for next_index, current_index in pairs:
                if not inside[current_index]:
                    continue
                displacement = (
                    next_boxes[next_index, :2] - boxes[current_index, :2])
                rows.append(dict(
                    sequence=seed,
                    frame=frame,
                    label=int(labels[current_index]),
                    center_xy=centres[current_index].astype(float).tolist(),
                    target_xy=displacement.astype(float).tolist(),
                    target_norm=float(np.linalg.norm(displacement)),
                    delta=delta_feat[current_index],
                    mu_q=mu_feat[current_index],
                    future=future_feat[current_index],
                    delta_energy=float(delta_energy[current_index]),
                    background_delta_energy=(
                        float(np.mean(bg_energy)) if len(bg_energy) else np.nan),
                ))
        book['frame'] = frame + 1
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

    usable_sequences = sorted(set(int(row['sequence']) for row in rows))
    usable_rows = [row for row in rows if int(row['sequence']) in set(
        usable_sequences)]
    if len(usable_sequences) < 2 * MIN_PER_SPLIT:
        raise SystemExit(
            'need at least %d usable sequences, got %d'
            % (2 * MIN_PER_SPLIT, len(usable_sequences)))
    usable_sequences = usable_sequences[:2 * MIN_PER_SPLIT]
    selected = set(usable_sequences)
    usable_rows = [row for row in usable_rows
                   if int(row['sequence']) in selected]
    calibration, evaluation = calibration_split(
        usable_sequences, args.calibration_count)
    calibration_set = set(calibration)
    evaluation_set = set(evaluation)

    def select(sequences):
        return [row for row in usable_rows
                if int(row['sequence']) in sequences]

    calibration_rows = select(calibration_set)
    evaluation_rows = select(evaluation_set)
    moving_eval = [row for row in evaluation_rows
                   if row['target_norm'] >= MOTION_THRESHOLD]
    if len(moving_eval) < MIN_MOVING_OBJECTS:
        raise SystemExit(
            'need at least %d moving evaluation objects, got %d'
            % (MIN_MOVING_OBJECTS, len(moving_eval)))

    rng = np.random.default_rng(BOOTSTRAP_SEED)
    shuffled_cal = rng.permutation(len(calibration_rows))
    shuffled_eval = rng.permutation(len(evaluation_rows))

    def feature_matrix(rows, key, permutation=None):
        values = np.stack([row[key].reshape(-1) for row in rows]).astype(
            np.float64)
        if permutation is not None:
            values = values[permutation]
        return values

    def fit_predict(train_rows, test_rows, key, train_perm=None,
                    test_perm=None):
        x_train = feature_matrix(train_rows, key, train_perm)
        y_train = np.asarray(
            [row['target_xy'] for row in train_rows], dtype=np.float64)
        x_test = feature_matrix(test_rows, key, test_perm)
        readout = _ridge_fit(x_train, y_train)
        return _ridge_predict(readout, x_test)

    zero_predictions = np.zeros((len(evaluation_rows), 2), dtype=np.float64)
    predictions = dict(
        zero=zero_predictions,
        delta=fit_predict(calibration_rows, evaluation_rows, 'delta'),
        mu_q=fit_predict(calibration_rows, evaluation_rows, 'mu_q'),
        future=fit_predict(calibration_rows, evaluation_rows, 'future'),
        delta_shuffled=fit_predict(
            calibration_rows, evaluation_rows, 'delta',
            train_perm=shuffled_cal, test_perm=shuffled_eval),
    )
    targets_all = np.asarray(
        [row['target_xy'] for row in evaluation_rows], dtype=np.float64)
    moving_mask = np.asarray(
        [row['target_norm'] >= MOTION_THRESHOLD for row in evaluation_rows],
        dtype=bool)
    metrics = {}
    for name, prediction in predictions.items():
        metrics[name] = displacement_metrics(
            prediction[moving_mask], targets_all[moving_mask])
    zero_mae = metrics['zero']['mae']
    delta_mae = metrics['delta']['mae']
    improvement_vs_zero = float(1.0 - delta_mae / max(zero_mae, 1e-12))
    improvement_vs_shuffle = float(
        1.0 - delta_mae / max(metrics['delta_shuffled']['mae'], 1e-12))
    improvement_vs_mu = float(
        1.0 - delta_mae / max(metrics['mu_q']['mae'], 1e-12))

    moving_labels = [row for row in evaluation_rows
                     if row['target_norm'] >= MOTION_THRESHOLD]
    static_labels = [row for row in evaluation_rows
                     if row['target_norm'] <= STATIC_THRESHOLD]
    moving_static_auc = binary_auc(
        [row['delta_energy'] for row in moving_labels + static_labels],
        [1] * len(moving_labels) + [0] * len(static_labels))
    fg_bg_scores = []
    fg_bg_labels = []
    for row in evaluation_rows:
        fg_bg_scores.append(row['delta_energy'])
        fg_bg_labels.append(1)
        if np.isfinite(row['background_delta_energy']):
            fg_bg_scores.append(row['background_delta_energy'])
            fg_bg_labels.append(0)
    foreground_background_auc = binary_auc(fg_bg_scores, fg_bg_labels)

    moving_eval_indices = np.flatnonzero(moving_mask)
    error_delta_zero = (
        np.linalg.norm(
            predictions['delta'][moving_mask] - targets_all[moving_mask],
            axis=1)
        - np.linalg.norm(
            zero_predictions[moving_mask] - targets_all[moving_mask], axis=1))
    error_delta_mu = (
        np.linalg.norm(
            predictions['delta'][moving_mask] - targets_all[moving_mask],
            axis=1)
        - np.linalg.norm(
            predictions['mu_q'][moving_mask] - targets_all[moving_mask],
            axis=1))
    moving_sequences = [
        int(evaluation_rows[int(index)]['sequence'])
        for index in moving_eval_indices]
    bootstrap_zero = _sequence_bootstrap(
        moving_sequences, -error_delta_zero)
    bootstrap_mu = _sequence_bootstrap(
        moving_sequences, -error_delta_mu)
    delta_cosines = np.full(len(targets_all), np.nan, dtype=np.float64)
    pred_norm = np.linalg.norm(predictions['delta'], axis=1)
    target_norm = np.linalg.norm(targets_all, axis=1)
    cosine_mask = moving_mask & (pred_norm > 1e-8)
    delta_cosines[cosine_mask] = np.sum(
        predictions['delta'][cosine_mask] * targets_all[cosine_mask],
        axis=1) / (pred_norm[cosine_mask] * target_norm[cosine_mask])
    bootstrap_cos = _sequence_bootstrap(
        moving_sequences, np.zeros(len(moving_sequences)),
        cosines=delta_cosines[moving_mask])

    summary_metrics = dict(
        delta=metrics['delta'],
        zero=metrics['zero'],
        mu_q=metrics['mu_q'],
        future=metrics['future'],
        delta_shuffled=metrics['delta_shuffled'],
        improvement_vs_zero=improvement_vs_zero,
        improvement_vs_shuffle=improvement_vs_shuffle,
        improvement_vs_mu_q=improvement_vs_mu,
        moving_static_auc=moving_static_auc,
        foreground_background_auc=foreground_background_auc,
        moving_objects=int(len(moving_eval)),
        static_objects=int(len(static_labels)),
        calibration_objects=int(len(calibration_rows)),
        evaluation_objects=int(len(evaluation_rows)),
        bootstrap=dict(
            mae_improvement_vs_zero=bootstrap_zero,
            mae_improvement_vs_mu_q=bootstrap_mu,
            delta_cosine=bootstrap_cos,
        ),
    )
    verdict = _verdict(summary_metrics)
    by_class = {}
    for row in usable_rows:
        label = str(int(row['label']))
        entry = by_class.setdefault(label, dict(total=0, moving=0, static=0))
        entry['total'] += 1
        if row['target_norm'] >= MOTION_THRESHOLD:
            entry['moving'] += 1
        if row['target_norm'] <= STATIC_THRESHOLD:
            entry['static'] += 1

    payload = dict(
        meta=dict(
            config=str(Path(args.config).resolve()),
            checkpoint=str(Path(args.checkpoint).resolve()),
            probe=str(Path(__file__).resolve()),
            sources=sources,
            num_samples_requested=args.num_samples,
            num_sequences_usable=len(usable_sequences),
            calibration_sequences=len(calibration),
            evaluation_sequences=len(evaluation),
            calibration_seed_indices=[int(i) for i in calibration],
            evaluation_seed_indices=[int(i) for i in evaluation],
            state_sha_before=state_sha_before,
            state_sha_after=state_sha_after,
            state_sha_unchanged=state_sha_before == state_sha_after,
            elapsed_seconds=time.time() - started,
            torch=torch.__version__,
        ),
        protocol=dict(
            motion_threshold_m=MOTION_THRESHOLD,
            static_threshold_m=STATIC_THRESHOLD,
            match_max_dist_m=MATCH_MAX_DIST,
            match_size_ratio=MATCH_SIZE_RATIO,
            roi_radius=ROI_RADIUS,
            ridge_alpha=RIDGE_ALPHA,
            bootstrap_samples=BOOTSTRAP_SAMPLES,
        ),
        counts=dict(
            matched_objects=len(usable_rows),
            by_class=by_class,
        ),
        metrics=summary_metrics,
        verdict=verdict,
    )
    output = os.path.abspath(args.out)
    os.makedirs(os.path.dirname(output), exist_ok=True)
    with open(output, 'w') as handle:
        json.dump(payload, handle, indent=2)
    print(json.dumps(payload, indent=2))
    print('[json]', output)


if __name__ == '__main__':
    main()
