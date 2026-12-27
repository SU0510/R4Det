#!/usr/bin/env python3
"""Offline leave-one-sequence-out Pedestrian candidate reranker analysis.

This consumes the candidate cache from collect_ped_candidate_rerank.py. It fits
only a small closed-form ridge predictor on candidate-local features and
evaluates candidate coverage/ranking. It never claims AP.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.audit_pre_nms_recall import CLASS_NAMES, pairwise_iou64  # noqa: E402


PED_THRESHOLD = 0.25
MIXED_THRESHOLDS = (0.25, 0.25, 0.5, 0.5)
RANGES = (('near', 0.0, 30.0), ('mid', 30.0, 50.0), ('far', 50.0, float('inf')))
FEATURE_NAMES = (
    'ped_score', 'cyc_score', 'car_score', 'truck_score',
    'max_score', 'other_max_score', 'ped_margin', 'ped_argmax',
    'ped_score_rank', 'level',
    'x', 'y', 'abs_y', 'z', 'log_w', 'log_l', 'log_h',
    'range', 'sin_yaw', 'cos_yaw', 'log_bev_area', 'length_width',
    'height_width', 'z_minus_ped_prior', 'log_w_ratio', 'log_l_ratio',
    'log_h_ratio', 'finite_geometry',
)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    allow_nan=False) + '\n')
    temporary.replace(path)


def _frame_slice(start, stop, value):
    return value[start:stop]


def prepare_frames(cache):
    """Compute GT-candidate IoU once and retain compact per-frame objects."""
    required = ('boxes', 'class_scores', 'features', 'labels', 'levels',
                'baseline_topk', 'candidate_offsets', 'gt_boxes', 'gt_labels',
                'gt_moderate', 'gt_offsets', 'frame_sample_idx',
                'frame_dataset_index', 'frame_sequence_proxy',
                'frame_candidate_count', 'frame_raw_count',
                'frame_baseline_count', 'frame_ped_quota')
    for key in required:
        if key not in cache:
            raise ValueError('cache missing {}'.format(key))
    offsets = np.asarray(cache['candidate_offsets'], dtype=np.int64)
    gt_offsets = np.asarray(cache['gt_offsets'], dtype=np.int64)
    boxes = np.asarray(cache['boxes'], dtype=np.float32)
    scores = np.asarray(cache['class_scores'], dtype=np.float32)
    features = np.asarray(cache['features'], dtype=np.float32)
    labels = np.asarray(cache['labels'], dtype=np.int64)
    levels = np.asarray(cache['levels'], dtype=np.int64)
    baseline = np.asarray(cache['baseline_topk'], dtype=bool)
    gt_boxes = np.asarray(cache['gt_boxes'], dtype=np.float32)
    gt_labels = np.asarray(cache['gt_labels'], dtype=np.int64)
    gt_moderate = np.asarray(cache['gt_moderate'], dtype=bool)
    frames = []
    for i in range(len(offsets) - 1):
        start, stop = int(offsets[i]), int(offsets[i + 1])
        gstart, gstop = int(gt_offsets[i]), int(gt_offsets[i + 1])
        if stop < start or gstop < gstart:
            raise ValueError('invalid frame offsets')
        b = boxes[start:stop]
        s = scores[start:stop]
        x = features[start:stop]
        y = labels[start:stop]
        m = baseline[start:stop]
        gb = gt_boxes[gstart:gstop]
        gl = gt_labels[gstart:gstop]
        gm = gt_moderate[gstart:gstop]
        ped_all = np.flatnonzero(gl == 0)
        ped_mod = np.flatnonzero((gl == 0) & gm)
        if len(ped_all):
            iou_all = pairwise_iou64(b, gb[ped_all])[0]
        else:
            iou_all = np.zeros((len(b), 0), dtype=np.float32)
        if len(ped_mod):
            iou_mod = pairwise_iou64(b, gb[ped_mod])[0]
        else:
            iou_mod = np.zeros((len(b), 0), dtype=np.float32)
        iou_all_max = (iou_all.max(axis=1) if iou_all.shape[1]
                       else np.zeros(len(b), dtype=np.float32))
        iou_mod_max = (iou_mod.max(axis=1) if iou_mod.shape[1]
                       else np.zeros(len(b), dtype=np.float32))
        frames.append(dict(
            index=i, start=start, stop=stop, gstart=gstart, gstop=gstop,
            boxes=b, scores=s, features=x, labels=y, levels=levels[start:stop],
            baseline=m, gt_boxes=gb, gt_labels=gl, gt_moderate=gm,
            ped_all=ped_all, ped_mod=ped_mod,
            iou_all=iou_all, iou_mod=iou_mod,
            iou_all_max=iou_all_max, iou_mod_max=iou_mod_max,
            sample_idx=int(cache['frame_sample_idx'][i]),
            dataset_index=int(cache['frame_dataset_index'][i]),
            sequence_proxy=int(cache['frame_sequence_proxy'][i]),
            raw_count=int(cache['frame_raw_count'][i]),
            candidate_count=int(cache['frame_candidate_count'][i]),
            baseline_count=int(cache['frame_baseline_count'][i]),
            ped_quota=int(cache['frame_ped_quota'][i]),
        ))
    return frames


def _top_ids(ids, rank, k):
    ids = np.asarray(ids, dtype=np.int64)
    if k <= 0 or not len(ids):
        return ids[:0]
    local = np.argsort(-np.asarray(rank, dtype=np.float32)[ids], kind='stable')
    return ids[local[:min(k, len(ids))]]


def select_arm(frame, arm, predictor=None, expanded=False,
               score_thr=0.0):
    """Return a candidate mask for one quota-preserving reranking arm."""
    n = len(frame['boxes'])
    baseline = frame['baseline']
    scores = frame['scores']
    labels = frame['labels']
    ped_scores = scores[:, 0]
    strict_eligible = labels == 0
    eligible = ped_scores > score_thr if expanded else strict_eligible
    quota = int(frame['ped_quota'])
    keep = baseline & ~strict_eligible
    keep_ids = np.flatnonzero(keep)
    eligible_ids = np.flatnonzero(eligible & ~keep)
    if arm == 'baseline':
        return baseline.copy()
    if arm == 'ped_score_only':
        rank = ped_scores
    elif arm == 'ridge_rerank':
        if predictor is None:
            raise ValueError('ridge predictor is required')
        rank = predictor(frame['features'])
    elif arm == 'oracle_iou':
        rank = frame['iou_mod_max']
    else:
        raise ValueError('unknown arm {}'.format(arm))
    chosen = _top_ids(eligible_ids, rank, quota)
    # If a quota is larger than the eligible pool, fill from all eligible
    # candidates while never adding a non-Ped baseline candidate twice.
    if len(chosen) < quota:
        remaining = np.flatnonzero(eligible)
        chosen = np.unique(np.concatenate((chosen, _top_ids(
            remaining, rank, quota))))
    selected = baseline.copy()
    selected &= ~strict_eligible
    selected[chosen] = True
    # The expanded arm may select a row whose argmax is another class because
    # its Pedestrian head is the relevant target; it must nevertheless keep
    # every baseline non-Pedestrian candidate.
    if not np.all(selected[keep_ids]):
        raise AssertionError('a baseline non-Pedestrian candidate was lost')
    return selected


def _selected_iou_for_class(frame, selected, class_id):
    gt_ids = np.flatnonzero(
        (frame['gt_labels'] == class_id) & frame['gt_moderate'])
    if not len(gt_ids):
        return None
    ids = np.flatnonzero(selected & (frame['scores'][:, class_id] > 0.0))
    if not len(ids):
        return np.zeros(len(gt_ids), dtype=bool)
    iou = pairwise_iou64(frame['boxes'][ids],
                         frame['gt_boxes'][gt_ids])[0]
    return (iou.max(axis=0) >= MIXED_THRESHOLDS[class_id])


def _range_index(frame, gt_ids):
    x = frame['gt_boxes'][gt_ids, :2]
    ranges = np.linalg.norm(x, axis=1)
    return ranges


def evaluate_frame(frame, selected):
    """Per-frame Pedestrian recall and non-Ped guard diagnostics."""
    result = {}
    for class_id, name in enumerate(CLASS_NAMES):
        hit = _selected_iou_for_class(frame, selected, class_id)
        gt_ids = np.flatnonzero(
            (frame['gt_labels'] == class_id) & frame['gt_moderate'])
        if hit is None:
            continue
        ranges = _range_index(frame, gt_ids)
        entry = {'count': int(len(hit)), 'hit': int(hit.sum())}
        for range_name, lower, upper in RANGES:
            mask = (ranges >= lower) & (ranges < upper)
            entry[range_name] = dict(
                count=int(mask.sum()), hit=int(hit[mask].sum()))
        result[name] = entry
    return result


def _accumulate(acc, entry):
    if entry is None:
        return
    acc['count'] += entry['count']
    acc['hit'] += entry['hit']
    for name, _, _ in RANGES:
        acc[name]['count'] += entry[name]['count']
        acc[name]['hit'] += entry[name]['hit']


def _rate(hit, count):
    return None if count == 0 else float(hit) / float(count)


def aggregate_arm(records):
    out = {}
    for class_name in CLASS_NAMES:
        acc = {'count': 0, 'hit': 0,
               **{name: {'count': 0, 'hit': 0} for name, _, _ in RANGES}}
        for record in records:
            _accumulate(acc, record.get(class_name))
        out[class_name] = {
            'count': acc['count'], 'hit': acc['hit'],
            'rate': _rate(acc['hit'], acc['count']),
            **{name: {
                'count': acc[name]['count'], 'hit': acc[name]['hit'],
                'rate': _rate(acc[name]['hit'], acc[name]['count'])}
                for name, _, _ in RANGES},
        }
    return out


def fit_ridge(fit_frames, test_frames, max_fit=300000):
    """Fit one fixed ridge model without touching held-out frames."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    rng = np.random.RandomState(20261103)
    xs, ys = [], []
    for frame in fit_frames:
        # Train on all candidate-local rows; a candidate that is not
        # Pedestrian-like is a useful negative for the IoU predictor.
        valid = (frame['scores'][:, 0] > 0.0) & (
            frame['features'][:, FEATURE_NAMES.index('finite_geometry')] > 0)
        if not valid.any():
            continue
        ids = np.flatnonzero(valid)
        xs.append(frame['features'][ids])
        ys.append(frame['iou_all_max'][ids])
    if not xs:
        raise ValueError('no training candidate rows')
    x = np.concatenate(xs, axis=0).astype(np.float32)
    y = np.concatenate(ys, axis=0).astype(np.float32)
    positive = np.flatnonzero(y >= PED_THRESHOLD)
    negative = np.flatnonzero(y < PED_THRESHOLD)
    if len(x) > max_fit:
        # Keep all positives (capped), then a deterministic negative sample.
        pos_keep = positive
        if len(pos_keep) > max_fit // 3:
            pos_keep = rng.choice(pos_keep, max_fit // 3, replace=False)
        neg_take = max(max_fit - len(pos_keep), 1)
        neg_keep = (negative if len(negative) <= neg_take else
                    rng.choice(negative, neg_take, replace=False))
        take = np.concatenate((pos_keep, neg_keep))
        x, y = x[take], y[take]
    # Keep the cache immutable across leave-one-group-out folds.
    scaler = StandardScaler(copy=True)
    x = scaler.fit_transform(x)
    model = Ridge(alpha=1.0, solver='lsqr')
    model.fit(x, y)
    def predict(features):
        return model.predict(scaler.transform(
            np.asarray(features, dtype=np.float32)))
    return predict, dict(
        train_rows=int(len(y)), train_positive=int((y >= PED_THRESHOLD).sum()),
        alpha=1.0, feature_count=int(x.shape[1]))


def spearman(rows):
    from scipy.stats import spearmanr
    if not rows:
        return {'n': 0, 'spearman': None}
    x = np.asarray([row[0] for row in rows], dtype=np.float64)
    y = np.asarray([row[1] for row in rows], dtype=np.float64)
    if len(x) < 3 or np.std(x) == 0 or np.std(y) == 0:
        return {'n': int(len(x)), 'spearman': None}
    return {'n': int(len(x)), 'spearman': float(spearmanr(x, y).statistic)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cache', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--max-fit', type=int, default=300000)
    args = parser.parse_args()
    started = time.monotonic()
    with np.load(args.cache, allow_pickle=False) as packed:
        cache = {key: packed[key] for key in packed.files}
    frames = prepare_frames(cache)
    sequences = sorted({f['sequence_proxy'] for f in frames})
    if len(sequences) < 3:
        raise ValueError('need at least three sequence-proxy groups')
    # Pool coverage is an essential precondition: if the cache does not keep
    # the known raw Pedestrian geometry, no reranker conclusion is valid.
    pool_hits = pool_count = 0
    for frame in frames:
        if len(frame['ped_mod']) == 0:
            continue
        ids = np.flatnonzero(frame['scores'][:, 0] > 0.0)
        if len(ids):
            hits = (frame['iou_mod'][ids].max(axis=0) >= PED_THRESHOLD)
            pool_hits += int(hits.sum())
        pool_count += len(frame['ped_mod'])
    pool_recall = _rate(pool_hits, pool_count)
    per_fold = {}
    all_arm_records = {
        'strict': {}, 'expanded': {},
    }
    spearman_rows = {'baseline': [], 'ridge_rerank': []}
    for heldout in sequences:
        fit_frames = [f for f in frames if f['sequence_proxy'] != heldout]
        test_frames = [f for f in frames if f['sequence_proxy'] == heldout]
        if not test_frames:
            continue
        predictor, fit_info = fit_ridge(fit_frames, test_frames, args.max_fit)
        fold_records = {
            mode: {arm: [] for arm in (
                'baseline', 'ped_score_only', 'ridge_rerank', 'oracle_iou')}
            for mode in ('strict', 'expanded')
        }
        fold_spearman = {'baseline': [], 'ridge_rerank': []}
        nonped_preserved = True
        for frame in test_frames:
            baseline_selected = frame['baseline']
            baseline_keep = baseline_selected & (frame['labels'] != 0)
            for mode, expanded in (('strict', False), ('expanded', True)):
                for arm in ('baseline', 'ped_score_only', 'ridge_rerank',
                            'oracle_iou'):
                    selected = select_arm(
                        frame, arm, predictor=predictor, expanded=expanded)
                    if arm != 'baseline':
                        nonped_preserved &= bool(np.all(
                            selected[baseline_keep]))
                    fold_records[mode][arm].append(
                        evaluate_frame(frame, selected))
            # Ranking rows use Pedestrian-score candidates with meaningful
            # geometry, matching the phase-1 diagnostic subset.
            eligible = (frame['scores'][:, 0] > 0.0) & (
                frame['iou_all_max'] > 0.1)
            ids = np.flatnonzero(eligible)
            if len(ids):
                for arm, score in (
                        ('baseline', frame['scores'][ids, 0]),
                        ('ridge_rerank', predictor(frame['features'][ids]))):
                    for value, target in zip(score, frame['iou_all_max'][ids]):
                        fold_spearman[arm].append((float(value), float(target)))
                        spearman_rows[arm].append((float(value), float(target)))
        arms = {
            mode: {arm: aggregate_arm(value)
                   for arm, value in fold_records[mode].items()}
            for mode in ('strict', 'expanded')
        }
        per_fold[str(heldout)] = dict(
            n_frames=len(test_frames), fit=fit_info,
            non_ped_baseline_preserved=bool(nonped_preserved),
            arms=arms,
            spearman={arm: spearman(value)
                      for arm, value in fold_spearman.items()},
        )
        for mode in ('strict', 'expanded'):
            for arm, records in fold_records[mode].items():
                all_arm_records[mode].setdefault(arm, []).extend(records)
    aggregate = {
        mode: {arm: aggregate_arm(records)
               for arm, records in arms.items()}
        for mode, arms in all_arm_records.items()
    }
    deltas = {}
    deltas_vs_baseline = {}
    for mode in ('strict', 'expanded'):
        deltas[mode] = {}
        deltas_vs_baseline[mode] = {}
        baseline_ped = aggregate[mode]['baseline']['Pedestrian']
        for arm in ('ped_score_only', 'ridge_rerank', 'oracle_iou'):
            deltas[mode][arm] = {}
            for range_name in ('overall', 'near', 'mid', 'far'):
                if range_name == 'overall':
                    a = aggregate[mode][arm]['Pedestrian']['rate']
                    b = baseline_ped['rate']
                else:
                    a = aggregate[mode][arm]['Pedestrian'][range_name]['rate']
                    b = baseline_ped[range_name]['rate']
                value = None if a is None or b is None else (a - b) * 100.0
                deltas[mode][arm][range_name + '_pp'] = value
        deltas_vs_baseline[mode] = deltas[mode]
    spearman_agg = {arm: spearman(rows)
                    for arm, rows in spearman_rows.items()}
    primary_mode = 'expanded'
    primary = aggregate[primary_mode]
    primary_delta = deltas[primary_mode]['ridge_rerank']
    gate = dict(
        pool_ped_recall_ge_0_985=bool(
            pool_recall is not None and pool_recall >= 0.985),
        non_ped_baseline_preserved=all(
            entry['non_ped_baseline_preserved']
            for entry in per_fold.values()),
        mid_delta_ge_5pp=bool(
            primary_delta['mid_pp'] is not None and
            primary_delta['mid_pp'] >= 5.0),
        far_delta_ge_5pp=bool(
            primary_delta['far_pp'] is not None and
            primary_delta['far_pp'] >= 5.0),
        ped_spearman_ge_0_30=bool(
            spearman_agg['ridge_rerank']['spearman'] is not None and
            spearman_agg['ridge_rerank']['spearman'] >= 0.30),
        beats_score_only_by_1pp=bool(
            primary['ridge_rerank']['Pedestrian']['rate'] is not None and
            primary['ped_score_only']['Pedestrian']['rate'] is not None and
            (primary['ridge_rerank']['Pedestrian']['rate'] -
             primary['ped_score_only']['Pedestrian']['rate']) * 100.0 >= 1.0),
    )
    if not gate['pool_ped_recall_ge_0_985']:
        verdict = 'POOL_FAIL'
    elif all(gate.values()):
        verdict = 'PASS_STAGE_A'
    elif (primary['oracle_iou']['Pedestrian']['rate'] is not None and
          primary['baseline']['Pedestrian']['rate'] is not None and
          (primary['oracle_iou']['Pedestrian']['rate'] -
           primary['baseline']['Pedestrian']['rate']) * 100.0 >= 5.0):
        verdict = 'PREDICTOR_FAIL_OR_QUOTA_LIMIT'
    else:
        verdict = 'PREDICTOR_FAIL'
    result = dict(
        schema_version=1,
        status='complete',
        scope=('leave-one-sequence-proxy-out Pedestrian candidate reranking; '
               'not AP and no network training'),
        cache=str(Path(args.cache).resolve()),
        n_frames=len(frames),
        sequence_proxies=sequences,
        split='leave-one-sequence-proxy-out',
        primary_mode=primary_mode,
        pool=dict(
            ped_moderate_gt=pool_count, hit=pool_hits, recall=pool_recall,
            note='coverage of the cached top-k + Ped-score pool; not raw coverage'),
        aggregate=aggregate,
        deltas_vs_baseline=deltas_vs_baseline,
        spearman=spearman_agg,
        gates=gate,
        verdict=verdict,
        per_fold=per_fold,
        elapsed_seconds=time.monotonic() - started,
    )
    write_json(args.out, result)
    print(json.dumps({
        'verdict': verdict,
        'pool_recall': pool_recall,
        'baseline_ped': primary['baseline']['Pedestrian']['rate'],
        'ridge_ped': primary['ridge_rerank']['Pedestrian']['rate'],
        'score_only_ped': primary['ped_score_only']['Pedestrian']['rate'],
        'oracle_ped': primary['oracle_iou']['Pedestrian']['rate'],
        'deltas': primary_delta,
        'spearman': spearman_agg,
        'gates': gate,
    }, indent=2, sort_keys=True))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
