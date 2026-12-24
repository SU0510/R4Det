#!/usr/bin/env python3
"""Compare paired RSSM/GRU candidate-stage audits without claiming AP."""

import argparse
from collections import Counter
import json
from pathlib import Path
import statistics


STAGES = ('raw', 'pre_nms', 'score_eligible', 'after_nms', 'post_nms')
STAGE_LABELS = {
    'raw': 'raw geometry',
    'pre_nms': 'top-k',
    'score_eligible': 'score threshold',
    'after_nms': 'NMS',
    'post_nms': 'max_num/output',
}
CLASSES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
RANGES = (('near', 0.0, 30.0), ('mid', 30.0, 50.0), ('far', 50.0, float('inf')))


def load_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def job_dir(root, job):
    return Path(root) / '{}_seed{}'.format(job['arm'], job['seed'])


def load_recall(root, job):
    path = job_dir(root, job) / 'merged' / 'report.json'
    report = load_json(path)
    if report.get('status') != 'complete' or report.get('n_frames') != 2040:
        raise ValueError('incomplete recall audit: {}'.format(path))
    if (report.get('checkpoint_epoch') not in (None, 24) or
            Path(report['checkpoint']).stem != 'epoch_24'):
        raise ValueError('unexpected checkpoint epoch in {}'.format(path))
    rows = {}
    for frame in report['frames']:
        sample = str(frame['sample_idx'])
        for row in frame['gt_rows']:
            key = (sample, int(row['gt_index']))
            if key in rows:
                raise ValueError('duplicate GT key {}'.format(key))
            rows[key] = row
    return dict(path=str(path), report=report, rows=rows)


def load_match(root, job):
    path = job_dir(root, job) / 'merged' / 'report.json'
    report = load_json(path)
    if report.get('status') != 'complete' or report.get('n_frames') != 2040:
        raise ValueError('incomplete match-quality audit: {}'.format(path))
    if (report.get('checkpoint_epoch') not in (None, 24) or
            Path(report['checkpoint']).stem != 'epoch_24'):
        raise ValueError('unexpected checkpoint epoch in {}'.format(path))
    return dict(path=str(path), report=report)


def inside_range(row, lower, upper):
    value = float(row['range_m'])
    return value >= lower and value < upper


def coverage(row, stage, class_name):
    label = CLASSES[int(row['label'])]
    if class_name != 'all' and label != class_name:
        return None
    return bool(row[stage]['geometry_mixed'])


def first_missing(row):
    for stage in STAGES:
        if not bool(row[stage]['geometry_mixed']):
            return stage
    return 'retained'


def paired_group(rssm, gru, class_name, range_filter=None):
    if set(rssm['rows']) != set(gru['rows']):
        raise ValueError('paired GT identity differs')
    keys = []
    for key, row in rssm['rows'].items():
        other = gru['rows'][key]
        if int(row['label']) != int(other['label']):
            raise ValueError('paired GT label differs at {}'.format(key))
        if class_name != 'all' and CLASSES[int(row['label'])] != class_name:
            continue
        if range_filter is not None and not inside_range(row, *range_filter):
            continue
        keys.append(key)

    stage = {}
    for name in STAGES:
        counts = Counter()
        for key in keys:
            a = coverage(rssm['rows'][key], name, class_name)
            b = coverage(gru['rows'][key], name, class_name)
            if a is None or b is None:
                continue
            counts['total'] += 1
            counts['both'] += int(a and b)
            counts['rssm_only'] += int(a and not b)
            counts['gru_only'] += int((not a) and b)
            counts['neither'] += int((not a) and (not b))
            counts['rssm'] += int(a)
            counts['gru'] += int(b)
        total = counts['total']
        stage[name] = dict(
            total=total,
            rssm=counts['rssm'],
            gru=counts['gru'],
            both=counts['both'],
            rssm_only=counts['rssm_only'],
            gru_only=counts['gru_only'],
            neither=counts['neither'],
            rssm_rate=counts['rssm'] / total if total else None,
            gru_rate=counts['gru'] / total if total else None,
            rssm_minus_gru_pp=(counts['rssm'] - counts['gru']) * 100.0 / total
            if total else None,
        )

    losses = {'rssm': Counter(), 'gru': Counter()}
    final_disagreement = Counter()
    for key in keys:
        rssm_final = bool(rssm['rows'][key]['post_nms']['geometry_mixed'])
        gru_final = bool(gru['rows'][key]['post_nms']['geometry_mixed'])
        if rssm_final and not gru_final:
            final_disagreement['rssm_only'] += 1
            losses['gru'][first_missing(gru['rows'][key])] += 1
        elif gru_final and not rssm_final:
            final_disagreement['gru_only'] += 1
            losses['rssm'][first_missing(rssm['rows'][key])] += 1
        elif rssm_final and gru_final:
            final_disagreement['both'] += 1
        else:
            final_disagreement['neither'] += 1
    return dict(
        n_gt=len(keys), stages=stage, final_disagreement=dict(final_disagreement),
        exclusive_loss_stage={
            arm: {stage: losses[arm][stage] for stage in STAGES + ('retained',)}
            for arm in ('rssm', 'gru')
        },
    )


def aggregate_groups(groups):
    stages = {}
    for stage in STAGES:
        total = sum(group['stages'][stage]['total'] for group in groups)
        rssm = sum(group['stages'][stage]['rssm'] for group in groups)
        gru = sum(group['stages'][stage]['gru'] for group in groups)
        stages[stage] = dict(
            total=total, rssm=rssm, gru=gru,
            rssm_rate=rssm / total if total else None,
            gru_rate=gru / total if total else None,
            rssm_minus_gru_pp=(rssm - gru) * 100.0 / total if total else None,
            rssm_only=sum(group['stages'][stage]['rssm_only'] for group in groups),
            gru_only=sum(group['stages'][stage]['gru_only'] for group in groups),
        )
    final = Counter()
    losses = {'rssm': Counter(), 'gru': Counter()}
    for group in groups:
        final.update(group['final_disagreement'])
        for arm in losses:
            losses[arm].update(group['exclusive_loss_stage'][arm])
    return dict(
        stages=stages, final_disagreement=dict(final),
        exclusive_loss_stage={
            arm: {stage: losses[arm][stage] for stage in STAGES + ('retained',)}
            for arm in ('rssm', 'gru')
        },
    )


def markdown(result):
    lines = ['# Phase-1 candidate mediation audit', '',
             'Read-only ep24 paired candidate coverage. Not official AP.', '']
    for seed, entry in result['per_seed'].items():
        lines += ['## Seed {} (ep12-16 delta {:+.4f})'.format(
            seed, entry['phase1_ep12_16_delta']), '']
        lines += ['| class | GT | raw Δpp | topK Δpp | NMS Δpp | final Δpp |',
                  '|---|---:|---:|---:|---:|---:|']
        for class_name in ('all',) + CLASSES:
            group = entry['all_classes'][class_name]
            values = [group['stages'][stage]['rssm_minus_gru_pp']
                      for stage in ('raw', 'pre_nms', 'after_nms', 'post_nms')]
            lines.append('|{}|{}|{}|'.format(
                class_name, group['stages']['post_nms']['total'],
                '|'.join('{:.4f}'.format(value) for value in values)))
        lines += ['', 'Exclusive final losses (RSSM / GRU):', '',
                  '| arm | raw | topK | NMS | max_num/output | retained |',
                  '|---|---:|---:|---:|---:|---:|']
        for arm in ('rssm', 'gru'):
            losses = entry['all_classes']['all']['exclusive_loss_stage'][arm]
            lines.append('|{}|{}|'.format(
                arm, '|'.join(str(losses[stage]) for stage in
                              ('raw', 'pre_nms', 'after_nms', 'post_nms', 'retained'))))
        lines.append('')
    if result.get('match_quality'):
        lines += ['## Official-style one-to-one candidate matching', '',
                  'Not AP: candidate-space TP counts at fixed stages.', '',
                  '| class | stage | RSSM TP | GRU TP | RSSM-GRU |',
                  '|---|---|---:|---:|---:|']
        for class_name in ('all',) + CLASSES:
            entry = result['match_quality']['aggregate'][class_name]
            for stage in ('pre_nms', 'after_nms', 'post_nms'):
                row = entry[stage]
                lines.append('|{}|{}|{}|{}|{:+d}|'.format(
                    class_name, stage, row['rssm_tp'], row['gru_tp'],
                    row['rssm_tp'] - row['gru_tp']))
        lines.append('')
    return '\n'.join(lines) + '\n'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--recall-root', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--match-root')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    manifest = load_json(args.manifest)
    jobs = manifest['jobs']
    by_pair = {}
    for job in jobs:
        by_pair.setdefault(int(job['seed']), {})[job['arm']] = job
    for seed, pair in by_pair.items():
        if set(pair) != {'RSSM', 'GRU'}:
            raise ValueError('seed {} is not paired'.format(seed))

    per_seed = {}
    for seed in sorted(by_pair):
        rssm = load_recall(args.recall_root, by_pair[seed]['RSSM'])
        gru = load_recall(args.recall_root, by_pair[seed]['GRU'])
        classes = {}
        ranges = {}
        for class_name in ('all',) + CLASSES:
            classes[class_name] = paired_group(
                rssm, gru, class_name)
        for range_name, lower, upper in RANGES:
            ranges[range_name] = paired_group(rssm, gru, 'all', (lower, upper))
        per_seed[str(seed)] = dict(
            phase1_ep12_16_delta=float(by_pair[seed]['RSSM']['phase1_ep12_16_delta']),
            rssm_report=rssm['path'], gru_report=gru['path'],
            all_classes=classes, by_range=ranges,
        )

    aggregate = {}
    for class_name in ('all',) + CLASSES:
        aggregate[class_name] = aggregate_groups([
            entry['all_classes'][class_name] for entry in per_seed.values()
        ])
    result = dict(
        schema_version=1, scope=(
            'Paired ep24 candidate coverage; diagnostic only, not official AP'),
        manifest=str(Path(args.manifest).resolve()), per_seed=per_seed,
        aggregate=aggregate,
        stage_order=list(STAGES),
        interpretation_guard=(
            'geometry_mixed uses Ped/Cyc 0.25 and Car/Truck 0.5 coverage; '
            'it is not one-to-one matching or official moderate recall.'),
    )
    if args.match_root:
        match_per_seed = {}
        for seed in sorted(by_pair):
            rssm = load_match(args.match_root, by_pair[seed]['RSSM'])
            gru = load_match(args.match_root, by_pair[seed]['GRU'])
            classes = {}
            for class_name in ('all',) + CLASSES:
                stage_result = {}
                for stage in ('pre_nms', 'after_nms', 'post_nms'):
                    a = rssm['report']['aggregate_matches'][stage][class_name]
                    b = gru['report']['aggregate_matches'][stage][class_name]
                    if a['valid_gt'] != b['valid_gt']:
                        raise ValueError('paired match GT count differs')
                    stage_result[stage] = dict(
                        valid_gt=a['valid_gt'], rssm_tp=a['tp'], gru_tp=b['tp'],
                        rssm_fn=a['fn'], gru_fn=b['fn'],
                        rssm_minus_gru_tp=a['tp'] - b['tp'])
                classes[class_name] = stage_result
            ranking = {}
            for class_name in ('all',) + CLASSES:
                ranking[class_name] = {}
                for arm, report in (('rssm', rssm), ('gru', gru)):
                    entry = report['report']['correlations'][class_name]
                    ranking[class_name][arm] = {
                        subset: {
                            key: entry[subset][key]
                            for key in (
                                'score_vs_iou_any', 'gt_class_score_vs_iou_any',
                                'score_vs_iou_same', 'quality_vs_iou_any',
                                'quality_vs_iou_same')
                        }
                        for subset in ('all', 'iou_any_gt_0_1',
                                       'same_class_iou_gt_0_1')
                    }
            match_per_seed[str(seed)] = dict(
                rssm_report=rssm['path'], gru_report=gru['path'],
                stages=classes, ranking=ranking)
        aggregate = {}
        for class_name in ('all',) + CLASSES:
            aggregate[class_name] = {}
            for stage in ('pre_nms', 'after_nms', 'post_nms'):
                rssm_tp = sum(
                    entry['stages'][class_name][stage]['rssm_tp']
                    for entry in match_per_seed.values())
                gru_tp = sum(
                    entry['stages'][class_name][stage]['gru_tp']
                    for entry in match_per_seed.values())
                valid_gt = sum(
                    entry['stages'][class_name][stage]['valid_gt']
                    for entry in match_per_seed.values())
                aggregate[class_name][stage] = dict(
                    valid_gt=valid_gt, rssm_tp=rssm_tp, gru_tp=gru_tp,
                    rssm_minus_gru_tp=rssm_tp - gru_tp)
        result['match_quality'] = dict(
            per_seed=match_per_seed, aggregate=aggregate,
            scope='official-style one-to-one candidate-space matching; not AP')
    write_json(args.out, result)
    print(markdown(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
