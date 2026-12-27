#!/usr/bin/env python3
"""Build the stopped Q-integration 24e diagnosis evidence.

Reads only persisted run logs/checkpoints/results.  It does not train or modify
predictions.  The report separates:
  1. full-model training effect (Q-on validation vs three-seed baseline);
  2. same-checkpoint deployment effect (Q-on minus Q-off at ep18/ep20).
"""
import hashlib
import json
import math
from pathlib import Path

ROOT = Path('/data/lurui/work_dirs')
Q_WD = ROOT / 'q_integration_matched24e_n3_bptt0_seed0_20261029_r2'
REF_WDS = {
    'seed0': ROOT / 'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022',
    'seed1': ROOT / 'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed1_20261027',
    'seed2': ROOT / 'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed2_20261028',
}
OUT = Path('docs/evidence/q_integration_matched24e_stop_ep20_20261029.json')
MAIN = 'pts_bbox/KITTI/Overall_3D_moderate'
CLASS_KEYS = {
    'Car_3D_strict': 'pts_bbox/KITTI/Car_3D_moderate_strict',
    'Truck_3D_strict': 'pts_bbox/KITTI/Truck_3D_moderate_strict',
    'Ped_3D_loose': 'pts_bbox/KITTI/Pedestrian_3D_moderate_loose',
    'Cyc_3D_loose': 'pts_bbox/KITTI/Cyclist_3D_moderate_loose',
}


def load_val_curve(wd):
    by_epoch = {}
    for path in sorted(wd.glob('*.log.json')):
        for line in path.read_text(errors='ignore').splitlines():
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get('mode') == 'val' and MAIN in rec:
                by_epoch[int(rec['epoch'])] = rec
    return by_epoch


def window(records, start, end, key=MAIN):
    vals = [float(records[e][key]) for e in range(start, end + 1)]
    return {'start': start, 'end': end, 'n': len(vals),
            'values': vals, 'mean': sum(vals) / len(vals)}


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def eval_summary(name):
    path = Q_WD / name / 'result.json'
    data = json.loads(path.read_text())
    metric_keys = [k for k in data if k.startswith('pts_bbox/KITTI/')]
    return {
        'result_json': str(path),
        'sha256': sha256(path),
        'metric_count': len(metric_keys),
        'all_metrics_finite': all(
            isinstance(data[k], (int, float)) and math.isfinite(float(data[k]))
            for k in metric_keys),
        'metrics_81': data,
    }


def main():
    q = load_val_curve(Q_WD)
    refs = {name: load_val_curve(wd) for name, wd in REF_WDS.items()}
    q5 = window(q, 12, 16)
    q7 = window(q, 12, 18)
    ref5 = {name: window(v, 12, 16) for name, v in refs.items()}
    ref7 = {name: window(v, 12, 18) for name, v in refs.items()}
    ref_means = [ref5[name]['mean'] for name in ('seed0', 'seed1', 'seed2')]
    ref_mean = sum(ref_means) / 3
    ref_std = math.sqrt(sum((x - ref_mean) ** 2 for x in ref_means) / 2)
    q_classes = {label: window(q, 12, 16, key)['mean']
                 for label, key in CLASS_KEYS.items()}
    ref_classes = {}
    for name, recs in refs.items():
        ref_classes[name] = {
            label: window(recs, 12, 16, key)['mean']
            for label, key in CLASS_KEYS.items()}

    peak_epoch = max(q, key=lambda e: q[e][MAIN])
    saved_epochs = [e for e in q if (Q_WD / ('epoch_%d.pth' % e)).exists()]
    best_saved_epoch = max(saved_epochs, key=lambda e: q[e][MAIN])

    evals = {name: eval_summary(name) for name in (
        'q_ep18_qoff', 'q_ep18_qon', 'q_ep20_qoff', 'q_ep20_qon')}
    same_ckpt = {}
    for ep in (18, 20):
        off = evals['q_ep%d_qoff' % ep]['metrics_81']
        on = evals['q_ep%d_qon' % ep]['metrics_81']
        keys = [k for k in on if k.startswith('pts_bbox/KITTI/')]
        diffs = [on[k] - off[k] for k in keys]
        same_ckpt[str(ep)] = {
            'overall_3d_moderate': {
                'qoff': off[MAIN], 'qon': on[MAIN], 'delta': on[MAIN] - off[MAIN]},
            'overall_bev_moderate': {
                'qoff': off['pts_bbox/KITTI/Overall_BEV_moderate'],
                'qon': on['pts_bbox/KITTI/Overall_BEV_moderate'],
                'delta': on['pts_bbox/KITTI/Overall_BEV_moderate'] -
                         off['pts_bbox/KITTI/Overall_BEV_moderate']},
            'overall_2d_moderate': {
                'qoff': off['pts_bbox/KITTI/Overall_2D_moderate'],
                'qon': on['pts_bbox/KITTI/Overall_2D_moderate'],
                'delta': on['pts_bbox/KITTI/Overall_2D_moderate'] -
                         off['pts_bbox/KITTI/Overall_2D_moderate']},
            'class_3d': {
                label: {'qoff': off[key], 'qon': on[key], 'delta': on[key] - off[key]}
                for label, key in CLASS_KEYS.items()},
            'delta_81': {
                'positive': sum(x > 1e-9 for x in diffs),
                'negative': sum(x < -1e-9 for x in diffs),
                'zero': sum(abs(x) <= 1e-9 for x in diffs),
                'mean_abs': sum(abs(x) for x in diffs) / len(diffs),
                'max_positive': max(diffs),
                'max_negative': min(diffs)},
            'vs_seed0_same_epoch': {
                'seed0_training_val_3d_moderate': refs['seed0'][ep][MAIN],
                'qoff_delta': off[MAIN] - refs['seed0'][ep][MAIN],
                'qon_delta': on[MAIN] - refs['seed0'][ep][MAIN]},
        }

    payload = {
        'schema_version': 1,
        'date_utc': '2026-10-29',
        'run': str(Q_WD),
        'status': 'INTENTIONALLY_STOPPED_AT_EP21_LATEST_SAVED_EP20',
        'attempt1': {
            'work_dir': str(ROOT / 'q_integration_matched24e_n3_bptt0_seed0_20261028'),
            'source_commit': '8269eb34597586b5543f83ca9c3d399ff100356c',
            'failure': 'ValueError: nonfinite decoded quality boxes',
            'epoch': 1,
            'iter_between': [100, 149],
            'checkpoint': None,
            'validation': None,
            'ap': None},
        'attempt2': {
            'source_commit': '78b678dfa5815b403ba8ccb57b236928f1c7af60',
            'stopped_requested_by_user_at_epoch': 21,
            'latest_complete_val_epoch': max(q),
            'latest_checkpoint': 'epoch_20.pth',
            'val_epochs': sorted(q),
            'checkpoints': ['epoch_%d.pth' % e for e in sorted(saved_epochs)],
        },
        'curve_overall_moderate': {
            str(e): {
                '3d': q[e][MAIN],
                'bev': q[e]['pts_bbox/KITTI/Overall_BEV_moderate'],
                '2d': q[e]['pts_bbox/KITTI/Overall_2D_moderate'],
            } for e in sorted(q)},
        'curve_3d_moderate': {str(e): q[e][MAIN] for e in sorted(q)},
        'fixed_windows': {
            'q_ep12_16': q5,
            'q_ep12_18': q7,
            'seed_reference_ep12_16': ref5,
            'seed_reference_ep12_18': ref7,
            'three_seed_mean_ep12_16': ref_mean,
            'three_seed_sample_std_ep12_16': ref_std,
            'three_seed_range_ep12_16': max(ref_means) - min(ref_means),
            'q_minus_seed0_ep12_16': q5['mean'] - ref5['seed0']['mean'],
            'q_minus_three_seed_mean_ep12_16': q5['mean'] - ref_mean,
        },
        'peak': {'value': q[peak_epoch][MAIN], 'epoch': peak_epoch},
        'best_saved': {'value': q[best_saved_epoch][MAIN], 'epoch': best_saved_epoch},
        'class_ep12_16': {'q': q_classes, 'references': ref_classes},
        'independent_eval': evals,
        'same_checkpoint_qoff_qon': same_ckpt,
        'decision': {
            'full_training_candidate_gate': 'FAIL',
            'reason': ('Q ep12-16 is below seed0 matched baseline by %.4f, '
                       'so the preregistered >= +0.50 gate cannot pass.' %
                       (q5['mean'] - ref5['seed0']['mean'])),
            'deployment_reranking': 'POSITIVE_BUT_NARROW',
            'interpretation': ('Q-on ranking improves the same checkpoint by '
                               '+0.4773/+0.2927 at ep18/ep20, but Q auxiliary '
                               'training changes shared non-Q weights and the '
                               'resulting Q-off checkpoint is -2.6244/-1.4064 '
                               'vs seed0 at the same epochs. Do not seed-replicate '
                               'the full Q integration; any next Q study must '
                               'isolate or stop the shared-feature gradient.')},
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    print(OUT)
    print(json.dumps({
        'q_ep12_16': q5['mean'],
        'q_minus_seed0': q5['mean'] - ref5['seed0']['mean'],
        'q_minus_3seed': q5['mean'] - ref_mean,
        'same_ckpt_delta_ep18': same_ckpt['18']['overall_3d_moderate']['delta'],
        'same_ckpt_delta_ep20': same_ckpt['20']['overall_3d_moderate']['delta'],
        'qoff_vs_seed0_ep18': same_ckpt['18']['vs_seed0_same_epoch']['qoff_delta'],
        'qoff_vs_seed0_ep20': same_ckpt['20']['vs_seed0_same_epoch']['qoff_delta'],
    }, indent=2))


if __name__ == '__main__':
    main()
