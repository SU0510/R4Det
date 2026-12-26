"""Fail-closed provenance, cache and launch contracts (stdlib only)."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_PLAN = ROOT / 'me_rssm/box_query/experiment_v1.json'
SOURCE_PATHS = [
    'mmdet3d/models/detectors/R4Det.py',
    'mmdet3d/models/detectors/box_query_r4det.py',
    'mmdet3d/models/detectors/__init__.py',
    'me_rssm/box_query/reader.py', 'me_rssm/box_query/dataset.py',
    'me_rssm/box_query/hooks.py', 'me_rssm/box_query/protocol.py',
    'tools/box_query.py', 'me_rssm/configs/TJ4D-box_query_v1.py',
    'me_rssm/box_query/screen.py', 'tools/prepare_box_query_v1.sh',
    'training_old_version.py', 'tools/train_vod.py', 'tools/train_vod_runtime.py',
    'me_rssm/sanity/diag_entry_legacy_exec.py',
    'me_rssm/motion_evidence_rssm.py',
    'mmdet3d/models/fusion_layers/rssm_fusion.py',
    'mmdet3d/models/fusion_layers/geometry_multiscale_fusion.py',
    'mmdet3d/models/dense_heads/anchor3d_head.py',
    'mmdet3d/core/bbox/coders/delta_xyzwhlr_bbox_coder.py',
    'mmdet3d/datasets/TJ4D_dataset.py',
    'mmdet3d/datasets/pipelines/formating.py',
    'mmdet3d/datasets/pipelines/loading.py',
]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def source_tensor_digest(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        if not name.startswith('box_query_reader.'):
            digest.update(name.encode())
            digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def verify_inputs(plan):
    if plan.get('name') == 'box_query_v1' and set(plan.get('implementation_sha256', {})) != set(SOURCE_PATHS):
        raise RuntimeError('implementation seal is missing/incomplete')
    for path, expected in plan['input_sha256'].items():
        if sha256(ROOT / path) != expected:
            raise RuntimeError('protocol input changed: ' + path)
    for path, expected in plan.get('implementation_sha256', {}).items():
        if sha256(ROOT / path) != expected:
            raise RuntimeError('implementation changed: ' + path)


def validate_gate(path, plan_path=DEFAULT_PLAN):
    plan = read_json(plan_path)
    verify_inputs(plan)
    gate = read_json(path)
    plan_hash = sha256(plan_path)
    if not gate.get('ready') or gate.get('plan_sha256') != plan_hash:
        raise RuntimeError('missing/stale/non-ready box-query training gate')
    reports = {str(Path(gate[key]).resolve()) for key in ('smoke_report', 'oracle_report')}
    if set(gate.get('evidence_sha256', {})) != reports:
        raise RuntimeError('gate must bind both exact evidence files')
    for report, digest in gate['evidence_sha256'].items():
        if sha256(report) != digest:
            raise RuntimeError('gate evidence changed: ' + report)
    smoke = read_json(gate['smoke_report'])
    oracle = read_json(gate['oracle_report'])
    if any(r.get('plan_sha256') != plan_hash for r in (smoke, oracle)):
        raise RuntimeError('evidence protocol mismatch')
    if (not smoke.get('passed') or not smoke.get('real_data') or
            smoke.get('anomaly_effective', True) or not smoke.get('source_parameters_unchanged') or
            not smoke.get('checks') or not all(smoke['checks'])):
        raise RuntimeError('real-data smoke/frozen-source checks have not passed')
    if any(r.get('source_parameter_sha256') != plan['expected_source_parameter_sha256']
           for r in (smoke, oracle)):
        raise RuntimeError('evidence used different frozen source tensors')
    if not oracle.get('full_val') or not oracle.get('reference_ap_verified'):
        raise RuntimeError('oracle is not a full validated source replay')
    gain = oracle.get('bounded_oracle_gain')
    if gain is None or gain < plan['target_overall_gain']:
        raise RuntimeError('bounded oracle does not meet the pre-registered effect-space gate')
    return gate


def resume_curve(curves, start, out, epoch_key):
    """Never erase recorded val just because its checkpoint was not saved."""
    import time
    if any(row[epoch_key] >= start for row in curves):
        write_json(Path(out) / ('resume_curve_archive_%d.json' % time.time_ns()), curves)
    return [row for row in curves if row[epoch_key] < start]


def recorded_curves(out, current):
    history = list(current)
    for path in sorted(Path(out).glob('resume_curve_archive_*.json')):
        history.extend(read_json(path))
    return history


def archive_status(out):
    """An explicit resume preserves old receipts but exposes only current status."""
    import time
    for name in ('FINISHED.json','FAILED.json'):
        path = Path(out) / name
        if path.exists():
            path.replace(Path(out) / ('prior_%d_%s' % (time.time_ns(), name)))
