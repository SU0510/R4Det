"""Only unchanged full prediction payload can cross the paired-reference revision."""
import copy
import importlib.util
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('paired', Path(__file__).resolve().parents[1] / 'tools/run_box_query_paired_screen.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)


@pytest.fixture
def artifacts(tmp_path, monkeypatch):
    old = dict(expected_source_overall_3d=42.1124, operational_revision='old',
               expected_source_parameter_sha256='frozen', input_sha256={}, reader={'dim': 128})
    a, b = tmp_path/'old.json', tmp_path/'new.json'
    m.p.write_json(a, old)
    new = copy.deepcopy(old)
    new.update(expected_source_overall_3d=42.1288, operational_revision='paired',
               paired_reference={'parent_plan_sha256': m.p.sha256(a)})
    new['input_sha256'][m.ADDENDUM] = 'sealed'
    m.p.write_json(b, new)
    source = tmp_path/'source'
    source.mkdir()
    (source/'predictions.pt').write_bytes(b'unchanged')
    m.p.write_json(source/'manifest.json', dict(plan_sha256=m.p.sha256(a), kind='predictions',
        split='val', full_dataset=True, count=2040, dataset_count=2040, indices=list(range(2040)),
        source_parameter_sha256='frozen', legacy_box3d=True, pipeline_gt_coordinates_verified=True,
        files=[dict(path='predictions.pt', sha256=m.p.sha256(source/'predictions.pt'))]))
    monkeypatch.setattr(m.p, 'verify_inputs', lambda plan: None)
    return a, b, source, tmp_path/'destination'


def test_unchanged_payload_carries_parent_provenance(artifacts):
    a, b, source, out = artifacts
    before = (source/'manifest.json').read_bytes()
    result = m.migrate_predictions(a, b, source, out)
    assert result['plan_sha256'] == m.p.sha256(b)
    assert result['artifact_reuse']['parent_manifest_sha256'] == m.p.sha256(source/'manifest.json')
    assert (source/'manifest.json').read_bytes() == before
    assert (out/'predictions.pt').read_bytes() == b'unchanged'
    assert not (out/'launch_gate.json').exists()
    with pytest.raises(RuntimeError, match='exists'):
        m.migrate_predictions(a, b, source, out)


@pytest.mark.parametrize('case', ['reader', 'payload', 'partial', 'parent'])
def test_reject_invalid_migration(artifacts, case):
    a, b, source, out = artifacts
    if case == 'reader':
        d=m.p.read_json(b);d['reader']['dim']=256;m.p.write_json(b,d)
    elif case == 'payload':
        (source/'predictions.pt').write_bytes(b'tampered')
    elif case == 'partial':
        f=source/'manifest.json';d=m.p.read_json(f);d['indices']=list(range(10));m.p.write_json(f,d)
    else:
        d=m.p.read_json(b);d['paired_reference']['parent_plan_sha256']='wrong';m.p.write_json(b,d)
    with pytest.raises(RuntimeError):
        m.migrate_predictions(a, b, source, out)
    assert not out.exists()
