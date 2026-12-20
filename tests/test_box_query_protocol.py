"""Provenance/negative gates: failure must not become launch-ready."""
import importlib.util
import json
from pathlib import Path
import pytest

ROOT=Path(__file__).parents[1]

def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m

p=load('bq_protocol',ROOT/'me_rssm/box_query/protocol.py')
cli=load('bq_cli',ROOT/'tools/box_query.py')


def test_registered_split_has_no_adjacent_group_or_val_overlap():
    import pickle
    plan=p.read_json(p.DEFAULT_PLAN);split=p.read_json(ROOT/plan['split_file'])
    a,b=set(split['fit']),set(split['calibration'])
    assert not a&b and sorted(a|b)==list(range(len(split['frame_ids'])))
    roles={i:'fit' if i in a else 'calibration' for i in a|b}
    for i in range(1,len(split['frame_ids'])):
        if split['frame_ids'][i]==split['frame_ids'][i-1]+1:
            assert roles[i]==roles[i-1]
    with open(ROOT/'data/TJ4D/TJ4D_infos_val.pkl','rb') as f:val=pickle.load(f)
    assert not set(split['frame_ids']) & {int(x['image']['image_idx']) for x in val}


def test_tampered_input_rejected(tmp_path):
    source=tmp_path/'source';source.write_text('a')
    plan=dict(input_sha256={str(source):p.sha256(source)})
    p.verify_inputs(plan)
    source.write_text('b')
    with pytest.raises(RuntimeError,match='input changed'):p.verify_inputs(plan)


def gate_fixture(tmp_path, **changes):
    plan_file=tmp_path/'plan.json'
    p.write_json(plan_file,dict(input_sha256={},target_overall_gain=2.,expected_source_parameter_sha256='source'))
    digest=p.sha256(plan_file)
    smoke=tmp_path/'smoke.json';oracle=tmp_path/'oracle.json'
    sm=dict(passed=True,real_data=True,plan_sha256=digest,anomaly_effective=False,
            source_parameters_unchanged=True,source_parameter_sha256='source',checks=[True,True])
    oc=dict(full_val=True,reference_ap_verified=True,bounded_oracle_gain=3.,plan_sha256=digest,
            source_parameter_sha256='source')
    for key,value in changes.items():
        (sm if key in sm and key not in ('full_val','reference_ap_verified','bounded_oracle_gain') else oc)[key]=value
    p.write_json(smoke,sm);p.write_json(oracle,oc)
    gate=tmp_path/'gate.json'
    p.write_json(gate,dict(ready=True,plan_sha256=digest,smoke_report=str(smoke),oracle_report=str(oracle),
        evidence_sha256={str(x.resolve()):p.sha256(x) for x in [smoke,oracle]}))
    return gate,plan_file


def test_complete_positive_gate_and_tamper(tmp_path):
    gate,plan=gate_fixture(tmp_path)
    assert p.validate_gate(gate,plan)['ready']
    smoke=tmp_path/'smoke.json';smoke.write_text(smoke.read_text()+' ')
    with pytest.raises(RuntimeError,match='evidence changed'):p.validate_gate(gate,plan)


@pytest.mark.parametrize('change',[
    dict(real_data=False),dict(reference_ap_verified=False),dict(full_val=False),
    dict(bounded_oracle_gain=.2),dict(anomaly_effective=True),dict(source_parameters_unchanged=False),
    dict(source_parameter_sha256='other'),dict(checks=[True,False]),dict(bounded_oracle_gain=None)])
def test_incomplete_or_insufficient_evidence_rejected(tmp_path,change):
    gate,plan=gate_fixture(tmp_path,**change)
    with pytest.raises(RuntimeError):p.validate_gate(gate,plan)


def test_gpu_guard_rejects_other_cards_and_busy_cards(monkeypatch):
    with pytest.raises(RuntimeError,match='only physical'):cli.gpu_guard(0)
    monkeypatch.setattr(cli.subprocess,'check_output',lambda *a,**k:'13000, 85')
    with pytest.raises(RuntimeError,match='occupied'):cli.gpu_guard(5)


def test_pilot_cache_never_counts_as_full_validation(tmp_path):
    plan=tmp_path/'plan';plan.write_text('{}')
    p.write_json(tmp_path/'manifest.json',dict(plan_sha256=p.sha256(plan),kind='features',full_dataset=False,files=[]))
    with pytest.raises(RuntimeError,match='pilot/incomplete'):cli.load_manifest(tmp_path,plan,'features')


def test_screen_subset_preserves_full_parent_indices():
    from types import SimpleNamespace
    plan=p.read_json(p.DEFAULT_PLAN);split=p.read_json(ROOT/plan['split_file'])
    args=SimpleNamespace(limit=0,screen_sample=True,kind='features',split='train')
    indices=cli.export_indices(args,plan,len(split['frame_ids']))
    assert indices==sorted(split['screen_fit']+split['screen_calibration'])
    assert set(split['screen_fit']) <= set(split['fit'])
    assert set(split['screen_calibration']) <= set(split['calibration'])
    assert len(indices)==544
    args.limit=1
    with pytest.raises(RuntimeError,match='screen-sample'):cli.export_indices(args,plan,len(split['frame_ids']))


def test_false_full_cache_and_wrong_inner_record_rejected(tmp_path):
    import torch
    plan=tmp_path/'plan.json';p.write_json(plan,dict(expected_source_parameter_sha256='source'))
    p.write_json(tmp_path/'manifest.json',dict(plan_sha256=p.sha256(plan),kind='features',full_dataset=True,
        source_parameter_sha256='source',legacy_box3d=True,pipeline_gt_coordinates_verified=True,
        indices=[0,2],count=2,dataset_count=3,files=[]))
    with pytest.raises(RuntimeError,match='falsely claims full'):cli.load_manifest(tmp_path,plan,'features')
    shard=tmp_path/'record.pt';torch.save(dict(index=0,sample_id=7),shard)
    with pytest.raises(RuntimeError,match='record/manifest'):
        cli.load_record(tmp_path,dict(path='record.pt',index=1,sample_id=7))


def test_legacy_box3d_enabled_before_cli_framework_imports():
    import training_old_version
    assert training_old_version.get_old_version()


def test_resume_keeps_unsaved_val_history_for_all_recorded_peak(tmp_path):
    curves=[dict(reader_epoch=12,ap=40.),dict(reader_epoch=13,ap=45.)]
    kept=p.resume_curve(curves,13,tmp_path,"reader_epoch")
    assert kept==curves[:1]
    current=kept+[dict(reader_epoch=13,ap=42.)]
    history=p.recorded_curves(tmp_path,current)
    assert max(history,key=lambda r:r["ap"])["ap"]==45.
    assert max(current,key=lambda r:r["ap"])["ap"]==42.


def test_formal_config_name_selects_tj4d_runtime_copy_contract():
    name="TJ4D-box_query_v1.py"
    assert "tj4d" in name.lower()[:5]
    plan=p.read_json(p.DEFAULT_PLAN)
    assert plan["input_sha256"]["tools/eval_tools/TJ4D-kitti_dataset.py"]==plan["input_sha256"]["mmdet3d/datasets/kitti_dataset.py"]


def test_refused_existing_output_not_modified_by_failure_receipt(tmp_path,monkeypatch):
    from types import SimpleNamespace
    plan=tmp_path/"plan.json";p.write_json(plan,dict(input_sha256={}))
    out=tmp_path/"cache";out.mkdir();(out/"manifest.json").write_text("original")
    args=SimpleNamespace(command="export",plan=plan,out=out)
    monkeypatch.setattr(cli,"parser",lambda:SimpleNamespace(parse_args=lambda:args))
    def refuse(*args):raise RuntimeError("destination exists")
    monkeypatch.setattr(cli,"export",refuse)
    with pytest.raises(RuntimeError,match="destination exists"):cli.main()
    assert (out/"manifest.json").read_text()=="original"
    assert not (out/"FAILED.json").exists()


def test_explicit_resume_archives_old_status_instead_of_erasing(tmp_path):
    (tmp_path/"FINISHED.json").write_text("old success")
    (tmp_path/"FAILED.json").write_text("old failed attempt")
    p.archive_status(tmp_path)
    assert not (tmp_path/"FINISHED.json").exists() and not (tmp_path/"FAILED.json").exists()
    archived={x.read_text() for x in tmp_path.glob("prior_*.json")}
    assert archived=={"old success","old failed attempt"}
