import importlib.util
from pathlib import Path
import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('tj4d_replication_test', ROOT/'tools/confirm_tj4d_complementary_readout.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
KEY = 'pts_bbox/KITTI/Overall_3D_moderate'


def metrics(gain=0.):
    d = {KEY: 42. + gain}
    for c, suffix in [('Car','strict'), ('Truck','strict'), ('Pedestrian','loose'), ('Cyclist','loose')]:
        d[f'pts_bbox/KITTI/{c}_3D_moderate_{suffix}'] = 40. + (2*gain if c in ('Car','Truck') else 0)
    return d


def curve(gains):
    return [dict(seed=s, epoch=e, metrics=metrics(g)) for s, g in gains.items() for e in range(12,17)]


def test_replication_gate_requires_each_seed_not_pooled_epoch_average():
    result = m.summarize(curve({19:1.1,20:.7}), metrics(), [19,20])
    assert result['mean_of_seed_windows'] > 42.8
    assert not result['both_new_seeds_replicate']
    assert result['per_seed']['19']['replication_gate']
    assert not result['automatic_long_training']
    assert not result['formal_effect_gate_all']


def test_peak_and_window_keep_all_five_rows():
    rows = curve({19:1.,20:1.})
    rows[2]['metrics'] = metrics(1.5)
    result = m.summarize(rows, metrics(), [19,20])
    assert result['both_new_seeds_replicate']
    assert result['per_seed']['19']['window_metrics'][KEY] == pytest.approx(43.1)
    assert result['per_seed']['19']['all_recorded_peak'] == dict(value=43.5,epoch=14)
    assert result['per_seed']['19']['n'] == 5


def test_missing_or_duplicate_epochs_are_rejected():
    rows = curve({19:1.,20:1.})
    with pytest.raises(ValueError,match='epoch'):
        m.summarize(rows[:-1],metrics(),[19,20])
    with pytest.raises(ValueError,match='epoch'):
        m.summarize(rows+[rows[0]],metrics(),[19,20])


def test_class_regression_cannot_be_hidden_by_overall():
    rows = curve({19:1.,20:1.})
    for row in rows:
        row['metrics']['pts_bbox/KITTI/Truck_3D_moderate_strict'] = 39.
    assert not m.summarize(rows,metrics(),[19,20])['both_new_seeds_replicate']


def test_routing_changes_only_car_geometry_and_truck_scores():
    boxes = torch.tensor([[10.,0.,-1.,2.,4.,2.,0.]]).repeat(4,1)
    scores = torch.tensor([.8,.7,.6,.5])
    record = dict(boxes=boxes.clone(),scores=scores.clone(),labels=torch.arange(4))
    refined = boxes.clone(); refined[:,2] += .4
    result = m.apply_outputs(record,refined,torch.tensor([.8]))
    assert torch.equal(result['boxes'][[0,1,3]],boxes[[0,1,3]])
    assert result['boxes'][2,2] == refined[2,2]
    assert torch.equal(result['scores'][:3],scores[:3])
    assert result['scores'][3] == pytest.approx((.5*.8)**.5)
    assert torch.equal(record['boxes'],boxes)
    assert torch.equal(record['scores'],scores)
    with pytest.raises(ValueError):
        m.apply_outputs(record,refined,torch.tensor([]))
    with pytest.raises(ValueError):
        m.apply_outputs(record,refined,torch.tensor([float('nan')]))


def test_empty_targets_and_fixed_xy_yaw():
    boxes = torch.tensor([[10.,0.,-1.,2.,4.,2.,0.]])
    record = dict(boxes=boxes,scores=torch.tensor([.5]),labels=torch.tensor([0]))
    out = m.apply_outputs(record,boxes,torch.tensor([]))
    assert torch.equal(out['boxes'],boxes)
    record['labels'] = torch.tensor([2])
    refined = boxes.clone();refined[:,0] += 1
    with pytest.raises(RuntimeError,match='xy/yaw'):
        m.apply_outputs(record,refined,torch.tensor([]))


def test_inventory_guard_detects_mutation(tmp_path):
    f = tmp_path/'a.pt';f.write_bytes(b'a')
    before = m.cache_inventory(tmp_path)
    f.write_bytes(b'bb')
    assert m.cache_inventory(tmp_path) != before


def test_no_false_independence_or_window_change():
    plan = dict(seeds=[19,20],epochs=16,window=[12,16],source_seed_independent=False,
        heldout_data_confirmation=False,score_rule='sqrt(source_score * predicted_original_3d_iou)')
    m.validate_plan(plan)
    with pytest.raises(ValueError,match='independence'):
        m.validate_plan(dict(plan,heldout_data_confirmation=True))
    with pytest.raises(ValueError,match='window'):
        m.validate_plan(dict(plan,window=[13,16]))
