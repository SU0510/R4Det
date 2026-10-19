"""CPU contracts for bottom-z-fixed Truck w/l/h repair."""
import importlib.util
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).parents[1]


def standalone(name, alias):
    spec = importlib.util.spec_from_file_location(
        alias, ROOT / ('me_rssm/box_query/' + name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


core = standalone('reader', 'truck_size_reader_contract')
targets = standalone('truck_size', 'truck_size_targets_contract')


@pytest.fixture(autouse=True)
def isolate_cpu_runtime():
    threads, state = torch.get_num_threads(), torch.get_rng_state()
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.set_rng_state(state)


@pytest.fixture
def scene():
    torch.manual_seed(17)
    torch.set_num_threads(2)
    boxes = torch.tensor([[3., 2., 4., 2., 4., 2., .3],
                          [4., 3., 3., 3., 6., 3., -.7]])
    obs = dict(bev=torch.randn(8, 12, 10),
               img_feats=[torch.randn(8, 12, 16), torch.randn(8, 6, 8)],
               points=torch.empty(0, 5),
               lidar2img=torch.eye(4),
               image_hw=(24, 32))
    reader = core.BoxQueryReader(
        bev_channels=8, image_channels=8, dim=16, num_layers=2, heads=2,
        image_levels=(0, 1), pc_range=(0, 0, -4, 10, 12, 10),
        radar_channels=5, use_image=True, use_radar=False,
        bounds=(.7, .7, .7), geometry_mode='dims')
    return reader, boxes, obs


def test_dimension_codec_preserves_bottom_xy_yaw_and_zero_identity():
    boxes = torch.tensor([[3., 2., 4., 2., 4., 2., .3],
                          [4., 3., 3., 3., 6., 3., -.7]])
    zero = core.update_box_dimensions(boxes, torch.zeros(2, 3),
                                      (.7, .7, .7))
    assert torch.equal(zero, boxes)
    code = torch.full((2, 3), 20.)
    changed = core.update_box_dimensions(boxes, code, (.7, .7, .7))
    assert torch.equal(changed[:, :3], boxes[:, :3])
    assert torch.equal(changed[:, 6], boxes[:, 6])
    assert torch.allclose(changed[:, 3:6], boxes[:, 3:6] * torch.exp(torch.tensor(.7)))


def test_reader_zero_identity_and_only_truck_changes(scene):
    reader, boxes, obs = scene
    result = reader(boxes, torch.tensor([.8, .6]), torch.tensor([2, 3]), obs)
    assert torch.equal(result['boxes'], boxes)
    baseline = dict(boxes_3d=type('Boxes', (), {'tensor': boxes.clone()})(),
                    labels_3d=torch.tensor([2, 3]),
                    scores_3d=torch.tensor([.8, .6]))
    output, _ = core.refine_truck_dimensions(reader, baseline, obs)
    assert torch.equal(output['boxes_3d'].tensor, boxes)
    for layer in reader.layers:
        torch.nn.init.constant_(layer.delta.bias, .5)
    output, _ = core.refine_truck_dimensions(reader, baseline, obs)
    assert torch.equal(output['boxes_3d'].tensor[0], boxes[0])
    assert not torch.equal(output['boxes_3d'].tensor[1], boxes[1])
    assert torch.equal(output['boxes_3d'].tensor[1, :3], boxes[1, :3])
    assert torch.equal(output['boxes_3d'].tensor[1, 6], boxes[1, 6])
    assert torch.equal(output['labels_3d'], baseline['labels_3d'])
    assert torch.equal(output['scores_3d'], baseline['scores_3d'])


def test_target_policy_tp_unrepairable_repairable_and_bound():
    gt = torch.tensor([[0., 0., -1., 2., 4., 2., 0.]])
    proposal = torch.tensor([
        [0., 0., -1., 2., 4., 2., 0.],       # original TP
        [10., 10., -1., 2., 4., 2., 0.],      # no close center
        [0., 0., -1., 1., 2., 1., 0.],        # reachable size-only FN
        [0., 0., -1., .4, .8, .4, 0.],        # dimensions outside bound
    ])
    out = targets.build_targets(proposal, gt, torch.tensor([3]), bound=.7)
    assert out['original_tp'].tolist() == [True, False, False, False]
    assert out['repairable'].tolist() == [False, False, True, False]
    assert torch.equal(out['target_code'][0], torch.zeros(3))
    assert torch.equal(out['target_code'][1], torch.zeros(3))
    assert torch.allclose(out['target_code'][2], torch.log(torch.tensor([2., 2., 2.])))
    assert torch.equal(out['target_code'][3], torch.zeros(3))
    assert out['out_of_bound'].tolist()[3]


def test_nonempty_proposals_without_truck_gt_are_identity_negatives():
    proposals = torch.tensor([[1., 2., -1., 2., 4., 2., .1],
                              [3., 4., -1., 2.5, 5., 2.5, -.2]])
    gt = torch.tensor([[0., 0., -1., 2., 4., 2., 0.]])
    out = targets.build_targets(proposals, gt, torch.tensor([2]), bound=.7)
    assert out['target_code'].shape == (2, 3)
    assert torch.equal(out['target_code'], torch.zeros(2, 3))
    assert not out['repairable'].any()
    assert not out['original_tp'].any()
    assert not out['out_of_bound'].any()
    assert not out['source_iou'].any()
    assert not out['teacher_iou'].any()
    assert torch.equal(out['teacher_boxes'], torch.zeros(2, 7))
    assert torch.equal(out['assigned_gt'], torch.zeros(2, dtype=torch.long))


def test_score_strata_have_equal_mass():
    scores = torch.tensor([.001, .005, .02, .08, .12, .2, .3, .9])
    weights, strata = targets.score_stratum_weights(scores)
    assert strata.tolist() == [0, 0, 1, 1, 2, 2, 3, 3]
    for index in range(4):
        assert torch.isclose(weights[strata == index].sum(), torch.tensor(2.))


def test_default_full_reader_contract_is_unchanged(scene):
    reader, boxes, obs = scene
    full = core.BoxQueryReader(
        bev_channels=8, image_channels=8, dim=16, num_layers=2, heads=2,
        image_levels=(0, 1), pc_range=(0, 0, -4, 10, 12, 10),
        radar_channels=5, use_image=True, use_radar=False)
    assert full.geometry_mode == 'full' and full.code_size == 4
    assert full.layers[0].delta.out_features == 4
    result = full(boxes, torch.tensor([.8, .6]), torch.tensor([2, 3]), obs)
    assert torch.equal(result['boxes'], boxes)
