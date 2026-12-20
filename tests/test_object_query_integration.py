"""CPU acceptance tests for the real object-query state/aggregation/head.

These tests intentionally use the production modules and native
``LiDARInstance3DBoxes`` inputs.  They do not substitute fake producers for the
state, geometry aggregation, or detection head.  CUDA is never initialized.
"""

import inspect
import math
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# All training entry points import the legacy Box3D branch before mmdet3d.
import training_old_version  # noqa: E402

training_old_version.use_old_version()

state_module = pytest.importorskip('me_rssm.object_query.state')
aggregation_module = pytest.importorskip('me_rssm.object_query.aggregation')
head_module = pytest.importorskip('me_rssm.object_query.head')
bbox_module = pytest.importorskip('mmdet3d.core.bbox')

ObjectQueryRSSM = state_module.ObjectQueryRSSM
ObjectGeometryAggregation = aggregation_module.ObjectGeometryAggregation
ObjectQueryHead = head_module.ObjectQueryHead
LiDARInstance3DBoxes = bbox_module.LiDARInstance3DBoxes


_F = 8
_BEV = 8
_IMAGE = 12
_PC_RANGE = (0.0, -4.0, -2.0, 8.0, 4.0, 4.0)
_DEPTH_RANGE = (1.0, 5.0, 1.0)
_PROJECTION = torch.tensor(
    [[1.0, 0.0, 4.0, 0.0],
     [0.0, 1.0, 6.0, 0.0],
     [0.0, 0.0, 1.0, 0.0],
     [0.0, 0.0, 0.0, 1.0]],
    dtype=torch.float32,
)


@pytest.fixture(autouse=True)
def _isolated_cpu_runtime():
    threads = torch.get_num_threads()
    rng = torch.get_rng_state()
    torch.set_num_threads(2)
    try:
        yield
    finally:
        torch.set_num_threads(threads)
        torch.set_rng_state(rng)


def _make_head(mode='deterministic', seed=17):
    torch.manual_seed(seed)
    head = ObjectQueryHead(
        num_classes=4,
        num_queries=8,
        num_memory=4,
        embed_dims=_F,
        hidden_dim=8,
        latent_dim=4,
        num_layers=2,
        pc_range=_PC_RANGE,
        aggregation=dict(
            type='ObjectGeometryAggregation',
            feature_dim=_F,
            img_channels=(_F,),
            bev_channels=_BEV,
            pc_range=_PC_RANGE,
            depth_range=_DEPTH_RANGE,
            num_learnable_points=2,
            bev_x_is_height=True,
        ),
        state_mode=mode,
        kl_weight=0.1,
        test_cfg=dict(score_thr=0.0, max_num=8),
    )
    with torch.no_grad():
        anchors = head.init_anchors.clone()
        anchors[:, 0] = 4.0
        anchors[:, 1] = torch.linspace(-2.0, 2.0, head.num_queries)
        anchors[:, 2] = 2.0
        anchors[:, 3:6] = torch.log(torch.tensor([2.0, 4.0, 2.0]))
        anchors[:, 6] = 0.0
        anchors[:, 7] = 1.0
        head.init_anchors.copy_(anchors)
    head.train()
    return head


def _observation(batch_size=1, requires_grad=False):
    torch.manual_seed(23)
    bev = torch.randn(batch_size, _BEV, _BEV, _BEV)
    image = torch.randn(batch_size, _F, _IMAGE, _IMAGE)
    depth = torch.full((batch_size, 4, _IMAGE, _IMAGE), 0.25)
    if requires_grad:
        bev.requires_grad_()
        image.requires_grad_()
        depth.requires_grad_()
    return {
        'bev': bev,
        'img_feats': [image],
        'depth_probs': depth,
        'lidar2img': _PROJECTION.unsqueeze(0).repeat(batch_size, 1, 1),
        'image_hw': torch.tensor([[_IMAGE, _IMAGE]]).repeat(batch_size, 1),
    }


def _ground_truth(batch_size=1):
    boxes = LiDARInstance3DBoxes(torch.tensor(
        [[4.0, 0.0, 1.0, 2.0, 4.0, 2.0, 0.2]],
        dtype=torch.float32))
    return [boxes.clone() for _ in range(batch_size)], [
        torch.tensor([2], dtype=torch.long) for _ in range(batch_size)]


def _state_copy(state):
    return {key: value.clone() for key, value in state.items()}


def _assert_state_equal(actual, expected):
    assert set(actual) == set(expected)
    for key in sorted(expected):
        assert torch.equal(actual[key], expected[key]), key


def _loss_sum(head, prediction, boxes, labels):
    losses = head.loss(prediction, boxes, labels)
    assert losses
    for name, value in losses.items():
        assert torch.is_tensor(value), name
        assert value.numel() == 1, name
        assert torch.isfinite(value).all(), name
    return sum(losses.values()), losses


def _assert_nonzero_finite_grad(tensor, name):
    assert tensor.grad is not None, name
    assert torch.isfinite(tensor.grad).all(), name
    assert tensor.grad.norm() > 0, name


@pytest.mark.parametrize('mode', ['deterministic', 'rssm'])
def test_two_frame_native_loss_and_backward_both_modes(mode):
    head = _make_head(mode)
    observation = _observation()
    boxes, labels = _ground_truth()
    state = None
    total = 0.0
    seen_kl = []
    for _ in range(2):
        prediction = head.forward_frame(
            observation, state=state,
            valid_mask=torch.tensor([True]), deterministic=False)
        assert len(prediction['all_cls_scores']) == 2
        assert prediction['all_cls_scores'][-1].shape == (1, 8, 4)
        assert prediction['all_anchors'][-1].shape == (1, 8, 8)
        loss, terms = _loss_sum(head, prediction, boxes, labels)
        total = total + loss
        seen_kl.append(terms['loss_kl'].detach())
        state = prediction['state']
    total.backward()

    if mode == 'deterministic':
        assert all(float(value) == 0.0 for value in seen_kl)
    else:
        assert all(float(value) >= 0.0 for value in seen_kl)

    _assert_nonzero_finite_grad(head.init_features, 'init_features')
    _assert_nonzero_finite_grad(
        head.state_module.transition.weight_ih, 'state.transition')
    _assert_nonzero_finite_grad(
        head.refine_anchor[0][0].weight, 'query.refine_anchor')
    _assert_nonzero_finite_grad(
        head.aggregation.output_projection.weight, 'aggregation.projection')


def test_empty_gt_is_finite_and_backward():
    head = _make_head('deterministic')
    prediction = head.forward_frame(
        _observation(), state=None, valid_mask=torch.tensor([True]),
        deterministic=True)
    empty_boxes = LiDARInstance3DBoxes(torch.empty(0, 7))
    labels = [torch.empty(0, dtype=torch.long)]
    loss, terms = _loss_sum(head, prediction, [empty_boxes], labels)
    assert float(terms['loss_bbox']) == 0.0
    loss.backward()
    for name, parameter in head.named_parameters():
        if parameter.grad is not None:
            assert torch.isfinite(parameter.grad).all(), name


def test_invalid_initial_frame_returns_the_empty_state():
    head = _make_head('rssm')
    expected = _state_copy(head._empty_state(1, 'cpu'))
    prediction = head.forward_frame(
        _observation(), state=None, valid_mask=torch.tensor([False]),
        deterministic=True)
    _assert_state_equal(prediction['state'], expected)
    assert not prediction['state']['valid'].any()


def test_invalid_middle_frame_preserves_state_exactly():
    head = _make_head('rssm')
    observation = _observation()
    first = head.forward_frame(
        observation, state=None, valid_mask=torch.tensor([True]),
        deterministic=True)
    before = _state_copy(first['state'])
    second = head.forward_frame(
        observation, state=before, valid_mask=torch.tensor([False]),
        deterministic=True)
    _assert_state_equal(second['state'], before)


def test_invalid_batch_sample_cannot_leak_into_valid_sample_state():
    head = _make_head('rssm')
    observation = _observation(batch_size=2)
    first = head.forward_frame(
        observation, state=None, valid_mask=torch.tensor([True, True]),
        deterministic=True)
    before = _state_copy(first['state'])
    second = head.forward_frame(
        observation, state=before, valid_mask=torch.tensor([True, False]),
        deterministic=True)
    for key, value in before.items():
        assert torch.equal(second['state'][key][1], value[1]), key


def test_previous_feature_h_and_z_keep_cross_frame_gradients():
    head = _make_head('rssm')
    observation = _observation()
    with torch.no_grad():
        first = head.forward_frame(
            observation, state=None, valid_mask=torch.tensor([True]),
            deterministic=False)
    state = _state_copy(first['state'])
    for key in ('feature', 'h', 'z'):
        state[key].requires_grad_()
    second = head.forward_frame(
        observation, state=state, valid_mask=torch.tensor([True]),
        deterministic=False)
    loss = (second['all_cls_scores'][-1].square().mean()
            + second['all_anchors'][-1].square().mean()
            + second['kl_loss'])
    loss.backward()
    for key in ('feature', 'h', 'z'):
        _assert_nonzero_finite_grad(state[key], 'previous.' + key)


def test_initial_features_are_not_discarded_by_prior_feature():
    head = _make_head('deterministic')
    prediction = head.forward_frame(
        _observation(), state=None, valid_mask=torch.tensor([True]),
        deterministic=True)
    loss = (prediction['all_cls_scores'][-1].square().mean()
            + prediction['all_anchors'][-1].square().mean())
    loss.backward()
    _assert_nonzero_finite_grad(head.init_features, 'init_features')


def test_yaw_updates_by_a_visible_amount():
    head = _make_head('deterministic')
    with torch.no_grad():
        for block in head.refine_anchor:
            block[-1].weight.zero_()
            block[-1].bias.zero_()
            block[-1].bias[6] = 3.0
            block[-1].bias[7] = -3.0
        head.box_head.weight.zero_()
        head.box_head.bias.zero_()
    prediction = head.forward_frame(
        _observation(), state=None, valid_mask=torch.tensor([True]),
        deterministic=True)
    initial_yaw = torch.atan2(head.init_anchors[:, 6], head.init_anchors[:, 7])
    final = prediction['all_anchors'][-1]
    final_yaw = torch.atan2(final[..., 6], final[..., 7])
    delta = torch.atan2(torch.sin(final_yaw - initial_yaw),
                        torch.cos(final_yaw - initial_yaw))
    assert float(delta.abs().max()) > 0.1


def test_birth_slot_ids_do_not_collide_with_history_ids():
    head = _make_head('deterministic')
    observation = _observation()
    first = head.forward_frame(
        observation, state=None, valid_mask=torch.tensor([True]),
        deterministic=True)
    state = _state_copy(first['state'])
    state['valid'].zero_()
    state['valid'][0, 0] = True
    # Force the historical ID to overlap the old range(count, num_queries)
    # birth allocator while keeping the corrected monotonic next_id at 8.
    state['slot_id'][0, 0] = 7
    second = head.forward_frame(
        observation, state=state, valid_mask=torch.tensor([True]),
        deterministic=True)
    ids = second['state']['slot_id'][0]
    assert (ids >= 0).all()
    assert torch.unique(ids).numel() == ids.numel()
    assert int(second['state']['next_id'][0]) > int(ids.max())


def test_bev_image_depth_and_learned_keypoints_receive_gradients():
    head = _make_head('rssm')
    observation = _observation(requires_grad=True)
    prediction = head.forward_frame(
        observation, state=None, valid_mask=torch.tensor([True]),
        deterministic=False)
    loss = (prediction['all_cls_scores'][-1].square().mean()
            + prediction['all_anchors'][-1].square().mean()
            + prediction['kl_loss'])
    loss.backward()
    for name in ('bev', 'img_feats', 'depth_probs'):
        value = observation[name]
        if isinstance(value, (list, tuple)):
            value = value[0]
        assert value.grad is not None, name
        assert torch.isfinite(value.grad).all(), name
        assert value.grad.norm() > 0, name
    _assert_nonzero_finite_grad(
        head.aggregation.learned_offsets.weight, 'learned_keypoints')


def test_known_projection_and_valid_image_hw_contract():
    head = _make_head('deterministic')
    points = torch.tensor([[[[4.0, 0.0, 2.0]]]], dtype=torch.float32)
    uv, camera_z = head.aggregation._project_points(
        points, _PROJECTION.unsqueeze(0))
    assert torch.allclose(uv, torch.tensor([[[[6.0, 6.0]]]]))
    assert torch.allclose(camera_z, torch.tensor([[[[2.0]]]]))

    observation = _observation()
    observation['valid_image_hw'] = torch.tensor([[_IMAGE + 1, _IMAGE]])
    with pytest.raises(ValueError, match='valid_image_hw'):
        head.forward_frame(observation, state=None,
                           valid_mask=torch.tensor([True]),
                           deterministic=True)


def test_native_lidar_box_uses_gravity_center_for_anchor_targets():
    head = _make_head('deterministic')
    boxes = LiDARInstance3DBoxes(torch.tensor(
        [[4.0, 0.0, 1.0, 2.0, 4.0, 2.0, 0.7]], dtype=torch.float32))
    targets = head._boxes_to_anchors(boxes)
    assert torch.allclose(targets[0, :3], torch.tensor([4.0, 0.0, 2.0]))
    assert torch.allclose(targets[0, 3:6], torch.log(torch.tensor([2.0, 4.0, 2.0])))
    assert torch.allclose(targets[0, 6:8],
                          torch.tensor([math.sin(0.7), math.cos(0.7)]), atol=1e-6)


def test_head_interface_accepts_no_legacy_candidate_inputs():
    head = _make_head('deterministic')
    parameters = inspect.signature(head.forward_frame).parameters
    assert list(parameters) == ['observation', 'state', 'valid_mask', 'deterministic']
    assert not any(
        word in name.lower()
        for name in parameters for word in ('candidate', 'proposal', 'reader'))
    prediction = head.forward_frame(
        _observation(), state=None, valid_mask=torch.tensor([True]),
        deterministic=True)
    native = head.get_bboxes(prediction, [{}])
    assert isinstance(native, list) and len(native) == 1
    boxes, scores, labels = native[0]
    assert isinstance(boxes, LiDARInstance3DBoxes)
    assert boxes.tensor.shape[-1] == 7
    assert scores.shape == labels.shape


def test_native_simple_interface_does_not_expose_old_head():
    head = _make_head('deterministic')
    assert not hasattr(head, 'candidates')
    assert not hasattr(head, 'proposals')
    assert not hasattr(head, 'box_query_reader')


def test_smoke_unwrap_only_unwraps_mmcv_datacontainer():
    import runpy
    import numpy as np
    from mmcv.parallel import DataContainer

    api = runpy.run_path(str(ROOT / 'tools' / 'object_query_smoke.py'))
    unwrap = api['_unwrap']
    tensor = torch.randn(2, 3)
    array = np.zeros((2, 3), dtype=np.float32)
    assert unwrap(tensor) is tensor
    assert unwrap(array) is array
    wrapped = DataContainer(tensor, cpu_only=True)
    assert unwrap(wrapped) is tensor
