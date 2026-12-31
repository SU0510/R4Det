import math

import pytest
import torch

from me_rssm.object_query.head import ObjectQueryHead
from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes


class StubAggregation(torch.nn.Module):
    def forward(self, instance_features, anchors, observation):
        assert instance_features.dim() == 3
        assert anchors.shape[:2] == instance_features.shape[:2]
        assert 'bev' in observation
        return instance_features + observation['bev'].mean(
            dim=(1, 2, 3), keepdim=True).squeeze(-1) * 0.01


def make_observation(batch_size=1, value=0.0):
    return {
        'bev': torch.zeros(batch_size, 2, 2, 2) + value,
        'img_feats': [torch.zeros(batch_size, 1, 1, 1)],
        'depth_probs': torch.zeros(batch_size, 1, 1, 1),
        'lidar2img': torch.eye(4).unsqueeze(0).repeat(batch_size, 1, 1),
        'image_hw': [(1, 1)] * batch_size,
    }


def make_head(state_mode='deterministic'):
    return ObjectQueryHead(
        num_classes=4,
        num_queries=8,
        num_memory=4,
        embed_dims=16,
        hidden_dim=8,
        latent_dim=4,
        num_layers=2,
        pc_range=(-10.0, -10.0, -2.0, 10.0, 10.0, 2.0),
        aggregation=StubAggregation(),
        state_mode=state_mode,
        test_cfg={'score_thr': 0.0, 'max_num': 5})


def make_boxes(rows):
    native = []
    for x, y, z, w, l, h, yaw in rows:
        native.append([x, y, z - h * 0.5, w, l, h, yaw])
    return LiDARInstance3DBoxes(
        torch.tensor(native, dtype=torch.float32).reshape(-1, 7), box_dim=7)


def test_head_contract_loss_and_gradients():
    torch.manual_seed(0)
    head = make_head()
    prediction = head.forward_frame(make_observation(batch_size=2))

    assert len(prediction['all_cls_scores']) == 2
    assert len(prediction['all_anchors']) == 2
    assert prediction['all_cls_scores'][-1].shape == (2, 8, 4)
    assert prediction['all_anchors'][-1].shape == (2, 8, 8)
    assert torch.isfinite(prediction['kl_loss'])
    assert prediction['all_anchors'][-1].requires_grad
    assert prediction['state']['feature'].requires_grad

    gt_boxes = [
        make_boxes([(1.0, 0.5, 0.0, 1.8, 4.0, 1.6, 0.2)]),
        make_boxes([]),
    ]
    losses = head.loss(
        prediction, gt_boxes, [torch.tensor([1]), torch.empty(0, dtype=torch.long)])
    assert all(torch.isfinite(value) for value in losses.values())
    sum(losses.values()).backward()
    assert head.init_features.grad is not None
    assert head.box_head.weight.grad is not None
    assert torch.isfinite(head.init_features.grad).all()


def test_focal_all_negative_and_few_gt():
    torch.manual_seed(1)
    head = make_head()
    logits = torch.zeros(3, 4, requires_grad=True)
    targets = torch.zeros_like(logits)
    expected = 0.75 * 0.25 * math.log(2.0)
    assert torch.allclose(
        head._sigmoid_focal_loss(logits, targets)[0, 0],
        torch.tensor(expected), atol=1e-6)

    empty_prediction = head.forward_frame(make_observation())
    empty_losses = head.loss(
        empty_prediction, [make_boxes([])],
        [torch.empty(0, dtype=torch.long)])
    assert empty_losses['loss_cls'] > 0
    assert empty_losses['loss_bbox'] == 0
    sum(empty_losses.values()).backward()

    head.zero_grad()
    few_prediction = head.forward_frame(make_observation(value=1.0))
    few_losses = head.loss(
        few_prediction,
        [make_boxes([(2.0, 1.0, 0.0, 1.7, 4.2, 1.5, -0.3),
                     (-3.0, 2.0, 0.2, 1.9, 4.6, 1.7, 0.7)])],
        [torch.tensor([0, 2])])
    assert few_losses['loss_cls'] > 0
    assert few_losses['loss_bbox'] > 0
    sum(few_losses.values()).backward()


def test_hungarian_matching_is_finite_for_saturated_logits():
    head = make_head()
    anchors = head.init_anchors.detach().clone()
    cls_scores = torch.full((8, 4), -1000.0)
    cls_scores[0, 0] = 1000.0
    gt_anchor = head.init_anchors[:1].detach().clone()
    rows, cols = head._match_batch(
        anchors, cls_scores, gt_anchor, torch.tensor([0]))
    assert rows.numel() == 1 and cols.numel() == 1
    loss_cls, loss_bbox = head._loss_single(
        cls_scores, anchors,
        make_boxes([(0.0, 0.0, 0.0, 1.8, 4.0, 1.6, 0.0)]),
        torch.tensor([0]))
    assert torch.isfinite(loss_cls) and torch.isfinite(loss_bbox)


def test_state_lifecycle_birth_ids_and_state_intervention():
    torch.manual_seed(2)
    head = make_head()
    first = head.forward_frame(make_observation(value=1.0))
    state = first['state']
    assert state['anchor'].shape == (1, 4, 8)
    assert state['slot_id'].unique().numel() == 4
    assert state['valid'].all()
    assert state['next_id'].item() == 8

    second = head.forward_frame(make_observation(value=2.0), state=state)
    assert second['state']['slot_id'].unique().numel() == 4
    assert second['state']['next_id'].item() > state['next_id'].item()
    assert second['state']['next_id'].item() > second['state']['slot_id'].max()

    intervened = {key: value.clone() for key, value in state.items()}
    intervened['feature'] = intervened['feature'] + 1.0
    changed = head.forward_frame(make_observation(value=2.0),
                                 state=intervened)
    assert not torch.allclose(
        second['all_cls_scores'][-1], changed['all_cls_scores'][-1])

    head.zero_grad()
    chain = head.forward_frame(make_observation(value=3.0), state=state)
    chain['all_cls_scores'][-1].square().mean().backward()
    assert head.init_features.grad is not None
    assert head.state_module.transition.weight_ih.grad is not None


def test_invalid_mask_preserves_old_state_and_never_fabricates_history():
    torch.manual_seed(3)
    head = make_head()
    valid = head.forward_frame(make_observation(value=1.0))
    old_state = valid['state']
    invalid = head.forward_frame(
        make_observation(value=99.0), state=old_state,
        valid_mask=torch.tensor([False]))

    for key in ('anchor', 'feature', 'h', 'z', 'confidence', 'slot_id',
                'valid', 'next_id'):
        assert torch.equal(invalid['state'][key], old_state[key])
    assert invalid['kl_loss'] == 0

    fresh_invalid = head.forward_frame(
        make_observation(value=5.0), valid_mask=torch.tensor([False]))
    assert not fresh_invalid['state']['valid'].any()
    assert fresh_invalid['state']['next_id'].item() == 0
    assert (fresh_invalid['state']['slot_id'] == -1).all()


def test_batch_and_sequence_have_no_hidden_leakage():
    torch.manual_seed(4)
    head = make_head()
    head.eval()
    with torch.no_grad():
        batch_observation = make_observation(batch_size=2, value=1.0)
        batch_observation['bev'][1].fill_(3.0)
        batched = head.forward_frame(batch_observation)
        single0 = head.forward_frame(make_observation(value=1.0))
        single1 = head.forward_frame(make_observation(value=3.0))
        repeated0 = head.forward_frame(make_observation(value=1.0))
    torch.testing.assert_close(
        batched['all_cls_scores'][-1][0], single0['all_cls_scores'][-1][0])
    torch.testing.assert_close(
        batched['all_cls_scores'][-1][1], single1['all_cls_scores'][-1][0])
    torch.testing.assert_close(
        single0['all_anchors'][-1], repeated0['all_anchors'][-1])


def test_predict_once_and_decoder_layers_share_one_prior(monkeypatch):
    head = make_head()
    calls = {'predict': 0, 'update': 0, 'prior_ptr': None,
             'update_ptrs': []}
    original_predict = head.state_module.predict
    original_update = head.state_module.update

    def predict(*args, **kwargs):
        calls['predict'] += 1
        prior = original_predict(*args, **kwargs)
        calls['prior_ptr'] = prior['mu_p'].data_ptr()
        return prior

    def update(prior, *args, **kwargs):
        calls['update'] += 1
        calls['update_ptrs'].append(prior['mu_p'].data_ptr())
        return original_update(prior, *args, **kwargs)

    monkeypatch.setattr(head.state_module, 'predict', predict)
    monkeypatch.setattr(head.state_module, 'update', update)
    head.forward_frame(make_observation())
    assert calls['predict'] == 1
    assert calls['update'] == 2
    assert calls['update_ptrs'] == [calls['prior_ptr']] * 2


def test_select_memory_gathers_rank_two_and_three_values():
    head = make_head()
    fields = {
        'anchor': torch.arange(8, dtype=torch.float32).view(1, 8, 1),
        'slot_id': torch.arange(8, dtype=torch.long).view(1, 8),
    }
    confidence = torch.tensor([[0.1, 0.2, 0.9, 0.3, 0.4, 0.8, 0.5, 0.7]])
    invalid_memory = head._empty_state(1, torch.device('cpu'))
    selected = head._select_memory(
        fields, confidence, torch.tensor([True]), invalid_memory,
        torch.tensor([8]))
    expected = torch.tensor([2, 5, 7, 6])
    assert torch.equal(selected['slot_id'][0], expected)
    assert torch.equal(selected['anchor'][0, :, 0], expected.float())


def test_births_cover_full_initial_query_space():
    head = make_head()
    state = head._empty_state(1, torch.device('cpu'))
    state['valid'][0, :4] = True
    prepared = head._prepare_queries(1, state, torch.device('cpu'))
    birth_anchors = prepared[0][0, 4:]
    birth_features = prepared[1][0, 4:]
    birth_indices = torch.tensor([0, 2, 4, 6])
    assert torch.equal(birth_features, head.init_features[birth_indices])
    x_span = birth_anchors[:, 0].max() - birth_anchors[:, 0].min()
    y_span = birth_anchors[:, 1].max() - birth_anchors[:, 1].min()
    assert x_span / 20.0 > 0.6
    assert y_span / 20.0 > 0.6


def test_yaw_delta_can_reach_reverse_orientation():
    head = make_head()
    anchors = head.init_anchors[:1].clone()
    delta = torch.zeros(1, 8)
    delta[:, 6] = -0.5
    delta[:, 7] = -2.0
    refined = head._apply_anchor_delta(anchors, delta, 0.01)
    assert refined[0, 7] < 0
    assert abs(torch.atan2(refined[0, 6], refined[0, 7]).item()) > math.pi / 2
    torch.testing.assert_close(
        refined[0, 6:8].square().sum(), torch.tensor(1.0), atol=1e-5,
        rtol=1e-5)


def test_gravity_center_decode():
    head = make_head()
    anchors = torch.tensor([[
        2.0, -1.0,
        0.75, math.log(1.8), math.log(4.0), math.log(1.6),
        math.sin(0.4), math.cos(0.4)]])
    boxes = head.decode_anchors(anchors)
    torch.testing.assert_close(
        boxes.gravity_center, torch.tensor([[2.0, -1.0, 0.75]]))
    assert (boxes.dims > 0).all()
    assert isinstance(boxes, LiDARInstance3DBoxes)
