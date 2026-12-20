"""CPU-only contracts for the observation-independent BEV query bank."""

import copy
import importlib.util
import inspect
import sys
import types
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]
PACKAGE = '_object_bev_bank_test'
PACKAGE_ROOT = ROOT / 'me_rssm'


class _FakeHEADS:
    @staticmethod
    def register_module(*args, **kwargs):
        del args, kwargs

        def decorate(cls):
            return cls

        return decorate


class _FakeBoxes:
    pass


def _install_package(name, path):
    module = types.ModuleType(name)
    module.__path__ = [str(path)]
    sys.modules[name] = module
    return module


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _install_fake_detector_imports():
    names = (
        'mmdet', 'mmdet.models', 'mmdet3d', 'mmdet3d.core',
        'mmdet3d.core.bbox', 'mmdet3d.core.bbox.structures',
        'mmdet3d.core.bbox.structures.lidar_box3d')
    saved = {name: sys.modules.get(name) for name in names}

    mmdet = _install_package('mmdet', ROOT)
    mmdet_models = _install_package('mmdet.models', ROOT)
    mmdet_models.HEADS = _FakeHEADS()
    mmdet.models = mmdet_models

    mmdet3d = _install_package('mmdet3d', ROOT)
    core = _install_package('mmdet3d.core', ROOT)
    bbox = _install_package('mmdet3d.core.bbox', ROOT)
    structures = _install_package(
        'mmdet3d.core.bbox.structures', ROOT)
    lidar_box3d = _install_package(
        'mmdet3d.core.bbox.structures.lidar_box3d', ROOT)
    lidar_box3d.LiDARInstance3DBoxes = _FakeBoxes
    mmdet3d.core = core
    core.bbox = bbox
    bbox.structures = structures
    structures.lidar_box3d = lidar_box3d
    return saved


def _restore_fake_detector_imports(saved):
    for name, module in saved.items():
        if module is None:
            sys.modules.pop(name, None)
        else:
            sys.modules[name] = module


_install_package(PACKAGE, PACKAGE_ROOT)
_install_package(PACKAGE + '.object_query', PACKAGE_ROOT / 'object_query')
_install_package(PACKAGE + '.object_bev', PACKAGE_ROOT / 'object_bev')
_load_module(
    PACKAGE + '.object_query.state',
    PACKAGE_ROOT / 'object_query' / 'state.py')

_SAVED_DETECTOR_IMPORTS = _install_fake_detector_imports()
try:
    _load_module(
        PACKAGE + '.object_query.head',
        PACKAGE_ROOT / 'object_query' / 'head.py')
    _load_module(
        PACKAGE + '.object_bev.state',
        PACKAGE_ROOT / 'object_bev' / 'state.py')
    _load_module(
        PACKAGE + '.object_bev.geometry',
        PACKAGE_ROOT / 'object_bev' / 'geometry.py')
    _MODULE = _load_module(
        PACKAGE + '.object_bev.bank',
        PACKAGE_ROOT / 'object_bev' / 'bank.py')
finally:
    _restore_fake_detector_imports(_SAVED_DETECTOR_IMPORTS)

ObjectBEVQueryBank = _MODULE.ObjectBEVQueryBank


class _StubAggregation(torch.nn.Module):
    def forward(self, instance_features, anchors, observation):
        assert instance_features.shape[:2] == anchors.shape[:2]
        signal = observation['bev'].mean(
            dim=(1, 2, 3), keepdim=True).reshape(
                instance_features.shape[0], 1, 1)
        return instance_features + 0.25 * signal


class _ToyBoxes:
    def __init__(self, rows):
        if rows:
            values = torch.tensor(rows, dtype=torch.float32)
        else:
            values = torch.empty(0, 7, dtype=torch.float32)
        self.gravity_center = values[:, :3]
        native = values.clone()
        native[:, 2] -= 0.5 * values[:, 5]
        self.tensor = native


def _observation(batch_size=1, value=0.0):
    return {'bev': torch.zeros(batch_size, 3, 2, 2) + value}


def _bank(mode='rssm'):
    torch.manual_seed(7)
    return ObjectBEVQueryBank(
        num_classes=3,
        num_queries=6,
        num_memory=3,
        embed_dims=16,
        hidden_dim=8,
        latent_dim=4,
        num_layers=2,
        pc_range=(-10.0, -10.0, -2.0, 10.0, 10.0, 2.0),
        aggregation=_StubAggregation(),
        state_mode=mode,
        decoder_rank=4,
        decoder_resolution=7,
        support_scale=2.0)


def _empty_boxes():
    return _ToyBoxes([])


def _boxes_from_anchor(anchor, label=0):
    del label
    x, y, z, log_dx, log_dy, log_dz, sin_yaw, cos_yaw = anchor.tolist()
    yaw = torch.atan2(
        torch.tensor(sin_yaw), torch.tensor(cos_yaw)).item()
    return _ToyBoxes([[
        x, y, z, torch.exp(torch.tensor(log_dx)).item(),
        torch.exp(torch.tensor(log_dy)).item(),
        torch.exp(torch.tensor(log_dz)).item(), yaw]])


def _loss_sum(losses):
    return sum(value for name, value in losses.items()
               if 'loss' in name)


def _clone_prediction(prediction):
    cloned = {}
    for key, value in prediction.items():
        if torch.is_tensor(value):
            cloned[key] = value.clone()
        elif isinstance(value, list):
            cloned[key] = [
                item.clone() if torch.is_tensor(item) else item
                for item in value]
        elif isinstance(value, dict):
            cloned[key] = {
                name: item.clone() if torch.is_tensor(item) else copy.deepcopy(
                    item)
                for name, item in value.items()}
        else:
            cloned[key] = copy.deepcopy(value)
    return cloned


def test_forward_contract_and_dense_consumer_fields():
    bank = _bank()
    assert isinstance(bank.state_module, _MODULE.ObjectBEVRSSM)
    assert list(inspect.signature(
        bank.forward_frame).parameters) == [
            'observation', 'state', 'valid_mask', 'deterministic']

    prediction = bank.forward_frame(_observation(value=1.0))
    assert len(prediction['all_cls_scores']) == 2
    assert len(prediction['all_anchors']) == 2
    assert prediction['all_cls_scores'][-1].shape == (1, 6, 3)
    assert prediction['all_anchors'][-1].shape == (1, 6, 8)
    assert prediction['final_features'].shape == (1, 6, 16)
    assert prediction['prior_features'].shape == (1, 6, 16)
    assert prediction['prior_anchors'].shape == (1, 6, 8)
    assert prediction['prior_cls_scores'].shape == (1, 6, 3)
    assert prediction['history_mask'].shape == (1, 6)
    assert prediction['query_valid_mask'].shape == (1, 6)
    assert not prediction['history_mask'].any()
    assert prediction['query_valid_mask'].all()
    assert prediction['kl_raw'].shape == (1, 6)
    assert not prediction['kl_raw'].requires_grad
    assert set(prediction['decoded']) == {
        'occupancy_logits', 'value', 'value_x', 'value_y'}
    assert prediction['decoded']['occupancy_logits'].shape == (1, 6, 7, 7)
    assert prediction['prior_decoded']['occupancy_logits'].shape == (
        1, 6, 7, 7)
    assert prediction['state']['feature'].shape == (1, 3, 16)

    expected_anchors = bank.init_anchors.unsqueeze(0)
    torch.testing.assert_close(
        prediction['prior_anchors'], expected_anchors, atol=0.0, rtol=0.0)
    assert torch.equal(
        bank.prior_box_head.weight,
        torch.zeros_like(bank.prior_box_head.weight))
    assert torch.equal(
        bank.prior_box_head.bias,
        torch.zeros_like(bank.prior_box_head.bias))
    torch.testing.assert_close(
        bank.prior_cls_head.bias,
        torch.full_like(bank.prior_cls_head.bias, -4.59511985013459))

    with pytest.raises(NotImplementedError, match='does not produce final'):
        bank.get_bboxes(prediction, img_metas=[{}])


def test_posterior_anchor_base_keeps_forward_values_and_state_bptt():
    bank = _bank().eval()
    reference = copy.deepcopy(bank)
    # This is the old behavior: posterior refinement starts from the fully
    # differentiable prior-anchor tensor.
    reference._posterior_anchor_base = (
        lambda anchors, prior_anchors: prior_anchors)

    observation = _observation(value=1.0)
    actual = bank.forward_frame(observation, deterministic=True)
    expected = reference.forward_frame(observation, deterministic=True)

    for key in ('prior_anchors', 'prior_cls_scores', 'final_features',
                'prior_features'):
        torch.testing.assert_close(actual[key], expected[key], atol=0.0,
                                   rtol=0.0)
    for key in ('all_anchors', 'all_cls_scores'):
        for got, want in zip(actual[key], expected[key]):
            torch.testing.assert_close(got, want, atol=0.0, rtol=0.0)
    for key in ('decoded', 'prior_decoded'):
        for name in actual[key]:
            torch.testing.assert_close(
                actual[key][name], expected[key][name], atol=0.0, rtol=0.0)


def test_posterior_query_loss_does_not_reach_prior_box_head():
    bank = _bank().train()
    prediction = bank.forward_frame(
        _observation(value=1.0), deterministic=True)
    with torch.no_grad():
        prediction['all_cls_scores'][-1][0, 0, 0] = 20.0
    gt_box = _boxes_from_anchor(prediction['all_anchors'][-1][0, 0])
    losses = bank.loss_aux(
        prediction, [gt_box], [torch.tensor([0])])
    query_keys = [
        name for name in losses
        if 'loss' in name and ('loss_cls' in name or 'loss_bbox' in name)
    ]
    assert query_keys
    bank.zero_grad(set_to_none=True)
    sum(losses[name] for name in query_keys).backward()

    assert bank.prior_box_head.weight.grad is None or (
        bank.prior_box_head.weight.grad.abs().sum() == 0)
    assert bank.state_module.posterior_feature.weight.grad is not None
    assert bank.state_module.posterior_feature.weight.grad.abs().sum() > 0


def test_prior_box_loss_still_trains_prior_box_head():
    bank = _bank().train()
    prediction = bank.forward_frame(
        _observation(value=1.0), deterministic=True)
    with torch.no_grad():
        prediction['all_cls_scores'][-1][0, 0, 0] = 20.0
        prediction['history_mask'].fill_(True)
    gt_box = _boxes_from_anchor(prediction['all_anchors'][-1][0, 0])
    losses = bank.loss_aux(
        prediction, [gt_box], [torch.tensor([0])])
    assert losses['prior_positive_count'].item() == 1
    bank.zero_grad(set_to_none=True)
    losses['loss_prior_box'].backward()
    assert bank.prior_box_head.weight.grad is not None
    assert bank.prior_box_head.weight.grad.abs().sum() > 0


def test_mu_p_to_prior_readout_has_gradient_path():
    bank = _bank().train()
    prediction = bank.forward_frame(
        _observation(value=1.0), deterministic=False)
    prediction['prior_features'].square().mean().backward()
    assert bank.prior_readout.weight.grad is not None
    assert bank.prior_readout.weight.grad.abs().sum() > 0.0
    assert bank.state_module.prior_mu.weight.grad is not None
    assert torch.isfinite(bank.state_module.prior_mu.weight.grad).all()
    assert bank.state_module.prior_mu.weight.grad.abs().sum() > 0.0


def test_prior_is_observation_independent_but_posterior_is_not():
    bank = _bank().eval()
    first = bank.forward_frame(_observation(value=1.0))
    state = first['state']

    with torch.no_grad():
        prior_a = bank.forward_frame(
            _observation(value=2.0), state=state, deterministic=True)
        prior_b = bank.forward_frame(
            _observation(value=5.0), state=state, deterministic=True)

    for key in ('prior_features', 'prior_anchors', 'prior_cls_scores',
                'prior_decoded'):
        if isinstance(prior_a[key], dict):
            for field in prior_a[key]:
                assert torch.equal(prior_a[key][field], prior_b[key][field])
        else:
            assert torch.equal(prior_a[key], prior_b[key])
    assert not torch.allclose(
        prior_a['final_features'], prior_b['final_features'])
    assert not torch.allclose(
        prior_a['all_cls_scores'][-1], prior_b['all_cls_scores'][-1])


def test_predict_once_and_only_last_posterior_kl(monkeypatch):
    bank = _bank().eval()
    calls = {'predict': 0, 'update': 0}
    original_predict = bank.state_module.predict
    original_update = bank.state_module.update

    def predict(*args, **kwargs):
        calls['predict'] += 1
        return original_predict(*args, **kwargs)

    def update(*args, **kwargs):
        calls['update'] += 1
        output = original_update(*args, **kwargs)
        value = output['kl'].new_full(
            output['kl'].shape, float(calls['update']))
        output['kl'] = value
        output['kl_raw'] = value
        return output

    monkeypatch.setattr(bank.state_module, 'predict', predict)
    monkeypatch.setattr(bank.state_module, 'update', update)
    prediction = bank.forward_frame(
        _observation(), deterministic=True)
    assert calls == {'predict': 1, 'update': 2}
    # Six queries are reduced to one value; layer two, not the layer mean.
    torch.testing.assert_close(
        prediction['kl_loss'], prediction['kl_loss'].new_tensor(2.0))
    assert torch.equal(
        prediction['kl_raw'], prediction['kl_raw'].new_full((1, 6), 2.0))


def test_invalid_frame_preserves_old_memory_and_masks():
    bank = _bank().eval()
    first = bank.forward_frame(_observation(value=1.0))
    old_state = first['state']
    invalid = bank.forward_frame(
        _observation(value=99.0), state=old_state,
        valid_mask=torch.tensor([False]), deterministic=True)

    for key, value in old_state.items():
        assert torch.equal(invalid['state'][key], value), key
    assert not invalid['history_mask'].any()
    assert not invalid['query_valid_mask'].any()
    assert invalid['kl_loss'].item() == 0.0
    assert torch.isfinite(invalid['final_features']).all()


def test_history_mask_uses_compacted_slots_and_excludes_births():
    bank = _bank().eval()
    state = bank._empty_state(1, torch.device('cpu'))
    state['valid'][0, [1, 2]] = True
    prediction = bank.forward_frame(
        _observation(), state=state, deterministic=True)
    expected = torch.tensor([[True, True, False, False, False, False]])
    assert torch.equal(prediction['history_mask'], expected)
    assert prediction['history_counts'].item() == 2
    assert prediction['query_valid_mask'].all()


def test_empty_gt_and_empty_history_are_finite_with_zero_prior_losses():
    bank = _bank().eval()
    prediction = bank.forward_frame(
        _observation(), deterministic=True)
    losses = bank.loss_aux(
        prediction, [_empty_boxes()], [torch.empty(0, dtype=torch.long)])
    for name, value in losses.items():
        assert torch.isfinite(value).all(), name
    for key in ('loss_prior_box', 'loss_prior_cls',
                'loss_prior_occupancy'):
        assert losses[key].item() == 0.0
    assert losses['posterior_match_count'].item() == 0
    assert losses['history_match_fraction'].item() == 0.0
    _loss_sum(losses).backward()


def test_invalid_batch_row_cannot_affect_any_loss():
    bank = _bank().eval()
    valid_mask = torch.tensor([True, False])
    first = bank.forward_frame(
        _observation(batch_size=2, value=1.0), valid_mask=valid_mask,
        deterministic=True)
    second = _clone_prediction(first)

    valid_gt = [_boxes_from_anchor(first['all_anchors'][-1][0, 0]), _ToyBoxes([])]
    changed_invalid_gt = [
        _boxes_from_anchor(first['all_anchors'][-1][0, 0]),
        _boxes_from_anchor(first['all_anchors'][-1][1, 2])]
    valid_labels = [torch.tensor([0]), torch.empty(0, dtype=torch.long)]
    changed_invalid_labels = [torch.tensor([0]), torch.tensor([1])]

    baseline = bank.loss_aux(first, valid_gt, valid_labels)
    for scores in second['all_cls_scores']:
        scores[1].add_(17.0)
    for anchors in second['all_anchors']:
        anchors[1].add_(3.0)
    second['final_features'][1].add_(11.0)
    second['prior_features'][1].add_(13.0)
    second['prior_anchors'][1].add_(2.0)
    second['prior_cls_scores'][1].add_(5.0)
    for key in ('decoded', 'prior_decoded'):
        for value in second[key].values():
            value[1].add_(7.0)
    changed = bank.loss_aux(
        second, changed_invalid_gt, changed_invalid_labels)

    for name, value in baseline.items():
        if 'loss' in name:
            assert torch.equal(value, changed[name]), name


def test_all_invalid_batch_has_exactly_zero_differentiable_losses():
    bank = _bank().eval()
    prediction = bank.forward_frame(
        _observation(batch_size=2, value=1.0),
        valid_mask=torch.tensor([False, False]), deterministic=True)
    losses = bank.loss_aux(
        prediction,
        [_boxes_from_anchor(bank.init_anchors[0]), _ToyBoxes([])],
        [torch.tensor([0]), torch.empty(0, dtype=torch.long)])
    loss_values = [(name, value) for name, value in losses.items()
                   if 'loss' in name]
    assert loss_values
    assert all(value.item() == 0.0 for _, value in loss_values)
    assert all(value.requires_grad for _, value in loss_values)
    total = sum(value for _, value in loss_values)
    total.backward()


def test_both_modes_backward_and_bptt_reaches_cached_history():
    for mode in ('rssm', 'deterministic'):
        bank = _bank(mode=mode).train()
        first = bank.forward_frame(
            _observation(value=1.0), deterministic=False)
        cached_feature = first['state']['feature']
        cached_feature.retain_grad()
        second = bank.forward_frame(
            _observation(value=2.0), state=first['state'],
            deterministic=False)

        # Force one loss-only match on a cached history slot.  This is current
        # frame matching, not an identity claim across frames.
        with torch.no_grad():
            second['all_cls_scores'][-1][0, 0, 0] = 20.0
        gt_box = _boxes_from_anchor(second['all_anchors'][-1][0, 0])
        losses = bank.loss_aux(
            second, [gt_box], [torch.tensor([0])])
        assert losses['posterior_match_count'].item() == 1
        assert losses['prior_positive_count'].item() == 1
        assert losses['history_match_fraction'].item() == 1.0

        _loss_sum(losses).backward()
        assert cached_feature.grad is not None
        assert torch.isfinite(cached_feature.grad).all()
        assert cached_feature.grad.abs().sum() > 0.0
        assert bank.prior_readout.weight.grad is not None
        assert torch.isfinite(bank.prior_readout.weight.grad).all()
        assert bank.local_decoder.occupancy_head.weight.grad is not None
        assert torch.isfinite(
            bank.local_decoder.occupancy_head.weight.grad).all()


def test_nonloss_metrics_have_no_loss_substring():
    bank = _bank().eval()
    prediction = bank.forward_frame(
        _observation(), deterministic=True)
    losses = bank.loss_aux(
        prediction, [_empty_boxes()], [torch.empty(0, dtype=torch.long)])
    metrics = {key: value for key, value in losses.items()
               if 'loss' not in key}
    assert metrics
    assert all('loss' not in key for key in metrics)
    assert all(not value.requires_grad for value in metrics.values())
