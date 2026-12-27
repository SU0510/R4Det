"""CPU integration contracts for the real object-BEV bank and writer.

The test imports the production bank, RSSM, local decoder, and geometry writer.
Only unavailable MMDetection import-time registries and the native CUDA box
container are replaced with local shims; the code under test is not stubbed.
"""

from __future__ import annotations

import copy
import importlib
import inspect
import runpy
import sys
import types
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[1]


class _Registry:
    def __init__(self):
        self.module_dict = {}

    def register_module(self, *args, **kwargs):
        del args, kwargs

        def _decorator(cls):
            self.module_dict[cls.__name__] = cls
            return cls

        return _decorator


class _LidarBoxesShim:
    """Small native-box shim used only at the unavailable MMDet3D boundary."""

    def __init__(self, tensor, box_dim=7):
        if box_dim != 7:
            raise ValueError('test shim supports 7-D LiDAR boxes only')
        self.tensor = torch.as_tensor(tensor)

    def __len__(self):
        return int(self.tensor.shape[0])


def _install_module(name, **attrs):
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        sys.modules[name] = module
    for key, value in attrs.items():
        setattr(module, key, value)
    return module


def _install_import_shims():
    """Avoid the heavy hydra/MMDetection stack while keeping real code below."""
    if 'mmdet' not in sys.modules:
        _install_module('mmdet', __path__=[])
        _install_module(
            'mmdet.models', HEADS=_Registry(), DETECTORS=_Registry(),
            __path__=[])
    if 'mmdet3d' not in sys.modules:
        _install_module('mmdet3d', __path__=[])
        _install_module(
            'mmdet3d.core', bbox3d2result=lambda *args, **kwargs: args,
            __path__=[])
        _install_module('mmdet3d.core.bbox', __path__=[])
        _install_module('mmdet3d.core.bbox.structures', __path__=[])
        _install_module(
            'mmdet3d.core.bbox.structures.lidar_box3d',
            LiDARInstance3DBoxes=_LidarBoxesShim,
        )
        _install_module('mmdet3d.models', __path__=[])
        _install_module('mmdet3d.models.detectors', __path__=[])

        class _R4DetShim(torch.nn.Module):
            pass

        _install_module(
            'mmdet3d.models.detectors.R4Det', R4Det=_R4DetShim)

    # Do not execute me_rssm/__init__.py: it eagerly imports the temporal stack.
    if 'me_rssm' not in sys.modules:
        package = _install_module('me_rssm', __path__=[str(ROOT / 'me_rssm')])
        package.__package__ = 'me_rssm'


_SHIM_MODULE_PREFIXES = ('mmdet', 'mmdet3d', 'me_rssm')


def _drop_import_shims(drop_rssm=False):
    prefixes = list(_SHIM_MODULE_PREFIXES[:2])
    if drop_rssm:
        prefixes.append(_SHIM_MODULE_PREFIXES[2])
    for name in list(sys.modules):
        if any(name == prefix or name.startswith(prefix + '.')
               for prefix in prefixes):
            sys.modules.pop(name, None)


_install_import_shims()

from me_rssm.object_bev.bank import ObjectBEVQueryBank  # noqa: E402
from me_rssm.object_bev.geometry import (  # noqa: E402
    ObjectBEVWriter,
    ObjectLocalDecoder,
)
from me_rssm.object_bev.state import ObjectBEVRSSM  # noqa: E402

# Keep the real lightweight me_rssm modules for lazy imports inside their
# methods, but do not leak fake MMDetection registries into other test files.
_drop_import_shims()


_B = 2
_FEATURE = 8
_HIDDEN = 6
_LATENT = 4
_PC_RANGE = (0.0, -4.0, -2.0, 8.0, 4.0, 2.0)
_DECODED_KEYS = {'occupancy_logits', 'value', 'value_x', 'value_y'}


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
        assert not torch.cuda.is_initialized()


def _make_bank(mode='rssm', num_layers=2, num_queries=4, num_memory=2):
    torch.manual_seed(17)
    bank = ObjectBEVQueryBank(
        num_classes=2,
        num_queries=num_queries,
        num_memory=num_memory,
        embed_dims=_FEATURE,
        hidden_dim=_HIDDEN,
        latent_dim=_LATENT,
        num_layers=num_layers,
        pc_range=_PC_RANGE,
        aggregation=dict(
            type='ObjectGeometryAggregation',
            feature_dim=_FEATURE,
            img_channels=(_FEATURE,),
            bev_channels=_FEATURE,
            pc_range=_PC_RANGE,
            depth_range=(1.0, 3.0, 1.0),
            num_learnable_points=2,
            bev_x_is_height=True,
        ),
        state_mode=mode,
        kl_weight=0.1,
        test_cfg=dict(score_thr=0.0, max_num=num_queries),
    )
    with torch.no_grad():
        anchors = bank.init_anchors.clone()
        anchors[:, 0] = 4.0
        anchors[:, 1] = torch.linspace(-2.0, 2.0, num_queries)
        anchors[:, 2] = 0.0
        anchors[:, 3:6] = torch.log(torch.tensor([2.0, 4.0, 2.0]))
        anchors[:, 6] = 0.0
        anchors[:, 7] = 1.0
        bank.init_anchors.copy_(anchors)
    bank.train()
    return bank


def _observation(batch=_B, seed=23, requires_grad=False):
    generator = torch.Generator().manual_seed(seed)

    def _randn(shape):
        return torch.randn(*shape, generator=generator).requires_grad_(
            requires_grad)

    lidar2img = torch.tensor(
        [[1.0, 0.0, 3.0, 0.0],
         [0.0, 1.0, 3.0, 0.0],
         [0.0, 0.0, 1.0, 0.0],
         [0.0, 0.0, 0.0, 1.0]], dtype=torch.float32)
    return {
        'bev': _randn((batch, _FEATURE, 4, 4)),
        'img_feats': [_randn((batch, _FEATURE, 6, 6))],
        'depth_probs': torch.full(
            (batch, 2, 6, 6), 0.5, requires_grad=requires_grad),
        'lidar2img': lidar2img.unsqueeze(0).repeat(batch, 1, 1),
        'image_hw': torch.tensor([[6, 6]]).repeat(batch, 1),
    }


class _Boxes:
    """GT container exposing exactly the native fields used by the bank."""

    def __init__(self, tensor):
        self.tensor = torch.as_tensor(tensor, dtype=torch.float32)
        self.gravity_center = self.tensor[:, :3]
        self.dims = self.tensor[:, 3:6]
        self.yaw = self.tensor[:, 6]


def _ground_truth(batch=_B, empty_last=False):
    boxes = [_Boxes(torch.tensor([[4.0, 0.0, 1.0, 2.0, 4.0, 2.0, 0.0]]))
             for _ in range(batch)]
    labels = [torch.tensor([1], dtype=torch.long) for _ in range(batch)]
    if empty_last:
        boxes[-1] = _Boxes(torch.empty(0, 7))
        labels[-1] = torch.empty(0, dtype=torch.long)
    return boxes, labels


def _loss_sum(bank, prediction, boxes, labels):
    losses = bank.loss_aux(prediction, boxes, labels)
    differentiable = {
        name: value for name, value in losses.items() if 'loss' in name}
    assert differentiable
    for name, value in differentiable.items():
        assert torch.is_tensor(value), name
        assert value.numel() == 1, name
        assert torch.isfinite(value).all(), name
    return sum(differentiable.values()), losses


def _nonzero_finite_grad(tensor, name):
    assert tensor is not None, name
    assert tensor.grad is not None, name
    assert torch.isfinite(tensor.grad).all(), name
    assert tensor.grad.abs().sum() > 0.0, name


def test_real_classes_and_fixed_bank_interface():
    bank = _make_bank(num_layers=2)
    assert ObjectBEVQueryBank.__module__ == 'me_rssm.object_bev.bank'
    assert ObjectBEVRSSM.__module__ == 'me_rssm.object_bev.state'
    assert ObjectLocalDecoder.__module__ == 'me_rssm.object_bev.geometry'
    assert ObjectBEVWriter.__module__ == 'me_rssm.object_bev.geometry'
    assert type(bank) is ObjectBEVQueryBank
    assert type(bank.state_module) is ObjectBEVRSSM
    assert type(bank.local_decoder) is ObjectLocalDecoder
    assert bank.state_module.mode == 'rssm'

    parameters = inspect.signature(bank.forward_frame).parameters
    assert list(parameters) == [
        'observation', 'state', 'valid_mask', 'deterministic']
    assert not any('gt' in name.lower() for name in parameters)

    prediction = bank.forward_frame(
        _observation(), state=None, valid_mask=torch.tensor([True, True]),
        deterministic=True)
    required = {
        'decoded', 'prior_decoded', 'final_features', 'prior_features',
        'prior_anchors', 'history_mask', 'query_valid_mask', 'all_cls_scores',
        'all_anchors', 'state', 'kl_loss', 'kl_raw',
    }
    assert required.issubset(prediction)
    for key in ('decoded', 'prior_decoded'):
        assert isinstance(prediction[key], dict), key
        assert set(prediction[key]) == _DECODED_KEYS, key
        assert prediction[key]['occupancy_logits'].shape == (_B, 4, 7, 7)
        assert prediction[key]['value'].shape == (_B, 4, 16)
        assert torch.isfinite(prediction[key]['occupancy_logits']).all()
    assert prediction['final_features'].shape == (_B, 4, _FEATURE)
    assert prediction['prior_features'].shape == (_B, 4, _FEATURE)
    assert prediction['prior_anchors'].shape == (_B, 4, 8)
    assert prediction['history_mask'].shape == (_B, 4)
    assert prediction['query_valid_mask'].shape == (_B, 4)
    assert prediction['kl_raw'].shape == (_B, 4)


def test_prior_is_invariant_to_current_observation_permutation():
    bank = _make_bank(num_layers=2)
    first = bank.forward_frame(
        _observation(seed=31), state=None,
        valid_mask=torch.tensor([True, True]), deterministic=True)
    second = bank.forward_frame(
        _observation(seed=47), state=None,
        valid_mask=torch.tensor([True, True]), deterministic=True)

    for key in (
            'prior_features', 'prior_anchors', 'prior_cls_scores',
            'history_mask', 'query_valid_mask', 'history_counts'):
        assert torch.equal(first[key], second[key]), key
    assert not torch.equal(
        first['final_features'], second['final_features'])


def test_gt_only_loss_padding_empty_gt_and_query_bptt():
    bank = _make_bank(num_layers=2)
    observation = _observation(requires_grad=True)
    prediction = bank.forward_frame(
        observation, state=None, valid_mask=torch.tensor([True, False]),
        deterministic=True)
    boxes, labels = _ground_truth(empty_last=True)
    loss, losses = _loss_sum(bank, prediction, boxes, labels)
    assert torch.isfinite(loss)
    for key in (
            'loss_cls', 'loss_bbox', 'loss_kl', 'loss_posterior_occupancy',
            'loss_prior_box', 'loss_prior_cls', 'loss_prior_occupancy'):
        assert key in losses, key

    bank.zero_grad(set_to_none=True)
    torch.manual_seed(101)
    first_observation = _observation(batch=1, seed=53, requires_grad=True)
    first = bank.forward_frame(
        first_observation, state=None, valid_mask=torch.tensor([True]),
        deterministic=True)
    state = first['state']
    state['h'].retain_grad()
    state['z'].retain_grad()
    second = bank.forward_frame(
        _observation(batch=1, seed=59), state=state,
        valid_mask=torch.tensor([True]), deterministic=True)
    second_loss, _ = _loss_sum(
        bank, second, *_ground_truth(batch=1))
    second_loss.backward()
    _nonzero_finite_grad(first_observation['bev'], 'first bev')
    assert state['h'].grad is not None and state['h'].grad.abs().sum() > 0
    assert state['z'].grad is not None and state['z'].grad.abs().sum() > 0

    bank.zero_grad(set_to_none=True)
    empty_prediction = bank.forward_frame(
        _observation(batch=2, seed=61), state=None,
        valid_mask=torch.tensor([True, True]), deterministic=True)
    empty_loss, empty_losses = _loss_sum(
        bank, empty_prediction,
        [_Boxes(torch.empty(0, 7)) for _ in range(2)],
        [torch.empty(0, dtype=torch.long) for _ in range(2)])
    assert torch.isfinite(empty_loss)
    assert empty_losses['posterior_match_count'].item() == 0.0


def test_zero_writer_is_strict_identity_then_local_writeback():
    writer = ObjectBEVWriter(
        bev_channels=_FEATURE, rank=16, pc_range=_PC_RANGE, chunk_size=2)
    assert torch.equal(
        writer.projection.weight, torch.zeros_like(writer.projection.weight))
    bev = torch.randn(1, _FEATURE, 8, 8)
    anchor = _make_bank().init_anchors[:1].detach().view(1, 1, 8)
    anchor[..., 0] = 4.0
    anchor[..., 1] = 0.0
    decoded = {
        'occupancy_logits': torch.full((1, 1, 7, 7), 2.0),
        'value': torch.ones(1, 1, 16),
        'value_x': torch.zeros(1, 1, 16),
        'value_y': torch.zeros(1, 1, 16),
    }
    confidence = torch.ones(1, 1)
    corrected, diagnostics = writer(
        bev, anchor, decoded, confidence, torch.ones(1, 1, dtype=torch.bool))
    assert torch.equal(corrected, bev)
    assert torch.equal(diagnostics['residual'], torch.zeros_like(bev))
    assert diagnostics['write_l1'].item() == 0.0

    with torch.no_grad():
        writer.projection.weight.normal_(0.0, 0.02)
    changed, changed_diagnostics = writer(
        bev, anchor, decoded, confidence, torch.ones(1, 1, dtype=torch.bool))
    assert not torch.equal(changed, bev)
    assert torch.isfinite(changed).all()
    assert changed_diagnostics['write_l1'] > 0.0
    assert 0.0 < changed_diagnostics['support_fraction'] < 1.0


def test_nonzero_writer_dense_loss_reaches_history_query_state():
    bank = _make_bank(num_layers=1)
    first_observation = _observation(batch=1, seed=71, requires_grad=True)
    first = bank.forward_frame(
        first_observation, state=None, valid_mask=torch.tensor([True]),
        deterministic=True)
    state = first['state']
    state['h'].retain_grad()
    state['z'].retain_grad()

    current_observation = _observation(batch=1, seed=73)
    current = bank.forward_frame(
        current_observation, state=state, valid_mask=torch.tensor([True]),
        deterministic=True)
    assert isinstance(current['decoded'], dict)
    assert set(current['decoded']) == _DECODED_KEYS

    writer = ObjectBEVWriter(
        bev_channels=_FEATURE, rank=16, pc_range=_PC_RANGE, chunk_size=2)
    with torch.no_grad():
        writer.projection.weight.normal_(0.0, 0.02)
    confidence = torch.sigmoid(
        current['all_cls_scores'][-1]).amax(dim=-1)
    corrected, diagnostics = writer(
        current_observation['bev'], current['all_anchors'][-1],
        current['decoded'], confidence, current['query_valid_mask'])
    assert diagnostics['write_l1'] > 0.0

    weights = torch.linspace(-1.0, 1.0, 4, dtype=torch.float32)
    weights = weights.view(1, 1, 1, 4) * weights.flip(0).view(1, 1, 4, 1)
    dense_consumer_loss = (corrected * weights).sum()
    dense_consumer_loss.backward()

    _nonzero_finite_grad(first_observation['bev'], 'historical bev')
    assert state['h'].grad is not None and state['h'].grad.abs().sum() > 0
    assert state['z'].grad is not None and state['z'].grad.abs().sum() > 0
    _nonzero_finite_grad(bank.local_decoder.value_head.weight, 'local decoder')
    _nonzero_finite_grad(writer.projection.weight, 'writer projection')


def test_deterministic_and_current_only_controls_run():
    deterministic = _make_bank(mode='deterministic', num_layers=1)
    first = deterministic.forward_frame(
        _observation(batch=1, seed=79), state=None,
        valid_mask=torch.tensor([True]), deterministic=False)
    assert torch.equal(first['kl_raw'], torch.zeros_like(first['kl_raw']))
    second = deterministic.forward_frame(
        _observation(batch=1, seed=83), state=first['state'],
        valid_mask=torch.tensor([True]), deterministic=False)
    loss, _ = _loss_sum(deterministic, second, *_ground_truth(batch=1))
    assert torch.isfinite(loss)

    # current-only is the matched no-history control: every frame starts fresh.
    current_only = copy.deepcopy(deterministic)
    for seed in (89, 97):
        prediction = current_only.forward_frame(
            _observation(batch=1, seed=seed), state=None,
            valid_mask=torch.tensor([True]), deterministic=False)
        assert torch.equal(
            prediction['history_mask'],
            torch.zeros_like(prediction['history_mask']))
        assert torch.isfinite(prediction['final_features']).all()


def test_detector_imports_real_classes_and_native_dense_bridge():
    _install_import_shims()
    try:
        detector = importlib.import_module('me_rssm.object_bev.detector')
    finally:
        _drop_import_shims()
        sys.modules.pop('me_rssm.object_bev.detector', None)
        sys.modules.pop('me_rssm.object_query.detector', None)
    assert detector.ObjectBEVQueryBank.__name__ == ObjectBEVQueryBank.__name__
    assert detector.ObjectBEVWriter.__name__ == ObjectBEVWriter.__name__
    assert detector.ObjectBEVQueryBank.__module__ == 'me_rssm.object_bev.bank'
    assert detector.ObjectBEVWriter.__module__ == (
        'me_rssm.object_bev.geometry')
    assert isinstance(
        detector.ObjectBEVR4Det.__dict__['_normalise_sequence_inputs'],
        staticmethod)
    assert isinstance(
        detector.ObjectBEVR4Det.__dict__['_attach_frame_gt'],
        staticmethod)

    bank = _make_bank(num_layers=1)
    observation = _observation(batch=1, seed=101)
    host = types.SimpleNamespace(
        object_bev_bank=bank,
        _make_observation=lambda features, img, metas: observation,
    )
    prediction, used_observation = detector.ObjectBEVR4Det._bank_frame(
        host, None, None, None, None, torch.tensor([True]),
        deterministic=True, detach_observation=False)
    assert prediction is not None and isinstance(prediction, dict)
    assert used_observation is observation
    assert set(prediction['decoded']) == _DECODED_KEYS

    class _TensorBank:
        def forward_frame(self, *args, **kwargs):
            del args, kwargs
            return torch.zeros(1)

    host.object_bev_bank = _TensorBank()
    with pytest.raises(TypeError, match='must return dict'):
        detector.ObjectBEVR4Det._bank_frame(
            host, None, None, None, None, torch.tensor([True]),
            deterministic=True, detach_observation=False)

    residual = torch.ones(1, _FEATURE, 4, 4)
    corrected = detector.ObjectBEVR4Det._correct_reg_feats(
        [torch.zeros_like(residual)], residual)
    assert torch.equal(corrected[0], residual)
    with pytest.raises(ValueError, match='shape mismatch'):
        detector.ObjectBEVR4Det._correct_reg_feats(
            [torch.zeros(1, _FEATURE, 3, 3)], residual)


def test_smoke_loss_parser_matches_mmdet_multi_level_semantics():
    api = runpy.run_path(str(ROOT / 'tools' / 'object_bev_smoke.py'))
    losses = {
        'loss_cls': [torch.tensor([1.0, 3.0]), torch.tensor(4.0)],
        'loss_bbox': torch.tensor(5.0),
        'metric_only': torch.tensor(2.0),
        'count_metric': torch.tensor(3, dtype=torch.long),
    }
    parsed = api['_assert_finite_losses'](losses)
    assert torch.allclose(parsed['loss_cls'], torch.tensor(6.0))
    assert torch.allclose(parsed['loss_bbox'], torch.tensor(5.0))
    assert torch.allclose(parsed['count_metric'], torch.tensor(3.0))
    assert api['_training_loss_names'](parsed) == ['loss_bbox', 'loss_cls']
    with pytest.raises(FloatingPointError, match='loss_cls'):
        api['_assert_finite_losses']({
            'loss_cls': [torch.tensor(float('nan'))]})
