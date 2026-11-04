import contextlib
import copy

import pytest
import torch
import torch.nn as nn

import me_rssm.object_bev.detector as detector_module
from me_rssm.object_bev.detector import (
    ObjectBEVR4Det,
    load_object_bev_checkpoint,
)
from me_rssm.object_bev.geometry import ObjectBEVWriter


def _prediction(bank, valid=True, num_queries=2):
    batch = 1
    value = bank.parameter
    anchors = value * torch.ones(batch, num_queries, 8)
    cls_scores = value * torch.ones(batch, num_queries, 4)
    decoded = {
        'occupancy_logits': value * torch.ones(batch, num_queries, 1, 1),
        'value': value * torch.ones(batch, num_queries, 1),
        'value_x': value * torch.ones(batch, num_queries, 1),
        'value_y': value * torch.ones(batch, num_queries, 1),
    }
    query_valid = torch.full(
        (batch, num_queries), bool(valid), dtype=torch.bool)
    state = {'valid': torch.ones(batch, 2, dtype=torch.bool)}
    return {
        'all_anchors': [anchors],
        'all_cls_scores': [cls_scores],
        'decoded': decoded,
        'query_valid_mask': query_valid,
        'state': state,
        'kl_raw': value.detach() * torch.ones(batch, num_queries),
        'final_features': value * torch.ones(batch, num_queries, 4),
    }


class StubBank(nn.Module):
    def __init__(self):
        super().__init__()
        self.parameter = nn.Parameter(torch.tensor(1.0))
        self.calls = []
        self.observations = []

    def forward_frame(self, observation, state=None, valid_mask=None,
                      deterministic=None):
        self.calls.append({
            'state': state,
            'valid_mask': valid_mask,
            'deterministic': deterministic,
            'grad_enabled': torch.is_grad_enabled(),
        })
        self.observations.append(set(observation))
        return _prediction(self, valid=bool(valid_mask.any()))

    def loss_aux(self, prediction, gt_boxes, gt_labels):
        del prediction, gt_boxes, gt_labels
        return {
            'loss_cls': self.parameter,
            'posterior_match_count': torch.tensor(3.),
            'history_match_fraction': torch.tensor(0.5),
        }


class StubWriter(nn.Module):
    def __init__(self):
        super().__init__()
        self.parameter = nn.Parameter(torch.tensor(0.25))
        self.calls = 0

    def forward(self, bev, anchors, decoded, confidence, valid_mask):
        del anchors, decoded, confidence, valid_mask
        self.calls += 1
        corrected = bev + self.parameter
        residual = corrected - bev
        return corrected, {
            'residual': residual,
            'write_l1': residual.detach().abs().mean(),
            'support_fraction': residual.detach().new_tensor(0.5),
        }


def _forward_fixture(use_history=True):
    detector = object.__new__(ObjectBEVR4Det)
    torch.nn.Module.__init__(detector)
    detector.seq_len = 3
    detector.use_history = use_history
    detector.object_bev_aux_weight = 2.0
    detector.object_bev_bank = StubBank()
    detector.object_bev_writer = StubWriter()

    frame_valid = [
        torch.tensor([True, False]),
        torch.tensor([True, True]),
        torch.tensor([True, True]),
    ]
    frame_points = [[torch.zeros(0), torch.zeros(0)] for _ in range(3)]
    frame_img = [torch.zeros(2, 3, 2, 2)] * 3
    frame_metas = [[{'sample_idx': 0}, {'sample_idx': 1}] for _ in range(3)]
    detector._split_sequence = lambda points, img, metas: (
        frame_points, frame_img, frame_metas, frame_valid, 2)
    detector._attach_frame_gt = lambda *args: None
    detector._make_observation = lambda features, img, metas: {
        'bev': features['pts_feats'][0],
        'img_feats': [],
        'depth_probs': features['depth_probs'],
        'lidar2img': features['lidar2img'],
        'image_hw': features['image_hw'],
    }

    def extract(points, img, metas, valid_mask, history):
        del points, img, metas, valid_mask, history
        bev = torch.zeros(2, 2, 3, 3, requires_grad=True)
        return {
            'pts_feats': [bev],
            'rssm_pre_fusion_feats': [bev],
            'depth_probs': torch.zeros(2, 1, 1, 1),
            'lidar2img': torch.eye(4).repeat(2, 1, 1),
            'image_hw': torch.tensor([[2., 2.], [2., 2.]]),
        }

    detector._extract_frame_features = extract
    dense_calls = []
    frontend_calls = []

    def dense_head(feats, gt_boxes, gt_labels, metas, ignore, sem,
                   reg_feats=None):
        del gt_boxes, gt_labels, metas, ignore, sem
        dense_calls.append({
            'feats': [feat.clone() for feat in feats],
            'reg_feats': None if reg_feats is None else [
                feat.clone() for feat in reg_feats],
        })
        return {'dense_loss': feats[0].sum() * 0.0 + 1.0}, {}

    detector.forward_pts_train = dense_head
    detector._add_frontend_losses = (
        lambda losses, features, metas, depth: frontend_calls.append(
            (losses, features, metas, depth)))

    gt_boxes = [[object(), object(), object()] for _ in range(2)]
    gt_labels = [[torch.tensor([0]), torch.tensor([1]), torch.tensor([2])]
                 for _ in range(2)]
    losses = detector.forward_train(
        points=[[], []], img_metas=[[], []], img=torch.zeros(2, 3, 3, 2, 2),
        gt_bboxes_3d=gt_boxes, gt_labels_3d=gt_labels,
        my_gt_depth=[torch.zeros(2, 2, 2)] * 3)
    return detector, losses, dense_calls, frontend_calls


def test_dense_head_is_only_final_detection_source_and_losses_once():
    detector, losses, dense_calls, frontend_calls = _forward_fixture()
    assert len(detector.object_bev_bank.calls) == 3
    assert detector.object_bev_writer.calls == 1
    assert len(dense_calls) == 1
    assert len(frontend_calls) == 1
    assert dense_calls[0]['feats'][0].unique().tolist() == [0.25]
    assert dense_calls[0]['reg_feats'][0].unique().tolist() == [0.25]
    assert losses['dense_loss'].item() == 1.0
    assert losses['object_bev.loss_cls'].item() == pytest.approx(2.0)
    assert losses['object_bev.posterior_match_count'].item() == pytest.approx(9.0)
    assert losses['object_bev.history_match_fraction'].item() == pytest.approx(0.5)
    assert 'object_bev.kl_raw' in losses
    assert 'object_bev.free_nats_fraction' in losses
    assert 'object_bev.posterior_std_mean' in losses
    assert 'object_bev.write_l1' in losses


def test_observation_whitelist_has_no_gt():
    detector, _, _, _ = _forward_fixture()
    allowed = {
        'bev', 'img_feats', 'depth_probs', 'lidar2img', 'image_hw',
        'valid_image_hw',
    }
    assert all(keys <= allowed for keys in detector.object_bev_bank.observations)


def test_use_history_false_runs_all_frames_but_resets_state():
    detector, _, _, _ = _forward_fixture(use_history=False)
    assert len(detector.object_bev_bank.calls) == 3
    assert [call['state'] for call in detector.object_bev_bank.calls] == [None] * 3


def test_use_history_true_keeps_bptt_and_bank_gradients_enabled():
    detector, _, _, _ = _forward_fixture(use_history=True)
    calls = detector.object_bev_bank.calls
    assert calls[0]['state'] is None
    assert calls[1]['state'] is calls[0]['state'] or calls[1]['state'] is not None
    assert all(call['grad_enabled'] for call in calls)


def test_history_frontend_no_grad_current_frontend_grad(monkeypatch):
    detector = object.__new__(ObjectBEVR4Det)
    torch.nn.Module.__init__(detector)
    seen = []

    def extract(*args, **kwargs):
        seen.append(torch.is_grad_enabled())
        return {'ok': True}

    detector.extract_feat = extract
    monkeypatch.setattr(
        detector_module, '_batch_norm_eval', lambda module: contextlib.nullcontext())
    detector._extract_frame_features(None, None, None, None, history=True)
    detector._extract_frame_features(None, None, None, None, history=False)
    assert seen == [False, True]


def test_writer_zero_initialization_is_exact_identity():
    writer = ObjectBEVWriter(
        bev_channels=4, rank=2, support_scale=2.0, chunk_size=2)
    bev = torch.randn(1, 4, 9, 11)
    anchors = torch.zeros(1, 2, 8)
    anchors[..., 3:6] = torch.log(torch.tensor([3.0, 2.0, 1.5]))
    anchors[..., 7] = 1.0
    decoded = {
        'occupancy_logits': torch.zeros(1, 2, 3, 3),
        'value': torch.zeros(1, 2, 2),
        'value_x': torch.zeros(1, 2, 2),
        'value_y': torch.zeros(1, 2, 2),
    }
    corrected, diagnostics = writer(
        bev, anchors, decoded, torch.ones(1, 2),
        torch.ones(1, 2, dtype=torch.bool))
    assert torch.equal(corrected, bev)
    assert diagnostics['write_l1'].item() == 0.0


class _CheckpointModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.img_backbone = nn.Linear(2, 2)
        self.pts_bbox_head = nn.Linear(2, 3)
        self.temporal_fusion = nn.Linear(2, 2)
        self.object_bev_bank = nn.Linear(2, 2)


def test_checkpoint_loads_frontend_and_dense_head_without_temporal_or_bank(tmp_path):
    source = _CheckpointModule()
    checkpoint = tmp_path / 'source.pth'
    torch.save({'state_dict': {
        'module.' + key: value for key, value in source.state_dict().items()}},
        checkpoint)
    target = _CheckpointModule()
    with torch.no_grad():
        target.img_backbone.weight.zero_()
        target.pts_bbox_head.weight.zero_()
    report = load_object_bev_checkpoint(target, checkpoint)
    assert torch.equal(target.img_backbone.weight, source.img_backbone.weight)
    assert torch.equal(target.pts_bbox_head.weight, source.pts_bbox_head.weight)
    assert any(key.startswith('pts_bbox_head.') for key in report['loaded'])
    assert not any(key.startswith('temporal_fusion.') for key in report['loaded'])
    assert not any(key.startswith('object_bev_bank.') for key in report['loaded'])


def test_init_weights_is_idempotent(monkeypatch):
    detector = object.__new__(ObjectBEVR4Det)
    detector._shared_init_done = False
    detector.frontend_checkpoint = 'shared.pth'
    detector.frontend_load_report = {}
    calls = {'init': 0, 'load': 0}

    monkeypatch.setattr(
        detector_module.R4Det, 'init_weights',
        lambda self: calls.__setitem__('init', calls['init'] + 1))

    def load(module, checkpoint):
        del module, checkpoint
        calls['load'] += 1
        return {'loaded': []}

    monkeypatch.setattr(detector_module, 'load_object_bev_checkpoint', load)
    ObjectBEVR4Det.init_weights(detector)
    ObjectBEVR4Det.init_weights(detector)
    assert calls == {'init': 1, 'load': 1}


def test_constructor_keeps_original_dense_head(monkeypatch):
    class Anchor3DHead(nn.Module):
        pass

    dense_head = Anchor3DHead()

    def base_init(self, **kwargs):
        del kwargs
        torch.nn.Module.__init__(self)
        self.temporal_fusion = None
        self.pts_bbox_head = dense_head
        self.img_rpn_head = None
        self.img_roi_head = None
        self.freeze_images = False
        self.freeze_depths = False
        self.freeze_radars = False
        self.num_classes = 4
        self.img_channels = 256
        self.point_cloud_range = (0, -39.68, -4, 69.12, 39.68, 2)
        self.grid_config = {'dbound': (1, 73, 1)}

    monkeypatch.setattr(detector_module.R4Det, '__init__', base_init)
    detector = ObjectBEVR4Det(
        object_bev_bank=nn.Identity(),
        object_bev_writer=nn.Identity(),
        frontend_checkpoint='',
        temporal_fusion=None)
    assert detector.pts_bbox_head is dense_head

def test_writer_builder_uses_real_chunk_size_argument():
    writer = detector_module._build_module(
        {'bev_channels': 4, 'rank': 2, 'chunk_size': 3},
        ObjectBEVWriter)
    assert writer.chunk_size == 3
