from types import MethodType, SimpleNamespace

import pytest
import torch
import torch.nn as nn

from mmcv import Config
from mmdet3d.core import LiDARInstance3DBoxes

from me_rssm.object_query.detector import (
    ObjectQueryR4Det,
    load_frontend_checkpoint,
)


def _boxes():
    return LiDARInstance3DBoxes(torch.tensor(
        [[0.0, 0.0, 1.0, 2.0, 4.0, 1.5, 0.0]]))


class _StubHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(1.0))
        self.aggregation = SimpleNamespace(bev_x_is_height=False)
        self.calls = []

    def forward(self, *args, **kwargs):
        raise AssertionError('old Anchor3DHead call path was used')

    def forward_frame(self, observation, state=None, valid_mask=None,
                      deterministic=None):
        batch = observation['bev'].shape[0]
        self.calls.append({
            'keys': tuple(sorted(observation)),
            'bev_requires_grad': observation['bev'].requires_grad,
            'bev_has_graph': observation['bev'].grad_fn is not None,
            'state_input': state,
            'valid_mask': valid_mask.detach().clone(),
            'deterministic': deterministic,
        })
        value = observation['bev'].sum() * self.weight
        if state is not None:
            value = value + state['value']
        scores = value.expand(3, batch, 2, 4)
        anchors = value.expand(3, batch, 2, 8)
        return {
            'all_cls_scores': [scores] * 3,
            'all_anchors': [anchors] * 3,
            'state': {'value': value},
            'kl_loss': value * 0.0,
        }

    def loss(self, prediction, gt_bboxes_3d, gt_labels_3d):
        del gt_bboxes_3d, gt_labels_3d
        value = prediction['all_cls_scores'][-1].sum()
        return {'loss_query': value, 'loss_kl': prediction['kl_loss']}

    def get_bboxes(self, prediction, img_metas, rescale=False):
        del prediction, rescale
        return [(_boxes(), torch.tensor([0.9]), torch.tensor([0]))
                for _ in img_metas]


def _make_detector():
    detector = object.__new__(ObjectQueryR4Det)
    nn.Module.__init__(detector)
    detector.seq_len = 3
    detector.training = True
    detector.temporal_fusion = None
    detector.pts_bbox_head = _StubHead()
    detector.img_rpn_head = None
    detector.img_roi_head = None
    detector.bev_h_ = 8
    detector.bev_w_ = 8
    detector.depth_net = None
    detector.use_depth_supervision = False
    detector.use_props_supervision = False
    detector.use_msk2d_supervision = False
    detector.rangeview_foreground = None
    detector.proposal_layer_former = None
    detector.proposal_layer_latter = None
    detector.frontend_scale = nn.Parameter(torch.tensor(2.0))
    detector.bn = nn.BatchNorm2d(1)
    detector.frontend_bn_modes = []

    def fake_extract(self, points, img, metas, is_valid_mask=None,
                     feat_or_dict=0, curr_frame_supervision=True):
        del points, is_valid_mask, feat_or_dict
        step = metas[0]['step']
        self.frontend_bn_modes.append(self.bn.training)
        batch = img.shape[0]
        bev = self.frontend_scale.view(1, 1, 1, 1).expand(batch, 4, 8, 8)
        return {
            'img_feats': [bev],
            'pts_feats': [bev],
            'pd_depths': bev,
            'reader_lidar2img': torch.eye(4).view(1, 1, 4, 4).repeat(
                batch, 1, 1, 1),
            'gt_depths': bev.detach(),
            'gt_bev_mask': bev.detach(),
            'bbox_Mask': bev.detach(),
            'segmentation': bev.detach(),
            'rangeview_logit': None,
            'step': step,
            'curr_frame_supervision': curr_frame_supervision,
        }

    detector.extract_feat = MethodType(fake_extract, detector)
    return detector


def _sequence_inputs(current_edge_valid=False):
    batch, seq_len, height, width = 2, 3, 16, 20
    points = [[torch.zeros(1, 4) for _ in range(seq_len)]
              for _ in range(batch)]
    img = torch.zeros(batch, seq_len, 3, height, width)
    metas = []
    for sample in range(batch):
        sample_metas = []
        for step in range(seq_len):
            valid = 1
            if sample == 1 and step == 1:
                valid = 0
            if step == seq_len - 1 and not current_edge_valid:
                valid = 0
            sample_metas.append({
                'step': step,
                'img_shape': (height, width, 3),
                'is_prev_frame_valid': valid,
            })
        metas.append(sample_metas)
    gt_boxes = [[_boxes() for _ in range(seq_len)] for _ in range(batch)]
    gt_labels = [[torch.tensor([0]) for _ in range(seq_len)]
                 for _ in range(batch)]
    return points, img, metas, gt_boxes, gt_labels


def test_sequence_whitelist_grad_state_and_current_validity():
    detector = _make_detector()
    points, img, metas, gt_boxes, gt_labels = _sequence_inputs(
        current_edge_valid=False)
    losses = detector.forward_train(
        points=points, img=img, img_metas=metas,
        gt_bboxes_3d=gt_boxes, gt_labels_3d=gt_labels)

    calls = detector.pts_bbox_head.calls
    assert len(calls) == 3
    assert detector.frontend_bn_modes == [False, False, True]
    allowed = {'bev', 'img_feats', 'depth_probs', 'lidar2img', 'image_hw'}
    assert all(set(call['keys']) == allowed for call in calls)
    assert calls[0]['bev_has_graph'] is False
    assert calls[1]['bev_has_graph'] is False
    assert calls[2]['bev_has_graph'] is True
    assert calls[0]['state_input'] is None
    assert calls[1]['state_input'] is not None
    assert calls[1]['valid_mask'].tolist() == [True, False]
    # Current supervision is valid even when the last history edge is not.
    assert calls[2]['valid_mask'].tolist() == [True, True]

    losses['loss_query'].backward()
    assert detector.frontend_scale.grad is not None
    assert detector.frontend_scale.grad.abs().sum() > 0
    # The history observations are detached, but query state remains in the
    # graph through the head's own recurrent transition.
    assert detector.pts_bbox_head.weight.grad is not None
    assert detector.pts_bbox_head.weight.grad.abs().sum() > 0

    detector.zero_grad()
    detector.forward_train(
        points=points, img=img, img_metas=metas,
        gt_bboxes_3d=gt_boxes, gt_labels_3d=gt_labels)
    assert detector.pts_bbox_head.calls[3]['state_input'] is None


def test_simple_test_native_result_format():
    detector = _make_detector()
    detector.eval()
    points, img, metas, _, _ = _sequence_inputs()
    results = detector.simple_test(points, metas, img=img)
    assert len(results) == 2
    assert set(results[0]) == {'pts_bbox'}
    assert set(results[0]['pts_bbox']) >= {
        'boxes_3d', 'scores_3d', 'labels_3d'}


def test_observation_rejects_multicamera_and_partial_valid_hw():
    detector = _make_detector()
    features = {
        'img_feats': [torch.zeros(1, 4, 8, 8)],
        'pts_feats': [torch.zeros(1, 4, 8, 8)],
        'pd_depths': torch.zeros(1, 4, 8, 8),
        'reader_lidar2img': torch.eye(4).view(1, 1, 4, 4).repeat(1, 2, 1, 1),
    }
    with pytest.raises(NotImplementedError, match='multi-camera'):
        detector._make_observation(
            features, torch.zeros(1, 3, 16, 20), [{'img_shape': (16, 20)}])

    features = {
        'img_feats': [torch.zeros(2, 4, 8, 8)],
        'pts_feats': [torch.zeros(2, 4, 8, 8)],
        'pd_depths': torch.zeros(2, 4, 8, 8),
        'reader_lidar2img': torch.eye(4).view(1, 1, 4, 4).repeat(2, 1, 1, 1),
    }
    with pytest.raises(ValueError, match='every sample'):
        detector._make_observation(
            features, torch.zeros(2, 3, 16, 20),
            [{'valid_image_hw': (16, 20)}, {'img_shape': (16, 20)}])


class _SourceHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor(99.0))


class _CheckpointModule(nn.Module):
    def __init__(self):
        super().__init__()
        self.img_backbone = nn.Linear(2, 2, bias=False)
        self.depth_net = nn.Linear(2, 2, bias=False)
        self.pts_bbox_head = _SourceHead()
        self.temporal_fusion = nn.Linear(2, 2, bias=False)


def test_frontend_checkpoint_filters_old_head_and_temporal(tmp_path):
    source = _CheckpointModule()
    with torch.no_grad():
        source.img_backbone.weight.fill_(7.0)
        source.depth_net.weight.fill_(6.0)
    checkpoint = tmp_path / 'legacy.pth'
    torch.save({'state_dict': {'module.' + key: value for key, value in
                               source.state_dict().items()}}, checkpoint)

    target = _CheckpointModule()
    with torch.no_grad():
        target.img_backbone.weight.zero_()
        target.depth_net.weight.zero_()
        target.pts_bbox_head.weight.fill_(42.0)
    report = load_frontend_checkpoint(target, checkpoint)
    assert torch.allclose(target.img_backbone.weight,
                          torch.full_like(target.img_backbone.weight, 7.0))
    assert torch.allclose(target.depth_net.weight,
                          torch.full_like(target.depth_net.weight, 6.0))
    assert torch.allclose(target.pts_bbox_head.weight,
                          torch.full_like(target.pts_bbox_head.weight, 42.0))
    assert 'pts_bbox_head.weight' in report['skipped']
    assert 'temporal_fusion.weight' in report['skipped']


def test_frontend_checkpoint_rejects_missing_shared_tensor(tmp_path):
    source = _CheckpointModule()
    state = source.state_dict()
    state.pop('depth_net.weight')
    checkpoint = tmp_path / 'missing.pth'
    torch.save({'state_dict': state}, checkpoint)
    with pytest.raises(RuntimeError, match='missing'):
        load_frontend_checkpoint(_CheckpointModule(), checkpoint)


class _ResetLinear(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._params_init_info = {
            self.weight: {
                'init_info': 'test',
                'tmp_mean_value': self.weight.data.mean(),
            }
        }

    def init_weights(self):
        nn.init.constant_(self.weight, 3.0)


def test_init_weights_loads_after_base_init_once(tmp_path):
    source = _CheckpointModule()
    with torch.no_grad():
        source.img_backbone.weight.fill_(7.0)
        source.depth_net.weight.fill_(6.0)
    checkpoint = tmp_path / 'frontend.pth'
    torch.save({'state_dict': source.state_dict()}, checkpoint)

    detector = object.__new__(ObjectQueryR4Det)
    nn.Module.__init__(detector)
    detector.img_backbone = _ResetLinear(2, 2, bias=False)
    detector.depth_net = _ResetLinear(2, 2, bias=False)
    detector.pts_bbox_head = _ResetLinear(2, 2, bias=False)
    detector.temporal_fusion = _ResetLinear(2, 2, bias=False)
    detector.frontend_checkpoint = str(checkpoint)
    detector.frontend_load_report = {}
    detector._frontend_init_done = False
    detector.init_cfg = None
    detector._is_init = False
    detector._params_init_info = {}

    detector.init_weights()
    assert torch.allclose(detector.img_backbone.weight,
                          torch.full_like(detector.img_backbone.weight, 7.0))
    assert torch.allclose(detector.pts_bbox_head.weight,
                          torch.full_like(detector.pts_bbox_head.weight, 3.0))
    assert detector.frontend_load_report['loaded']

    with torch.no_grad():
        detector.img_backbone.weight.fill_(5.0)
    detector.init_weights()
    assert torch.allclose(detector.img_backbone.weight,
                          torch.full_like(detector.img_backbone.weight, 5.0))


@pytest.mark.parametrize('path, mode', [
    ('me_rssm/configs/TJ4D-R4Det_object_query_rssm.py', 'rssm'),
    ('me_rssm/configs/TJ4D-R4Det_object_query_deterministic.py',
     'deterministic'),
])
def test_effective_config(path, mode):
    config = Config.fromfile(path)
    assert config.model.type == 'ObjectQueryR4Det'
    assert config.model.temporal_fusion is None
    assert config.model.seq_len == 3
    assert config.model.pts_bbox_head.type == 'ObjectQueryHead'
    assert config.model.pts_bbox_head.state_mode == mode
    assert config.model.pts_bbox_head.kl_weight == 0.001
    assert config.model.pts_bbox_head.aggregation.bev_x_is_height is False
    assert config.model.pts_bbox_head.aggregation.depth_range == (1, 73, 1)
    assert config.find_unused_parameters is True
    assert config.custom_hooks == []
    assert config.data.train.dataset.seq_len == 3
    assert config.data.val.seq_len == 3
    assert config.data.test.seq_len == 3
