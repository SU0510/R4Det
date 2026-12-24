"""Frozen R4Det observation adapter. Baseline parameter names stay unchanged."""
import copy
from contextlib import contextmanager
import torch
from mmdet.models import DETECTORS
from .R4Det import R4Det
from me_rssm.box_query.reader import BoxQueryReader, refine_result


def split_observation(observation, index):
    return dict(bev=observation['bev'][index].detach(),
                img_feats=[f[index].detach() for f in observation['img_feats']],
                points=observation['points'][index].detach(),
                lidar2img=observation['lidar2img'][index].detach().float(),
                image_hw=observation['image_hw'])


@DETECTORS.register_module()
class BoxQueryR4Det(R4Det):
    def __init__(self, box_query_reader=None, box_query_mode='geometry',
                 box_query_quality_margin=0., box_query_arm='both', **kwargs):
        if kwargs.get('ped_center_head') is not None:
            raise ValueError('old Ped branch cannot be combined with box-query v1')
        head = kwargs.get('pts_bbox_head', {})
        if head.get('ocgr_cfg') or head.get('ocgr') or head.get('ocgr_refine'):
            raise ValueError('OCGR-trained coarse is not an approved source')
        super().__init__(**kwargs)
        self.box_query_spec = copy.deepcopy(dict(box_query_reader or {}))
        self.box_query_reader = BoxQueryReader(**self.box_query_spec)
        if box_query_arm not in ('bev','image','radar','both'):
            raise ValueError('unknown modality ablation')
        self.box_query_arm = box_query_arm
        self.box_query_reader.use_image = box_query_arm in ('image','both')
        self.box_query_reader.use_radar = box_query_arm in ('radar','both')
        self.box_query_mode = box_query_mode
        self.box_query_quality_margin = box_query_quality_margin
        for name, parameter in self.named_parameters():
            parameter.requires_grad_(name.startswith('box_query_reader.'))
        self.train(False)

    def train(self, mode=True):
        # Every source descendant stays eval, including BN and posterior sampling.
        super().train(False)
        self.training = mode
        if hasattr(self, 'box_query_reader'):
            self.box_query_reader.train(mode)
        return self

    @contextmanager
    def frozen_source_mode(self):
        # R4Det preprocessing branches on self.training, not only child modes.
        before = self.training
        self.training = False
        try:
            with torch.no_grad():
                yield
        finally:
            self.training = before

    def observe(self, points, img_metas, img, **kwargs):
        # GT never enters proposal generation. Copy mutable metas because the
        # baseline adds projection fields in-place during preprocessing.
        with self.frozen_source_mode():
            return super().simple_test(
                points, copy.deepcopy(img_metas), img,
                return_box_query_inputs=True, **kwargs)

    def simple_test(self, points, img_metas, img=None, rescale=False, **kwargs):
        if kwargs.pop('return_box_query_inputs', False):
            return self.observe(points, img_metas, img, rescale=rescale)
        baseline, observation = self.observe(points, img_metas, img, rescale=rescale)
        output = []
        for index, item in enumerate(baseline):
            new = dict(item)
            new['pts_bbox'], _ = refine_result(
                self.box_query_reader, item['pts_bbox'],
                split_observation(observation, index), self.box_query_mode,
                self.box_query_quality_margin)
            output.append(new)
        return output

    def forward_train(self, points=None, img_metas=None, img=None,
                      gt_bboxes_3d=None, gt_labels_3d=None, **kwargs):
        if gt_bboxes_3d is None or gt_labels_3d is None:
            raise ValueError('current-frame geometry supervision is required')
        baseline, observation = self.observe(points, img_metas, img)
        loss = {}
        for index, item in enumerate(baseline):
            obs = split_observation(observation, index)
            pred = item['pts_bbox']
            all_labels = pred['labels_3d'].to(obs['bev'].device)
            target = (all_labels == 2) | (all_labels == 3)
            labels = all_labels[target]
            proposals = pred['boxes_3d'].tensor.to(obs['bev'].device).float()[target]
            scores = pred['scores_3d'].to(obs['bev'].device).float()[target]
            result = self.box_query_reader(proposals, scores, labels, obs)
            # Instance-major [B][N], identical to the parent's temporal layout.
            gt = gt_bboxes_3d[index][-1].tensor.to(proposals.device).float()
            gt_label = gt_labels_3d[index][-1].to(proposals.device)
            current = self.box_query_reader.loss(result, proposals, labels, gt, gt_label)
            for key, value in current.items():
                loss[key] = loss.get(key, 0.) + value / len(baseline)
        return loss
