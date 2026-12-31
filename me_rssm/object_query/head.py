"""Object-query detection head with an explicit per-sequence state."""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

from mmdet.models import HEADS
from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes
from .state import ObjectQueryRSSM


@HEADS.register_module()
class ObjectQueryHead(nn.Module):
    """Sparse object-query head producing final boxes without candidates."""

    def __init__(self,
                 num_classes=4,
                 num_queries=128,
                 num_memory=64,
                 embed_dims=128,
                 hidden_dim=128,
                 latent_dim=32,
                 num_layers=3,
                 pc_range=(-51.2, -51.2, -5.0, 51.2, 51.2, 3.0),
                 aggregation=None,
                 state_mode='deterministic',
                 kl_weight=0.1,
                 train_cfg=None,
                 test_cfg=None,
                 **kwargs):
        super().__init__()
        if num_memory > num_queries:
            raise ValueError('num_memory must not exceed num_queries')
        if state_mode not in ('deterministic', 'rssm'):
            raise ValueError("state_mode must be 'deterministic' or 'rssm'")

        self.num_classes = num_classes
        self.num_queries = num_queries
        self.num_memory = num_memory
        self.embed_dims = embed_dims
        self.hidden_dim = hidden_dim
        self.latent_dim = latent_dim
        self.pc_range = tuple(pc_range)
        self.kl_weight = float(kl_weight)
        self.state_mode = state_mode
        self.train_cfg = {} if train_cfg is None else train_cfg
        self.test_cfg = {} if test_cfg is None else test_cfg

        self.init_anchors = nn.Parameter(
            self._make_initial_anchors(num_queries))
        self.init_features = nn.Parameter(
            torch.randn(num_queries, embed_dims) * 0.02)

        self.aggregation = self._build_aggregation(aggregation)
        self.state_module = ObjectQueryRSSM(
            feature_dim=embed_dims, hidden_dim=hidden_dim,
            latent_dim=latent_dim, mode=self.state_mode)

        self.position_encoder = nn.Sequential(
            nn.Linear(8, hidden_dim), nn.SiLU(),
            nn.Linear(hidden_dim, embed_dims))
        self.content_attn = nn.ModuleList([
            nn.MultiheadAttention(embed_dims, 8, dropout=0.0,
                                  batch_first=True)
            for _ in range(num_layers)
        ])
        self.position_attn = nn.ModuleList([
            nn.MultiheadAttention(embed_dims, 8, dropout=0.0,
                                  batch_first=True)
            for _ in range(num_layers)
        ])
        self.content_norm = nn.ModuleList([
            nn.LayerNorm(embed_dims) for _ in range(num_layers)])
        self.position_norm = nn.ModuleList([
            nn.LayerNorm(embed_dims) for _ in range(num_layers)])
        self.refine_anchor = nn.ModuleList([
            nn.Sequential(nn.Linear(embed_dims, hidden_dim), nn.SiLU(),
                          nn.Linear(hidden_dim, 8))
            for _ in range(num_layers)
        ])
        self.ffn = nn.ModuleList([
            nn.Sequential(
                nn.Linear(embed_dims, hidden_dim), nn.SiLU(),
                nn.Linear(hidden_dim, embed_dims))
            for _ in range(num_layers)
        ])
        self.ffn_norm = nn.ModuleList([
            nn.LayerNorm(embed_dims) for _ in range(num_layers)])
        self.box_head = nn.Linear(embed_dims, 8)
        self.cls_head = nn.Linear(embed_dims, num_classes)

    def _make_initial_anchors(self, num_queries):
        xmin, ymin, zmin, xmax, ymax, zmax = self.pc_range
        cols = int(math.ceil(math.sqrt(num_queries)))
        rows = int(math.ceil(float(num_queries) / cols))
        index = torch.arange(num_queries, dtype=torch.float32)
        gx = (index % cols + 0.5) / cols
        gy = (torch.div(index, cols, rounding_mode='floor') + 0.5) / rows
        anchors = torch.zeros(num_queries, 8)
        anchors[:, 0] = xmin + gx * (xmax - xmin)
        anchors[:, 1] = ymin + gy * (ymax - ymin)
        anchors[:, 2] = 0.5 * (zmin + zmax)
        anchors[:, 3:6] = torch.tensor(
            [math.log(1.9), math.log(4.5), math.log(1.7)])
        anchors[:, 7] = 1.0
        return anchors

    def _build_aggregation(self, aggregation):
        if aggregation is None:
            raise ValueError('aggregation must be a module or config')
        if isinstance(aggregation, nn.Module):
            return aggregation
        if not isinstance(aggregation, dict):
            raise TypeError('aggregation must be an nn.Module or dict')
        cfg = dict(aggregation)
        type_name = cfg.pop('type', 'ObjectGeometryAggregation')
        if type_name != 'ObjectGeometryAggregation':
            raise ValueError('unsupported aggregation type: {}'.format(
                type_name))
        from .aggregation import ObjectGeometryAggregation
        cfg.setdefault('feature_dim', self.embed_dims)
        cfg.setdefault('pc_range', self.pc_range)
        return ObjectGeometryAggregation(**cfg)

    def _normalize_anchor(self, anchors):
        xmin, ymin, zmin, xmax, ymax, zmax = self.pc_range
        scale = anchors.new_tensor(
            [xmax - xmin, ymax - ymin, zmax - zmin, 1, 1, 1, 1, 1])
        origin = anchors.new_tensor([xmin, ymin, zmin, 0, 0, 0, 0, 0])
        return (anchors - origin) / scale

    def _sanitize_anchors(self, anchors):
        xmin, ymin, zmin, xmax, ymax, zmax = self.pc_range
        xyz = anchors[..., :3]
        bounds = anchors.new_tensor(
            [[xmin, ymin, zmin], [xmax, ymax, zmax]])
        xyz = torch.max(torch.min(xyz, bounds[1]), bounds[0])
        dims = anchors[..., 3:6].clamp(min=math.log(0.05),
                                       max=math.log(20.0))
        sincos = F.normalize(anchors[..., 6:8], dim=-1, eps=1e-6)
        return torch.cat([xyz, dims, sincos], dim=-1)

    def _empty_state(self, batch_size, device):
        return {
            'anchor': self.init_anchors.new_zeros(
                batch_size, self.num_memory, 8),
            'feature': self.init_features.new_zeros(
                batch_size, self.num_memory, self.embed_dims),
            'h': self.init_features.new_zeros(
                batch_size, self.num_memory, self.hidden_dim),
            'z': self.init_features.new_zeros(
                batch_size, self.num_memory, self.latent_dim),
            'confidence': self.init_features.new_zeros(
                batch_size, self.num_memory),
            'slot_id': torch.full(
                (batch_size, self.num_memory), -1, device=device,
                dtype=torch.long),
            'valid': torch.zeros(batch_size, self.num_memory, dtype=torch.bool,
                                 device=device),
            'next_id': torch.zeros(batch_size, device=device,
                                   dtype=torch.long),
        }

    def _prepare_queries(self, batch_size, state, device):
        init_anchor = self.init_anchors.unsqueeze(0).expand(
            batch_size, -1, -1)
        init_feature = self.init_features.unsqueeze(0).expand(
            batch_size, -1, -1)
        zero_h = init_feature.new_zeros(batch_size, self.num_queries,
                                       self.hidden_dim)
        zero_z = init_feature.new_zeros(batch_size, self.num_queries,
                                       self.latent_dim)
        if state is None:
            invalid_memory = self._empty_state(batch_size, device)
            anchor = init_anchor
            feature = init_feature
            h, z = zero_h, zero_z
            confidence = init_feature.new_zeros(batch_size, self.num_queries)
            slot_id = torch.arange(self.num_queries, device=device,
                                   dtype=torch.long).unsqueeze(0).expand(
                                       batch_size, -1).clone()
            next_id_after_birth = torch.full(
                (batch_size,), self.num_queries, device=device,
                dtype=torch.long)
        else:
            required = ('anchor', 'feature', 'h', 'z', 'confidence',
                        'slot_id', 'valid', 'next_id')
            missing = [key for key in required if key not in state]
            if missing:
                raise KeyError('state missing fields: {}'.format(missing))
            if state['anchor'].shape[0] != batch_size:
                raise ValueError('state batch size does not match observation')
            expected_memory_shape = (batch_size, self.num_memory)
            if tuple(state['anchor'].shape[:2]) != expected_memory_shape:
                raise ValueError('state memory must have shape [B, M]')
            state_valid = state['valid'].to(device=device, dtype=torch.bool)
            if tuple(state_valid.shape) != expected_memory_shape:
                raise ValueError('state valid must have shape [B, M]')
            if tuple(state['next_id'].shape) != (batch_size,):
                raise ValueError('state next_id must have shape [B]')
            invalid_memory = {
                'anchor': state['anchor'],
                'feature': state['feature'],
                'h': state['h'],
                'z': state['z'],
                'confidence': state['confidence'],
                'slot_id': state['slot_id'],
                'valid': state_valid,
                'next_id': state['next_id'],
            }

            anchors, features, hs, zs, confs, slots = [], [], [], [], [], []
            next_ids = []
            for batch_idx in range(batch_size):
                keep = state_valid[batch_idx].bool()
                count = min(int(keep.sum().item()), self.num_memory)
                take = keep.nonzero(as_tuple=False).flatten()[:count]
                birth_count = self.num_queries - count
                birth_start = int(state['next_id'][batch_idx].item())
                if birth_count:
                    birth_query_index = torch.div(
                        torch.arange(birth_count, device=device) *
                        self.num_queries, birth_count, rounding_mode='floor')
                else:
                    birth_query_index = torch.empty(
                        0, device=device, dtype=torch.long)
                birth_slots = torch.arange(
                    birth_start, birth_start + birth_count,
                    device=device, dtype=torch.long)
                anchors.append(torch.cat([
                    state['anchor'][batch_idx, take],
                    init_anchor[batch_idx, birth_query_index]], dim=0))
                features.append(torch.cat([
                    state['feature'][batch_idx, take],
                    init_feature[batch_idx, birth_query_index]], dim=0))
                hs.append(torch.cat([
                    state['h'][batch_idx, take], zero_h[batch_idx, count:]],
                    dim=0))
                zs.append(torch.cat([
                    state['z'][batch_idx, take], zero_z[batch_idx, count:]],
                    dim=0))
                confs.append(torch.cat([
                    state['confidence'][batch_idx, take],
                    init_feature.new_zeros(birth_count)], 0))
                slots.append(torch.cat([
                    state['slot_id'][batch_idx, take], birth_slots], 0))
                next_ids.append(birth_start + birth_count)
            anchor = torch.stack(anchors)
            feature = torch.stack(features)
            h = torch.stack(hs)
            z = torch.stack(zs)
            confidence = torch.stack(confs)
            slot_id = torch.stack(slots)
            next_id_after_birth = torch.as_tensor(
                next_ids, device=device, dtype=torch.long)
        return (anchor, feature, h, z, confidence, slot_id,
                next_id_after_birth, invalid_memory)

    def _apply_anchor_delta(self, anchors, delta, scale):
        xmin, ymin, zmin, xmax, ymax, zmax = self.pc_range
        unit_scale = anchors.new_tensor([
            (xmax - xmin) * scale, (ymax - ymin) * scale,
            (zmax - zmin) * scale, 0.25, 0.25, 0.25])
        bounded_delta = torch.tanh(delta[..., :6]) * unit_scale
        yaw_residual = delta[..., 6:8]
        return self._sanitize_anchors(torch.cat([
            anchors[..., :6] + bounded_delta,
            anchors[..., 6:8] + yaw_residual], dim=-1))

    @staticmethod
    def _reduce_kl(kl, batch_size, valid_mask, reference):
        if not torch.is_tensor(kl):
            return reference.new_tensor(float(kl))
        if kl.numel() == 1:
            return kl.reshape(())
        if kl.dim() > 1:
            kl = kl.reshape(kl.shape[0], -1).mean(dim=-1)
        valid = valid_mask.to(device=kl.device, dtype=kl.dtype)
        return (kl * valid).sum() / valid.sum().clamp(min=1.0)

    def _select_memory(self, fields, confidence, valid_mask, invalid_memory,
                       next_id_after_birth):
        indices = torch.topk(confidence.detach(), self.num_memory,
                             dim=1).indices
        selected = {}
        for key, value in fields.items():
            if key == 'slot_id':
                selected[key] = torch.gather(value, 1, indices)
            else:
                gather_index = indices.reshape(
                    value.shape[0], self.num_memory,
                    *([1] * (value.dim() - 2)))
                gather_index = gather_index.expand(
                    value.shape[0], self.num_memory, *value.shape[2:])
                selected[key] = torch.gather(value, 1, gather_index)

        if valid_mask is None:
            valid_mask = torch.ones(confidence.shape[0], dtype=torch.bool,
                                    device=confidence.device)
        for key in selected:
            pieces = []
            for batch_idx in range(confidence.shape[0]):
                if valid_mask[batch_idx]:
                    pieces.append(selected[key][batch_idx])
                else:
                    pieces.append(invalid_memory[key][batch_idx])
            selected[key] = torch.stack(pieces, dim=0)
        selected['valid'] = torch.stack([
            (torch.ones(self.num_memory, dtype=torch.bool,
                        device=confidence.device)
             if valid_mask[batch_idx] else invalid_memory['valid'][batch_idx])
            for batch_idx in range(confidence.shape[0])
        ], dim=0)
        selected['next_id'] = torch.where(
            valid_mask, next_id_after_birth, invalid_memory['next_id'])
        return selected

    def forward_frame(self, observation, state=None,
                      valid_mask=None, deterministic=None):
        if not isinstance(observation, dict):
            raise TypeError('observation must be a dict')
        batch_size = self._infer_batch_size(observation)
        device = self.init_anchors.device
        if valid_mask is None:
            valid_mask = torch.ones(batch_size, dtype=torch.bool, device=device)
        else:
            valid_mask = torch.as_tensor(valid_mask, dtype=torch.bool,
                                         device=device)
            if valid_mask.shape != (batch_size,):
                raise ValueError('valid_mask must have shape [B]')

        (anchors, features, h, z, confidence, slot_id,
         next_id_after_birth, invalid_memory) = self._prepare_queries(
             batch_size, state, device)
        prior = self.state_module.predict(
            h, z, self._normalize_anchor(anchors))
        anchor_delta = self.box_head(prior['feature'])
        anchors = self._apply_anchor_delta(anchors, anchor_delta, 0.02)
        features = features + prior['feature']

        all_cls_scores, all_anchors = [], []
        kls = []
        for layer_idx in range(len(self.content_attn)):
            position = self.position_encoder(self._normalize_anchor(anchors))
            content_attended = self.content_attn[layer_idx](
                features, features, features, need_weights=False)[0]
            position_attended = self.position_attn[layer_idx](
                position, position, position, need_weights=False)[0]
            features = self.content_norm[layer_idx](
                features + content_attended)
            position = self.position_norm[layer_idx](
                position + position_attended)
            instance_features = features + position

            observation_features = self.aggregation(
                instance_features, anchors, observation)
            posterior = self.state_module.update(
                {key: value for key, value in prior.items()},
                observation_features, deterministic=deterministic)
            features = posterior['feature']
            delta = self.refine_anchor[layer_idx](features + position)
            anchors = self._apply_anchor_delta(anchors, delta, 0.01)
            features = self.ffn_norm[layer_idx](
                features + self.ffn[layer_idx](features))

            cls_scores = self.cls_head(features)
            all_cls_scores.append(cls_scores)
            all_anchors.append(anchors)
            kls.append(self._reduce_kl(
                posterior.get('kl', features.new_zeros(())),
                batch_size, valid_mask, features))

        confidence = torch.sigmoid(all_cls_scores[-1]).amax(dim=-1)
        fields = {
            'anchor': all_anchors[-1],
            'feature': features,
            'h': posterior['h'],
            'z': posterior['z'],
            'confidence': confidence,
            'slot_id': slot_id,
        }
        next_state = self._select_memory(
            fields, confidence, valid_mask, invalid_memory,
            next_id_after_birth)
        kl_loss = torch.stack(kls).mean()
        return {
            'all_cls_scores': all_cls_scores,
            'all_anchors': all_anchors,
            'state': next_state,
            'kl_loss': kl_loss,
        }

    @staticmethod
    def _infer_batch_size(observation):
        for value in observation.values():
            if torch.is_tensor(value):
                return value.shape[0]
            if isinstance(value, (list, tuple)) and value:
                first = value[0]
                if torch.is_tensor(first):
                    return first.shape[0]
        raise ValueError('cannot infer batch size from observation')

    @staticmethod
    def _boxes_to_anchors(gt_bboxes):
        center = gt_bboxes.gravity_center.to(dtype=torch.float32)
        boxes = gt_bboxes.tensor.to(device=center.device, dtype=torch.float32)
        dims = boxes[:, 3:6].clamp(min=1e-4).log()
        yaw = boxes[:, 6]
        return torch.cat([
            center, dims, yaw.sin().unsqueeze(-1),
            yaw.cos().unsqueeze(-1)], dim=-1)

    def _match_batch(self, anchors, cls_scores, gt_anchors, gt_labels):
        num_gt = gt_anchors.shape[0]
        if num_gt == 0:
            empty = torch.empty(0, dtype=torch.long, device=anchors.device)
            return empty, empty
        normalized_pred = self._normalize_anchor(anchors)
        normalized_gt = self._normalize_anchor(gt_anchors)
        reg_cost = (normalized_pred[:, None] - normalized_gt[None]).abs().sum(-1)
        probs = cls_scores.sigmoid()
        log_prob = -F.softplus(-cls_scores)
        log_not_prob = -F.softplus(cls_scores)
        alpha, gamma = 0.25, 2.0
        pos_cost = -alpha * (1.0 - probs).pow(gamma) * log_prob
        neg_cost = -(1.0 - alpha) * probs.pow(gamma) * \
            log_not_prob
        cls_cost = pos_cost[:, gt_labels] - neg_cost[:, gt_labels]
        cost = cls_cost + reg_cost
        rows, cols = linear_sum_assignment(
            cost.detach().cpu().numpy())
        return (torch.as_tensor(rows, dtype=torch.long, device=anchors.device),
                torch.as_tensor(cols, dtype=torch.long, device=anchors.device))

    @staticmethod
    def _sigmoid_focal_loss(logits, targets):
        ce = F.binary_cross_entropy_with_logits(
            logits, targets, reduction='none')
        probs = logits.sigmoid()
        pt = torch.where(targets > 0.5, probs, 1.0 - probs)
        alpha_t = torch.where(targets > 0.5, 0.25, 0.75)
        return alpha_t * (1.0 - pt).pow(2.0) * ce

    def _loss_single(self, cls_scores, anchors, gt_bboxes, gt_labels):
        gt_anchors = self._boxes_to_anchors(gt_bboxes).to(anchors.device)
        gt_labels = gt_labels.to(device=anchors.device, dtype=torch.long)
        targets = cls_scores.new_zeros(
            cls_scores.shape[0], self.num_classes)
        rows, cols = self._match_batch(
            anchors, cls_scores, gt_anchors, gt_labels)
        if rows.numel():
            targets[rows, gt_labels[cols]] = 1.0
        num_gt = max(int(gt_anchors.shape[0]), 1)
        loss_cls = self._sigmoid_focal_loss(
            cls_scores, targets).sum() / num_gt
        if rows.numel():
            pred = self._normalize_anchor(anchors[rows])
            target = self._normalize_anchor(gt_anchors[cols])
            loss_bbox = F.l1_loss(pred, target, reduction='sum') / num_gt
        else:
            loss_bbox = anchors.sum() * 0.0
        return loss_cls, loss_bbox

    def loss(self, prediction, gt_bboxes_3d, gt_labels_3d):
        if not isinstance(gt_bboxes_3d, (list, tuple)):
            gt_bboxes_3d = [gt_bboxes_3d]
        if not isinstance(gt_labels_3d, (list, tuple)):
            gt_labels_3d = [gt_labels_3d]
        all_cls_scores = prediction['all_cls_scores']
        all_anchors = prediction['all_anchors']
        batch_size = all_cls_scores[0].shape[0]
        if len(gt_bboxes_3d) != batch_size:
            raise ValueError('GT batch size does not match prediction')

        losses = []
        for cls_scores, anchors in zip(all_cls_scores, all_anchors):
            per_image = [
                self._loss_single(cls_scores[i], anchors[i],
                                  gt_bboxes_3d[i], gt_labels_3d[i])
                for i in range(batch_size)
            ]
            losses.append((
                torch.stack([item[0] for item in per_image]).mean(),
                torch.stack([item[1] for item in per_image]).mean()))

        loss_dict = {
            'loss_cls': losses[-1][0],
            'loss_bbox': losses[-1][1],
        }
        for index, (loss_cls, loss_bbox) in enumerate(losses[:-1]):
            loss_dict['d{}.loss_cls'.format(index)] = loss_cls
            loss_dict['d{}.loss_bbox'.format(index)] = loss_bbox
        loss_dict['loss_kl'] = prediction['kl_loss'] * self.kl_weight
        return loss_dict

    def decode_anchors(self, anchors):
        dims = anchors[..., 3:6].exp()
        yaw = torch.atan2(anchors[..., 6], anchors[..., 7])
        boxes = torch.cat([
            anchors[..., :2], anchors[..., 2:3] - dims[..., 2:3] * 0.5,
            dims, yaw.unsqueeze(-1)], dim=-1)
        return LiDARInstance3DBoxes(boxes, box_dim=7)

    def get_bboxes(self, prediction, img_metas, rescale=False):
        del img_metas, rescale
        scores_all = torch.sigmoid(prediction['all_cls_scores'][-1])
        anchors_all = prediction['all_anchors'][-1]
        score_thr = self.test_cfg.get('score_thr', 0.05)
        max_num = self.test_cfg.get('max_num', 100)
        results = []
        for scores, anchors in zip(scores_all, anchors_all):
            confidence, labels = scores.max(dim=-1)
            keep = confidence >= score_thr
            confidence = confidence[keep]
            labels = labels[keep]
            anchors = anchors[keep]
            if confidence.numel() > max_num:
                confidence, indices = confidence.topk(max_num)
                labels = labels[indices]
                anchors = anchors[indices]
            results.append((self.decode_anchors(anchors), confidence, labels))
        return results
