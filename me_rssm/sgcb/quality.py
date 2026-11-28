import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from mmdet3d.models.dense_heads.iou3d_quality import aligned_bottom_iou3d


def _norm_groups(channels):
    return math.gcd(8, channels)


def _align_bev(tensor, spatial):
    if tensor.shape[-2:] != spatial:
        transposed = tensor.transpose(-1, -2)
        tensor = transposed if transposed.shape[-2:] == spatial else tensor
    if tensor.shape[-2:] != spatial:
        tensor = F.interpolate(
            tensor, size=spatial, mode='bilinear', align_corners=False)
    return tensor


class DenseQualityHead(nn.Module):
    """Class-conditioned residual quality readout with detached inputs."""

    def __init__(self,
                 in_channels,
                 num_classes,
                 num_anchors,
                 box_code_size,
                 ctx_channels,
                 radar_channels=1,
                 hidden_dims=128,
                 uncertainty_channels=0,
                 state_free=False,
                 delta_clamp=None,
                 class_mask=None):
        super().__init__()
        self.num_classes = int(num_classes)
        self.num_anchors = int(num_anchors)
        self.box_code_size = int(box_code_size)
        self.ctx_channels = int(ctx_channels)
        self.radar_channels = int(radar_channels)
        self.uncertainty_channels = int(uncertainty_channels)
        self.state_free = bool(state_free)
        self.delta_clamp = (None if delta_clamp is None
                            else float(delta_clamp))
        if self.delta_clamp is not None and self.delta_clamp <= 0:
            raise ValueError('SGCB-Q delta_clamp must be positive')
        if class_mask is not None:
            if len(class_mask) != self.num_classes:
                raise ValueError('quality class_mask must cover every class')
            if not any(bool(v) for v in class_mask):
                raise ValueError('quality class_mask must enable one class')
            # Channel layout is anchor-major: ch = anchor * num_classes + c.
            # persistent=False keeps checkpoints identical to a no-mask head.
            channel_mask = [1.0 if class_mask[ch % self.num_classes] else 0.0
                            for ch in range(self.num_anchors * self.num_classes)]
            self.register_buffer(
                'class_channel_mask',
                torch.tensor(channel_mask).reshape(1, -1, 1, 1),
                persistent=False)
        if self.uncertainty_channels not in (0, self.box_code_size + 1):
            raise ValueError('SGCB-Q uncertainty channels must be box_code_size+1')
        hidden_dims = int(hidden_dims)
        groups = _norm_groups(hidden_dims)
        context_in = (self.radar_channels if self.state_free
                      else self.ctx_channels + self.radar_channels)
        geometry_in = self.num_anchors * (
            self.box_code_size + self.num_classes + self.uncertainty_channels)
        self.context_proj = nn.Sequential(
            nn.Conv2d(context_in, hidden_dims, 1),
            nn.GroupNorm(groups, hidden_dims),
            nn.ReLU(inplace=True))
        self.trunk = nn.Sequential(
            nn.Conv2d(int(in_channels) + hidden_dims, hidden_dims, 3,
                      padding=1),
            nn.GroupNorm(groups, hidden_dims),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dims, hidden_dims, 3, padding=1),
            nn.GroupNorm(groups, hidden_dims),
            nn.ReLU(inplace=True))
        self.geometry_proj = nn.Sequential(
            nn.Conv2d(geometry_in, hidden_dims, 1),
            nn.GroupNorm(groups, hidden_dims),
            nn.ReLU(inplace=True))
        self.out = nn.Conv2d(
            hidden_dims * 2,
            self.num_anchors * self.num_classes,
            1)

    def init_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.normal_(module.weight, std=0.01)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.GroupNorm):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, x, cls_score, bbox_pred, ctx):
        if ctx is None:
            raise RuntimeError('SGCB-Q requires set_sgcb_ctx()')
        spatial = x.shape[-2:]
        radar_occ = _align_bev(ctx['radar_occ'].detach(), spatial)
        if radar_occ.shape[1] != self.radar_channels:
            raise ValueError('SGCB-Q radar channel count mismatch')
        if self.state_free:
            # SCQR-E base quality is deliberately blind to h/z.  The
            # separate state adapter owns the posterior-state contribution.
            context = self.context_proj(radar_occ)
        else:
            h = _align_bev(ctx['h'].detach(), spatial)
            z = _align_bev(ctx['z'].detach(), spatial)
            if h.shape[1] + z.shape[1] != self.ctx_channels:
                raise ValueError(
                    'SGCB-Q ctx_channels must equal h+z channels, got '
                    f'{self.ctx_channels} vs {h.shape[1] + z.shape[1]}')
            context = self.context_proj(torch.cat([h, z, radar_occ], dim=1))
        trunk = self.trunk(torch.cat([x.detach(), context], dim=1))
        geometry_parts = [
            bbox_pred.detach().clamp(-20.0, 20.0),
            cls_score.detach().clamp(-12.0, 12.0),
        ]
        if self.uncertainty_channels:
            aux = ctx.get('sgcb_aux')
            if aux is None:
                raise RuntimeError('SGCB-Q uncertainty input is missing')
            logvar = aux['logvar'].detach()
            gate = aux['gate'].detach()
            batch, height, width = x.shape[0], x.shape[2], x.shape[3]
            expected = batch * height * width * self.num_anchors
            if logvar.shape != (expected, self.box_code_size):
                raise ValueError('SGCB-Q logvar layout mismatch')
            if gate.shape != (expected, 1):
                raise ValueError('SGCB-Q gate layout mismatch')
            uncertainty = torch.cat([logvar, gate], dim=1)
            uncertainty = uncertainty.reshape(
                batch, height, width, self.num_anchors,
                self.uncertainty_channels).permute(0, 3, 4, 1, 2).reshape(
                batch, self.num_anchors * self.uncertainty_channels,
                height, width)
            geometry_parts.append(uncertainty)
        geometry = self.geometry_proj(torch.cat(geometry_parts, dim=1))
        delta = self.out(torch.cat([trunk, geometry], dim=1))
        if self.delta_clamp is not None:
            delta = self.delta_clamp * torch.tanh(delta / self.delta_clamp)
        channel_mask = getattr(self, 'class_channel_mask', None)
        if channel_mask is not None:
            # Architecture-level class gate: disabled classes keep the raw
            # classification score in BOTH training-time loss and deployment
            # (single source of truth; no train/deploy configuration mismatch,
            # cf. the 252.5 qoff/qonly ruling).
            delta = delta * channel_mask.to(dtype=delta.dtype)
        return delta


class StateQualityResidual(nn.Module):
    """Posterior-state-only quality residual for SCQR-E.

    The adapter accepts only ``ctx['h_cur']``/``ctx['z_cur']`` and never
    interpolates: a state map must already match the requested head grid or
    match after an exact H/W transpose.  All convolutions are bias-free and
    GroupNorm is non-affine, so zero states remain an exact identity even
    after the adapter weights have been trained.
    """

    def __init__(self, ctx_channels, num_classes, num_anchors,
                 hidden_dims=128, delta_clamp=None):
        super().__init__()
        self.ctx_channels = int(ctx_channels)
        self.num_classes = int(num_classes)
        self.num_anchors = int(num_anchors)
        self.delta_clamp = (None if delta_clamp is None
                            else float(delta_clamp))
        if self.delta_clamp is not None and self.delta_clamp <= 0:
            raise ValueError('SCQR-E delta_clamp must be positive')
        hidden_dims = int(hidden_dims)
        self.net = nn.Sequential(
            nn.Conv2d(self.ctx_channels, hidden_dims, 1, bias=False),
            nn.GroupNorm(_norm_groups(hidden_dims), hidden_dims, affine=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dims, self.num_anchors * self.num_classes, 1,
                      bias=False))
        self.init_weights()

    def init_weights(self):
        nn.init.normal_(self.net[0].weight, std=0.01)
        nn.init.zeros_(self.net[-1].weight)

    @property
    def out(self):
        return self.net[-1]

    @staticmethod
    def _align_state(tensor, spatial, name):
        if tensor.ndim != 4:
            raise ValueError(f'SCQR-E {name} must be a 4D state map')
        if tuple(tensor.shape[-2:]) == tuple(spatial):
            return tensor
        transposed = tensor.transpose(-1, -2)
        if tuple(transposed.shape[-2:]) == tuple(spatial):
            return transposed
        raise ValueError(
            f'SCQR-E {name} spatial shape {tuple(tensor.shape[-2:])} does '
            f'not exactly match {tuple(spatial)} or its transpose')

    def forward(self, ctx, spatial):
        if ctx is None:
            raise RuntimeError('SCQR-E state quality requires set_sgcb_ctx()')
        h = ctx.get('h_cur')
        z = ctx.get('z_cur')
        if h is None or z is None:
            raise ValueError(
                "SCQR-E state quality requires ctx['h_cur'] and ctx['z_cur']")
        h = self._align_state(h, spatial, 'h_cur')
        z = self._align_state(z, spatial, 'z_cur')
        if h.shape[0] != z.shape[0]:
            raise ValueError('SCQR-E h_cur/z_cur batch sizes must match')
        if h.shape[1] + z.shape[1] != self.ctx_channels:
            raise ValueError(
                'SCQR-E ctx_channels must equal h_cur+z_cur channels, got '
                f'{self.ctx_channels} vs {h.shape[1] + z.shape[1]}')
        delta = self.net(torch.cat([h, z], dim=1))
        if self.delta_clamp is not None:
            delta = self.delta_clamp * torch.tanh(delta / self.delta_clamp)
        return delta


def soft_quality_focal_loss(joint_logits, target, beta=2.0, weights=None,
                            class_weights=None):
    """Soft-target QFL on the joint classification-quality representation."""
    if joint_logits.shape != target.shape:
        raise ValueError('joint quality logits and targets must match')
    probability = joint_logits.sigmoid()
    bce = F.binary_cross_entropy_with_logits(
        joint_logits, target, reduction='none')
    modulation = (target - probability).abs().pow(float(beta))
    per_class = bce * modulation
    if class_weights is not None:
        if tuple(class_weights.shape) != (joint_logits.shape[-1],):
            raise ValueError('class weights must be a per-class vector')
        per_class = per_class * class_weights
    per_anchor = per_class.sum(dim=-1)
    if weights is None:
        return per_anchor.mean()
    weights = weights.to(device=joint_logits.device, dtype=joint_logits.dtype)
    if weights.shape != per_anchor.shape:
        raise ValueError('quality candidate weights must match logits rows')
    return (per_anchor * weights).sum() / weights.sum().clamp_min(
        torch.finfo(joint_logits.dtype).eps)


@torch.no_grad()
def metric_quality_targets(candidates, gt_bboxes, gt_labels, thresholds,
                           temperature, chunk_size=128,
                           target_mode='threshold_soft'):
    """Quality targets for every candidate and class.

    ``threshold_soft`` (legacy SGCB-Q prereg): sigmoid((IoU - tau) / T).
    ``real_iou`` (GFL-faithful, lit card 11): the raw rotated 3D IoU itself,
    shared by positives and negatives on one un-squashed scale, so a
    background candidate whose decoded box overlaps a GT keeps a real
    gradient ("NOT blindly zero", aligned_iou3d precedent).
    """
    num_classes = len(thresholds)
    target = candidates.new_zeros((len(candidates), num_classes))
    if not len(candidates) or not len(gt_bboxes):
        return target
    gt = gt_bboxes.tensor.to(candidates.device, dtype=candidates.dtype)
    labels = gt_labels.to(gt.device).reshape(-1)
    thresholds = thresholds.to(gt.device, dtype=candidates.dtype)
    for class_id in range(num_classes):
        class_gt = gt[(labels == class_id) & (labels >= 0), :7]
        if not len(class_gt):
            continue
        best_iou = candidates.new_zeros(len(candidates))
        for start in range(0, len(candidates), chunk_size):
            end = min(start + chunk_size, len(candidates))
            pred = candidates[start:end]
            pair_pred = pred[:, None, :].expand(
                -1, len(class_gt), -1).reshape(-1, 7)
            pair_gt = class_gt[None, :, :].expand(
                len(pred), -1, -1).reshape(-1, 7)
            iou = aligned_bottom_iou3d(pair_pred, pair_gt).reshape(
                len(pred), len(class_gt)).max(dim=1).values
            best_iou[start:end] = iou
        if target_mode == 'real_iou':
            target[:, class_id] = best_iou
        elif target_mode == 'threshold_soft':
            target[:, class_id] = torch.sigmoid(
                (best_iou - thresholds[class_id]) / float(temperature))
        else:
            raise ValueError(f'unknown quality target_mode {target_mode!r}')
    return target


@torch.no_grad()
def select_quality_candidates(labels, cls_scores, pool_per_class,
                              geometry_pool_size):
    """Deterministic union of positives, class hard cases and geometry pool."""
    num_anchors = labels.numel()
    num_classes = cls_scores.shape[1]
    selected = [((labels >= 0) & (labels < num_classes)).nonzero(
        as_tuple=False).reshape(-1)]
    per_class = min(int(pool_per_class), num_anchors)
    if per_class > 0:
        for class_id in range(num_classes):
            selected.append(cls_scores[:, class_id].topk(
                per_class, largest=True, sorted=False).indices)
    geometry_size = min(int(geometry_pool_size), num_anchors)
    if geometry_size > 0:
        if geometry_size == num_anchors:
            selected.append(torch.arange(
                num_anchors, device=labels.device))
        else:
            selected.append(torch.linspace(
                0, num_anchors - 1, geometry_size,
                device=labels.device).round().long().unique())
    return torch.cat(selected).unique()


@torch.no_grad()
def select_basq_candidates(labels, raw_logits, quality_delta, *,
                           nms_pre=1000,
                           boundary_lower_ratio=0.8,
                           boundary_upper_ratio=1.2,
                           tail_classes=(0, 3),
                           tail_per_class=64):
    """Select positives and candidates around the deployed top-K boundary."""
    if labels.ndim != 1 or raw_logits.ndim != 2:
        raise ValueError('BASQ candidate inputs have invalid shapes')
    if quality_delta.shape != raw_logits.shape:
        raise ValueError('BASQ quality delta and class logits must match')
    num_anchors = labels.numel()
    if raw_logits.shape[0] != num_anchors:
        raise ValueError('BASQ labels and class logits must align')
    if num_anchors == 0:
        empty = labels.new_empty((0,), dtype=torch.long)
        return empty, empty
    if nms_pre < 0 or boundary_lower_ratio < 0:
        raise ValueError('BASQ top-K settings must be non-negative')
    if boundary_upper_ratio < 1.0:
        raise ValueError('BASQ boundary upper ratio must be at least one')
    if tail_per_class < 0:
        raise ValueError('BASQ tail quota must be non-negative')

    num_classes = raw_logits.shape[1]
    joint = raw_logits.detach() + quality_delta.detach()
    max_score = joint.max(dim=1).values
    topk_size = min(int(nms_pre), num_anchors)
    outer_size = min(
        int(math.ceil(nms_pre * float(boundary_upper_ratio))), num_anchors)
    ordered = max_score.topk(
        outer_size, largest=True, sorted=True).indices
    parts = [
        ((labels >= 0) & (labels < num_classes)).nonzero(
            as_tuple=False).reshape(-1),
        ordered[:topk_size],
        ordered[topk_size:outer_size],
    ]
    tail_size = min(int(tail_per_class), num_anchors)
    if tail_size:
        for class_id in tail_classes:
            class_id = int(class_id)
            if not 0 <= class_id < num_classes:
                raise ValueError('BASQ tail class is out of range')
            parts.append(joint[:, class_id].topk(
                tail_size, largest=True, sorted=False).indices)
    selected = torch.cat(parts).unique(sorted=True)
    rank = labels.new_full((num_anchors,), num_anchors, dtype=torch.long)
    rank[ordered] = torch.arange(
        outer_size, device=labels.device, dtype=torch.long)
    return selected, rank[selected]


@torch.no_grad()
def select_scqr_candidates(labels, base_logits, label_weights, safe_band_mask, *,
                           nms_pre=1000,
                           boundary_lower_ratio=0.8,
                           boundary_upper_ratio=1.2,
                           per_class_quota=64):
    """Fixed SCQR-E mining from base scores, never from quality deltas.

    The union contains assigned positives, the score ring surrounding the
    deployment top-K cutoff, valid hard negatives for every fine class, and
    every safe-band anchor. Returned ranks follow the same descending
    base-score order used to define the ring.
    """
    if labels.ndim != 1 or base_logits.ndim != 2:
        raise ValueError('SCQR-E candidate inputs have invalid shapes')
    num_anchors = labels.numel()
    num_classes = base_logits.shape[1]
    if base_logits.shape[0] != num_anchors:
        raise ValueError('SCQR-E labels and base logits must align')
    if label_weights.shape != labels.shape:
        raise ValueError('SCQR-E label weights must match labels')
    if safe_band_mask.shape != labels.shape:
        raise ValueError('SCQR-E safe-band mask must match labels')
    if nms_pre < 0 or boundary_lower_ratio < 0:
        raise ValueError('SCQR-E top-K settings must be non-negative')
    if boundary_upper_ratio < 1.0:
        raise ValueError('SCQR-E boundary upper ratio must be at least one')
    if per_class_quota < 0:
        raise ValueError('SCQR-E per-class quota must be non-negative')
    if num_anchors == 0:
        empty = labels.new_empty((0,), dtype=torch.long)
        weights = label_weights.new_empty((0,))
        return empty, weights, empty

    base_logits = base_logits.detach()
    max_score = base_logits.max(dim=1).values
    outer_size = min(
        int(math.ceil(nms_pre * float(boundary_upper_ratio))), num_anchors)
    ordered = max_score.topk(
        outer_size, largest=True, sorted=True).indices
    topk_size = min(int(nms_pre), num_anchors)
    lower_rank = min(
        int(nms_pre * float(boundary_lower_ratio)), outer_size)
    parts = [
        ((labels >= 0) & (labels < num_classes)).nonzero(
            as_tuple=False).reshape(-1),
        ordered[:topk_size],
        ordered[lower_rank:outer_size],
    ]
    negative_indices = ((labels == num_classes)
                        & (label_weights.detach() > 0)).nonzero(
                            as_tuple=False).reshape(-1)
    quota = min(int(per_class_quota), negative_indices.numel())
    if quota:
        for class_id in range(num_classes):
            class_scores = base_logits[negative_indices, class_id]
            hard = class_scores.topk(
                quota, largest=True, sorted=False).indices
            parts.append(negative_indices[hard])
    parts.append(safe_band_mask.reshape(-1).nonzero(
        as_tuple=False).reshape(-1))
    selected = torch.cat(parts).unique(sorted=True)
    candidate_weights = torch.where(
        safe_band_mask[selected],
        label_weights.new_full((selected.numel(),), 0.1),
        label_weights.new_ones((selected.numel(),)))
    rank = labels.new_full((num_anchors,), num_anchors, dtype=torch.long)
    rank[ordered] = torch.arange(
        outer_size, device=labels.device, dtype=torch.long)
    return selected, candidate_weights, rank[selected]


def boundary_ranking_loss(joint_logits, raw_logits, labels, label_weights,
                          selected, num_classes, negatives_per_class=64,
                          margin=1.0):
    """Macro class-wise ranking of positives above hard confusable negatives."""
    if joint_logits.shape != raw_logits.shape:
        raise ValueError('BASQ ranking logits must match raw logits')
    if negatives_per_class <= 0:
        raise ValueError('BASQ ranking quota must be positive')
    valid = label_weights > 0
    losses = []
    for class_id in range(int(num_classes)):
        positives = selected[
            valid[selected] & (labels[selected] == class_id)]
        negatives = selected[
            valid[selected] & (labels[selected] != class_id)]
        if not positives.numel() or not negatives.numel():
            continue
        quota = min(int(negatives_per_class), negatives.numel())
        hard = raw_logits.detach()[negatives, class_id].topk(
            quota, largest=True, sorted=False).indices
        negatives = negatives[hard]
        pos_logits = joint_logits[positives, class_id]
        pos_logits = pos_logits[torch.argsort(
            pos_logits.detach(), descending=True)]
        neg_logits = joint_logits[negatives, class_id]
        pair_loss = F.softplus(
            float(margin) - (pos_logits[:, None] - neg_logits[None, :]))
        precision_weight = 1.0 / torch.arange(
            1, pos_logits.numel() + 1, device=pos_logits.device,
            dtype=pos_logits.dtype)
        losses.append((pair_loss.mean(dim=1) * precision_weight).sum()
                      / precision_weight.sum())
    if not losses:
        return joint_logits.sum() * 0.0
    return torch.stack(losses).mean()


def topk_membership_loss(joint_logits, labels, label_weights, selected,
                         selected_rank, nms_pre, boundary_lower_rank,
                         boundary_upper_rank, ring_only=True):
    """Train the joint maximum score to respect the deployed top-K cutoff."""
    num_classes = joint_logits.shape[1]
    mask = (label_weights[selected] > 0) & (
        labels[selected] == num_classes)
    if ring_only:
        mask &= (selected_rank >= int(boundary_lower_rank)) & (
            selected_rank < int(boundary_upper_rank))
    candidates = selected[mask]
    if not candidates.numel():
        return joint_logits.sum() * 0.0
    target = (selected_rank[mask] < int(nms_pre)).to(joint_logits.dtype)
    logits = joint_logits[candidates].max(dim=1).values
    return F.binary_cross_entropy_with_logits(logits, target)


def semantic_hierarchy_focal_loss(hier_logits, labels, label_weights,
                                  selected, class_to_group, alpha=0.25,
                                  gamma=2.0):
    """Train coarse semantic groups without exposing them at inference."""
    if hier_logits.ndim != 2 or class_to_group.ndim != 1:
        raise ValueError('BASQ hierarchy logits or class mapping mismatch')
    if (class_to_group.numel() == 0
            or bool((class_to_group < 0).any())
            or bool((class_to_group >= hier_logits.shape[1]).any())):
        raise ValueError('BASQ hierarchy class mapping is out of range')
    candidates = selected[label_weights[selected] > 0]
    if not candidates.numel():
        return hier_logits.sum() * 0.0
    target = torch.zeros_like(hier_logits[candidates])
    fine_labels = labels[candidates]
    positives = (fine_labels >= 0) & (fine_labels < class_to_group.numel())
    if positives.any():
        groups = class_to_group[fine_labels[positives]]
        target[positives, groups] = 1.0
    probability = hier_logits[candidates].sigmoid()
    probability_t = target * probability + (1.0 - target) * (1.0 - probability)
    alpha_t = target * float(alpha) + (1.0 - target) * (1.0 - float(alpha))
    bce = F.binary_cross_entropy_with_logits(
        hier_logits[candidates], target, reduction='none')
    return (alpha_t * (1.0 - probability_t).pow(float(gamma)) * bce).mean()
