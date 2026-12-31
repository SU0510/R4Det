import inspect
import Pyro4
import uuid
import traceback
from collections import OrderedDict
from contextlib import contextmanager
from mmdet.models import HEADS
import warnings
import torch.distributed as dist
import torch, copy, time, os, mmcv
import torch.nn as nn
from torch import device
from torch.nn import functional as F
import numpy as np
from shapely.geometry import Polygon, box, Point
from torchvision.utils import save_image
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from mmcv.runner.dist_utils import master_only
from mmdet.models import DETECTORS
from mmdet.models.backbones.resnet import BasicBlock
from mmdet3d.models import builder
from mmdet3d.models.builder import FUSION_LAYERS, NECKS
from mmdet3d.models.detectors.mvx_faster_rcnn import MVXFasterRCNN
from mmdet3d.core import (bbox3d2result, show_multi_modality_result,
                          bev_centers_to_heatmap, LiDARInstance3DBoxes)
from ...datasets.structures.bbox import HorizontalBoxes, bbox2roi
from ...utils.visualization import draw_bev_pts_bboxes, draw_paper_bboxes
from ...utils.visualization import custom_draw_lidar_bbox3d_on_img
from mmdet.models import build_head
from mmdet3d.models.roi_heads.standard_roi_head import StandardRoIHead
from mmdet3d.models.dense_heads import Anchor3DHead
from mmdet3d.models.dense_heads.centerpoint_head import CenterHeadkitti
from me_rssm.future_write import build_consecutive_future_write_edges
from mmcv.ops import box_iou_rotated
from mmcv.runner import force_fp32


def _rssm_forward_kwargs(points, is_valid_mask, fusion):
    """Build optional RSSM arguments without hiding sample validity.

    Both folded-history and current-frame forwards operate on the same
    per-sample validity contract.  In particular, the current frame can be
    invalid when its most recent history frame is unusable even though the
    current observation itself is present.
    """
    kwargs = {}
    if getattr(fusion, 'accepts_obs_valid', False):
        kwargs['obs_points'] = points
    if (is_valid_mask is not None
            and getattr(fusion, 'accepts_sample_valid', False)):
        kwargs['sample_valid'] = is_valid_mask
    return kwargs


def _masked_sample_mean(values, valid_mask):
    """Average per-sample values over valid samples only."""
    if values.ndim != 1 or values.shape[0] != valid_mask.numel():
        raise ValueError(
            'values must have one entry per validity flag: '
            f'{tuple(values.shape)} vs {tuple(valid_mask.shape)}')
    valid_mask = valid_mask.to(device=values.device, dtype=torch.bool)
    if not valid_mask.any():
        raise ValueError('at least one sample must be valid')
    return values[valid_mask].mean()


def _masked_sample_mse(prediction, target, valid_mask):
    """MSE per sample, reduced only over currently valid observations."""
    if prediction.shape != target.shape:
        raise ValueError(
            'prediction/target shape mismatch: '
            f'{tuple(prediction.shape)} vs {tuple(target.shape)}')
    per_sample = (prediction - target).square().flatten(1).mean(dim=1)
    return _masked_sample_mean(per_sample, valid_mask)


def _average_rssm_stats(stats_list):
    """Average per-frame RSSM diagnostics with equal frame weights.

    The detector averages RSSM losses over every folded frame.  Logging only
    the current frame's ``stat_*`` values makes diagnostics disagree with the
    actual optimized objective, especially once history losses are enabled.
    All present stats must have the same keys and scalar values so a future
    fusion layer cannot silently mix incompatible diagnostics.
    """
    stats_list = [stats for stats in stats_list if stats is not None]
    if not stats_list:
        return None
    expected_keys = set(stats_list[0])
    for stats in stats_list[1:]:
        if set(stats) != expected_keys:
            raise ValueError(
                'RSSM stats keys differ across folded frames: '
                f'{sorted(expected_keys)} vs {sorted(stats)}')
    for stats in stats_list:
        for key, value in stats.items():
            if torch.is_tensor(value) and value.numel() != 1:
                raise ValueError(
                    f'RSSM statistic {key} must be scalar, got '
                    f'{tuple(value.shape)}')
    return {
        key: sum(stats[key] for stats in stats_list) / len(stats_list)
        for key in expected_keys
    }


def _make_rssm_history_loss(uses_latent_loss, latent_loss, recon_loss,
                            kl_loss):
    """Select the history supervision term matching the fusion contract.

    Latent-primary modules already fold every objective into ``latent_loss``;
    using their reconstruction output instead silently optimises the wrong
    quantity.  Legacy modules keep separate reconstruction and KL terms.
    """
    if uses_latent_loss:
        if latent_loss is None:
            return None
        return latent_loss, None
    if recon_loss is None:
        return None
    return recon_loss, kl_loss


def _downsample_binary_mask(mask, size):
    """Downsample a hard mask without shifting or inventing support.

    Bilinear interpolation with ``align_corners=True`` samples the
    full-resolution field at shifted coordinates when 480x640 is reduced to
    60x80.  Area interpolation preserves each source cell's coverage and
    remains a valid soft target for BCE/Dice.
    """
    if mask.dim() != 4:
        raise ValueError(
            f'mask must have shape [B, 1, H, W], got {tuple(mask.shape)}')
    return F.interpolate(mask, size=size, mode='area')


def _binarize_mask_logits(mask_logits):
    """Convert mask logits to a binary mask.

    The ROI mask head returns logits, regardless of whether one batch happens
    to contain a value above 1.0.  Testing the maximum as a probability/logit
    heuristic silently misclassifies logits in [-1, 1].
    """
    return mask_logits.sigmoid() > 0.5


def _depth_focus_weight(precise_depth, max_depth):
    """Map predicted depth to a bounded [0, 1] foreground focus weight."""
    if max_depth <= 0:
        raise ValueError(f'max_depth must be positive, got {max_depth}')
    return (precise_depth / max_depth).clamp(0.0, 1.0)


def _per_sample_minmax_or_identity(values):
    """Min-max normalise each sample, preserving constant samples.

    A constant range has zero denominator.  Returning the original constant
    is deterministic and keeps downstream features finite without inventing
    a gradient direction.
    """
    minimum = values.flatten(1).min(dim=1).values.view(-1, 1, 1, 1)
    maximum = values.flatten(1).max(dim=1).values.view(-1, 1, 1, 1)
    span = maximum - minimum
    eps = torch.finfo(values.dtype).eps
    normalized = (values - minimum) / span.clamp_min(eps)
    return torch.where(span > eps, normalized, values)


def _img_roi_bbox_results(results, with_mask):
    """Extract 2D bbox results for mask-enabled and bbox-only RoI heads.

    ``StandardRoIHead.simple_test`` returns ``(bbox, mask)`` pairs only when
    the mask branch exists. Bbox-only heads return the bbox result list
    directly, so callers must not unconditionally transpose it as pairs.
    """
    if with_mask:
        return [item[0] for item in results]
    return list(results)


def _camera_to_augmented_lidar_matrix(lidar2cam,
                                      lidar_aug_matrix=None):
    """Return the homogeneous camera-to-augmented-LiDAR transform.

    ``lidar2cam`` maps original LiDAR coordinates to camera coordinates,
    while ``lidar_aug_matrix`` maps original LiDAR coordinates to the
    augmented LiDAR frame consumed by the BEV network.  Projecting camera
    points therefore requires both transforms, not only ``inv(lidar2cam)``.
    """
    if lidar2cam.shape != (4, 4):
        raise ValueError(
            f'lidar2cam must have shape (4, 4), got {tuple(lidar2cam.shape)}')
    if lidar_aug_matrix is None:
        lidar_aug_matrix = torch.eye(
            4, device=lidar2cam.device, dtype=lidar2cam.dtype)
    if lidar_aug_matrix.shape != (4, 4):
        raise ValueError(
            'lidar_aug_matrix must have shape (4, 4), got '
            f'{tuple(lidar_aug_matrix.shape)}')
    lidar_aug_matrix = lidar_aug_matrix.to(
        device=lidar2cam.device, dtype=lidar2cam.dtype)
    return lidar_aug_matrix @ torch.linalg.inv(lidar2cam)


def _pixel_to_depth_indices(points_x, points_y, image_hw, depth_hw):
    """Map source-image pixels to depth/feature cells by pixel centre.

    ``torch.nn.functional.interpolate(..., align_corners=False)`` treats a
    pixel centre at integer coordinate ``i`` as covering ``[i, i + 1)``.
    Scaling the raw left edge ``i`` (without the half-pixel term) can select
    the neighbouring depth cell when the image/depth ratio is not integral.
    """
    image_h, image_w = image_hw
    depth_h, depth_w = depth_hw
    scale_x = float(depth_w) / float(image_w)
    scale_y = float(depth_h) / float(image_h)
    pixels_x = torch.floor(
        (points_x.to(dtype=torch.float32) + 0.5) * scale_x).long()
    pixels_y = torch.floor(
        (points_y.to(dtype=torch.float32) + 0.5) * scale_y).long()
    return (pixels_x.clamp(0, depth_w - 1),
            pixels_y.clamp(0, depth_h - 1))


def _camera_rays_from_pixels(points_x, points_y, augmented_intrinsics):
    """Invert augmented intrinsics without assuming a diagonal matrix.

    Image rotation is represented by the augmented intrinsics.  Reading only
    ``fx``/``fy`` from the diagonal ignores possible post-rotation and skew.
    """
    if augmented_intrinsics.shape[0] < 3 or augmented_intrinsics.shape[1] < 3:
        raise ValueError(
            'augmented_intrinsics must be at least 3x3, got '
            f'{tuple(augmented_intrinsics.shape)}')
    dtype = augmented_intrinsics.dtype
    device = augmented_intrinsics.device
    points_x = points_x.to(device=device, dtype=dtype)
    points_y = points_y.to(device=device, dtype=dtype)
    # Explicit 3x3 inverse: torch.linalg.solve dispatches to cuBLAS
    # cublasSgetrsBatched on CUDA and has failed intermittently with
    # CUBLAS_STATUS_INTERNAL_ERROR on the large per-ROI pixel RHS.  This
    # cofactor form is mathematically identical and avoids cuBLAS.
    a = augmented_intrinsics[0, 0]
    b = augmented_intrinsics[0, 1]
    c = augmented_intrinsics[0, 2]
    d = augmented_intrinsics[1, 0]
    e = augmented_intrinsics[1, 1]
    f = augmented_intrinsics[1, 2]
    g = augmented_intrinsics[2, 0]
    h = augmented_intrinsics[2, 1]
    i = augmented_intrinsics[2, 2]
    det = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g)
    det_ok = torch.isfinite(det) & (det.abs() > 1e-12)
    safe_det = torch.where(det_ok, det, torch.ones_like(det))
    inv_det = torch.where(det_ok, 1.0 / safe_det, torch.zeros_like(det))
    ray_x = ((e * i - f * h) * points_x
             + (c * h - b * i) * points_y
             + (b * f - c * e)) * inv_det
    ray_y = ((f * g - d * i) * points_x
             + (a * i - c * g) * points_y
             + (c * d - a * f)) * inv_det
    return ray_x, ray_y


def _validate_optional_meta_keys(batch_img_metas, keys):
    """Reject partially-present optional metadata in a batch.

    Several preprocessing branches stack the values for every sample after
    checking only the first element.  A mixed batch would either raise a
    confusing KeyError halfway through or silently misalign tensors.
    """
    for key in keys:
        present = [key in meta for meta in batch_img_metas]
        if any(present) and not all(present):
            raise KeyError(
                f"Optional meta key {key!r} must be present for every "
                'sample in the batch or for none')


@contextmanager
def _batch_norm_eval_if_mixed(module, valid_mask):
    """Keep invalid zero frames out of BatchNorm statistics.

    A mixed-validity batch still runs the invalid samples through the network
    as zero placeholders.  BatchNorm in train mode would include those zeros
    in both batch and running statistics.  Temporarily using eval mode for
    BatchNorm only preserves dropout and all other training behaviour.  The
    original per-module training flags are restored on exit.
    """
    if valid_mask is None:
        yield
        return

    valid_mask = valid_mask.bool()
    if valid_mask.all() or not valid_mask.any():
        yield
        return

    bn_states = []
    for submodule in module.modules():
        if isinstance(submodule, nn.modules.batchnorm._BatchNorm):
            bn_states.append((submodule, submodule.training))
            submodule.training = False
    try:
        yield
    finally:
        for submodule, was_training in bn_states:
            submodule.training = was_training


def _calculate_bev_iou(gt_boxes, pred_boxes):
    if gt_boxes.shape[0] == 0 or pred_boxes.shape[0] == 0:
        return torch.tensor([], device=gt_boxes.device)
    gt_bev = gt_boxes[:, [0, 1, 3, 4, 6]]
    pred_bev = pred_boxes[:, [0, 1, 3, 4, 6]]

    iou_matrix = box_iou_rotated(gt_bev, pred_bev)
    return iou_matrix


class IGDRModule(nn.Module):
    def __init__(self, bev_channels, instance_channels, residual_scale=0.25,
                 attention_temperature=0.01):
        super(IGDRModule, self).__init__()
        if residual_scale < 0.0:
            raise ValueError('IGDR residual_scale must be >= 0')
        if attention_temperature <= 0.0:
            raise ValueError('IGDR attention_temperature must be > 0')
        self.bev_channels = bev_channels
        self.instance_channels = instance_channels
        self.residual_scale = float(residual_scale)
        self.attention_temperature = float(attention_temperature)
        if bev_channels != instance_channels:
            self.project_layer = nn.Sequential(
                nn.Conv2d(instance_channels, instance_channels, kernel_size=1, padding=0, bias=False),
                nn.BatchNorm2d(instance_channels),
                nn.ReLU(inplace=True)
            )
        else:
            self.project_layer = nn.Identity()
        self.conv_gamma = nn.Conv2d(self.instance_channels, self.bev_channels, 1)
        self.conv_beta = nn.Conv2d(self.instance_channels, self.bev_channels, 1)

        # Bounded residual parameterization around the radar-camera BEV:
        # the old identity bias (gamma=1, beta=0, weight=0) made delta
        # exactly zero, so gate_conv received no gradient at all and only
        # woke up weakly after gamma/beta drifted.  Use tiny random weights
        # so delta is nonzero from step 0 while staying near identity.
        nn.init.normal_(self.conv_gamma.weight, std=1e-3)
        nn.init.zeros_(self.conv_gamma.bias)
        nn.init.normal_(self.conv_beta.weight, std=1e-3)
        nn.init.zeros_(self.conv_beta.bias)
        # Keep Kaiming-scale gate weights so the normalized gate input can
        # actually produce spatially varying gate logits (a tiny 0.01 std
        # made gate_conv nearly constant 0.5 and effectively frozen).
        self.gate_conv = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False)
        self._last_stats = {}

    def forward(self, RC_BEV, E_features, S_BEV, instance_masks=None):
        B, C_bev, W, H = RC_BEV.shape
        N_total, C_inst, _, _ = E_features.shape
        # Pool each RoI feature with its 2D mask instead of averaging the
        # entire square RoI (which mixes object with background).  Masks are
        # detached weights: mask supervision stays with the 2D mask head.
        if instance_masks is not None:
            _m = instance_masks.detach().float()
            if _m.ndim == 4 and _m.shape[1] == 1:
                _m = _m[:, 0]
            if (_m.ndim == 3 and _m.shape[0] == N_total):
                if _m.shape[-2:] != E_features.shape[-2:]:
                    _m = F.interpolate(
                        _m.unsqueeze(1), size=E_features.shape[-2:],
                        mode='bilinear', align_corners=False).squeeze(1)
                _w = torch.sigmoid(_m).clamp_min(0.0)
                _w = _w / _w.sum(dim=(-2, -1), keepdim=True).clamp_min(1e-6)
                E_pooled = (E_features * _w.unsqueeze(1)).sum(dim=(-2, -1))
            else:
                E_pooled = E_features.mean(dim=[-1, -2])
        else:
            E_pooled = E_features.mean(dim=[-1, -2])
        E_proj = self.project_layer(
            E_pooled.unsqueeze(-1).unsqueeze(-1)).squeeze(-1).squeeze(-1)
        S_BEV_permuted = S_BEV.permute(0, 1, 3, 2).contiguous()
        S_pos = S_BEV_permuted.clamp_min(0.0)
        support = S_pos > 0
        # Masked softmax: background instances (S == 0) must not enter the
        # mixture at supported cells, and unsupported cells must produce an
        # exact zero evidence field rather than an average over all RoIs.
        scores = S_pos / self.attention_temperature
        masked_scores = torch.where(
            support, scores, torch.full_like(scores, -1e4))
        max_scores = masked_scores.amax(dim=1, keepdim=True)
        weights = torch.exp(masked_scores - max_scores) * support.to(
            scores.dtype)
        denom = weights.sum(dim=1, keepdim=True)
        A_prob = weights / denom.clamp_min(1e-8)
        A_flat = A_prob.view(B, N_total, -1).permute(0, 2, 1)
        E_proj_batch = E_proj.unsqueeze(0).expand(B, -1, -1)
        E_BEV_flat = torch.bmm(A_flat, E_proj_batch)
        E_BEV = E_BEV_flat.permute(0, 2, 1).view(B, C_inst, W, H)
        # Per-cell normalization avoids the sparse-support scale explosion of
        # a global RMS and keeps conv_gamma/conv_beta inputs in a stable
        # range.  The update is computed relative to the local RC_BEV norm,
        # so every supported cell has the same bounded relative scale.
        e_rms = (
            E_BEV.pow(2).mean(dim=1, keepdim=True) + 1e-4).sqrt()
        E_norm = E_BEV / e_rms
        gamma_delta = self.residual_scale * torch.tanh(self.conv_gamma(E_norm))
        beta_delta = self.residual_scale * torch.tanh(self.conv_beta(E_norm))
        rc_rms = (
            RC_BEV.pow(2).mean(dim=1, keepdim=True) + 1e-4).sqrt()
        delta = gamma_delta * RC_BEV + beta_delta * rc_rms

        S_sum = S_pos.sum(dim=1, keepdim=True)               # (B, 1, W, H)
        support_cell = S_sum > 0
        # Normalize support confidence so gate_conv sees a stable 0..1 range.
        S_norm = S_sum / (S_sum.amax(dim=(2, 3), keepdim=True) + 1e-4)
        gate = torch.sigmoid(self.gate_conv(S_norm))
        G_bg = support_cell.to(RC_BEV.dtype) * gate
        update = G_bg * delta
        F_Final = RC_BEV + update
        with torch.no_grad():
            supported = support_cell.expand_as(gate)
            gate_vals = gate[supported]
            gate_mean = (gate_vals.mean() if gate_vals.numel() > 0
                         else gate.new_tensor(0.0))
            gate_std = (gate_vals.std(unbiased=False)
                        if gate_vals.numel() > 0
                        else gate.new_tensor(0.0))
            gate_sat = (
                ((gate_vals > 0.99) | (gate_vals < 0.01)).float().mean()
                if gate_vals.numel() > 0 else gate.new_tensor(0.0))
            support_values = S_sum[supported]
            support_conf = (support_values.mean()
                            if support_values.numel() > 0
                            else S_sum.new_tensor(0.0))
            rc_norm = RC_BEV.detach().float().norm().clamp_min(1e-6)
            self._last_stats = {
                'support_ratio': float(support_cell.float().mean()),
                'support_confidence_mean': float(support_conf),
                'gate_mean_supported': float(gate_mean),
                'gate_std_supported': float(gate_std),
                'gate_saturated_ratio': float(gate_sat),
                'delta_rel_norm': float(
                    delta.detach().float().norm() / rc_norm),
                'applied_delta_rel_norm': float(
                    update.detach().float().norm() / rc_norm),
                'gamma_delta_abs_mean': float(
                    gamma_delta.detach().float().abs().mean()),
                'beta_delta_abs_mean': float(
                    beta_delta.detach().float().abs().mean()),
            }
        return F_Final

@HEADS.register_module()
class DynamicAnchor3DHead(Anchor3DHead):
    def __init__(self,
                 instance_channels,
                 *args, **kwargs):
        super(DynamicAnchor3DHead, self).__init__(*args, **kwargs)
        self.instance_channels = instance_channels
        self.bev_channels = self.in_channels
        self.cls_gamma_gen = nn.Conv2d(self.instance_channels, self.bev_channels, 1)
        self.cls_beta_gen = nn.Conv2d(self.instance_channels, self.bev_channels, 1)
        self.reg_gamma_gen = nn.Conv2d(self.instance_channels, self.bev_channels, 1)
        self.reg_beta_gen = nn.Conv2d(self.instance_channels, self.bev_channels, 1)

    def init_weights(self):

        nn.init.constant_(self.cls_gamma_gen.weight, 0)
        nn.init.constant_(self.cls_gamma_gen.bias, 0)
        nn.init.constant_(self.cls_beta_gen.weight, 0)
        nn.init.constant_(self.cls_beta_gen.bias, 0)
        nn.init.constant_(self.reg_gamma_gen.weight, 0)
        nn.init.constant_(self.reg_gamma_gen.bias, 0)
        nn.init.constant_(self.reg_beta_gen.weight, 0)
        nn.init.constant_(self.reg_beta_gen.bias, 0)
    def forward(self, feats, E_BEV=None):
        x = feats[0]  # (B, C_bev, W, H)
        if E_BEV is not None:
            gamma_cls = self.cls_gamma_gen(E_BEV)
            beta_cls = self.cls_beta_gen(E_BEV)
            feat_for_cls = x * (1.0 + gamma_cls) + beta_cls  # FiLM
            gamma_reg = self.reg_gamma_gen(E_BEV)
            beta_reg = self.reg_beta_gen(E_BEV)
            feat_for_reg = x * (1.0 + gamma_reg) + beta_reg  # FiLM
        else:
            feat_for_cls = x
            feat_for_reg = x
            gamma_cls = None
        cls_score = self.conv_cls(feat_for_cls)
        bbox_pred = self.conv_reg(feat_for_reg)
        dir_cls_pred = None
        if self.use_direction_classifier:
            dir_cls_pred = self.conv_dir_cls(feat_for_reg)
        cls_score_list = [cls_score]
        bbox_pred_list = [bbox_pred]
        dir_cls_pred_list = [dir_cls_pred]
        if self.training:
            if E_BEV is not None and gamma_cls is not None:
                return cls_score_list, bbox_pred_list, dir_cls_pred_list, (gamma_cls, E_BEV)
            else:
                return cls_score_list, bbox_pred_list, dir_cls_pred_list
        else:
            return cls_score_list, bbox_pred_list, dir_cls_pred_list

class DummySamplingResult:
    def __init__(self, num_rois): self.pos_bboxes = torch.zeros((num_rois, 4))


@DETECTORS.register_module()
class R4Det(MVXFasterRCNN):
    """Multi-modality BEVFusion using Faster R-CNN."""
    def __init__(self,
                 mask_save_dir=None,
                 bev_h_=160,
                 bev_w_=160,
                 img_channels=256,
                 rad_channels=384,
                 num_classes=3,
                 num_in_height=8,
                 use_depth_supervision=True,
                 use_props_supervision=True,
                 use_box3d_supervision=True,
                 use_msk2d_supervision=True,
                 use_igdr=True,
                 igdr_residual_scale=0.25,
                 igdr_attention_temperature=0.01,
                 use_backward_projection=False,
                 use_sa_radarnet=False,
                 use_grid_mask=False,
                 pts_background_drop=None,
                 freeze_images=True,
                 freeze_depths=False,
                 freeze_radars=False,
                 freeze_roi_bbox=False,
                 freeze_rssm=False,
                 disable_2d_after_init=False,
                 camera_stream='LSS',
                 point_cloud_range=None,
                 grid_config=None,
                 img_norm_cfg=None,
                 # ablation settings
                 backward_ablation=None,
                 focusradardepth_ablation=None,
                 painting_ablation=None,
                 # model config
                 depth_net=None,
                 rangeview_foreground=None,
                 img_view_transformer=None,
                 RCFusion=None,
                 debug_internal_tensors=True,
                 proposal_layer=None,
                 backward_projection=None,
                 meta_info=None,
                 img_rpn_head=None,
                 img_roi_head=None,
                 train_cfg=None,
                 test_cfg=None,
                 instance_feature_fusion_layer=None,
                 temporal_fusion=None,
                 ped_center_head=None,
                 seq_len=2,
                 rssm_bptt_steps=1,
                 dense_head_only=False,
                 ped_stage1=False,
                 ped_stage2_dim=False,
                 ped_stage2_delta=False,
                 ped_highres_stage=False,
                 highres_ped_branch=None,
                 **kwargs):
        super(R4Det, self).__init__(train_cfg=train_cfg, test_cfg=test_cfg, **kwargs)
        HEADS.module_dict['StandardRoIHead'] = StandardRoIHead
        self.mask_save_dir = mask_save_dir
        if self.mask_save_dir:
            mmcv.mkdir_or_exist(self.mask_save_dir)
        self.train_cfg = train_cfg
        self.test_cfg = test_cfg
        if img_rpn_head is not None:
            rpn_train_cfg = train_cfg.img_rpn if train_cfg is not None else None
            img_rpn_head_ = img_rpn_head.copy()
            img_rpn_head_.update(train_cfg=rpn_train_cfg, test_cfg=test_cfg.img_rpn)
            self.img_rpn_head = build_head(img_rpn_head_)
        if img_roi_head is not None:
            # update train and test cfg here for now
            # TODO: refactor assigner & sampler
            rcnn_train_cfg = train_cfg.img_rcnn if train_cfg is not None else None
            img_roi_head.update(train_cfg=rcnn_train_cfg)
            img_roi_head.update(test_cfg=test_cfg.img_rcnn)
            self.img_roi_head = build_head(img_roi_head)
        else:
            self.img_roi_head = None

        self.roi_head = self.img_roi_head
        self.rpn_head = self.img_rpn_head if hasattr(self, 'img_rpn_head') else None
        # Optional: freeze the 2D ROI bbox head (2026-11-10). The 50-iter
        # grad-presence audit (docs/evidence/grad_presence_audit_20261110.json)
        # showed img_roi_head.bbox_head's params never receive gradients in
        # the temporal training regime (the bbox training block never runs;
        # mask_head IS alive and must stay trainable). Registering them as
        # trainable while they are dead trips find_unused_parameters=False;
        # freezing them is a zero-semantics change (no forward-value change,
        # AdamW never touched them) and unlocks the DDP speedup. Default
        # False keeps every frozen prereg's behaviour untouched.
        # Application happens next to freeze_img_model() below (after the
        # freeze_* attributes are assigned).
        if self.pts_voxel_encoder:
            # self.pts_dim = self.pts_voxel_encoder.in_channels
            self.pts_dim = kwargs['pts_voxel_encoder']['in_channels']
        else:
            self.pts_dim = None
            warnings.warn("pts_voxel_encoder is None, pts_dim cannot be determined.")
        self.visualize_on_test = True
        self.bev_h_ = bev_h_
        self.bev_w_ = bev_w_
        self.img_channels = img_channels
        self.rad_channels = rad_channels
        self.num_classes = num_classes
        self.num_in_height = num_in_height
        self.freeze_images = freeze_images
        self.freeze_depths = freeze_depths
        self.freeze_radars = freeze_radars
        self.freeze_roi_bbox = freeze_roi_bbox
        self.freeze_rssm = bool(freeze_rssm)
        self.disable_2d_after_init = bool(disable_2d_after_init)
        self.lift_method = camera_stream
        if self.lift_method != 'LSS':
            raise NotImplementedError(
                "R4Det currently supports only camera_stream='LSS'; "
                f"got {self.lift_method!r}")
        self.point_cloud_range = point_cloud_range
        self.grid_config = grid_config
        self.img_norm_cfg = img_norm_cfg
        self.use_grid_mask = use_grid_mask
        # A1 BG-Drop (aug prereg R2 2026-12-14): zero BEV background cells
        # outside dilated GT boxes during training only. Not an nn.Module on
        # purpose: holds no learnable/stateful parameters, and must not
        # appear in checkpoints or EMA.
        from mmdet3d.models.utils.bg_drop import BackgroundDrop
        if pts_background_drop is not None and pts_background_drop.get('enabled', True):
            self.bg_drop = BackgroundDrop(
                prob=pts_background_drop.get('prob', 0.5),
                margin=pts_background_drop.get('margin', 1.0),
                num_classes=pts_background_drop.get('num_classes', 4),
                seed=pts_background_drop.get('seed', 0))
        else:
            self.bg_drop = None
        self.use_depth_supervision = use_depth_supervision
        self.use_props_supervision = use_props_supervision
        self.use_box3d_supervision = use_box3d_supervision
        self.use_msk2d_supervision = use_msk2d_supervision
        self.use_igdr = bool(use_igdr)
        if igdr_residual_scale < 0.0:
            raise ValueError('igdr_residual_scale must be >= 0')
        self.igdr_residual_scale = float(igdr_residual_scale)
        if igdr_attention_temperature <= 0.0:
            raise ValueError('igdr_attention_temperature must be > 0')
        self.igdr_attention_temperature = float(
            igdr_attention_temperature)
        self.use_backward_projection = use_backward_projection

        self.use_sa_radarnet = use_sa_radarnet
        self.use_radar_depth = depth_net['use_radar_depth']
        self.use_extra_depth = depth_net['use_extra_depth']
        self.backward_ablation = backward_ablation
        self.focusradardepth_ablation = focusradardepth_ablation
        self.painting_ablation = painting_ablation
        self.RCFusion = RCFusion
        self.meta_info = meta_info
        self.figures_path = meta_info['figures_path']
        self.project_name = meta_info['project_name']
        if 'vod' in self.project_name.lower(): self.dataset_type = 'VoD'
        if 'tj4d' in self.project_name.lower(): self.dataset_type = 'TJ4D'

        # Number of history timesteps folded into the training graph. None or
        # negative means "all available history frames".
        self.rssm_bptt_steps = rssm_bptt_steps
        self.dense_head_only = dense_head_only
        self.ped_stage1 = ped_stage1
        self.ped_stage2_dim = ped_stage2_dim
        self.ped_stage2_delta = ped_stage2_delta
        self.ped_highres_stage = ped_highres_stage
        self._highres_radar_scatter = None
        # native SECOND levels of the *current* frame, cached for an opt-in
        # fusion that advertises ``accepts_geometry_sources`` (GP-MSF)
        self._native_pts_levels = None

        # other papa for convenience
        self.xbound = self.grid_config['xbound']
        self.ybound = self.grid_config['ybound']
        self.zbound = self.grid_config['zbound']
        self.bev_grid_shape = [bev_h_, bev_w_]
        self.bev_cell_size = [(self.xbound[1] - self.xbound[0]) / bev_h_, (self.ybound[1] - self.ybound[0]) / bev_w_]
        self.voxel_size = [self.grid_config['xbound'][2], self.grid_config['ybound'][2], self.grid_config['zbound'][2]]
        self.backward_use_pv_logits = self.backward_ablation['pv_logits']
        self.backward_use_depth_prob = self.backward_ablation['depth_prob']
        self.painting_use_pv_logits = self.painting_ablation['pv_logits']
        self.painting_use_depth_prob = self.painting_ablation['depth_prob']
        x_min, y_min, z_min, x_max, y_max, z_max = self.point_cloud_range
        self.xlim, self.ylim = [x_min, x_max], [y_min, y_max]

        # vanilla model and loss settings
        if self.lift_method == 'OFT': pass
        if self.lift_method == 'LSS':
            depth_net.update(figures_path=self.figures_path)
            self.depth_net = FUSION_LAYERS.build(depth_net) if depth_net else None
            img_view_transformer.update(num_in_height=self.num_in_height)
            self.img_view_transformer = FUSION_LAYERS.build(img_view_transformer)
            self.downsample = self.depth_net.downsample
        self.rangeview_foreground = NECKS.build(rangeview_foreground) if (
                    rangeview_foreground and use_msk2d_supervision) else None
        self.cross_attention = FUSION_LAYERS.build(RCFusion)
        self.proposal_layer_former = FUSION_LAYERS.build(proposal_layer) if (
                    proposal_layer and use_props_supervision) else None
        if self.use_backward_projection:  # bev latter means after RCFusion (use paint BEV fusion or backward projection)
            self.proposal_layer_latter = FUSION_LAYERS.build(proposal_layer) if (
                        proposal_layer and use_props_supervision) else None
        else:
            self.proposal_layer_latter = None
        self.backward_projection = FUSION_LAYERS.build(backward_projection) if (
                    backward_projection and use_backward_projection) else None
        self.temporal_fusion = None
        if temporal_fusion:
            self.temporal_fusion = builder.build_fusion_layer(temporal_fusion)
            # fw v2 component D2: the difficulty source is the detector's
            # own classification head -- inject it into the fusion so the
            # write branch can read per-GT head confidence (super().__init__
            # above already built pts_bbox_head).  Dormant unless the
            # fusion config enables miss_weight.  object.__setattr__ keeps
            # it UNREGISTERED: no duplicate submodule in state_dict / no
            # missing-key noise at load (the head is read detached only).
            if getattr(self.temporal_fusion, 'fw_miss_weight', None) \
                    is not None and \
                    getattr(self.pts_bbox_head, 'conv_cls', None) is not None:
                object.__setattr__(self.temporal_fusion,
                                   'fw_difficulty_head', self.pts_bbox_head)
        # Temporal sequence length (current frame + seq_len-1 history frames).
        # seq_len=2 reproduces the original prev/curr behaviour.
        assert seq_len >= 2, f'seq_len must be >= 2, got {seq_len}'
        self.seq_len = seq_len
        assert not (ped_highres_stage and highres_ped_branch is None), (
            'ped_highres_stage requires highres_ped_branch')
        assert not (highres_ped_branch is not None
                    and not ped_highres_stage), (
            'highres_ped_branch requires ped_highres_stage')

        # Pedestrian-only CenterHead sibling (stage-1 isolation). Built after
        # the frozen Anchor3DHead so the clean checkpoint loads the anchor head
        # intact and only this new head gets freshly-initialized weights.
        self.ped_center_head = None
        self._ped_center_outs = None
        if ped_center_head is not None:
            _ped_cfg = dict(ped_center_head)
            _ped_train_cfg = _ped_cfg.pop('train_cfg', None)
            _ped_test_cfg = _ped_cfg.pop('test_cfg', None)
            _ped_cfg.update(train_cfg=_ped_train_cfg, test_cfg=_ped_test_cfg)
            self.ped_center_head = builder.build_head(_ped_cfg)

        # Ped-only 0.16 m branch. The global radar voxel size stays unchanged;
        # this branch consumes the already-doubled radar scatter grid.
        self.highres_ped_branch = None
        if highres_ped_branch is not None:
            self.highres_ped_branch = FUSION_LAYERS.build(highres_ped_branch)

        # init weights and freeze if needed
        self.init_flexible_modules()
        self.init_weights()
        if self.disable_2d_after_init:
            self.img_rpn_head = None
            self.img_roi_head = None
            self.rpn_head = None
            self.roi_head = None
        if self.freeze_images: self.freeze_img_model()
        if self.freeze_radars: self.freeze_pts_model()
        if self.freeze_rssm and self.temporal_fusion is not None:
            for param in self.temporal_fusion.parameters():
                param.requires_grad = False
        # 2026-11-10: freeze the 2D ROI bbox head (grad-presence audit:
        # docs/evidence/grad_presence_audit_20261110.json — its 8 params
        # never receive gradients; the bbox training block never runs in
        # this chain while mask_head IS alive). Zero semantics: requires_grad
        # never affects forward, AdamW never touched them. Unlocks
        # find_unused_parameters=False (the DDP-False smoke blocker).
        if self.freeze_roi_bbox and self.img_roi_head is not None and \
                hasattr(self.img_roi_head, 'bbox_head'):
            for param in self.img_roi_head.bbox_head.parameters():
                param.requires_grad = False
        self._frozen_eval_modules = []
        if self.dense_head_only:
            self._freeze_for_dense_head_only()
        elif self.ped_stage2_dim and self.ped_center_head is not None:
            self._freeze_for_ped_stage2_dim()
        elif (self.ped_stage2_delta
                and self.ped_center_head is not None):
            self._freeze_for_ped_stage2_delta()
        elif (self.ped_highres_stage
                and self.ped_center_head is not None):
            self._freeze_for_ped_highres_stage()
        elif self.ped_stage1 and self.ped_center_head is not None:
            self._freeze_for_ped_stage1()
        self.record_fps = {'num': 0, 'time': 0}
        self.init_visulization()
        build_igdr = (
            self.use_igdr and self.with_rpn and self.with_roi_head)
        self.igdr_fusion = IGDRModule(
            bev_channels=self.img_channels,
            instance_channels=self.img_channels,
            residual_scale=self.igdr_residual_scale,
            attention_temperature=self.igdr_attention_temperature
        ) if build_igdr else None
        self.head_downsampler = (
            nn.AvgPool2d(kernel_size=4, stride=4)
            if build_igdr else None)
        self.debug_internal_tensors = debug_internal_tensors
        fpn_file_path = inspect.getfile(self.img_neck.__class__)
        self.debug_vis_gt_vs_pred = True
    @property
    def with_rpn(self):
        """bool: whether the detector has RPN"""
        return hasattr(self, 'img_rpn_head') and self.img_rpn_head is not None

    @property
    def with_roi_head(self):
        """bool: whether the detector has a RoI head"""
        return hasattr(self, 'img_roi_head') and self.img_roi_head is not None


    @torch.no_grad()
    @master_only
    def _save_mask_img(self, mask_list, img_meta):
        original_filename = os.path.basename(img_meta.get('filename', 'unknown_file.jpg'))
        img_index = os.path.splitext(original_filename)[0]
        output_dir_for_image = os.path.join(self.mask_save_dir, img_index)
        os.makedirs(output_dir_for_image, exist_ok=True)
        total_saved_count = 0
        for class_idx, masks_for_class in enumerate(mask_list):
            if not isinstance(masks_for_class, list):
                continue
            for instance_idx_in_class, sub_mask in enumerate(masks_for_class):
                mask_to_save = sub_mask.astype(np.uint8) * 255
                if np.sum(mask_to_save) == 0:
                    continue
                save_path = os.path.join(output_dir_for_image,
                                         f'class_{class_idx}_instance_{instance_idx_in_class}.png')
                mmcv.imwrite(mask_to_save, save_path)
                total_saved_count += 1



    def _build_bev_instance_map(self,
                                img_metas,
                                precise_depth,
                                sampling_results,
                                pred_masks,
                                pos_rois,
                                img,
                                N_total,
                                instance_scores=None
                                ):
        batch_size = len(img_metas)
        device = precise_depth.device
        S_BEV = torch.zeros(batch_size, N_total, self.bev_h_, self.bev_w_, device=device)
        depth_sigma = 1.0
        depth_range_meters = depth_sigma * 4
        num_samples_per_ray = 10

        num_pos_per_img = [len(res.pos_bboxes) for res in sampling_results]
        pred_masks_list = pred_masks.split(num_pos_per_img, 0)
        pos_rois_list = pos_rois.split(num_pos_per_img, 0)
        if instance_scores is not None:
            instance_scores = torch.as_tensor(
                instance_scores, device=device, dtype=torch.float32).reshape(-1)
            if instance_scores.numel() != N_total:
                raise ValueError(
                    'IGDR instance_scores count %d does not match masks %d' %
                    (instance_scores.numel(), N_total))
            scores_list = instance_scores.split(num_pos_per_img, 0)
        else:
            scores_list = None
        for i in range(batch_size):
            img_meta = img_metas[i][-1]  # current-frame meta from N-frame list
            depth_map = precise_depth[i, 0]
            pred_masks_per_img = pred_masks_list[i]
            pos_rois_per_img = pos_rois_list[i]
            if pred_masks_per_img.shape[0] == 0:
                continue
            global_idx_offset = sum(num_pos_per_img[:i])
            lidar2cam = torch.as_tensor(
                img_meta['lidar2cam'], device=device, dtype=torch.float32)
            lidar_aug_matrix = torch.as_tensor(
                img_meta.get('lidar_aug_matrix', np.eye(4)),
                device=device, dtype=torch.float32)
            cam2aug_lidar = _camera_to_augmented_lidar_matrix(
                lidar2cam, lidar_aug_matrix)
            intrins_matrix = torch.tensor(img_meta['cam2img'], device=device, dtype=torch.float32)
            aug_post_rot = torch.tensor(img_meta['cam_aware'][3][:2, :2], device=device, dtype=torch.float32)
            aug_post_tran = torch.tensor(img_meta['cam_aware'][4][:2], device=device, dtype=torch.float32)
            aug_intrins_matrix = intrins_matrix.clone()
            aug_intrins_matrix[:2, :2] = aug_post_rot @ aug_intrins_matrix[:2, :2]
            aug_intrins_matrix[:2, 2] = aug_post_rot @ aug_intrins_matrix[:2, 2] + aug_post_tran

            aug_h, aug_w = img[i].shape[-2:]
            depth_h, depth_w = depth_map.shape
            for idx in range(pred_masks_per_img.shape[0]):
                global_idx = global_idx_offset + idx
                roi_box = pos_rois_per_img[idx, 1:]
                mask_template = pred_masks_per_img[idx]
                roi_x1, roi_y1, roi_x2, roi_y2 = roi_box
                roi_w = (roi_x2 - roi_x1).round().int()
                roi_h = (roi_y2 - roi_y1).round().int()

                if roi_w < 1 or roi_h < 1: continue
                mask_in_roi = F.interpolate(mask_template.unsqueeze(0).unsqueeze(0).float(),
                                            size=(roi_h.item(), roi_w.item()),
                                            mode='bilinear', align_corners=False).squeeze(0).squeeze(0)
                # Keep the support map sparse (foreground only) but retain
                # the calibrated mask probability and 2D detection confidence
                # as weights instead of flattening everything to binary 1.
                mask_prob_in_roi = mask_in_roi.sigmoid()
                binary_mask_in_roi = mask_prob_in_roi > 0.5
                coords = torch.where(binary_mask_in_roi)
                if coords[0].numel() == 0:
                    continue

                y_in_roi, x_in_roi = coords
                if y_in_roi.numel() == 0: continue

                abs_y = roi_y1 + y_in_roi
                abs_x = roi_x1 + x_in_roi
                valid_abs_mask = (abs_x >= 0) & (abs_x < aug_w) & (abs_y >= 0) & (abs_y < aug_h)
                if not valid_abs_mask.any():
                    continue
                pixel_probs = mask_prob_in_roi[
                    y_in_roi[valid_abs_mask], x_in_roi[valid_abs_mask]]
                abs_x = abs_x[valid_abs_mask]
                abs_y = abs_y[valid_abs_mask]
                pixels_x, pixels_y = _pixel_to_depth_indices(
                    abs_x, abs_y, (aug_h, aug_w), (depth_h, depth_w))

                predicted_depths = depth_map[pixels_y, pixels_x]
                depth_samples_offset = torch.linspace(-depth_range_meters / 2, depth_range_meters / 2,
                                                      num_samples_per_ray, device=device)
                depth_samples = predicted_depths.unsqueeze(1) + depth_samples_offset.unsqueeze(0)
                depth_samples = depth_samples.clamp(min=self.grid_config['dbound'][0])
                gaussian_weights = torch.exp(
                    -0.5 * torch.pow((depth_samples - predicted_depths.unsqueeze(1)) / depth_sigma, 2))
                if scores_list is not None:
                    instance_score = scores_list[i][idx].clamp_min(0.0)
                else:
                    instance_score = gaussian_weights.new_tensor(1.0)
                point_weights = (
                    gaussian_weights * pixel_probs.unsqueeze(1)
                    * instance_score).reshape(-1)

                all_depth_samples = depth_samples.reshape(-1)
                all_pixels_x = abs_x.unsqueeze(1).expand(
                    -1, num_samples_per_ray).reshape(-1)
                all_pixels_y = abs_y.unsqueeze(1).expand(
                    -1, num_samples_per_ray).reshape(-1)
                ray_x, ray_y = _camera_rays_from_pixels(
                    all_pixels_x, all_pixels_y, aug_intrins_matrix)

                points_cam_z = all_depth_samples
                points_cam_x = ray_x * points_cam_z
                points_cam_y = ray_y * points_cam_z
                points_cam_hom = torch.stack([points_cam_x, points_cam_y, points_cam_z, torch.ones_like(points_cam_z)],
                                             dim=0)
                lidar_points = (cam2aug_lidar @ points_cam_hom)[:3, :].T
                bev_x, bev_y = ((lidar_points[:, 0] - self.point_cloud_range[0]) / self.voxel_size[0]).long(), (
                        (lidar_points[:, 1] - self.point_cloud_range[1]) / self.voxel_size[1]).long()

                valid_mask = (bev_x >= 0) & (bev_x < self.bev_h_) & (bev_y >= 0) & (bev_y < self.bev_w_)

                if valid_mask.any():
                    valid_bev_x, valid_bev_y = bev_x[valid_mask], bev_y[valid_mask]
                    valid_scores = point_weights[valid_mask]

                    unique_coords, inverse_idx = torch.unique(torch.stack([valid_bev_x, valid_bev_y], dim=1),
                                                              return_inverse=True, dim=0)
                    summed_scores = torch.zeros((unique_coords.shape[0]), device=device)
                    summed_scores.index_add_(0, inverse_idx, valid_scores)
                    point_counts = torch.bincount(inverse_idx, minlength=unique_coords.shape[0])
                    averaged_scores = summed_scores / point_counts.clamp(min=1)
                    S_BEV[i, global_idx, unique_coords[:, 0], unique_coords[:, 1]] = averaged_scores

        return S_BEV


    def init_flexible_modules(self):
        if self.use_sa_radarnet:
            self.voxelpainting_points, self.voxel_coords = self.generate_pillar_ref_points(self.num_in_height)
            in_channels = self.num_in_height * self.img_channels
            self.adaptive_collapse_conv = nn.Sequential(
                nn.Conv2d(in_channels, self.rad_channels, kernel_size=1),
                BasicBlock(self.rad_channels, self.rad_channels))
            self.PaintBEVFusion = nn.Sequential(
                BasicBlock(self.rad_channels * 2, self.rad_channels,
                           downsample=nn.Conv2d(self.rad_channels * 2, self.rad_channels, 3, 1, 1)),
                BasicBlock(self.rad_channels, self.rad_channels))

    def init_visulization(self):
        self.SAVE_INTERVALS = 250  # 500
        self.vis_time_box3d = 0
        self.vis_time_bev2d = 0
        self.vis_time_bevnd = 0
        self.vis_time_range = 0
        self.vis_time_point = 0
        self.mean = np.array(self.img_norm_cfg['mean'])
        self.std = np.array(self.img_norm_cfg['std'])
        self.figures_path_det3d_test = os.path.join(self.figures_path, 'test', 'det3d')
        self.figures_path_bev2d_test = os.path.join(self.figures_path, 'test', 'bev_mask')
        self.figures_path_bevnd_test = os.path.join(self.figures_path, 'test', 'bev_feats')
        self.figures_path_range_test = os.path.join(self.figures_path, 'test', 'range')
        self.figures_path_point_test = os.path.join(self.figures_path, 'test', 'point')
        self.figures_path_det3d_train = os.path.join(self.figures_path, 'train', 'det3d')
        self.figures_path_bev2d_train = os.path.join(self.figures_path, 'train', 'bev_mask')
        self.figures_path_bevnd_train = os.path.join(self.figures_path, 'train', 'bev_feats')
        self.figures_path_range_train = os.path.join(self.figures_path, 'train', 'range')
        self.figures_path_point_train = os.path.join(self.figures_path, 'train', 'point')
        os.makedirs(self.figures_path_det3d_test, exist_ok=True)
        os.makedirs(self.figures_path_bev2d_test, exist_ok=True)
        os.makedirs(self.figures_path_bevnd_test, exist_ok=True)
        os.makedirs(self.figures_path_range_test, exist_ok=True)
        os.makedirs(self.figures_path_point_test, exist_ok=True)
        os.makedirs(self.figures_path_det3d_train, exist_ok=True)
        os.makedirs(self.figures_path_bev2d_train, exist_ok=True)
        os.makedirs(self.figures_path_bevnd_train, exist_ok=True)
        os.makedirs(self.figures_path_range_train, exist_ok=True)
        os.makedirs(self.figures_path_point_train, exist_ok=True)

    # model parameter freezing or not
    def freeze_img_model(self):
        """freeze image backbone and neck for fusion"""
        if self.with_img_backbone:
            for param in self.img_backbone.parameters():
                param.requires_grad = False
        if self.with_img_neck:
            for param in self.img_neck.parameters():
                param.requires_grad = False
        if self.lift_method == 'LSS' and self.freeze_depths:
            for param in self.depth_net.parameters():
                param.requires_grad = False

    def freeze_pts_model(self):
        """freeze radar backbone and neck for pretrain"""
        if self.pts_voxel_encoder:
            for param in self.pts_voxel_encoder.parameters():
                param.requires_grad = False
        if self.pts_middle_encoder:
            for param in self.pts_middle_encoder.parameters():
                param.requires_grad = False
        if self.pts_backbone:
            for param in self.pts_backbone.parameters():
                param.requires_grad = False
        if self.pts_neck is not None:
            for param in self.pts_neck.parameters():
                param.requires_grad = False
        if self.with_pts_bbox:
            for param in self.pts_bbox_head.parameters():
                param.requires_grad = False

    def _freeze_for_dense_head_only(self):
        """Freeze all producers and train only the existing dense 3D head.

        This is the matched head-repair mode: backbone, image/radar necks,
        depth/LSS, fusion, RSSM and auxiliary heads are frozen and kept in
        eval mode. ``pts_bbox_head`` remains trainable in training mode.
        """
        trainable_prefixes = ('pts_bbox_head',)
        for name, param in self.named_parameters():
            param.requires_grad = name.startswith(trainable_prefixes)

        self._frozen_eval_modules = []
        for name, module in self.named_modules():
            if name == '' or name.startswith(trainable_prefixes):
                continue
            self._frozen_eval_modules.append(module)
        for module in self._frozen_eval_modules:
            module.training = False

    def _freeze_for_ped_stage1(self):
        """Stage-1 isolation freeze.

        Freeze everything (RSSM, img/radar backbones + necks, fusion, original
        Anchor3DHead) and keep only the Pedestrian CenterHead trainable.
        Frozen modules are additionally kept in eval mode during training so
        their BatchNorm statistics cannot drift.
        """
        center_head = self.ped_center_head

        # 1) only the CenterHead keeps gradients.
        for name, param in self.named_parameters():
            param.requires_grad = False
        for param in center_head.parameters():
            param.requires_grad = True

        # 2) everything except the CenterHead subtree is kept in eval mode.
        #    We set `training` directly (not `.eval()`) so the flag does not
        #    propagate into the CenterHead child.
        self._frozen_eval_modules = []
        for name, module in self.named_modules():
            if name == '':
                continue
            if name == 'ped_center_head' or \
                    name.startswith('ped_center_head.'):
                continue
            self._frozen_eval_modules.append(module)
        for module in self._frozen_eval_modules:
            module.training = False

    def _freeze_for_ped_stage2_dim(self):
        """Stage-2 size-residual fine-tune freeze.

        Freeze the whole model and the Pedestrian CenterHead's
        shared_conv/heatmap/reg/height/rot branches, keeping ONLY the
        `task_heads.0.dim` branch trainable. Frozen modules stay in eval mode
        during training so BatchNorm statistics cannot drift.
        """
        center_head = self.ped_center_head

        # 1) freeze everything, then thaw only the dim branch of task head 0.
        for name, param in self.named_parameters():
            param.requires_grad = False
        dim_branch = center_head.task_heads[0].dim
        for param in dim_branch.parameters():
            param.requires_grad = True

        # 2) everything except the dim-branch subtree stays in eval mode.
        self._frozen_eval_modules = []
        for name, module in self.named_modules():
            if name == '':
                continue
            # keep the dim branch trainable (it has BN for its hidden conv).
            if (name == 'ped_center_head.task_heads.0.dim'
                    or name.startswith(
                        'ped_center_head.task_heads.0.dim.')):
                continue
            self._frozen_eval_modules.append(module)
        for module in self._frozen_eval_modules:
            module.training = False

    def _freeze_for_ped_stage2_delta(self):
        """Train only the Pedestrian CenterHead delta_xy branch."""
        center_head = self.ped_center_head
        delta_branch = center_head.delta_xy

        for name, param in self.named_parameters():
            param.requires_grad = False
        for param in delta_branch.parameters():
            param.requires_grad = True

        self._frozen_eval_modules = []
        for name, module in self.named_modules():
            if name == '':
                continue
            if (name == 'ped_center_head.delta_xy'
                    or name.startswith('ped_center_head.delta_xy.')):
                continue
            self._frozen_eval_modules.append(module)
        for module in self._frozen_eval_modules:
            module.training = False

    def _freeze_for_ped_highres_stage(self):
        """Train only the Ped high-resolution branch and its CenterHead."""
        trainable_prefixes = ('highres_ped_branch', 'ped_center_head')
        for name, param in self.named_parameters():
            param.requires_grad = name.startswith(trainable_prefixes)

        self._frozen_eval_modules = []
        for name, module in self.named_modules():
            if name == '':
                continue
            if name.startswith(trainable_prefixes):
                continue
            self._frozen_eval_modules.append(module)
        for module in self._frozen_eval_modules:
            module.training = False

    def _make_ped_highres_feats(self, pts_feats):
        highres_radar = self._highres_radar_scatter
        if highres_radar is None:
            raise RuntimeError(
                'Ped high-resolution branch requires cached radar scatter '
                'features; call extract_feat() first.')
        return [
            self.highres_ped_branch(highres_radar.detach(), f.detach())
            for f in pts_feats
        ]

    def train(self, mode=True):
        """Re-assert frozen modules stay in eval mode when training resumes."""
        super().train(mode)
        for module in getattr(self, '_frozen_eval_modules', []):
            if mode:
                module.training = False
        # Eval-only observation-observation cache; clear on any mode switch
        # so validation can never reuse a feature across train/val or runs.
        cache = getattr(self, '_eval_frame_cache', None)
        if cache is not None:
            cache.clear()
        return self

    @staticmethod
    def _eval_frame_cache_key(img, img_metas):
        """Identity key for a deterministic eval observation frame.

        The cache stores the pre-temporal BEV feature and assumes repeated
        eval observations of the same frame are byte-identical (the current
        test pipeline runs its augmentation steps with ``is_train=False``,
        i.e. fixed resize/crop/flip/rotate).  If validation ever adds random
        augmentation, include the augmentation state/seed in this key or
        disable ``_eval_frame_cache_enabled``; otherwise a frame can reuse a
        feature computed under a different augmentation.
        """
        if not isinstance(img_metas, (list, tuple)) or len(img_metas) != 1:
            return None
        meta = img_metas[0]
        if not isinstance(meta, dict):
            return None
        if 'sample_idx' not in meta or 'filename' not in meta:
            return None
        if 'is_prev_frame_valid' not in meta:
            return None
        return (
            str(meta.get('sample_idx')),
            str(meta.get('filename')),
            str(meta.get('pts_filename', '')),
            bool(meta.get('is_prev_frame_valid')),
            tuple(int(x) for x in img.shape),
            str(img.device),
            str(img.dtype),
        )

    def _eval_frame_cache_get(self, key):
        cache = getattr(self, '_eval_frame_cache', None)
        if cache is None or key is None:
            return None
        value = cache.get(key)
        if value is not None:
            cache.move_to_end(key)
        return value

    def _eval_frame_cache_put(self, key, feat):
        if key is None or feat is None:
            return
        cache = getattr(self, '_eval_frame_cache', None)
        if cache is None:
            cache = OrderedDict()
            self._eval_frame_cache = cache
        if key in cache:
            cache.move_to_end(key)
        cache[key] = feat
        # Sequence windows overlap by seq_len-1 frames; retain just enough
        # to hit the next window without growing validation VRAM.
        cap = max(2, int(getattr(self, 'seq_len', 3)) - 1)
        while len(cache) > cap:
            cache.popitem(last=False)

    # feature pre-extraction
    def generate_pillar_ref_points(self, num_in_height):
        x_min, y_min, z_min, x_max, y_max, z_max = self.point_cloud_range
        voxel_x, voxel_y, voxel_z = self.voxel_size

        # Calculate the center points for the grid
        x_centers = torch.arange(x_min + voxel_x / 2, x_max, voxel_x)
        y_centers = torch.arange(y_min + voxel_y / 2, y_max, voxel_y)
        z_step = (z_max - z_min) / num_in_height
        z_centers = torch.arange(z_min + z_step / 2, z_max, z_step)
        assert x_centers.shape[0] == self.bev_h_
        assert y_centers.shape[0] == self.bev_w_

        # Create a mesh grid for x, y, z
        xv, yv, zv = torch.meshgrid(x_centers, y_centers, z_centers)
        # Stack the grid coordinates
        ref_points = torch.stack((xv, yv, zv), dim=-1)  # shape: (H, W, Z, 3)
        # indices
        hv, wv, zv = torch.meshgrid(torch.arange(self.bev_h_), torch.arange(self.bev_w_), torch.arange(num_in_height))
        idx = torch.arange(self.bev_h_ * self.bev_w_ * num_in_height)
        voxel_coords = torch.cat([hv.reshape(-1, 1), wv.reshape(-1, 1), zv.reshape(-1, 1), idx.reshape(-1, 1)], dim=-1)

        return ref_points, voxel_coords

    def _gpmsf_geometry(self, img_feats, depth, lidar2img, post_rots, post_trans,
                        bda, img_metas, points):
        """Per-call geometry sources for a fusion advertising GP-MSF support.

        Pre-registration: ``docs/gpmsf_prereg_20261013.md`` §2.  Every tensor
        belongs to the *current* frame (no GT, no cached other-frame buffer).
        Shapes are asserted here so a mis-wiring fails loudly on the first
        iteration instead of quietly degenerating into the concat baseline.
        """
        levels = self._native_pts_levels
        if levels is None:
            raise RuntimeError(
                '_gpmsf_geometry called without cached native radar levels; '
                'extract_pts_feat must run before the fusion in the same step')
        if lidar2img.dim() == 3:                     # (B,4,4) single-view data
            lidar2img = lidar2img.unsqueeze(1)
        b, n = int(lidar2img.shape[0]), int(lidar2img.shape[1])
        if post_rots.dim() == 3:                     # (B,3,3) single-view data
            post_rots = post_rots.unsqueeze(1)
        if post_trans.dim() == 2:                    # (B,3) single-view data
            post_trans = post_trans.unsqueeze(1)
        assert tuple(post_rots.shape[:2]) == (b, n), (
            f'post_rots {tuple(post_rots.shape[:2])} != (B,N) {(b, n)}')
        assert tuple(post_trans.shape[:2]) == (b, n), (
            f'post_trans {tuple(post_trans.shape[:2])} != (B,N) {(b, n)}')
        # the (B,N) prefix is ambiguous on its own: a (B,1,5) tensor also
        # matches it while carrying the wrong per-view layout, so pin the
        # 2x2/3x3 (post_rots) and 2/3 (post_trans) trailing dims explicitly.
        assert tuple(post_rots.shape[-2:]) in ((2, 2), (3, 3)), (
            f'post_rots {tuple(post_rots.shape)} is not (...,2,2)/(...,3,3)')
        assert post_trans.shape[-1] in (2, 3), (
            f'post_trans {tuple(post_trans.shape)} is not (...,2)/(...,3)')
        assert bda.dim() == 3 and bda.shape[0] == b, (
            f'bda {tuple(bda.shape)} is not (B,4,4) for B={b}')
        assert len(img_feats) >= 3, f'need >=3 image levels, got {len(img_feats)}'
        assert img_feats[0].shape[0] == b * n, (
            f'image level batch {img_feats[0].shape[0]} != B*N {b * n}')
        assert len(levels) == 3, f'need 3 native radar levels, got {len(levels)}'
        assert depth is None or depth.shape[0] == b * n, (
            'predicted depth batch does not match B*N')
        return dict(
            img_feats=list(img_feats[:3]),           # P2/P3/P4 (stride 4/8/16)
            num_views=n,
            radar_levels=list(levels),               # native SECOND levels
            depth=depth,                             # predicted depth distribution
            lidar2img=lidar2img,                     # (B,N,4,4) augmented->img
            post_rots=post_rots[..., :2, :2].contiguous(),
            post_trans=post_trans[..., :2].contiguous(),
            ori_shape=[tuple(meta['ori_shape']) for meta in img_metas],
            bda=bda,                                 # (B,4,4) BEV augmentation
            points=points,                           # input radar xyz (aug frame)
        )

    def extract_pts_feat(self, pts, img_metas):
        """Extract features of raw points."""
        if not self.with_pts_backbone: return None
        batch_size = len(pts)
        voxels, num_points, coors = self.voxelize(pts)
        voxel_features = self.pts_voxel_encoder(voxels, num_points, coors, )
        self._highres_radar_scatter = self.pts_middle_encoder(
            voxel_features, coors, batch_size)
        #batch_size = coors[-1, 0].item() + 1
        x = self._highres_radar_scatter
        x = self.pts_backbone(x)
        # keep the native multi-level radar features (0.32/0.64/1.28 m) before
        # SECONDFPN fuses and upsamples them; GP-MSF reads these directly
        self._native_pts_levels = list(x) if isinstance(x, (list, tuple)) else [x]
        if self.with_pts_neck:
            x = self.pts_neck(x)
        return x

    def _build_bev_occupancy(self, points, ref_shape, device):
        """option-b GT-free BEV occupancy target from raw radar points.

        points: list[Tensor (N_i, C)] per sample, augmented frame, x=col0
        y=col1 (same frame as the BEV features). Grid matches the fusion feat
        (B,1,H=bev_h_=x-cells,W=bev_w_=y-cells); the x->H / y->W orientation
        is asserted against feature energy in the Phase-1 smoke.
        """
        B, _, H, W = ref_shape
        x_min, y_min, _, x_max, y_max, _ = self.point_cloud_range
        vx = (x_max - x_min) / float(H)
        vy = (y_max - y_min) / float(W)
        occ = torch.zeros(B, 1, H, W, device=device)
        for b in range(min(B, len(points))):
            pts = points[b]
            if pts is None or pts.shape[0] == 0:
                continue
            x = pts[:, 0].to(device)
            y = pts[:, 1].to(device)
            i = torch.floor((x - x_min) / vx).long()
            j = torch.floor((y - y_min) / vy).long()
            m = (i >= 0) & (i < H) & (j >= 0) & (j < W)
            if bool(m.any()):
                occ[b, 0, i[m], j[m]] = 1.0
        return occ

    def _build_radar_bev_targets(self, points, ref_shape, device,
                                 vel_scale=20.0, rcs_scale=1.0):
        """GT-free raw-radar BEV targets for the posterior recon (§333 补遗 6).

        Same grid/projection as _build_bev_occupancy; additionally
        scatter-MEANS the continuous channels over each occupied cell.
        Channel semantics PINNED by the repo (RadarStaticDynamicScore
        "velocity_dim defaults to 3 (after use_dim=[0,1,2,3,5])" +
        pillar_encoder "soft mask over the velocity channel (SNR left
        untouched)"): col3 = Doppler radial velocity, col4 = SNR/RCS.
        Returns normalized targets + occupied mask:
          occ  (B,1,H,W) {0,1}
          vel  (B,1,H,W) col3 mean / vel_scale     (radial velocity, signed)
          z    (B,1,H,W) (col2 mean - z_min)/(z_max - z_min)
          rcs  (B,1,H,W) col4 mean / rcs_scale     (SNR/RCS, static)
          mask (B,1,H,W) occupied cells (1.0 where the cell holds >=1 point)
        """
        B, _, H, W = ref_shape
        x_min, y_min, z_min, x_max, y_max, z_max = self.point_cloud_range
        z_span = max(float(z_max - z_min), 1e-6)
        vx = (x_max - x_min) / float(H)
        vy = (y_max - y_min) / float(W)
        occ = torch.zeros(B, 1, H, W, device=device)
        vel = torch.zeros(B, 1, H, W, device=device)
        zt = torch.zeros(B, 1, H, W, device=device)
        rcs = torch.zeros(B, 1, H, W, device=device)
        for b in range(min(B, len(points))):
            pts = points[b]
            if pts is None or pts.shape[0] == 0:
                continue
            x = pts[:, 0].to(device)
            y = pts[:, 1].to(device)
            i = torch.floor((x - x_min) / vx).long()
            j = torch.floor((y - y_min) / vy).long()
            m = (i >= 0) & (i < H) & (j >= 0) & (j < W)
            if not bool(m.any()):
                continue
            flat = i[m] * W + j[m]
            n_hw = H * W
            counts = torch.zeros(n_hw, device=device).index_add_(
                0, flat, torch.ones_like(flat, dtype=vel.dtype))
            for out, col, scale, offset in (
                    (vel[b, 0], 3, vel_scale, 0.0),      # col3 = Doppler vel
                    (zt[b, 0], 2, z_span, z_min),        # col2 = z height
                    (rcs[b, 0], 4, rcs_scale, 0.0)):     # col4 = SNR/RCS
                vals = pts[:, col].to(device)
                sums = torch.zeros(n_hw, device=device).index_add_(
                    0, flat, vals[m])
                mean = sums / counts.clamp(min=1.0)
                out.view(-1)[:] = (mean - offset) / scale
            occ[b, 0, i[m], j[m]] = 1.0
        # occupied mask == occupancy by construction (occ is 1.0 exactly on
        # cells that received >= 1 point)
        mask = (occ > 0.5).float()
        return occ, vel, zt, rcs, mask

    def _forecast_rollout_loss_for_target(self, anchors, frame_valid,
                                           target_idx, target_occ,
                                           target_radar=None):
        """H2/H3 strict-prior rollout loss at one target frame.

        Anchors are detached observed posterior states captured after each
        valid frame. Only anchors lying in the past (``target_idx - horizon
        >= 0``) are used; ``strict_prior_rollout`` never touches current or
        future features, encoder, posterior, or alignment. This is an opt-in
        Stage A auxiliary term (``forecast_occ.rollout_horizons``).
        """
        fusion = self.temporal_fusion
        if (fusion is None or target_occ is None or not self.training):
            return None
        horizons = tuple(getattr(fusion, 'forecast_rollout_horizons', ()) or ())
        if not horizons or not anchors:
            return None
        losses = []
        for horizon in horizons:
            anchor_idx = int(target_idx) - int(horizon)
            if anchor_idx < 0 or anchor_idx not in anchors:
                continue
            h_anchor, z_anchor = anchors[anchor_idx]
            valid_mask = None
            if frame_valid is not None:
                # A rollout cannot cross an invalid history frame: require the
                # anchor, every intermediate state, and the target to be valid.
                valid_mask = frame_valid[anchor_idx]
                for step_idx in range(
                        anchor_idx + 1,
                        min(int(target_idx) + 1, len(frame_valid))):
                    valid_mask = valid_mask & frame_valid[step_idx]
            losses.append(fusion.forecast_rollout_loss(
                h_anchor, z_anchor, int(horizon), target_occ,
                valid_mask=valid_mask, target_radar=target_radar))
        if not losses:
            return None
        return sum(losses) / float(len(losses))

    def extract_img_feat(self, img, img_metas):
        self.instance_feature_cache = {}
        """Extract features of images."""
        if self.with_img_backbone and img is not None:
            input_shape = img.shape[-2:]
            # update real input shape of each single img
            for img_meta in img_metas:
                img_meta.update(input_shape=input_shape)

            if img.dim() == 5 and img.size(0) == 1:
                img.squeeze_()
            elif img.dim() == 5 and img.size(0) > 1:
                B, N, C, H, W = img.size()
                img = img.view(B * N, C, H, W)

            if self.use_grid_mask:
                img = self.grid_mask(img)
            img_feats = self.img_backbone(img)
        else:
            return None
        if self.with_img_neck:
            img_feats = self.img_neck(img_feats)
        return img_feats

    # NOTE: core model here, processing multi-modality feats

    def _bind_cls_readout_anchor_slots(self):
        """Hand the head's ``num_anchors`` to an ``anchor_slot`` readout arm.

        ``SemanticReadoutRSSMFusion`` broadcasts its per-class logits into
        ``conv_cls``'s ``[anchor * num_classes + class]`` layout, which needs
        the anchor count. It deliberately refuses to guess (a wrong guess
        reshapes the residual against the wrong channels without any shape
        error), so the count is read from the head that owns ``conv_cls``.
        Idempotent, and a no-op for every arm that does not ask for it.
        """
        fusion = self.temporal_fusion
        if fusion is None:
            return
        if getattr(fusion, 'cls_readout_mode', None) != 'anchor_slot':
            return
        if getattr(fusion, 'cls_readout_anchor_slots', None) is not None:
            return
        head = getattr(self, 'pts_bbox_head', None)
        num_anchors = getattr(head, 'num_anchors', None)
        if num_anchors is None:
            return
        fusion.cls_readout_anchor_slots = int(num_anchors)

    def _cbm_observe_history_frame(self, frame_index, sample_valid):
        """CBM (me_rssm/cbm) history-frame memory probe, per history frame.

        The detection head only runs on the scoring frame, so without this
        probe the candidate memory would be empty at consumption time and
        the whole module would silently degrade to its identity (the
        SS208.8 dead-code trap). The probe runs the parent head convs
        under no_grad on the fused history feature (skipping refiner /
        NLL / assignment / loss entirely), decodes the candidates and
        feeds the top-K set to the memory. Cost: one head-conv pass per
        probed frame (no backbone re-run, no graph).

        ``cbm_probe_frames``: 'last' (frozen v1 default) probes only the
        last history frame -- memory lifetime = one predict->correct step
        into the scoring frame; 'all' probes every history frame (the
        original per-frame evolution: slots carry age-2/age-1 generations,
        ~+1 head-conv pass per extra history frame).

        The probe consumes the data stashed by extract_feat
        (feat_or_dict=0) for THIS frame; the stash is always cleared so a
        skipped frame can never leak stale data into a later probe.
        """
        head = self.pts_bbox_head
        if not getattr(head, 'use_cbm', False):
            return
        bev = getattr(self, '_cbm_frame_bev', None)
        ctx = getattr(self, '_cbm_frame_ctx', None)
        self._cbm_frame_bev = None
        self._cbm_frame_ctx = None
        probe = True
        if str(getattr(head, 'cbm_probe_frames', 'last')) == 'last' \
                and frame_index != self.seq_len - 2:
            probe = False
        if not probe:
            return
        if bev is None or ctx is None:
            raise RuntimeError(
                'CBM probe ran without a stashed history frame; '
                '_cbm_observe_history_frame must be called right after '
                'extract_feat(feat_or_dict=0) of the same frame.')
        head.cbm_observe(bev, ctx, sample_valid=sample_valid)

    def extract_feat(self, points, img, img_metas, is_valid_mask=None, feat_or_dict=0,
                     rssm_detach_state=True, rssm_deterministic=None,
                     rssm_history_losses=None, curr_frame_supervision=True,
                     rssm_keep_pred_grad=False,
                     rssm_future_write_target=None):
        """Extract features from images and points.

        curr_frame_supervision=False is used for history frames during
        training. FRPN/MRF3Net/GT-BEV-mask preparation is only consumed by
        current-frame losses, so history frames skip it.

        rssm_keep_pred_grad=True is set by the training loop on the LAST
        burn-in frame for BufferedPredictiveRSSMFusion: the call still runs
        under torch.no_grad() (backbone/LACA stay graph-free) but the fusion
        re-enables grad for its own modules so the buffered cross-frame
        prediction carries a live computation graph (§208.8 fix). No other
        fusion type reads the flag.
        """
        self._highres_radar_scatter = None
        self._native_pts_levels = None
        self._last_forecast_occ_target = None
        # preparation of camera-geo-aware input
        if img.dim() == 3 and img.size(0) == 3: img = img.unsqueeze(0)
        B, C, H, W = img.shape
        if not isinstance(points, list): points = [points]

        _eval_cache_key = None
        _eval_cache_hit = None
        _eval_cache_enabled = (
            (not self.training)
            and self.temporal_fusion is not None
            and B == 1
            and not torch.is_grad_enabled()
            and not getattr(self.pts_bbox_head, 'use_cbm', False))
        if _eval_cache_enabled:
            _eval_cache_key = self._eval_frame_cache_key(img, img_metas)
        if (_eval_cache_enabled and feat_or_dict == 0
                and _eval_cache_key is not None):
            _use_history_cache = (
                not curr_frame_supervision
                and rssm_detach_state
                and rssm_history_losses is None
                and rssm_future_write_target is None
                and not rssm_keep_pred_grad
                and not (
                    getattr(self, 'use_sa_radarnet', False)
                    and (self.vis_time_point + 1) %
                    self.SAVE_INTERVALS == 0))
            if _use_history_cache:
                _eval_cache_hit = self._eval_frame_cache_get(
                    _eval_cache_key)
        if _eval_cache_hit is not None:
            # History observation already computed by an earlier validation
            # window: reuse the pre-temporal BEV feature, but still advance
            # the RSSM state from the current window's start.
            if getattr(self, 'use_sa_radarnet', False):
                self.draw_pts_completion(
                    img_metas, None, None, None, None,
                    plot_mode='context_voxelpainting',
                    points_type='voxelpainting')
            _rssm_kwargs = _rssm_forward_kwargs(
                points, is_valid_mask, self.temporal_fusion)
            self._bind_cls_readout_anchor_slots()
            _det = rssm_deterministic
            if _det is None:
                _det = not self.training
            _hist_kwargs = dict(_rssm_kwargs)
            if getattr(self.temporal_fusion, 'accepts_need_output', False):
                _hist_kwargs['need_output'] = False
            _fusion_out = self.temporal_fusion(
                _eval_cache_hit, use_posterior=True,
                deterministic=_det, detach_state=rssm_detach_state,
                **_hist_kwargs)
            return _fusion_out[0]

        img_metas, gt_bboxes_3d, gt_labels_3d, gt_bboxes_2d, gt_labels_2d, depth_comple, bbox_Mask, segmentation, radar_depth, cam_aware, \
            img_aug_matrix, lidar_aug_matrix, bda_rot, gt_depths, gt_bev_mask, final_lidar2img = self.preprocessing_information(
            img_metas, img.device,
            with_curr_frame_supervision=curr_frame_supervision)

        img_inputs = [img, cam_aware[0], cam_aware[1], cam_aware[2], cam_aware[3], cam_aware[4], bda_rot]
        img, rots, trans, intrins, post_rots, post_trans, bda = img_inputs[0:7]
        matrix = torch.eye(4).to(final_lidar2img.device)
        matrix[0, 0] = matrix[0, 0] / self.downsample
        matrix[1, 1] = matrix[1, 1] / self.downsample
        projection = matrix @ final_lidar2img
        start_time = time.time()
        img_feats = self.extract_img_feat(img, img_metas)
        end_time = time.time()
        step1_time = end_time - start_time
        if self.lift_method == 'LSS':
            mlp_input = self.depth_net.get_mlp_input(rots, trans, intrins, post_rots, post_trans, bda)
            geo_inputs = [rots, trans, intrins, post_rots, post_trans, bda, mlp_input]
            view_trans_inputs = [rots, trans, intrins, post_rots, post_trans, bda]
            cam_params_list = [
                [rots[i:i + 1], trans[i:i + 1], intrins[i:i + 1], post_rots[i:i + 1], post_trans[i:i + 1], bda[i:i + 1]]
                for i in range(img.shape[0])]
            index = self.downsample // 4 - 1
            h, w = img.shape[2] // self.downsample, img.shape[3] // self.downsample
            align_feats = [F.interpolate(feat, (h, w), mode='bilinear', align_corners=True) for feat in img_feats]
            align_feats = torch.cat(align_feats, dim=1)
            start_time = time.time()
            context, depth = self.depth_net([align_feats] + geo_inputs, radar_depth, depth_comple, img_metas)
            end_time = time.time()
            img_bev_feats = self.img_view_transformer(context, depth, view_trans_inputs)
            img_bev_feats = img_bev_feats.mean(-1)  # B, C, bev_h_, bev_w_
            img_bev_feats = img_bev_feats.permute(0, 1, 3, 2).contiguous()
            cam_depth_range = self.grid_config['dbound']
            raw_depth = torch.arange(cam_depth_range[0], cam_depth_range[1], cam_depth_range[2]).to(depth.device)
            precise_depth = torch.sum(raw_depth.view(1, -1, 1, 1) * depth, dim=1).unsqueeze(1)
        else:
            context, depth, precise_depth = None, None, None
        if self.lift_method == 'OFT': pass
        if self.lift_method == None: img_bev_feats = pts_bev_feats
        step2_time = end_time - start_time
        rangeview_logit_sigmoid = None
        # SRP consumes the range-view foreground probability on every frame.
        # History frames remain loss-free (and run under no_grad in the
        # training loop), but must still execute MRF3Net so training and
        # inference use the same SRP input contract.  Non-SRP arms preserve
        # the historical current-frame-only behaviour exactly.
        needs_rangeview_forward = (
            curr_frame_supervision or self.use_sa_radarnet)
        if (needs_rangeview_forward
                and self.rangeview_foreground is not None
                and self.use_msk2d_supervision and context is not None):
            start_time = time.time()
            rangeview_logit = self.rangeview_foreground(context.squeeze(1))
            end_time = time.time()
            # SRP only needs the raw foreground probability on history frames;
            # depth-focus reweighting is consumed by current-frame mask losses
            # and backward projection (history frames return before both).
            rangeview_logit_sigmoid = rangeview_logit.sigmoid()
            if curr_frame_supervision:
                focus_weight = _depth_focus_weight(
                    precise_depth, self.point_cloud_range[3])
                mask_reweighted = (
                    (1 - focus_weight) * rangeview_logit_sigmoid
                    + focus_weight * torch.ones_like(
                        rangeview_logit_sigmoid).to(context.device))
                rangeview_logit_sigmoid = _per_sample_minmax_or_identity(
                    mask_reweighted)
        else:
            rangeview_logit = None
        step3_time = end_time - start_time
        if self.use_sa_radarnet:
            if context is None or rangeview_logit is None:
                raise RuntimeError(
                    'use_sa_radarnet requires both LSS context and a '
                    'range-view foreground logit; enable current-frame mask '
                    'supervision and use lift_method="LSS".')
            radar_decorate_img_feats = context.squeeze(1)
            pts_bev_feats = self.extract_pts_feat(points, img_metas)[0]
            h, w, z = self.voxelpainting_points.shape[:3]
            # Cache the constant reference grid per device (previously copied
            # on every frame and sample).
            _vp_cache = getattr(self, '_voxelpainting_points_cache', None)
            if _vp_cache is None:
                _vp_cache = {}
                self._voxelpainting_points_cache = _vp_cache
            _grid_points = _vp_cache.get(context.device)
            if _grid_points is None:
                _grid_points = self.voxelpainting_points.reshape(
                    -1, 3).to(context.device)
                _vp_cache[context.device] = _grid_points
            input_points = [_grid_points] * B
            start_time = time.time()
            all_decorated_points = self.voxelpainting_depth_aware(radar_decorate_img_feats, rangeview_logit.sigmoid(),
                                                                  depth, input_points, projection)
            end_time = time.time()

            # draw_pts_completion only plots every SAVE_INTERVALS calls and
            # increments vis_time_point itself; compute its inputs only on the
            # frames it will actually draw.
            _draw_points = (
                (self.vis_time_point + 1) % self.SAVE_INTERVALS == 0)
            if _draw_points:
                points_vis = [
                    torch.cat([
                        points[i],
                        torch.zeros((points[i].shape[0], self.img_channels),
                                    device=context.device)], dim=-1)
                    for i in range(B)]
                feature_sum = [torch.sum(all_decorated_points[i][:, 5:], dim=1) for i in range(B)]
                topk_indice = [torch.topk(feature_sum[i], 200)[1] for i in range(B)]
                decorated_points_vis = [all_decorated_points[i][topk_indice[i]] for i in range(B)]
            else:
                points_vis = None
                decorated_points_vis = None
            self.draw_pts_completion(img_metas, decorated_points_vis, points_vis, gt_bboxes_3d, gt_labels_3d,
                                     plot_mode='context_voxelpainting',
                                     points_type='voxelpainting')
            all_decorated_points = [all_decorated_points[i][:, self.pts_dim:] for i in range(B)]
            paint_bev = [x.view(1, h, w, z, -1) for x in all_decorated_points]
            paint_bev = torch.cat(paint_bev, dim=0)  # B H W Z C
            paint_bev = paint_bev.view(B, h, w, -1).permute(0, 3, 2, 1).contiguous()  # B C*Z H W
            paint_bev = self.adaptive_collapse_conv(paint_bev)
            pts_bev_feats_origin = pts_bev_feats
            if self.dataset_type == 'VoD': paint_bev = 0.01 * paint_bev
            pts_bev_feats = self.PaintBEVFusion(torch.cat([paint_bev, pts_bev_feats], dim=1))
            end_time = time.time()
        else:  # without any painting
            pts_bev_feats = self.extract_pts_feat(points, img_metas)[0]
            paint_bev = torch.zeros_like(pts_bev_feats).to(context.device)
            pts_bev_feats_origin = pts_bev_feats
        step4_time = end_time - start_time

        start_time = time.time()
        if getattr(self.cross_attention, 'accepts_geometry_sources', False):
            # Geometry-paired multi-scale fusion (GP-MSF, prereg
            # docs/gpmsf_prereg_20261013.md): opt-in only, so every other arm
            # keeps the exact old two-argument signature and behaviour.  The
            # fusion gets this frame's native image/radar levels, predicted
            # depth and calibration through `geo` -- never GT, never another
            # frame's tensors.
            bev_feats = self.cross_attention(
                img_bev_feats, pts_bev_feats,
                geo=self._gpmsf_geometry(
                    img_feats=img_feats,
                    depth=depth if self.lift_method == 'LSS' else None,
                    lidar2img=final_lidar2img,
                    post_rots=post_rots,
                    post_trans=post_trans,
                    bda=bda,
                    img_metas=img_metas,
                    points=points))
        elif getattr(self.cross_attention, 'accepts_obs_valid', False):
            # Reliability-gated front-end fusion (prereg
            # docs/rssm_reliability_fusion_prereg_20261012.md): opt-in only, so
            # every other arm keeps the exact old two-argument signature and
            # behaviour.  The fusion derives its GT-free occupancy evidence
            # from the *input* point cloud it already sees.
            bev_feats = self.cross_attention(img_bev_feats, pts_bev_feats,
                                             obs_points=points)
        else:
            bev_feats = self.cross_attention(img_bev_feats, pts_bev_feats)
        end_time = time.time()
        bev_feats = bev_feats.permute(0, 1, 3, 2).contiguous()
        assert bev_feats.shape[2] == self.bev_h_
        assert bev_feats.shape[3] == self.bev_w_
        step5_time = end_time - start_time
        if (_eval_cache_key is not None and not self.training
                and feat_or_dict in (0, 1)):
            self._eval_frame_cache_put(_eval_cache_key,
                                       bev_feats.detach())

        if (curr_frame_supervision and self.proposal_layer_former is not None
                and self.use_props_supervision):
            bev_mask_logit_former = self.proposal_layer_former(bev_feats)
        else:
            bev_mask_logit_former = None
        rssm_kl = None
        rssm_recon_loss = None
        rssm_forecast_loss = None
        rssm_post_recon_loss = None
        rssm_prior_recon_loss = None
        rssm_prior_logstd_calib_loss = None
        rssm_prior_mu_align_loss = None
        rssm_strict_h1_loss = None
        rssm_strict_h1_feature_loss = None
        rssm_latent_loss = None
        rssm_stats = None
        if self.temporal_fusion is not None:
            # C1 arm (prereg docs/rssm_c_validity_update_prereg_20261012.md):
            # arms that declare ``accepts_obs_valid`` receive the *input* point
            # cloud of this frame and build their own GT-free validity mask.
            # The same sample-validity contract applies to every history and
            # current-frame RSSM forward; changing output features after an
            # unmasked loss would exclude the sample only partially.
            rssm_fusion_kwargs = _rssm_forward_kwargs(
                points, is_valid_mask, self.temporal_fusion)
            # A2-R hook: the ``anchor_slot`` readout arm broadcasts each class
            # logit over every anchor slot, so the fusion needs the detection
            # head's own ``num_anchors``. Bind it BEFORE any fusion forward --
            # the fusion raises rather than guessing, and a guess that differs
            # from ``cls_out_channels / num_classes`` would silently corrupt
            # the arm. Only ``anchor_slot`` reads the value; the default
            # ``per_class_slot`` arm keeps using the head's mapping table.
            self._bind_cls_readout_anchor_slots()
            # Legacy RSSMs return `kl` at index 2 and rely on the
            # reconstruction loss at index 1; the low-dim latent returns the
            # already-combined (KL + future) objective at index 2 instead.
            uses_latent_loss = getattr(
                self.temporal_fusion, 'latent_loss_is_primary', False)
            if rssm_deterministic is None:
                rssm_deterministic = not self.training
            if feat_or_dict == 0:
                # Prev frame: run RSSM to update internal h/z state
                bev_feats_cache = bev_feats
                if rssm_keep_pred_grad:
                    # Only BufferedPredictiveRSSMFusion understands the flag;
                    # passing it to any other fusion is a config bug.
                    if not getattr(self.temporal_fusion,
                                   'accepts_keep_pred_grad', False):
                        raise RuntimeError(
                            'rssm_keep_pred_grad=True requires a fusion that '
                            'declares accepts_keep_pred_grad '
                            '(BufferedPredictiveRSSMFusion); got %s'
                            % type(self.temporal_fusion).__name__)
                # keep_pred_grad must be passed CONDITIONALLY: the mainline
                # fusions' forward() has no such parameter, and an
                # unconditional kwarg would TypeError every non-buffered
                # config at the last burn-in frame.
                history_fusion_kwargs = dict(rssm_fusion_kwargs)
                if getattr(self.temporal_fusion, 'accepts_need_output',
                           False):
                    # History fusion outputs are discarded by the detector
                    # (except the CBM probe) and legacy reconstruction history
                    # losses; skip output_proj on every other history frame.
                    _history_need_output = (
                        bool(getattr(self.pts_bbox_head, 'use_cbm', False))
                        or (rssm_history_losses is not None
                            and getattr(self.temporal_fusion, 'forecast_cfg',
                                        None) is None))
                    history_fusion_kwargs['need_output'] = \
                        _history_need_output
                if rssm_keep_pred_grad:
                    history_fusion_kwargs['keep_pred_grad'] = True
                if rssm_future_write_target is not None:
                    if not getattr(self.temporal_fusion,
                                   'accepts_future_write', False):
                        raise RuntimeError(
                            'rssm_future_write_target requires a fusion with '
                            'future_write enabled')
                    history_fusion_kwargs['future_write_target'] = \
                        rssm_future_write_target
                # Per-frame history losses (§333 DreamerV1 alignment + 补遗 6):
                # the checkpointed bptt2 history path consumes THIS frame's
                # raw-radar targets inside the checkpoint (forecast for every
                # frame; posterior recon for every frame when enabled). Only
                # forecast-mode folded frames (detach_state=False) take this
                # route; the kwarg stays conditional like future_write_target.
                _forecast_history = (
                    self.training
                    and getattr(self.temporal_fusion, 'forecast_cfg', None)
                    is not None and not rssm_detach_state)
                if _forecast_history:
                    _tgt_shape = (len(points), 1, self.bev_h_, self.bev_w_)
                    if (getattr(self.temporal_fusion, 'posterior_occ_cfg',
                               None) is not None
                            or getattr(self.temporal_fusion, 'prior_occ_cfg',
                                       None) is not None):
                        _hist_vel_scale = getattr(
                            self.temporal_fusion, 'posterior_vel_scale',
                            getattr(self.temporal_fusion,
                                    'prior_vel_scale', 20.0))
                        _hist_rcs_scale = getattr(
                            self.temporal_fusion, 'posterior_rcs_scale',
                            getattr(self.temporal_fusion,
                                    'prior_rcs_scale', 1.0))
                        history_fusion_kwargs['frame_targets'] = \
                            self._build_radar_bev_targets(
                                points, _tgt_shape, bev_feats.device,
                                vel_scale=_hist_vel_scale,
                                rcs_scale=_hist_rcs_scale)
                    else:
                        history_fusion_kwargs['forecast_target'] = \
                            self._build_bev_occupancy(
                                points, _tgt_shape, bev_feats.device)
                fusion_out = self.temporal_fusion(
                    bev_feats, use_posterior=True,
                    deterministic=rssm_deterministic,
                    detach_state=rssm_detach_state,
                    **history_fusion_kwargs)
                bev_feats, rssm_recon = fusion_out[0], fusion_out[1]
                if uses_latent_loss:
                    rssm_latent_loss = fusion_out[2]
                else:
                    rssm_kl = fusion_out[2]
                rssm_stats = fusion_out[5]
                if _forecast_history:
                    # V1-style per-frame history terms from the checkpoint
                    # side channel: ('forecast_frame', forecast_t, kl_t,
                    # stats, post_recon_t). Forward values are real;
                    # gradients come back through the checkpoint recompute.
                    # The legacy block below must NOT run here: its
                    # per-sample KL views are deliberately cleared by the
                    # checkpoint branch.
                    if rssm_history_losses is not None:
                        _hkl = getattr(self.temporal_fusion,
                                       '_hist_frame_kl', None)
                        _hfc = getattr(self.temporal_fusion,
                                       '_hist_frame_forecast', None)
                        if _hkl is not None or _hfc is not None:
                            rssm_history_losses.append((
                                'forecast_frame', _hfc, _hkl,
                                getattr(self.temporal_fusion,
                                        '_hist_frame_kl_stats', None),
                                getattr(self.temporal_fusion,
                                        '_hist_frame_post', None),
                                getattr(self.temporal_fusion,
                                        '_hist_frame_prior', None)))
                elif rssm_history_losses is not None:
                    history_recon = None
                    history_kl = None
                    if not uses_latent_loss and rssm_recon is not None:
                        history_valid = (
                            is_valid_mask if is_valid_mask is not None
                            else bev_feats.new_ones(
                                (bev_feats.shape[0], ), dtype=torch.bool))
                        history_recon = _masked_sample_mse(
                            rssm_recon, bev_feats_cache, history_valid)
                        # Prefer the subclass' effective per-frame objective
                        # (including KL scaling and prediction terms) over a
                        # raw KL view, so history and current losses use the
                        # same definition.
                        history_loss_per_sample = getattr(
                            self.temporal_fusion,
                            '_last_latent_loss_per_sample', None)
                        if history_loss_per_sample is None:
                            history_loss_per_sample = getattr(
                                self.temporal_fusion,
                                '_last_kl_per_sample', None)
                        if history_loss_per_sample is None:
                            if not history_valid.all():
                                raise RuntimeError(
                                    'RSSM did not expose a per-sample history '
                                    'loss for a mixed-validity batch')
                            history_kl = rssm_kl
                        else:
                            history_kl = _masked_sample_mean(
                                history_loss_per_sample, history_valid)
                    history_loss = _make_rssm_history_loss(
                        uses_latent_loss, rssm_latent_loss,
                        history_recon, history_kl)
                    if history_loss is not None:
                        rssm_history_losses.append(
                            history_loss + (rssm_stats,))
            else:
                # Curr frame: full RSSM forward with gradients + losses
                bev_feats_cache = bev_feats
                self._last_aligned_prior_evidence = None
                # Capture pre-current history state for the opt-in strict
                # history/prior consumer (no current-feat content is read by
                # that branch; it uses identity transition alignment).
                _h_prev_consumer = getattr(
                    self.temporal_fusion, 'h_state', None)
                _z_prev_consumer = getattr(
                    self.temporal_fusion, 'z_state', None)
                fusion_out = self.temporal_fusion(
                    bev_feats, use_posterior=True,
                    deterministic=rssm_deterministic, **rssm_fusion_kwargs)
                bev_feats, rssm_recon = fusion_out[0], fusion_out[1]
                _z_post_for_h1 = None
                if getattr(self.temporal_fusion,
                           'strict_history_h1_use_posterior_mu', True):
                    _z_post_for_h1 = getattr(
                        self.temporal_fusion, '_last_aligned_post_mu', None)
                if _z_post_for_h1 is None:
                    _z_post_for_h1 = (fusion_out[4]
                                      if len(fusion_out) > 4 else None)
                if getattr(self.temporal_fusion, 'history_consumer_enabled',
                           False):
                    _hist_res = self.temporal_fusion.strict_history_residual(
                        _h_prev_consumer, _z_prev_consumer, bev_feats_cache)
                    if _hist_res is not None:
                        if is_valid_mask is not None:
                            # Invalid-history samples fall back to the current
                            # observation feature below; do not inject the
                            # history residual into that fallback path.
                            _hist_res = _hist_res * is_valid_mask.to(
                                device=_hist_res.device,
                                dtype=_hist_res.dtype).reshape(-1, 1, 1, 1)
                        # zero-init gate: exact identity at initialization;
                        # detection gradients then train the gate -> prior.
                        bev_feats = bev_feats + _hist_res
                    _hist_stats = getattr(
                        self.temporal_fusion,
                        '_last_history_consumer_stats', None)
                    if _hist_stats is None:
                        # DDP requires every rank to emit identical log keys;
                        # preserve the history diagnostic keys on batches with
                        # no usable history state (values are zero).
                        _hist_dev = (bev_feats_cache.device
                                     if torch.is_tensor(bev_feats_cache)
                                     else 'cpu')
                        _hist_stats = {
                            's_raw_norm': torch.zeros(
                                (), device=_hist_dev),
                            's_norm_norm': torch.zeros(
                                (), device=_hist_dev),
                            'gate_abs_mean': torch.zeros(
                                (), device=_hist_dev),
                            'gate_abs_max': torch.zeros(
                                (), device=_hist_dev),
                            'gate_saturated_ratio': torch.zeros(
                                (), device=_hist_dev),
                            'gate_active_ratio': torch.zeros(
                                (), device=_hist_dev),
                            'residual_norm': torch.zeros(
                                (), device=_hist_dev),
                        }
                        self.temporal_fusion._last_history_consumer_stats = \
                            _hist_stats
                    self._last_history_consumer_stats = _hist_stats
                if getattr(self.temporal_fusion,
                           'aligned_prior_consumer_enabled', False):
                    _ap_out = self.temporal_fusion.aligned_prior_output()
                    if _ap_out is not None:
                        if is_valid_mask is not None:
                            # SGCB prior evidence is a history/prior side
                            # channel; zero it for invalid-history samples so
                            # the detection head does not consume a prior
                            # decoded from a reset/unreliable state.
                            _ap_out = _ap_out * is_valid_mask.to(
                                device=_ap_out.device,
                                dtype=_ap_out.dtype).reshape(-1, 1, 1, 1)
                        if getattr(self.temporal_fusion,
                                   'aligned_prior_consumer_mode',
                                   '') == 'bev_residual':
                            bev_feats = bev_feats + _ap_out
                            self._last_aligned_prior_evidence = None
                        else:
                            self._last_aligned_prior_evidence = _ap_out
                if uses_latent_loss:
                    rssm_latent_loss = fusion_out[2]
                else:
                    rssm_kl = fusion_out[2]
                rssm_stats = fusion_out[5]
                if (self.training and getattr(
                        self.temporal_fusion, 'prior_mu_align_weight',
                        0.0) > 0.0):
                    rssm_prior_mu_align_loss = getattr(
                        self.temporal_fusion,
                        '_last_prior_mu_align_loss', None)
                # is_valid_mask here is the last-history-frame validity.
                # Detection still uses the current observation for every
                # sample (the feature fallback below handles invalid
                # history), but RSSM aux losses must not be trained on the
                # invalid-history state.
                _curr_valid = None
                if is_valid_mask is not None:
                    _curr_valid = is_valid_mask.to(
                        device=bev_feats.device, dtype=torch.bool).reshape(-1)
                    if _curr_valid.numel() != bev_feats.shape[0]:
                        raise ValueError(
                            'is_valid_mask must have one entry per sample: '
                            f'{tuple(_curr_valid.shape)} vs '
                            f'{bev_feats.shape[0]}')
                    if bool(_curr_valid.all()):
                        _curr_valid = None
                if self.training and rssm_recon is not None:
                    if _curr_valid is None:
                        rssm_recon_loss = F.mse_loss(rssm_recon, bev_feats_cache)
                    elif bool(_curr_valid.any()):
                        rssm_recon_loss = _masked_sample_mse(
                            rssm_recon, bev_feats_cache, _curr_valid)
                    else:
                        rssm_recon_loss = rssm_recon.sum() * 0.0
                # option-b grounded forecast: predict THIS frame's radar BEV
                # occupancy from the previous state (h_{t-1}, computed inside
                # the fusion forward before alignment). Current frame only --
                # bptt2 keeps h_{t-1} in-graph so the gradient still traverses
                # the transition rollout to train dynamics.
                if self.training and getattr(self.temporal_fusion,
                                             'forecast_cfg', None) is not None:
                    _pred_occ = getattr(self.temporal_fusion, '_pred_occ', None)
                    if _pred_occ is not None:
                        _occ_tgt = self._build_bev_occupancy(
                            points, _pred_occ.shape, _pred_occ.device)
                        self._last_forecast_occ_target = _occ_tgt
                        if _curr_valid is None:
                            rssm_forecast_loss = \
                                self.temporal_fusion.forecast_loss(
                                    _pred_occ, _occ_tgt)
                        elif bool(_curr_valid.any()):
                            rssm_forecast_loss = \
                                self.temporal_fusion.forecast_loss(
                                    _pred_occ[_curr_valid],
                                    _occ_tgt[_curr_valid])
                        else:
                            rssm_forecast_loss = _pred_occ.sum() * 0.0
                # grounded posterior recon (§333 补遗 6): 4ch raw-radar
                # targets (occ BCE + velocity/z/RCS masked L1) scored on the
                # posterior (h_t, z_t) decode -- current frame only
                _shared_radar_targets = None
                _shared_radar_targets_key = None
                if self.training and getattr(self.temporal_fusion,
                                             'posterior_occ_cfg', None) is not None:
                    _post_logits = getattr(self.temporal_fusion,
                                           '_post_recon_logits', None)
                    if _post_logits is not None:
                        _post_target_key = (
                            tuple(_post_logits.shape), _post_logits.device,
                            float(self.temporal_fusion.posterior_vel_scale),
                            float(self.temporal_fusion.posterior_rcs_scale))
                        _post_targets = self._build_radar_bev_targets(
                            points, _post_logits.shape, _post_logits.device,
                            vel_scale=self.temporal_fusion.posterior_vel_scale,
                            rcs_scale=self.temporal_fusion.posterior_rcs_scale)
                        _shared_radar_targets = _post_targets
                        _shared_radar_targets_key = _post_target_key
                        (_po_occ, _po_vel, _po_z, _po_rcs,
                         _po_mask) = _post_targets
                        if _curr_valid is None:
                            rssm_post_recon_loss = \
                                self.temporal_fusion.posterior_occ_loss(
                                    _post_logits, _po_occ, _po_vel, _po_z,
                                    _po_rcs, _po_mask)
                        elif bool(_curr_valid.any()):
                            rssm_post_recon_loss = \
                                self.temporal_fusion.posterior_occ_loss(
                                    _post_logits[_curr_valid],
                                    _po_occ[_curr_valid],
                                    _po_vel[_curr_valid],
                                    _po_z[_curr_valid],
                                    _po_rcs[_curr_valid],
                                    _po_mask[_curr_valid])
                        else:
                            rssm_post_recon_loss = _post_logits.sum() * 0.0
                # grounded prior recon: 4ch raw-radar targets scored on the
                # strict history prior (h_t, mu_p), never posterior/encoder.
                if self.training and getattr(self.temporal_fusion,
                                             'prior_occ_cfg', None) is not None:
                    _prior_logits = getattr(self.temporal_fusion,
                                            '_prior_recon_logits', None)
                    if _prior_logits is not None:
                        _prior_target_key = (
                            tuple(_prior_logits.shape), _prior_logits.device,
                            float(self.temporal_fusion.prior_vel_scale),
                            float(self.temporal_fusion.prior_rcs_scale))
                        if (_shared_radar_targets is not None
                                and _shared_radar_targets_key ==
                                _prior_target_key):
                            # Same points/shape/device/scales as posterior
                            # targets: build once, consume identically.
                            (_pr_occ, _pr_vel, _pr_z, _pr_rcs,
                             _pr_mask) = _shared_radar_targets
                        else:
                            (_pr_occ, _pr_vel, _pr_z, _pr_rcs,
                             _pr_mask) = self._build_radar_bev_targets(
                                points, _prior_logits.shape,
                                _prior_logits.device,
                                vel_scale=self.temporal_fusion.prior_vel_scale,
                                rcs_scale=self.temporal_fusion.prior_rcs_scale)
                        _lp = getattr(
                            self.temporal_fusion, '_prior_recon_logstd', None)
                        _lp_calib = getattr(
                            self.temporal_fusion,
                            '_prior_recon_logstd_calib', None)
                        _lq = getattr(
                            self.temporal_fusion, '_posterior_recon_logstd',
                            None)
                        if _curr_valid is None:
                            rssm_prior_recon_loss = \
                                self.temporal_fusion.prior_occ_loss(
                                    _prior_logits, _pr_occ, _pr_vel, _pr_z,
                                    _pr_rcs, _pr_mask,
                                    logstd_p=_lp, logstd_q=_lq)
                        elif bool(_curr_valid.any()):
                            rssm_prior_recon_loss = \
                                self.temporal_fusion.prior_occ_loss(
                                    _prior_logits[_curr_valid],
                                    _pr_occ[_curr_valid],
                                    _pr_vel[_curr_valid],
                                    _pr_z[_curr_valid],
                                    _pr_rcs[_curr_valid],
                                    _pr_mask[_curr_valid],
                                    logstd_p=(_lp[_curr_valid]
                                              if _lp is not None else None),
                                    logstd_q=(_lq[_curr_valid]
                                              if _lq is not None else None))
                        else:
                            rssm_prior_recon_loss = \
                                _prior_logits.sum() * 0.0
                        if (getattr(self.temporal_fusion,
                                    'prior_logstd_calib_weight',
                                    0.0) > 0.0):
                            if _lp is None:
                                rssm_prior_logstd_calib_loss = \
                                    _prior_logits.sum() * 0.0
                            elif _curr_valid is None:
                                _calib_lp = (_lp_calib
                                             if _lp_calib is not None
                                             else _lp)
                                rssm_prior_logstd_calib_loss = \
                                    self.temporal_fusion.\
                                    prior_logstd_calib_loss(_calib_lp)
                            elif bool(_curr_valid.any()):
                                _calib_lp = (_lp_calib
                                             if _lp_calib is not None
                                             else _lp)
                                rssm_prior_logstd_calib_loss = \
                                    self.temporal_fusion.\
                                    prior_logstd_calib_loss(
                                        _calib_lp[_curr_valid])
                            else:
                                rssm_prior_logstd_calib_loss = \
                                    _prior_logits.sum() * 0.0
                        if (self.training
                                and (getattr(
                                    self.temporal_fusion,
                                    'strict_history_h1_weight', 0.0) > 0.0
                                     or getattr(
                                    self.temporal_fusion,
                                    'strict_history_h1_feature_weight',
                                    0.0) > 0.0)
                                and _h_prev_consumer is not None
                                and _z_prev_consumer is not None):
                            (rssm_strict_h1_loss,
                             rssm_strict_h1_feature_loss) = \
                                self.temporal_fusion.strict_history_h1_total_loss(
                                    _h_prev_consumer, _z_prev_consumer,
                                    (_pr_occ, _pr_vel, _pr_z, _pr_rcs,
                                     _pr_mask),
                                    z_post=_z_post_for_h1,
                                    valid_mask=_curr_valid)
                if is_valid_mask is not None:
                    is_valid_mask_dev = is_valid_mask.to(bev_feats.device)
                    mask_expanded = is_valid_mask_dev[:, None, None, None]
                    bev_feats = torch.where(mask_expanded, bev_feats, bev_feats_cache)

        if feat_or_dict == 0:
            # CBM (me_rssm/cbm) history-frame probe DATA stash: the memory
            # probe itself runs at the history-loop call sites (which know
            # the frame index and enforce cbm_probe_frames 'last'|'all'),
            # but only this branch has the radar occupancy source and the
            # fusion's freshly published aligned states in scope. Purely
            # gated by use_cbm -- every other config returns exactly as
            # before. The head input layout is the fusion output transposed
            # (the non-LACA pts_feats path); for LACA configs that is the
            # frozen v1 approximation documented in cbm_observe.
            if getattr(self.pts_bbox_head, 'use_cbm', False):
                _cbm_aligned = getattr(self.temporal_fusion,
                                       '_sgcb_aligned', None)
                if _cbm_aligned is None:
                    raise RuntimeError(
                        'pts_bbox_head cbm=True requires '
                        'publish_aligned_states=True on the temporal '
                        'fusion (the memory pools the published aligned '
                        'h/z states); got %s'
                        % type(self.temporal_fusion).__name__)
                self._cbm_frame_bev = bev_feats.permute(0, 1, 3, 2)
                self._cbm_frame_ctx = dict(
                    h=_cbm_aligned[0].detach(),
                    z=_cbm_aligned[1].detach(),
                    radar_occ=pts_bev_feats.detach().abs().mean(
                        dim=1, keepdim=True))
            return bev_feats
        # SGCB context injection (me_rssm/sgcb): current frame only, after
        # temporal fusion and before the box head runs. The aligned RSSM
        # states published by MotionAlignedRSSMFusion plus a detached radar
        # occupancy channel are handed to SGCBAnchor3DHead. The SGCB refiner
        # keeps the detached aligned-history states; the optional
        # class-agnostic existence head additionally receives the current
        # posterior h_t/z_t (``h_cur``/``z_cur``) so its objectness loss can
        # train the RSSM. use_sgcb=False (every other config) -> zero
        # behaviour change.
        if getattr(self.pts_bbox_head, 'use_sgcb',
                   False) and self.temporal_fusion is not None:
            _sgcb_aligned = getattr(self.temporal_fusion, '_sgcb_aligned',
                                    None)
            if _sgcb_aligned is not None:
                _h_cur = _z_cur = None
                if fusion_out is not None and len(fusion_out) > 4:
                    _h_cur, _z_cur = fusion_out[3], fusion_out[4]
                _sgcb_ctx = dict(
                    h=_sgcb_aligned[0].detach(),
                    z=_sgcb_aligned[1].detach(),
                    h_cur=_h_cur,
                    z_cur=_z_cur,
                    radar_occ=pts_bev_feats.detach().abs().mean(
                        dim=1, keepdim=True))
                # CanvasDynamics hook: the fusion publishes h_c^post.detach()
                # as ``_sgcb_canvas`` when its canvas branch is enabled; the
                # key is simply absent for every other fusion/config.
                _sgcb_canvas = getattr(self.temporal_fusion, '_sgcb_canvas',
                                       None)
                if _sgcb_canvas is not None:
                    _sgcb_ctx['canvas_ctx'] = _sgcb_canvas.detach()
                _ap_ev = getattr(self, '_last_aligned_prior_evidence', None)
                if _ap_ev is not None:
                    _sgcb_ctx['prior_evidence'] = _ap_ev
                self.pts_bbox_head.set_sgcb_ctx(_sgcb_ctx)
        if self.backward_projection is not None and self.lift_method == 'LSS':
            bev_mask = torch.ones((B, 1, self.bev_h_, self.bev_w_), dtype=torch.bool).to(img.device)
            search_img_feats = img_feats[index]
            if self.backward_use_pv_logits:
                if rangeview_logit_sigmoid is None:
                    raise RuntimeError(
                        'backward_use_pv_logits=True requires a current-frame '
                        'range-view foreground logit; enable mask supervision '
                        'instead of silently using unmasked image features.')
                search_img_feats = search_img_feats * rangeview_logit_sigmoid
            search_img_feats = search_img_feats.unsqueeze(1)
            depth_dist = torch.full(depth.shape, 1.0 / depth.shape[1]).to(
                context.device) if not self.backward_use_depth_prob else depth
            start_time = time.time()
            bev_feats_refined = self.backward_projection(
                imgs=img,
                mlvl_feats=[search_img_feats],
                proposal=bev_mask,
                cam_params=cam_params_list,
                lss_bev=bev_feats,
                img_metas=img_metas,
                mlvl_dpt_dists=[depth_dist.unsqueeze(1)],
                backward_bev_mask_logit=torch.zeros_like(bev_feats).to(context.device))
            end_time = time.time()
            bev_feats_refined = bev_feats_refined.permute(0, 2, 1).view(B, self.img_channels, self.bev_h_,
                                                                        self.bev_w_).contiguous()
        else:
            bev_feats_refined = bev_feats
        step6_time = end_time - start_time
        if (curr_frame_supervision and self.proposal_layer_latter is not None
                and self.use_props_supervision):
            bev_mask_logit_latter = self.proposal_layer_latter(bev_feats_refined)
        else:
            bev_mask_logit_latter = None
        bev_mask_logit = {'former': bev_mask_logit_former, 'latter': bev_mask_logit_latter}
        bev_feats_refined = bev_feats_refined.permute(0, 1, 3, 2).contiguous()
        # Candidate A hooks (docs/rssm_candidate_A_prereg_20261010.md §4). Both
        # stay None for every existing config: the fusion only answers
        # `pending_semantic_loss` / `detection_cls_logit_residual` when the
        # semantic supervision and the class-logit readout are switched on.
        rssm_cls_logit_residual = None
        rssm_semantic_loss = None
        rssm_future_write_loss = None
        rssm_future_write_stats = None
        if feat_or_dict == 1 and self.temporal_fusion is not None:
            if getattr(self.temporal_fusion, 'accepts_future_write', False):
                # n3-v3: combine the bilateral edge losses accumulated on the
                # history frames (normalized weights, old 1 : recent 2).
                rssm_future_write_loss, rssm_future_write_stats = (
                    self.temporal_fusion.pop_pending_future_write())
            rssm_semantic_loss = getattr(
                self.temporal_fusion, 'pending_semantic_loss', None)
            prepare = getattr(
                self.temporal_fusion, 'detection_cls_logit_residual', None)
            if prepare is not None:
                # The fusion owns the latent-grid convention and applies the
                # same transposition that `pts_feats` got above; the validity
                # mask mirrors the `bev_feats` fallback above so an unreliable
                # sample also gets an all-zero class residual.
                rssm_cls_logit_residual = prepare(is_valid_mask)
        if feat_or_dict != 1:
            self._highres_radar_scatter = None
            self._native_pts_levels = None
        step_all_time = step1_time + step2_time + step3_time + step4_time + step5_time + step6_time
        self.recording_fps(step_all_time)

        return dict(img_feats=img_feats,
                    # Explicit frozen-observer interface; no persistent hook/cache.
                    reader_lidar2img=final_lidar2img,
                    pts_feats=[bev_feats_refined],
                    aux_feats_point=[pts_bev_feats],
                    aux_feats_image=[img_bev_feats],
                    pd_depths=depth,
                    gt_depths=gt_depths,
                    rd_depths=radar_depth,
                    gt_bev_mask=gt_bev_mask,
                    bev_mask_logit=bev_mask_logit,
                    bbox_Mask=bbox_Mask,
                    segmentation=segmentation,
                    rangeview_logit=rangeview_logit,
                    depth_comple=depth_comple,
                    precise_depth=precise_depth,
                    rssm_kl=rssm_kl,
                    rssm_recon_loss=rssm_recon_loss,
                    rssm_forecast_loss=rssm_forecast_loss,
                    rssm_post_recon_loss=rssm_post_recon_loss,
                    rssm_prior_recon_loss=rssm_prior_recon_loss,
                    rssm_prior_logstd_calib_loss=(
                        rssm_prior_logstd_calib_loss),
                    rssm_prior_mu_align_loss=(
                        rssm_prior_mu_align_loss),
                    rssm_strict_h1_loss=rssm_strict_h1_loss,
                    rssm_strict_h1_feature_loss=rssm_strict_h1_feature_loss,
                    rssm_latent_loss=rssm_latent_loss,
                    rssm_stats=rssm_stats,
                    rssm_cls_logit_residual=rssm_cls_logit_residual,
                    rssm_semantic_loss=rssm_semantic_loss,
                    rssm_future_write_loss=rssm_future_write_loss,
                    rssm_future_write_stats=rssm_future_write_stats)

    def voxelpainting_depth_aware(self, context, pv_logits, depth_logits, points, lidar2img, temperature=1.0):
        B, _, H, W = pv_logits.shape
        device = lidar2img.device
        cam_depth_range = self.grid_config['dbound']
        painted_points = []
        bev_h, bev_w = self.bev_h_, self.bev_w_
        bev_x_min, bev_y_min, bev_z_min, bev_x_max, bev_y_max, bev_z_max = self.point_cloud_range
        context = context * temperature  # enlarge

        for i in range(B):
            # preparation
            pts = points[i][:, :3]
            pts_hom = torch.cat((pts, torch.ones((pts.shape[0], 1), device=device)), dim=1)  # (N, 4)
            img_pts = torch.matmul(lidar2img[i], pts_hom.t()).t()  # (N, 4)
            img_pts[:, :2] = img_pts[:, :2] / img_pts[:, 2:3]
            depth_values = img_pts[:, 2]

            valid_mask = (img_pts[:, 0] >= 0) & (img_pts[:, 0] < W) & (img_pts[:, 1] >= 0) & (img_pts[:, 1] < H)
            img_pts_int = img_pts[:, :2].long()

            # Initialize the feature tensor with zeros,
            context_features = torch.zeros((pts.shape[0], context.shape[1] + self.pts_dim), device=device,
                                           dtype=context.dtype)
            pts_norm = (pts - torch.tensor([bev_x_min, bev_y_min, bev_z_min], device=device)) \
                       / torch.tensor([bev_x_max - bev_x_min, bev_y_max - bev_y_min, bev_z_max - bev_z_min],
                                      device=device)
            # context_features[:, :3] = pts_norm
            context_features[:, :3] = pts  # keep same as radar points

            # begin valid point decorated
            valid_img_pts_int = img_pts_int[valid_mask]
            valid_depth_values = depth_values[valid_mask]
            # for grid sample for sub pixel
            valid_img_pts_norm = img_pts[:, :2][valid_mask].clone()
            valid_img_pts_norm[:, 0] = (valid_img_pts_norm[:, 0] / (W - 1)) * 2 - 1
            valid_img_pts_norm[:, 1] = (valid_img_pts_norm[:, 1] / (H - 1)) * 2 - 1

            # Extract context features for valid image points
            if self.dataset_type == 'VoD':
                valid_context_features = F.grid_sample(context[i].unsqueeze(0),
                                                       valid_img_pts_norm.unsqueeze(0).unsqueeze(1), align_corners=True)
                valid_context_features = valid_context_features.squeeze(0).squeeze(1).permute(1, 0)  # (num_points, C)
            if self.dataset_type == 'TJ4D':
                valid_context_features = context[i, :, valid_img_pts_int[:, 1], valid_img_pts_int[:, 0]]
                valid_context_features = valid_context_features.permute(1, 0)  # (num_points, C)

            # Get corresponding depth_logits & Weight context_features using the log-transformed depth probabilities
            if self.painting_use_depth_prob:
                depth_probs = depth_logits[i, :, valid_img_pts_int[:, 1], valid_img_pts_int[:, 0]]
                if self.dataset_type == 'VoD': power_exponent = 1
                if self.dataset_type == 'TJ4D': power_exponent = 2
                power_depth_probs = depth_probs ** power_exponent
                power_depth_probs /= power_depth_probs.sum(dim=0, keepdim=True)  # Normalize
                depth_probs = power_depth_probs
                if self.dataset_type == 'VoD':
                    depth_indices = ((valid_depth_values - cam_depth_range[0]) / cam_depth_range[2])
                    lower_indices = torch.floor(depth_indices).long()
                    upper_indices = torch.ceil(depth_indices).long()
                    lower_indices = torch.clamp(lower_indices, 0, depth_probs.shape[0] - 1)
                    upper_indices = torch.clamp(upper_indices, 0, depth_probs.shape[0] - 1)
                    upper_weight = depth_indices - lower_indices.float()
                    lower_weight = 1 - upper_weight
                    lower_prob_values = depth_probs[lower_indices, range(lower_indices.shape[0])]
                    upper_prob_values = depth_probs[upper_indices, range(upper_indices.shape[0])]
                    depth_prob_values = lower_weight * lower_prob_values + upper_weight * upper_prob_values
                if self.dataset_type == 'TJ4D':
                    depth_indices = ((valid_depth_values - cam_depth_range[0]) / cam_depth_range[2]).long()
                    depth_indices = torch.clamp(depth_indices, 0, depth_probs.shape[0] - 1)
                    depth_prob_values = depth_probs[depth_indices, torch.arange(depth_indices.shape[0], device=device)]
                # re-weight decorated features
                valid_context_features = valid_context_features * depth_prob_values.unsqueeze(1)

            # Assign the computed features to the correct positions
            indices = torch.nonzero(valid_mask).squeeze(1).to(device)
            add_feature = torch.cat(
                (torch.zeros((indices.size(0), self.pts_dim), device=device), valid_context_features), dim=1)
            context_features.index_add_(0, indices, add_feature)
            painted_points.append(context_features)

        return painted_points

    # train and evaluating process
    @staticmethod
    def _create_low_res_gt_depth(gt_depths_tensor, target_h, target_w):
        if gt_depths_tensor.shape[0] != 1:
            gt_depths_tensor = gt_depths_tensor[:1]

        device = gt_depths_tensor.device
        gt_depth_map = gt_depths_tensor.squeeze()
        source_h, source_w = gt_depth_map.shape

        valid_mask = gt_depth_map > 0
        ys, xs = torch.where(valid_mask)
        depth_values = gt_depth_map[valid_mask]

        if len(depth_values) == 0:
            return torch.zeros((1, 1, target_h, target_w), device=device)

        scale_h = target_h / source_h
        scale_w = target_w / source_w

        target_ys = (ys * scale_h).long().clamp(0, target_h - 1)
        target_xs = (xs * scale_w).long().clamp(0, target_w - 1)
        sorted_indices = torch.argsort(depth_values, descending=True)
        depth_values_sorted = depth_values[sorted_indices]
        target_ys_sorted = target_ys[sorted_indices]
        target_xs_sorted = target_xs[sorted_indices]

        low_res_gt_map = torch.zeros((target_h, target_w), device=device)
        low_res_gt_map[target_ys_sorted, target_xs_sorted] = depth_values_sorted

        return low_res_gt_map.unsqueeze(0).unsqueeze(0)

    def forward_test(self, points, img_metas, img=None, **kwargs):
        """Test forward with batch support.

        ``Base3DDetector.forward_test`` infers the number of test-time
        augmentations from ``len(points)``.  For this detector every sample is
        a sequence of frames, so without TTA the collated batch already gives
        ``len(points) == batch_size`` and batch>1 was mis-routed to
        ``aug_test``.  Here the augmentation axis is derived from
        ``img_metas``: for a non-TTA batch it is always a list of per-sample
        frame lists, whereas a genuine TTA input nests one more level
        (``img_metas[0][0]`` is itself a list).
        """
        if hasattr(img_metas, 'data'):
            img_metas = img_metas.data
        if img_metas and not isinstance(img_metas[0], list):
            img_metas = [img_metas]

        inner = img_metas[0][0] if img_metas and img_metas[0] else None
        if isinstance(inner, list):
            # genuine test-time augmentation: outer axis is the aug axis
            return self.aug_test(points, img_metas, img, **kwargs)
        return self.simple_test(points, img_metas, img, **kwargs)

    def simple_test(self,
                    points,
                    img_metas,
                    img=None,
                    rescale=False,
                    gt_bboxes_3d=None,
                    gt_labels_3d=None,
                    gt_labels=None,
                    gt_bboxes=None, return_box_query_inputs=False, **kwargs):
        """Test function without augmentaiton.

        Layout: points is list[B] of per-sample frame lists; img is
        [B, N, C, H, W]; img_metas is list[B] of length-N per-frame meta
        lists; gt is list[B] of length-N per-frame GT.  B=1 and B>1 are
        handled by the same indexing, so batch size cannot change results.
        """
        if (gt_bboxes_3d is None) != (gt_labels_3d is None):
            raise ValueError(
                'gt_bboxes_3d and gt_labels_3d must be provided together')
        if (gt_bboxes is None) != (gt_labels is None):
            raise ValueError(
                'gt_bboxes and gt_labels must be provided together')
        outs_pts = None

        # Normalise to instance-major: points[B][N], img[B, N, C, H, W],
        # img_metas[B][N], gt[B][N].  Callers that bypass MMDataParallel (and
        # therefore the collate/scatter unwrapping) hand in single-instance
        # frame-major inputs; wrap those instead of guessing from tensor dims.
        if hasattr(img_metas, 'data'):
            img_metas = img_metas.data
        if img_metas and not isinstance(img_metas[0], list):
            img_metas = [img_metas]
        if points and not isinstance(points[0], (list, tuple)):
            points = [points]
        if img is not None and img.dim() == 4:
            img = img.unsqueeze(0)
        if gt_bboxes_3d is not None and gt_bboxes_3d and \
                not isinstance(gt_bboxes_3d[0], (list, tuple)):
            gt_bboxes_3d = [gt_bboxes_3d]
        if gt_labels_3d is not None and gt_labels_3d and \
                not isinstance(gt_labels_3d[0], (list, tuple)):
            gt_labels_3d = [gt_labels_3d]
        if gt_labels is not None and gt_labels and \
                not isinstance(gt_labels[0], (list, tuple)):
            gt_labels = [gt_labels]
        if gt_bboxes is not None and gt_bboxes and \
                not isinstance(gt_bboxes[0], (list, tuple)):
            gt_bboxes = [gt_bboxes]

        N = self.seq_len
        B = len(img_metas)
        for name, gt in (
                ('gt_bboxes_3d', gt_bboxes_3d),
                ('gt_labels_3d', gt_labels_3d),
                ('gt_bboxes', gt_bboxes),
                ('gt_labels', gt_labels)):
            if gt is None:
                continue
            if len(gt) != B:
                raise ValueError(
                    f'{name} must have one item per image: expected {B}, '
                    f'got {len(gt)}')
            if any(len(sample_gt) != N for sample_gt in gt):
                raise ValueError(
                    f'{name} must have seq_len={N} frames per image')
        for box_name, label_name, boxes, labels in (
                ('gt_bboxes_3d', 'gt_labels_3d', gt_bboxes_3d,
                 gt_labels_3d),
                ('gt_bboxes', 'gt_labels', gt_bboxes, gt_labels)):
            if boxes is None:
                continue
            for image_idx, (image_boxes, image_labels) in enumerate(
                    zip(boxes, labels)):
                for frame_idx, (frame_boxes, frame_labels) in enumerate(
                        zip(image_boxes, image_labels)):
                    if len(frame_boxes) != len(frame_labels):
                        raise ValueError(
                            f'{box_name} and {label_name} count mismatch at '
                            f'image {image_idx}, frame {frame_idx}: '
                            f'{len(frame_boxes)} vs {len(frame_labels)}')
        # frame-major slicing, same convention as forward_train: frame_points[t]
        # is the per-sample list for frame t, frame_img[t] is [B, C, H, W].
        frame_points = [[p[t] for p in points] for t in range(N)]
        frame_img = [img[:, t, ...] for t in range(N)] if img.dim() == 5 else \
            [img[t, ...] for t in range(N)]
        frame_img_metas = [[meta[t] for meta in img_metas] for t in range(N)]
        frame_valid = [torch.tensor([meta[t]['is_prev_frame_valid'] for meta in img_metas],
                                    device=img.device) for t in range(N)]

        # Current-frame GT (frame N-1), per batch sample
        gt_bboxes_3d = [gt[N - 1] for gt in gt_bboxes_3d] if gt_bboxes_3d is not None else None
        gt_labels_3d = [gt[N - 1] for gt in gt_labels_3d] if gt_labels_3d is not None else None
        gt_labels = [gt[N - 1] for gt in gt_labels] if gt_labels is not None else None
        gt_bboxes = [gt[N - 1] for gt in gt_bboxes] if gt_bboxes is not None else None

        if self.temporal_fusion is not None:
            self.temporal_fusion.reset_state()
        # CBM (me_rssm/cbm): reset the candidate memory at the sample
        # boundary, same lifecycle as the RSSM state (eval path).
        if getattr(self.pts_bbox_head, 'use_cbm', False):
            self.pts_bbox_head.cbm_memory.reset()
        if self.temporal_fusion is not None:
            for t in range(N - 1):
                valid_t = frame_valid[t]
                if valid_t.any():
                    with torch.no_grad():
                        self.extract_feat(frame_points[t], frame_img[t], frame_img_metas[t],
                                          is_valid_mask=valid_t, feat_or_dict=0,
                                          curr_frame_supervision=False)
                    # CBM (me_rssm/cbm) history-frame memory probe (same
                    # 'last' | 'all' semantics as the training path).
                    self._cbm_observe_history_frame(t, valid_t)
                if (~valid_t).any():
                    self.temporal_fusion.reset_for_samples(~valid_t)
                    # CBM (me_rssm/cbm): samples with an invalid history
                    # frame lose their memory (same semantics as the
                    # fusion's per-sample state reset).
                    if getattr(self.pts_bbox_head, 'use_cbm', False):
                        self.pts_bbox_head.cbm_memory.reset_samples(
                            ~valid_t)

        if gt_bboxes_3d is not None:
            for i in range(len(frame_img_metas[N - 1])):
                if gt_labels is not None:
                    frame_img_metas[N - 1][i]['gt_labels'] = gt_labels[i]
                if gt_bboxes is not None:
                    frame_img_metas[N - 1][i]['gt_bboxes'] = HorizontalBoxes(gt_bboxes[i], in_mode='xyxy')
                frame_img_metas[N - 1][i]['gt_bboxes_3d'] = gt_bboxes_3d[i].to(gt_labels_3d[i].device)
                frame_img_metas[N - 1][i]['gt_labels_3d'] = gt_labels_3d[i]

        last_hist_valid = frame_valid[N - 2] if N >= 2 else torch.ones(
            len(frame_img_metas[N - 1]), dtype=torch.bool, device=frame_img[N - 1].device)
        feature_dict = self.extract_feat(frame_points[N - 1], img=frame_img[N - 1], img_metas=frame_img_metas[N - 1],
                                           is_valid_mask=last_hist_valid, feat_or_dict=1)
        img_feats = feature_dict['img_feats']
        pts_feats = feature_dict['pts_feats']
        # Candidate A: the class-logit readout must be applied at inference too
        # (the validation path uses the posterior mean, exactly like the
        # baseline). Set fresh on every step, so no stale residual can leak.
        self._rssm_cls_logit_residual = feature_dict.get(
            'rssm_cls_logit_residual')
        precise_depth = feature_dict.get('precise_depth')
        instance_features_test = None
        instance_rois_test = None
        pred_masks_test_logits = None
        det_labels_test = None
        det_scores_test = None
        sampling_results_test = None

        if (self.with_rpn and self.with_roi_head
                and self.img_roi_head.with_mask
                and self.igdr_fusion is not None):

            if hasattr(self.img_roi_head, 'simple_test_with_intermediate'):

                img_feats_list = list(img_feats) if isinstance(img_feats, (tuple, list)) else [img_feats]
                cur_img_metas = frame_img_metas[self.seq_len - 1]  # single-frame metas for the 2D branch
                proposal_list_2d = self.img_rpn_head.simple_test_rpn(img_feats_list, cur_img_metas)

                bbox_results_2d, mask_results_2d, intermediate_2d = \
                    self.img_roi_head.simple_test_with_intermediate(
                        img_feats_list, proposal_list_2d, cur_img_metas, rescale=rescale, return_intermediate=True
                    )

                if intermediate_2d is not None:
                    instance_features_test = intermediate_2d.get('instance_features')
                    pred_masks_test_logits = intermediate_2d.get('pred_masks_logits')
                    instance_rois_test = intermediate_2d.get('rois')  # RoIs used for mask
                    det_labels_test = intermediate_2d.get('det_labels')  # Corresponding labels
                    det_scores_test = intermediate_2d.get('det_scores')
                    indexed_pred_masks = None
                    if pred_masks_test_logits is not None and det_labels_test is not None:
                        if pred_masks_test_logits.shape[0] == det_labels_test.shape[0]:
                            N_det = pred_masks_test_logits.shape[0]
                            indexed_pred_masks = pred_masks_test_logits[
                                                 torch.arange(N_det, device=pred_masks_test_logits.device),
                                                 det_labels_test.long(),
                                                 :, :]
                    if instance_rois_test is not None and instance_rois_test.shape[0] > 0:
                        num_rois_per_img = []
                        for img_idx in range(len(img_metas)):
                            num = torch.sum(instance_rois_test[:, 0] == img_idx).item()
                            num_rois_per_img.append(num)
                        sampling_results_test = [DummySamplingResult(n) for n in num_rois_per_img]
                    else:
                        sampling_results_test = [DummySamplingResult(0) for _ in range(len(img_metas))]
                else:
                    sampling_results_test = [DummySamplingResult(0) for _ in range(len(img_metas))]
            else:
                sampling_results_test = [DummySamplingResult(0) for _ in range(len(img_metas))]
        else:
            sampling_results_test = [DummySamplingResult(0) for _ in range(len(img_metas))]

        pts_feats_refined_list = pts_feats
        if instance_features_test is not None and instance_features_test.shape[0] > 0 and self.igdr_fusion \
                and indexed_pred_masks is not None:
            S_BEV = self._build_bev_instance_map(
                img_metas=img_metas,
                precise_depth=precise_depth,
                sampling_results=sampling_results_test,
                pred_masks=indexed_pred_masks.detach(),
                pos_rois=instance_rois_test,
                img=img,
                N_total=instance_features_test.shape[0],
                instance_scores=det_scores_test
            )
            RC_BEV = pts_feats_refined_list[0]  # (B, C_bev, W, H)
            E_features = instance_features_test
            fused_bev_feat = self.igdr_fusion(
                RC_BEV, E_features, S_BEV,
                instance_masks=indexed_pred_masks)
            pts_feats = [fused_bev_feat]


        bbox_list = [dict() for i in range(len(img_metas))]
        bbox_pts = None
        if pts_feats and self.with_pts_bbox and self.use_box3d_supervision:  # pts means 3D detection
            bbox_pts, outs_pts = self.simple_test_pts(pts_feats, frame_img_metas[N - 1], rescale=rescale)
            for result_dict, pts_bbox in zip(bbox_list, bbox_pts):
                result_dict['pts_bbox'] = pts_bbox

        if img_feats and self.with_rpn and self.with_roi_head:  # img means 2D detection
            results = self.simple_test_img(
                img_feats, frame_img_metas[self.seq_len - 1],
                rescale=rescale)
            # StandardRoIHead returns (bbox, mask) pairs only when the mask
            # branch is enabled. The officialized bundle uses bbox-only 2D RoI
            # supervision, so its result list contains bbox entries directly.
            bbox_img = _img_roi_bbox_results(
                results, self.img_roi_head.with_mask)
            for result_dict, img_bbox in zip(bbox_list, bbox_img):
                result_dict['img_bbox'] = img_bbox



        if return_box_query_inputs:
            if self.with_rpn or self.ped_center_head is not None:
                raise ValueError('box-query observer requires the frozen no2d single-head source')
            observation = dict(
                bev=pts_feats[0], img_feats=img_feats,
                points=frame_points[N - 1],
                lidar2img=feature_dict['reader_lidar2img'],
                image_hw=tuple(frame_img[N - 1].shape[-2:]),
                img_metas=frame_img_metas[N - 1])
            return bbox_list, observation

        # visualization for test stage
        threshold = 0.3
        if (gt_bboxes_3d is not None and self.use_box3d_supervision
                and bbox_pts is not None):
            cur_img = frame_img[N - 1]
            if cur_img.dim() == 3 and cur_img.size(0)== 3: cur_img = cur_img.unsqueeze(0)
            cur_pts = frame_points[N - 1]
            if not isinstance(cur_pts, list): cur_pts = [cur_pts]
            self.draw_gt_pred_figures_3d(cur_pts, cur_img, gt_bboxes_3d, gt_labels_3d,
                                         frame_img_metas[N - 1], False, threshold,
                                         bbox_list=bbox_pts)
        else: # vanilla testing method
            self.vis_time_box3d += 1
            if (self.vis_time_box3d % self.SAVE_INTERVALS == 0
                    and bbox_pts is not None):
                figures_path_det3d = self.figures_path_det3d_test
                cur_img = frame_img[N - 1]
                input_img = np.array(cur_img[0].cpu()).transpose(1,2,0)
                input_img = input_img*self.std[None, None, :] + self.mean[None, None, :]
                pred_bboxes_3d = bbox_pts[0]['boxes_3d']
                pred_scores_3d = bbox_pts[0]['scores_3d']
                pred_bboxes_3d = pred_bboxes_3d[pred_scores_3d>threshold].to('cpu')
                proj_mat = frame_img_metas[N - 1][0]["final_lidar2img"] # update lidar2img
                img_name = frame_img_metas[N - 1][0]['filename'].split('/')[-1].split('.')[0]
                # project 3D bboxes to image and get show figures
                if len(pred_bboxes_3d) == 0: pred_bboxes_3d = None
                filename = str(self.vis_time_box3d) + '_' + img_name + '_det3d'

        # Move all result tensors to CPU to avoid CUDA memory issues
        # during downstream evaluation (format_results / kitti_eval)
        for result_dict in bbox_list:
            for key in result_dict:
                if isinstance(result_dict[key], dict):
                    for sub_key in result_dict[key]:
                        val = result_dict[key][sub_key]
                        if isinstance(val, torch.Tensor) and val.is_cuda:
                            result_dict[key][sub_key] = val.cpu()
                elif isinstance(result_dict[key], torch.Tensor) and result_dict[key].is_cuda:
                    result_dict[key] = result_dict[key].cpu()

        # torch.cuda.empty_cache()  # bench-disabled
        return bbox_list


    def forward_train(self,
                      points=None,
                      img_metas=None,
                      gt_bboxes_3d=None,
                      gt_labels_3d=None,
                      gt_labels=None,
                      gt_bboxes=None,
                      img=None,
                      gt_masks=None,
                      img_depth=None,
                      proposals=None,
                      gt_occluded=None,
                      gt_truncated=None,
                      gt_bboxes_ignore=None,
                      bev_semantic_mask=None,
                      my_gt_depth=None,
                      **kwargs):
        # img shape: [B, seq_len, C, H, W]; per-sample points/img_metas/gt
        # are lists of length seq_len (old→new). The last frame is current.
        N = self.seq_len
        # Per-frame slices (old→new). extract_feat (even feat_or_dict=0) reads
        # gt_bboxes_3d/gt_labels_3d from img_metas in preprocessing_information,
        # so EVERY frame's img_metas must carry its GT.
        frame_points = [[p[t] for p in points] for t in range(N)]
        frame_img = [img[:, t, ...] for t in range(N)]
        frame_img_metas = [[meta[t] for meta in img_metas] for t in range(N)]
        # per-frame validity, current frame always valid
        frame_valid = [torch.tensor([meta[t]['is_prev_frame_valid'] for meta in img_metas],
                                    device=img.device) for t in range(N)]
        # per-frame GT (old→new), each a per-sample list
        frame_gt3d = [[gt[t] for gt in gt_bboxes_3d] for t in range(N)]
        frame_gtl3d = [[gt[t] for gt in gt_labels_3d] for t in range(N)]
        frame_gtlabels = [[gt[t] for gt in gt_labels] for t in range(N)] if gt_labels is not None else None
        frame_gtbboxes = [[gt[t] for gt in gt_bboxes] for t in range(N)] if gt_bboxes is not None else None
        # v2a/v2c: per-frame KITTI occluded/truncated flags aligned with
        # gt_bboxes_3d rows (None for every non-v2ac config).
        frame_gtocc = [[gt[t] for gt in gt_occluded] for t in range(N)] \
            if gt_occluded is not None else None
        frame_gttrunc = [[gt[t] for gt in gt_truncated] for t in range(N)] \
            if gt_truncated is not None else None

        # Populate every frame's img_metas with its GT (preprocessing_information
        # requires gt_bboxes_3d/gt_labels_3d on all frames in training mode).
        for t in range(N):
            for i in range(len(frame_img_metas[t])):
                if frame_gtlabels is not None:
                    frame_img_metas[t][i]['gt_labels'] = frame_gtlabels[t][i]
                if frame_gtbboxes is not None:
                    frame_img_metas[t][i]['gt_bboxes'] = HorizontalBoxes(frame_gtbboxes[t][i], in_mode='xyxy')
                frame_img_metas[t][i]['gt_bboxes_3d'] = frame_gt3d[t][i].to(frame_gtl3d[t][i].device)
                frame_img_metas[t][i]['gt_labels_3d'] = frame_gtl3d[t][i]

        # Current-frame GT and metas for loss (frame N-1)
        cur_img_metas = frame_img_metas[N - 1]
        gt_bboxes_3d = frame_gt3d[N - 1]
        gt_labels_3d = frame_gtl3d[N - 1]
        gt_labels = frame_gtlabels[N - 1] if frame_gtlabels is not None else None
        gt_bboxes = frame_gtbboxes[N - 1] if frame_gtbboxes is not None else None
        gt_masks = [gt[N - 1] for gt in gt_masks] if gt_masks is not None else None
        gt_bboxes_ignore = [gt[N - 1] for gt in gt_bboxes_ignore] if gt_bboxes_ignore is not None else None
        my_gt_depth = my_gt_depth[N - 1] if my_gt_depth is not None else None
        if bev_semantic_mask is not None and isinstance(bev_semantic_mask, list):
            bev_semantic_mask = bev_semantic_mask[N - 1]
        if img_depth is not None and isinstance(img_depth, list):
            img_depth = img_depth[N - 1]
        if proposals is not None and isinstance(proposals, list):
            proposals = proposals[N - 1]

        rollout_anchors = {}
        rollout_loss_enabled = False
        # Always reset RSSM state at the start of each training step
        if self.temporal_fusion is not None:
            self.temporal_fusion.reset_state()
            rollout_loss_enabled = bool(
                getattr(self.temporal_fusion, 'forecast_rollout_horizons', ())
                and getattr(self.temporal_fusion,
                            'forecast_rollout_loss_weight', 0.0) > 0.0)
            if getattr(self.temporal_fusion, 'accepts_future_write', False):
                if self.rssm_bptt_steps != 0 and not getattr(
                        self.temporal_fusion, 'accepts_future_write_bptt',
                        False):
                    # Fusions whose write path cannot honour a live graph
                    # (detach_state=False) still hard-gate: their write
                    # frames would silently cut the temporal chain.
                    raise RuntimeError(
                        'future_write requires rssm_bptt_steps=0 unless the '
                        'fusion declares accepts_future_write_bptt')
                if getattr(self.pts_bbox_head, 'use_cbm', False):
                    raise RuntimeError(
                        'future_write does not support the CBM head')
        # CBM (me_rssm/cbm): the candidate memory lives within one sample
        # sequence -- reset at the same boundary as the RSSM state.
        if getattr(self.pts_bbox_head, 'use_cbm', False):
            self.pts_bbox_head.cbm_memory.reset()

        if self.temporal_fusion is not None:
            # Older frames serve as burn-in state without gradient.
            history_steps = N - 1
            if self.rssm_bptt_steps is None or self.rssm_bptt_steps < 0:
                grad_steps = history_steps
            else:
                grad_steps = min(int(self.rssm_bptt_steps), history_steps)
            burn_in = history_steps - grad_steps
            # n3-v3 / fwv1-h2 bilateral future-write: one INDEPENDENT
            # existence target per history pair.  Layout 'consecutive'
            # (n3v3): old t-2->t-1 weight 1, recent t-1->t weight 2; layout
            # 'same_target' (fwv1-h2): e1 t-1->t weight 2, e2 t-2->t weight
            # 1 (both edges share target frame t).  N=2 keeps the single
            # edge.  Targets are built before the burn-in loop and consumed
            # by source-frame index.
            future_write_edge_by_source = None
            if getattr(self.temporal_fusion, 'accepts_future_write', False):
                if N not in (2, 3):
                    raise RuntimeError(
                        'future-write supports N=2 single-edge or N=3 '
                        f'double-edge, got N={N}')
                fw_cfg = self.temporal_fusion.future_write_cfg
                builder_kwargs = dict(
                    match_dist=float(fw_cfg.get('match_dist', 2.0)),
                    radar_zero_only=bool(fw_cfg.get('radar_zero_only', True)),
                    z_tolerance=float(fw_cfg.get('z_tolerance', 0.3)),
                    neg_filter=bool(fw_cfg.get('neg_filter', False)),
                    boundary_margin=float(fw_cfg.get('boundary_margin', 3.0)),
                    frame_occluded=frame_gtocc,
                    frame_truncated=frame_gttrunc)
                # fwv1-h2 (docs/fw_h2_prereg_20261206.md section 2): layout
                # 'same_target' points BOTH edges at frame t -- E1 = t-1->t
                # (weight 2, the fwv1 edge kept verbatim) and E2 = t-2->t
                # (weight 1, the new h=2 horizon edge, 2-frame matching
                # interval).  The default 'consecutive' keeps the n3v3
                # old/recent layout unchanged.
                if str(fw_cfg.get('edge_layout', 'consecutive')) == \
                        'same_target':
                    from me_rssm.future_write import (
                        build_same_target_future_write_edges)
                    # fw v2 component A: the curriculum hook writes
                    # fw_e2_weight_scale on the fusion each epoch (0->1 over
                    # [e0, e1]); the static config weight is consumed only
                    # through this scale.
                    e2_scale = float(getattr(self.temporal_fusion,
                                             'fw_e2_weight_scale', 1.0))
                    future_write_edges = \
                        build_same_target_future_write_edges(
                            frame_gt3d, frame_gtl3d, frame_valid, frame_points,
                            self.point_cloud_range,
                            device=frame_img[0].device,
                            e1_weight=float(fw_cfg.get('e1_weight', 2.0)),
                            e2_weight=float(fw_cfg.get('e2_weight', 1.0)) *
                            e2_scale,
                            **builder_kwargs)
                else:
                    future_write_edges = build_consecutive_future_write_edges(
                        frame_gt3d, frame_gtl3d, frame_valid, frame_points,
                        self.point_cloud_range, device=frame_img[0].device,
                        **builder_kwargs)
                future_write_edge_by_source = {
                    int(edge['source_index']): edge['target']
                    for edge in future_write_edges}
            for t in range(burn_in):
                valid_t = frame_valid[t]
                future_write_target = None
                if future_write_edge_by_source is not None:
                    future_write_target = future_write_edge_by_source.get(t)
                # LAST burn-in frame: let the fusion build a live graph for
                # its cross-frame prediction buffer (BPTT0 §208.8 fix). The
                # call still runs under no_grad for everything else; the
                # fusion internally re-enables grad for its own modules and
                # detaches the incoming feat (backbone stays graph-free).
                # Only fusions that declare accepts_keep_pred_grad opt in —
                # mainline configs are bit-identical to before.
                keep_pred_grad = (
                    t == burn_in - 1
                    and getattr(self.temporal_fusion,
                                'accepts_keep_pred_grad', False))
                if valid_t.any():
                    with _batch_norm_eval_if_mixed(self, valid_t):
                        with torch.no_grad():
                            self.extract_feat(
                                frame_points[t], frame_img[t],
                                frame_img_metas[t], is_valid_mask=valid_t,
                                feat_or_dict=0,
                                rssm_keep_pred_grad=keep_pred_grad,
                                rssm_future_write_target=future_write_target)
                    # CBM (me_rssm/cbm) history-frame memory probe (no_grad
                    # head-conv pass; 'last' | 'all' per head config).
                    self._cbm_observe_history_frame(t, valid_t)
                if (~valid_t).any():
                    self.temporal_fusion.reset_for_samples(~valid_t)
                    # CBM (me_rssm/cbm): samples with an invalid history
                    # frame lose their memory (same semantics as the
                    # fusion's per-sample state reset).
                    if getattr(self.pts_bbox_head, 'use_cbm', False):
                        self.pts_bbox_head.cbm_memory.reset_samples(
                            ~valid_t)
                if rollout_loss_enabled:
                    _h_anchor = getattr(self.temporal_fusion, 'h_state', None)
                    _z_anchor = getattr(self.temporal_fusion, 'z_state', None)
                    if _h_anchor is not None and _z_anchor is not None:
                        rollout_anchors[t] = (_h_anchor.detach(),
                                              _z_anchor.detach())

            history_rssm_losses = []
            for t in range(burn_in, N - 1):
                valid_t = frame_valid[t]
                if valid_t.any():
                    # BPTT+future_write coexistence: write edges are
                    # consumed by source index in this loop too when the
                    # burn-in window is empty (bptt_steps >= history_steps,
                    # burn_in == 0).  A folded frame WITH a write target
                    # runs under no_grad exactly like a burn-in frame: the
                    # backbone/LACA stay graph-free (fw-family discipline --
                    # the write/detection gradients reach theta_w through
                    # the STATE chain, not the backbone) and the fusion's
                    # write branch re-enables grad internally; the live
                    # state chain (detach_state=False) is what carries the
                    # k-depth gradient.  Frames WITHOUT a write target keep
                    # the October folded-window semantics (fully in-graph).
                    fold_target = (
                        future_write_edge_by_source.get(t)
                        if future_write_edge_by_source is not None else None)
                    with _batch_norm_eval_if_mixed(self, valid_t):
                        if fold_target is not None:
                            with torch.no_grad():
                                self.extract_feat(
                                    frame_points[t], frame_img[t],
                                    frame_img_metas[t], is_valid_mask=valid_t,
                                    feat_or_dict=0, rssm_detach_state=False,
                                    rssm_future_write_target=fold_target)
                        elif getattr(self.temporal_fusion,
                                     'forecast_cfg', None) is not None:
                            # option-b fw-off bptt2 predictive pretrain: mirror
                            # the fw write-target branch above -- backbone/LACA
                            # graph-free under no_grad, the fusion re-enables
                            # grad internally and checkpoints the RSSM state
                            # segment (_FutureStateCheckpoint, the fwbptt2
                            # wheel) so the 3-frame window fits at bs2. The
                            # state chain stays LIVE (detach_state=False); the
                            # current-frame forecast gradient traverses it to
                            # train transition/prior dynamics. History frames
                            # now ALSO carry their own per-frame KL + forecast
                            # through the checkpoint (§333 DreamerV1 alignment:
                            # V1 trains the world model at every timestep).
                            with torch.no_grad():
                                self.extract_feat(
                                    frame_points[t], frame_img[t],
                                    frame_img_metas[t],
                                    is_valid_mask=valid_t, feat_or_dict=0,
                                    rssm_detach_state=False,
                                    rssm_history_losses=history_rssm_losses,
                                    curr_frame_supervision=False)
                        else:
                            # Keep the recurrent h/z in the graph for this
                            # folded window so detection
                            # reconstructions/backbone gradients flow back
                            # through recent history.
                            self.extract_feat(
                                frame_points[t], frame_img[t],
                                frame_img_metas[t], is_valid_mask=valid_t,
                                feat_or_dict=0, rssm_detach_state=False,
                            # Legacy reconstruction/KL losses expose a
                            # per-sample value internally, so valid members of
                            # a mixed history batch still receive supervision.
                            # Latent-primary arms remain conservative until
                            # their combined objective exposes the same view.
                            rssm_history_losses=(
                                history_rssm_losses
                                if valid_t.all()
                                or not getattr(
                                    self.temporal_fusion,
                                    'latent_loss_is_primary', False)
                                else None),
                            curr_frame_supervision=False)
                    # CBM (me_rssm/cbm) history-frame memory probe (BPTT>0
                    # folded window; 'last' probes only frame N-2 overall).
                    self._cbm_observe_history_frame(t, valid_t)
                if (~valid_t).any():
                    self.temporal_fusion.reset_for_samples(~valid_t)
                    # CBM (me_rssm/cbm): samples with an invalid history
                    # frame lose their memory (same semantics as the
                    # fusion's per-sample state reset).
                    if getattr(self.pts_bbox_head, 'use_cbm', False):
                        self.pts_bbox_head.cbm_memory.reset_samples(
                            ~valid_t)
                if rollout_loss_enabled:
                    _h_anchor = getattr(self.temporal_fusion, 'h_state', None)
                    _z_anchor = getattr(self.temporal_fusion, 'z_state', None)
                    if _h_anchor is not None and _z_anchor is not None:
                        rollout_anchors[t] = (_h_anchor.detach(),
                                              _z_anchor.detach())

        # Current frame: full RSSM forward with gradients. Pass the LAST
        # history frame's validity — if the most recent history frame was
        # invalid, the RSSM state for those samples is unreliable, so the
        # current-frame output falls back to the un-fused feat (see
        # extract_feat feat_or_dict=1 path).
        last_hist_valid = frame_valid[N - 2] if N >= 2 else torch.ones(
            len(frame_img_metas[N - 1]), dtype=torch.bool, device=frame_img[N - 1].device)
        # Route-C object-centric supervision: rasterize the current frame's
        # box centers on the latent grid and hand them to the fusion layer
        # right before its forward. Only the current frame is supervised;
        # reset_state() clears the target after this step.
        latent_object_weight = (
            getattr(self.temporal_fusion, 'latent_object_loss_weight', 0.0)
            if self.temporal_fusion is not None else 0.0)
        if (self.training and latent_object_weight > 0
                and gt_bboxes_3d is not None and gt_labels_3d is not None):
            self.temporal_fusion.set_current_object_target(
                bev_centers_to_heatmap(
                    gt_bboxes_3d,
                    gt_labels_3d,
                    num_classes=self.temporal_fusion.num_object_classes,
                    out_size=self.temporal_fusion.latent_size,
                    point_cloud_range=self.point_cloud_range,
                    min_radius=self.temporal_fusion.object_min_radius,
                    device=frame_img[N - 1].device,
                ))
        # Candidate A: the z-semantic head is supervised on the CURRENT frame
        # only (docs/rssm_candidate_A_prereg_20261010.md §4). Same discipline as
        # the route-C block above: attach the GT immediately before the forward
        # that consumes it, and rely on reset_state() to clear it again.
        if (self.training and self.temporal_fusion is not None
                and getattr(self.temporal_fusion, 'sem_supervision_weight',
                            0.0) > 0
                and hasattr(self.temporal_fusion, 'set_object_gt')
                and gt_bboxes_3d is not None and gt_labels_3d is not None):
            self.temporal_fusion.set_object_gt(
                gt_bboxes_3d, gt_labels_3d, self.point_cloud_range)
        feature_dict = self.extract_feat(frame_points[N - 1], img=frame_img[N - 1], img_metas=frame_img_metas[N - 1],
                                               is_valid_mask=last_hist_valid, feat_or_dict=1)
        # feature_dict = torch.load(load_path)

        img_feats = feature_dict['img_feats']
        pts_feats = feature_dict['pts_feats']
        gt_depths = feature_dict['gt_depths']
        pd_depths = feature_dict['pd_depths']
        gt_bev_mask = feature_dict['gt_bev_mask']
        bev_mask_logit = feature_dict['bev_mask_logit']
        bbox_Mask = feature_dict['bbox_Mask']
        segmentation = feature_dict['segmentation']
        rangeview_logit = feature_dict['rangeview_logit']
        precise_depth = feature_dict['precise_depth']
        rssm_kl = feature_dict.get('rssm_kl')
        rssm_recon_loss = feature_dict.get('rssm_recon_loss')
        rssm_forecast_loss = feature_dict.get('rssm_forecast_loss')
        rssm_post_recon_loss = feature_dict.get('rssm_post_recon_loss')
        rssm_prior_recon_loss = feature_dict.get('rssm_prior_recon_loss')
        rssm_prior_logstd_calib_loss = feature_dict.get(
            'rssm_prior_logstd_calib_loss')
        rssm_prior_mu_align_loss = feature_dict.get(
            'rssm_prior_mu_align_loss')
        rssm_strict_h1_loss = feature_dict.get('rssm_strict_h1_loss')
        rssm_strict_h1_feature_loss = feature_dict.get(
            'rssm_strict_h1_feature_loss')
        rssm_latent_loss = feature_dict.get('rssm_latent_loss')
        rssm_stats = feature_dict.get('rssm_stats')
        rssm_future_write_loss = feature_dict.get('rssm_future_write_loss')
        rssm_future_write_stats = feature_dict.get('rssm_future_write_stats')
        # Candidate A: additive z->class-logit evidence for the detection head
        # + the auxiliary z-semantic loss (both None on every legacy config).
        rssm_semantic_loss = feature_dict.get('rssm_semantic_loss')
        self._rssm_cls_logit_residual = feature_dict.get(
            'rssm_cls_logit_residual')

        rssm_forecast_rollout_loss = None
        if (self.training and self.temporal_fusion is not None
                and rollout_loss_enabled):
            _rollout_tgt = getattr(self, '_last_forecast_occ_target', None)
            if _rollout_tgt is not None:
                _rollout_radar = None
                if getattr(self.temporal_fusion, 'prior_occ_cfg', None) is not None:
                    _rollout_radar = self._build_radar_bev_targets(
                        frame_points[N - 1], _rollout_tgt.shape,
                        _rollout_tgt.device,
                        vel_scale=self.temporal_fusion.prior_vel_scale,
                        rcs_scale=self.temporal_fusion.prior_rcs_scale)
                rssm_forecast_rollout_loss = \
                    self._forecast_rollout_loss_for_target(
                        rollout_anchors, frame_valid, N - 1, _rollout_tgt,
                        target_radar=_rollout_radar)
            if rssm_forecast_rollout_loss is None:
                _r_dev = (rssm_kl.device if torch.is_tensor(rssm_kl)
                          else (frame_img[N - 1].device
                                if torch.is_tensor(frame_img[N - 1])
                                else 'cpu'))
                rssm_forecast_rollout_loss = torch.zeros((), device=_r_dev)
        if (rssm_strict_h1_loss is None
                and self.training and self.temporal_fusion is not None
                and getattr(self.temporal_fusion,
                            'strict_history_h1_weight', 0.0) > 0.0):
            _r_dev = (rssm_kl.device if torch.is_tensor(rssm_kl)
                      else (frame_img[N - 1].device
                            if torch.is_tensor(frame_img[N - 1])
                            else 'cpu'))
            rssm_strict_h1_loss = torch.zeros((), device=_r_dev)
        if (rssm_strict_h1_feature_loss is None
                and self.training and self.temporal_fusion is not None
                and getattr(self.temporal_fusion,
                            'strict_history_h1_feature_weight', 0.0) > 0.0):
            _r_dev = (rssm_kl.device if torch.is_tensor(rssm_kl)
                      else (frame_img[N - 1].device
                            if torch.is_tensor(frame_img[N - 1])
                            else 'cpu'))
            rssm_strict_h1_feature_loss = torch.zeros((), device=_r_dev)
        if (rssm_prior_mu_align_loss is None
                and self.training and self.temporal_fusion is not None
                and getattr(self.temporal_fusion,
                            'prior_mu_align_weight', 0.0) > 0.0):
            _r_dev = (rssm_kl.device if torch.is_tensor(rssm_kl)
                      else (frame_img[N - 1].device
                            if torch.is_tensor(frame_img[N - 1])
                            else 'cpu'))
            rssm_prior_mu_align_loss = torch.zeros((), device=_r_dev)

        # compute all losses
        losses = dict()

        if self.temporal_fusion is not None and rssm_latent_loss is not None:
            if history_rssm_losses:
                # History frames contribute their own KL + future objectives;
                # average them with the current frame so the low-dim latent
                # is trained on every frame of the folded window instead of
                # only the last one.
                rssm_latent_loss = (
                    sum(loss[0] for loss in history_rssm_losses)
                    + rssm_latent_loss
                ) / (len(history_rssm_losses) + 1)
                rssm_stats = _average_rssm_stats(
                    [loss[2] for loss in history_rssm_losses] + [rssm_stats])
            losses['loss_rssm_latent'] = rssm_latent_loss
            if rssm_stats is not None:
                losses.update(rssm_stats)
        elif self.temporal_fusion is not None and rssm_recon_loss is not None:
            if history_rssm_losses:
                rssm_recon_loss = (
                    sum(loss[0] for loss in history_rssm_losses) + rssm_recon_loss
                ) / (len(history_rssm_losses) + 1)
                if rssm_kl is not None:
                    rssm_kl = (
                        sum(loss[1] for loss in history_rssm_losses) + rssm_kl
                    ) / (len(history_rssm_losses) + 1)
                rssm_stats = _average_rssm_stats(
                    [loss[2] for loss in history_rssm_losses] + [rssm_stats])
            if rssm_kl is not None:
                # Most RSSMs expose a bare KL value at index 2. Predictive
                # variants override this key because index 2 is their combined
                # KL + prediction objective. The value and total loss are
                # unchanged; only the misleading `loss_rssm_kl` label is fixed.
                loss_key = getattr(
                    self.temporal_fusion, 'rssm_index2_loss_key',
                    'loss_rssm_kl')
                losses[loss_key] = rssm_kl
            if rssm_recon_loss is not None:
                losses['loss_rssm_recon'] = rssm_recon_loss
            if rssm_stats is not None:
                # stat_* keys: logged by logger but not summed into total loss
                losses.update(rssm_stats)
        elif self.temporal_fusion is not None and rssm_kl is not None:
            # forecast (option-b) mode: reconstruction is removed by design,
            # but the KL term computed at fusion_out[2] must still enter the
            # loss -- the recon-primary elif above skipped this branch
            # entirely and silently dropped KL from the pretrain objective
            # (spec promised forecast + KL; found 2026-12-17, §331 补遗 4).
            # Legacy configs never reach this branch (recon is not None).
            if history_rssm_losses:
                # V1-style per-frame history terms (checkpoint route, §333
                # DreamerV1 alignment + 补遗 6): each entry is
                # ('forecast_frame', forecast_t, kl_t, stats, post_recon_t).
                # Averaged with the current frame (repo folded-window
                # precedent), so the per-frame gradient weight stays
                # comparable to the current-only calibration.
                hist_kl = [l[2] for l in history_rssm_losses
                           if l[2] is not None]
                hist_fc = [l[1] for l in history_rssm_losses
                           if l[1] is not None]
                hist_post = [l[4] for l in history_rssm_losses
                             if len(l) > 4 and l[4] is not None]
                hist_prior = [l[5] for l in history_rssm_losses
                              if len(l) > 5 and l[5] is not None]
                if hist_kl:
                    rssm_kl = (sum(hist_kl) + rssm_kl) / (len(hist_kl) + 1)
                if hist_fc and rssm_forecast_loss is not None:
                    rssm_forecast_loss = (
                        sum(hist_fc) + rssm_forecast_loss) \
                        / (len(hist_fc) + 1)
                if hist_post and rssm_post_recon_loss is not None:
                    rssm_post_recon_loss = (
                        sum(hist_post) + rssm_post_recon_loss) \
                        / (len(hist_post) + 1)
                if hist_prior and rssm_prior_recon_loss is not None:
                    rssm_prior_recon_loss = (
                        sum(hist_prior) + rssm_prior_recon_loss) \
                        / (len(hist_prior) + 1)
                _hist_stats = [l[3] for l in history_rssm_losses
                               if l[3] is not None]
                if _hist_stats and rssm_stats is not None:
                    rssm_stats = _average_rssm_stats(
                        _hist_stats + [rssm_stats])
                elif _hist_stats:
                    rssm_stats = _average_rssm_stats(_hist_stats)
            losses[getattr(self.temporal_fusion, 'rssm_index2_loss_key',
                           'loss_rssm_kl')] = rssm_kl
            if rssm_stats is not None:
                losses.update(rssm_stats)
        if rssm_future_write_loss is not None:
            losses['loss_rssm_future_write'] = rssm_future_write_loss
            if rssm_future_write_stats is not None:
                losses.update(rssm_future_write_stats)
        # option-b grounded occupancy forecast (predictive RSSM pretrain).
        # Real gradient term -> loss_ prefix so the runner sums it.
        if rssm_forecast_loss is not None:
            losses['loss_rssm_forecast'] = rssm_forecast_loss
        elif (self.temporal_fusion is not None
              and getattr(self.temporal_fusion, 'forecast_cfg', None) is not None):
            # A batch with no usable history has no forecast target; keep the
            # same loss key on every DDP rank with a zero contribution.
            _fc_dev = (rssm_kl.device if torch.is_tensor(rssm_kl)
                       else (img.device if torch.is_tensor(img) else 'cpu'))
            losses['loss_rssm_forecast'] = torch.zeros((), device=_fc_dev)
        if rssm_forecast_rollout_loss is not None:
            losses['loss_rssm_forecast_rollout'] = rssm_forecast_rollout_loss
        if rssm_strict_h1_loss is not None:
            losses['loss_rssm_strict_history_h1'] = rssm_strict_h1_loss
        if rssm_strict_h1_feature_loss is not None:
            losses['loss_rssm_strict_history_h1_feature'] = \
                rssm_strict_h1_feature_loss
        # grounded posterior recon (§333 补遗 6): geometric anchor for the
        # posterior z_t. Real gradient term, same runner-sum rule.
        if rssm_post_recon_loss is not None:
            losses['loss_rssm_post_recon'] = rssm_post_recon_loss
        if rssm_prior_recon_loss is not None:
            losses['loss_rssm_prior_recon'] = rssm_prior_recon_loss
        if rssm_prior_logstd_calib_loss is not None:
            losses['loss_rssm_prior_logstd_calib'] = \
                rssm_prior_logstd_calib_loss
        if rssm_prior_mu_align_loss is not None:
            losses['loss_rssm_prior_mu_align'] = rssm_prior_mu_align_loss
        # Candidate A: the z-semantic supervision term. Unlike the stat_*
        # diagnostics this is a real gradient term, hence the `loss_` prefix so
        # the runner sums it (docs/rssm_candidate_A_prereg_20261010.md §4).
        if rssm_semantic_loss is not None:
            losses['loss_rssm_sem'] = rssm_semantic_loss
        # img_feats = feature_dict.get('img_feats')
        instance_features = None

        if self.with_rpn:
            proposal_cfg = self.train_cfg.get('rpn_proposal',
                                              self.test_cfg.img_rpn)
            # 2D branch expects single-frame (current) metas; the temporal
            # wrapper keeps img_metas per-frame (old→new). Only active when
            # img_rpn_head is configured (with_rpn), which no baseline
            # config does.
            rpn_losses, proposal_list = self.img_rpn_head.forward_train(
                img_feats,
                cur_img_metas,
                gt_bboxes,
                gt_labels=None,
                gt_bboxes_ignore=gt_bboxes_ignore,
                proposal_cfg=proposal_cfg,
                **kwargs)
            losses.update(rpn_losses)
        else:
            proposal_list = proposals

        if self.with_roi_head and (self.img_roi_head.with_bbox or self.img_roi_head.with_mask):
            num_imgs = len(img_metas)
            if gt_bboxes_ignore is None:
                gt_bboxes_ignore = [None for _ in range(num_imgs)]
            sampling_results = []
            for i in range(num_imgs):
                assign_result = self.img_roi_head.bbox_assigner.assign(
                    proposal_list[i], gt_bboxes[i], gt_bboxes_ignore[i],
                    gt_labels[i])
                sampling_result = self.img_roi_head.bbox_sampler.sample(
                    assign_result,
                    proposal_list[i],
                    gt_bboxes[i],
                    gt_labels[i],
                    feats=[lvl_feat[i][None] for lvl_feat in img_feats])
                sampling_results.append(sampling_result)

        # bbox head forward and loss
        if self.with_roi_head and self.img_roi_head.with_bbox:
            bbox_results = self.img_roi_head._bbox_forward_train(img_feats, sampling_results,
                                                                 gt_bboxes, gt_labels,
                                                                 cur_img_metas)
            losses.update(bbox_results['loss_bbox'])

        # mask head forward and loss
        if self.with_roi_head and self.img_roi_head.with_mask:
            pos_rois = bbox2roi([res.pos_bboxes for res in sampling_results])
            mask_results = self.img_roi_head._mask_forward_train(img_feats, sampling_results,
                                                                 bbox_results['bbox_feats'],
                                                                 gt_masks, cur_img_metas)
            losses.update(mask_results['loss_mask'])
            instance_features = mask_results.get('mask_feats')

            raw_mask_pred = mask_results.get('mask_pred')

            if pos_rois is not None and pos_rois.shape[0] > 0 and raw_mask_pred is not None:
                pos_labels = torch.cat([res.pos_gt_labels for res in sampling_results])
                N_masks = raw_mask_pred.shape[0]
                pred_masks = raw_mask_pred[
                    torch.arange(N_masks, device=raw_mask_pred.device),
                    pos_labels, :, :]

        instance_features_for_fusion = None
        indexed_pred_masks_for_fusion = None
        rois_for_fusion = None
        det_scores_for_fusion = None
        sampling_results_for_fusion = [DummySamplingResult(0) for _ in range(len(img_metas))]

        if (self.with_rpn and self.with_roi_head
                and self.img_roi_head.with_mask
                and self.igdr_fusion is not None
                and hasattr(self.img_roi_head,
                            'simple_test_with_intermediate')):
            # forward_train already decoded proposals with the same
            # img_rpn test/proposal cfg. Reuse them instead of rerunning RPN.
            proposal_list_inf = [p.detach() for p in proposal_list]
            _b, _m, intermediate_2d = self.img_roi_head.simple_test_with_intermediate(
                img_feats, proposal_list_inf, cur_img_metas, return_intermediate=True
            )

            if intermediate_2d is not None:
                instance_features_for_fusion = intermediate_2d.get('instance_features')
                pred_masks_logits_for_fusion = intermediate_2d.get('pred_masks_logits')
                rois_for_fusion = intermediate_2d.get('rois')
                det_labels_for_fusion = intermediate_2d.get('det_labels')
                det_scores_for_fusion = intermediate_2d.get('det_scores')
                if pred_masks_logits_for_fusion is not None and det_labels_for_fusion is not None and \
                        pred_masks_logits_for_fusion.shape[0] == det_labels_for_fusion.shape[0]:
                    N_det = pred_masks_logits_for_fusion.shape[0]
                    indexed_pred_masks_for_fusion = pred_masks_logits_for_fusion[
                                                    torch.arange(N_det,
                                                                 device=pred_masks_logits_for_fusion.device),
                                                    det_labels_for_fusion.long(), :, :
                                                    ]
                if rois_for_fusion is not None and rois_for_fusion.shape[0] > 0:
                    num_rois_per_img = [torch.sum(rois_for_fusion[:, 0] == i).item() for i in
                                        range(len(img_metas))]
                    sampling_results_for_fusion = [DummySamplingResult(n) for n in num_rois_per_img]

        pts_feats_refined_list = pts_feats
        if instance_features_for_fusion is not None and instance_features_for_fusion.shape[0] > 0 and self.igdr_fusion and indexed_pred_masks_for_fusion is not None:
            precise_depth = feature_dict['precise_depth']

            S_BEV = self._build_bev_instance_map(
                img_metas=img_metas,
                precise_depth=precise_depth,
                sampling_results=sampling_results_for_fusion,
                pred_masks=indexed_pred_masks_for_fusion.detach(),
                pos_rois=rois_for_fusion,
                img=img,
                N_total=instance_features_for_fusion.shape[0],
                instance_scores=det_scores_for_fusion
            )

            RC_BEV = pts_feats_refined_list[0]  # (B, C_bev, W, H)
            E_features = instance_features_for_fusion
            fused_bev_feat = self.igdr_fusion(
                RC_BEV, E_features, S_BEV,
                instance_masks=indexed_pred_masks_for_fusion)
            pts_feats = [fused_bev_feat]
        outs_pts = None
        if self.use_box3d_supervision and gt_bboxes_3d is not None:
            losses_pts, outs_pts = self.forward_pts_train(
                pts_feats, gt_bboxes_3d, gt_labels_3d, cur_img_metas,
                gt_bboxes_ignore, bev_semantic_mask)
            losses.update(losses_pts)
        if self.use_depth_supervision and self.depth_net is not None:

            # get_depth_loss expects single-frame (current) metas for
            # sample_idx/segmentation; img_metas here is per-frame (old->new)
            rangeview_logit_for_depth = (
                rangeview_logit.sigmoid().detach()
                if rangeview_logit is not None else None)
            loss_depth = self.depth_net.get_depth_loss(gt_depths, pd_depths, precise_depth,
                                                       rangeview_logit_for_depth, my_gt_depth=my_gt_depth,
                                                       img_metas=cur_img_metas)  # .detach()
            losses.update(loss_depth)
        if self.use_props_supervision and self.proposal_layer_former is not None:
            if bev_mask_logit['former'] is not None:

                losses_proposal_former = self.proposal_layer_former.get_bev_mask_loss(gt_bev_mask,
                                                                                      bev_mask_logit['former'])
                losses_proposal_former = {f"{key}_former": value for key, value in losses_proposal_former.items()}

                losses.update(losses_proposal_former)
        if self.use_props_supervision and self.proposal_layer_latter is not None:
            if bev_mask_logit['latter'] is not None:

                losses_proposal_latter = self.proposal_layer_latter.get_bev_mask_loss(gt_bev_mask,
                                                                                      bev_mask_logit['latter'])
                losses_proposal_latter = {f"{key}_latter": value for key, value in losses_proposal_latter.items()}
                losses.update(losses_proposal_latter)
        if self.use_msk2d_supervision and self.rangeview_foreground is not None:
            losses_proposal = self.rangeview_foreground.get_range_view_mask_loss(bbox_Mask, segmentation,
                                                                                 rangeview_logit)
            losses.update(losses_proposal)
        # Architecture-comparison diagnostics (stat_* only; no gradient).
        _tf = getattr(self, 'temporal_fusion', None)
        _stat_dev = img.device if torch.is_tensor(img) else 'cpu'
        if _tf is not None:
            for _src_key, _prefix in (
                    ('_last_aligned_prior_stats', 'stat_arch_aligned_prior_'),
                    ('_last_history_consumer_stats', 'stat_arch_history_')):
                _diag = getattr(_tf, _src_key, None) or {}
                for _k, _v in _diag.items():
                    losses[_prefix + _k] = (
                        _v if torch.is_tensor(_v)
                        else torch.tensor(float(_v), device=_stat_dev))
        _head = getattr(self, 'pts_bbox_head', None)
        _pr_diag = getattr(_head, '_prior_readout_stats', None) or {}
        for _k, _v in _pr_diag.items():
            losses['stat_arch_prior_readout_' + _k] = (
                _v if torch.is_tensor(_v)
                else torch.tensor(float(_v), device=_stat_dev))
        _sgcb_diag = getattr(_head, '_sgcb_diag', None) or {}
        for _k, _v in _sgcb_diag.items():
            losses['stat_arch_sgcb_' + _k] = (
                _v if torch.is_tensor(_v)
                else torch.tensor(float(_v), device=_stat_dev))
        _igdr_mod = getattr(self, 'igdr_fusion', None)
        _igdr_diag = (getattr(_igdr_mod, '_last_stats', None) or {}
                      if _igdr_mod is not None else {})
        for _k, _v in _igdr_diag.items():
            losses['stat_arch_igdr_' + _k] = (
                _v if torch.is_tensor(_v)
                else torch.tensor(float(_v), device=_stat_dev))
        return losses


    def forward_pts_train(self,
                          pts_feats,
                          gt_bboxes_3d,
                          gt_labels_3d,
                          img_metas,
                          gt_bboxes_ignore=None,
                          bev_semantic_mask=None,
                          ):


        # A1 BG-Drop: training-only perturbation of the head's main BEV
        # channel (feats[0]); GT boxes are already in the augmented frame.
        if self.bg_drop is not None and self.training:
            pts_feats, _ = self.bg_drop(pts_feats, gt_bboxes_3d,
                                        self.pts_bbox_head)

        if self.ped_center_head is None:
            outs = self.pts_bbox_head(
                pts_feats,
                cls_logit_residual=getattr(
                    self, '_rssm_cls_logit_residual', None))
            loss_inputs = outs + (gt_bboxes_3d, gt_labels_3d, img_metas)
            losses = self.pts_bbox_head.loss(
                *loss_inputs,
                gt_bboxes_ignore=gt_bboxes_ignore,
                bev_semantic_mask=bev_semantic_mask
            )
        else:
            # Stage-1 isolation: the Anchor3DHead is frozen, so run it (for
            # output bookkeeping) without gradient and skip its loss.
            with torch.no_grad():
                outs = self.pts_bbox_head(
                    pts_feats,
                    cls_logit_residual=getattr(
                        self, '_rssm_cls_logit_residual', None))
            losses = dict()

        if self.ped_center_head is not None:
            if self.highres_ped_branch is not None:
                # Both inputs are frozen. Gradients only update the Ped-only
                # branch and Ped CenterHead.
                ped_feats = self._make_ped_highres_feats(pts_feats)
            else:
                # Detach the frozen shared BEV so gradients flow ONLY into the
                # Pedestrian CenterHead parameters (and not the frozen producers).
                ped_feats = [f.detach() for f in pts_feats]
            self._ped_center_outs = self.ped_center_head(ped_feats)
            ped_losses = self.ped_center_head.loss(
                gt_bboxes_3d, gt_labels_3d, self._ped_center_outs)
            losses.update(ped_losses)

        # losses = self.pts_bbox_head.loss(gt_bboxes_3d, gt_labels_3d, outs)
        return losses, outs

    def simple_test_pts(self, x, img_metas, rescale=False):
        """Test function of the point-cloud branch."""
        if self.ped_center_head is None:
            outs = self.pts_bbox_head(
                x, cls_logit_residual=getattr(
                    self, '_rssm_cls_logit_residual', None))
            bbox_list = self.pts_bbox_head.get_bboxes(
                *outs, img_metas, rescale=rescale)
            bbox_results = [
                bbox3d2result(bboxes, scores, labels)
                for bboxes, scores, labels in bbox_list
            ]
            return bbox_results, outs
        return self._simple_test_pts_dual(x, img_metas, rescale=rescale)

    def _simple_test_pts_dual(self, x, img_metas, rescale=False):
        """Merged inference for Anchor3DHead + Pedestrian CenterHead.

        Merging rules:
          1. Drop every label==0 (Pedestrian) box from the Anchor3DHead.
          2. Force every CenterHead box to label==0.
          3. Keep Anchor3DHead Cyclist/Car/Truck untouched.
          4. Concatenate; no cross-class NMS.
        """
        if getattr(self, '_rssm_cls_logit_residual', None) is not None:
            raise NotImplementedError(
                'the RSSM class-logit readout is not wired into the dual '
                'Anchor3DHead + PedCenterHead inference path; combining them '
                'would train with the readout and evaluate without it')
        a_outs = self.pts_bbox_head(x)
        anchor_list = self.pts_bbox_head.get_bboxes(
            *a_outs, img_metas, rescale=rescale)
        ped_x = x
        if self.highres_ped_branch is not None:
            ped_x = self._make_ped_highres_feats(x)
        center_outs = self.ped_center_head(ped_x)
        center_list = self.ped_center_head.get_bboxes(
            center_outs, img_metas, rescale=rescale)

        merged = []
        for i in range(len(img_metas)):
            a_boxes, a_scores, a_labels = anchor_list[i]
            keep = a_labels != 0
            a_boxes_kept = a_boxes[keep]
            a_scores_kept = a_scores[keep]
            a_labels_kept = a_labels[keep]

            c_boxes, c_scores, c_labels = center_list[i]
            c_labels = torch.zeros_like(c_labels)

            box_type_3d = img_metas[i]['box_type_3d']
            if isinstance(box_type_3d, (list, tuple)):
                box_type_3d = box_type_3d[0]

            merged_boxes = box_type_3d.cat([a_boxes_kept, c_boxes])
            merged_scores = torch.cat([a_scores_kept, c_scores], dim=0)
            merged_labels = torch.cat([a_labels_kept, c_labels], dim=0)
            merged.append(
                bbox3d2result(merged_boxes, merged_scores, merged_labels))

        return merged, (a_outs, center_outs)


    # preprocessing for data and others
    @torch.no_grad()
    @force_fp32()
    def voxelize(self, points):
        """Apply dynamic voxelization to points.

        Args:
            points (list[torch.Tensor]): Points of each sample.

        Returns:
            tuple[torch.Tensor]: Concatenated points, number of points
                per voxel, and coordinates.
        """
        voxels, coors, num_points = [], [], []
        for res in points:
            if res.shape[0] == 0:
                num_features = res.shape[1]
                dummy_point = torch.zeros((1, num_features), dtype=res.dtype, device=res.device)
                dummy_point[0, :3] = -1000.0
                res = dummy_point
            res_voxels, res_coors, res_num_points = self.pts_voxel_layer(res)
            voxels.append(res_voxels)
            coors.append(res_coors)
            num_points.append(res_num_points)
        voxels = torch.cat(voxels, dim=0)
        num_points = torch.cat(num_points, dim=0)
        coors_batch = []
        for i, coor in enumerate(coors):
            coor_pad = F.pad(coor, (1, 0), mode='constant', value=i)
            coors_batch.append(coor_pad)
        coors_batch = torch.cat(coors_batch, dim=0)
        return voxels, num_points, coors_batch
    def preprocessing_information(self, batch_img_metas, device,
                                  with_curr_frame_supervision=True):
        _validate_optional_meta_keys(
            batch_img_metas,
            ('gt_bboxes_3d', 'gt_labels_3d', 'gt_depths', 'depth_comple',
             'radar_depth', 'segmentation', 'bbox_Mask', 'lidar_aug_matrix',
             'bda_rot'))
        if self.training:
            # all important informations
            batch_size = len(batch_img_metas)
            # gt lidar instances_3d, list of InstancesData
            gt_bboxes_3d = [img_meta['gt_bboxes_3d'] for img_meta in batch_img_metas]
            gt_labels_3d = [img_meta['gt_labels_3d'] for img_meta in batch_img_metas]
            gt_bboxes_2d = [img_meta.get('gt_bboxes', []) for img_meta in batch_img_metas]
            gt_labels_2d = [img_meta.get('gt_labels', []) for img_meta in batch_img_metas]

            # cam_aware: rot, tran, intrin, post_rot, post_tran, _, cam2lidar, focal_length, baseline
            # print(f"DEBUG: batch_img_metas keys: {batch_img_metas.keys()}")
            # if 'cam_aware' not in batch_img_metas:
            #    print("!!! ERROR: 'cam_aware' is missing in batch_img_metas right before access !!!")

            cam_aware = [img_meta['cam_aware'] for img_meta in batch_img_metas]
            merged_tensors = [None] * len(cam_aware[0])
            for i in range(len(cam_aware[0])):
                component = [x[i] for x in cam_aware]
                merged_tensors[i] = torch.stack(component, dim=0)
            cam_aware = merged_tensors
            cam_aware = [x.to(device) for x in cam_aware]

            # img_aug_matrix: 4x4 martix of combined post_rot&post_tran of IMG_AUG
            img_aug_matrix = [img_meta['img_aug_matrix'] for img_meta in batch_img_metas]
            img_aug_matrix = torch.tensor(np.stack(img_aug_matrix, axis=0))
            img_aug_matrix = img_aug_matrix.to(device)
            # lidar_aug_matrix same as bda_rot: 4x4 martix of combined post_rot&post_tran of BEV_AUG
            if 'lidar_aug_matrix' in batch_img_metas[0]:
                lidar_aug_matrix = [img_meta['lidar_aug_matrix'] for img_meta in batch_img_metas]
                lidar_aug_matrix = torch.tensor(np.stack(lidar_aug_matrix, axis=0)).to(torch.float32)
                bda_rot = [img_meta['bda_rot'] for img_meta in batch_img_metas]
                bda_rot = torch.tensor(np.stack(bda_rot, axis=0)).to(torch.float32)
            else:
                lidar_aug_matrix = torch.eye(4).unsqueeze(0).repeat(len(batch_img_metas), 1, 1)
                bda_rot = lidar_aug_matrix
            lidar_aug_matrix = lidar_aug_matrix.to(device)
            bda_rot = bda_rot.to(device)
            # create gt_depths from LiDAR data, already processing with IMG_AUG, no need with BEV_AUG
            if with_curr_frame_supervision:
                gt_depths = [img_meta['gt_depths'] for img_meta in batch_img_metas if 'gt_depths' in img_meta]
                if gt_depths:
                    gt_depths = torch.stack(gt_depths).unsqueeze(1)  # B, 1, H, W
                else:
                    h, w = batch_img_metas[0]['img_shape']
                    gt_depths = torch.zeros((batch_size, 1, h, w))
            else:
                # History frames return before the detector losses; avoid
                # stacking/copying GT depth maps they never consume.
                h, w = batch_img_metas[0]['img_shape']
                gt_depths = torch.zeros((batch_size, 1, h, w))
            gt_depths = gt_depths.to(device)

            # generate_bev_mask (current-frame FRPN loss only; expensive
            # Shapely rasterization must not run for history frames)
            if with_curr_frame_supervision:
                gt_bboxes_3d_filtered = [gt_bboxes_3d[i][gt_labels_3d[i] != -1]
                                         for i in range(batch_size)]
                gt_bev_mask = self.generate_bev_mask(
                    gt_bboxes_3d_filtered, batch_size, device,
                    occ_threshold=0.3)  # B H W
                gt_bev_mask = gt_bev_mask.to(device)
            else:
                gt_bev_mask = torch.zeros(
                    (batch_size, 1, self.bev_grid_shape[0],
                     self.bev_grid_shape[1]),
                    dtype=torch.bool, device=device)

            # re-organize clearly to create NOW lidar2img for project convenience
            batch_img_metas = self.reorganize_lidar2img(batch_img_metas)
            calib = []
            for sample_idx in range(batch_size):
                mat = batch_img_metas[sample_idx]['final_lidar2img']
                mat = torch.Tensor(mat).to(device)
                calib.append(mat)
            final_lidar2img = torch.stack(calib)

            # preprocessed seg_mask, pre_inferenced depth_comple
            if (self.use_extra_depth
                    and 'depth_comple' in batch_img_metas[0].keys()):
                depth_comple = [img_meta['depth_comple'] for img_meta in batch_img_metas]
                depth_comple = torch.tensor(np.stack(depth_comple, axis=0)).to(device).unsqueeze(1)
            else:
                # GeometryDepth_Net ignores extra_depth when
                # use_extra_depth=False; keep the same zero shape without
                # copying the unused per-frame maps.
                depth_comple = torch.zeros_like(gt_depths).to(device)
            radar_depth = [img_meta['radar_depth'] for img_meta in batch_img_metas if 'radar_depth' in img_meta]
            if radar_depth:
                radar_depth = torch.tensor(np.stack(radar_depth, axis=0)).to(device).unsqueeze(1)
            else:
                h, w = batch_img_metas[0]['img_shape']
                radar_depth = torch.zeros((batch_size, 1, h, w)).to(device)
            radar_depth = radar_depth.to(torch.float32)
            # preprocessed bbox_Mask and segmentation for msk2D supervison, NOTE: downsampled
            h, w = batch_img_metas[0]['img_shape']
            h_down, w_down = h // self.downsample, w // self.downsample
            if with_curr_frame_supervision:
                if 'segmentation' in batch_img_metas[0].keys():
                    segmentation = [img_meta['segmentation'].astype(np.float32) for img_meta in batch_img_metas]
                    segmentation = torch.tensor(np.stack(segmentation, axis=0), dtype=torch.float32).to(device).unsqueeze(1)
                    segmentation = _downsample_binary_mask(
                        segmentation, (h_down, w_down))
                else:
                    segmentation = torch.zeros((len(batch_img_metas), 1, h_down, w_down), dtype=torch.float32).to(device)
                bbox_Mask = [img_meta['bbox_Mask'] for img_meta in batch_img_metas if 'bbox_Mask' in img_meta]
                if bbox_Mask:
                    bbox_Mask = torch.tensor(np.stack(bbox_Mask, axis=0)).to(device).unsqueeze(1)
                else:
                    bbox_Mask = torch.zeros((len(batch_img_metas), 1, h_down, w_down), dtype=torch.float32).to(device)
                bbox_Mask = _downsample_binary_mask(
                    bbox_Mask, (h_down, w_down))
            else:
                # History frames do not consume 2D mask targets; skip the
                # stack + downsample entirely and return zero placeholders.
                segmentation = torch.zeros(
                    (batch_size, 1, h_down, w_down),
                    dtype=torch.float32, device=device)
                bbox_Mask = torch.zeros(
                    (batch_size, 1, h_down, w_down),
                    dtype=torch.float32, device=device)
        else:
            # Evaluation path.  batch_img_metas is list[B] of per-frame meta
            # dicts for the current frame.  Everything below is vectorised
            # over B so that val batch size > 1 is numerically equivalent to
            # running the same samples one by one.
            B = len(batch_img_metas)
            h, w = batch_img_metas[0]['img_shape']

            gt_bboxes_3d = [meta['gt_bboxes_3d'] for meta in batch_img_metas
                            if 'gt_bboxes_3d' in meta]
            gt_labels_3d = [meta['gt_labels_3d'] for meta in batch_img_metas
                            if 'gt_labels_3d' in meta]
            gt_bboxes_2d = [meta.get('gt_bboxes', [])
                            for meta in batch_img_metas]
            gt_labels_2d = [meta.get('gt_labels', [])
                            for meta in batch_img_metas]

            if 'gt_depths' in batch_img_metas[0]:
                gt_depths = torch.stack([meta['gt_depths'] for meta in batch_img_metas]).unsqueeze(1)
            else:
                gt_depths = torch.zeros((B, 1, h, w))
            gt_depths = gt_depths.to(device)
            H, W = h, w

            # cam_aware: list of per-sample tuples -> one stacked tensor per
            # component, shape [B, ...].
            cam_aware = [meta['cam_aware'] for meta in batch_img_metas]
            cam_aware = [torch.stack([x[i] for x in cam_aware], dim=0).to(device)
                         for i in range(len(cam_aware[0]))]
            img_aug_matrix = torch.tensor(
                np.stack([meta['img_aug_matrix'] for meta in batch_img_metas], axis=0)).to(device)
            if 'lidar_aug_matrix' in batch_img_metas[0]:
                lidar_aug_matrix = torch.tensor(
                    np.stack([meta['lidar_aug_matrix'] for meta in batch_img_metas], axis=0)).to(torch.float32)
                bda_rot = torch.tensor(
                    np.stack([meta['bda_rot'] for meta in batch_img_metas], axis=0)).to(torch.float32)
            else:
                lidar_aug_matrix = torch.eye(4).unsqueeze(0).repeat(B, 1, 1)
                bda_rot = lidar_aug_matrix
            lidar_aug_matrix = lidar_aug_matrix.to(device)
            bda_rot = bda_rot.to(device)

            gt_bev_mask = torch.zeros((B, 1, self.bev_h_, self.bev_w_)).to(device)
            batch_img_metas = self.reorganize_lidar2img(batch_img_metas)
            final_lidar2img = torch.stack(
                [torch.Tensor(meta['final_lidar2img']).to(device) for meta in batch_img_metas])

            if 'depth_comple' in batch_img_metas[0]:
                depth_comple = torch.tensor(np.stack(
                    [meta['depth_comple'] for meta in batch_img_metas], axis=0)).to(device).unsqueeze(1)
            else:
                depth_comple = torch.zeros((B, 1, H, W)).to(device)
            if 'radar_depth' in batch_img_metas[0]:
                radar_depth = torch.tensor(np.stack(
                    [meta['radar_depth'] for meta in batch_img_metas], axis=0)).to(device).unsqueeze(1)
            else:
                radar_depth = torch.zeros((B, 1, H, W)).to(device)
            radar_depth = radar_depth.to(torch.float32)

            h, w = batch_img_metas[0]['img_shape']
            h_down, w_down = h // self.downsample, w // self.downsample
            if 'segmentation' in batch_img_metas[0]:
                segmentation = torch.tensor(np.stack(
                    [meta['segmentation'].astype(np.float32) for meta in batch_img_metas],
                    axis=0)).to(device).unsqueeze(1)
                segmentation = _downsample_binary_mask(
                    segmentation, (h_down, w_down))
            else:
                segmentation = torch.zeros((B, 1, h_down, w_down)).to(device)
            if 'bbox_Mask' in batch_img_metas[0]:
                bbox_Mask = torch.tensor(np.stack(
                    [meta['bbox_Mask'] for meta in batch_img_metas], axis=0)).to(device).unsqueeze(1)
            else:
                bbox_Mask = torch.zeros((B, 1, h_down, w_down)).to(device)
            bbox_Mask = _downsample_binary_mask(
                bbox_Mask, (h_down, w_down))

        return batch_img_metas, gt_bboxes_3d, gt_labels_3d, gt_bboxes_2d, gt_labels_2d, depth_comple, bbox_Mask, segmentation, radar_depth, \
            cam_aware, img_aug_matrix, lidar_aug_matrix, bda_rot, gt_depths, gt_bev_mask, final_lidar2img

    def reorganize_lidar2img(self, batch_input_metas):
        """add 'lidar2img' transformation matrix into batch_input_metas.

        Args:
            batch_input_metas (list[dict]): Meta information of multiple inputs
                in a batch.
        Returns:
            batch_input_metas (list[dict]): Meta info with lidar2img added
        """
        for img_metas in batch_input_metas:
            final_cam2img = copy.deepcopy(img_metas['cam2img'])
            final_lidar2img = copy.deepcopy(img_metas['lidar2img'])

            # same as visualization in BEVAug3D
            rots, trans, intrins, post_rots, post_trans = img_metas['cam_aware'][:5]
            final_cam2img[:2, :3] = post_rots[:2, :2] @ final_cam2img[:2, :3]
            final_cam2img[:2, 2] = post_trans[:2] + final_cam2img[:2, 2]
            final_lidar2img = final_cam2img @ img_metas['lidar2cam']
            lidar_aug_matrix = img_metas.get('lidar_aug_matrix')
            if lidar_aug_matrix is None:
                lidar_aug_matrix = np.eye(4)
            final_lidar2img = final_lidar2img @ np.linalg.inv(
                np.asarray(lidar_aug_matrix))
            img_metas['final_lidar2img'] = final_lidar2img

        return batch_input_metas

    def generate_bev_mask(self, gt_bboxes_3d, batch_size, device, occ_threshold):
        # As long as it is occupied, it is 1
        gt_bev_mask = []
        if len(gt_bboxes_3d) != 0:
            bev_cell_size = torch.tensor(self.bev_cell_size).to(device)
            for bsid in range(len(gt_bboxes_3d)):
                bev_mask = torch.zeros(
                    self.bev_grid_shape, dtype=torch.bool, device=device)
                current_boxes = gt_bboxes_3d[bsid]
                if len(current_boxes.tensor) == 0:
                    gt_bev_mask.append(bev_mask)
                    continue
                bbox_corners = gt_bboxes_3d[bsid].corners[:, [0, 2, 4, 6], :2]  # bev corners
                num_rectangles = bbox_corners.shape[0]
                bbox_corners[:, :, 0] = (bbox_corners[:, :, 0] - self.xbound[0]) / bev_cell_size[0]  # id_num, 4, 2
                bbox_corners[:, :, 1] = (bbox_corners[:, :, 1] - self.ybound[0]) / bev_cell_size[1]  # id_num, 4, 2

                # Clipping the AABB of a box that lies completely outside the
                # grid would pin it to a boundary cell and create fake
                # occupancy. Keep only AABBs that intersect the BEV extent.
                corner_min = bbox_corners.min(dim=1).values
                corner_max = bbox_corners.max(dim=1).values
                intersects = (
                    (corner_max[:, 0] >= 0)
                    & (corner_max[:, 1] >= 0)
                    & (corner_min[:, 0] < self.bev_grid_shape[0])
                    & (corner_min[:, 1] < self.bev_grid_shape[1]))
                bbox_corners = bbox_corners[intersects]
                num_rectangles = bbox_corners.shape[0]
                if num_rectangles == 0:
                    gt_bev_mask.append(bev_mask)
                    continue

                # precise bur slow method
                grid_min = torch.floor(
                    torch.min(bbox_corners, axis=1).values).to(torch.int64)
                grid_min[:, 0] = torch.clip(
                    grid_min[:, 0], 0, self.bev_grid_shape[0] - 1)
                grid_min[:, 1] = torch.clip(
                    grid_min[:, 1], 0, self.bev_grid_shape[1] - 1)
                grid_max = torch.ceil(
                    torch.max(bbox_corners, axis=1).values).to(torch.int64)
                grid_max[:, 0] = torch.clip(
                    grid_max[:, 0], 0, self.bev_grid_shape[0] - 1)
                grid_max[:, 1] = torch.clip(
                    grid_max[:, 1], 0, self.bev_grid_shape[1] - 1)
                # 2026-12-15: vectorized rasterization (bit-comparable to the
                # shapely loop; 500-case equivalence test: all differing cells
                # within 2e-3 of the occ_threshold boundary, unbiased — see
                # §320 补遗4). ~200x faster, removes the GT-count-scaled CPU
                # stall that capped GPU7 at ~50% util.
                from mmdet3d.models.utils.bev_rasterize import (
                    rasterize_boxes_torch)
                bev_mask = rasterize_boxes_torch(
                    bbox_corners, grid_min, grid_max, self.bev_grid_shape,
                    occ_threshold)
                # coarse but quick method
                # for i in range(num_rectangles):
                #     bev_mask[grid_min[i, 0]:grid_max[i, 0], grid_min[i, 1]:grid_max[i, 1]] = True
                # save_image(bev_mask[None,None,:,:]*0.99, 'gt_bev_mask.png')
                gt_bev_mask.append(bev_mask)
            gt_bev_mask = torch.stack(gt_bev_mask, dim=0).unsqueeze(1)  # B 1 H W
        else:
            gt_bev_mask = torch.zeros(
                (batch_size, 1, self.bev_grid_shape[0],
                 self.bev_grid_shape[1]),
                dtype=torch.bool, device=device)
        gt_bev_mask = gt_bev_mask.to(torch.bool)
        return gt_bev_mask

    def recording_fps(self, step_all_time):
        self.record_fps['num'] += 1
        self.record_fps['time'] += step_all_time
        if not self.training and self.record_fps['num'] % 50 == 0:
            print(' FPS: %.2f' % (1.0 / step_all_time))
        if not self.training and self.record_fps['num'] == 1296 and not self.training:
            print(' FINAL VOD FPS: %.2f' % (1296 / self.record_fps['time']))

    @master_only
    def draw_gt_pred_figures_3d(self, points, imgs, gt_bboxes_3ds, gt_labels_3ds, img_metas, rescale=False,
                                threshold=0.3,
                                bbox_list=None, override_save_dir=None, **kwargs):
        # if training we should decode the bbox from features 'outs_pts' first
        self.vis_time_box3d += 1
        if not self.vis_time_box3d % self.SAVE_INTERVALS == 0: return

        if override_save_dir:
            figures_path_det3d = override_save_dir
        elif self.training:
            figures_path_det3d = self.figures_path_det3d_train
        else:
            figures_path_det3d = self.figures_path_det3d_test
        os.makedirs(figures_path_det3d, exist_ok=True)

        device = next(self.parameters()).device
        gt_bboxes_3ds = [b.to(device) for b in gt_bboxes_3ds]
        gt_labels_3ds = [l.to(device) for l in gt_labels_3ds]

        # filter out the ignored labels
        gt_bboxes_3ds_filtered = []
        for i in range(len(img_metas)):
            index_mask = (gt_labels_3ds[i] != -1)
            gt_bboxes_3ds_filtered.append(gt_bboxes_3ds[i][index_mask])
        gt_bboxes_3ds = gt_bboxes_3ds_filtered

        outs_pts = kwargs.get('outs_pts')
        if bbox_list is None and outs_pts is not None:
            bbox_results = self.pts_bbox_head.get_bboxes(*outs_pts, img_metas, rescale=rescale)
            bbox_list = [bbox3d2result(bboxes, scores, labels) for bboxes, scores, labels in bbox_results]
        elif bbox_list is None:
            bbox_list = [None] * len(img_metas)

        # starting visualization
        for i in range(imgs.shape[0]):  # batch size
            # preparation
            input_img = np.array(imgs[i].cpu()).transpose(1, 2, 0)
            input_img = input_img * self.std[None, None, :] + self.mean[None, None, :]
            current_bbox_results = bbox_list[i]
            if current_bbox_results and 'boxes_3d' in current_bbox_results:
                pred_bboxes_3d = current_bbox_results['boxes_3d']
                pred_scores_3d = current_bbox_results['scores_3d']
                pred_bboxes_3d = pred_bboxes_3d[pred_scores_3d > threshold].to('cpu')
                if len(pred_bboxes_3d) == 0:
                    pred_bboxes_3d = None
            else:
                pred_bboxes_3d = None

            gt_bboxes_3d = gt_bboxes_3ds[i].to('cpu')
            proj_mat = img_metas[i]["final_lidar2img"]
            img_name = img_metas[i]['filename'].split('/')[-1].split('.')[0]

            # draw in image view
            filename = str(self.vis_time_box3d) + '_' + img_name + '_det3d'

            # draw in bev view
            save_path = os.path.join(figures_path_det3d, str(self.vis_time_box3d) + '_' + img_name + '_det3d_bev.png')
            save_path_paper = os.path.join(figures_path_det3d,
                                           str(self.vis_time_box3d) + '_' + img_name + '_det3d_bev_paper.png')
            point = points[i].cpu().detach().numpy()[:, :3]

            pd_bbox_corners = pred_bboxes_3d.corners[:, [0, 2, 4, 6], :2].numpy()[:, (0, 1, 3, 2),
                              :] if pred_bboxes_3d is not None else None
            gt_bbox_corners = (gt_bboxes_3d.corners[:, [0, 2, 4, 6], :2].numpy()[:, (0, 1, 3, 2), :]
                              if gt_bboxes_3d is not None and len(gt_bboxes_3d.tensor) > 0 else None)

            draw_bev_pts_bboxes(point, gt_bbox_corners, pd_bbox_corners, save_path=save_path, xlim=self.xlim,
                                ylim=self.ylim)

            # for paper figures
            tmp_img_true = custom_draw_lidar_bbox3d_on_img(gt_bboxes_3d, input_img.copy(), proj_mat, img_metas,
                                                           color=(61, 102, 255), thickness=2, scale_factor=3)
            tmp_img_pred = custom_draw_lidar_bbox3d_on_img(pred_bboxes_3d, input_img.copy(), proj_mat, img_metas,
                                                           color=(241, 101, 72), thickness=2, scale_factor=3)
            tmp_img_alls = custom_draw_lidar_bbox3d_on_img(pred_bboxes_3d, tmp_img_true.copy(), proj_mat, img_metas,
                                                           color=(241, 101, 72), thickness=2, scale_factor=3)
            mmcv.imwrite(tmp_img_true, os.path.join(figures_path_det3d, f'{filename}_gt.png'))
            mmcv.imwrite(tmp_img_pred, os.path.join(figures_path_det3d, f'{filename}_pred.png'))
            mmcv.imwrite(tmp_img_alls, os.path.join(figures_path_det3d, f'{filename}.png'))
            draw_paper_bboxes(point, gt_bbox_corners, pd_bbox_corners, save_path=save_path_paper, xlim=self.xlim,
                              ylim=self.ylim)

    @master_only
    def draw_gt_pred_bev(self, gt_bev_mask, bev_mask, bev_mask_logit_sigmoid, img_metas, mask_thre, suffix='former'):
        if suffix == 'former': self.vis_time_bev2d += 1
        if not self.vis_time_bev2d % self.SAVE_INTERVALS == 0: return
        if self.training:
            figures_path_bev2d = self.figures_path_bev2d_train
        else:
            figures_path_bev2d = self.figures_path_bev2d_test

        bev1 = torch.rot90(gt_bev_mask, k=1, dims=(2, 3))
        bev2 = torch.rot90(bev_mask, k=1, dims=(2, 3))
        bev3 = torch.rot90(bev_mask_logit_sigmoid, k=1, dims=(2, 3))
        bev4 = torch.rot90(bev_mask_logit_sigmoid > mask_thre, k=1, dims=(2, 3))
        b, _, h, w = bev1.shape
        frame_1 = 0.5 * torch.ones((1, h, 5)).to(bev_mask_logit_sigmoid.device)
        for i in range(bev_mask.shape[0]):
            img_name = img_metas[i]['filename'].split('/')[-1].split('.')[0]
            save_bev = torch.cat([frame_1, bev1[i], frame_1, bev2[i], frame_1, bev3[i], frame_1, bev4[i], frame_1],
                                 dim=2) * 0.99
            frame_2 = 0.5 * torch.ones((1, 5, save_bev.shape[2])).to(bev_mask_logit_sigmoid.device)
            save_bev = torch.cat([frame_2, save_bev, frame_2], dim=1)
            save_image(save_bev, os.path.join(figures_path_bev2d,
                                              str(self.vis_time_bev2d) + '_' + img_name + '_bev2d_' + suffix + '.png'))

    @master_only
    def draw_bev_feature_map(self, bev_feats, img_metas, bev_feats_name='bev_feats_fusion'):
        # if bev_feats_name=='bev_feats_fusion_refined': self.vis_time_bevnd += 1
        # if not self.vis_time_bevnd % self.SAVE_INTERVALS == 0: return
        if self.training:
            figures_path_bevnd = self.figures_path_bevnd_train
        else:
            figures_path_bevnd = self.figures_path_bevnd_test

        b, _, h, w = bev_feats.shape
        # bev_feats = bev_feats.mean(1).unsqueeze(1) # using mean
        bev_feats_show = bev_feats.max(1, keepdim=True).values  # using max
        # bev_feats_show = torch.rot90(bev_feats_show, k=2, dims=(2, 3))\
        bev_feats_show = torch.flip(bev_feats_show, [2])  # horizontal flip for consistency to gt bev bbox
        for i in range(bev_feats.shape[0]):
            img_name = img_metas[i]['filename'].split('/')[-1].split('.')[0]
            bev_feats_tmp = bev_feats_show[i:i + 1, :, :, :]
            bev_feats_tmp = (bev_feats_tmp - bev_feats_tmp.min()) / (bev_feats_tmp.max() - bev_feats_tmp.min())
            # bev_feats_tmp = (bev_feats_tmp - 0.75)/(1.00 - 0.75)
            if bev_feats_name == 'bev_feats_img': bev_feats_tmp = bev_feats_tmp * 25
            bev_feats_tmp_np = bev_feats_tmp.squeeze().cpu().detach().numpy()
            bev_feats_tmp_colored = plt.cm.viridis(bev_feats_tmp_np)[..., :3]
            bev_feats_tmp_colored = torch.tensor(bev_feats_tmp_colored).permute(2, 0, 1).unsqueeze(0)
            save_image(bev_feats_tmp_colored, os.path.join(figures_path_bevnd,
                                                           str(self.vis_time_bevnd) + '_' + img_name + '_' + bev_feats_name + '.png'))
            if not os.path.exists(figures_path_bevnd):
                # print(f"WARNING: Directory {figures_path_bevnd} does not exist. Creating it...")
                os.makedirs(figures_path_bevnd, exist_ok=True)

    @master_only
    def draw_gt_pred_rangeview(self, img_metas, segs, gts, preds, sigmoids, eroded=False):
        if not eroded: self.vis_time_range += 1
        if not self.vis_time_range % self.SAVE_INTERVALS == 0: return
        if self.training:
            figures_path_range = self.figures_path_range_train
        else:
            figures_path_range = self.figures_path_range_test

        b, _, h, w = gts.shape
        frame_1 = 0.5 * torch.ones((1, 5, w)).to(preds.device)
        for i in range(gts.shape[0]):
            img_name = img_metas[i]['filename'].split('/')[-1].split('.')[0]
            seg = segs[i];
            gt = gts[i];
            pred = preds[i];
            sigmoid = sigmoids[i]
            save_range = torch.cat([frame_1, seg, frame_1, gt, frame_1, pred, frame_1, sigmoid, frame_1], dim=1)
            frame_2 = 0.5 * torch.ones((1, save_range.shape[1], 5)).to(pred.device)
            save_range = torch.cat([frame_2, save_range, frame_2], dim=2)
            if not eroded:
                save_image(save_range,
                           os.path.join(figures_path_range, str(self.vis_time_range) + '_' + img_name + '_range.png'))
            else:
                save_image(save_range, os.path.join(figures_path_range,
                                                    str(self.vis_time_range) + '_' + img_name + '_range_eroded.png'))

    @master_only
    def draw_pts_completion(self, img_metas, gt_points, pd_points, gt_bboxes_3d=None, gt_labels_3d=None,
                            plot_mode='distance', points_type='pointpainting'):
        if points_type == 'voxelpainting': self.vis_time_point += 1
        if not self.vis_time_point % self.SAVE_INTERVALS == 0: return
        if self.training:
            figures_path_point = self.figures_path_point_train
        else:
            figures_path_point = self.figures_path_point_test

        for i in range(len(img_metas)):
            img_name = img_metas[i]['filename'].split('/')[-1].split('.')[0]
            fig, axes = plt.subplots(1, 2, figsize=(20, 10))

            for ax, points, title in zip(axes, [gt_points, pd_points], ['Raw Points', 'Virtual Points']):
                points = points[i][(self.xlim[0] <= points[i][:, 0]) & (points[i][:, 0] <= self.xlim[1]) & \
                                   (self.ylim[0] <= points[i][:, 1]) & (points[i][:, 1] <= self.ylim[1])]
                ax.set_xlim(self.xlim[0], self.xlim[1])
                ax.set_ylim(self.ylim[0], self.ylim[1])
                ax.autoscale(False)

                # plot points
                points = points.cpu().detach().numpy()
                x = points[:, 0]
                y = points[:, 1]
                if plot_mode == 'distance':
                    intensities = np.clip(np.sqrt(x ** 2 + y ** 2) / 60, 0, 1)
                    colors = plt.cm.gray(intensities)
                if plot_mode == 'RCS':
                    norm_max = np.max(gt_points[i].cpu().detach().numpy()[:, 3])
                    norm_min = np.min(gt_points[i].cpu().detach().numpy()[:, 3])
                    intensities = np.clip((points[:, 3] - norm_min) / (norm_max - norm_min), 0, 1)
                    colors = plt.cm.jet(intensities)
                if plot_mode == 'v_r_compensated':
                    norm_max = np.max(gt_points[i].cpu().detach().numpy()[:, 4])
                    norm_min = np.min(gt_points[i].cpu().detach().numpy()[:, 4])
                    intensities = np.clip((points[:, 4] - norm_min) / (norm_max - norm_min), 0, 1)
                    colors = plt.cm.jet(intensities)
                if plot_mode == 'logits':
                    norm_max = np.max(points[:, -1])
                    norm_min = np.min(points[:, -1])
                    intensities = np.clip((points[:, -1] - norm_min) / (norm_max - norm_min), 0, 1)
                    intensities = 1 - intensities
                    intensities = intensities * 0.6 + 0.2  # 0.2 - 0.8
                    colors = plt.cm.gray(intensities)
                if plot_mode == 'context_pointpainting':
                    context = np.sum(points[:, 5:], axis=-1)
                    norm_max = np.max(np.sum(gt_points[i].cpu().detach().numpy()[:, 5:], axis=-1))
                    norm_min = np.min(np.sum(gt_points[i].cpu().detach().numpy()[:, 5:], axis=-1))
                    intensities = np.clip((context - norm_min) / (norm_max - norm_min), 0, 1)
                    colors = plt.cm.jet(intensities)
                if plot_mode == 'context_voxelpainting':
                    context = np.sum(points[:, 5:], axis=-1)
                    norm_max = np.max(np.sum(gt_points[i].cpu().detach().numpy()[:, 5:], axis=-1))
                    norm_min = np.min(np.sum(gt_points[i].cpu().detach().numpy()[:, 5:], axis=-1))
                    intensities = np.clip((context - norm_min) / (norm_max - norm_min), 0, 1)
                    intensities = 1 - intensities
                    intensities = intensities * 0.6 + 0.2  # 0.2 - 0.8
                    colors = plt.cm.gray(intensities)
                    sorted_indices = np.argsort(-intensities)
                    x = x[sorted_indices]
                    y = y[sorted_indices]
                    colors = colors[sorted_indices]
                ax.scatter(x, y, c=colors, s=15)  # alpha=0.5

                # plot bboxes
                if gt_bboxes_3d is not None:
                    if len(gt_bboxes_3d) != 0:
                        gt_bboxes_3d_filtered = gt_bboxes_3d[i][gt_labels_3d[i] != -1]
                        if len(gt_bboxes_3d_filtered) != 0:
                            gt_bbox_corners = gt_bboxes_3d_filtered.corners[:, [0, 2, 4, 6], :2]
                            gt_bbox_corners = gt_bbox_corners.cpu().detach().numpy()[:, (0, 1, 3, 2), :]  # clock_corners
                            for bbox in gt_bbox_corners:
                                polygon = patches.Polygon(bbox, closed=True, edgecolor='red', linewidth=1, fill=False)
                                ax.add_patch(polygon)

                ax.set_xlabel('X (m)')
                ax.set_ylabel('Y (m)')
                ax.set_title(f'Point cloud and bboxes under BEV - {title}')
                ax.grid(True)

            save_path = os.path.join(figures_path_point,
                                     str(self.vis_time_point) + '_' + img_name + '_' + points_type + '.png')
            plt.savefig(save_path)
            plt.close(fig)
