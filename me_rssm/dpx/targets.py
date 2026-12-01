"""DPx target encodings (prereg docs/evidence/r1_dpx_prereg_20261201.json).

All functions are pure CPU tensor ops with no learned parameters.

Components
----------
- Binned soft quality targets (PartA2 blood-line, ``parta2_bbox_head.py``
  ``_get_target_single``: above-threshold=1 / below-threshold=0 / fuzzy band
  ``iou*2 - 0.5``), with per-class thresholds (Ped/Cyc 0.25, Car/Truck 0.5).
- Canonical residual encode/decode: candidate-frame relative encoding
  (rotate the GT-centre offset into the candidate yaw frame) with the same
  sin-difference yaw convention as ``sgcb_head._sgcb_aux_losses``
  (``cos(pr)*sin(gr) - sin(pr)*cos(gr)`` = ``sin(gr - pr)``).
- Positive matching for the reg head: wide positive definition aligned with
  the recoverable band (IoU >= 0.1 OR same-class GT horizontal centre
  distance <= 2 m), one server per GT (highest IoU wins) so duplicate
  candidates never double-serve; unmatched boxes get reg weight 0.
"""
import math

import torch

# Prereg: pos thresholds Ped/Cyc=0.25, Car/Truck=0.5; class order is fixed
# ('Pedestrian', 'Cyclist', 'Car', 'Truck') — checked against dataset order
# by the dump script.
DEFAULT_POS_THRESHOLDS = (0.25, 0.25, 0.5, 0.5)
# Negative thresholds are parameterized. The PartA2 soft-target formula
# ``iou*2 - 0.5`` crosses zero at iou=0.25, so 0.25 keeps every fuzzy-band
# value in [0, 1) for all classes (for Ped/Cyc the band is empty).
DEFAULT_NEG_THRESHOLDS = (0.25, 0.25, 0.25, 0.25)

# Physical clamp fuse for Head-G (prereg: "无激活路径 clamp，物理 clamp 只作
# 远处保险丝如 trans<=1.0m/size<=0.5m/yaw<=0.3rad 且默认远离典型值").
# Applied only at decode time, never inside the network.
DEFAULT_CLAMP = dict(max_trans_m=1.0, max_size_delta_m=0.5, max_yaw_rad=0.3)

POS_IOU_THRESHOLD = 0.1      # wide positive definition (prereg head_G)
POS_CENTER_DIST_M = 2.0      # GT horizontal centre distance alternative


def bin_soft_targets(iou, class_ids, pos_thresholds=DEFAULT_POS_THRESHOLDS,
                     neg_thresholds=DEFAULT_NEG_THRESHOLDS):
    """Binned soft quality target per box.

    Args:
        iou (Tensor): [N] same-class max IoU of each box, values in [0, 1].
        class_ids (Tensor): [N] int class ids in ``[0, num_classes)``.
        pos_thresholds / neg_thresholds: sequence of per-class thresholds.

    Returns:
        (target, weight): both [N] float tensors. Above the class pos
        threshold -> 1.0; below the class neg threshold -> 0.0; fuzzy band ->
        ``iou*2 - 0.5`` (PartA2 ``_get_target_single`` lines 421-427).
    """
    if iou.ndim != 1 or class_ids.shape != iou.shape:
        raise ValueError('expected matching [N] iou and class_ids')
    if not torch.isfinite(iou).all() or (iou < 0).any() or (iou > 1).any():
        raise ValueError('iou must be finite probabilities in [0, 1]')
    pos_t = iou.new_tensor(list(pos_thresholds))[class_ids]
    neg_t = iou.new_tensor(list(neg_thresholds))[class_ids]
    target = torch.where(iou >= pos_t, iou.new_tensor(1.0),
                         torch.where(iou < neg_t, iou.new_tensor(0.0),
                                     iou * 2.0 - 0.5))
    weight = torch.ones_like(target)
    return target, weight


def sin_diff(pred_yaw, gt_yaw):
    """sin(gt_yaw - pred_yaw) in the sgcb_head convention.

    Mirrors ``sgcb_head._sgcb_aux_losses``:
    ``cos(pr)*sin(gr) - sin(pr)*cos(gr)``.
    """
    pr, gr = pred_yaw, gt_yaw
    return torch.cos(pr) * torch.sin(gr) - torch.sin(pr) * torch.cos(gr)


def encode_canonical_residual(cand_boxes, gt_boxes):
    """Encode GT boxes as canonical residuals relative to candidate boxes.

    Args:
        cand_boxes (Tensor): [N, 7] bottom-centre boxes
            ``[x, y, z, w, l, h, yaw]`` (LiDAR convention, same as
            ``iou3d_quality``).
        gt_boxes (Tensor): [N, 7] matching GT boxes.

    Returns:
        Tensor [N, 7] canonical residual
        ``[dx, dy, dz, dw, dl, dh, sin(dyaw)]`` where (dx, dy) is the
        GT-centre offset rotated into the candidate yaw frame, sizes are
        physical metre differences and the yaw residual uses the sgcb
        sin-difference convention. Zero residual == identity.
    """
    if cand_boxes.shape != gt_boxes.shape or cand_boxes.shape[-1] < 7:
        raise ValueError('cand/gt boxes must have matching [N, 7+] shape')
    cand = cand_boxes[..., :7].double()
    gt = gt_boxes[..., :7].double()
    yaw = cand[..., 6]
    cos, sin = torch.cos(yaw), torch.sin(yaw)
    ox = gt[..., 0] - cand[..., 0]
    oy = gt[..., 1] - cand[..., 1]
    # R(-yaw) @ (ox, oy): rotate the world offset into the candidate frame.
    dx = cos * ox + sin * oy
    dy = -sin * ox + cos * oy
    dz = gt[..., 2] - cand[..., 2]
    dsize = gt[..., 3:6] - cand[..., 3:6]
    dyaw_sin = sin_diff(yaw, gt[..., 6])
    return torch.cat([dx[..., None], dy[..., None], dz[..., None],
                      dsize, dyaw_sin[..., None]], dim=-1)


def clamp_residual(residual, clamp=DEFAULT_CLAMP):
    """Physical far-from-typical-value fuse (decode-time only).

    Per-component absolute clamps in physical units; the yaw residual is
    carried as ``sin(dyaw)`` so the clamp is applied to ``sin(+-max_yaw)``.
    """
    max_t = float(clamp['max_trans_m'])
    max_s = float(clamp['max_size_delta_m'])
    max_yaw_sin = math.sin(float(clamp['max_yaw_rad']))
    # Functional (no in-place): the fuse is gradient-identity inside bounds.
    return torch.cat([
        residual[..., 0:3].clamp(-max_t, max_t),
        residual[..., 3:6].clamp(-max_s, max_s),
        residual[..., 6:7].clamp(-max_yaw_sin, max_yaw_sin),
    ], dim=-1)


def decode_canonical_residual(cand_boxes, residual, clamp=None):
    """Apply canonical residuals to candidate boxes (Head-G decode).

    Args:
        cand_boxes (Tensor): [N, 7+] bottom-centre candidate boxes.
        residual (Tensor): [N, 7] canonical residual from
            :func:`encode_canonical_residual`.
        clamp (dict | None): optional physical fuse (default
            :data:`DEFAULT_CLAMP` values when ``'default'``; ``None``
            disables). Pass a dict to override.

    Returns:
        Tensor [N, 7] refined boxes. Zero residual reproduces the candidate
        exactly (identity start, prereg ``head_G`` zero-initialization).
    """
    if residual.shape[-1] != 7 or cand_boxes.shape[-1] < 7:
        raise ValueError('expected [N, 7] residual and [N, 7+] boxes')
    if residual.shape[0] != cand_boxes.shape[0]:
        raise ValueError('residual/box count mismatch')
    cand = cand_boxes[..., :7].double()
    res = residual.double()
    if clamp is not None:
        res = clamp_residual(res, clamp)
    yaw = cand[..., 6]
    cos, sin = torch.cos(yaw), torch.sin(yaw)
    # R(+yaw) @ (dx, dy): back to the world frame.
    ox = cos * res[..., 0] - sin * res[..., 1]
    oy = sin * res[..., 0] + cos * res[..., 1]
    size = cand[..., 3:6] + res[..., 3:6]
    dyaw = torch.asin(res[..., 6])
    out = torch.cat([
        (cand[..., 0] + ox)[..., None],
        (cand[..., 1] + oy)[..., None],
        (cand[..., 2] + res[..., 2])[..., None],
        size,
        (yaw + dyaw)[..., None],
    ], dim=-1)
    return out.to(cand_boxes.dtype)


def pairwise_bev_iou_rotated(boxes, others):
    """N x M rotated BEV IoU, mirroring the verified convention of
    ``mmdet3d.models.dense_heads.iou3d_quality.aligned_bottom_iou3d``
    (columns [x, y, w, l, yaw], ``clockwise=True``).
    """
    from mmcv.ops import box_iou_rotated
    if boxes.ndim != 2 or boxes.shape[1] < 7 or others.ndim != 2 \
            or others.shape[1] < 7:
        raise ValueError('expected [N, 7+] bottom-centre boxes')
    if len(boxes) == 0 or len(others) == 0:
        return boxes.new_zeros(len(boxes), len(others))
    a = boxes[:, [0, 1, 3, 4, 6]].float().contiguous()
    b = others[:, [0, 1, 3, 4, 6]].float().contiguous()
    return box_iou_rotated(a, b, aligned=False, clockwise=True)


def match_positives(cand_boxes, cand_labels, gt_boxes, gt_labels,
                    iou_matrix=None, pos_iou_threshold=POS_IOU_THRESHOLD,
                    pos_center_dist=POS_CENTER_DIST_M):
    """Wide positive definition with one server per GT.

    A candidate is a positive for a GT iff the classes match AND
    (IoU >= ``pos_iou_threshold`` OR horizontal centre distance <=
    ``pos_center_dist``). Among the candidates positive to one GT, only the
    highest-IoU one is served (ties broken by smaller distance, then lower
    index) — duplicate candidates never double-serve the same GT.

    Args:
        cand_boxes (Tensor): [N, 7+] candidate boxes.
        cand_labels (Tensor): [N] candidate class ids.
        gt_boxes (Tensor): [M, 7+] GT boxes.
        gt_labels (Tensor): [M] GT class ids.
        iou_matrix (Tensor | None): optional precomputed [N, M] IoU.

    Returns:
        dict with
        ``reg_mask``  [N] float, 1.0 for the boxes that serve a GT,
        ``gt_index``  [N] long, serving GT index or -1,
        ``iou_matrix`` [N, M] same-class-masked IoU (0 across classes).
    """
    if cand_boxes.ndim != 2 or gt_boxes.ndim != 2:
        raise ValueError('expected [N, 7+] cand and [M, 7+] gt boxes')
    n, m = len(cand_boxes), len(gt_boxes)
    device = cand_boxes.device
    if m == 0 or n == 0:
        return dict(reg_mask=cand_boxes.new_zeros(n),
                    gt_index=torch.full((n,), -1, dtype=torch.long,
                                        device=device),
                    iou_matrix=cand_boxes.new_zeros(n, m))
    same_class = cand_labels[:, None].long() == gt_labels[None, :].long()
    if iou_matrix is None:
        iou_matrix = pairwise_bev_iou_rotated(cand_boxes, gt_boxes)
    iou_matrix = iou_matrix.float() * same_class.float()
    centers = torch.stack([
        (cand_boxes[:, 0][:, None] - gt_boxes[:, 0][None, :]).abs(),
        (cand_boxes[:, 1][:, None] - gt_boxes[:, 1][None, :]).abs(),
    ], dim=-1)
    dist = centers.pow(2).sum(-1).sqrt()
    positive = same_class & ((iou_matrix >= pos_iou_threshold) |
                             (dist <= pos_center_dist))
    reg_mask = torch.zeros(n, dtype=torch.float32, device=device)
    gt_index = torch.full((n,), -1, dtype=torch.long, device=device)
    # Per GT: argmax IoU among its positives; ties broken by smaller centre
    # distance, then lowest candidate index (argmin picks the first minimum).
    inf = float('inf')
    iou_pos = torch.where(positive, iou_matrix,
                          torch.full_like(iou_matrix, -1.0))
    best_iou = iou_pos.max(dim=0).values                      # [M], -1 = none
    is_best = positive & (iou_matrix == best_iou[None, :])
    dist_best = torch.where(is_best, dist, torch.full_like(dist, inf))
    best_cand = dist_best.argmin(dim=0)                       # [M]
    served = torch.isfinite(dist_best.min(dim=0).values)
    if served.any():
        reg_mask[best_cand[served]] = 1.0
        gt_index[best_cand[served]] = \
            torch.nonzero(served, as_tuple=False).reshape(-1)
    return dict(reg_mask=reg_mask, gt_index=gt_index,
                iou_matrix=iou_matrix)


def box_geom_feats(boxes):
    """Geometry features for Head-Q input: [z, w, l, h, sin(yaw), cos(yaw)].

    Position (x, y) is intentionally excluded: the residual head already
    consumes it in canonical form and absolute ego position is not a quality
    signal (prereg ``inputs`` lists box geometry, not ego coordinates).
    """
    if boxes.ndim != 2 or boxes.shape[1] < 7:
        raise ValueError('expected [N, 7+] boxes')
    return torch.stack([
        boxes[:, 2], boxes[:, 3], boxes[:, 4], boxes[:, 5],
        torch.sin(boxes[:, 6]), torch.cos(boxes[:, 6]),
    ], dim=-1)
