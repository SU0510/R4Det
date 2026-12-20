"""Lidar-convention rotated 3D IoU loss.

mmcv's ``diff_iou_rotated_3d`` measures yaw with the opposite sign from the
mmdet3d lidar box convention used by this detector's bbox coder and by the
TJ4D evaluator (validated 2026-10-25: with yaw negated the kernel matches the
evaluator's ``d3_box_overlap`` to max 4.6e-2 / mean 8e-3 IoU on 2000 random
near-band pairs, residual unstructured fp32 polygon noise; without negation
the mismatch is max 0.69 and the earlier dense-head G arm trained against that
wrong geometry).  This wrapper negates yaw and converts bottom-z to centre-z,
so the head can feed decoded [x, y, z, w, l, h, yaw] boxes directly.
"""

import os

import torch
from mmcv.ops import diff_iou_rotated_3d

from ..builder import LOSSES

# A decoded box with a zero or negative extent makes the polygon kernel divide
# by a zero union and return inf/NaN; the class-conditional arm hit this at ep2
# (2026-10-26) after the all-class arm survived 21 epochs, so the fragility is
# latent in the kernel rather than caused by the class mask.  Extents are
# clamped to a centimetre and centres to a sane range before the kernel, which
# is an identity for every box the detector actually emits.
SAFE_MIN_EXTENT = 0.05
SAFE_MAX_CENTER = 1.0e5
DIAG_ENV = 'R4DET_IOU_DIAG_PATH'
_DIAG_WARNED = [0]


def lidar_to_kernel(boxes):
    if boxes.shape[-1] < 7:
        raise ValueError('rotated 3D boxes need at least 7 values')
    center_z = (boxes[..., 2] + boxes[..., 5] * 0.5).unsqueeze(-1)
    return torch.cat([
        boxes[..., 0:2], center_z, boxes[..., 3:6],
        (-boxes[..., 6]).unsqueeze(-1), boxes[..., 7:]], dim=-1)


def sanitize_boxes(boxes):
    """Make decoded boxes safe for the polygon kernel (gradient-safe)."""
    clean = torch.nan_to_num(
        boxes, nan=0.0, posinf=SAFE_MAX_CENTER, neginf=-SAFE_MAX_CENTER)
    centre = clean[..., 0:3].clamp(-SAFE_MAX_CENTER, SAFE_MAX_CENTER)
    extent = clean[..., 3:6].clamp(min=SAFE_MIN_EXTENT)
    return torch.cat([centre, extent, clean[..., 6:]], dim=-1)


def report_nonfinite_iou(iou, pred, target):
    """Record where the kernel still returned non-finite IoU, then zero it."""
    bad = ~torch.isfinite(iou)
    count = int(bad.sum())
    _DIAG_WARNED[0] += 1
    if _DIAG_WARNED[0] <= 5 or _DIAG_WARNED[0] % 100 == 0:
        message = ('rotated IoU loss: {} non-finite pairs (occurrence {}); '
                   'pred extent min {} target extent min {}').format(
                       count, _DIAG_WARNED[0],
                       float(pred[:, 3:6].min()), float(target[:, 3:6].min()))
        path = os.environ.get(DIAG_ENV)
        if path:
            with open(path, 'a') as handle:
                handle.write('step_report {}\n'.format(message))
        print('WARNING ' + message, flush=True)
    return torch.nan_to_num(iou, nan=0.0, posinf=0.0, neginf=0.0)


@LOSSES.register_module()
class RotatedIoU3DLossLidar(torch.nn.Module):
    """1 - IoU between one-to-one corresponded decoded lidar boxes.

    Args:
        loss_weight (float): scale of the added term.
        class_weights (list[float] | None): optional per-class multiplier on
            each box's IoU term, indexed by the assigned class label.  Classes
            scored at IoU 0.25 gain little from a 0.5-targeted geometric push
            and can be traded away for the 0.5 classes, so their contribution
            can be damped or zeroed.
    """

    def __init__(self, loss_weight=1.0, class_weights=None):
        super().__init__()
        self.loss_weight = loss_weight
        self.class_weights = (None if class_weights is None else
                              [float(value) for value in class_weights])

    @property
    def needs_labels(self):
        return self.class_weights is not None

    def forward(self, pred, target, weight=None, avg_factor=None,
                labels=None, **kwargs):
        if pred.shape != target.shape or pred.ndim != 2 or pred.shape[1] < 7:
            raise ValueError('pred/target must be matching [N, 7+] tensors')
        pred = sanitize_boxes(pred)
        target = sanitize_boxes(target)
        iou = diff_iou_rotated_3d(
            lidar_to_kernel(pred).unsqueeze(0),
            lidar_to_kernel(target).unsqueeze(0))[0]
        if not torch.isfinite(iou).all():
            iou = report_nonfinite_iou(iou, pred, target)
        loss = 1 - iou
        if weight is not None:
            # anchors' bbox weights are per-code; average them for a per-box
            # scalar weight so the IoU term stays comparable to the config's
            # loss_weight scale
            box_weight = weight.mean(dim=-1)
            loss = loss * box_weight
        if self.class_weights is not None:
            if labels is None:
                raise ValueError('class_weights set but no labels were passed')
            table = loss.new_tensor(self.class_weights)
            loss = loss * table[labels.long()]
        if avg_factor is not None and avg_factor > 0:
            loss = loss.sum() / avg_factor
        else:
            loss = loss.mean()
        return loss * self.loss_weight
