
import torch
from mmcv.ops import diff_iou_rotated_3d
from torch import nn as nn

from mmdet.models.losses.utils import weighted_loss
from ..builder import LOSSES


def _bottom_to_center_z(boxes):
    """Convert bottom-centre boxes to the centre-z convention.

    The MMDetection3D box coder and detector use bottom-centre ``z``. MMCV's
    ``diff_iou_rotated_3d`` expects gravity-centre ``z`` and height ``h``.
    The conversion must stay attached to autograd; this helper deliberately
    does not use ``no_grad`` or ``detach``.
    """
    if boxes.shape[-1] < 7:
        raise ValueError('rotated 3D boxes need at least 7 values')
    converted = boxes.clone()
    converted[..., 2] = boxes[..., 2] + boxes[..., 5] * 0.5
    return converted


@weighted_loss
def rotated_iou_3d_loss(pred, target, box_origin='center'):
    """Calculate the differentiable IoU loss of matching rotated 3D boxes.

    Note that predictions and targets are one-to-one corresponded.

    Args:
        pred (torch.Tensor): Bbox predictions with shape [N, 7+]
            (x, y, z, w, l, h, alpha).
        target (torch.Tensor): Bbox targets with shape [N, 7+]
            (x, y, z, w, l, h, alpha).
        box_origin (str): ``z`` convention shared by ``pred`` and ``target``.
            Use ``'center'`` for MMCV's native convention or ``'bottom'`` for
            the detector's bottom-centre boxes. ``'bottom'`` converts
            ``z_center = z_bottom + h / 2`` before calling the differentiable
            kernel.

    Returns:
        torch.Tensor: Element-wise IoU loss between predictions and targets.
    """
    if box_origin not in ('center', 'bottom'):
        raise ValueError("box_origin must be 'center' or 'bottom'")
    if pred.shape != target.shape or pred.ndim != 2 or pred.shape[1] < 7:
        raise ValueError('pred and target must be matching [N, 7+] tensors')
    if not torch.isfinite(pred).all() or not torch.isfinite(target).all():
        raise ValueError('rotated IoU boxes must be finite')
    if box_origin == 'bottom':
        pred = _bottom_to_center_z(pred)
        target = _bottom_to_center_z(target)
    iou_loss = 1 - diff_iou_rotated_3d(pred.unsqueeze(0),
                                       target.unsqueeze(0))[0]
    return iou_loss


@LOSSES.register_module()
class RotatedIoU3DLoss(nn.Module):
    """Calculate the IoU loss (1-IoU) of rotated bounding boxes.

    Args:
        reduction (str): Method to reduce losses.
            The valid reduction method are none, sum or mean.
        loss_weight (float, optional): Weight of loss. Defaults to 1.0.
        box_origin (str, optional): ``z`` convention shared by prediction and
            target. ``'center'`` preserves the historical MMCV contract;
            ``'bottom'`` explicitly converts detector bottom-centre boxes to
            centre-z before invoking the differentiable kernel. Defaults to
            ``'center'`` for backward compatibility.
    """

    def __init__(self, reduction='mean', loss_weight=1.0,
                 box_origin='center'):
        super().__init__()
        if box_origin not in ('center', 'bottom'):
            raise ValueError("box_origin must be 'center' or 'bottom'")
        self.reduction = reduction
        self.loss_weight = loss_weight
        self.box_origin = box_origin

    def forward(self,
                pred,
                target,
                weight=None,
                avg_factor=None,
                reduction_override=None,
                **kwargs):
        """Forward function of loss calculation.

        Args:
            pred (torch.Tensor): Bbox predictions with shape [..., 7]
                (x, y, z, w, l, h, alpha).
            target (torch.Tensor): Bbox targets (gt) with shape [..., 7]
                (x, y, z, w, l, h, alpha).
            weight (torch.Tensor | float, optional): Weight of loss.
                Defaults to None.
            avg_factor (int, optional): Average factor that is used to average
                the loss. Defaults to None.
            reduction_override (str, optional): Method to reduce losses.
                The valid reduction method are 'none', 'sum' or 'mean'.
                Defaults to None.

        Returns:
            torch.Tensor: IoU loss between predictions and targets.
        """
        if weight is not None and not torch.any(weight > 0):
            return pred.sum() * weight.sum()  # 0
        assert reduction_override in (None, 'none', 'mean', 'sum')
        reduction = (
            reduction_override if reduction_override else self.reduction)
        if weight is not None and weight.dim() > 1:
            weight = weight.mean(-1)
        loss = self.loss_weight * rotated_iou_3d_loss(
            pred,
            target,
            weight,
            reduction=reduction,
            avg_factor=avg_factor,
            box_origin=self.box_origin,
            **kwargs)

        return loss
