"""True 3D quality helpers, independent of detector registries.

Decoded boxes are LiDAR bottom-centre [x,y,z,w,l,h,yaw]. Quality is a detached
supervision target; this module does not introduce a differentiable IoU loss.
"""
import torch


def finite_bottom_box_mask(boxes):
    """Rows that can participate in a physical bottom-centre IoU."""
    if boxes.ndim != 2 or boxes.shape[1] < 7:
        raise ValueError('expected bottom-centre [N,7+] boxes')
    geometry = boxes[:, :7]
    return (torch.isfinite(geometry).all(dim=1) &
            (geometry[:, 3:6] > 0).all(dim=1))


@torch.no_grad()
def aligned_bottom_iou3d(prediction, target):
    """Exact aligned rotated IoU without materializing an NxN overlap matrix."""
    from mmcv.ops import box_iou_rotated
    if prediction.shape != target.shape or prediction.ndim != 2 or prediction.shape[1] < 7:
        raise ValueError('aligned boxes must have matching [N,7+] shape')
    a, b = prediction[:, :7].float(), target[:, :7].float()
    if not finite_bottom_box_mask(a).all() or not finite_bottom_box_mask(b).all():
        raise ValueError('nonfinite or degenerate decoded quality boxes')
    if len(a) == 0:
        return a.new_empty(0)
    # Same physical yaw convention as this repository's verified box-query IoU.
    bev = box_iou_rotated(a[:, [0,1,3,4,6]].contiguous(),
                         b[:, [0,1,3,4,6]].contiguous(),
                         aligned=True, clockwise=True).reshape(-1).clamp(0, 1)
    area_a, area_b = a[:,3]*a[:,4], b[:,3]*b[:,4]
    intersection_area = bev * (area_a + area_b) / (1 + bev)
    height = (torch.minimum(a[:,2]+a[:,5], b[:,2]+b[:,5]) -
              torch.maximum(a[:,2], b[:,2])).clamp_min(0)
    intersection = intersection_area * height
    union = area_a*a[:,5] + area_b*b[:,5] - intersection
    return (intersection / union.clamp_min(torch.finfo(torch.float32).tiny)).clamp(0, 1)


def fuse_iou3d_scores(scores, quality, foreground_classes, selected_classes=None):
    """Fixed sqrt fusion; preserve non-selected classes and softmax background."""
    if scores.ndim != 2 or quality.shape != (len(scores),):
        raise ValueError('one quality value required per anchor')
    if not torch.isfinite(quality).all() or ((quality < 0) | (quality > 1)).any():
        raise ValueError('quality must be finite probabilities')
    if scores.shape[1] < foreground_classes:
        raise ValueError('missing foreground score columns')
    indices = list(range(foreground_classes)) if selected_classes is None else list(selected_classes)
    if (not indices or len(set(indices)) != len(indices) or
            any(not isinstance(c, int) or not 0 <= c < foreground_classes for c in indices)):
        raise ValueError('invalid quality-fusion class IDs')
    result = scores.clone()
    result[:, indices] = (scores[:, indices] * quality[:, None]).sqrt()
    return result


def fuse_iou3d_scores_per_class(scores, quality, selected_classes=None):
    """Apply each anchor's class-specific quality to matching class scores."""
    if scores.ndim != 2 or quality.shape != scores.shape:
        raise ValueError('per-class quality must match the score matrix')
    if not torch.isfinite(quality).all() or ((quality < 0) | (quality > 1)).any():
        raise ValueError('quality must be finite probabilities')
    indices = list(range(scores.shape[1])) if selected_classes is None else list(selected_classes)
    if (not indices or len(set(indices)) != len(indices) or
            any(not isinstance(c, int) or not 0 <= c < scores.shape[1]
                for c in indices)):
        raise ValueError('invalid quality-fusion class IDs')
    result = scores.clone()
    result[:, indices] = (scores[:, indices] * quality[:, indices]).sqrt()
    return result


@torch.no_grad()
def max_bottom_iou3d(prediction, target, chunk_size=128):
    """Max geometric overlap to valid annotated GT, including recovered negatives.

    Quality is per-anchor/class-agnostic; classification owns semantic identity.
    Empty GT means geometric quality zero.
    """
    if prediction.ndim != 2 or target.ndim != 2 or prediction.shape[1] < 7 or target.shape[1] < 7:
        raise ValueError('expected bottom-centre [N,7+] boxes')
    if chunk_size <= 0:
        raise ValueError('positive overlap chunk size required')
    valid = finite_bottom_box_mask(prediction)
    if not valid.all():
        result = prediction.new_zeros(len(prediction), dtype=torch.float32)
        if valid.any():
            result[valid] = max_bottom_iou3d(
                prediction[valid], target, chunk_size=chunk_size)
        return result
    if not len(target):
        return prediction.new_zeros(len(prediction), dtype=torch.float32)
    values = []
    for start in range(0, len(prediction), chunk_size):
        a = prediction[start:start+chunk_size, :7]
        b = target[:, :7]
        p = a[:,None,:].expand(-1,len(b),-1).reshape(-1,7)
        t = b[None,:,:].expand(len(a),-1,-1).reshape(-1,7)
        values.append(aligned_bottom_iou3d(p,t).reshape(len(a),len(b)).max(dim=1).values)
    return torch.cat(values) if values else prediction.new_empty(0, dtype=torch.float32)
