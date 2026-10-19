"""Repairable-only Truck w/l/h targets for the frozen-observation reader.

This module is intentionally independent of the detector package so its target
contract can be tested on CPU.  Boxes are LiDAR bottom-centre [x,y,z,w,l,h,yaw].
Only w/l/h change: bottom z, xy and yaw remain bit-exact.
"""
import importlib.util
from pathlib import Path

import torch


def _load_reader():
    path = Path(__file__).with_name('reader.py')
    spec = importlib.util.spec_from_file_location('bq_truck_size_reader_runtime', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


reader = _load_reader()


def empty_targets(device=None, count=0):
    """Return identity targets for every proposal, including no-GT frames."""
    device = device or torch.device('cpu')
    return dict(
        target_code=torch.zeros((count, 3), device=device),
        repairable=torch.zeros(count, dtype=torch.bool, device=device),
        original_tp=torch.zeros(count, dtype=torch.bool, device=device),
        out_of_bound=torch.zeros(count, dtype=torch.bool, device=device),
        source_iou=torch.zeros(count, device=device),
        teacher_iou=torch.zeros(count, device=device),
        teacher_boxes=torch.zeros((count, 7), device=device),
        assigned_gt=torch.zeros(count, dtype=torch.long, device=device))


@torch.no_grad()
def build_targets(proposals, gt_boxes, gt_labels, bound=0.7):
    """Build reachable positives and identity negatives from real proposals.

    A proposal is repairable iff no same-class GT is already matched at 0.5,
    every GT dimension is reachable under the log bound, and the best bounded
    GT-size replacement crosses 0.5.  All other real proposals target exactly
    zero.  The score threshold is deliberately not used to define a target.
    """
    if proposals.ndim != 2 or proposals.shape[1] != 7:
        raise ValueError('proposals must be [N,7]')
    if bound <= 0:
        raise ValueError('dimension bound must be positive')
    truth = gt_boxes[gt_labels == 3]
    if len(proposals) == 0:
        return empty_targets(proposals.device)
    if len(truth) == 0:
        # A real Truck proposal without a same-frame Truck GT is a hard
        # negative: it must consume the sample while preserving identity.
        return empty_targets(proposals.device, len(proposals))

    source_iou = reader.overlaps(proposals, truth).reshape(len(proposals), len(truth))
    raw_code = (truth[None, :, 3:6] / proposals[:, None, 3:6]).log()
    within_bound = raw_code.abs() <= bound

    teacher_iou = proposals.new_zeros((len(proposals), len(truth)))
    for index in range(len(truth)):
        code = raw_code[:, index].clamp(-bound, bound)
        candidate = reader.update_box_dimensions(
            proposals, code, (bound, bound, bound))
        teacher_iou[:, index] = reader.overlaps(
            candidate, truth[index:index + 1])[:, 0]
    teacher_iou = teacher_iou.masked_fill(~within_bound.all(dim=2), -1.)

    best_iou, assigned = teacher_iou.max(dim=1)
    source_best = source_iou[torch.arange(len(proposals), device=proposals.device), assigned]
    original_tp = source_iou.max(dim=1).values >= 0.5
    repairable = (~original_tp) & (best_iou >= 0.5)
    out_of_bound = (~original_tp) & (~within_bound.all(dim=2).any(dim=1))

    target_code = raw_code.gather(
        1, assigned[:, None, None].expand(-1, 1, 3))[:, 0]
    target_code = torch.where(repairable[:, None], target_code,
                              torch.zeros_like(target_code))
    return dict(
        target_code=target_code,
        repairable=repairable,
        original_tp=original_tp,
        out_of_bound=out_of_bound,
        source_iou=source_best,
        teacher_iou=best_iou.clamp_min(0),
        teacher_boxes=truth[assigned],
        assigned_gt=assigned)


def score_stratum_weights(scores):
    """Equal total mass across the four preregistered score strata."""
    if scores.ndim != 1:
        raise ValueError('scores must be one-dimensional')
    edges = scores.new_tensor((0.01, 0.1, 0.25))
    strata = (scores[:, None] >= edges[None]).sum(dim=1)
    weights = scores.new_zeros(len(scores))
    for index in range(4):
        mask = strata == index
        if mask.any():
            weights[mask] = 1. / mask.sum()
    if weights.sum() <= 0:
        raise RuntimeError('no proposals for score-stratified training')
    # Keep mean sample weight at one for comparable epoch losses.
    return weights * (len(scores) / weights.sum()), strata


def predicted_codes(proposals, boxes):
    return (boxes[:, 3:6] / proposals[:, 3:6]).log()
