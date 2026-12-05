#!/usr/bin/env python3
"""CPU checks for the class-conditional rotated 3D IoU loss.

mmcv's ``diff_iou_rotated_3d`` has no CPU implementation for its vertex-sort
kernel (the geometry itself was validated on GPU against the evaluator on
2026-10-25), so this test swaps in a differentiable per-pair stand-in and
checks what the class weighting is responsible for: the multiplier must act
per box, zeroing a class must drop exactly that class's contribution while the
other classes' gradients stay identical, and the baseline path (no
class_weights) must be unchanged.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import mmdet3d.models.losses.rotated_iou_loss_lidar as lossmod  # noqa: E402
from mmdet3d.models.losses.rotated_iou_loss_lidar import (  # noqa: E402
    RotatedIoU3DLossLidar, lidar_to_kernel)

BAND = torch.tensor([
    [10.0, 0.3, 25.0, 1.6, 3.9, 1.55, 0.10],   # car-like
    [4.0, -2.0, 12.0, 0.6, 1.8, 1.70, -1.40],  # cyclist-like
    [6.0, 1.1, 18.0, 1.9, 4.2, 1.60, 0.30],    # car-like
    [3.0, 0.5, 9.0, 0.6, 1.7, 1.65, 2.80],     # cyclist-like
])
LABELS = torch.tensor([2, 1, 2, 1])            # Car, Cyclist, Car, Cyclist
CAR = LABELS == 2
CYCLIST = LABELS == 1
AVG = 8.0


def per_pair_iou(boxes1, boxes2):
    """Differentiable stand-in for the pairwise kernel.

    mmcv's real kernel returns (B, N) and the loss takes row 0, so the stand-in
    must keep the leading batch dimension or the test would silently
    differentiate a single element.
    """
    delta = (boxes1[..., :3] - boxes2[..., :3]).pow(2).sum(dim=-1)
    return torch.sigmoid(-delta / 10.0)


def perturbed(box):
    """Row-dependent perturbation so the four pairs get distinct losses."""
    moved = box.clone()
    rows = torch.arange(box.shape[0], dtype=box.dtype)
    moved[:, 0] = moved[:, 0] + 0.30 + 0.25 * rows
    moved[:, 6] = moved[:, 6] + 0.10 + 0.05 * rows
    return moved.requires_grad_(True)


def main():
    lossmod.diff_iou_rotated_3d = per_pair_iou
    target = BAND.clone()
    weight = torch.full_like(BAND, 1.0)
    weight[:, 0:2] = 2.0                       # head applies code_weight 2.0

    plain = RotatedIoU3DLossLidar(loss_weight=1.0)
    assert not plain.needs_labels
    pred = perturbed(BAND)
    base_value = plain(pred, target, weight, avg_factor=AVG)
    base_value.backward()
    base_grad = pred.grad.clone()

    per_sample = ((1 - per_pair_iou(
        lidar_to_kernel(perturbed(BAND).detach()).unsqueeze(0),
        lidar_to_kernel(target).unsqueeze(0))[0]) * weight.mean(dim=-1))
    assert torch.allclose(base_value, per_sample.sum() / AVG, atol=1e-6), (
        'module must equal the documented per-box weighted sum')

    zero_cyc = RotatedIoU3DLossLidar(
        loss_weight=1.0, class_weights=[1.0, 0.0, 1.0, 1.0])
    assert zero_cyc.needs_labels
    pred = perturbed(BAND)
    value_zero = zero_cyc(pred, target, weight, avg_factor=AVG, labels=LABELS)
    value_zero.backward()
    expected_zero = per_sample[CAR].sum() / AVG
    assert torch.allclose(value_zero, expected_zero, atol=1e-6), (
        value_zero.item(), expected_zero.item())
    assert torch.all(pred.grad[~CAR] == 0), 'cyclist boxes must not move'
    assert torch.allclose(pred.grad[CAR], base_grad[CAR], atol=1e-6), (
        'car gradient must be untouched by the cyclist mask')

    damp_cyc = RotatedIoU3DLossLidar(
        loss_weight=1.0, class_weights=[1.0, 0.2, 1.0, 1.0])
    value_damp = damp_cyc(
        perturbed(BAND).detach(), target, weight, avg_factor=AVG, labels=LABELS)
    expected_damp = (per_sample[CAR].sum()
                     + 0.2 * per_sample[CYCLIST].sum()) / AVG
    assert torch.allclose(value_damp, expected_damp, atol=1e-6), (
        value_damp.item(), expected_damp.item())

    try:
        zero_cyc(perturbed(BAND).detach(), target, weight, avg_factor=AVG)
    except ValueError as err:
        assert 'labels' in str(err)
    else:
        raise AssertionError('missing labels must raise')

    kernel = lidar_to_kernel(BAND)
    assert torch.allclose(kernel[:, 2], BAND[:, 2] + BAND[:, 5] * 0.5)
    assert torch.allclose(kernel[:, 6], -BAND[:, 6])

    print('base {:.6f}  Cyc=0 {:.6f} (expected {:.6f})  Cyc=0.2 {:.6f} '
          '(expected {:.6f})'.format(
              base_value.item(), value_zero.item(), expected_zero.item(),
              value_damp.item(), expected_damp.item()))
    print('per-sample loss: {}'.format(
        [round(value, 4) for value in per_sample.tolist()]))
    print('ok')


if __name__ == '__main__':
    main()
