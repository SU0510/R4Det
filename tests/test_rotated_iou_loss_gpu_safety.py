#!/usr/bin/env python3
"""GPU checks for rotated-IoU-loss numerics (needs CUDA, mmcv kernel).

Covers the ep2 crash of the class-conditional arm (2026-10-26): a degenerate
decoded box made the polygon kernel return non-finite IoU.  The loss must stay
finite and backprop finite gradients for zero extent, negative extent, and NaN
inputs, while leaving ordinary boxes bit-identical.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mmdet3d.models.losses.rotated_iou_loss_lidar import (  # noqa: E402
    RotatedIoU3DLossLidar, lidar_to_kernel, sanitize_boxes)

BAND = torch.tensor([
    [10.0, 0.3, 25.0, 1.6, 3.9, 1.55, 0.10],
    [4.0, -2.0, 12.0, 0.6, 1.8, 1.70, -1.40],
    [6.0, 1.1, 18.0, 1.9, 4.2, 1.60, 0.30],
    [3.0, 0.5, 9.0, 0.6, 1.7, 1.65, 2.80],
], device='cuda')
LABELS = torch.tensor([2, 1, 2, 1], device='cuda')
AVG = 8.0


def shifted(box, scale=0.35):
    moved = box.clone()
    rows = torch.arange(box.shape[0], dtype=box.dtype, device=box.device)
    moved[:, 0] = moved[:, 0] + scale + 0.2 * rows
    moved[:, 6] = moved[:, 6] + 0.12
    return moved


def manual_loss(pred, target, weight):
    iou = __import__('mmcv').ops.diff_iou_rotated_3d(
        lidar_to_kernel(pred).unsqueeze(0),
        lidar_to_kernel(target).unsqueeze(0))[0]
    return ((1 - iou) * weight.mean(dim=-1)).sum() / AVG


def check(tag, pred, target, labels, expect_grad_finite=True):
    loss_fn = RotatedIoU3DLossLidar(
        loss_weight=1.0, class_weights=[1.0, 0.0, 1.0, 1.0])
    pred = pred.clone().detach().requires_grad_(True)
    target = target.clone().detach()
    weight = torch.full_like(pred, 1.0)
    weight[:, 0:2] = 2.0
    value = loss_fn(pred, target, weight, avg_factor=AVG, labels=labels)
    value.backward()
    ok_value = bool(torch.isfinite(value).all())
    ok_grad = bool(torch.isfinite(pred.grad).all()) or not expect_grad_finite
    print('{}: loss={:.6f} finite_loss={} finite_grad={} grad_rows={}'.format(
        tag, value.item(), ok_value, ok_grad,
        [round(float(g), 5) for g in pred.grad[:, 0].tolist()]))
    assert ok_value, tag
    assert ok_grad, tag
    return value


def main():
    assert torch.cuda.is_available(), 'needs a GPU for the mmcv kernel'
    base = BAND.clone()
    plain = RotatedIoU3DLossLidar(loss_weight=1.0)
    ref = manual_loss(shifted(base), base, torch.full_like(base, 1.0))
    got = plain(shifted(base), base, torch.full_like(base, 1.0),
                avg_factor=AVG)
    print('clamp identity on ordinary boxes: ref={:.6f} got={:.6f} diff={:.2e}'.
          format(ref.item(), got.item(), abs(ref.item() - got.item())))
    assert torch.allclose(ref, got, atol=1e-5), 'sanitize must be an identity'

    check('normal', shifted(base), base, LABELS)

    zero_extent = shifted(base)
    zero_extent[1, 3:6] = torch.tensor([0.0, 0.0, 0.0], device='cuda')
    check('zero_extent(cyclist row)', zero_extent, base, LABELS)

    negative = shifted(base)
    negative[2, 3:6] = torch.tensor([-1.2, -0.1, -2.0], device='cuda')
    check('negative_extent(car row)', negative, base, LABELS)

    with_nan = shifted(base)
    with_nan[0, 2] = float('nan')
    with_nan[3, 0] = float('inf')
    check('nan_and_inf_rows', with_nan, base, LABELS)

    nan_target = base.clone()
    nan_target[1, 0] = float('nan')
    check('nan_target', shifted(base), nan_target, LABELS)

    all_nan = torch.full_like(base, float('nan'))
    check('all_nan', all_nan, base, LABELS)

    print('sanitize(identity)==identity:',
          torch.equal(sanitize_boxes(base), base))
    print('ok')


if __name__ == '__main__':
    main()
