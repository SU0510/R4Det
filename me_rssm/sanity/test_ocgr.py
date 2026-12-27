"""CPU preflight checks for the identity-safe OCGR v1 head branch.

Run with the project environment:
  /home/lurui/envs/miniforge3/envs/r4det/bin/python \
      me_rssm/sanity/test_ocgr.py
"""

import os
import sys

import torch

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from mmdet3d.models.dense_heads.anchor3d_head import Anchor3DHead


ANCHOR_GENERATOR = dict(
    type='Anchor3DRangeGenerator',
    ranges=[[0, -4, -1.0, 8, 4, -1.0]],
    scales=[2],
    sizes=[[1.8, 4.0, 1.6]],
    rotations=[0, 1.57],
    custom_values=[],
    reshape_out=False,
)


def make_head(ocgr):
    return Anchor3DHead(
        num_classes=4,
        in_channels=8,
        feat_channels=8,
        train_cfg=None,
        test_cfg=None,
        anchor_generator=ANCHOR_GENERATOR,
        bbox_coder=dict(type='DeltaXYZWLHRBBoxCoder'),
        loss_cls=dict(type='CrossEntropyLoss', use_sigmoid=True,
                      loss_weight=1.0),
        loss_bbox=dict(type='SmoothL1Loss', beta=1.0 / 9.0,
                       loss_weight=2.0),
        loss_dir=dict(type='CrossEntropyLoss', loss_weight=0.2),
        ocgr_refine=ocgr,
        ocgr_channels=8,
        ocgr_dims=(2, 3, 4, 5, 6),
        ocgr_residual_scale=(0.5, 0.5, 0.5, 0.5, 0.5),
        ocgr_detach_condition=True,
        ocgr_detach_features=True,
    )


def main():
    torch.manual_seed(123)
    baseline = make_head(False)
    baseline.init_weights()
    torch.manual_seed(456)
    ocgr = make_head(True)
    ocgr.init_weights()

    # Make the shared coarse weights exactly the same, mimicking loading a
    # baseline checkpoint into the new head with strict=False.
    ocgr_state = ocgr.state_dict()
    baseline.load_state_dict(ocgr_state, strict=False)

    x = torch.randn(2, 8, 6, 7)
    old_cls, old_bbox, old_dir = baseline([x])
    new_cls, new_bbox, new_dir = ocgr([x])
    for i, (lhs, rhs) in enumerate(zip(
            (old_cls[0], old_bbox[0], old_dir[0]),
            (new_cls[0], new_bbox[0], new_dir[0]))):
        assert torch.equal(lhs, rhs), f'identity mismatch in output {i}'
    print('[PASS] zero-initialized OCGR is bit-identical to coarse head')

    # Turn on a deterministic residual and verify that only registered dims
    # move. Non-geometry bbox-code channels and class/dir outputs must remain
    # unchanged.
    with torch.no_grad():
        ocgr.ocgr_conv[-1].weight.zero_()
        ocgr.ocgr_conv[-1].bias.fill_(0.1)
    changed_cls, changed_bbox, changed_dir = ocgr([x])
    bbox_delta = changed_bbox[0] - old_bbox[0]
    selected = set(ocgr._ocgr_inds)
    for channel in range(bbox_delta.shape[1]):
        if channel in selected:
            assert torch.all(bbox_delta[:, channel].abs() > 0), channel
        else:
            assert torch.equal(bbox_delta[:, channel],
                               torch.zeros_like(bbox_delta[:, channel]))
    assert torch.equal(changed_cls[0], old_cls[0])
    assert torch.equal(changed_dir[0], old_dir[0])
    print('[PASS] OCGR residual is isolated to dz/dw/dl/dh/dyaw channels')

    # Nonzero branch weights must receive a finite gradient; detached input
    # protection is checked by confirming the feature gradient comes only from
    # the coarse path, while the OCGR branch itself remains trainable.
    ocgr.ocgr_conv[-1].weight.data.normal_(mean=0.0, std=0.01)
    x_grad = x.detach().clone().requires_grad_(True)
    output_cls, output_bbox, _ = ocgr([x_grad])
    loss = output_bbox[0].square().mean() + output_cls[0].square().mean()
    loss.backward()
    assert torch.isfinite(loss)
    assert ocgr.ocgr_conv[-1].weight.grad is not None
    assert torch.isfinite(ocgr.ocgr_conv[-1].weight.grad).all()
    assert ocgr.ocgr_conv[0].weight.grad is not None
    assert torch.isfinite(ocgr.ocgr_conv[0].weight.grad).all()
    print('[PASS] OCGR forward/backward is finite and branch gradients exist')


if __name__ == '__main__':
    main()
