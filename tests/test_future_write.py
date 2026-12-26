import copy
import os

import pytest
import torch

from me_rssm.future_write import (
    FutureWriteHead,
    build_batch_future_write_target,
    build_future_write_target,
    future_write_loss,
    sample_object_states,
)
from mmdet3d.models.fusion_layers.rssm_fusion import (
    MotionAlignedRSSMFusion,
)


PCR = (0.0, -4.0, -1.0, 8.0, 4.0, 1.0)


def box(x, y, w=2.0, l=4.0, h=1.5, yaw=0.0):
    return [x, y, 0.0, w, l, h, yaw]


def test_target_match_labels_and_radar_filter():
    prev = torch.tensor([box(2, 0), box(6, 0)])
    cur = torch.tensor([box(2.2, 0.1)])
    labels = torch.tensor([0, 0])
    target = build_future_write_target(
        prev, labels, cur, torch.tensor([0]), torch.zeros((0, 3)), PCR)
    assert target['labels'].tolist() == [1.0, 0.0]

    points = torch.tensor([[2.2, 0.1, 0.0]])
    target = build_future_write_target(
        prev, labels, cur, torch.tensor([0]), points, PCR,
        radar_zero_only=True)
    assert target['centers'].shape == (1, 2)
    assert target['labels'].tolist() == [0.0]


def test_disabled_radar_diagnostic_is_not_computed():
    prev = torch.tensor([box(2, 0), box(6, 0)])
    cur = torch.tensor([box(2.2, 0.1)])
    target = build_future_write_target(
        prev, torch.tensor([0, 0]), cur, torch.tensor([0]),
        torch.randn(100000, 3), PCR, radar_zero_only=False)
    assert target['labels'].tolist() == [1.0, 0.0]
    assert target['radar_counts'].tolist() == [-1, -1]
    assert target['num_radar_zero'].item() == -1


def test_target_is_one_to_one_and_class_conditional():
    prev = torch.tensor([box(2, 0), box(2.1, 0)])
    cur = torch.tensor([box(2.05, 0)])
    prev_labels = torch.tensor([0, 0])
    target = build_future_write_target(
        prev, prev_labels, cur, torch.tensor([1]), torch.zeros((0, 3)), PCR)
    assert target['labels'].tolist() == [0.0, 0.0]

    target = build_future_write_target(
        prev, prev_labels, cur, torch.tensor([0]), torch.zeros((0, 3)), PCR)
    assert int(target['labels'].sum()) == 1


def test_target_excludes_ignored_labels():
    prev = torch.tensor([box(2, 0), box(6, 0)])
    cur = torch.tensor([box(6.1, 0)])
    target = build_future_write_target(
        prev, torch.tensor([-1, 0]), cur, torch.tensor([0]),
        torch.zeros((0, 3)), PCR)
    assert target['centers'].shape == (1, 2)
    assert target['labels'].tolist() == [1.0]


def test_batch_target_sample_ids_and_empty():
    prev = [torch.tensor([box(2, 0)]), torch.tensor([box(6, 0)])]
    cur = [torch.tensor([box(2.1, 0)]), torch.zeros((0, 7))]
    labels = [torch.tensor([0]), torch.tensor([0])]
    target = build_batch_future_write_target(
        prev, labels, cur, labels,
        [torch.zeros((0, 3)), torch.zeros((0, 3))],
        torch.tensor([True, True]), PCR, device='cpu')
    assert target['sample_ids'].tolist() == [0, 1]
    assert target['labels'].tolist() == [1.0, 0.0]

    empty = build_batch_future_write_target(
        [torch.zeros((0, 7))], [torch.zeros((0,))],
        [torch.zeros((0, 7))], [torch.zeros((0,))],
        [torch.zeros((0, 3))], torch.tensor([True]), PCR,
        device='cpu')
    assert empty['labels'].numel() == 0
    assert empty['sample_ids'].numel() == 0


def test_object_state_sampling_layout():
    h = torch.arange(2 * 3 * 4 * 6, dtype=torch.float32).reshape(2, 3, 4, 6)
    z = torch.zeros((2, 2, 4, 6))
    target = dict(
        centers=torch.tensor([[4.0, 0.0], [2.0, -2.0]]),
        sample_ids=torch.tensor([0, 1]),
        valid=torch.tensor([True, True]),
        point_cloud_range=PCR,
    )
    rows, valid = sample_object_states(h, z, target, PCR)
    assert rows.shape == (2, 5)
    assert valid.tolist() == [True, True]
    assert torch.isfinite(rows).all()


def test_balanced_loss_has_both_class_gradients():
    head = FutureWriteHead(4, hidden_dim=8)
    logits = head(torch.randn(2, 4))
    labels = torch.tensor([0.0, 1.0])
    loss, stats = future_write_loss(
        logits, labels, torch.ones(2, dtype=torch.bool), loss_weight=0.1)
    loss.backward()
    assert torch.isfinite(loss)
    assert stats['stat_future_write_pos'].item() == 1
    assert stats['stat_future_write_neg'].item() == 1
    assert head.net[0].weight.grad.abs().sum() > 0


def test_single_class_target_is_zero_not_collapsed():
    head = FutureWriteHead(4, hidden_dim=8)
    logits = head(torch.randn(3, 4))
    loss, stats = future_write_loss(
        logits, torch.ones(3), torch.ones(3, dtype=torch.bool))
    assert loss.item() == 0
    assert stats['stat_future_write_neg'].item() == 0


FUSION_CFG = dict(
    in_channels=8, out_channels=8, kernel_size=3,
    latent_dim=16, hidden_dim=8, action_dim=0,
    kl_scale=1.0, free_nats=1.0, min_std=0.1, init_std=0.2,
    norm_cfg=dict(type='BN', requires_grad=True),
    act_cfg=dict(type='ReLU', inplace=True),
    align_kernel_size=3, align_deform_groups=1, align_z_state=True,
    publish_aligned_states=True,
)


def test_future_head_does_not_shift_shared_initialization():
    torch.manual_seed(123)
    base = MotionAlignedRSSMFusion(**FUSION_CFG)
    torch.manual_seed(123)
    arm = MotionAlignedRSSMFusion(
        **FUSION_CFG, future_write=dict(head_hidden_dim=8))
    base_sd = base.state_dict()
    arm_sd = arm.state_dict()
    for key, value in base_sd.items():
        assert key in arm_sd
        assert torch.equal(value, arm_sd[key]), key


def test_disabled_future_write_is_bit_identical():
    torch.manual_seed(7)
    base = MotionAlignedRSSMFusion(**FUSION_CFG).eval()
    torch.manual_seed(7)
    arm = MotionAlignedRSSMFusion(
        **FUSION_CFG, future_write=dict(head_hidden_dim=8)).eval()
    arm.load_state_dict(base.state_dict(), strict=False)
    feat = torch.randn(2, 8, 6, 6)
    with torch.no_grad():
        out_base = base(feat, deterministic=True)
        out_arm = arm(feat, deterministic=True)
    for i in range(6):
        if isinstance(out_base[i], dict):
            assert out_base[i].keys() == out_arm[i].keys()
            for key in out_base[i]:
                assert torch.equal(out_base[i][key], out_arm[i][key])
        else:
            assert torch.equal(out_base[i], out_arm[i])


def test_future_write_state_parity_and_local_gradient():
    torch.manual_seed(11)
    base = MotionAlignedRSSMFusion(**FUSION_CFG).train()
    torch.manual_seed(11)
    arm = MotionAlignedRSSMFusion(
        **FUSION_CFG, future_write=dict(
            head_hidden_dim=8, loss_weight=0.1, context_radius=1)).train()
    arm.load_state_dict(base.state_dict(), strict=False)
    feat = torch.randn(2, 8, 6, 6, requires_grad=True)
    h0 = torch.randn(2, 8, 6, 6)
    z0 = torch.randn(2, 16, 6, 6)
    base.h_state = h0.clone()
    base.z_state = z0.clone()
    arm.h_state = h0.clone()
    arm.z_state = z0.clone()
    target = dict(
        centers=torch.tensor([[4.0, 0.0], [2.0, -2.0]]),
        labels=torch.tensor([1.0, 0.0]),
        sample_ids=torch.tensor([0, 1]),
        valid=torch.tensor([True, True]),
        point_cloud_range=PCR,
    )
    torch.manual_seed(999)
    out_base = base(feat.detach(), deterministic=False)
    feat_arm = feat.detach().clone().requires_grad_()
    # n3v4 BN-closure contract (prereg docs/n3v4_bnclosure_prereg_20261206.md
    # section 2, superseding the fwv1 "preserve the baseline decoder BN
    # update" design): the write branch's computation is STATE-NEUTRAL --
    # it must leave every stateful buffer bit-identical, so the arm's BN
    # buffers now intentionally DIFFER from the base's post-forward state
    # (the base's normal path legitimately rotates its own statistics).
    arm_bn_pre = {
        name: value.clone() for name, value in arm.named_buffers()}
    torch.manual_seed(999)
    with torch.no_grad():
        out_arm = arm(feat_arm, deterministic=False,
                      future_write_target=target)
    assert torch.allclose(out_base[3], out_arm[3], atol=1e-6)
    assert torch.allclose(out_base[4], out_arm[4], atol=1e-6)
    base_bn = {name: value.clone() for name, value in base.named_buffers()}
    arm_bn = {name: value.clone() for name, value in arm.named_buffers()}
    for name, value in arm_bn_pre.items():
        if 'running_mean' in name or 'running_var' in name \
                or 'num_batches_tracked' in name:
            # write branch left the buffer bit-identical (zero pollution)
            assert torch.equal(value, arm_bn[name]), name
            # ... while the normal-path base DID rotate the same field
            assert not torch.equal(value, base_bn[name]), name
    assert not arm.h_state.requires_grad
    assert not arm.z_state.requires_grad
    assert arm.pending_future_write_loss.requires_grad
    arm.pending_future_write_loss.backward()
    arm_bn_after = dict(arm.named_buffers())
    for name, value in arm_bn.items():
        if 'running_mean' in name or 'running_var' in name \
                or 'num_batches_tracked' in name:
            # the backward recompute (swap-to-clones) also leaves zero
            # residue on the live buffers
            assert torch.equal(value, arm_bn_after[name]), name
    assert feat_arm.grad is None
    for name in (
        'future_write_head.net.0.weight',
        'encoder.0.conv.weight',
        'posterior_mu.weight',
        'transition.update_conv.weight',
        'align_h_offset_mask.weight',
    ):
        param = dict(arm.named_parameters())[name]
        assert param.grad is not None, name
        assert param.grad.abs().sum() > 0, name
    assert arm.decoder[0].conv.weight.grad is None


def test_empty_future_target_is_finite():
    arm = MotionAlignedRSSMFusion(
        **FUSION_CFG, future_write=dict(head_hidden_dim=8)).train()
    target = dict(
        centers=torch.zeros((0, 2)),
        labels=torch.zeros((0,)),
        sample_ids=torch.zeros((0,), dtype=torch.long),
        valid=torch.zeros((0,), dtype=torch.bool),
        point_cloud_range=PCR,
    )
    with torch.no_grad():
        arm(torch.randn(2, 8, 6, 6), deterministic=False,
            future_write_target=target)
    assert arm.pending_future_write_loss.item() == 0
    assert torch.isfinite(arm.pending_future_write_loss)


def test_future_write_config_is_single_delta():
    from mmcv import Config
    root = '/data/lurui/source/r4det_laca_sgcb_20261105'
    base = Config.fromfile(os.path.join(
        root, 'configs/r4det',
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'))
    arm = Config.fromfile(os.path.join(
        root, 'configs/r4det',
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write.py'))
    base_dict = copy.deepcopy(base.to_dict())
    arm_dict = copy.deepcopy(arm.to_dict())
    future_write = arm_dict['model']['temporal_fusion'].pop('future_write')
    assert future_write['radar_zero_only'] is False
    assert arm_dict == base_dict
    assert arm.model.rssm_bptt_steps == 0
    assert arm.model.seq_len == 3
    assert arm.model.temporal_fusion.type == 'MotionAlignedRSSMFusion'
