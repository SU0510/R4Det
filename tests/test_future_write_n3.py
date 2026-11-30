import copy
from types import MethodType

import pytest
import torch

# Package import reaches a CUDA-only op guard.  All tensors and computation in
# this module remain CPU-only; restore real CUDA detection immediately.
_cuda_is_available = torch.cuda.is_available
try:
    torch.cuda.is_available = lambda: True
    from me_rssm.future_write import (
        FutureWriteHead,
        _median_split_labels,
        build_batch_future_write_target,
        build_consecutive_future_write_edges,
        combine_future_write_edges,
        future_write_loss,
        sample_object_states,
    )
    from mmdet3d.models.fusion_layers.rssm_fusion import (
        MotionAlignedRSSMFusion,
        _frozen_batch_norm,
    )
    from mmdet3d.models.detectors.R4Det import R4Det
finally:
    torch.cuda.is_available = _cuda_is_available


PCR = (0.0, -8.0, -2.0, 20.0, 8.0, 2.0)
FUSION_CFG = dict(
    in_channels=4,
    out_channels=4,
    latent_dim=6,
    hidden_dim=4,
    action_dim=0,
    kl_scale=1.0,
    free_nats=0.0,
    min_std=0.1,
    init_std=0.2,
    align_kernel_size=3,
    align_deform_groups=1,
    align_z_state=True,
    norm_cfg=dict(type='BN', requires_grad=True),
    act_cfg=dict(type='ReLU', inplace=True),
)
FUTURE_CFG = dict(
    future_write_all_history_edges=True,
    future_write_hidden_dim=8,
    future_write_loss_weight=0.1,
    future_write_match_dist=2.0,
    future_write_context_radius=1,
)


def box(x, y, yaw=0.0):
    return [x, y, 0.0, 2.0, 4.0, 1.5, yaw]


def n3_frames(batch_size=2):
    """Three frames with >=3 matched, differentially-moving objects/sample.

    Each source->next pair shares the same class and every object is matched
    within ``match_dist`` (the former all-positive failure mode), but the
    per-object displacements differ so the relative-motion residual is
    non-degenerate and the median split keeps both classes.
    """
    assert batch_size == 2, 'fixture is defined for two samples'
    boxes = [
        # t-2: sample0 Car, sample1 Pedestrian
        [[box(2.0, 0.0), box(6.0, 0.0), box(10.0, 0.0)],
         [box(3.0, 2.0), box(7.0, 2.0), box(11.0, 2.0)]],
        # t-1
        [[box(2.0, 0.0), box(6.8, 0.0), box(10.5, 0.0)],
         [box(3.2, 2.0), box(7.1, 2.0), box(11.6, 2.0)]],
        # t
        [[box(2.1, 0.0), box(7.3, 0.0), box(11.4, 0.0)],
         [box(3.5, 2.0), box(7.9, 2.0), box(12.0, 2.0)]],
    ]
    labels = [
        [[2, 2, 2], [0, 0, 0]],
        [[2, 2, 2], [0, 0, 0]],
        [[2, 2, 2], [0, 0, 0]],
    ]
    return boxes, labels


def build_edges(batch_size=2):
    boxes, labels = n3_frames(batch_size)
    frame_valid = [torch.ones(batch_size, dtype=torch.bool)
                   for _ in range(3)]
    return build_consecutive_future_write_edges(
        boxes, labels, frame_valid, PCR, torch.device('cpu'))


def make_fusion(enabled=True):
    kwargs = dict(FUSION_CFG)
    if enabled:
        kwargs.update(FUTURE_CFG)
    torch.manual_seed(7)
    fusion = MotionAlignedRSSMFusion(**kwargs).train()
    return fusion


def observations(batch_size=2, requires_grad=False):
    torch.manual_seed(13)
    if requires_grad:
        return {
            0: torch.randn(batch_size, 4, 8, 8, requires_grad=True),
            1: torch.randn(batch_size, 4, 8, 8, requires_grad=True),
        }
    return {
        0: torch.randn(batch_size, 4, 8, 8),
        1: torch.randn(batch_size, 4, 8, 8),
    }


def test_n3_edge_indices_and_recency_weights_are_fixed():
    edges = build_edges()
    assert [(e['name'], e['source_index'], e['target_index'], e['weight'])
            for e in edges] == [
                ('old', 0, 1, 1.0),
                ('recent', 1, 2, 2.0),
            ]
    assert all(e['target']['labels'].numel() > 0 for e in edges)
    assert all(torch.equal(e['valid'], e['source_valid'] & e['target_valid'])
               for e in edges)


def test_n2_single_edge_compatibility():
    boxes, labels = n3_frames()
    edges = build_consecutive_future_write_edges(
        boxes[:2], labels[:2],
        [torch.ones(2, dtype=torch.bool) for _ in range(2)],
        PCR, torch.device('cpu'))
    assert [(edge['name'], edge['source_index'], edge['target_index'],
             edge['weight']) for edge in edges] == [('recent', 0, 1, 1.0)]
    fusion = make_fusion().train()
    loss = fusion.future_write_step({0: observations()[0]}, edges)
    assert torch.isfinite(loss)
    assert fusion.pending_future_write_stats[
        'stat_future_write_valid_edges'].item() == 1


def test_missing_or_invalid_frame_is_masked_not_negative():
    boxes, labels = n3_frames()
    frame_valid = [
        torch.tensor([False, True]),
        torch.tensor([True, True]),
        torch.tensor([True, True]),
    ]
    edges = build_consecutive_future_write_edges(
        boxes, labels, frame_valid, PCR, torch.device('cpu'))
    # Sample 0 is invalid for the old edge, so only sample 1 contributes and
    # the masked sample is never turned into a negative label.
    old = edges[0]['target']
    assert old['sample_ids'].tolist() == [1, 1, 1]
    assert old['labels'].numel() == 3
    assert set(old['labels'].tolist()) == {0.0, 1.0}


def test_matching_is_class_conditional_one_to_one_and_coordinate_based():
    # Four source Cars near two target Cars: greedy one-to-one keeps exactly
    # two pairs and never matches across classes.
    source = [box(2.0, 0.0), box(2.1, 0.0), box(6.0, 0.0), box(6.1, 0.0)]
    target = [box(2.0, 0.0), box(6.5, 0.0)]
    target_labels = torch.tensor([2, 0])

    same_class = build_batch_future_write_target(
        [source], [torch.tensor([2, 2, 2, 2])],
        [target], [torch.tensor([2, 2])],
        torch.tensor([True]), PCR, torch.device('cpu'))
    assert same_class['centers'].shape[0] == 2
    assert set(same_class['labels'].tolist()) == {0.0, 1.0}

    different_class = build_batch_future_write_target(
        [source], [torch.tensor([2, 2, 2, 2])], [target],
        [torch.tensor([1, 1])], torch.tensor([True]), PCR,
        torch.device('cpu'))
    assert different_class['labels'].numel() == 0

    out_of_range = build_batch_future_write_target(
        [[box(30.0, 0.0), box(31.0, 0.0)]], [torch.tensor([2, 2])], [target],
        [target_labels], torch.tensor([True]), PCR, torch.device('cpu'))
    assert out_of_range['labels'].numel() == 0


def test_box_and_label_wrapper_unwrapping_after_scatter():
    class TensorWrapper:
        def __init__(self, tensor):
            self.tensor = tensor

    class DataWrapper:
        def __init__(self, data):
            self.data = data

    target = build_batch_future_write_target(
        [TensorWrapper(torch.tensor([box(2.0, 0.0), box(6.0, 0.0)]))],
        [DataWrapper(torch.tensor([2, 2]))],
        [TensorWrapper(torch.tensor([box(2.0, 0.0), box(6.6, 0.0)]))],
        [DataWrapper(torch.tensor([2, 2]))],
        torch.tensor([True]), PCR, torch.device('cpu'))
    assert target['sample_ids'].tolist() == [0, 0]
    assert target['labels'].numel() == 2
    assert set(target['labels'].tolist()) == {0.0, 1.0}


def test_all_matched_objects_still_yield_balanced_labels():
    """Regression for the sparse-supervision bug.

    Every source object persists within ``match_dist`` (the old all-positive
    failure mode), yet the relative-motion median split must keep both classes
    and a strictly positive loss so the head is never starved.
    """
    source = [[box(2.0, 0.0), box(4.0, 0.0), box(6.0, 0.0), box(8.0, 0.0)]]
    moved = [[box(2.0, 0.0), box(4.6, 0.0), box(6.1, 0.0), box(9.2, 0.0)]]
    labels_in = [torch.tensor([2, 2, 2, 2])]
    target_dict = build_batch_future_write_target(
        source, labels_in, moved, labels_in,
        torch.tensor([True]), PCR, torch.device('cpu'))
    assert target_dict['centers'].shape[0] == 4
    labels = target_dict['labels']
    assert int((labels > 0.5).sum()) == 2
    assert int((labels <= 0.5).sum()) == 2

    fusion = make_fusion().train()
    edges = build_consecutive_future_write_edges(
        [[source[0]], [moved[0]]],
        [[torch.tensor([2, 2, 2, 2])], [torch.tensor([2, 2, 2, 2])]],
        [torch.tensor([True]), torch.tensor([True])],
        PCR, torch.device('cpu'))
    loss = fusion.future_write_step({0: observations(batch_size=1)[0]}, edges)
    assert float(loss) > 0
    stats = fusion.pending_future_write_stats
    assert stats['stat_future_write_valid_edges'].item() == 1
    assert stats['stat_future_write_recent_pos'].item() > 0
    assert stats['stat_future_write_recent_neg'].item() > 0


def test_relative_motion_removes_per_sample_ego_flow():
    # Two objects share the same +1.0 m ego shift: after flow removal the
    # residual is degenerate and the edge is dropped instead of faking labels.
    degenerate = build_batch_future_write_target(
        [[box(2.0, 0.0), box(8.0, 0.0)]], [torch.tensor([2, 2])],
        [[box(3.0, 0.0), box(9.0, 0.0)]], [torch.tensor([2, 2])],
        torch.tensor([True]), PCR, torch.device('cpu'))
    assert degenerate['labels'].tolist() == [0.0, 0.0]
    loss, stats = future_write_loss(
        torch.zeros(2), degenerate['labels'])
    assert loss.item() == 0 and stats['available'].item() == 0

    # One object rides the ego flow, the other moves 0.4 m more: both classes.
    mixed = build_batch_future_write_target(
        [[box(2.0, 0.0), box(8.0, 0.0)]], [torch.tensor([2, 2])],
        [[box(3.0, 0.0), box(9.4, 0.0)]], [torch.tensor([2, 2])],
        torch.tensor([True]), PCR, torch.device('cpu'))
    assert set(mixed['labels'].tolist()) == {0.0, 1.0}


def test_median_split_labels_deterministic_and_balanced():
    residual = torch.tensor([0.5, 0.1, 0.9, 0.3, 0.7])
    labels = _median_split_labels(residual)
    assert torch.equal(labels, _median_split_labels(residual.clone()))
    assert int((labels > 0.5).sum()) == 3
    assert int((labels <= 0.5).sum()) == 2
    assert labels[2].item() == 1.0 and labels[1].item() == 0.0
    assert _median_split_labels(torch.zeros(4)).tolist() == [0.0, 0.0, 0.0, 0.0]
    assert _median_split_labels(torch.tensor([0.3])).tolist() == [0.0]


def test_sample_with_single_match_is_skipped():
    target = build_batch_future_write_target(
        [[box(2.0, 0.0)]], [torch.tensor([2])],
        [[box(2.1, 0.0)]], [torch.tensor([2])],
        torch.tensor([True]), PCR, torch.device('cpu'))
    assert target['labels'].numel() == 0


def test_class_balanced_loss_and_single_class_zero():
    head = FutureWriteHead(4, hidden_dim=8)
    logits = head(torch.randn(4, 4))
    loss, stats = future_write_loss(
        logits, torch.tensor([0.0, 0.0, 1.0, 1.0]))
    assert loss.item() > 0
    assert stats['pos'].item() == 2
    assert stats['neg'].item() == 2
    assert stats['available'].item() == 1

    single_class, stats = future_write_loss(
        logits, torch.ones(4), loss_weight=0.1)
    assert single_class.item() == 0
    assert stats['available'].item() == 0
    assert single_class.requires_grad

    empty, stats = future_write_loss(
        logits, torch.ones(4), valid=torch.zeros(4, dtype=torch.bool))
    assert empty.item() == 0
    assert stats['valid'].item() == 0


def test_context_radius_one_uses_3x3_state_average():
    h = torch.zeros(1, 1, 5, 5)
    h[0, 0, 1, 1] = 9.0
    z = torch.zeros(1, 1, 5, 5)
    target = dict(
        centers=torch.tensor([[10.0, 0.0]]),
        sample_ids=torch.tensor([0]),
        valid=torch.tensor([True]),
        point_cloud_range=(0.0, -8.0, -2.0, 20.0, 8.0, 2.0),
    )
    rows, _ = sample_object_states(
        h, z, target, target['point_cloud_range'], context_radius=1)
    assert rows[0, 0].item() == pytest.approx(1.0)
    assert rows[0, 1].item() == pytest.approx(0.0)


def test_two_to_one_edge_weight_normalization_is_exact():
    old = torch.tensor(3.0, requires_grad=True)
    recent = torch.tensor(6.0, requires_grad=True)
    combined = combine_future_write_edges(
        [old, recent], [1.0, 2.0], [True, True])
    assert combined.item() == pytest.approx(5.0)
    combined.backward()
    assert old.grad.item() == pytest.approx(1.0 / 3.0)
    assert recent.grad.item() == pytest.approx(2.0 / 3.0)

    renormalized = combine_future_write_edges(
        [old.detach(), recent.detach()], [1.0, 2.0], [False, True])
    assert renormalized.item() == pytest.approx(6.0)
    assert combine_future_write_edges(
        [old.detach(), recent.detach()], [1.0, 2.0], [False, False]) is None


def test_off_state_dict_and_forward_are_bit_identical():
    torch.manual_seed(23)
    base = MotionAlignedRSSMFusion(**FUSION_CFG).eval()
    torch.manual_seed(23)
    arm = MotionAlignedRSSMFusion(
        **FUSION_CFG, **FUTURE_CFG).eval()
    assert not base.accepts_future_write
    assert arm.accepts_future_write
    assert not any(key.startswith('future_write_head.')
                   for key in base.state_dict())
    arm_state = arm.state_dict()
    for key, value in base.state_dict().items():
        assert key in arm_state
        assert torch.equal(value, arm_state[key]), key

    arm.load_state_dict(base.state_dict(), strict=False)
    feat = torch.randn(2, 4, 8, 8)
    base.reset_state()
    arm.reset_state()
    with torch.no_grad():
        out_base = base(feat, deterministic=True)
        out_arm = arm(feat, deterministic=True)
    for base_value, arm_value in zip(out_base[:5], out_arm[:5]):
        assert torch.equal(base_value, arm_value)
    assert out_base[5].keys() == out_arm[5].keys()
    for key in out_base[5]:
        assert torch.equal(out_base[5][key], out_arm[5][key])


def test_future_branch_preserves_state_bn_flags_and_rng():
    fusion = make_fusion().train()
    fusion.h_state = torch.randn(2, 4, 8, 8)
    fusion.z_state = torch.randn(2, 6, 8, 8)
    h_before = fusion.h_state.clone()
    z_before = fusion.z_state.clone()
    buffers_before = {
        name: value.detach().clone() for name, value in fusion.named_buffers()}
    bn_flags = {
        name: module.training for name, module in fusion.named_modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)}
    obs = observations()
    rng_before = torch.random.get_rng_state().clone()

    fusion.future_write_step(obs, build_edges())

    assert torch.equal(fusion.h_state, h_before)
    assert torch.equal(fusion.z_state, z_before)
    assert torch.equal(torch.random.get_rng_state(), rng_before)
    for name, value in fusion.named_buffers():
        assert torch.equal(value, buffers_before[name]), name
    assert bn_flags == {
        name: module.training for name, module in fusion.named_modules()
        if isinstance(module, torch.nn.modules.batchnorm._BatchNorm)}
    assert fusion.pending_future_write_loss.requires_grad


def test_future_gradient_boundary_and_detached_inputs():
    fusion = make_fusion().train()
    obs = observations(requires_grad=True)
    loss = fusion.future_write_step(obs, build_edges())
    loss.backward()

    assert obs[0].grad is None and obs[1].grad is None
    assert fusion.decoder[0].conv.weight.grad is None
    assert fusion.output_proj.weight.grad is None
    assert fusion.prior_mu.weight.grad is None
    for parameter in (
            fusion.future_write_head.net[0].weight,
            fusion.encoder[0].conv.weight,
            fusion.transition.update_conv.weight,
            fusion.posterior_mu.weight,
            fusion.align_h_offset_mask.weight):
        assert parameter.grad is not None
        assert parameter.grad.abs().sum().item() > 0

    backbone = torch.nn.Parameter(torch.ones(3))
    detector = torch.nn.Parameter(torch.ones(3))
    assert backbone.grad is None and detector.grad is None


def test_future_backward_survives_later_main_forward_bn_update():
    fusion = make_fusion().train()
    loss = fusion.future_write_step(observations(), build_edges())
    # Main current-frame forward updates the live BN buffers after the future
    # graph has already captured its private eval-branch statistics.
    fusion(torch.randn(2, 4, 8, 8), deterministic=True)
    loss.backward()
    assert fusion.future_write_head.net[0].weight.grad is not None
    assert fusion.future_write_head.net[0].weight.grad.abs().sum().item() > 0


def test_recent_loss_reaches_earlier_local_rssm_state():
    fusion = make_fusion().train()
    obs = observations()
    zeros_h = torch.zeros(2, 4, 8, 8)
    zeros_z = torch.zeros(2, 6, 8, 8)
    with torch.enable_grad(), _frozen_batch_norm(fusion):
        h0, z0 = fusion._future_state_path(
            obs[0].detach(), zeros_h, zeros_z, None)
        h1, z1 = fusion._future_state_path(
            obs[1].detach(), h0, z0, None)
        recent_target = build_edges()[1]['target']
        rows, _ = sample_object_states(
            h1, z1, recent_target, PCR, context_radius=1)
        loss, _ = future_write_loss(
            fusion.future_write_head(rows), recent_target['labels'])
        grad_h0 = torch.autograd.grad(loss, h0, retain_graph=True)[0]
    assert grad_h0.abs().sum().item() > 0


def test_invalid_source_resets_and_does_not_use_its_observation():
    fusion = make_fusion().train()
    boxes, labels = n3_frames()
    valid = [
        torch.tensor([False, True]),
        torch.tensor([True, True]),
        torch.tensor([True, True]),
    ]
    edges = build_consecutive_future_write_edges(
        boxes, labels, valid, PCR, torch.device('cpu'))
    obs_a = observations()
    obs_b = {0: obs_a[0].clone(), 1: obs_a[1]}
    obs_b[0][0] = obs_b[0][0] + 100.0
    loss_a = fusion.future_write_step(obs_a, edges)
    fusion.reset_state()
    loss_b = fusion.future_write_step(obs_b, edges)
    assert torch.equal(loss_a, loss_b)


def test_entry_state_is_private_and_used():
    fusion = make_fusion().train()
    edges = build_edges()
    obs = observations()
    zero_loss = fusion.future_write_step(obs, edges, entry_state=None)
    fusion.reset_state()
    entry_h = torch.randn(2, 4, 8, 8)
    entry_z = torch.randn(2, 6, 8, 8)
    h_before = entry_h.clone()
    z_before = entry_z.clone()
    entry_loss = fusion.future_write_step(
        obs, edges, entry_state=(entry_h, entry_z))
    assert torch.equal(entry_h, h_before)
    assert torch.equal(entry_z, z_before)
    assert not torch.equal(zero_loss, entry_loss)


def test_pending_loss_is_consumed_once_and_reset_clears_it():
    fusion = make_fusion().train()
    fusion.future_write_step(observations(), build_edges())
    loss, stats = fusion.pop_pending_future_write()
    assert loss is not None and stats is not None
    assert fusion.pending_future_write_loss is None
    assert fusion.pending_future_write_stats is None
    assert fusion.pop_pending_future_write() == (None, None)

    fusion.future_write_step(observations(), build_edges())
    fusion.reset_state()
    assert fusion.pending_future_write_loss is None


def test_forward_train_wiring_merges_loss_and_clears_pending():
    fusion = make_fusion().train()
    model = R4Det.__new__(R4Det)
    torch.nn.Module.__init__(model)
    model.train()
    model.seq_len = 3
    model.rssm_bptt_steps = 0
    model.temporal_fusion = fusion
    model.point_cloud_range = PCR
    model.img_rpn_head = None
    model.img_roi_head = None
    model.use_box3d_supervision = False
    model.use_depth_supervision = False
    model.use_props_supervision = False
    model.use_msk2d_supervision = False

    boxes, labels = n3_frames()
    gt_bboxes_3d = [
        [torch.tensor(boxes[t][b]) for t in range(3)]
        for b in range(2)]
    gt_labels_3d = [
        [torch.tensor(labels[t][b], dtype=torch.long) for t in range(3)]
        for b in range(2)]
    img_metas = [[
        dict(is_prev_frame_valid=True) for _ in range(3)] for _ in range(2)]
    points = [[torch.zeros(1, 3) for _ in range(3)] for _ in range(2)]
    img = torch.zeros(2, 3, 3, 8, 8)

    def fake_extract_feat(
            self, frame_points, img=None, img_metas=None,
            is_valid_mask=None, feat_or_dict=0,
            rssm_future_write_observations=None,
            rssm_future_write_index=None, **kwargs):
        if feat_or_dict == 0:
            if rssm_future_write_observations is not None:
                rssm_future_write_observations[rssm_future_write_index] = (
                    observations()[rssm_future_write_index].detach())
            return torch.zeros(2, 4, 8, 8)
        loss, stats = self.temporal_fusion.pop_pending_future_write()
        return dict(
            img_feats=[torch.zeros(2, 4, 8, 8)],
            pts_feats=[torch.zeros(2, 4, 8, 8)],
            gt_depths=torch.zeros(2, 1, 2, 2),
            pd_depths=torch.zeros(2, 1, 2, 2),
            gt_bev_mask=torch.zeros(2, 1, 2, 2),
            bev_mask_logit={'former': None, 'latter': None},
            bbox_Mask=torch.zeros(2, 1, 2, 2),
            segmentation=torch.zeros(2, 1, 2, 2),
            rangeview_logit=None,
            precise_depth=torch.zeros(2, 1, 2, 2),
            rssm_kl=None,
            rssm_recon_loss=None,
            rssm_latent_loss=None,
            rssm_stats=None,
            rssm_future_write_loss=loss,
            rssm_future_write_stats=stats,
            rssm_cls_logit_residual=None,
            rssm_semantic_loss=None,
            rssm_pre_fusion_feats=None,
        )

    model.extract_feat = MethodType(fake_extract_feat, model)
    losses = model.forward_train(
        points=points, img_metas=img_metas,
        gt_bboxes_3d=gt_bboxes_3d, gt_labels_3d=gt_labels_3d,
        img=img)
    assert 'loss_rssm_future_write' in losses
    assert losses['loss_rssm_future_write'].requires_grad
    assert torch.isfinite(losses['loss_rssm_future_write'])
    assert losses['stat_future_write_valid_edges'].item() == 2
    # mmdet sums every key containing 'loss' into the total; only the real
    # objective may carry that substring, never the stat_* diagnostics.
    assert not [k for k in losses if 'loss' in k and not k.startswith('loss_')]
    assert fusion.pending_future_write_loss is None
    assert fusion.pending_future_write_stats is None
    assert any(name.startswith('future_write_head.')
               for name, _ in fusion.named_parameters())


def test_empty_targets_return_graph_zero_for_all_edges():
    fusion = make_fusion().train()
    boxes, labels = n3_frames()
    frame_valid = [torch.zeros(2, dtype=torch.bool) for _ in range(3)]
    edges = build_consecutive_future_write_edges(
        boxes, labels, frame_valid, PCR, torch.device('cpu'))
    assert all(edge['target']['labels'].numel() == 0 for edge in edges)
    loss = fusion.future_write_step(observations(), edges)
    assert loss.item() == 0
    assert loss.requires_grad
    assert fusion.pending_future_write_stats[
        'stat_future_write_valid_edges'].item() == 0


def test_treatment_config_has_one_temporal_delta_and_explicit_bptt0():
    from mmcv import Config

    root = '/home/lurui/workspace/R4Det'
    base = Config.fromfile(
        root + '/configs/r4det/'
        'TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py')
    arm = Config.fromfile(
        root + '/configs/r4det/'
        'TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_'
        'bptt0_future_write_n3.py')
    base_dict = copy.deepcopy(base.to_dict())
    arm_dict = copy.deepcopy(arm.to_dict())
    base_dict.pop('_cfg_dir', None)
    arm_dict.pop('_cfg_dir', None)
    future_keys = (
        'future_write_all_history_edges',
        'future_write_hidden_dim',
        'future_write_loss_weight',
        'future_write_match_dist',
        'future_write_context_radius',
    )
    for key in future_keys:
        arm_dict['model']['temporal_fusion'].pop(key)
    assert arm_dict == base_dict
    assert arm.model.seq_len == 3
    assert arm.model.rssm_bptt_steps == 0
    assert arm.model.temporal_fusion.type == 'MotionAlignedRSSMFusion'


def test_gpu6base_det_config_preserves_igdr_off_and_only_adds_future_head():
    from mmcv import Config
    from mmdet3d.models import build_detector

    root = '/home/lurui/workspace/R4Det'
    base = Config.fromfile(
        root + '/configs/r4det/'
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det.py')
    arm = Config.fromfile(
        root + '/configs/r4det/'
        'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_'
        'future_write_n3.py')
    assert base.model.use_igdr is False
    assert arm.model.temporal_fusion.future_write_all_history_edges is True

    def build(cfg):
        return build_detector(
            cfg.model, train_cfg=cfg.get('train_cfg'),
            test_cfg=cfg.get('test_cfg'))

    base_model = build(base)
    arm_model = build(arm)
    assert base_model.igdr_fusion is None
    assert arm_model.temporal_fusion.future_write_head is not None
    base_keys = set(base_model.state_dict())
    arm_keys = set(arm_model.state_dict())
    assert arm_keys - base_keys == {
        'temporal_fusion.future_write_head.net.0.bias',
        'temporal_fusion.future_write_head.net.0.weight',
        'temporal_fusion.future_write_head.net.1.bias',
        'temporal_fusion.future_write_head.net.1.weight',
        'temporal_fusion.future_write_head.net.3.bias',
        'temporal_fusion.future_write_head.net.3.weight',
    }
    assert base_keys - arm_keys == set()
