"""CPU-only N=3 future-write mechanism smoke.

This exercises one real training forward/backward through the local RSSM
rollout.  It intentionally does not build the camera/radar detector or touch a
GPU; full-model parity remains a separate GPU guard before launch.
"""

import argparse
import json
from pathlib import Path

import torch


PCR = (0.0, -8.0, -2.0, 20.0, 8.0, 2.0)


def box(x, y):
    return [x, y, 0.0, 2.0, 4.0, 1.5, 0.0]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        '--out',
        default='docs/evidence/future_write_n3_20261130/cpu_smoke.json')
    args = parser.parse_args()

    original_cuda_available = torch.cuda.is_available
    try:
        # Package import contains a CUDA-only import guard; no CUDA is used.
        torch.cuda.is_available = lambda: True
        from me_rssm.future_write import (
            build_consecutive_future_write_edges)
        from mmdet3d.models.fusion_layers.rssm_fusion import (
            MotionAlignedRSSMFusion)
    finally:
        torch.cuda.is_available = original_cuda_available

    torch.manual_seed(20261130)
    fusion = MotionAlignedRSSMFusion(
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
        future_write_all_history_edges=True,
        future_write_hidden_dim=8,
        future_write_loss_weight=0.1,
        future_write_match_dist=2.0,
    ).train()
    fusion.h_state = torch.randn(2, 4, 8, 8)
    fusion.z_state = torch.randn(2, 6, 8, 8)
    state_before = (fusion.h_state.clone(), fusion.z_state.clone())
    buffers_before = {
        name: value.detach().clone() for name, value in fusion.named_buffers()}

    # Every source object matches within match_dist (former all-positive
    # failure mode) but displacements differ, so the relative-motion median
    # split keeps both classes on both edges.
    frame_boxes = [
        [[box(2.0, 0.0), box(6.0, 0.0), box(10.0, 0.0)],
         [box(3.0, 2.0), box(7.0, 2.0), box(11.0, 2.0)]],
        [[box(2.0, 0.0), box(6.8, 0.0), box(10.5, 0.0)],
         [box(3.2, 2.0), box(7.1, 2.0), box(11.6, 2.0)]],
        [[box(2.1, 0.0), box(7.3, 0.0), box(11.4, 0.0)],
         [box(3.5, 2.0), box(7.9, 2.0), box(12.0, 2.0)]],
    ]
    frame_labels = [
        [[2, 2, 2], [0, 0, 0]],
        [[2, 2, 2], [0, 0, 0]],
        [[2, 2, 2], [0, 0, 0]],
    ]
    frame_valid = [torch.ones(2, dtype=torch.bool) for _ in range(3)]
    edges = build_consecutive_future_write_edges(
        frame_boxes, frame_labels, frame_valid, PCR, torch.device('cpu'))

    obs = {
        0: torch.randn(2, 4, 8, 8),
        1: torch.randn(2, 4, 8, 8),
    }
    rng_before = torch.random.get_rng_state().clone()
    obs_for_branch = {
        index: value.clone().requires_grad_() for index, value in obs.items()}
    loss = fusion.future_write_step(obs_for_branch, edges)
    loss.backward()

    stats = {
        key: float(value.detach().cpu())
        for key, value in fusion.pending_future_write_stats.items()}
    parameters = dict(fusion.named_parameters())
    grad_finite = all(
        parameter.grad is None
        or bool(torch.isfinite(parameter.grad).all())
        for parameter in parameters.values())
    checks = {
        'cpu_only': not torch.cuda.is_initialized(),
        'loss_finite': bool(torch.isfinite(loss).item()),
        'loss_positive': float(loss.detach().cpu()) > 0.0,
        'both_edges_supervised':
            stats['stat_future_write_valid_edges'] == 2.0,
        'old_both_classes':
            stats['stat_future_write_old_pos'] > 0
            and stats['stat_future_write_old_neg'] > 0,
        'recent_both_classes':
            stats['stat_future_write_recent_pos'] > 0
            and stats['stat_future_write_recent_neg'] > 0,
        'grad_finite': grad_finite,
        'old_weight': edges[0]['weight'] == 1.0,
        'recent_weight': edges[1]['weight'] == 2.0,
        'state_unchanged':
            torch.equal(fusion.h_state, state_before[0])
            and torch.equal(fusion.z_state, state_before[1]),
        'bn_buffers_unchanged': all(
            torch.equal(value, buffers_before[name])
            for name, value in fusion.named_buffers()),
        'rng_unchanged': torch.equal(
            torch.random.get_rng_state(), rng_before),
        'head_grad': parameters[
            'future_write_head.net.0.weight'].grad.abs().sum().item() > 0,
        'encoder_grad': parameters[
            'encoder.0.conv.weight'].grad.abs().sum().item() > 0,
        'transition_grad': parameters[
            'transition.update_conv.weight'].grad.abs().sum().item() > 0,
        'posterior_grad': parameters[
            'posterior_mu.weight'].grad.abs().sum().item() > 0,
        'alignment_grad': parameters[
            'align_h_offset_mask.weight'].grad.abs().sum().item() > 0,
        'decoder_no_grad':
            parameters['decoder.0.conv.weight'].grad is None,
        'output_proj_no_grad':
            parameters['output_proj.weight'].grad is None,
        'prior_no_grad': parameters['prior_mu.weight'].grad is None,
        'inputs_detached': all(value.grad is None
                               for value in obs_for_branch.values()),
        'pending_consumed_once': False,
    }

    # Explicit regression for the sparse-supervision failure: four objects all
    # match within 2 m (the old all-positive case) yet labels stay balanced.
    from me_rssm.future_write import build_batch_future_write_target
    all_match = build_batch_future_write_target(
        [[box(2.0, 0.0), box(4.0, 0.0), box(6.0, 0.0), box(8.0, 0.0)]],
        [torch.tensor([2, 2, 2, 2])],
        [[box(2.0, 0.0), box(4.6, 0.0), box(6.1, 0.0), box(9.2, 0.0)]],
        [torch.tensor([2, 2, 2, 2])],
        torch.tensor([True]), PCR, torch.device('cpu'))
    degeneracy_labels = all_match['labels']
    checks['all_matched_labels_balanced'] = (
        int((degeneracy_labels > 0.5).sum()) > 0
        and int((degeneracy_labels <= 0.5).sum()) > 0)
    fusion.pop_pending_future_write()
    checks['pending_consumed_once'] = (
        fusion.pop_pending_future_write() == (None, None))

    report = {
        'date': '2026-11-30',
        'scope': 'CPU toy N=3 fusion training step; no detector/GPU/AP',
        'n_frames': 3,
        'edges': [
            {key: edge[key] for key in (
                'name', 'source_index', 'target_index', 'weight')}
            for edge in edges
        ],
        'loss_rssm_future_write': float(loss.detach().cpu()),
        'stats': stats,
        'checks': checks,
        'passed': all(checks.values()),
        'limitations': [
            'matching uses LiDAR BEV centre distance plus class, not size/yaw IoU',
            'CPU toy uses 8x8 features; full detector parity was not run here',
            'AP effect is unknown until matched GPU6 base-vs-treatment training',
        ],
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + '\n')
    print(json.dumps(report, indent=2, sort_keys=True))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
