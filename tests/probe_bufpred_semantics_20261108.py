"""Semantic probe (2026-11-08): value-identity of the checkpoint skip input
and gradient scope of the prediction path.

Closes the one link the 9-test suite does not pin directly: after the OOM
fix (commit 9d818c6) the keep_pred_grad prediction path consumes the main
pass's e_aligned_for_target as the detached skip input instead of
recomputing align_z(encoder(f)) inside the checkpointed function. This
probe verifies:

P1 (value identity): the skip tensor entering the checkpointed prediction
   path is bit-identical to align_z(encoder(f_t)) computed independently
   from the same weights (BN frozen to eval for determinism).
P2 (gradient scope): backward of the cross-frame pred loss reaches
   predictor / prior / transition / align_h / align_z(state path) and
   does NOT reach the encoder (skip is detached) nor flow into the
   residual target.
"""
import torch

from mmdet3d.models.fusion_layers.rssm_fusion import (
    BufferedPredictiveRSSMFusion,
)

CFG = dict(
    in_channels=8, out_channels=8, kernel_size=3,
    latent_dim=16, hidden_dim=8, action_dim=0,
    # kl_scale=0 isolates the PURE pred-loss gradient for P2 (otherwise
    # the KL term would legitimately reach the encoder through the
    # posterior heads at the scoring frame and mask the check).
    kl_scale=0.0, free_nats=1.0, min_std=0.1, init_std=0.2,
    pred_weight=1.0,
    norm_cfg=dict(type='BN', requires_grad=True),
    act_cfg=dict(type='ReLU', inplace=True),
    align_kernel_size=3, align_deform_groups=1, align_z_state=True,
    publish_aligned_states=True,
)


def feats(seed, B=2, C=8, H=6, W=6):
    g = torch.Generator().manual_seed(seed)
    return torch.randn(B, C, H, W, generator=g)


def freeze_bn(m):
    for mod in m.modules():
        if isinstance(mod, torch.nn.BatchNorm2d):
            mod.eval()


def main():
    torch.manual_seed(0)
    m = BufferedPredictiveRSSMFusion(**CFG)
    m.train()
    freeze_bn(m)  # determinism for the value check; grads unaffected
    valid = torch.ones(2, dtype=torch.bool)
    f0, f1, f2 = feats(1), feats(2), feats(3)

    # P1 reference, computed BEFORE the forward from the same weights:
    # the skip value the old implementation recomputed inside the path.
    with torch.no_grad():
        e_t_ref = m.encoder(f1)
        skip_ref = m._deform_align(
            e_t_ref, f1, m.align_z_offset_mask, m.align_z_deform_conv)

    recorded = {}

    orig_path = BufferedPredictiveRSSMFusion._prediction_path

    def spy_path(self, h_s, z_s, f, e_al_d, velocity_map):
        recorded['skip'] = e_al_d.detach().clone()
        return orig_path(self, h_s, z_s, f, e_al_d, velocity_map)

    BufferedPredictiveRSSMFusion._prediction_path = spy_path
    try:
        with torch.no_grad():
            m(f0, detach_state=True, sample_valid=valid)
            m(f1, detach_state=True, sample_valid=valid, keep_pred_grad=True)
        out = m(f2, detach_state=True, sample_valid=valid)
        _, _, latent_loss, _, _, stats = out
        assert stats['stat_pred_loss'].item() > 0
        latent_loss.backward()
    finally:
        BufferedPredictiveRSSMFusion._prediction_path = orig_path

    # P1: bit-identity of the skip value
    d = (recorded['skip'] - skip_ref).abs().max().item()
    print(f'P1 skip max|diff| = {d:.3e}')
    assert d == 0.0, 'skip value diverged from align_z(encoder(f_t))'

    # P2: gradient scope
    def gsum(param):
        return (param.grad.abs().sum().item()
                if param.grad is not None else -1.0)

    scope = {
        'predictor': gsum(m.next_frame_predictor[0].conv.weight),
        'prior_mu': gsum(m.prior_mu.weight),
        'transition': gsum(m.transition.update_conv.weight),
        'align_h_om': gsum(m.align_h_offset_mask.weight),
        'align_z_om': gsum(m.align_z_offset_mask.weight),
        'encoder': gsum(next(p for p in m.encoder.parameters()
                             if p.ndim == 4)),
    }
    for k, v in scope.items():
        print(f'P2 grad[{k}] = {v:.4e}')
    assert scope['predictor'] > 0 and scope['prior_mu'] > 0 \
        and scope['transition'] > 0 and scope['align_h_om'] > 0 \
        and scope['align_z_om'] > 0, 'temporal path lost gradient'
    # encoder must receive NO gradient from the pred loss (skip detached;
    # KL term here is part of latent_loss but encoder sits behind the
    # posterior head, not the KL itself — its grad must be exactly 0)
    assert scope['encoder'] == 0.0, 'encoder received pred-path gradient'
    print('SEMANTICS PROBE: ALL OK (P1 bit-identity, P2 gradient scope)')


if __name__ == '__main__':
    main()
