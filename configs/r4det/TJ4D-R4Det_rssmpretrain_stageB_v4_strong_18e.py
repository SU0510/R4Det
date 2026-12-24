# Stage B v4 strong: detection protocol + Stage A v4 warm-start/aux supervision.
#
# Goal: use the best Stage A (v4 evidence-balanced 3e pretrain) as the RSSM
# initializer, and keep the grounded auxiliary objectives that produced it
# alive during Stage B detection training instead of discarding the learned
# occ_pred_head / posterior_occ_head.
#
# This is deliberately NOT the clean Stage-B-v0 control (which is trunk n3pkg
# verbatim + load_from only).  Relative to the running v1 Stage B, this config
# changes:
#   1. load_from -> Stage A v4 product (after v4 ep3 is complete);
#   2. keeps Stage A v4 forecast_occ + posterior_occ + balanced no-free KL;
#   3. keeps Stage A v4 bptt2 + future_write=None so the aux history path keeps
#      the live 2-step state chain (fw+bptt2 at N=3 gives folded history frames
#      an fw write target and lets fw take over the cross-frame gradient).
#   4. keeps detection protocol ON: use_box3d_supervision=True, 18e, SGCB/box
#      losses and validation enabled; FRPN proposal loss stays at the trunk
#      detection weight 0.1 (Stage A's 0.025 was a pretrain balance value).
#
# Prerequisites before launching:
#   - Current smoke/probe uses Stage A v4 epoch_2.pth explicitly (user
#     2026-12-19 instruction: load_from checkpoint = v4 ep2).  Once v4 ep3
#     finishes, select the final best checkpoint and point load_from to the
#     exported pretrained_rssm_pred.pth product.
#   - Run a 1-batch GPU smoke first: bptt2 + forecast/posterior aux + full
#     detection has not been smoke-tested together; verify finite losses,
#     memory headroom, and that occ_pred_head/posterior_occ_head keys load.
#   - Keep this as a separate arm vs the running v1 Stage B and trunk baseline;
#     do not overwrite the running StageB config.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_n3pkg_18e.py'

load_from = (
    '/data/lurui/work_dirs/'
    'predpretrain_stageA_v4_global_l1_weighted_seed0_gpu5_20261218/'
    'epoch_2.pth'
)

runner = dict(max_epochs=18)

model = dict(
    # detection losses/val stay ON
    use_box3d_supervision=True,
    # match Stage A v4: live 2-step state chain for the grounded aux terms
    rssm_bptt_steps=2,
    temporal_fusion=dict(
        # Stage A v4 trained auxiliary heads with future_write OFF; keeping
        # fw ON with bptt2 at N=3 makes the fw folded-frame path mask the
        # aux history path.  Do not re-enable fw in this arm.
        future_write=None,
        # Stage A v4 balanced no-free KL (v4: 0.125 / 0.0125)
        free_nats=0.0,
        kl_scale=1.0,
        kl_beta_dyn=0.125,
        kl_beta_rep=0.0125,
        forecast_occ=dict(
            enabled=True,
            # 2x Stage A v4 weight: detection loss dominates shared modules by
            # ~10-30x at v4 aux weights (bs2 checkpointed grad probe 2026-12-19,
            # see docs/training_runs_full.md §361).  Raise aux 2x to keep the
            # grounded objectives as a meaningful regularizer while leaving
            # detection/SGCB/proposal and KL untouched in this arm.
            loss_weight=4.0,
            fg_alpha=5.0,
            head_hidden_dim=64,
        ),
        posterior_occ=dict(
            enabled=True,
            # 2x Stage A v4 weight (1.0 -> 2.0), same rationale as forecast.
            loss_weight=2.0,
            fg_alpha=5.0,
            head_hidden_dim=64,
            vel_scale=20.0,
            rcs_scale=15.0,
            occ_weight=0.7,
            vel_weight=1.8,
            z_weight=2.6,
            rcs_weight=1.5,
            masked_l1_norm='global',
        ),
        # Strict history-only / prior consumer into the detection head:
        # pre-current h/z -> identity transition -> prior_mu -> output_proj
        # -> own per-channel RMS norm -> zero-init 1x1 gate residual.  It reads
        # no current-frame feature content and adds no new detection loss; the
        # detection gradient trains transition/prior_mu once the gate opens.
        history_consumer=dict(
            enabled=True,
            norm='channel_rms',
            gate_activation='tanh',
            checkpoint=True,
        ),
    ),
    # Detection-side FRPN weight: keep trunk detection protocol (0.1), not
    # Stage A's pretrain gradient-balance value (0.025).
    proposal_layer=dict(loss_weight=0.1),
)

# Pin KL scale at 1.0 for the whole Stage B, matching Stage A v4; the trunk
# base hook ramps 0->1 over ep0-8 which would contradict the warm-start KL
# contract.  mmcv replaces custom_hooks lists wholesale.
custom_hooks = [
    dict(type='KLScaleSchedulerHook',
         start_epoch=0, end_epoch=8,
         start_value=1.0, end_value=1.0),
]

# Fail fast at config parse time on the override contract.
_tf = model['temporal_fusion']
assert model['use_box3d_supervision'] is True
assert model['rssm_bptt_steps'] == 2
assert _tf['future_write'] is None
assert _tf['free_nats'] == 0.0
assert _tf['kl_scale'] == 1.0
assert _tf['kl_beta_dyn'] == 0.125
assert _tf['kl_beta_rep'] == 0.0125
assert _tf['forecast_occ']['enabled'] is True
assert _tf['forecast_occ']['loss_weight'] == 4.0
assert _tf['posterior_occ']['enabled'] is True
assert _tf['posterior_occ']['loss_weight'] == 2.0
assert _tf['posterior_occ']['masked_l1_norm'] == 'global'
assert _tf['history_consumer']['enabled'] is True
assert _tf['history_consumer']['norm'] == 'channel_rms'
assert _tf['history_consumer']['checkpoint'] is True
assert model['proposal_layer']['loss_weight'] == 0.1
assert runner['max_epochs'] == 18
