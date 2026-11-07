# Inline predictive RSSM: mainline KL + live one-step predictor, on LACA.
#
# Base: the KL-only LACA run (official_parity_N3_18e_rssm_bptt0_balancev1_
# klonly_laca_gc_official_pretrain). Exactly two deltas (§208/§208.8):
#   1. KL reverts to the mainline MotionAlignedRSSMFusion recipe:
#      per-element free_nats=1.0, no L_dyn/L_rep balancing, no per-cell
#      aggregation. The balanced/per-cell variant was judged negative on
#      the 18e mainline (-1.66) and is NOT retried here.
#   2. The predictor is rebuilt and wired INLINE: g(h_t, mu_p) is scored
#      against the current frame's e_t (detached) inside the same forward,
#      so every predictor parameter sits on a live gradient path under
#      rssm_bptt_steps=0 (the cross-frame _pred_buffer mechanism is dead
#      code there). h_t depends only on the previous state, keeping the
#      "state predicts observation" semantics.
# LACA stays exactly as the base run (official trainable config +
# gradient_checkpointing). Init checkpoint unchanged.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_balancev1_klonly_laca_gc_official_pretrain.py'

load_from = '/home/lurui/source/r4det_officialized_bundle_20261104/checkpoints/pretrained_tj4d.pth'

model = dict(
    temporal_fusion=dict(
        _delete_=True,
        type='InlinePredictiveRSSMFusion',
        in_channels=256,
        out_channels=256,
        kernel_size=3,
        latent_dim=256,
        hidden_dim=128,
        action_dim=0,
        kl_scale=1.0,
        free_nats=1.0,
        min_std=0.1,
        init_std=0.2,
        pred_weight=1.0,
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
    ),
)
