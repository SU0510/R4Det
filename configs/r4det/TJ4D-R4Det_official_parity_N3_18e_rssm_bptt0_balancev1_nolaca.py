# Official-parity RSSM control + BalancedPredictiveRSSMFusion v1, no LACA.
#
# Initialized from the official pretrained TJ4D checkpoint and trained for a
# fresh 18 epochs. All detection dataflow, mask/range-view supervision, optimizer, batch size,
# workers and KL ramp stay identical. Model changes relative to the control:
#   - LACA backward projection is disabled;
#   - balanced KL: KL(sg(q)||p) + 0.1 * KL(q||sg(p));
#   - per-cell 1.0-nat free-bits instead of the old per-element clamp;
#   - one-step next-frame prediction with pred_weight=1.0.
# The RSSM, balance-v1 and predictor weights are new; shared detection weights
# start from the official pretrained checkpoint.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0.py'

load_from = '/home/lurui/workspace/R4Det/checkpoints/pretrained_tj4d.pth'

model = dict(
    use_backward_projection=False,
    backward_projection=None,
    temporal_fusion=dict(
        _delete_=True,
        type='BalancedPredictiveRSSMFusion',
        in_channels=256,
        out_channels=256,
        kernel_size=3,
        latent_dim=256,
        hidden_dim=128,
        action_dim=0,
        kl_scale=1.0,
        free_nats=0.0,
        min_std=0.1,
        init_std=0.2,
        beta_dyn=1.0,
        beta_rep=0.1,
        free_nats_per_cell=1.0,
        pred_weight=1.0,
        align_kernel_size=3,
        align_deform_groups=1,
        align_z_state=True,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
    ),
)
