# Stage B v6 readout balance8-init Max, fresh 18e run from balance8 StageA ep3.
#
# Balance8-compatible initialization/config:
#   * StageA checkpoint = balance8 epoch_3 (NOT StageA-Max);
#   * StageA-matched temporal fusion arch flags come from balance8init_3e.py
#     (forecast_occ.use_prev_z=True, prior_occ.separate_continuous_head=True);
#   * StageB v6/baseline loss weights are unchanged (no StageA-Max weight audit
#     and no StageA H1/H2 strict-history supervision are enabled here).
#
# StageB-only Max changes included in the paired snapshot code:
#   * history_consumer gate_scale=0.5 (late-saturation risk);
#   * aligned_prior_gate active in sgcb_readout + per-channel prior_logstd
#     reliability modulation in SGCB prior evidence;
#   * current-frame invalid-history aux-loss masking and invalid-history
#     history-residual / aligned-prior evidence masking;
#   * smooth softplus upper bound on RSSM logstd (keeps prior_logstd gradient
#     alive at the std<=1 boundary without STE instability).
#
# Fresh run: no resume_from; starts at epoch 1 from balance8 StageA ep3 init.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_balance8init_3e.py'

max_epochs = 18
runner = dict(type='EpochBasedRunner', max_epochs=18)
model = dict(
    temporal_fusion=dict(
        history_consumer=dict(
            gate_scale=0.5,
        ),
    ),
)
load_from = '/data/lurui/work_dirs/predpretrain_stageA_v5d_AB_split_balance8_seed0_gpu5_20261223/epoch_3.pth'
resume_from = None
work_dir = '/data/lurui/work_dirs/stageB_v6_readout_balance8init_max_seed0_gpu7_20261225'
