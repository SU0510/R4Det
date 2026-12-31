# Stage B Max v13-h1rel r20f05 fix + prior_mu normalized mean alignment (0.03).
#
# Single-variable follow-up to fix4: keep the fix4 config unchanged and add
# only prior_occ.prior_mu_align_weight=0.03 (normalized MSE from prior_mu to
# detached posterior mean mu_q; mean only, no logstd/variance term).
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_fix_18e.py'

model = dict(
    temporal_fusion=dict(
        prior_occ=dict(
            prior_mu_align_weight=0.03,
        ),
    ),
)

work_dir = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_fix_meanalign003_seed0_gpu7_20261228'
)
