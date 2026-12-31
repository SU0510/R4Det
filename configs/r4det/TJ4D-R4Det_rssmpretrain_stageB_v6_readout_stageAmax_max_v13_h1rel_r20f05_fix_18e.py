# Stage B Max v13-h1rel r20f05 fix candidate.
#
# Fixes identified by the GPU5 ep3 diagnosis:
#   - H1 feature teacher uses deterministic posterior mean (mu_q), not the
#     sampled posterior z_t, reducing target noise.
#   - H1 feature projection detaches output_proj weights so H1 trains the
#     temporal prior/transition without moving the shared detection output
#     projection learned by L_det.
#   - H1 prior_mu/prior_logstd heads use detached weights with a controlled
#     straight-through gradient scale (0.15), preserving a bounded prior
#     learning signal while preventing H1 from dominating shared prior heads.
#   - H1 raw/feature weights are set to 0.38/0.09 with 500-step warmup and
#     forecast_occ loss_weight 1.1 (from 1.2): 0.26/0.065 kept H1 alive but
#     its 8-batch audit had a noisy aux_sum median 61.3% (det gradient
#     shifted); 0.38/0.09 + forecast 1.1 leaves H1 ~1.1-1.2% det_box share
#     while targeting aux_sum comfortably below 50%.
#   - Centered reliability keeps its dynamic range but is mean-normalized to
#     0.5 per sample, preventing history/aligned residual inflation and
#     overconfident reliability from the fixed center=log(0.9).
# Keeps v13 base (forecast_occ 1.2, prior_occ 0.35) and H1 raw 0.20 /
# feature 0.05 from the r20f05 candidate.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_18e.py'

model = dict(
    temporal_fusion=dict(
        forecast_occ=dict(
            loss_weight=1.1,
            strict_history_h1_weight=0.38,
            strict_history_h1_feature_weight=0.09,
            strict_history_h1_detach_output_proj=True,
            strict_history_h1_detach_prior_heads=True,
            strict_history_h1_prior_head_grad_scale=0.15,
            strict_history_h1_use_posterior_mu=True,
            strict_history_h1_warmup_iters=500,
        ),
        history_consumer=dict(
            reliability_target_mean=0.5,
        ),
        aligned_prior_consumer=dict(
            reliability_target_mean=0.5,
        ),
    ),
)

work_dir = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_fix_seed0_gpu5_20261228'
)
