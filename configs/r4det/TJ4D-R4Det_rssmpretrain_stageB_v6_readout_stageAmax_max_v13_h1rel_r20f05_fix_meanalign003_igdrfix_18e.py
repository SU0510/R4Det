# Stage B Max v13-h1rel r20f05 fix + prior_mu mean alignment (0.03)
# + IGDR repair overlay.
#
# IGDR repair (single overlay on the proven meanalign003 config):
#   - support map uses foreground mask probability * 2D detection confidence
#     (det_scores propagated through the 2D RoI intermediate);
#   - instance features are mask-weighted pooled instead of square-RoI mean;
#   - attention is a masked softmax over supported instances only;
#   - per-cell RMS normalization replaces sparse-support global RMS;
#   - residual scale is bounded to 0.10 and stats report applied delta too.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_fix_meanalign003_18e.py'

work_dir = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_fix_meanalign003_igdrfix_seed0_gpu7_20261229'
)

model = dict(
    use_igdr=True,
    igdr_residual_scale=0.10,
    igdr_attention_temperature=0.01,
    meta_info=dict(
        figures_path=(
            '/data/lurui/work_dirs/'
            'stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_fix_meanalign003_igdrfix_seed0_gpu7_20261229/figures_path'),
        project_name='TJ4D-R4Det_stageB_v13_h1rel_r20f05_fix_meanalign003_igdrfix',
    ),
)
