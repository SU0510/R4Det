# Official-pretrain KL-only Balance-v1 + official LACA with checkpointing.
#
# This run starts directly from the official TJ4D pretrained checkpoint.
# LACA follows the official trainable configuration (with_cp=False,
# freeze_cross=False, freeze_self=False); activation checkpointing is enabled
# only to fit the unchanged 24 GiB micro-batch. The next-frame predictor is
# not built, so the only RSSM auxiliary objective is KL balancing with
# per-cell free-bits.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_balancev1_laca.py'

load_from = '/home/lurui/source/r4det_officialized_bundle_20261104/checkpoints/pretrained_tj4d.pth'

model = dict(
    use_backward_projection=True,
    backward_projection=dict(
        with_cp=False,
        freeze_cross=False,
        freeze_self=False,
        gradient_checkpointing=True),
    temporal_fusion=dict(
        build_predictor=False,
        pred_weight=0.0),
)
