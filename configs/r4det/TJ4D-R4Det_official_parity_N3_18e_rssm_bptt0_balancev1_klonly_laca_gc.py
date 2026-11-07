# Official-parity KL-only Balance-v1 + fully trainable LACA with checkpointing.
#
# This run starts from the completed no-LACA 18e run and merges the official
# pretrained backward_projection / proposal_layer_latter weights. The LACA
# cross and self transformers remain trainable; their forward activations are
# recomputed in backward to fit the unchanged 24 GiB micro-batch. The
# next-frame predictor is not built, so the only RSSM auxiliary objective is
# KL balancing with per-cell free-bits.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_balancev1_laca.py'

load_from = (
    '/data/lurui/work_dirs/'
    'queue_balancev1_klonly_laca_gc_after_nolaca_20261107/'
    'init_balancev1_klonly_laca_gc_from_nolaca_ep18.pth'
)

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
