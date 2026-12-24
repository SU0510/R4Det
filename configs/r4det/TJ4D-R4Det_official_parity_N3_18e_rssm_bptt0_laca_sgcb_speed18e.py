# sgcbv1 18e speed bundle: deferred no-2D removal + SGCB chunk 16384.
# TF32 is enabled at launch through TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1.
# The 18e cosine, GA6 effective batch 12, KL ep0-8 and seed0 stay unchanged.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'

model = dict(
    disable_2d_after_init=True,
    use_igdr=False,
    pts_bbox_head=dict(sgcb=dict(sample_chunk_anchors=16384)),
)

# Disk-driven checkpoint cadence only; validation still runs every epoch.
checkpoint_config = dict(interval=4)
