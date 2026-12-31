# sgcbv1 18e aggressive speed arm: deferred no-2D + h/z64 + no-recompute.
# External BEV stays 256ch; 18e cosine, GA6 effective batch 12 and KL ep0-8 stay unchanged.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'

model = dict(
    disable_2d_after_init=True,
    use_igdr=False,
    temporal_fusion=dict(latent_dim=64, h_dim=64),
    pts_bbox_head=dict(sgcb=dict(
        ctx_channels=64,
        sample_chunk_anchors=16384,
        sample_norecompute=True,
    )),
)

checkpoint_config = dict(interval=4)
