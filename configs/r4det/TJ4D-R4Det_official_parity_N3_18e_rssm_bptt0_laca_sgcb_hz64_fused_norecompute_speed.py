_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'

model = dict(
    disable_2d_after_init=True,
    use_igdr=False,
    temporal_fusion=dict(latent_dim=64, h_dim=64),
    pts_bbox_head=dict(sgcb=dict(
        ctx_channels=64,
        sample_chunk_anchors=16384,
        fused_sampling=True,
        sample_norecompute=True,
    )),
)
