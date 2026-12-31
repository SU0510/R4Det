_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'

model = dict(
    disable_2d_after_init=True,
    use_igdr=False,
    pts_bbox_head=dict(sgcb=dict(
        sample_chunk_anchors=8192,
        sample_norecompute=True,
    )),
)
