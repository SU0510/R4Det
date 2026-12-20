_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'

model = dict(
    pts_bbox_head=dict(sgcb=dict(sample_chunk_anchors=8192)),
)
