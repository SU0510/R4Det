# Matched treatment: only the N=3 double-edge future-write auxiliary objective
# differs from TJ4D-R4Det_fgfull_N3_2x4_18e_pretrained_v2_head_no2d_igdr_bptt0.
_base_ = './TJ4D-R4Det_fgfull_N3_2x4_18e_pretrained_v2_head_no2d_igdr_bptt0.py'

model = dict(
    temporal_fusion=dict(
        future_write_all_history_edges=True,
        future_write_hidden_dim=128,
        future_write_loss_weight=0.1,
        future_write_match_dist=2.0,
        future_write_context_radius=1,
    ),
)
