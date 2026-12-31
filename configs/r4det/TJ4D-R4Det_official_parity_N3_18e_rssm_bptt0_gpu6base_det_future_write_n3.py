# N=3 double-edge future-write on the GPU6 official_parity clean base.
# The base is the completed GPU6 18e run (Peak-3 45.9064). Only the
# future-write branch is added; all other resolved settings are inherited.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det.py'

model = dict(
    temporal_fusion=dict(
        future_write_all_history_edges=True,
        future_write_hidden_dim=128,
        future_write_loss_weight=0.1,
        future_write_match_dist=2.0,
        future_write_context_radius=1,
    ),
)
