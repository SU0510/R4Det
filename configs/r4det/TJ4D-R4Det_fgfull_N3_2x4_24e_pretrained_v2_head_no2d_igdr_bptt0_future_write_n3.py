# N=3 double-edge recency-weighted future-write treatment.
#
# Base control (unchanged recipes / initialization):
#   TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py
#
# The only modeling delta is temporal_fusion.future_write_*.  N=3, the
# original rssm_bptt_steps=0, data protocol, batch/LR/scheduler/horizon and
# pretrained initialization are inherited unchanged.  The branch recomputes a
# private local RSSM rollout from detached BEV observations; it does not turn
# on the history BPTT path.
_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

model = dict(
    temporal_fusion=dict(
        future_write_all_history_edges=True,
        future_write_hidden_dim=128,
        future_write_loss_weight=0.1,
        future_write_match_dist=2.0,
        future_write_context_radius=1,
    ),
)
