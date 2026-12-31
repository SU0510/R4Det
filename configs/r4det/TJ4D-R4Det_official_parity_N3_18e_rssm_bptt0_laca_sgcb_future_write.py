# SGCB-v1 + local future-existence write objective.
#
# The only model delta is temporal_fusion.future_write.  The last history
# frame keeps a local fusion graph and predicts whether each previous GT
# object persists into the current frame, using only h/z at its previous
# centre.  Backbone/LACA and the detection recurrence stay detached.
_base_ = './TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py'

model = dict(
    temporal_fusion=dict(
        future_write=dict(
            head_hidden_dim=128,
            loss_weight=0.1,
            match_dist=2.0,
            radar_zero_only=False,
            context_radius=1,
            z_tolerance=0.3,
        ),
    ),
)
