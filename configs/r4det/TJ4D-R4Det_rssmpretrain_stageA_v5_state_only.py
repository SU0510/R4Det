# Stage A v5: single-variable alignment change from Stage A v4.
# Keep all v4 loss weights / recipe unchanged; change only the deformable
# alignment offset input to state_only (no current-frame feature in offset).
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v4_global_l1_weighted.py'

model = dict(
    temporal_fusion=dict(
        align_offset_mode='state_only',
        align_mode='deform',
    ),
)
