# Stage A v2 candidate B: unclamped prior KL branch (2026-12-18).
# Fresh-init 120-iter short check at free_nats=0.5 showed raw KL trending
# down from 8.07 to 0.775 and clamped_ratio rising 0.53->0.73; ep2-resume
# check showed floor 0.5 still collapses to raw KL <0.5 and prior gradients
# dying. This candidate removes the free-nats clamp entirely (dyn branch
# keeps continuous prior gradient; rep branch weight 0.01 protects posterior).
_base_ = './TJ4D-R4Det_rssmpretrain_stageA_v2_balanced.py'
model = dict(
    temporal_fusion=dict(
        free_nats=0.0,
    ),
)
