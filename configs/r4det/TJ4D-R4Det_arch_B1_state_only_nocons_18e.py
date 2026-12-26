# Leak-free alignment B1: same A2 consumer, remove current-frame posterior
# consistency, and make the deformable offset input state-only (zero current
# feat channels). Alignment parameter shapes stay unchanged.
_base_ = './TJ4D-R4Det_arch_A2_aligned_sgcb_18e.py'

model = dict(
    temporal_fusion=dict(
        align_offset_mode='state_only',
        align_mode='deform',
        aligned_prior_consumer=dict(
            enabled=True,
            checkpoint=True,
            mode='sgcb_readout',
            norm='channel_rms',
            consistency_mode='none',
        ),
    ),
)
