# Leak-free alignment control C0: same A2 consumer base, but remove the
# current-frame posterior consistency term from the aligned-prior readout.
# Main-path deformable alignment still uses [current_feat, state].
_base_ = './TJ4D-R4Det_arch_A2_aligned_sgcb_18e.py'

model = dict(
    temporal_fusion=dict(
        align_offset_mode='current_and_state',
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
