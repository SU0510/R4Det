_base_ = './TJ4D-R4Det_quality_head_qonly_n3_bptt0_ep18_4e_20261024.py'

# Matched-GRU producer for the Phase-1 engineering Q-only comparison.
# Only the temporal fusion family and load_from differ from the existing
# RSSM-producer Q-only recipe.
find_unused_parameters = True

model = dict(
    temporal_fusion=dict(
        _delete_=True,
        type='TemporalDeformableFusionBaseline',
        in_channels=256,
        out_channels=256,
        kernel_size=3,
        deform_groups=1,
        gate_kernel_size=1,
        norm_cfg=dict(type='BN', requires_grad=True),
        act_cfg=dict(type='ReLU', inplace=True),
    ),
    rssm_bptt_steps=0,
)

# The GRU control emits no KL/reconstruction objective.
custom_hooks = []

load_from = (
    '/data/lurui/work_dirs/'
    'fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_gru_seed0_20261101/'
    'epoch_24.pth')
