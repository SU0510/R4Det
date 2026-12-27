# Dual-path prototype D0:
#   observation path: C0 current-frame-aligned A2 SGCB/box-head readout
#                     (consistency off, no dense BEV residual);
#   causal strict path: A3 strict history BEV residual from pre-current h/z,
#                       using no current-frame feature.
# Main fusion KL/forecast still use the observation-path aligned prior in
# this prototype; do not interpret them as strict-prior quantities.
_base_ = './TJ4D-R4Det_arch_C0_current_align_nocons_18e.py'

model = dict(
    temporal_fusion=dict(
        history_consumer=dict(
            enabled=True,
            norm='channel_rms',
            gate_activation='tanh',
            checkpoint=True,
        ),
    ),
)

# Save an iter-300 checkpoint for overlap/leakage probes; 300-iter prototype
# runs are stopped after the checkpoint is written.
checkpoint_config = dict(
    interval=300,
    by_epoch=False,
    save_optimizer=True,
    max_keep_ckpts=1,
    save_last=False,
)
