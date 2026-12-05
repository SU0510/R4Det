# Single-GPU 18e N=3 BPTT0 control for the double-edge future-write study.
# Effective batch is matched to 3-GPU bs2 x GA2: 1 GPU x bs2 x GA6 = 12.
_base_ = './TJ4D-R4Det_fgfull_N4_2x4_18e_pretrained_v2_head_no2d_igdr_bptt0.py'

model = dict(
    seq_len=3,
    rssm_bptt_steps=0,
)

data = dict(
    train=dict(dataset=dict(seq_len=3)),
    val=dict(seq_len=3),
    test=dict(seq_len=3),
)

optimizer_config = dict(
    type='GradientCumulativeOptimizerHook',
    cumulative_iters=6,
)
