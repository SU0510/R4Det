# FG-FULL N=3 without the 2D instance branch, IGDR, or temporal BPTT.
#
# Single run requested by the user on 2026-10-21:
#   - baseline stack: no2d + no-IGDR (ConcatConvFusion)
#   - temporal window: N=3 (seq_len=3)
#   - history gradients: disabled (rssm_bptt_steps=0)
#
# Relative to the N=4 BPTT0 noIGDR reference, the only modeling change is
# seq_len 4 -> 3. All four temporal data declarations are kept in sync so the
# model and train/val/test datasets see the same frame count. The explicit
# rssm_bptt_steps pin prevents the historical silent-default drift.

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

model = dict(
    seq_len=3,
    rssm_bptt_steps=0,
)

data = dict(
    train=dict(dataset=dict(seq_len=3)),
    val=dict(seq_len=3),
    test=dict(seq_len=3),
)
