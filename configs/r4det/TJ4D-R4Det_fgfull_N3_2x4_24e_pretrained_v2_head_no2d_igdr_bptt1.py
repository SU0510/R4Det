# FG-FULL N=3 without the 2D instance branch or IGDR, with temporal BPTT.
#
# Paired counterpart to:
#   TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py
#
# The only intended modeling change is rssm_bptt_steps 0 -> 1. The model and
# all train/val/test datasets keep seq_len=3, and the BPTT flag remains explicit
# to avoid silent inheritance drift.

_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

model = dict(
    rssm_bptt_steps=1,
)
