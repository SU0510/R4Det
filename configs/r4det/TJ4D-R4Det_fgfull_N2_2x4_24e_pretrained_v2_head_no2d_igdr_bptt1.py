# FG-FULL N=2 no2d/noIGDR BPTT1, matched to the final-source N=3 arm.
#
# Comparator:
#   TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt1.py
#
# The only intended modeling change is temporal window N=3 -> N=2. Keep the
# RSSM hidden dimension, BPTT setting, source checkpoint, optimizer, budget,
# validation protocol, and seed identical. All four seq_len declarations are
# overridden together so model and train/val/test data cannot silently drift.
# This config is based on the post-dataflow-fix source boundary and must not be
# compared directly with the historical pre-fix N2 exploratory run.

_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt1.py'

model = dict(
    seq_len=2,
    rssm_bptt_steps=1,
)

data = dict(
    train=dict(dataset=dict(seq_len=2)),
    val=dict(seq_len=2),
    test=dict(seq_len=2),
)
