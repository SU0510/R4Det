# FG-FULL N=4 without the 2D instance branch or IGDR, with temporal BPTT.
#
# Paired counterpart to:
#   TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py
#
# The only intended modeling change is rssm_bptt_steps 0 -> 1, mirroring the
# N3 BPTT0/BPTT1 matched pair. seq_len stays 4 and the BPTT flag is explicit:
# the legacy N4 family ran BPTT1 only through the silent default documented in
# training_runs_full.md section 104.29, which must not recur here.

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py'

model = dict(
    rssm_bptt_steps=1,
)
