# N=4 18e schedule with the BPTT0 temporal-gradient boundary made explicit.
_base_ = './TJ4D-R4Det_fgfull_N4_2x4_18e_pretrained_v2_head_no2d_igdr.py'

model = dict(rssm_bptt_steps=0)
