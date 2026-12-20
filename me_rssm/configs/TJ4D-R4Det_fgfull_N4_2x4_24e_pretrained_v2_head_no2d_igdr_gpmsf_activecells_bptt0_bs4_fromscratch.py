# From-scratch GP-MSF bs4 / BPTT0 arm.
#
# This is the no2d_igdr architecture/recipe that produced the best observed
# seed1 no2d_igdr peak (43.1449 @ epoch 15), with only the new GP-MSF fusion
# added.  Training starts at epoch 1 from the standard inherited
# checkpoints/pretrained_tj4d.pth initialization; no best-run checkpoint and
# no optimizer/resume state are loaded.
#
# Saving every epoch is evaluation-only and keeps direct evidence if an early
# epoch collapses.

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_activecells_bptt0_bs4.py'

checkpoint_config = dict(interval=1)
