# From-scratch bs4 / BPTT0 GP-MSF arm initialized from the best saved
# no2d_igdr seed1 checkpoint.
#
# The seed1 no2d_igdr run has all-epoch peak 43.1449 @ epoch 15, but that
# checkpoint was not retained.  The best saved checkpoint is epoch 16 at
# 42.2904; use it as the model-only initialization while restarting the
# optimizer/schedule at epoch 1.  Saving every epoch is evaluation-only and
# keeps direct evidence if an early epoch collapses.

_base_ = './TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_activecells_bptt0_bs4.py'

load_from = '/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed1/epoch_16.pth'
checkpoint_config = dict(interval=1)
