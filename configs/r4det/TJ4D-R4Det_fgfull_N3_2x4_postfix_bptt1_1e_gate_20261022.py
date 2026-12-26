# Post-fix one-epoch gate for the N=3 no-2D/no-IGDR BPTT1 arm.
#
# Purpose: exercise the finalized training/evaluation dataflow (459f3f2 and
# a502959) from the same source checkpoint, seed, DDP3 recipe and N3 BPTT1
# model as the pre-fix 507aa96 24e exploratory run. This is a runtime/linkage
# gate, not a performance result and not a replacement for the matched 24e
# BPTT0/BPTT1 pair.
#
# Relative to the paired 24e BPTT1 config, only the training budget and
# checkpoint cadence change.
_base_ = './TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt1.py'

runner = dict(type='EpochBasedRunner', max_epochs=1)
checkpoint_config = dict(interval=1)
