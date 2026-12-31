# Stage B v6 readout with Stage A v5d-AB-split balance8 initialization.
# Invalid 3e->18e resume fix: keep the original 3e run's epoch_1 checkpoint
# (its epoch-1 LR is 2e-4, matching the continuous 18e schedule's epoch 1),
# then rerun epochs 2..18 with the continuous 18-epoch CosineAnnealing
# schedule in a fresh workdir.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_balance8init_3e.py'

max_epochs = 18
runner = dict(type='EpochBasedRunner', max_epochs=18)
load_from = None
resume_from = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_balance8init_seed0_gpu7_20261224/epoch_1.pth'
)
work_dir = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_balance8init_from_ep1_seed0_gpu7_20261225'
)
