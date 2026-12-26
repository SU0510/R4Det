# Stage B v6 readout with Stage A v5d-AB-split balance8 initialization.
# Continuation of the 3-epoch balance8-init run after its natural epoch_3 exit:
# resume model/optimizer/epoch state from the 3e workdir's epoch_3.pth, then
# continue the 18-epoch schedule in a separate workdir. The current 3e process
# is not interrupted; a systemd handoff starts this config after epoch_3 lands.
_base_ = './TJ4D-R4Det_rssmpretrain_stageB_v6_readout_balance8init_3e.py'

max_epochs = 18
runner = dict(type='EpochBasedRunner', max_epochs=18)
load_from = None
resume_from = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_balance8init_seed0_gpu7_20261224/epoch_3.pth'
)
work_dir = (
    '/data/lurui/work_dirs/'
    'stageB_v6_readout_balance8init_seed0_gpu7_20261224_resume18e'
)
