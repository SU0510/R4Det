# Short preregistered validation of true aligned 3D-IoU quality supervision.
# Single intervention relative to the frozen GP-MSF source arm:
# legacy_centerness -> aligned_iou3d. No negative samples, score fusion, or readout.
_base_ = './TJ4D-head_iou3d.py'

runner = dict(type='EpochBasedRunner', max_epochs=4)
evaluation = dict(interval=1)
checkpoint_config = dict(interval=1, max_keep_ckpts=-1)
log_config = dict(interval=20, hooks=[dict(type='TextLoggerHook'),
                                      dict(type='TensorboardLoggerHook')])
seed = 20261018
work_dir = '/data/lurui/work_dirs/head_iou3d_short_20261018'
