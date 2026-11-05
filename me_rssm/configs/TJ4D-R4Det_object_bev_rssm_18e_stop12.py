"""ObjectBEV RSSM single-GPU check: full 18e recipe, stop after epoch 12.

The 18e horizon and cosine/LR settings match
``configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_18e_pretrained_v2_head_no2d_igdr.py``.
The run stops only after epoch 12; it does not shorten the schedule to 12e.
The object-bank KL weight follows the same 0->8 epoch warm-up concept while
retaining the ObjectBEV design value 0.001.
"""

_base_ = ['./TJ4D-R4Det_object_bev_rssm.py']

custom_imports = dict(imports=[
    'mmdet3d',
    'me_rssm.object_bev.detector',
    'me_rssm.object_bev.short_run_hooks',
])

runner = dict(type='EpochBasedRunner', max_epochs=18)

lr_config = dict(
    policy='CosineAnnealing',
    warmup=None,
    min_lr_ratio=1e-5,
)

# The object bank is randomly initialized (unlike the pretrained dense RSSM).
# A zero-KL epoch let the posterior-prior gap grow from 0.57 to >650 by iter
# 2,500; keep the design KL weight active from epoch 0 instead of copying the
# dense-RSSM warm-up schedule.
custom_hooks = [
    dict(
        type='ObjectBEVKLWeightHook',
        start_epoch=0,
        end_epoch=1,
        start_value=0.001,
        end_value=0.001,
    ),
    dict(type='StopAfterEpochHook', stop_epoch=12, priority='HIGH'),
]

data = dict(workers_per_gpu=4)
