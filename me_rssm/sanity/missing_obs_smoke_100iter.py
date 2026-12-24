# 100-iter single-card smoke for the Missing-Obs screen arm (real data,
# NO val, no AP claim). Preregistration: docs/missing_obs_prereg_20261026.md.
# S0 gate: clean exit, finite losses, stat_obs_drop_frac ~0.25 and
# stat_blackout_frac ~0.19 (0.25 over the 3 of 4 window frames that have a
# previous base) present in the log, anomaly off receipt, before the 12e
# screen launch.
import os
import sys
_sys_path_hack = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if _sys_path_hack not in sys.path:
    sys.path.insert(0, _sys_path_hack)

import me_rssm  # noqa: E402,F401

_base_ = ('../../configs/r4det/'
          'TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_missing_obs.py')

runner = dict(_delete_=True, type='IterBasedRunner', max_iters=100)
lr_config = dict(
    _delete_=True,
    policy='CosineAnnealing',
    warmup=None,
    warmup_iters=0,
    warmup_ratio=0.1,
    min_lr_ratio=1e-5,
    by_epoch=False)
evaluation = dict(interval=100000)
checkpoint_config = dict(interval=100000)
