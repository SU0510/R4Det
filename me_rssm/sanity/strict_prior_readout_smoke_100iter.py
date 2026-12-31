# 100-iter real-data smoke for the WM-1 strict-causal-prior screen.
# No validation and no AP claim.
#
# S0 requires a clean runtime receipt, finite losses/gradients/KL diagnostics,
# a non-degenerate PPR residual, no alignment parameters, and GPU4 < 24 GiB.
# Preregistration: docs/wm1_strict_prior_prereg_20261101.md.
import os
import sys

_sys_path_hack = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if _sys_path_hack not in sys.path:
    sys.path.insert(0, _sys_path_hack)

import me_rssm  # noqa: E402,F401

_base_ = (
    '../../configs/r4det/'
    'TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_'
    'strict_prior_readout_20261101.py')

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
