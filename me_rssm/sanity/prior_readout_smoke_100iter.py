# 100-iter single-card smoke for the Predictive Prior Readout screen arm.
# Real data, no val, no AP claim.  Preregistration:
# docs/predictive_prior_readout_prereg_20261027.md.
#
# S0 gate: clean exit, anomaly off, finite loss/grad_norm, and non-degenerate
# prior-readout diagnostics in the log.  Mechanism gradients are pinned by
# me_rssm/sanity/test_prior_readout_rssm.py before this smoke runs.
import os
import sys

_sys_path_hack = os.path.abspath(os.path.join(
    os.path.dirname(os.path.abspath(__file__)), '..', '..'))
if _sys_path_hack not in sys.path:
    sys.path.insert(0, _sys_path_hack)

import me_rssm  # noqa: E402,F401

_base_ = ('../../configs/r4det/'
          'TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_'
          'prior_readout.py')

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
