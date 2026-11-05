"""Audit the officialized bundle's 18e official-R4Det optimization recipe."""

import os
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

from mmcv import Config

OFFICIAL = os.path.join(
    _REPO, 'configs/r4det/TJ4D-R4Det_det3d_2x4_12e.py')
RUN = os.path.join(
    _REPO,
    'configs/r4det/'
    'TJ4D-R4Det_fgfull_N3_2x4_18e_pretrained_v2_head_officialized_minus_pdf_igdr_bptt0.py')

official = Config.fromfile(OFFICIAL)
run = Config.fromfile(RUN)

# Complete 18-epoch horizon and the official detection-stage optimizer recipe.
assert int(official.runner.max_epochs) == 18
assert int(run.runner.max_epochs) == 18
assert run.optimizer.type == official.optimizer.type == 'AdamW'
assert float(run.optimizer.lr) == float(official.optimizer.lr) == 2e-4
assert tuple(run.optimizer.betas) == tuple(official.optimizer.betas) == (0.95, 0.99)
assert float(run.optimizer.weight_decay) == float(official.optimizer.weight_decay) == 0.01
assert run.lr_config.policy == official.lr_config.policy == 'CosineAnnealing'
assert run.lr_config.warmup is None and official.lr_config.warmup is None
assert float(run.lr_config.min_lr_ratio) == float(official.lr_config.min_lr_ratio) == 1e-5
assert int(run.optimizer_config.grad_clip.max_norm) == 35

# Keep the established microbatch and dataloader control: effective batch is
# DDP3 x 2 samples x GA2 = 12, without reintroducing the unstable bs4 path.
assert int(run.data.samples_per_gpu) == 2
assert int(run.data.workers_per_gpu) == 2
assert run.optimizer_config.type == 'GradientCumulativeOptimizerHook'
assert int(run.optimizer_config.cumulative_iters) == 2

# KL ramp scales with the horizon: 10/24 -> 8/18, final weight remains 1.0.
hook = run.custom_hooks[0]
assert hook.type == 'KLScaleSchedulerHook'
assert int(hook.start_epoch) == 0
assert int(hook.end_epoch) == 8
assert float(hook.start_value) == 0.0
assert float(hook.end_value) == 1.0

assert int(run.evaluation.interval) == 1
assert int(run.checkpoint_config.interval) == 2
assert int(run.model.seq_len) == 3
assert int(run.model.rssm_bptt_steps) == 0

# tools/train_vod.py calls cfg.dump(). Reproduce its YAPF formatting path so an
# imported helper class cannot leak into the generated config and abort launch.
compile(run.pretty_text, '<officialized-18e-pretty-text>', 'exec')

print('[PASS] officialized 18e: official AdamW/lr=2e-4/cosine18; '
      'bs2+GA2+workers2; KL 0->1 ep0-8; final epoch18')
