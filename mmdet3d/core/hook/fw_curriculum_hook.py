"""Horizon-curriculum hook for the fw v2 write package (component A).

Ramps the E2 (t-2 -> t) edge weight from 0 to its configured value over
[e0, e1] epochs:  scale(e) = w_max * clip((e - e0) / (e1 - e0), 0, 1).

The fusion consumes ``fw_e2_weight_scale`` when the detector builds the
same-target edges (R4Det multiplies the static config e2_weight by the
scale), so early training carries no E2 interference gradient in the
high-lr phase and the E2 learning happens at mid/low lr (docs/
fw_v2_design_20261210.md section 3 component A; schedule precedent =
CRT-Fusion two-phase training).

E1 (t-1 -> t) is never scaled -- it is the fwv1 edge kept verbatim.

Uses runner.epoch directly (not internal counters), so resume-from-
checkpoint is correct by construction (same convention as
KLScaleSchedulerHook).
"""

from mmcv.runner.hooks import HOOKS, Hook
from mmdet3d.core.hook.utils import is_parallel


@HOOKS.register_module()
class FWE2CurriculumHook(Hook):
    """Ramp the fw E2 edge weight in over [start_epoch, end_epoch].

    Args:
        start_epoch (int): e0 -- first epoch with a nonzero E2 weight.
        end_epoch (int): e1 -- epoch at which E2 reaches full weight.
        max_scale (float): w_max -- multiplier applied to the static
            config e2_weight at full ramp (1.0 = config value).
    """

    def __init__(self, start_epoch=4, end_epoch=10, max_scale=1.0):
        super().__init__()
        if end_epoch <= start_epoch:
            raise ValueError(
                f'fw curriculum requires end_epoch > start_epoch, got '
                f'{end_epoch} <= {start_epoch}')
        if max_scale < 0:
            raise ValueError(f'fw curriculum max_scale must be >= 0, got '
                             f'{max_scale}')
        self.start_epoch = start_epoch
        self.end_epoch = end_epoch
        self.max_scale = max_scale

    def before_train_epoch(self, runner):
        scale = self.compute_scale(runner.epoch)
        if is_parallel(runner.model):
            model = runner.model.module
        else:
            model = runner.model
        if hasattr(model, 'temporal_fusion') and \
                model.temporal_fusion is not None:
            model.temporal_fusion.fw_e2_weight_scale = scale
            runner.log_buffer.output.setdefault('fw_e2_scale', scale) \
                if hasattr(runner, 'log_buffer') else None

    def compute_scale(self, epoch):
        """Public for testing / logging."""
        if epoch < self.start_epoch:
            return 0.0
        if epoch >= self.end_epoch:
            return self.max_scale
        progress = (epoch - self.start_epoch) / (
            self.end_epoch - self.start_epoch)
        return self.max_scale * progress
