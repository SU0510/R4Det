"""Lightweight import surface for the RSSM KL scheduler hook."""

from mmcv.runner.hooks import HOOKS, Hook


@HOOKS.register_module()
class KLScaleSchedulerHook(Hook):
    def __init__(self, start_epoch=0, end_epoch=3,
                 start_value=0.0, end_value=0.1):
        super().__init__()
        self.start_epoch = start_epoch
        self.end_epoch = end_epoch
        self.start_value = start_value
        self.end_value = end_value

    def compute_kl_scale(self, epoch):
        if epoch < self.start_epoch:
            return self.start_value
        if epoch >= self.end_epoch:
            return self.end_value
        progress = ((epoch - self.start_epoch) /
                    (self.end_epoch - self.start_epoch))
        return self.start_value + progress * (
            self.end_value - self.start_value)

    def before_train_epoch(self, runner):
        model = runner.model
        if hasattr(model, "module"):
            model = model.module
        if getattr(model, "temporal_fusion", None) is not None:
            model.temporal_fusion.kl_scale = self.compute_kl_scale(runner.epoch)
