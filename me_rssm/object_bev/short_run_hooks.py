"""Minimal hooks for the audited ObjectBEV 18-epoch / ep12-stop run."""

from mmcv.runner.hooks import HOOKS, Hook
from mmdet3d.core.hook.utils import is_parallel


def _unwrap_model(runner):
    return runner.model.module if is_parallel(runner.model) else runner.model


@HOOKS.register_module()
class ObjectBEVKLWeightHook(Hook):
    """Set the object-bank KL weight from an explicit epoch schedule."""

    def __init__(self, start_epoch=0, end_epoch=8,
                 start_value=0.0, end_value=0.001):
        self.start_epoch = int(start_epoch)
        self.end_epoch = int(end_epoch)
        self.start_value = float(start_value)
        self.end_value = float(end_value)
        if self.start_epoch < 0 or self.end_epoch <= self.start_epoch:
            raise ValueError('KL warm-up must satisfy 0 <= start < end')
        if self.start_value < 0 or self.end_value < 0:
            raise ValueError('KL weights must be non-negative')

    def compute_kl_weight(self, epoch):
        if epoch < self.start_epoch:
            return self.start_value
        if epoch >= self.end_epoch:
            return self.end_value
        progress = ((epoch - self.start_epoch) /
                    (self.end_epoch - self.start_epoch))
        return (self.start_value +
                progress * (self.end_value - self.start_value))

    def before_train_epoch(self, runner):
        model = _unwrap_model(runner)
        bank = getattr(model, 'object_bev_bank', None)
        if bank is None:
            raise RuntimeError('ObjectBEVKLWeightHook requires object_bev_bank')
        bank.kl_weight = self.compute_kl_weight(runner.epoch)
        runner.logger.info(
            'ObjectBEV KL weight at epoch %d: %.8f',
            runner.epoch + 1, bank.kl_weight)


@HOOKS.register_module()
class StopAfterEpochHook(Hook):
    """Finish after a target epoch while keeping the full LR schedule horizon.

    The hook runs at HIGH priority, after validation, checkpointing and logging.
    A resumed run starting at/after ``stop_epoch`` stays disengaged so the same
    checkpoint can be resumed to epoch 16/18 without editing training state.
    """

    def __init__(self, stop_epoch):
        self.stop_epoch = int(stop_epoch)
        if self.stop_epoch <= 0:
            raise ValueError('stop_epoch must be positive')
        self._active = False

    def before_run(self, runner):
        self._active = runner.epoch < self.stop_epoch
        if not self._active:
            runner.logger.info(
                'StopAfterEpochHook disengaged at resumed epoch %d; '
                'runner max_epochs remains %d',
                runner.epoch + 1, runner._max_epochs)

    def after_train_epoch(self, runner):
        if not self._active:
            return
        if runner.epoch + 1 >= self.stop_epoch:
            runner._max_epochs = min(
                runner._max_epochs, runner.epoch + 1)
            self._active = False
            runner.logger.info(
                'StopAfterEpochHook completed epoch %d; runner will stop '
                'while retaining the %d-epoch schedule horizon',
                runner.epoch + 1, runner._max_epochs)


__all__ = ['ObjectBEVKLWeightHook', 'StopAfterEpochHook']
