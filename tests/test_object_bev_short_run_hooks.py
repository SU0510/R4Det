"""CPU contracts for the audited ObjectBEV short-run hooks."""

import importlib.util
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    'object_bev_short_run_hooks',
    ROOT / 'me_rssm/object_bev/short_run_hooks.py')
HOOKS = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(HOOKS)


class _Logger:
    def __init__(self):
        self.messages = []

    def info(self, message, *args):
        self.messages.append(message % args)


class _Runner:
    def __init__(self, epoch=0, max_epochs=18):
        self.epoch = epoch
        self._max_epochs = max_epochs
        self.logger = _Logger()


def test_kl_weight_schedule_is_constant_at_design_value():
    hook = HOOKS.ObjectBEVKLWeightHook(0, 1, 0.001, 0.001)
    assert hook.compute_kl_weight(0) == 0.001
    assert hook.compute_kl_weight(12) == 0.001


def test_stop_hook_changes_runner_horizon_only_at_target_epoch():
    hook = HOOKS.StopAfterEpochHook(stop_epoch=12)
    runner = _Runner(epoch=0, max_epochs=18)
    hook.before_run(runner)
    runner.epoch = 10
    hook.after_train_epoch(runner)
    assert runner._max_epochs == 18
    runner.epoch = 11
    hook.after_train_epoch(runner)
    assert runner._max_epochs == 12


def test_stop_hook_is_disengaged_when_resuming_from_ep12():
    hook = HOOKS.StopAfterEpochHook(stop_epoch=12)
    runner = _Runner(epoch=12, max_epochs=18)
    hook.before_run(runner)
    hook.after_train_epoch(runner)
    assert runner._max_epochs == 18
