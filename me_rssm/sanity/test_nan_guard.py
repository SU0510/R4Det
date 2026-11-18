"""Unit tests for NaNGuardCumulativeOptimizerHook (CPU only, 2026-11-18).

Verifies:
  1. Finite-loss iters are BIT-IDENTICAL to the base
     GradientCumulativeOptimizerHook (same backward, same step schedule).
  2. Non-finite loss -> backward+step skipped, params untouched, structured
     log emitted, no exception.
  3. Non-finite grads at a step boundary -> step skipped, grads dropped,
     params untouched, log emitted.

Run from the repo root:
    python me_rssm/sanity/test_nan_guard.py
Prints PASS when all checks succeed.
"""

import sys
from pathlib import Path

# make sure we import THIS repo's me_rssm (the conda env has a develop
# install pointing at the main workspace repo, which has no nan_guard)
REPO_ROOT = str(Path(__file__).resolve().parents[2])
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

import torch
from mmcv.runner import GradientCumulativeOptimizerHook

from me_rssm.nan_guard import NaNGuardCumulativeOptimizerHook

CUMULATIVE_ITERS = 6


class MockLogBuffer:

    def __init__(self):
        self.fields = {}

    def update(self, vars, count):
        self.fields.update(vars)


class MockLogger:
    """Captures warnings so tests can assert the structured record."""

    def __init__(self):
        self.warnings = []

    def warning(self, msg, *args):
        self.warnings.append(msg % args if args else msg)

    def info(self, *args, **kwargs):
        pass


class MockRunner:

    def __init__(self, model, max_iters=12):
        self.model = model
        self.optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
        self.outputs = {}
        self.iter = 0
        self.max_iters = max_iters
        self._max_iters = max_iters
        self.epoch = 1
        self.logger = MockLogger()
        self.log_buffer = MockLogBuffer()


def make_model(seed):
    torch.manual_seed(seed)
    return torch.nn.Linear(4, 3)


def run_iters(runner, hook, data, losses=None):
    """Call hook.after_train_iter for len(data) iters (runner.iter advances)."""
    for i, batch in enumerate(data):
        runner.outputs = {'num_samples': 2}
        loss = losses[i] if losses is not None else \
            runner.model(batch).pow(2).sum()
        runner.outputs['loss'] = loss
        hook.after_train_iter(runner)
        runner.iter += 1


def test_finite_path_bit_identical():
    """Guard hook must reproduce the base hook exactly on finite iters."""
    data = [torch.randn(2, 4) for _ in range(CUMULATIVE_ITERS)]
    torch.manual_seed(123)
    data = [torch.randn(2, 4) for _ in range(CUMULATIVE_ITERS)]

    model_base = make_model(7)
    model_guard = make_model(7)  # identical init
    runner_base = MockRunner(model_base)
    runner_guard = MockRunner(model_guard)

    run_iters(runner_base, GradientCumulativeOptimizerHook(
        cumulative_iters=CUMULATIVE_ITERS), data)
    run_iters(runner_guard, NaNGuardCumulativeOptimizerHook(
        cumulative_iters=CUMULATIVE_ITERS), data)

    for (name_b, p_b), (name_g, p_g) in zip(model_base.named_parameters(),
                                            model_guard.named_parameters()):
        assert name_b == name_g
        assert torch.equal(p_b, p_g), f'param {name_b} diverged from base'
    # a step actually happened within the window
    assert not torch.equal(model_guard.weight,
                           make_model(7).weight), 'no step was taken'


def test_nonfinite_loss_skips_and_logs():
    """loss=nan -> skip backward+step, params unchanged, log, no exception."""
    model = make_model(11)
    runner = MockRunner(model)
    hook = NaNGuardCumulativeOptimizerHook(cumulative_iters=CUMULATIVE_ITERS)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    # a NaN iter mid-window, then a finite window close: neither may move
    # params on the NaN iter
    batch = torch.randn(2, 4)
    finite_loss = model(batch).pow(2).sum()
    runner.outputs = {'loss': torch.tensor(float('nan')),
                      'loss_cls': torch.tensor(float('inf')),
                      'loss_bbox': torch.tensor(float('nan')),
                      'num_samples': 2}
    hook.after_train_iter(runner)  # iter 0: NaN loss (not a step boundary)
    runner.iter += 1

    after = {n: p.detach().clone() for n, p in model.named_parameters()}
    for n in before:
        assert torch.equal(before[n], after[n]), \
            f'param {n} changed on a NaN-loss iter'

    assert hook.num_nonfinite_loss_skips == 1
    assert len(runner.logger.warnings) == 1
    rec = runner.logger.warnings[0]
    assert 'NaNGuard' in rec and 'loss' in rec
    assert 'loss_cls' in rec and 'loss_bbox' in rec, \
        f'per-item breakdown missing: {rec}'
    assert 'epoch=1' in rec and 'iter=0' in rec

    # NaN loss exactly on a step boundary: stale accumulated grads dropped
    run_iters(runner, hook, [batch] * (CUMULATIVE_ITERS - 1),
              losses=[torch.tensor(float('nan'))] * (CUMULATIVE_ITERS - 1))
    assert hook.num_nonfinite_loss_skips == CUMULATIVE_ITERS
    for n in before:
        assert torch.equal(before[n], model.state_dict()[n]), \
            f'param {n} changed by NaN-loss window'
    # grads were dropped at the boundary (no accumulation left behind)
    for p in model.parameters():
        if p.grad is not None:
            assert torch.all(p.grad == 0), 'stale grads survived NaN window'


def test_nonfinite_grad_skips_step():
    """Finite loss but poisoned grads at a step boundary -> step skipped."""
    model = make_model(13)
    runner = MockRunner(model)
    hook = NaNGuardCumulativeOptimizerHook(cumulative_iters=CUMULATIVE_ITERS)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}

    # drive to the last iter of the cumulative window
    for i in range(CUMULATIVE_ITERS - 1):
        batch = torch.randn(2, 4)
        runner.outputs = {'loss': model(batch).pow(2).sum(),
                          'num_samples': 2}
        hook.after_train_iter(runner)
        runner.iter += 1

    # poison grads, then a finite loss whose backward accumulates into them:
    # nan + finite = nan, so the hook must see non-finite grads pre-step
    with torch.no_grad():
        model.weight.grad = torch.full_like(model.weight, float('nan'))
    batch = torch.randn(2, 4)
    runner.outputs = {'loss': model(batch).pow(2).sum(),
                      'num_samples': 2}
    hook.after_train_iter(runner)  # step boundary
    runner.iter += 1

    for n in before:
        assert torch.equal(before[n], model.state_dict()[n]), \
            f'param {n} stepped despite non-finite grads'
    assert hook.num_nonfinite_grad_skips == 1
    assert len(runner.logger.warnings) == 1
    rec = runner.logger.warnings[0]
    assert 'NaNGuard' in rec and 'grad' in rec
    for p in model.parameters():
        assert p.grad is None or torch.all(p.grad == 0), \
            'poisoned grads were not dropped'


def main():
    test_finite_path_bit_identical()
    print('PASS 1/3: finite-loss path bit-identical to base hook')
    test_nonfinite_loss_skips_and_logs()
    print('PASS 2/3: non-finite loss skipped + logged, params untouched')
    test_nonfinite_grad_skips_step()
    print('PASS 3/3: non-finite grads -> step skipped, grads dropped')
    print('PASS')


if __name__ == '__main__':
    sys.exit(main())
