"""CPU equivalence test: fused single-sync loss parse vs upstream mmdet.

Covers the contract documented in
``mmdet3d/models/detectors/base.py::_parse_losses_fused`` and the batched
grad scan in ``me_rssm/nan_guard.py::_nonfinite_grad_names``:

T1 clean losses         -> log_vars floats bit-equal, loss tensor equal
T2 NaN in a diagnostic  -> log_vars equal; finite flag NOT flipped
                           (flag tracks the TOTAL loss only, same as the
                           guard's old `_is_finite_scalar(outputs['loss'])`)
T3 NaN/Inf in a loss    -> flag False (guard would skip, same as before)
T4 list-valued loss     -> same mean-sum result
T5 grad scan            -> batched decision + names identical to the
                           per-parameter reference loop

Run:  cd /data/lurui/source/r4det_laca_sgcb_20261105 && \
      /home/lurui/envs/miniforge3/envs/r4det/bin/python \
      me_rssm/test_sync_fused_parse.py
"""

import sys
from collections import OrderedDict
from math import isnan as math_isnan

import torch

sys.path.insert(0, '.')

from mmdet3d.models.detectors.base import Base3DDetector  # noqa: E402
from me_rssm.nan_guard import NaNGuardCumulativeOptimizerHook  # noqa: E402


def upstream_parse(losses):
    """Verbatim math of mmdet BaseDetector._parse_losses (non-dist path)."""
    log_vars = OrderedDict()
    for loss_name, loss_value in losses.items():
        if isinstance(loss_value, torch.Tensor):
            log_vars[loss_name] = loss_value.mean()
        elif isinstance(loss_value, list):
            log_vars[loss_name] = sum(_l.mean() for _l in loss_value)
        else:
            raise TypeError(f'{loss_name} is not a tensor or list of tensors')
    loss = sum(_v for _k, _v in log_vars.items() if 'loss' in _k)
    log_vars['loss'] = loss
    for k, v in log_vars.items():
        log_vars[k] = v.item()
    return loss, log_vars


class _Det(Base3DDetector):
    def forward_test(self, *a, **k):
        raise NotImplementedError

    def forward_train(self, *a, **k):
        raise NotImplementedError

    def simple_test(self, *a, **k):
        raise NotImplementedError

    def aug_test(self, *a, **k):
        raise NotImplementedError

    def extract_feat(self, *a, **k):
        raise NotImplementedError


def _losses(nan_stat=False, nan_loss=False, inf_loss=False, list_loss=False):
    d = OrderedDict()
    d['loss_cls'] = torch.tensor(0.25)
    d['loss_bbox'] = torch.tensor([0.5, 0.75])
    d['loss_rssm_kl'] = torch.tensor(0.6267)
    d['acc'] = torch.tensor(96.3789)
    d['stat_kl_raw_mean'] = torch.tensor(
        float('nan') if nan_stat else 0.1418)
    d['stat_posterior_std'] = torch.tensor(0.9153)
    if nan_loss:
        d['loss_sgcb_nll'] = torch.tensor(float('nan'))
    if inf_loss:
        d['loss_depth_relative'] = torch.tensor(float('inf'))
    if list_loss:
        d['loss_mask'] = [torch.tensor(0.19), torch.tensor(0.21)]
    return d


def main():
    det = _Det()
    failures = []

    # T1-T4: parse equivalence + flag semantics
    cases = [
        ('T1 clean', _losses(), True),
        ('T2 nan-stat', _losses(nan_stat=True), True),
        ('T3a nan-loss', _losses(nan_loss=True), False),
        ('T3b inf-loss', _losses(inf_loss=True), False),
        ('T4 list-loss', _losses(list_loss=True), True),
        ('T3+T4 mixed', _losses(nan_loss=True, list_loss=True), False),
    ]
    def _same(a, b):
        return (a == b) or (math_isnan(a) and math_isnan(b))

    def _t_equal(x, y):
        return bool(torch.equal(x, y) or
                    (torch.isnan(x).all() and torch.isnan(y).all()
                     and x.shape == y.shape))

    for tag, losses, expect_finite in cases:
        ref_loss, ref_vars = upstream_parse(losses)
        loss, log_vars, finite = det._parse_losses_fused(losses)
        if not _t_equal(ref_loss, loss):
            failures.append(f'{tag}: loss tensor differs')
        if set(ref_vars) != set(log_vars):
            failures.append(f'{tag}: keys differ')
        for k in ref_vars:
            if not _same(ref_vars[k], log_vars[k]):
                failures.append(f'{tag}: log_vars[{k}] {ref_vars[k]} != '
                                f'{log_vars[k]}')
        if finite != expect_finite:
            failures.append(f'{tag}: finite={finite} expected {expect_finite}')
        if any(not isinstance(v, float) for v in log_vars.values()):
            failures.append(f'{tag}: log_vars contains non-float')
        print(f'{tag}: log_vars floats equal, finite={finite}  OK')

    # T5: batched grad scan vs per-parameter reference
    hook = NaNGuardCumulativeOptimizerHook(cumulative_iters=6)

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.a = torch.nn.Parameter(torch.ones(4))
            self.b = torch.nn.Parameter(torch.ones(3))
            self.c = torch.nn.Parameter(torch.ones(2))

    model = Model()
    model.a.grad = torch.tensor([1.0, 2.0, float('nan'), 4.0])
    model.b.grad = torch.tensor([1.0, 2.0, 3.0])
    model.c.grad = None

    class Runner:
        pass

    runner = Runner()
    runner.model = model

    bad = hook._nonfinite_grad_names(runner, max_names=3)
    ref = []
    for name, p in model.named_parameters():
        if p.grad is None:
            continue
        if not torch.isfinite(p.grad).all():
            ref.append(name)
    if bad != ref:
        failures.append(f'T5: names {bad} != reference {ref}')
    print(f'T5 grad scan: bad={bad} reference={ref}  OK')

    # T5b: clean-grad case must return [] with the batched path
    model.a.grad = torch.ones(4)
    if hook._nonfinite_grad_names(runner) != []:
        failures.append('T5b: clean grads flagged')
    else:
        print('T5b clean grads: []  OK')

    if failures:
        print('\nFAILURES:')
        for f in failures:
            print(' -', f)
        sys.exit(1)
    print('\nALL PASS')


if __name__ == '__main__':
    main()
