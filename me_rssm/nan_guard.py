"""NaN guard for the cumulative optimizer hook (2026-11-18 incident).

The gpu1sgcb arm (SGCB-only, no LACA) hit full-loss NaN at ep1[4500] and in
every replay since: one non-finite forward/backward poisons 50/1153 parameter
groups globally (global pollution), so the run can never recover by itself.
v1 (LACA+SGCB) and the three-GPU arms are clean under the same seed, i.e.
this is a numerical fragility of SGCB without the LACA feature distribution,
whose location drifts with non-determinism.

This hook is infrastructure, NOT a method change: on a non-finite step it
drops the poisoned backward/step and keeps training alive; on every finite
step it is BIT-IDENTICAL to GradientCumulativeOptimizerHook (same loss
division, same backward, same grad-clip and step schedule). It is registered
in HOOKS but only activates when a config explicitly selects
``optimizer_config = dict(type='NaNGuardCumulativeOptimizerHook', ...)``.
Configs that do not name it are completely unaffected.

Disclosed deviation from a plain run: non-finite iters are skipped instead of
crashing/persisting; their count is logged so the phenomenon stays visible in
the training record.
"""

import math
import os

import torch
from mmcv.runner import HOOKS, GradientCumulativeOptimizerHook


@HOOKS.register_module()
class NaNGuardCumulativeOptimizerHook(GradientCumulativeOptimizerHook):
    """GradientCumulativeOptimizerHook + finite-loss/finite-grad guards.

    Semantics per training iter:

    1. If ``runner.outputs['loss']`` is non-finite (nan/inf): skip this
       iter's backward AND step entirely (the base hook is not called). The
       skip is logged with epoch/iter and the per-item breakdown of all
       non-finite ``loss_*`` keys in ``runner.outputs``. If the skip lands on
       a cumulative step boundary, the stale accumulated window is also
       dropped (``zero_grad``) so poisoned accumulation can never reach a
       later step.
    2. After a finite backward, immediately before the step: if any parameter
       gradient is non-finite, drop all gradients and skip the step (logged,
       same throttling).
    3. Otherwise: identical to the base class, bit for bit.

    Logging throttle: the first skip always prints a structured record; after
    that at most one record per 20 skips, each carrying the cumulative
    counters, so a nan-storm cannot flood the log while every episode stays
    accountable.
    """

    PRINT_EVERY = 20  # at most one structured record per 20 skips

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.num_nonfinite_loss_skips = 0
        self.num_nonfinite_grad_skips = 0
        self.empty_cache_every = int(os.environ.get(
            'RSSM_EMPTY_CACHE_EVERY', '0') or 0)

    # ------------------------------------------------------------------ #
    # diagnostics helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _is_finite_scalar(value):
        if torch.is_tensor(value):
            return bool(torch.isfinite(value.detach()).all())
        return math.isfinite(float(value))

    def _nonfinite_loss_items(self, outputs):
        """Return {key: value} for every non-finite ``loss*`` key."""
        bad = {}
        for key, value in outputs.items():
            if not key.startswith('loss'):
                continue
            if torch.is_tensor(value) and value.numel() > 1:
                continue
            try:
                finite = self._is_finite_scalar(value)
            except (TypeError, ValueError):
                continue
            if not finite:
                bad[key] = float(value) if not torch.is_tensor(value) else \
                    float(value.detach().reshape(-1)[0])
        return bad

    def _log_skip(self, runner, kind, detail):
        if kind == 'loss':
            count = self.num_nonfinite_loss_skips
        else:
            count = self.num_nonfinite_grad_skips
        # first occurrence always prints; afterwards at most 1 per PRINT_EVERY
        if count != 1 and (count - 1) % self.PRINT_EVERY != 0:
            return
        total = self.num_nonfinite_loss_skips + self.num_nonfinite_grad_skips
        runner.logger.warning(
            '[NaNGuard] skip #%d kind=%s epoch=%s iter=%d '
            '(cumulative: nonfinite_loss_skips=%d nonfinite_grad_skips=%d) %s',
            total, kind, getattr(runner, 'epoch', '?'), runner.iter,
            self.num_nonfinite_loss_skips, self.num_nonfinite_grad_skips,
            detail)

    def _nonfinite_grad_names(self, runner, max_names=3):
        """Names (up to max_names) of parameters with non-finite grads.

        Batched variant (2026-11-24): the clean case (all grads finite,
        every step) costs ONE GPU->CPU sync instead of one per parameter
        (hundreds per cumulative step boundary). Skip decision is
        bit-identical to the per-parameter loop; names are only resolved
        (per-param, rare path) when at least one grad is non-finite.
        """
        grads = [
            (name, param.grad)
            for name, param in runner.model.named_parameters()
            if param.grad is not None
        ]
        if not grads:
            return []
        flags = torch.stack(
            [torch.isfinite(g.detach()).all() for _, g in grads])
        if bool(flags.all()):  # the only sync in the common clean case
            return []
        bad_names = []
        for (name, _grad), flag in zip(grads, flags.tolist()):
            if not flag:
                bad_names.append(name)
                if len(bad_names) >= max_names:
                    break
        return bad_names

    # ------------------------------------------------------------------ #
    # hook body
    # ------------------------------------------------------------------ #
    def after_train_iter(self, runner):
        if not self.initialized:
            self._init(runner)

        raw_loss = runner.outputs['loss']
        # Prefer the precomputed flag from Base3DDetector._parse_losses_fused
        # (same number the check below would produce, minus one GPU->CPU
        # sync per iter). Fall back to the live check for outputs that do
        # not carry it (other source trees / detectors). Semantics strictly
        # unchanged: same quantity checked, same skip decisions.
        finite_flag = runner.outputs.get('loss_finite', None)
        if finite_flag is None:
            loss_finite = self._is_finite_scalar(raw_loss)
        else:
            loss_finite = bool(finite_flag)
        if not loss_finite:
            self.num_nonfinite_loss_skips += 1
            step_boundary = (self.every_n_iters(runner, self.cumulative_iters)
                             or self.is_last_iter(runner))
            self._log_skip(
                runner, 'loss',
                'nonfinite loss items: %s%s' % (
                    self._nonfinite_loss_items(runner.outputs),
                    '; dropped stale accumulated grads at step boundary'
                    if step_boundary else ''))
            if step_boundary:
                # drop the partially accumulated window: stepping poisoned
                # accumulation would defeat the guard's purpose
                runner.optimizer.zero_grad()
            return

        loss = raw_loss / self._get_loss_factor(runner)
        loss.backward()

        if (self.every_n_iters(runner, self.cumulative_iters)
                or self.is_last_iter(runner)):
            bad_grad_names = self._nonfinite_grad_names(runner)
            if bad_grad_names:
                self.num_nonfinite_grad_skips += 1
                self._log_skip(
                    runner, 'grad',
                    'nonfinite grads in (up to 3): %s' %
                    ', '.join(bad_grad_names))
                runner.optimizer.zero_grad()
                return

            if self.grad_clip is not None:
                grad_norm = self.clip_grads(runner.model.parameters())
                if grad_norm is not None:
                    # Add grad norm to the logger
                    runner.log_buffer.update(
                        {'grad_norm': float(grad_norm)},
                        runner.outputs['num_samples'])
            runner.optimizer.step()
            runner.optimizer.zero_grad()
        if (self.empty_cache_every > 0
                and (runner.iter + 1) % self.empty_cache_every == 0):
            torch.cuda.empty_cache()
