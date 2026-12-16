"""EMABNFixHook: EMAHook variant that recalibrates BN running stats to match
the EMA weights before every validation.

Why: mmcv 1.7.1 EMAHook averages/swaps *parameters only* (named_parameters),
so after the pre-eval swap the model is "EMA params + raw-model BN running
stats" -- a mismatch that measured -4.5 AP on this detector (EMA postmortem
2026-12-14: E1 41.6444 vs E3 46.198 with BN recalibrated by 300 batches of
forward_train on the train set).  This hook restores the E3-verified
semantics at every epoch end:

  after_train_epoch:  swap params (model = EMA weights)
                      -> run `recal_batches` forward_train batches (no_grad,
                         train mode) so BN running stats re-estimate under
                         the EMA weights
                      -> EvalHook (NORMAL priority, runs later) validates
                         EMA weights + EMA-matched BN stats

  before_train_epoch: swap back (model = raw weights).  BN buffers currently
                      match the EMA weights; the raw training forward passes
                      re-estimate them with momentum 0.1 (~200 iters), so the
                      contamination is transient and one-sided (stats only,
                      never gradients).

Checkpoints keep the stock format (top-level = EMA params, ema_* = raw
params), so resume works unchanged; the raw-side BN stats saved at top level
are the ones current at save time (EMA-matched), and the resumed epoch's
training re-normalizes them within its first few hundred iterations.
"""
import torch

from mmcv.parallel import is_module_wrapper
from mmcv.runner.hooks import HOOKS
from mmcv.runner.hooks.ema import EMAHook


@HOOKS.register_module()
class EMABNFixHook(EMAHook):

    def __init__(self,
                 recal_batches=300,
                 recal_bs=2,
                 recal_workers=4,
                 **kwargs):
        super(EMABNFixHook, self).__init__(**kwargs)
        self.recal_batches = recal_batches
        self.recal_bs = recal_bs
        self.recal_workers = recal_workers
        self._recal_loader = None

    def before_run(self, runner):
        super(EMABNFixHook, self).before_run(runner)
        # NOTE: the recal loader is built lazily on first use -- at
        # before_run time the runner has no data_loader yet (mmcv attaches
        # it inside EpochBasedRunner.train(), which runs later).

    def _ensure_recal_loader(self, runner):
        if self._recal_loader is not None:
            return
        ds = runner.data_loader.dataset
        if hasattr(ds, 'dataset'):      # RepeatDataset -> inner
            ds = ds.dataset
        assert len(ds) == 5706, f'unexpected recal dataset len {len(ds)}'
        from mmdet3d.datasets import build_dataloader
        if getattr(self, 'deterministic_recal', True):
            # 2026-12-16 (S322 template): a shuffled loader re-permutes every
            # epoch, so the recal'd BN stats are a per-epoch random draw ->
            # val AP wobbles ~+-0.5 at frozen weights. Fix: a FIXED random
            # subset in FIXED order makes recal a deterministic function of
            # the weights (same subset every epoch -> cross-epoch val curves
            # comparable).
            import numpy as np
            from torch.utils.data import Subset
            g = np.random.default_rng(0)
            take = g.permutation(len(ds))[:self.recal_batches * self.recal_bs]
            ds = Subset(ds, take.tolist())
            self._recal_loader = build_dataloader(
                ds, samples_per_gpu=self.recal_bs,
                workers_per_gpu=self.recal_workers, dist=False, shuffle=False)
            runner.logger.info(
                f'EMABNFixHook: DETERMINISTIC recal loader '
                f'({len(ds)} frames fixed subset/order, bs={self.recal_bs})')
        else:
            self._recal_loader = build_dataloader(
                ds, samples_per_gpu=self.recal_bs,
                workers_per_gpu=self.recal_workers, dist=False, shuffle=True)
        runner.logger.info(
            f'EMABNFixHook: recal loader built ({len(ds)} frames, '
            f'bs={self.recal_bs}, {self.recal_batches} batches/epoch)')

    def after_train_epoch(self, runner):
        # order is load-bearing: swap FIRST (model = EMA params), then
        # recalibrate BN under those weights, then EvalHook validates.
        self._swap_ema_parameters()
        self._ensure_recal_loader(runner)
        n = self._bn_recal(runner)
        runner.logger.info(
            f'EMABNFixHook: BN recalibrated with {n} forward_train batches '
            f'under EMA weights (epoch {runner.epoch + 1})')

    def _bn_recal(self, runner):
        # CRITICAL: the forward must go through the WRAPPER (runner.model) --
        # MMDataParallel.scatter is what converts DataContainers; calling the
        # unwrapped module with raw loader dicts raises
        # "'DataContainer' object is not iterable" in forward_train.
        wmodel = runner.model
        model = wmodel.module if is_module_wrapper(wmodel) else wmodel
        model.train()
        n = 0
        with torch.no_grad():
            for data in self._recal_loader:
                losses = wmodel(return_loss=True, **data)
                loss = sum(v for k, v in losses.items()
                           if 'loss' in k and torch.is_tensor(v))
                if not torch.isfinite(loss):
                    raise RuntimeError(
                        f'EMABNFixHook: non-finite recal loss at batch {n}')
                n += 1
                if n >= self.recal_batches:
                    break
        assert n == self.recal_batches, f'recal batches {n}'
        model.eval()
        return n
