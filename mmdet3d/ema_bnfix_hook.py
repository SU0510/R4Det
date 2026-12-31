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
                 stratified_window=True,
                 **kwargs):
        super(EMABNFixHook, self).__init__(**kwargs)
        self.recal_batches = recal_batches
        self.recal_bs = recal_bs
        self.recal_workers = recal_workers
        # 2026-12-16 (S328 follow-up): stratify the fixed window by each
        # frame's majority class, quota proportional to per-class box share
        # -- reduces the measured window-to-window calibration jitter
        # (S328: fixed0/1/2 spread 0.71 ~ +-0.35).  Deterministic (seed 0);
        # achieved composition is logged.  KNOWN approximations (S328 note):
        # matches per-class box totals, not per-frame scene composition; and
        # the template change swaps the per-arm constant offset vs pre-v2
        # arms (irrelevant inside the +-0.35 band, noted in records).
        self.stratified_window = stratified_window
        self._recal_loader = None

    def before_run(self, runner):
        super(EMABNFixHook, self).before_run(runner)
        # NOTE: the recal loader is built lazily on first use -- at
        # before_run time the runner has no data_loader yet (mmcv attaches
        # it inside EpochBasedRunner.train(), which runs later).

    @staticmethod
    def _stratified_take(ds, n_frames, seed=0):
        """Fixed window stratified by each frame's majority class.

        Quota per stratum proportional to the class's share of total boxes
        (population match); 'empty' stratum (no boxes) takes the leftover
        quota.  Deterministic (numpy default_rng(seed)); returns sorted index
        list.  Falls back to None (caller uses plain permutation) when the
        dataset infos do not expose per-frame class names.
        """
        import collections

        import numpy as np
        infos = getattr(ds, 'data_infos', None)
        if not infos:
            return None
        dom_cls, box_totals = [], collections.Counter()
        for info in infos:
            names = info.get('annos', {}).get('name', None)
            if names is None:
                names = info.get('annos', {}).get('gt_names', None)
            if names is None or len(names) == 0:
                dom_cls.append('__empty__')
                continue
            cnt = collections.Counter(str(x) for x in names)
            box_totals.update(cnt)
            dom_cls.append(cnt.most_common(1)[0][0])
        if not box_totals:
            return None
        total_boxes = sum(box_totals.values())
        strata = {}
        for idx, c in enumerate(dom_cls):
            strata.setdefault(c, []).append(idx)
        g = np.random.default_rng(seed)
        take = []
        leftover = n_frames
        quotas = {}
        for c in sorted(box_totals):
            k = int(round(n_frames * box_totals[c] / total_boxes))
            k = min(k, len(strata[c]))
            quotas[c] = k
            leftover -= k
        if '__empty__' in strata:
            k = min(max(leftover, 0), len(strata['__empty__']))
            quotas['__empty__'] = k
            leftover -= k
        # distribute any rounding leftover over the largest strata
        for c in sorted(strata, key=lambda c: -len(strata[c])):
            if leftover <= 0:
                break
            k = min(len(strata[c]) - quotas.get(c, 0), leftover)
            quotas[c] = quotas.get(c, 0) + k
            leftover -= k
        for c, idxs in strata.items():
            k = quotas.get(c, 0)
            if k > 0:
                take.extend(g.choice(np.asarray(idxs), size=k,
                                     replace=False).tolist())
        comp = {c: round(quotas.get(c, 0) / n_frames, 3)
                for c in sorted(box_totals)}
        pop = {c: round(box_totals[c] / total_boxes, 3)
               for c in sorted(box_totals)}
        return sorted(take), comp, pop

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
            # val AP wobbles ~+-0.5 at frozen weights. Fix: a FIXED subset in
            # FIXED order makes recal a deterministic function of the weights
            # (same subset every epoch -> cross-epoch val curves comparable).
            # v2 (S328 follow-up): the fixed subset is class-stratified by
            # default (majority-class quota proportional to box share) to
            # shrink the measured +-0.35 window jitter; stratified_window=
            # False restores the v1 pure-random fixed window.
            import numpy as np
            from torch.utils.data import Subset
            n_frames = self.recal_batches * self.recal_bs
            take = None
            if getattr(self, 'stratified_window', True):
                res = self._stratified_take(ds, n_frames, seed=0)
                if res is not None:
                    take, comp, pop = res
                    runner.logger.info(
                        f'EMABNFixHook: stratified window composition '
                        f'(window/population)={comp}/{pop}')
            if take is None:
                g = np.random.default_rng(0)
                take = g.permutation(len(ds))[:n_frames].tolist()
            ds = Subset(ds, list(take))
            self._recal_loader = build_dataloader(
                ds, samples_per_gpu=self.recal_bs,
                workers_per_gpu=self.recal_workers, dist=False, shuffle=False)
            runner.logger.info(
                f'EMABNFixHook: DETERMINISTIC recal loader '
                f'({len(ds)} frames fixed subset/order, bs={self.recal_bs}, '
                f'stratified={getattr(self, "stratified_window", True)})')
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
