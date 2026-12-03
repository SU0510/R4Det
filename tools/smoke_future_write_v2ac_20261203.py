#!/usr/bin/env python3
"""Real-batch smoke for the v2a+c future-write arm (2 batches).

Gates (prereg docs/v2ac_prereg_20261203.md):
  1. real train pipeline delivers gt_occluded/gt_truncated aligned with
     gt_bboxes_3d (per frame, per sample);
  2. forward_train + the real _parse_losses_fused produce a finite
     loss_rssm_future_write and the v2a/v2c stats
     (stat_future_write_neg_filtered / stat_future_write_disp);
  3. backward reaches the new displacement branch
     (future_write_head.disp_out weight/bias grads present and finite).

Usage (GPU5 after the v2e probe frees it):
  cd <impl root> && OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=<uuid> \
  python tools/smoke_future_write_v2ac_20261203.py [--batches 2] [--cpu]
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import training_old_version  # noqa: E402
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

import numpy as np  # noqa: E402
import torch  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402

from mmdet3d.datasets import build_dataset, build_dataloader  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from mmcv.utils import import_modules_from_strings  # noqa: E402

CONFIG = ('configs/r4det/'
          'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_'
          'future_write_v2ac.py')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', default=CONFIG)
    p.add_argument('--batches', type=int, default=2)
    p.add_argument('--cpu', action='store_true')
    return p.parse_args()


def _unwrap(x):
    return x.data[0] if hasattr(x, 'data') else x


def main():
    args = parse_args()
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = Config.fromfile(args.config)
    import_modules_from_strings(**cfg.custom_imports)
    cfg.model.pretrained = None
    figures_path = os.path.join('/tmp', 'r4det_v2ac_smoke_figures')
    os.makedirs(figures_path, exist_ok=True)
    cfg.model['meta_info'] = {'figures_path': figures_path,
                              'project_name': 'TJ4D'}

    dataset = build_dataset(cfg.data.train)
    data_loader = build_dataloader(
        dataset, samples_per_gpu=cfg.data.samples_per_gpu,
        workers_per_gpu=0, dist=False, shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    if args.cpu:
        class _CpuWrap:
            def __init__(self, m):
                self.module = m

            def train_step(self, data, optimizer):
                return self.module.train_step(data, optimizer)
        wrapper = _CpuWrap(model)
    else:
        wrapper = MMDataParallel(model.cuda(), device_ids=[0])
    wrapper.train()
    module = wrapper.module

    head = module.temporal_fusion.future_write_head
    assert head.with_disp and head.disp_out is not None, (
        'v2ac config must create the displacement branch')
    assert module.temporal_fusion.future_write_neg_filter, (
        'v2ac config must enable neg_filter')

    it = iter(data_loader)
    max_scan = 60
    fw_checked = 0
    neg_seen = []
    gw_sample = None
    for step in range(max_scan):
        if fw_checked >= args.batches:
            break
        data = next(it)

        # gate 1: metadata alignment with the boxes (per sample, per frame)
        gt3d = _unwrap(data['gt_bboxes_3d'])
        gto = _unwrap(data['gt_occluded'])
        gtt = _unwrap(data['gt_truncated'])
        for sample_i in range(len(gt3d)):
            for frame_t in range(len(gt3d[sample_i])):
                n_boxes = len(gt3d[sample_i][frame_t])
                n_occ = int(np.asarray(gto[sample_i][frame_t]).size)
                n_tru = int(np.asarray(gtt[sample_i][frame_t]).size)
                assert n_boxes == n_occ == n_tru, (
                    f'flag misalignment: boxes={n_boxes} occ={n_occ} '
                    f'truc={n_tru} at sample {sample_i} frame {frame_t}')
        print(f'[smoke] batch {step}: gt flags aligned with boxes '
              f'(occ/trunc plumbing OK)', flush=True)

        # The write loss only exists when the batch's t-1 history is valid
        # (clip starts have none, same as v1 training batches). Scan until
        # we have the requested number of batches WITH a valid history.
        metas = _unwrap(data['img_metas'])
        hist_valid = any(m[1]['is_prev_frame_valid'] for m in metas)
        if not hist_valid:
            print(f'[smoke] batch {step}: t-1 invalid (clip boundary), '
                  f'skipping (no write loss expected)', flush=True)
            continue
        fw_checked += 1

        # Single train_step per batch: the bs2 LACA forward peak is ~22.8
        # GiB, so keeping two graphs alive OOMs. Parse -> backward -> del.
        outputs = wrapper.train_step(data, optimizer=None)
        log_vars = outputs['log_vars']
        assert outputs['loss_finite'], f'batch {step}: parsed loss not finite'
        assert 'loss_rssm_future_write' in log_vars, (
            'future-write loss missing from parsed log_vars')
        fw_loss = float(log_vars['loss_rssm_future_write'])
        neg_filtered = float(log_vars.get('stat_future_write_neg_filtered',
                                          float('nan')))
        disp_stat = float(log_vars.get('stat_future_write_disp', float('nan')))
        disp_count = float(log_vars.get('stat_future_write_disp_count',
                                        float('nan')))
        assert np.isfinite(fw_loss) and np.isfinite(neg_filtered) \
            and np.isfinite(disp_stat), 'non-finite v2a/v2c stats'
        neg_seen.append(neg_filtered)
        print(f'[smoke] batch {step}: loss={float(outputs["loss"]):.4f} '
              f'fw_combined={fw_loss:.5f} neg_filtered={neg_filtered:.0f} '
              f'disp={disp_stat:.5f} disp_count={disp_count:.0f} '
              f'finite=True', flush=True)

        # gate 3: backward reaches the new displacement branch (on the first
        # valid-history batch only; the graph is freed right after)
        if gw_sample is None:
            module.zero_grad(set_to_none=True)
            outputs['loss'].backward()
            gw_sample = head.disp_out.weight.grad
            gb_sample = head.disp_out.bias.grad
            assert gw_sample is not None and gb_sample is not None, (
                'displacement branch received no gradient')
            assert torch.isfinite(gw_sample).all() \
                and torch.isfinite(gb_sample).all(), (
                'non-finite displacement grads')
            print(f'[smoke] batch {step}: disp_out grad '
                  f'w_absmean={gw_sample.abs().mean():.3e} '
                  f'b_absmean={gb_sample.abs().mean():.3e} finite=True',
                  flush=True)
        del outputs
        torch.cuda.empty_cache()
        module.zero_grad(set_to_none=True)

    assert fw_checked >= 1, (
        'no valid-history batch found in the scan; cannot verify the '
        'write objective')
    print(f'[smoke] scanned valid-history batches: {fw_checked}; '
          f'neg_filtered seen: min={min(neg_seen):.0f} '
          f'max={max(neg_seen):.0f} '
          f'(per-batch occurrence is a training-time quantity; the filter '
          f'rule itself is proven by unit tests)', flush=True)
    print('[smoke] ALL GATES PASSED', flush=True)


if __name__ == '__main__':
    main()
