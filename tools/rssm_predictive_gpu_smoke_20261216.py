#!/usr/bin/env python
"""GPU Phase-1 smoke for the option-b predictive RSSM pretrain.

Runs REAL train steps (folded-window forward_train, bptt2 + fw off) and checks
the gates that CPU cannot (deformable-align forward + rollout gradient):
  G1 loss_rssm_forecast present, finite, ALIVE (>0.01 vs dead recon 0.00138)
  G2 forecast-only backward puts gradient on the TRANSITION through the
     in-graph state chain (isolates the dynamics-training claim; the forecast
     reads h_{t-1} directly so the prior is KL-trained, not forecast-trained)
  G3 future_write loss ABSENT (fw off) and box-head losses ABSENT (box off)
  G4 forecast loss is learnable (decreases over iters, not stuck/dead)
  G5 occupancy target sparse-but-nonzero (radar sanity)
  G6 VRAM peak with 3 frames in-graph and no fw checkpoint

Run: CUDA_VISIBLE_DEVICES=GPU-31dee648-... python \
        tools/rssm_predictive_gpu_smoke_20261216.py [n_iters]
"""
import json
import os
import sys
import tempfile
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.environ.setdefault('OMP_NUM_THREADS', '4')

import torch  # noqa: E402
import training_old_version  # noqa: E402
training_old_version.use_old_version()
torch.set_num_threads(4)

from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel, collate  # noqa: E402
from mmcv.runner import build_optimizer, load_checkpoint  # noqa: E402
from mmdet3d.datasets import build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402
from torch.utils.data import DataLoader  # noqa: E402

CFG = ('configs/r4det/'
       'TJ4D-R4Det_rssmpretrain_stageA_predictive_2e.py')


def main():
    n_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 6
    cfg = Config.fromfile(CFG)
    cfg.model.update(meta_info=dict(
        figures_path=tempfile.mkdtemp(prefix='pred_gpu_smoke_'),
        project_name='tj4d_pred_gpu_smoke'))
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    ckpt = cfg.get('load_from')
    load_checkpoint(model, ckpt, map_location='cpu', strict=False, logger=None)
    opt = build_optimizer(model, cfg.optimizer)
    model = MMDataParallel(model.cuda().train(), device_ids=[0])
    inner = model.module

    ds = build_dataset(cfg.data.train)
    spg = cfg.data.samples_per_gpu
    dl = DataLoader(ds, batch_size=spg, shuffle=False, num_workers=2,
                    collate_fn=lambda x: collate(x, samples_per_gpu=spg))
    it = iter(dl)

    res = {'n_iters': n_iters, 'samples_per_gpu': spg}
    fc_losses = []
    occ_fracs = []
    n_present = 0
    n_absent_invalid_hist = 0
    g2_done = False

    def tf_grad(prefixes):
        tot = 0.0
        for n, p in inner.temporal_fusion.named_parameters():
            if p.grad is None:
                continue
            if any(n.startswith(pre) for pre in prefixes):
                tot += float(p.grad.abs().sum())
        return tot

    scan = 0
    while n_present < n_iters and scan < n_iters * 6:
        scan += 1
        batch = next(it)
        t0 = time.time()
        losses = model(return_loss=True, **batch)
        fc = losses.get('loss_rssm_forecast')
        if fc is None:
            # sequence-start frame: no valid history -> h_state fresh -> the
            # forecast is legitimately skipped. Not a failure; keep scanning.
            # Free this batch's graph with a THROWAWAY backward (no opt.step):
            # the fusion caches per-sample KL tensors as model attributes
            # (_last_latent_loss_per_sample / _last_kl_per_sample), so `del
            # losses` alone leaves the backbone graph alive and the next batch
            # stacks on top -> false OOM. The real trainer backwards every iter
            # and never accumulates graphs; mirror that here.
            n_absent_invalid_hist += 1
            # Throwaway backward (no opt.step) frees this batch's graph: the
            # fusion caches per-sample KL as model attributes, so `del losses`
            # alone leaves the backbone graph alive -> the next batch stacks on
            # top -> false OOM. Sum with `'loss' in k` (SUBSTRING) to match the
            # trainer's _parse_losses_fused (base.py:167): depth_loss_*,
            # bev_mask_*_loss_*, range_loss_* carry gradient but do NOT start
            # with 'loss' -- a startswith filter misses them and leaks the graph.
            _skip_loss = sum(v for k, v in losses.items()
                             if isinstance(v, torch.Tensor) and v.numel() == 1
                             and 'loss' in k)
            if isinstance(_skip_loss, torch.Tensor) and _skip_loss.requires_grad:
                _skip_loss.backward()
            opt.zero_grad()
            del losses, _skip_loss
            torch.cuda.empty_cache()
            continue
        n_present += 1
        i = n_present - 1
        fcv = float(fc)
        fc_losses.append(fcv)
        res['forecast_finite'] = bool(torch.isfinite(fc))

        # occupancy target sparsity (G5): rebuild from the batch points
        try:
            pts = batch['points'].data[0] if hasattr(batch['points'], 'data') \
                else batch['points']
            cur = pts[-1] if isinstance(pts, (list, tuple)) else pts
            occ = inner._build_bev_occupancy(
                cur, (len(cur), 1, inner.bev_h_, inner.bev_w_),
                next(inner.parameters()).device)
            occ_fracs.append(float(occ.mean()))
        except Exception as e:  # noqa: BLE001
            res['occ_probe_error'] = repr(e)[:120]

        # G2: forecast-ONLY backward isolates forecast->transition rollout
        if not g2_done:
            opt.zero_grad()
            fc.backward(retain_graph=True)
            res['transition_grad_from_forecast'] = tf_grad(('transition',))
            res['occ_head_grad_from_forecast'] = tf_grad(('occ_pred_head',))
            res['prior_grad_from_forecast'] = tf_grad(
                ('prior_mu', 'prior_logstd'))
            opt.zero_grad()
            g2_done = True

        loss = sum(v for k, v in losses.items()
                   if isinstance(v, torch.Tensor) and v.numel() == 1
                   and 'loss' in k)
        opt.zero_grad()
        loss.backward()
        res['transition_grad_full_iter%d' % i] = tf_grad(('transition',))
        opt.step()
        torch.cuda.synchronize()
        res['peak_gib_iter%d' % i] = \
            torch.cuda.max_memory_allocated() / 2 ** 30

        # G3: fw / box absent
        res['fw_absent'] = 'loss_rssm_future_write' not in losses
        # The --det gate is use_box3d_supervision (3D pts head). Its direction
        # loss `loss_dir` is unique to the 3D head. The 2D img ROI head also
        # emits loss_cls/loss_bbox/loss_mask (dense geometric aux, kept in Stage
        # A exactly like the official pretrain), so loss_dir is the correct
        # probe for "3D box off" -- loss_cls/loss_bbox alone would false-flag.
        res['box_absent'] = 'loss_dir' not in losses
        res['loss_keys_iter%d' % i] = sorted(
            k for k in losses
            if isinstance(losses[k], torch.Tensor) and losses[k].numel() == 1)
        print(f'iter {i} (scan {scan}): total={float(loss):.4f} '
              f'forecast={fcv:.4f} ({time.time()-t0:.1f}s) '
              f'peak={res["peak_gib_iter%d"%i]:.2f}G '
              f'fw_absent={res["fw_absent"]} box_absent={res["box_absent"]}',
              flush=True)

    res['n_forecast_present'] = n_present
    res['n_absent_invalid_hist'] = n_absent_invalid_hist
    res['forecast_losses'] = fc_losses
    res['occ_frac_mean'] = (sum(occ_fracs) / len(occ_fracs)) if occ_fracs else None
    res['G1_forecast_alive'] = bool(
        fc_losses and all(v > 0.01 for v in fc_losses)
        and all(v == v for v in fc_losses))
    res['G2_forecast_trains_transition'] = bool(
        res.get('transition_grad_from_forecast', 0) > 0)
    res['G3_fw_box_absent'] = bool(
        res.get('fw_absent') and res.get('box_absent'))
    res['G4_forecast_learnable'] = bool(
        len(fc_losses) >= 3 and fc_losses[-1] < fc_losses[0])
    res['G5_occ_sparse_nonzero'] = bool(
        res['occ_frac_mean'] is not None
        and 0.0 < res['occ_frac_mean'] < 0.2)
    res['G6_peak_gib'] = res.get('peak_gib_iter%d' % (n_iters - 1))
    res['ALL_PASS'] = all([
        res['G1_forecast_alive'], res['G2_forecast_trains_transition'],
        res['G3_fw_box_absent'], res['G4_forecast_learnable'],
        res['G5_occ_sparse_nonzero']])

    print(json.dumps({k: v for k, v in res.items()
                      if k.startswith(('G', 'ALL', 'forecast_losses',
                                       'occ_frac', 'transition_grad_from',
                                       'occ_head_grad', 'prior_grad_from',
                                       'fw_absent', 'box_absent'))},
                     indent=2, sort_keys=True))
    out = os.path.join(ROOT, 'docs', 'evidence',
                       'rssm_predictive_phase1_20261216')
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, 'gpu_smoke.json'), 'w') as f:
        json.dump(res, f, indent=2, sort_keys=True, default=str)
    print('ALL_PASS =', res['ALL_PASS'])
    return 0 if res['ALL_PASS'] else 1


if __name__ == '__main__':
    sys.exit(main())