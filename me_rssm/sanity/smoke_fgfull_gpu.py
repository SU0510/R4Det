"""GPU smoke test for the fgfull config family: real train step + val forward.

Run:  CUDA_VISIBLE_DEVICES=4 python me_rssm/sanity/smoke_fgfull_gpu.py \
          [n_iters] [config path]

Exercises, with the real batch size (samples_per_gpu=2) and the configured
temporal window:
  S1. train forward + full loss assembly + backward + optimizer step
      (2D branch training, IGDR fusion, msk2d/FRPN losses, fg-biased
      relative depth loss, RSSM temporal)
  S2. val forward on real val batches (IGDR test path, RPN inference)
  S3. peak memory report -> decides whether 3-GPU training is safe
"""

import os
import sys
import tempfile
import time

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

import torch
from mmcv import Config
from mmcv.runner import load_checkpoint, build_optimizer
from mmcv.parallel import MMDataParallel, collate

from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataset
from torch.utils.data import DataLoader

CFG = os.path.join(_REPO, 'configs/r4det/'
                   'TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head.py')
CKPT = os.path.join(_REPO, 'checkpoints/pretrained_tj4d.pth')


def main():
    n_iters = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    cfg_path = os.path.abspath(sys.argv[2]) if len(sys.argv) > 2 else CFG
    print(f'SMOKE CONFIG: {cfg_path}')
    cfg = Config.fromfile(cfg_path)
    cfg.model.update(meta_info=dict(
        figures_path=tempfile.mkdtemp(prefix='fgfull_smoke_fig_'),
        project_name='tj4d_fgfull_smoke'))

    model = build_model(cfg.model)
    ckpt_path = os.environ.get('SMOKE_CHECKPOINT') or cfg.get('load_from') or CKPT
    print(f'SMOKE CHECKPOINT: {ckpt_path}')
    expect_igdr = bool(
        cfg.model.get('use_igdr', True)
        and cfg.model.get('img_rpn_head') is not None
        and cfg.model.get('img_roi_head') is not None)
    has_igdr = getattr(model, 'igdr_fusion', None) is not None
    has_roi_mask = bool(
        model.img_roi_head is not None and model.img_roi_head.with_mask)
    print(f'SMOKE 2D roi_mask={has_roi_mask} igdr={has_igdr} '
          f'(expect_igdr={expect_igdr})')
    assert has_igdr == expect_igdr
    temporal_cfg = cfg.model.temporal_fusion
    temporal_detail = f"type={temporal_cfg.type}"
    if 'hidden_dim' in temporal_cfg:
        temporal_detail += f" hidden_dim={temporal_cfg.hidden_dim}"
    print(f'SMOKE seq_len={cfg.model.seq_len} {temporal_detail}')
    load_checkpoint(model, ckpt_path, map_location='cpu', strict=False, logger=None)
    optimizer = build_optimizer(model, cfg.optimizer)
    model = MMDataParallel(model.cuda().train(), device_ids=[0])

    ds = build_dataset(cfg.data.train)
    dl = DataLoader(ds, batch_size=cfg.data.samples_per_gpu, shuffle=False,
                    num_workers=2, collate_fn=lambda x: collate(x, samples_per_gpu=2))
    it = iter(dl)

    # ---- S1: real train steps -------------------------------------------
    ok = True
    future_write_enabled = bool(
        temporal_cfg.get('future_write_all_history_edges', False))
    fw_nonzero_iters = 0
    fw_both_edge_iters = 0
    fw_grad_finite = True
    for i in range(n_iters):
        batch = next(it)
        t0 = time.time()
        losses = model(return_loss=True, **batch)
        loss = sum(v for k, v in losses.items()
                   if isinstance(v, torch.Tensor) and v.numel() == 1
                   and k.startswith('loss'))
        optimizer.zero_grad()
        loss.backward()
        if future_write_enabled:
            inner = model.module if hasattr(model, 'module') else model
            for param in inner.parameters():
                if param.grad is not None and not torch.isfinite(
                        param.grad).all():
                    fw_grad_finite = False
                    print('    !! non-finite future-write graph gradient')
                    break
        optimizer.step()
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f'S1 iter {i}: total_loss={float(loss):.3f}  '
              f'({time.time()-t0:.1f}s)  peak={peak:.2f} GiB')
        for k in sorted(losses):
            v = losses[k]
            if isinstance(v, torch.Tensor) and v.numel() == 1:
                print(f'    {k}: {float(v):.4f}')
        if future_write_enabled:
            fw_loss = losses.get('loss_rssm_future_write')
            fw_edges = losses.get('stat_future_write_valid_edges')
            if fw_loss is not None and float(fw_loss) > 0.0:
                fw_nonzero_iters += 1
            if fw_edges is not None and float(fw_edges) >= 2.0:
                fw_both_edge_iters += 1
        if float(loss) != float(loss):  # nan guard
            print('    !! NaN loss detected')
            ok = False
            break

    if future_write_enabled:
        # Hard supervision gate: the former persistence label left most
        # iterations with loss exactly 0 and never covered both edges.  The
        # relative-motion objective must keep a majority of real batches
        # supervised and must exercise old+recent together at least once.
        min_nonzero = (n_iters + 1) // 2
        print(f'S1b future-write gate: nonzero {fw_nonzero_iters}/{n_iters}, '
              f'both-edges {fw_both_edge_iters}/{n_iters}, '
              f'grad_finite={fw_grad_finite}')
        if fw_nonzero_iters < min_nonzero:
            print('    !! future-write loss zero on too many iterations')
            ok = False
        if fw_both_edge_iters < 1:
            print('    !! future-write never supervised old+recent together')
            ok = False
        if not fw_grad_finite:
            ok = False

    # ---- S2: val forward (IGDR test path) -------------------------------
    model.eval()
    # ``samples_per_gpu`` is a dataloader-only key in the real train entry
    # point; remove it before constructing the dataset directly here.
    val_cfg = cfg.data.val.copy()
    val_cfg.pop('samples_per_gpu', None)
    val_ds = build_dataset(val_cfg)
    val_dl = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=2,
                        collate_fn=lambda x: collate(x, samples_per_gpu=1))
    n_done = 0
    for batch in val_dl:
        if n_done >= 2:
            break
        with torch.no_grad():
            results = model(return_loss=False, rescale=True, **batch)
        n = [len(r['pts_bbox']['boxes_3d']) for r in results]
        print(f'S2 val sample {n_done}: detected boxes per sample: {n}')
        n_done += 1
    ok &= n_done == 2

    peak = torch.cuda.max_memory_allocated() / 2**30
    print(f'S3 PEAK MEMORY: {peak:.2f} GiB '
          f'(3-GPU DDP adds ~0.3-0.5 GiB buckets on top)')
    print('==== SMOKE:', 'ALL OK' if ok else 'FAILURES PRESENT', '====')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
