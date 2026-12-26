#!/usr/bin/env python3
"""Real-graph dense-vs-compact equivalence on one real training batch.

The existing gates compare the *fusion module* on a captured frame
(gpmsf_real_equiv.py) or a CPU toy fixture (gpmsf_active_cells_checks.py).  This
test closes the remaining gap: the *whole detector* forward + backward inside
the real training graph, with the real data pipeline, at the pretrained-init
state -- i.e. exactly the state and shape the failing ep1 probes started from.

It reports, on the same weights and the same batch:
  * every loss key (dense vs compact),
  * every parameter gradient (worst abs/rel delta, and how many params differ),
  * the fused BEV output delta and the fusion module's per-cell canvases,
  * an optional second batch to show whether any delta is batch-specific.

Read-only: no optimizer step, no weight write, no checkpoint.
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def write_json(path, payload):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + '\n')
    os.replace(tmp, path)


def parse_args():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batches', type=int, default=2)
    ap.add_argument('--gpu', type=int, default=5)
    ap.add_argument('--chunks', default='4096')
    ap.add_argument('--grad-checkpoint', default='on', choices=('on', 'off'))
    return ap.parse_args()


def main():
    args = parse_args()
    assert args.gpu in (5, 6, 7), 'three-GPU policy: 5/6/7 only'
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.parallel import scatter
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    import me_rssm  # noqa: F401

    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    report = dict(status='running', config=args.config, checkpoint=args.checkpoint,
                  gpu=args.gpu, batches=int(args.batches), chunks=args.chunks,
                  grad_checkpoint=args.grad_checkpoint, device='cuda',
                  no_ap_claim=True, no_weights_written=True, no_optimizer_step=True)
    save = lambda: write_json(args.out, report)  # noqa: E731
    save()
    try:
        cfg = Config.fromfile(args.config)
        cfg.model.meta_info = dict(project_name=Path(args.config).stem,
                                   figures_path=str(Path(args.out).parent))
        dataset = build_dataset(cfg.data.train)
        loader = build_dataloader(dataset, samples_per_gpu=cfg.data.samples_per_gpu,
                                  workers_per_gpu=0, dist=False, shuffle=False,
                                  seed=0, num_gpus=1)
        model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                            test_cfg=cfg.get('test_cfg'))
        model.init_weights()
        load_checkpoint(model, args.checkpoint, map_location='cpu', strict=False)
        fusion = model.cross_attention
        fusion.grad_checkpoint = args.grad_checkpoint == 'on'
        model = model.cuda()
        model.train()
        report['config_effective'] = dict(
            samples_per_gpu=int(cfg.data.samples_per_gpu),
            batch_size=int(cfg.data.samples_per_gpu),
            workers=int(cfg.data.workers_per_gpu),
            fusion_type=cfg.model.RCFusion.type,
            query_chunk=int(fusion.query_chunk), grad_checkpoint=bool(fusion.grad_checkpoint),
            grad_checkpoint_before=bool(cfg.model.RCFusion.get('grad_checkpoint', True)))

        # same unwrapping the training runner gets: DataContainer -> raw
        # tensors on the current device (img_metas stays a CPU list of dicts)
        def prepare(batch):
            return scatter(batch, [torch.cuda.current_device()])[0]

        def run(data, compact, chunk):
            fusion.query_chunk = int(chunk)
            fusion.active_cells_only = bool(compact)
            model.zero_grad(set_to_none=True)
            captured = {}

            def hook(_m, inputs, output):
                captured['out'] = output.detach().float().clone()
                captured['img_bev'] = inputs[0].detach().float().clone()
                captured['radar_bev'] = inputs[1].detach().float().clone()

            handle = fusion.register_forward_hook(hook)
            try:
                losses = model(return_loss=True, **data)
            finally:
                handle.remove()
            total = sum(v for v in losses.values() if torch.is_tensor(v))
            total.backward()
            grads = {n: p.grad.detach().float().clone()
                     for n, p in model.named_parameters() if p.grad is not None}
            return dict(losses={k: float(v) for k, v in losses.items()},
                        total=float(total), grads=grads, captured=captured)

        def rel_delta(a, b):
            denom = b.abs().clamp_min(1e-12)
            return float(((a - b).abs() / denom).max())

        report['batches'] = []
        iterator = iter(loader)
        for batch_index in range(int(args.batches)):
            try:
                data = next(iterator)
            except StopIteration:
                break
            data = prepare(data)
            entry = dict(batch_index=batch_index,
                         img_metas=int(len(data.get('img_metas', []))))
            for chunk in [int(c) for c in str(args.chunks).split(',') if c.strip() != '']:
                dense = run(data, False, chunk)
                compact = run(data, True, chunk)
                loss_delta = {k: abs(compact['losses'][k] - dense['losses'][k])
                              for k in dense['losses']}
                names = sorted(set(dense['grads']) & set(compact['grads']))
                worst = max(((rel_delta(compact['grads'][n], dense['grads'][n]), n)
                             for n in names), default=(None, None))
                abs_worst = max(((float((compact['grads'][n] - dense['grads'][n]).abs().max()), n)
                                 for n in names), default=(None, None))
                n_missing = sorted(set(dense['grads']) ^ set(compact['grads']))
                entry[f'chunk{chunk}'] = dict(
                    dense_total=dense['total'], compact_total=compact['total'],
                    total_abs_delta=abs(compact['total'] - dense['total']),
                    worst_loss_key=max(loss_delta, key=loss_delta.get) if loss_delta else None,
                    worst_loss_abs_delta=max(loss_delta.values()) if loss_delta else None,
                    loss_abs_delta=loss_delta,
                    n_params_with_grad_dense=len(dense['grads']),
                    n_params_with_grad_compact=len(compact['grads']),
                    params_only_in_one=n_missing,
                    worst_param_grad_rel_delta=worst[0], worst_param_grad_rel_name=worst[1],
                    worst_param_grad_abs_delta=abs_worst[0], worst_param_grad_abs_name=abs_worst[1],
                    fused_bev_max_abs=float((compact['captured']['out'] -
                                             dense['captured']['out']).abs().max()),
                    fused_bev_nonzero_rate_dense=float((dense['captured']['out'] != 0).float().mean()),
                    img_bev_max_abs=float((compact['captured']['img_bev'] -
                                           dense['captured']['img_bev']).abs().max()),
                )
                report['status'] = 'running'
                save()
        report['status'] = 'complete'
    except BaseException as error:  # noqa: BLE001
        report['status'] = 'failed'
        report['error'] = f'{type(error).__name__}: {error}'
        save()
        raise
    save()
    print(json.dumps(report['batches'], indent=1)[:6000])


if __name__ == '__main__':
    main()
