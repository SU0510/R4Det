#!/usr/bin/env python3
"""Plain unwrapped val eval of one checkpoint (read-only A/B reference).

Replicates the training EvalHook conditions as closely as possible
(model built exactly like the probe but WITHOUT any wrappers, no cudnn
forcing beyond an optional flag, samples_per_gpu/workers configurable).
Dumps per-frame post-NMS boxes/scores/labels to jsonl for A/B diffing
against the probe's Pass-A capture, and optionally runs the official
dataset.evaluate on the full val set.

Run from the snapshot root; CUDA_VISIBLE_DEVICES = one GPU0-3 UUID.
"""
from __future__ import annotations
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
ALLOWED_GPUS = frozenset({
    'GPU-8cf6856d-5bb8-c925-aff5-d958d84f7100',
    'GPU-b28f81eb-66f2-b5c2-8250-58f93a3da380',
    'GPU-cd0d2e3f-8511-a2a2-371d-035368a6c4cb',
    'GPU-c2e369ef-161e-9a60-9bda-eca345b2726e',
})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out-dir', required=True)
    ap.add_argument('--gpu-id', type=int, default=0)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--samples-per-gpu', type=int, default=2)
    ap.add_argument('--deterministic', action='store_true')
    ap.add_argument('--full-eval', action='store_true')
    ap.add_argument('--shard-index', type=int, default=0)
    ap.add_argument('--num-shards', type=int, default=1)
    args = ap.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ALLOWED_GPUS:
        ap.error('CUDA_VISIBLE_DEVICES must be one GPU0-3 UUID')
    if args.deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    import training_old_version
    training_old_version.use_old_version()
    snapshot_root = os.getcwd()
    if snapshot_root not in sys.path:
        sys.path.insert(0, snapshot_root)
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    try:
        from mmdet.utils import compat_cfg
    except ImportError:
        from mmdet3d.utils import compat_cfg

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cfg = compat_cfg(Config.fromfile(args.config))
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    n = len(dataset)
    indices = list(range(args.shard_index, n, args.num_shards))
    if args.limit:
        indices = indices[:args.limit]
    cfg.model.meta_info = dict(
        project_name=Path(args.config).stem, figures_path=str(out / 'figures'))
    (out / 'figures').mkdir(parents=True, exist_ok=True)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.CLASSES = dataset.CLASSES
    model = MMDataParallel(model.cuda(args.gpu_id).eval(),
                           device_ids=[args.gpu_id]).eval()

    from torch.utils.data import Subset
    loader = build_dataloader(Subset(dataset, indices),
                              samples_per_gpu=args.samples_per_gpu,
                              workers_per_gpu=args.workers, dist=False,
                              shuffle=False, seed=0)
    started = time.monotonic()
    rows = {}
    with torch.no_grad(), open(out / 'plain_frames.jsonl', 'w',
                               buffering=1) as stream:
        for data in loader:
            outputs = model(return_loss=False, rescale=True, **data)

            def find_all_pts(o, acc):
                if isinstance(o, dict):
                    if 'pts_bbox' in o:
                        acc.append(o['pts_bbox'])
                        return
                    for v in o.values():
                        find_all_pts(v, acc)
                elif isinstance(o, (list, tuple)):
                    for v in o:
                        find_all_pts(v, acc)
            pts_list = []
            find_all_pts(outputs, pts_list)
            assert pts_list, 'pts_bbox not found'

            def meta_sample_idx(m):
                d = m.data if hasattr(m, 'data') else m
                if isinstance(d, (list, tuple)):
                    first = d[0].data if hasattr(d[0], 'data') else d[0]
                    if isinstance(first, dict):
                        # frame sequence (old -> new): current frame is last
                        return meta_sample_idx(d[-1])
                    # batch dimension: recurse into every element
                    return [meta_sample_idx(x) for x in d]
                if isinstance(d, dict):
                    sid = d.get('sample_idx')
                    if isinstance(sid, (list, tuple)):
                        sid = sid[-1]
                    return str(sid)
                return meta_sample_idx(d)
            sids = meta_sample_idx(data['img_metas'])
            if not isinstance(sids, list):
                sids = [sids]
            while any(isinstance(s, list) for s in sids):
                sids = [x for s in sids
                        for x in (s if isinstance(s, list) else [s])]
            assert len(sids) == len(pts_list), (sids, len(pts_list))
            for b, pts in enumerate(pts_list):
                boxes = pts['boxes_3d'].tensor.detach().float().cpu()
                scores = pts['scores_3d'].detach().float().cpu()
                labels = pts['labels_3d'].detach().long().cpu()
                row = dict(
                    sample_idx=str(sids[b]),
                    box=[[round(float(v), 5) for v in bb]
                         for bb in boxes[:, :7].cpu()],
                    score=[round(float(v), 6) for v in scores.cpu()],
                    label=[int(v) for v in labels.cpu()])
                rows[row['sample_idx']] = row
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            if len(rows) % 50 < len(sids):
                print('[plain-eval]', len(rows), '/',
                      len(indices), round(time.monotonic() - started, 1),
                      flush=True)

    if args.full_eval and len(rows) == n:
        from mmdet3d.core.bbox.structures.lidar_box3d import \
            LiDARInstance3DBoxes
        results = []
        for idx in range(n):
            info = dataset.data_infos[idx]
            sid = str(info['image']['image_idx'])
            row = rows[sid]
            results.append(dict(pts_bbox=dict(
                boxes_3d=LiDARInstance3DBoxes(
                    torch.tensor(row['box'], dtype=torch.float32)
                    .reshape(-1, 7)),
                scores_3d=torch.tensor(row['score'], dtype=torch.float32),
                labels_3d=torch.tensor(row['label'], dtype=torch.long))))
        ap_dict = dataset.evaluate(results, metric='kitti')
        (out / 'plain_eval_ap.json').write_text(json.dumps(ap_dict, indent=2))
        print('[plain-eval] AP', json.dumps(ap_dict), flush=True)
    print('[plain-eval] COMPLETE', len(rows), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
