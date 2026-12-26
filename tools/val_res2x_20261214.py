"""final_dim_test 2x val experiment (official audit B2, switch #2).

Runs the standard val pass twice with the SAME driver: (a) 480x640
(reference; must reproduce the recorded arm value within noise) and
(b) 960x1280 (the commented-out alternative in official 9418d1 L56).
Only test-path resolution changes -- three code sites read
`final_dim_test` at inference (ViewTransformerLSS / GeometryDepth_Net /
ImageAug3D test branch); the train pipeline is untouched.

Usage:
  python tools/val_res2x_20261214.py --config <trunk cfg> --ckpt <ep.pth> \
      --out-dir <dir> [--res2x]
"""

import argparse
import contextlib
import io
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import training_old_version  # noqa: E402
training_old_version.use_old_version()
assert training_old_version.get_old_version() is True


def set_final_dim_test(obj, value):
    """Recursively set every `final_dim_test` occurrence (shared dict is
    duplicated across model/pipeline branches by the config merge)."""
    n = 0
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k == 'final_dim_test':
                obj[k] = value
                n += 1
            else:
                n += set_final_dim_test(v, value)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            n += set_final_dim_test(v, value)
    return n


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--res2x', action='store_true')
    p.add_argument('--batch-size', type=int, default=2)
    args = p.parse_args()

    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.apis import single_gpu_test
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model

    tag = 'res2x' if args.res2x else 'res1x'
    os.makedirs(args.out_dir, exist_ok=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = Config.fromfile(args.config)
    cfg.data.val.test_mode = True
    n_set = 0
    if args.res2x:
        n_set = set_final_dim_test(cfg.model, (960, 1280))
        n_set += set_final_dim_test(cfg.data.val, (960, 1280))
        n_set += set_final_dim_test(cfg.data.test, (960, 1280))
        # cfg-level leftovers (ida_aug_conf template) -- informational
        print(f'[res2x] final_dim_test sites set: {n_set}')

    dataset = build_dataset(cfg.data.val)
    loader = build_dataloader(dataset, samples_per_gpu=args.batch_size,
                              workers_per_gpu=4, num_gpus=1, dist=False,
                              shuffle=False)
    cfg.model.pretrained = None
    cfg.model.meta_info = dict(figures_path=os.path.join(args.out_dir, 'figs'),
                               project_name='TJ4D_val_res2x')
    model = build_model(cfg.model)
    load_checkpoint(model, args.ckpt, map_location='cpu', strict=False)
    model = MMDataParallel(model.cuda(), device_ids=[0])
    model.eval()

    t0 = time.time()
    results = single_gpu_test(model, loader)
    dt = time.time() - t0

    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        ap = dataset.evaluate(results, metric=['bbox'])
    overall = ap.get('pts_bbox/KITTI/Overall_3D_moderate')
    per_cls = {c: ap.get(f'pts_bbox/KITTI/{c}_3D_moderate_strict' if c == 'Car'
                        else f'pts_bbox/KITTI/{c}_3D_moderate_loose')
               for c in ('Pedestrian', 'Cyclist', 'Car', 'Truck')}
    line = dict(tag=tag, overall_3d_moderate=overall, per_class=per_cls,
                seconds=round(dt, 1), n_frames=len(dataset),
                final_dim_test=(960, 1280) if args.res2x else (480, 640),
                ckpt=os.path.abspath(args.ckpt))
    import json
    out = os.path.join(args.out_dir, f'val_{tag}_readings.json')
    json.dump(line, open(out, 'w'), indent=1)
    print(f'[val_res2x] {tag}: Overall_3D_moderate={overall} '
          f'per_class={per_cls} ({dt:.0f}s) -> {out}')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
