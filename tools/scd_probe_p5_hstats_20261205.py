"""P5: h/z per-channel RMS/mean drift across checkpoints (2026-12-05).

For each checkpoint in {4,8,12,16,18} of the DKP-det run, forward a fixed
set of 32 val frames (first 32 of the val loader, identical seeds) and
record per-channel RMS and mean of the published aligned h and z maps
(full map), plus a few summary stats. Output: one json per checkpoint.

Usage:
  cd /data/lurui/source/r4det_laca_sgcb_20261105
  OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=GPU-<uuid> python \
      tools/scd_probe_p5_hstats_20261205.py --config <cfg> \
      --ckpt-dir <dir> --out-dir <dir> [--n-frames 32]
"""
import argparse
import glob
import json
import os
import random
import sys
import time

import numpy as np
import torch

SNAPSHOT = '/data/lurui/source/r4det_laca_sgcb_20261105'
sys.path.insert(0, SNAPSHOT)

import mmcv  # noqa: E402
from mmdet3d.models import build_detector  # noqa: E402
from mmdet3d.datasets import build_dataset, build_dataloader  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402

KEYPOINTS_RE = ('h', 'z')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--ckpt-dir', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--epochs', type=int, nargs='+',
                   default=[4, 8, 12, 16, 18])
    p.add_argument('--n-frames', type=int, default=32)
    p.add_argument('--seed', type=int, default=0)
    return p.parse_args()


def unwrap_frames(d):
    if isinstance(d, (list, tuple)) and len(d) == 1 \
            and isinstance(d[0], (list, tuple)):
        return d[0]
    return d


class StatsHook:
    def __init__(self, refiner):
        self.stash = {}
        refiner.register_forward_pre_hook(self.hook)

    def hook(self, module, args):
        head, level_feat, level_index = args[0], args[1], args[2]
        if level_index != 0:
            return
        ctx = head.sgcb_ctx
        if self.stash.get('done'):
            return
        with torch.no_grad():
            entry = {}
            for k in KEYPOINTS_RE:
                mp = ctx[k].float()
                entry[f'{k}_chan_rms'] = mp.pow(2).mean(
                    dim=(0, 2, 3)).sqrt().cpu().numpy().tolist()
                entry[f'{k}_chan_mean'] = mp.mean(
                    dim=(0, 2, 3)).cpu().numpy().tolist()
                entry[f'{k}_map_rms'] = float(
                    mp.pow(2).mean().sqrt().item())
                entry[f'{k}_map_absmax'] = float(mp.abs().max().item())
                entry[f'{k}_frac_abs_gt1'] = float(
                    (mp.abs() > 1.0).float().mean().item())
            self.stash.setdefault('frames', []).append(entry)
            self.stash['done'] = True


def run_epoch(args, ckpt_path, loader, n_frames):
    cfg = mmcv.Config.fromfile(args.config)
    cfg.model.pretrained = None
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, ckpt_path, map_location='cpu')
    model.eval()
    model.cuda()
    hook = StatsHook(model.pts_bbox_head.sgcb_refiner)
    done = 0
    t0 = time.time()
    for i, batch in enumerate(loader):
        if done >= n_frames:
            break
        data = {k: (v.data[0] if hasattr(v, 'data') else v)
                for k, v in batch.items()}
        pts = unwrap_frames(data['points'])
        img_metas = unwrap_frames(data['img_metas'])
        N = len(img_metas)
        img = data['img']
        if not torch.is_tensor(img):
            img = img.data
        if img.dim() == 4:
            img = img.unsqueeze(1)
        img = img.cuda(non_blocking=True)
        hook.stash = {'done': False}
        with torch.no_grad():
            model.simple_test(
                points=[[p.to('cuda') for p in pts]],
                img_metas=img_metas, img=img,
                gt_bboxes_3d=[unwrap_frames(data.get('gt_bboxes_3d'))],
                gt_labels_3d=[unwrap_frames(data.get('gt_labels_3d'))],
                gt_bboxes=[unwrap_frames(data.get('gt_bboxes'))],
                gt_labels=[unwrap_frames(data.get('gt_labels'))])
        done += 1
    del model
    torch.cuda.empty_cache()
    print(f'{ckpt_path}: {done} frames in {time.time()-t0:.0f}s', flush=True)
    return hook.stash['frames']


def main():
    args = parse_args()
    os.makedirs(args.out_dir, exist_ok=True)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    import me_rssm.sgcb  # noqa: F401
    import mmdet3d.kl_hook  # noqa: F401
    try:
        import me_rssm.nan_guard  # noqa: F401
    except ImportError:
        pass

    cfg = mmcv.Config.fromfile(args.config)
    dataset = build_dataset(cfg.data.val)
    loader = build_dataloader(dataset, samples_per_gpu=1,
                              workers_per_gpu=2, dist=False, shuffle=False)

    summary = {}
    for ep in args.epochs:
        ckpt = os.path.join(args.ckpt_dir, f'epoch_{ep}.pth')
        if not os.path.exists(ckpt):
            print('missing', ckpt)
            continue
        frames = run_epoch(args, ckpt, loader, args.n_frames)
        out = {'epoch': ep, 'checkpoint': ckpt, 'n_frames': len(frames),
               'frames': frames}
        # drift summary: per-channel RMS profile aggregated over frames
        for k in KEYPOINTS_RE:
            rms = np.stack([f[f'{k}_chan_rms'] for f in frames])
            mean = np.stack([f[f'{k}_chan_mean'] for f in frames])
            out[f'{k}_rms_mean_over_frames'] = float(rms.mean())
            out[f'{k}_rms_median_over_frames'] = float(np.median(rms))
            out[f'{k}_rms_p95_over_frames'] = float(np.percentile(rms, 95))
            out[f'{k}_rms_p5_over_frames'] = float(np.percentile(rms, 5))
            out[f'{k}_chanmean_abs_mean'] = float(np.abs(mean).mean())
            out[f'{k}_frac_channels_dead'] = float((rms < 1e-3).mean())
        path = os.path.join(args.out_dir, f'p5_epoch_{ep}.json')
        json.dump(out, open(path, 'w'), indent=2)
        summary[ep] = {k: v for k, v in out.items() if not k == 'frames'}
        print(json.dumps({ep: summary[ep]}, indent=2), flush=True)
    json.dump(summary, open(os.path.join(args.out_dir, 'p5_summary.json'),
                            'w'), indent=2)


if __name__ == '__main__':
    main()
