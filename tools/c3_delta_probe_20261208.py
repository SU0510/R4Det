"""C3 'is the local-region module doing anything' probe (2026-12-08).

Question (handoff docs/evidence/c3_handoff_20261208.md): after 18 epochs the
C3 local_region head weights moved off zero-init (P1: head.weight abs_mean
1.8e-2), but is the delta MATERIEL in the pillar features, and is it
RADAR-DENSITY-GATED (the §292 class-redistribution hypothesis: radar=0
pillars get nothing, Ped pays the capacity cost)?

One GPU pass over N real val frames with the TRAINED C3 checkpoint, capturing
per encoder call: (a) pillar encoder inputs (features/num_points/coors),
(b) local_region delta, (c) wrapper output = base + delta  =>  base = out -
delta exactly.  All downstream analysis is CPU (c3_delta_analyze_20261208.py).

Event order per encoder call (verified in the smoke, me_rssm/sanity/
smoke_c3_cpu_20261205.py): pre(pts_voxel_encoder) -> local_region forward ->
forward(pts_voxel_encoder).  Two encoder calls per frame on this config.

Discipline: snapshot root pinned read-only (PYTHONDONTWRITEBYTECODE=1);
OMP<=4; smoke first (--smoke 3); GPU7 UUID CVD; zero training.

Usage:
  cd /home/lurui/workspace/R4Det
  PYTHONPATH=/data/lurui/source/r4det_c3_20261205 \
  PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 \
  python -I tools/c3_delta_probe_20261208.py \
    --out-dir /data/lurui/work_dirs/c3_delta_probe_20261208 \
    [--smoke 3] [--frames 30]
"""
import argparse
import os
import sys
import time

for _v in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ.setdefault(_v, '4')

SNAPSHOT = '/data/lurui/source/r4det_c3_20261205'
CKPT = ('/data/lurui/work_dirs/c3_ep18resume_gpu7_20261208/epoch_18.pth')
CFG = (SNAPSHOT +
       '/configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb'
       '_decodedkp_18e_c3_local_region_20261205.py')

T0 = time.time()


def log(msg):
    print(f'[{time.time() - T0:7.1f}s] {msg}', flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--out-dir', default='/data/lurui/work_dirs/c3_delta_probe_20261208')
    p.add_argument('--smoke', type=int, default=0)
    p.add_argument('--frames', type=int, default=30)
    p.add_argument('--stride', type=int, default=0,
                   help='val item stride (0 => auto: len//frames)')
    return p.parse_args()


def main():
    args = parse_args()
    import torch
    import mmcv
    import numpy as np
    import tempfile
    from mmcv.runner import load_checkpoint
    from mmdet3d.models import build_detector
    from mmdet3d.datasets import build_dataset
    from mmcv.parallel import collate

    os.makedirs(args.out_dir, exist_ok=True)
    frame_dir = os.path.join(args.out_dir, 'frames')
    os.makedirs(frame_dir, exist_ok=True)

    cfg = mmcv.Config.fromfile(CFG)
    cfg.model.pretrained = None
    cfg.model.update(meta_info=dict(
        figures_path=tempfile.mkdtemp(prefix='c3dprobe_fig_'),
        project_name='tj4d_c3_delta_probe'))
    model = build_detector(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, CKPT, map_location='cpu')
    model.eval()
    model = model.cuda()
    log(f'model built, ckpt {os.path.basename(CKPT)} loaded')

    enc = model.pts_voxel_encoder
    assert type(enc).__name__ == 'RadarPillarWithLocalRegion'
    assert enc.local_region is not None

    pre_events, delta_events, out_events = [], [], []

    def _pre(_mod, inp):
        pre_events.append(tuple(x.detach().clone() for x in inp))

    def _delta(_mod, _inp, out):
        delta_events.append(out.detach().clone())

    def _out(_mod, _inp, out):
        out_events.append(out.detach().clone())

    enc.register_forward_pre_hook(_pre)
    enc.local_region.register_forward_hook(_delta)
    enc.register_forward_hook(_out)

    cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)
    n_items = len(dataset)
    stride = args.stride or max(1, n_items // args.frames)
    items = list(range(0, n_items, stride))
    if args.smoke:
        items = items[:args.smoke]
    log(f'{n_items} val items, stride {stride} -> {len(items)} frames')

    def _unwrap(v):
        while type(v).__name__ == 'DataContainer':
            v = v.data
        return v

    for fi, idx in enumerate(items):
        sample = dataset[idx]
        data = collate([sample], samples_per_gpu=1)
        points = _unwrap(data['points'])
        while isinstance(points, list) and len(points) == 1 \
                and isinstance(points[0], list):
            points = points[0]
        img_metas = _unwrap(data['img_metas'])
        while isinstance(img_metas, list) and len(img_metas) == 1 \
                and isinstance(img_metas[0], list):
            img_metas = img_metas[0]
        img = _unwrap(data['img'])
        while isinstance(img, list):
            img = img[0]
        if img.dim() == 5:
            img = img[0]
        assert isinstance(points, list) and len(points) == 3
        assert torch.is_tensor(img) and img.dim() == 4
        points = [p.cuda() if torch.is_tensor(p) else p for p in points]
        img = img.cuda()

        n_pre, n_d, n_o = len(pre_events), len(delta_events), len(out_events)
        with torch.no_grad():
            model(return_loss=False, rescale=True, points=points,
                  img_metas=img_metas, img=img)
        dp, dd, do = (len(pre_events) - n_pre, len(delta_events) - n_d,
                      len(out_events) - n_o)
        assert dp == dd == do and dp > 0, \
            f'hook event mismatch: pre {dp} delta {dd} out {do}'
        arrs = []
        for k in range(dp):
            feats, num_points, coors = pre_events[n_pre + k]
            delta = delta_events[n_d + k]
            out = out_events[n_o + k]
            base = out - delta                      # exact (out = base + delta)
            arrs.append(dict(
                features=feats.reshape(-1, feats.shape[-1]).half().cpu().numpy(),
                num_points=num_points.reshape(-1).cpu().numpy(),
                coors=coors.reshape(-1, coors.shape[-1]).cpu().numpy()
                if coors.dim() > 1 else coors.reshape(-1, 1).cpu().numpy(),
                delta=delta.reshape(-1, delta.shape[-1]).half().cpu().numpy(),
                base=base.reshape(-1, base.shape[-1]).half().cpu().numpy()))
        np.savez_compressed(
            os.path.join(frame_dir, f'frame_{fi:03d}.npz'),
            n_events=np.int32(dp),
            **{f'ev{k}_{name}': a[name] for k, a in enumerate(arrs)
               for name in a})
        log(f'frame {fi + 1}/{len(items)} (item {idx}) '
            f'events={dp} pillars={arrs[0]["delta"].shape[0]}')
    log(f'DONE -> {frame_dir}')


if __name__ == '__main__':
    main()
