#!/usr/bin/env python3
"""BEV state-quality readout probe for clean-base arms (autopsy item 4).

Adapted from the §281 IoU/BEV feature-quality probe family
(tools/scd_probe_dump_20261205.py + scd_probe_analyze_20261205.py), but
anchor-free: the clean gpu6base arms (det baseline / n3v3) have no SGCB
refiner, so candidate/anchor decodes are not the common denominator.
Instead, per BEV cell the probe regresses dense GT-geometry targets from
sampled feature vectors, exactly comparable across arms:

  maps     : bev = temporal-fusion INPUT BEV feat (pre-RSSM level_feat),
             h/z = published RSSM states of the CURRENT frame (eval
             semantics: deterministic posterior mean, identity augs)
  sampling : per frame, every cell within 4 cells of a GT center plus
             --random-cells random cells (stride-1 grid over the map)
  targets  : t_prox_all = exp(-d_all^2/8)        (d in cells, nearest GT)
             t_prox_{Pedestrian,Cyclist,Car,Truck} = exp(-d_cls^2/8), 0 if
                 the frame has no GT of that class
             t_dx, t_dy = (gt_c - cell_c)/cell_size of nearest GT
  readout  : ridge alpha=10, frames split 70/30 by seed 0; R^2 per target
             per feature set {bev, h, z, all}; permutation control on
             t_prox_all.  Same ridge protocol as §281 part A.
  extras   : per-frame per-channel RMS/mean of h and z maps -> amplitude
             comparison across arms (state collapse/explosion check).

Usage (from the snapshot root of the arm):
  OMP_NUM_THREADS=4 CUDA_VISIBLE_DEVICES=<uuid> python \
    tools/probe_bev_state_readout_20261206.py \
    --snapshot-root <arm snapshot> --config <arm cfg> \
    --checkpoint <epoch.pth> --out <readings.json> --frames 300
"""
import argparse
import json
import os
import random
import sys
import time

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
PC_RANGE = (0.0, -39.68, -4.0, 69.12, 39.68, 2.0)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--snapshot-root', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--frames', type=int, default=300)
    p.add_argument('--random-cells', type=int, default=1000)
    p.add_argument('--near-cells', type=int, default=4,
                   help='cell radius around GT centers always sampled')
    p.add_argument('--ridge-alpha', type=float, default=10.0)
    p.add_argument('--split-seed', type=int, default=0)
    p.add_argument('--max-gb', type=float, default=6.0)
    p.add_argument('--smoke', type=int, default=0,
                   help='N>0: smoke on N frames with 50 random cells')
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    snapshot_root = os.path.abspath(args.snapshot_root)
    if snapshot_root not in sys.path:
        sys.path.insert(0, snapshot_root)
    os.environ['PYTHONPATH'] = (snapshot_root + os.pathsep +
                                os.environ.get('PYTHONPATH', ''))
    import training_old_version  # noqa: E402
    training_old_version.use_old_version()
    torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))
    random.seed(args.split_seed)
    np.random.seed(args.split_seed)
    torch.manual_seed(args.split_seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    import mmcv  # noqa: E402
    from mmcv import Config  # noqa: E402
    from mmcv.runner import load_checkpoint  # noqa: E402
    from mmdet.utils import compat_cfg  # noqa: E402
    from mmdet3d.datasets import build_dataloader, build_dataset  # noqa: E402
    from mmdet3d.models import build_model  # noqa: E402

    cfg = compat_cfg(Config.fromfile(args.config))
    cfg.model.pretrained = None
    figures = '/tmp/r4det_bev_readout_figures'
    os.makedirs(figures, exist_ok=True)
    cfg.model['meta_info'] = dict(figures_path=figures,
                                  project_name='TJ4D_bev_readout_probe')
    dataset = build_dataset(cfg.data.val)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=0,
                              dist=False, shuffle=False)

    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu',
                    strict=False, logger=None)
    model.eval()
    model.cuda()
    fusion = module_fusion = model.temporal_fusion

    stash = dict(calls=[])

    def fusion_pre_hook(module, inp):
        stash['calls'].append(dict(feat=inp[0].detach()))

    def fusion_hook(module, inp, out):
        if isinstance(out, tuple) and len(out) >= 5:
            stash['calls'][-1]['h'] = out[3].detach()
            stash['calls'][-1]['z'] = out[4].detach()

    h1 = fusion.register_forward_pre_hook(fusion_pre_hook)
    h2 = fusion.register_forward_hook(fusion_hook)

    # ---- pass 1: forward + per-frame feature sampling ---------------------
    frames = []
    cum = 0.0
    n_frames = args.smoke if args.smoke else args.frames
    done = 0
    for i, batch in enumerate(loader):
        if done >= n_frames or cum > args.max_gb * 1e9:
            break
        data = {k: (v.data[0] if hasattr(v, 'data') else v)
                for k, v in batch.items()}

        def unwrap(d):
            if isinstance(d, (list, tuple)) and len(d) == 1 and \
                    isinstance(d[0], (list, tuple)):
                return d[0]
            return d
        pts = unwrap(data['points'])
        img_metas = unwrap(data['img_metas'])
        N = len(img_metas)
        points = [[p.to('cuda') for p in pts]]
        img = data['img']
        if not torch.is_tensor(img):
            img = img.data
        if img.dim() == 4:
            img = img.unsqueeze(1)
        img = img.cuda(non_blocking=True)
        gt3d = unwrap(data.get('gt_bboxes_3d'))
        gtl3d = unwrap(data.get('gt_labels_3d'))
        gt2d = unwrap(data.get('gt_bboxes'))
        gtl2d = unwrap(data.get('gt_labels'))
        cur_boxes = gt3d[N - 1] if isinstance(gt3d, (list, tuple)) else gt3d
        cur_labels = gtl3d[N - 1] if isinstance(gtl3d, (list, tuple)) \
            else gtl3d
        stash['calls'] = []
        with torch.no_grad():
            model.simple_test(
                points=points, img_metas=img_metas, img=img,
                gt_bboxes_3d=[gt3d], gt_labels_3d=[gtl3d],
                gt_bboxes=[gt2d] if gt2d is not None else None,
                gt_labels=[gtl2d] if gtl2d is not None else None)
        if not stash['calls']:
            print(f'[bev] frame {i}: no fusion call captured, skip',
                  flush=True)
            continue
        last = stash['calls'][-1]
        bev, h, z = last['feat'], last.get('h'), last.get('z')
        if h is None or z is None:
            print(f'[bev] frame {i}: fusion return lacks h/z, skip',
                  flush=True)
            continue
        # store current-frame h/z: forward may return pre-detach tensors,
        # clone to detach from any graph
        bev = bev.float().clone()
        h = h.float().clone()
        z = z.float().clone()
        _, Cb, Hb, Wb = bev.shape
        Ch = h.shape[1]
        # cell centres in world coords; bev stored dim0=y dim1=x
        xs = PC_RANGE[0] + (torch.arange(Wb, device=bev.device) + 0.5) * \
            (PC_RANGE[3] - PC_RANGE[0]) / Wb
        ys = PC_RANGE[1] + (torch.arange(Hb, device=bev.device) + 0.5) * \
            (PC_RANGE[4] - PC_RANGE[1]) / Hb
        cy, cx = torch.meshgrid(ys, xs, indexing='ij')
        cw = (PC_RANGE[3] - PC_RANGE[0]) / Wb
        ch = (PC_RANGE[4] - PC_RANGE[1]) / Hb
        cells = torch.stack([cx.reshape(-1), cy.reshape(-1)], -1)  # (M,2)

        M = cells.shape[0]
        gt = cur_boxes.tensor.to(bev.device) if cur_boxes is not None \
            else None
        n_gt = 0 if gt is None else len(gt)
        rng = np.random.RandomState(args.split_seed + i)
        n_random = 50 if args.smoke else args.random_cells
        rand_ids = torch.from_numpy(np.sort(rng.choice(
            M, size=min(n_random, M), replace=False))).to(bev.device)
        d_all = torch.full((M,), float('inf'), device=bev.device)
        near_mask = torch.zeros(M, dtype=torch.bool, device=bev.device)
        if n_gt > 0:
            d = torch.cdist(cells, gt[:, :2])          # (M, G)
            d_all = d.min(dim=1).values
            cell_w = cw
            near_mask = d_all <= args.near_cells * max(cell_w, ch)
            near_ids = torch.nonzero(near_mask).flatten()
            sel = torch.unique(torch.cat([rand_ids, near_ids]))
        else:
            sel = rand_ids
        # features at selected cells: 3x3 average per map
        def samp3(feat, map_name, ids):
            yy = (ids // Wb).float()
            xx = (ids % Wb).float()
            if map_name == 'bev':
                xn, yn = 2 * xx / Wb - 1, 2 * yy / Hb - 1
            else:  # h/z stored dim0=x dim1=y
                xn, yn = 2 * yy / Hb - 1, 2 * xx / Wb - 1
            grid = torch.stack([xn, yn], -1).reshape(1, -1, 1, 2)
            out = F.grid_sample(feat, grid, mode='bilinear',
                                padding_mode='zeros', align_corners=False)
            return out.reshape(feat.shape[1], -1).t()

        f_bev = samp3(bev, 'bev', sel)
        f_h = samp3(h, 'h', sel)
        f_z = samp3(z, 'z', sel)
        # targets at selected cells
        gt_cls = cur_labels.to(bev.device) if n_gt > 0 else None
        tgt = {}
        dmin, amin = d_all.min(), None
        prox_all = torch.exp(-torch.where(
            torch.isinf(d_all), torch.full_like(d_all, 1e9), d_all).pow(2) / 8.0)
        tgt['t_prox_all'] = prox_all[sel]
        for ci, name in enumerate(CLASS_NAMES):
            if n_gt > 0 and (gt_cls == ci).any():
                dc = d[:, gt_cls == ci].min(dim=1).values
                tgt[f't_prox_{name}'] = torch.exp(-dc.pow(2) / 8.0)[sel]
            else:
                tgt[f't_prox_{name}'] = torch.zeros(len(sel),
                                                    device=bev.device)
        if n_gt > 0:
            am = d_all.argmin()
            g_near = int(d[am].argmin())   # GT row nearest to that cell
            gx, gy = gt[g_near, 0], gt[g_near, 1]
            tgt['t_dx'] = ((gx - cells[sel, 0]) / cw)
            tgt['t_dy'] = ((gy - cells[sel, 1]) / ch)
        else:
            tgt['t_dx'] = torch.zeros(len(sel), device=bev.device)
            tgt['t_dy'] = torch.zeros(len(sel), device=bev.device)
        # amplitude stats (h/z per-channel RMS/mean)
        rec = dict(
            sample_idx=str(img_metas[N - 1].get('sample_idx', i)),
            n_gt=int(n_gt),
            n_sel=int(len(sel)),
            h_chan_rms=h.pow(2).mean(dim=(0, 2, 3)).sqrt().cpu()
            .numpy().astype(np.float16),
            h_chan_mean=h.mean(dim=(0, 2, 3)).cpu().numpy()
            .astype(np.float16),
            z_chan_rms=z.pow(2).mean(dim=(0, 2, 3)).sqrt().cpu()
            .numpy().astype(np.float16),
            z_chan_mean=z.mean(dim=(0, 2, 3)).cpu().numpy()
            .astype(np.float16),
            bev_rms=float(bev.pow(2).mean().sqrt()),
            feats=torch.cat([f_bev, f_h, f_z], dim=1).half().cpu().numpy(),
            n_bev_channels=int(Cb), n_h_channels=int(Ch),
            targets={k: v.float().cpu().numpy() for k, v in tgt.items()},
        )
        frames.append(rec)
        cum += rec['feats'].nbytes + sum(v.nbytes for v in rec['targets']
                                         .values())
        done += 1
        if done % 20 == 0:
            print(f'[bev] {done}/{n_frames} frames, {cum/1e9:.2f} GB, '
                  f'{time.time()-t0:.0f}s', flush=True)
    h1.remove()
    h2.remove()

    if not frames:
        raise SystemExit('no frames captured')

    # ---- pass 2: ridge readout -------------------------------------------
    from sklearn.linear_model import Ridge  # noqa: E402
    from sklearn.metrics import r2_score  # noqa: E402
    n_bev = frames[0]['n_bev_channels']
    n_h = frames[0]['n_h_channels']

    def feats_of(idx, which):
        return np.concatenate(
            [frames[j]['feats'][:, sl] for j in idx], 0)

    bev_sl = slice(0, n_bev)
    h_sl = slice(n_bev, n_bev + n_h)
    z_sl = slice(n_bev + n_h, n_bev + 2 * n_h)
    sets = dict(bev=bev_sl, h=h_sl, z=z_sl,
                all=slice(0, n_bev + 2 * n_h))
    g = np.random.default_rng(args.split_seed)
    n = len(frames)
    perm = g.permutation(n)
    n_tr = int(0.7 * n)
    tr_idx, va_idx = sorted(perm[:n_tr].tolist()), sorted(perm[n_tr:].tolist())
    targets = sorted(frames[0]['targets'].keys())
    readout = {}
    for tname in targets:
        y_tr = np.concatenate([frames[j]['targets'][tname] for j in tr_idx])
        y_va = np.concatenate([frames[j]['targets'][tname] for j in va_idx])
        entry = {}
        for sname, sl in sets.items():
            x_tr = feats_of(tr_idx, sname).astype(np.float32)
            x_va = feats_of(va_idx, sname).astype(np.float32)
            mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
            clf = Ridge(alpha=args.ridge_alpha).fit((x_tr - mu) / sd, y_tr)
            r2 = float(r2_score(y_va, clf.predict((x_va - mu) / sd)))
            entry[sname] = r2
        if tname == 't_prox_all':
            y_perm = g.permutation(y_tr)
            x_tr = feats_of(tr_idx, 'all').astype(np.float32)
            mu, sd = x_tr.mean(0), x_tr.std(0) + 1e-6
            clf = Ridge(alpha=args.ridge_alpha).fit((x_tr - mu) / sd, y_perm)
            entry['perm_control'] = float(r2_score(
                y_va, clf.predict((feats_of(va_idx, 'all')
                                   .astype(np.float32) - mu) / sd)))
        readout[tname] = entry

    h_rms = np.concatenate([f['h_chan_rms'][None] for f in frames])
    z_rms = np.concatenate([f['z_chan_rms'][None] for f in frames])
    reading = dict(
        schema='n3v3_autopsy_bev_state_readout_v1',
        probe='bev_state_quality_readout',
        generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        snapshot_root=snapshot_root, config=args.config,
        checkpoint=args.checkpoint,
        n_frames=len(frames), n_train_frames=len(tr_idx),
        n_val_frames=len(va_idx), ridge_alpha=args.ridge_alpha,
        split_seed=args.split_seed,
        frames_used=[f['sample_idx'] for f in frames],
        n_gt_hist=[f['n_gt'] for f in frames],
        readout_r2=readout,
        h_chan_rms_mean=float(h_rms.mean()),
        h_chan_rms_max=float(h_rms.max()),
        h_amp_total=float(np.sqrt((h_rms ** 2).mean())),
        z_chan_rms_mean=float(z_rms.mean()),
        z_chan_rms_max=float(z_rms.max()),
        z_amp_total=float(np.sqrt((z_rms ** 2).mean())),
        mean_bev_rms=float(np.mean([f['bev_rms'] for f in frames])),
        smoke=bool(args.smoke),
        note='ridge readout of dense GT-geometry targets from bev/h/z '
             'cell features (3x3 avg), 70/30 frame split; R^2 comparable '
             'across arms on the same protocol; h/z amplitude = per-frame '
             'per-channel RMS aggregates',
        elapsed_sec=round(time.time() - t0, 1))
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(reading, fh, indent=2)
    print('[bev]', json.dumps(dict(
        n_frames=len(frames),
        t_prox_all=readout.get('t_prox_all'),
        t_prox_Car=readout.get('t_prox_Car'),
        h_amp=reading['h_amp_total'], z_amp=reading['z_amp_total'],
        perm=readout['t_prox_all'].get('perm_control'))), flush=True)


if __name__ == '__main__':
    main()
