#!/usr/bin/env python
"""P0-2: frozen-feature target feasibility probe for strict history-only branch.

Read-only probe on a small val subset.  For each current frame:
  S_hist = output_proj(prior_mu(transition(z_prev, h_prev)))  # strict history
  B      = current pre-temporal BEV feature
and targets at the same BEV grid:
  occ_current  = raw current-frame radar occupancy (GT-free)
  gt_center_r1 = 3x3 object-center coverage from current GT 3D boxes

We sample cells per frame, then fit frame-split ridge linear probes and report
val AUC for B-only, S_hist-only, per-channel RMS-normalized S_hist, and
concatenated B+S_hist.  This tests whether history state carries target signal
beyond current-frame features; it is not a detection AP claim and does not
update model weights.
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import training_old_version  # noqa: E402
training_old_version.use_old_version()

torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', '4')))


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for blk in iter(lambda: f.read(1 << 20), b''):
            h.update(blk)
    return h.hexdigest()


def _own_rms_normalized(x):
    x = x.detach().float()
    rms = x.pow(2).mean(dim=(2, 3), keepdim=True).sqrt().clamp_min(1e-8)
    return x / rms


def _boxes_to_centers(meta):
    if not isinstance(meta, dict):
        return np.zeros((0, 2), dtype=np.float32), 0
    boxes = meta.get('gt_bboxes_3d')
    if boxes is None:
        return np.zeros((0, 2), dtype=np.float32), 0
    t = None
    if hasattr(boxes, 'tensor'):
        t = boxes.tensor
    elif torch.is_tensor(boxes):
        t = boxes
    elif hasattr(boxes, 'gravity_center'):
        t = boxes.gravity_center
    else:
        try:
            t = torch.as_tensor(boxes)
        except Exception:
            return np.zeros((0, 2), dtype=np.float32), 0
    if t is None:
        return np.zeros((0, 2), dtype=np.float32), 0
    try:
        t = t.detach().float().cpu().numpy()
    except Exception:
        t = np.asarray(t, dtype=np.float32)
    if t.ndim == 1:
        t = t.reshape(1, -1)
    if t.shape[1] < 2:
        return np.zeros((0, 2), dtype=np.float32), 0
    return t[:, :2].astype(np.float32), int(t.shape[0])


def _gt_targets(meta, H, W, point_cloud_range):
    x_min, y_min, _, x_max, y_max, _ = point_cloud_range
    vx = (x_max - x_min) / float(H)
    vy = (y_max - y_min) / float(W)
    centers, n_boxes = _boxes_to_centers(meta)
    exact = np.zeros((H, W), dtype=np.float32)
    skipped = 0
    for x, y in centers:
        i = int(math.floor((float(x) - x_min) / vx))
        j = int(math.floor((float(y) - y_min) / vy))
        if 0 <= i < H and 0 <= j < W:
            exact[i, j] = 1.0
        else:
            skipped += 1
    exact_t = torch.from_numpy(exact)[None, None]
    r1 = F.max_pool2d(exact_t, kernel_size=3, stride=1, padding=1)[0, 0].numpy()
    return r1, exact, n_boxes, skipped


def _roc_auc(y, score):
    y = np.asarray(y).astype(np.int64).reshape(-1)
    score = np.asarray(score, dtype=np.float64).reshape(-1)
    pos = y == 1
    npos = int(pos.sum())
    nneg = int(len(y) - npos)
    if npos == 0 or nneg == 0:
        return None
    order = np.argsort(score, kind='mergesort')
    sorted_score = score[order]
    ranks = np.empty(len(score), dtype=np.float64)
    i = 0
    while i < len(score):
        j = i + 1
        while j < len(score) and sorted_score[j] == sorted_score[i]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return float((ranks[pos].sum() - npos * (npos + 1) / 2.0) /
                 (npos * nneg))


def _ridge_predict(Xtr, ytr, Xva, alpha):
    Xtr = np.asarray(Xtr, dtype=np.float64)
    Xva = np.asarray(Xva, dtype=np.float64)
    ytr = np.asarray(ytr, dtype=np.float64)
    mean = Xtr.mean(axis=0)
    std = Xtr.std(axis=0)
    std = np.where(std < 1e-6, 1.0, std)
    Xtr = (Xtr - mean) / std
    Xva = (Xva - mean) / std
    A = Xtr.shape[1]
    # unregularized bias column
    Xtr = np.concatenate([Xtr, np.ones((Xtr.shape[0], 1))], axis=1)
    Xva = np.concatenate([Xva, np.ones((Xva.shape[0], 1))], axis=1)
    reg = np.eye(A + 1) * float(alpha)
    reg[-1, -1] = 0.0
    try:
        w = np.linalg.solve(Xtr.T @ Xtr + reg, Xtr.T @ ytr)
    except np.linalg.LinAlgError:
        w = np.linalg.lstsq(Xtr.T @ Xtr + reg, Xtr.T @ ytr, rcond=None)[0]
    return Xva @ w


def _summarize_gate(metrics):
    return {
        'n': metrics.get('n'),
        'n_train_pos': metrics.get('n_train_pos'),
        'n_val_pos': metrics.get('n_val_pos'),
        'auc': metrics.get('auc'),
    }


def evaluate_records(records, alpha):
    # Frame-level split: even sample_idx train, odd sample_idx val.
    train = [r for r in records if r['sample_idx'] % 2 == 0]
    val = [r for r in records if r['sample_idx'] % 2 == 1]
    if not train or not val:
        return {'error': 'need >=2 frames for frame split',
                'n_train_frames': len(train), 'n_val_frames': len(val)}

    targets = {
        'occ_current': lambda r: r['y_occ'],
        'gt_center_r1': lambda r: r['y_gt'],
        'gt_center_r1_radar_empty':
            lambda r: np.where(r['occ_at'] == 0, r['y_gt'], -1),
        'gt_center_r1_radar_visible':
            lambda r: np.where(r['occ_at'] > 0, r['y_gt'], -1),
    }
    feature_names = ['b', 's_hist', 's_hist_rms', 'b_plus_s_hist',
                     'b_plus_s_hist_rms']
    out = {}
    for tname, tfn in targets.items():
        row = {}
        for fname in feature_names:
            Xtr_parts, ytr_parts, Xva_parts, yva_parts = [], [], [], []
            for r in train:
                y = tfn(r)
                mask = y >= 0
                if not bool(mask.any()):
                    continue
                if fname == 'b':
                    x = r['b']
                elif fname == 's_hist':
                    x = r['s_hist']
                elif fname == 's_hist_rms':
                    x = r['s_hist_rms']
                elif fname == 'b_plus_s_hist':
                    x = np.concatenate([r['b'], r['s_hist']], axis=1)
                else:
                    x = np.concatenate([r['b'], r['s_hist_rms']], axis=1)
                Xtr_parts.append(x[mask])
                ytr_parts.append(y[mask])
            for r in val:
                y = tfn(r)
                mask = y >= 0
                if not bool(mask.any()):
                    continue
                if fname == 'b':
                    x = r['b']
                elif fname == 's_hist':
                    x = r['s_hist']
                elif fname == 's_hist_rms':
                    x = r['s_hist_rms']
                elif fname == 'b_plus_s_hist':
                    x = np.concatenate([r['b'], r['s_hist']], axis=1)
                else:
                    x = np.concatenate([r['b'], r['s_hist_rms']], axis=1)
                Xva_parts.append(x[mask])
                yva_parts.append(y[mask])
            if not Xtr_parts or not Xva_parts:
                row[fname] = {'auc': None, 'n_train_pos': 0, 'n_val_pos': 0}
                continue
            Xtr = np.concatenate(Xtr_parts, axis=0)
            ytr = np.concatenate(ytr_parts, axis=0).reshape(-1)
            Xva = np.concatenate(Xva_parts, axis=0)
            yva = np.concatenate(yva_parts, axis=0).reshape(-1)
            pred = _ridge_predict(Xtr, ytr, Xva, alpha=alpha)
            row[fname] = {
                'auc': _roc_auc(yva, pred),
                'n_train_cells': int(len(ytr)),
                'n_val_cells': int(len(yva)),
                'n_train_pos': int((ytr > 0.5).sum()),
                'n_val_pos': int((yva > 0.5).sum()),
                'train_pos_rate': float((ytr > 0.5).mean()),
                'val_pos_rate': float((yva > 0.5).mean()),
            }
        out[tname] = row
    out['meta'] = {
        'alpha': alpha,
        'split': 'sample_idx even=train, odd=val',
        'n_train_frames': len(train),
        'n_val_frames': len(val),
        'feature_names': feature_names,
        'chance_auc': 0.5,
    }
    return out


def run_probe(args):
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmdet3d.apis import single_gpu_test
    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmdet3d.models import build_model

    torch.manual_seed(0)
    np.random.seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    cfg = Config.fromfile(args.config)
    project = os.path.splitext(os.path.basename(args.config))[0]
    figures_path = os.path.join('/tmp', 'history_p0_2_figures')
    os.makedirs(figures_path, exist_ok=True)
    cfg.model.update(meta_info={'figures_path': figures_path,
                                'project_name': project})
    model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                        test_cfg=cfg.get('test_cfg'))
    ckpt = torch.load(args.ckpt, map_location='cpu')
    sd = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    if len(missing):
        raise RuntimeError('missing keys: %s' % list(missing)[:10])
    model = model.cuda().eval()
    dev = next(model.parameters()).device
    fusion = model.temporal_fusion
    if fusion is None:
        raise RuntimeError('model.temporal_fusion is None')

    dataset = build_dataset(cfg.data.val, dict(test_mode=True))
    order = np.random.RandomState(0).permutation(len(dataset))
    idxs = [int(i) for i in order[:min(int(args.frames), len(dataset))]]
    subset = torch.utils.data.Subset(dataset, idxs)

    state = {
        'active': False,
        'sample_idx': 0,
        'current_points': None,
        'current_img_metas': None,
        'records': [],
    }

    def strict_readout(h_prev, z_prev, ref_feat):
        B, _, H, W = ref_feat.shape
        if h_prev is None:
            h_prev = torch.zeros(B, fusion.h_dim, H, W,
                                 device=ref_feat.device, dtype=ref_feat.dtype)
        if z_prev is None:
            z_prev = torch.zeros(B, fusion.latent_dim, H, W,
                                 device=ref_feat.device, dtype=ref_feat.dtype)
        h_prev = h_prev.to(device=ref_feat.device, dtype=ref_feat.dtype)
        z_prev = z_prev.to(device=ref_feat.device, dtype=ref_feat.dtype)
        h_next = fusion.transition(z_prev, h_prev)
        mu_p = fusion.prior_mu(h_next)
        return fusion.output_proj(mu_p)

    def collect_frame(idx, feat, s_hist, points, img_metas):
        if feat.dim() != 4 or s_hist.dim() != 4:
            return {'sample_idx': idx, 'error': 'bad feature shape'}
        B, C, H, W = feat.shape
        with torch.no_grad():
            occ = model._build_bev_occupancy(
                points, (B, 1, H, W), feat.device)
            occ_np = (occ[0, 0].detach().float().cpu().numpy() > 0.5)
            s_rms_full = _own_rms_normalized(s_hist)
            meta0 = img_metas[0] if isinstance(img_metas, (list, tuple)) \
                and len(img_metas) > 0 else {}
            gt_r1, gt_exact, n_boxes, skipped = _gt_targets(
                meta0, H, W, model.point_cloud_range)

            gt_pos = np.flatnonzero(gt_r1.reshape(-1) > 0.5)
            occ_pos = np.flatnonzero(occ_np.reshape(-1))
            rng = np.random.RandomState(1000 + int(idx))
            if len(gt_pos) > int(args.max_gt_pos):
                gt_pos = rng.choice(gt_pos, size=int(args.max_gt_pos),
                                    replace=False)
            if len(occ_pos) > int(args.max_occ_pos):
                occ_pos = rng.choice(occ_pos, size=int(args.max_occ_pos),
                                     replace=False)
            unif = rng.choice(H * W, size=min(int(args.max_unif),
                                               H * W), replace=False)
            cells = np.unique(np.concatenate([gt_pos, occ_pos, unif]))
            ii = (cells // W).astype(np.int64)
            jj = (cells % W).astype(np.int64)
            ii_t = torch.from_numpy(ii).to(feat.device)
            jj_t = torch.from_numpy(jj).to(feat.device)
            b = feat[0][:, ii_t, jj_t].transpose(0, 1).detach().float().cpu().numpy()
            s = s_hist[0][:, ii_t, jj_t].transpose(0, 1).detach().float().cpu().numpy()
            s_rms = s_rms_full[0][:, ii_t, jj_t].transpose(0, 1).detach().float().cpu().numpy()
            y_occ = occ_np.reshape(-1)[cells].astype(np.float32)
            y_gt = gt_r1.reshape(-1)[cells].astype(np.float32)
            occ_at = y_occ.copy()
            return {
                'sample_idx': int(idx),
                'H': int(H), 'W': int(W),
                'n_cells': int(len(cells)),
                'n_gt_boxes': int(n_boxes),
                'gt_boxes_skipped': int(skipped),
                'n_gt_exact_cells': int(gt_exact.sum()),
                'n_gt_r1_cells': int(gt_r1.sum()),
                'n_occ_pos_cells': int(occ_np.sum()),
                'b': b, 's_hist': s, 's_hist_rms': s_rms,
                'y_occ': y_occ, 'y_gt': y_gt, 'occ_at': occ_at,
            }

    orig_fusion_forward = fusion.forward
    orig_extract = model.extract_feat

    def fusion_forward(feat, *fargs, **fkwargs):
        if not state['active']:
            return orig_fusion_forward(feat, *fargs, **fkwargs)
        idx = state['sample_idx']
        h_prev = (fusion.h_state.detach().clone()
                  if torch.is_tensor(fusion.h_state) else None)
        z_prev = (fusion.z_state.detach().clone()
                  if torch.is_tensor(fusion.z_state) else None)
        with torch.no_grad():
            s_hist = strict_readout(h_prev, z_prev, feat)
            rec = collect_frame(
                idx, feat.detach(), s_hist.detach(),
                state['current_points'], state['current_img_metas'])
        state['records'].append(rec)
        return orig_fusion_forward(feat, *fargs, **fkwargs)

    def extract_feat(*e_args, **e_kwargs):
        feat_or_dict = e_kwargs.get(
            'feat_or_dict', e_args[4] if len(e_args) > 4 else 0)
        if int(feat_or_dict) != 1:
            return orig_extract(*e_args, **e_kwargs)
        points = e_args[0] if e_args else e_kwargs.get('points')
        img_metas = e_kwargs.get('img_metas')
        if img_metas is None and len(e_args) > 2:
            img_metas = e_args[2]
        state['current_points'] = points
        state['current_img_metas'] = img_metas
        state['active'] = True
        try:
            return orig_extract(*e_args, **e_kwargs)
        finally:
            state['active'] = False
            state['sample_idx'] += 1

    fusion.forward = fusion_forward
    model.extract_feat = extract_feat
    wrapped = MMDataParallel(model, device_ids=[0])
    loader = build_dataloader(subset, samples_per_gpu=1,
                              workers_per_gpu=2, dist=False, shuffle=False)
    t0 = time.time()
    single_gpu_test(wrapped, loader)
    elapsed = time.time() - t0
    if state['sample_idx'] != len(subset):
        raise RuntimeError('sample_idx %d != subset %d' % (
            state['sample_idx'], len(subset)))
    valid_records = [r for r in state['records'] if 'error' not in r]
    errors = [r for r in state['records'] if 'error' in r]
    metrics = evaluate_records(valid_records, alpha=float(args.alpha))
    per_frame = []
    for r in valid_records:
        per_frame.append({
            'sample_idx': r['sample_idx'],
            'n_cells': r['n_cells'],
            'n_gt_boxes': r['n_gt_boxes'],
            'gt_boxes_skipped': r['gt_boxes_skipped'],
            'n_gt_exact_cells': r['n_gt_exact_cells'],
            'n_gt_r1_cells': r['n_gt_r1_cells'],
            'n_occ_pos_cells': r['n_occ_pos_cells'],
            'n_occ_pos_sampled': int(r['y_occ'].sum()),
            'n_gt_pos_sampled': int(r['y_gt'].sum()),
            'n_gt_pos_radar_empty_sampled': int(
                ((r['y_gt'] > 0.5) & (r['occ_at'] == 0)).sum()),
        })
    report = {
        'tool': 'tools/probe_history_p0_2_targets_20261217.py',
        'config': args.config,
        'ckpt': args.ckpt,
        'config_sha256': sha256(args.config),
        'ckpt_sha256': sha256(args.ckpt),
        'frames_requested': int(args.frames),
        'load': {'missing': list(missing)[:20], 'n_missing': len(missing),
                 'unexpected': list(unexpected)[:20],
                 'n_unexpected': len(unexpected)},
        'strict_branch_definition': (
            'h_next=transition(z_prev,h_prev) [identity alignment]; '
            'mu_p=prior_mu(h_next); S_hist=output_proj(mu_p)'),
        'sampling': {
            'max_gt_pos': int(args.max_gt_pos),
            'max_occ_pos': int(args.max_occ_pos),
            'max_unif': int(args.max_unif),
        },
        'per_frame': per_frame,
        'errors': errors,
        'metrics': metrics,
        'seconds': elapsed,
    }
    del state['records']
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return report


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',
                   default=('configs/r4det/TJ4D-R4Det_official_parity_N3_18e_'
                            'rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py'))
    p.add_argument('--ckpt',
                   default=('/data/lurui/work_dirs/trunk_laca_sgcb_dkp_fwn3pkg_'
                            '18e_seed0_20261209/epoch_13.pth'))
    p.add_argument('--frames', type=int, default=16)
    p.add_argument('--max-gt-pos', type=int, default=128)
    p.add_argument('--max-occ-pos', type=int, default=128)
    p.add_argument('--max-unif', type=int, default=512)
    p.add_argument('--alpha', type=float, default=10.0)
    p.add_argument('--out', default=None)
    return p.parse_args()


def main():
    args = parse_args()
    t0 = time.time()
    report = run_probe(args)
    report['total_seconds'] = time.time() - t0
    text = json.dumps(report, indent=2, ensure_ascii=False)
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            f.write(text)
    print('[history-p0-2] DONE seconds=%.2f' % report['total_seconds'])
    print('[history-p0-2] per_frame:', json.dumps(
        report['per_frame'], ensure_ascii=False))
    print('[history-p0-2] metrics:', json.dumps(
        report['metrics'], ensure_ascii=False))


if __name__ == '__main__':
    main()
