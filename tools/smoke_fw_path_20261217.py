#!/usr/bin/env python
"""FW-path regression smoke for the _FutureStateCheckpoint signature change.

The §333 补遗 5-7 rework of _FutureStateCheckpoint (frame_targets / 7 outputs)
broke _forward_future_write_impl's two apply() call sites (8-arg positional
+ 4-tuple unpack) -- caught only by manual review because the forecast smokes
all run fw-OFF configs. This smoke exercises BOTH fw consumers from the SAME
tree so the write wheel can never silently rot again:

  --config trunk n3pkg   (bptt0+fw): burn-in path  (apply site 1)
  --config fwv2ab bptt2  (bptt2+fw): folded path   (apply site 2)

Checks per sample (model.train(), depth_net.eval() to dodge the bs1 BN1d
crash, depth loss stubbed):
  F1 loss_rssm_future_write present + finite (samples with GT boxes)
  F2 loss_rssm_kl present (recon-primary entry branch -- forecast fix must
     not disturb it) and loss_rssm_recon present
  F3 total backward runs (exercises Function.backward with grad_kl=None
     filtering: fw paths consume only h_t/z_t) and transition +
     future_write_head receive gradients

Exit: 0 ALL_PASS, 1 FAIL, 2 ERROR.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.getcwd())

import torch


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--config', required=True)
    p.add_argument('--batches', type=int, default=2)
    p.add_argument('--out', required=True)
    return p.parse_args()


def main():
    args = parse_args()
    report = {'config': args.config, 'batches': []}

    from mmcv import Config
    from mmcv.parallel import DataContainer
    from mmdet3d.models import build_model
    from mmdet3d.datasets import build_dataset
    from mmcv.runner import load_checkpoint

    cfg = Config.fromfile(args.config)
    cfg.model.update(meta_info={'figures_path': '/tmp/probe_figures',
                                'project_name': 'tj4d'})
    os.makedirs('/tmp/probe_figures', exist_ok=True)
    model = build_model(cfg.model)
    if cfg.get('load_from', None):
        load_checkpoint(model, cfg.load_from, map_location='cpu',
                        strict=False)
    fusion = model.temporal_fusion
    model.cuda()
    model.train()
    # bs1 train mode crashes depth_net's BN1d ((1,33), section 210.1); its
    # BNs are irrelevant to the fw path -> eval them, keep the rest train
    # (the fw path's training-only gate reads the TOP-LEVEL module flag)
    model.depth_net.eval()

    _dev = next(model.parameters()).device

    def _stub_depth_loss(*a, **k):
        z = torch.zeros(1, device=_dev)
        return {'depth_loss_prob': z, 'depth_loss_abs': z,
                'depth_loss_sam2': z, 'depth_loss_lidar': z}

    model.depth_net.get_depth_loss = _stub_depth_loss

    def _unwrap(v):
        if isinstance(v, DataContainer):
            return v.data
        if isinstance(v, (list, tuple)):
            return [_unwrap(x) for x in v]
        if isinstance(v, dict):
            return {k: _unwrap(x) for k, x in v.items()}
        return v

    def _to_cuda(v):
        if torch.is_tensor(v):
            return v.to(_dev, non_blocking=False)
        if isinstance(v, (list, tuple)):
            return [_to_cuda(x) for x in v]
        if isinstance(v, dict):
            return {k: _to_cuda(x) for k, x in v.items()}
        return v

    def _gnorm(p):
        if p.grad is None:
            return None
        g = p.grad.detach().abs().sum().item()
        p.grad = None
        return g

    ds = build_dataset(cfg.data.train)
    N = model.seq_len

    def _flat(v):
        if isinstance(v, (list, tuple)):
            return sum(_flat(x) for x in v)
        return v.mean()

    idx = 0
    scored = 0
    while scored < args.batches and idx < len(ds):
        item = ds[idx]
        idx += 1
        data = {k: _to_cuda(_unwrap(v)) for k, v in item.items()
                if k != 'img_metas'}
        data['img_metas'] = _unwrap(item['img_metas'])
        pts_all = data['points']
        if len(pts_all) < N:
            continue
        img_b = data['img'].unsqueeze(0)
        try:
            losses = model.forward_train(
                points=[pts_all],
                img_metas=[data['img_metas']],
                img=img_b,
                gt_bboxes_3d=[data['gt_bboxes_3d']],
                gt_labels_3d=[data['gt_labels_3d']],
                gt_labels=[data['gt_labels']],
                gt_bboxes=[data['gt_bboxes']],
                gt_masks=[data['gt_masks']],
                img_depth=[data['img_depth']] if data.get('img_depth') is not None else None,
                gt_occluded=[data['gt_occluded']] if data.get('gt_occluded') is not None else None,
                gt_truncated=[data['gt_truncated']] if data.get('gt_truncated') is not None else None,
                bev_semantic_mask=data.get('bev_semantic_mask'),
                my_gt_depth=data.get('my_gt_depth'))
        except Exception as e:  # noqa: BLE001
            report['batches'].append({'error': repr(e)[:300]})
            break
        fw = losses.get('loss_rssm_future_write')
        if fw is None or float(fw) == 0.0:
            # no valid write edges for this sample -> constant-0 loss, the
            # fw head legitimately receives no gradient; keep scanning for
            # a sample with an active write objective
            continue
        kl = losses.get('loss_rssm_kl')
        rec = {'future_write': float(fw),
               'fw_finite': bool(torch.isfinite(fw).item()),
               'kl_present': kl is not None,
               'kl_value': None if kl is None else float(kl),
               'recon_present': losses.get('loss_rssm_recon') is not None}
        rec['F1'] = rec['fw_finite']
        rec['F2'] = rec['kl_present'] and rec['recon_present']
        total = sum(_flat(v) for k, v in losses.items() if 'loss' in k)
        total.backward()
        rec['grad_transition'] = _gnorm(fusion.transition.candidate_conv.weight)
        rec['grad_fw_head'] = _gnorm(fusion.future_write_head.net[-1].weight)
        rec['F3'] = all(g is not None and g > 0 for g in
                        (rec['grad_transition'], rec['grad_fw_head']))
        rec['pass'] = rec['F1'] and rec['F2'] and rec['F3']
        report['batches'].append(rec)
        scored += 1

    report['batches_scored'] = scored
    ok = scored >= 1 and all(b.get('pass') for b in report['batches'])
    report['verdict'] = 'ALL_PASS' if ok else 'FAIL'
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(report, f, indent=2)
    print(json.dumps({k: report.get(k) for k in
                      ('verdict', 'batches_scored', 'batches')},
                     indent=2, default=str))
    print(f"written: {args.out}")
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
