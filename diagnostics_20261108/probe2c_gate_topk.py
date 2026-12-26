#!/usr/bin/env python
"""Probe 2c: gate statistics on the AP-relevant (top cls-score) anchors.

The probe-2 positives (assigner IoU-matched) show near-closed gates, yet the
paired eval shows a large SGCB deployment contribution. This script checks
whether the gate opens on the high-score anchors that actually survive into
detections: hooks the head's per-level cls_score and the refiner's gate, and
for the top-K anchors per class by score reports gate distribution and
|gate*delta| magnitudes.
"""
import argparse
import json

import numpy as np
import torch

import mmcv
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet.core import build_assigner
from mmdet.utils import compat_cfg, setup_multi_processes

from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataloader, build_dataset

import me_rssm.sgcb.sgcb_head as sgcb_mod

CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True)
    ap.add_argument('--checkpoint', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batches', type=int, default=40)
    ap.add_argument('--topk', type=int, default=200)
    args = ap.parse_args()

    cfg = Config.fromfile(args.config)
    project = 'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb'
    import os
    figd = os.path.join(os.path.dirname(args.out), 'figures_path_' + project)
    os.makedirs(figd, exist_ok=True)
    cfg.model.update(meta_info=dict(figures_path=figd, project_name=project))
    cfg = compat_cfg(cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained = None
    cfg.gpu_ids = [0]
    cfg.data.test.test_mode = True
    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=2,
                              dist=False, shuffle=False)
    cfg.model.train_cfg = None
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    load_checkpoint(model, args.checkpoint, map_location='cpu')
    model = MMDataParallel(model, device_ids=cfg.gpu_ids)
    model.eval()

    state = {'gate': None, 'delta': None, 'cls': None, 'anchors': None,
             'mode': None}
    orig_fwd = sgcb_mod.SGCBRefiner.forward
    orig_head_single = sgcb_mod.SGCBAnchor3DHead.forward_single

    def patched_fwd(self, head, level_feat, level_index, bbox_pred):
        out = orig_fwd(self, head, level_feat, level_index, bbox_pred)
        state['gate'] = head._sgcb_aux[level_index]['gate']
        state['anchors'] = head._sgcb_anchor_cache[1]
        state['mode'] = head._sgcb_anchor_cache[2]
        # recover delta indirectly: not stored; recompute via a second pass is
        # too heavy -- instead capture cls score here.
        return out

    def patched_head_single2(self, x, cls_logit_residual=None):
        cls_score, bbox_pred, dir_cls_preds = super(
            sgcb_mod.SGCBAnchor3DHead, self).forward_single(
                x, cls_logit_residual)
        state['cls'] = cls_score.detach()
        if self.use_sgcb and bbox_pred is not None:
            level_index = self._sgcb_level_counter
            self._sgcb_level_counter += 1
            bbox_pred = self.sgcb_refiner(self, x, level_index, bbox_pred)
        return cls_score, bbox_pred, dir_cls_preds

    sgcb_mod.SGCBRefiner.forward = patched_fwd
    sgcb_mod.SGCBAnchor3DHead.forward_single = patched_head_single2

    num_cls = len(CLASS_NAMES)
    # gate accumulators: all / top-k by score, per class
    g_all = [[] for _ in range(num_cls)]
    g_top = [[] for _ in range(num_cls)]
    d_top = [[] for _ in range(num_cls)]   # |gate*delta| L2 trans on top-k

    n_frames = 0
    for bi, data in enumerate(loader):
        if bi >= args.batches:
            break
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        gate = state['gate'].reshape(-1)             # (N,)
        cls = state['cls']                            # (1, A*C, H, W)
        anchors = state['anchors']                    # (N, 7)
        mode = state['mode']
        A = anchors.size(0) // (cls.size(2) * cls.size(3))
        cls = cls.permute(0, 2, 3, 1).reshape(-1, num_cls)     # (N, C)
        cs = cls                                       # (N, C), N = loc*A
        N = gate.size(0)
        cls_dev = (mode // 2)
        for c in range(num_cls):
            sel = (cls_dev == c)
            g_all[c].append(gate[sel].cpu().numpy())
            scores = cs[sel, c]
            k = min(args.topk, scores.numel())
            top = torch.topk(scores, k).indices.cpu().numpy()
            gsel = gate[sel][torch.as_tensor(top, device=gate.device)]
            g_top[c].append(gsel.cpu().numpy())
        n_frames += 1

    report = dict(batches=args.batches, topk=args.topk, classes={})
    for c, name in enumerate(CLASS_NAMES):
        ga = np.concatenate(g_all[c])
        gt_ = np.concatenate(g_top[c])
        report['classes'][name] = dict(
            gate_all_mean=float(ga.mean()),
            gate_topk_mean=float(gt_.mean()),
            gate_topk_frac_gt01=float((gt_ > 0.1).mean()),
            gate_topk_frac_gt03=float((gt_ > 0.3).mean()),
            gate_topk_frac_gt05=float((gt_ > 0.5).mean()),
            gate_topk_q50=float(np.percentile(gt_, 50)),
            gate_topk_q90=float(np.percentile(gt_, 90)),
        )
    with open(args.out, 'w') as fp:
        json.dump(report, fp, indent=2)
    mmcv.print_log(json.dumps(report, indent=1), 'mmdet')


if __name__ == '__main__':
    main()
