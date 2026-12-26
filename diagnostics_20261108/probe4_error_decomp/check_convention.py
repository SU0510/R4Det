#!/usr/bin/env python
"""Quick check (3 batches): compare pre-SGCB decoded boxes (anchor+decode)
and final NMS'd results against dataloader GT in tensor space, to locate the
observed (w,l)+yaw-pi/2 parameterization offset. Diagnostic only."""
import sys
import numpy as np
import torch

import mmcv
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet.utils import compat_cfg, setup_multi_processes
from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataloader, build_dataset

import me_rssm.sgcb.sgcb_head as sgcb_mod

CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']


def wrap(d):
    return (d + np.pi) % (2 * np.pi) - np.pi


def main():
    cfg = Config.fromfile(sys.argv[1])
    cfg.model.update(meta_info=dict(figures_path='/tmp/p4chk',
                                    project_name='tj4d_p4chk'))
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
    load_checkpoint(model, sys.argv[2], map_location='cpu')
    model = MMDataParallel(model, device_ids=cfg.gpu_ids)
    model.eval()

    orig_fwd = sgcb_mod.SGCBRefiner.forward
    state = {'pre': None}

    def patched_fwd(self, head, level_feat, level_index, bbox_pred, **kw):
        out = orig_fwd(self, head, level_feat, level_index, bbox_pred, **kw)
        state['pre'] = bbox_pred.detach()
        return out

    sgcb_mod.SGCBRefiner.forward = patched_fwd
    try:
        for bi, data in enumerate(loader):
            if bi >= 3:
                break
            with torch.no_grad():
                results = model(return_loss=False, rescale=True, **data)
            gt = data['gt_bboxes_3d'].data[0][0][-1]
            gl = data['gt_labels_3d'].data[0][0][-1]
            gt7 = gt.tensor.cuda().float()
            # rebuild pre-SGCB decode: need head + anchors; reuse refiner path
            r0 = results[0]['pts_bbox']
            final = r0['boxes_3d'].tensor.cpu().numpy()
            flab = r0['labels_3d'].cpu().numpy()
            fscore = r0['scores_3d'].cpu().numpy()
            gt7n = gt7.cpu().numpy()
            gln = gl.cpu().numpy()
            print(f'--- batch {bi}: GT counts {np.bincount(gln, minlength=4)}')
            for c, cn in enumerate(CLASS_NAMES):
                gm = gln == c
                fm = flab == c
                if not gm.any() or not fm.any():
                    continue
                # nearest final pred per GT by center distance
                for j in np.where(gm)[0]:
                    d2 = ((final[fm][:, :2] - gt7n[j, :2]) ** 2).sum(1)
                    i = np.argmin(d2)
                    p = final[fm][i]
                    yr = wrap(p[6] - gt7n[j, 6])
                    print(f'{cn} gt(w,l)=({gt7n[j,3]:.2f},{gt7n[j,4]:.2f}) '
                          f'final(w,l)=({p[3]:.2f},{p[4]:.2f}) '
                          f'yaw_res={yr:+.2f} ctr_d={np.sqrt(d2[i]):.2f} '
                          f'score={fscore[fm][i]:.2f}')
    finally:
        sgcb_mod.SGCBRefiner.forward = orig_fwd


if __name__ == '__main__':
    main()
