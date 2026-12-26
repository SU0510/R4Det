#!/usr/bin/env python
"""Post-analysis for probe4: reads probe4_error_decomp.json + probe4_matched.npz
and writes probe4_error_decomp.md.

Adds two clearly-labelled SUPPLEMENTARY readings on top of the pre-registered
protocol (protocol itself unchanged):
1. Convention-normalized residuals: in this repo the dataloader GT tensor is
   (cx, cy, cz, l, w, h, yaw_g) (yaw_g = heading - pi/2 baked in by the
   CAM->LIDAR mapping) while the head output is the standard mmdet3d
   (cx, cy, cz, w, l, h, yaw).  The two parameterizations describe the same
   physical box, so raw w/l/yaw residuals are dominated by a constant
   convention offset.  We normalize GT to the head convention via
   (w=gt[4], l=gt[3], yaw=wrap(gt[6]+pi/2)) and recompute residuals;
   normalized yaw residual is wrapped to [-pi/2, pi/2] (box pi-symmetry).
2. Corner-chamfer distance per matched pair (after centre alignment) as a
   parameterization-free geometric error check.
"""
import json
import sys

import numpy as np
import torch

sys.path.insert(0, '/data/lurui/source/r4det_laca_sgcb_20261105')
from mmdet3d.core.bbox.structures.lidar_box3d import LiDARInstance3DBoxes  # noqa

CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
DIM_NAMES = ['cx', 'cy', 'cz', 'w', 'l', 'h', 'yaw']


def wrap(d):
    return (d + np.pi) % (2 * np.pi) - np.pi


def corner_chamfer(p7, g7):
    pb = LiDARInstance3DBoxes(torch.from_numpy(p7[None]).float())
    gb = LiDARInstance3DBoxes(torch.from_numpy(g7[None]).float())
    pc = pb.corners[0].numpy() + (g7[:3] - p7[:3])
    gc = gb.corners[0].numpy()
    d1 = np.sqrt(((pc[:, None, :] - gc[None, :, :]) ** 2).sum(-1))
    return 0.5 * (d1.min(1).mean() + d1.min(0).mean())


def main(out_dir):
    with open(f'{out_dir}/probe4_error_decomp.json') as fp:
        rep = json.load(fp)
    matched = np.load(f'{out_dir}/probe4_matched.npz')

    lines = []
    A = lines.append
    A('# Probe 4: per-class 7-dim error decomposition, oracle-IoU group split')
    A('')
    A(f"- checkpoint: `{rep['checkpoint']}`")
    A(f"- config: `{rep['config']}` (v1 SGCB ON = deployment system)")
    A(f"- frames: {rep['frames']}, forward elapsed {rep['elapsed_sec']} s")
    A(f"- matching: {rep['matching']}")
    A(f"- IoU definition: {rep['iou_def']}")
    A(f"- dim order (this repo LiDARInstance3DBoxes): "
      f"(cx, cy, cz, w, l, h, yaw); BEV group dims {rep['bev_dims']} = "
      f"{{cx,cy,l,w,yaw}}, height group dims {rep['h_dims']} = {{cz,h}}")
    A('- eval marker (same snapshot, same config+checkpoint arm): '
      '`diagnostics_20261108/probe1_eval_on_arm.log` line 3617: '
      '`USING EVAL TOOLS OF TJ4D DATASET`; TJ4D eval tools verified in place '
      '(TJ4D-eval.py == mmdet3d/core/evaluation/kitti_utils/eval.py, '
      'TJ4D-kitti_dataset.py == mmdet3d/datasets/kitti_dataset.py).')
    A('- GPU4: start 7 MiB (probe4_error_decomp_gpu_start.txt), end see '
      'probe4_error_decomp_gpu_end.txt; anomaly detection explicitly off '
      '(torch.autograd.set_detect_anomaly(False)).')
    A('')
    A('## Parameterization note (affects reading of w/l/yaw residuals only)')
    A('')
    A('The dataloader GT tensor is (cx,cy,cz,**l,w**,h,yaw_g) — the '
      'CAM(l,h,w)->LIDAR mapping bakes a -pi/2 yaw offset and puts length in '
      'dim 3 — while the head/NMS output is the standard mmdet3d '
      '(cx,cy,cz,**w,l**,h,yaw). Verified empirically: matched-pair '
      'corner-chamfer after centre alignment is ~0.1-0.3 m (smoke + full '
      'data below), i.e. the two describe nearly the same physical box, so '
      'the rotated 3D IoU (and all oracle replacements, which are evaluated '
      'under one fixed interpretation) are geometrically valid. Raw w/l/yaw '
      'residuals contain a constant convention offset; the '
      'convention-normalized residuals below are the model-error readings.')
    A('')

    A('## Core table (pre-registered protocol)')
    A('')
    A('| class | n_GT | n_matched | match rate | raw IoU | oracle_height IoU | '
      'oracle_bev IoU | sanity(all7) | headroom H | headroom BEV | '
      'HR BEV / HR H |')
    A('|---|---|---|---|---|---|---|---|---|---|---|')
    for cn in CLASS_NAMES:
        c = rep['classes'][cn]
        if not c['n_matched']:
            A(f"| {cn} | {c['n_gt_total']} | 0 | 0 | - | - | - | - | - | - | - |")
            continue
        i = c['iou']
        A(f"| {cn} | {c['n_gt_total']} | {c['n_matched']} | "
          f"{c['match_rate']:.3f} | {i['raw_mean']:.3f} | "
          f"{i['oracle_height_mean']:.3f} | {i['oracle_bev_mean']:.3f} | "
          f"{i['sanity_all_mean']:.3f} | {i['headroom_height']:+.3f} | "
          f"{i['headroom_bev']:+.3f} | "
          f"{i['headroom_ratio_bev_over_height']:.2f}x |")
    A('')

    for cn in CLASS_NAMES:
        c = rep['classes'][cn]
        A(f'## {cn} (n_GT={c["n_gt_total"]}, n_matched={c["n_matched"]}, '
          f'n_pred_reused_by_2plus_GT={c["n_pred_reused"]})')
        A('')
        if not c['n_matched']:
            A('(no matched pairs)')
            A('')
            continue
        A('### Raw residuals |pred-GT| (pre-registered; w/l/yaw contain the '
          'convention offset)')
        A('')
        A('| dim | abs mean | abs median | abs P90 | bias mean |')
        A('|---|---|---|---|---|')
        for dn in DIM_NAMES:
            r = c['residuals'][dn]
            A(f"| {dn} | {r['abs_mean']:.3f} | {r['abs_median']:.3f} | "
              f"{r['abs_p90']:.3f} | {r['bias_mean']:+.3f} |")
        A('')
        # supplementary: normalized residuals + chamfer
        p = matched[f'{cn}_pred7']
        g = matched[f'{cn}_gt7']
        gn = g.copy()
        gn[:, 3] = g[:, 4]
        gn[:, 4] = g[:, 3]
        gn[:, 6] = wrap(g[:, 6] + np.pi / 2)
        resn = p - gn
        resn[:, 6] = wrap(resn[:, 6])
        resn[:, 6] = (resn[:, 6] + np.pi / 2) % np.pi - np.pi / 2
        ch = np.array([corner_chamfer(p[k], g[k]) for k in range(len(p))])
        A('### Supplementary: convention-normalized residuals + corner chamfer')
        A('')
        A('| dim | norm abs mean | norm abs median | norm abs P90 | '
          'norm bias mean |')
        A('|---|---|---|---|---|')
        for d, dn in enumerate(DIM_NAMES):
            A(f"| {dn} | {np.abs(resn[:, d]).mean():.3f} | "
              f"{np.median(np.abs(resn[:, d])):.3f} | "
              f"{np.percentile(np.abs(resn[:, d]), 90):.3f} | "
              f"{resn[:, d].mean():+.3f} |")
        A('')
        A(f'corner chamfer after centre alignment: mean {ch.mean():.3f} m, '
          f'median {np.median(ch):.3f} m, P90 {np.percentile(ch, 90):.3f} m '
          '(parameterization-free geometric error).')
        A('')

    with open(f'{out_dir}/probe4_error_decomp.md', 'w') as fp:
        fp.write('\n'.join(lines))
    print(f'wrote {out_dir}/probe4_error_decomp.md')


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else
         '/data/lurui/source/r4det_laca_sgcb_20261105/'
         'diagnostics_20261108/probe4_error_decomp')
