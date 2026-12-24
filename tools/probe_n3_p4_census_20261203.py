"""P4-n3 (2026-12-03): existence-semantics negative census on the writeback
tree's train data pipeline.

Why standalone: the writeback tree's me_rssm.future_write was rewritten for
the median-split objective (no build_future_write_target), and n3's training
log pos/neg ~50/50 is a constructive artifact of median-split labeling, not a
data-regime fact (§262.5 correction).  To answer "what would the write-side
negative census look like on this data if existence labels were used" (the
revival intelligence for this line), we combine:
  - existence builder: laca tree's me_rssm.future_write (v1 semantics,
    match_dist from the n3 config)
  - dataset pipeline: writeback tree's n3 config (data.train.dataset)
Pure CPU; same mode taxonomy as v1 P4 (near_edge / occluded_ge2 /
truncated_ge08 / true_disappear).
"""
import argparse
import json
import time

import numpy as np
import torch

CLASS_NAMES = ['Pedestrian', 'Cyclist', 'Car', 'Truck']
BOUNDARY_M = 3.0
OCCLUDED_THR = 2
TRUNCATED_THR = 0.8


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--laca-root', default='/data/lurui/source/r4det_laca_sgcb_20261105')
    ap.add_argument('--wb-root', default='/data/lurui/source/r4det_e271dbe_writeback_20261113')
    ap.add_argument('--n3-config', default='/data/lurui/source/r4det_e271dbe_writeback_20261113/'
                    'configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_future_write_n3.py')
    ap.add_argument('--out', default='/home/lurui/workspace/R4Det/docs/'
                    'evidence/fw_v1_autopsy_20261202/n3_p4_readings.json')
    ap.add_argument('--max-pairs', type=int, default=0, help='0 = full')
    args = ap.parse_args()

    import sys
    for p in (args.laca_root, args.laca_root + '/tools'):
        if p not in sys.path:
            sys.path.insert(0, p)
    import training_old_version
    training_old_version.use_old_version()
    import me_rssm.future_write as fw_laca
    from mmcv import Config
    from mmdet3d.datasets import build_dataset

    cfg = Config.fromfile(args.n3_config)
    ds_cfg = cfg.data.train.dataset
    dataset = build_dataset(ds_cfg)
    infos = dataset.data_infos
    pc_range = list(cfg.get('point_cloud_range',
                            [0, -39.68, -4, 69.12, 39.68, 2]))
    x_min, y_min, _, x_max, y_max, _ = pc_range
    match_dist = 2.0
    if cfg.model.get('temporal_fusion') is not None:
        match_dist = float(cfg.model.temporal_fusion.get(
            'future_write_match_dist', 2.0))

    def in_range(xy):
        return ((xy[:, 0] >= x_min) & (xy[:, 0] <= x_max) &
                (xy[:, 1] >= y_min) & (xy[:, 1] <= y_max))

    pos_count = {c: 0 for c in CLASS_NAMES}
    matrix = {m: {c: 0 for c in CLASS_NAMES} for m in
              ('near_range_edge', 'occluded_ge2', 'truncated_ge08',
               'flags_unknown', 'true_disappear')}
    n_pairs = n_ann_mismatch = 0
    total_neg = 0
    t0 = time.time()

    for i in range(1, len(infos)):
        if args.max_pairs and n_pairs >= args.max_pairs:
            break
        pa = dataset.get_ann_info(i - 1)
        ca = dataset.get_ann_info(i)
        if len(pa['gt_labels_3d']) != len(pa['gt_bboxes_3d']) or \
                len(ca['gt_labels_3d']) != len(ca['gt_bboxes_3d']):
            n_ann_mismatch += 1
            continue
        pb = pa['gt_bboxes_3d'].tensor.cpu()
        pl = torch.as_tensor(np.asarray(pa['gt_labels_3d'])).long()
        cb = ca['gt_bboxes_3d'].tensor.cpu()
        cl = torch.as_tensor(np.asarray(ca['gt_labels_3d'])).long()
        tgt = fw_laca.build_future_write_target(
            pb, pl, cb, cl, None, pc_range, match_dist=match_dist,
            radar_zero_only=False, device='cpu')
        n_pairs += 1
        keep = ((pl >= 0).numpy()) & in_range(pb[:, :2].numpy())
        if keep.sum() == 0 or int(keep.sum()) != int(tgt['labels'].numel()):
            continue
        labs = tgt['labels'].numpy()
        cls_arr = pl.numpy()[keep]
        centers = pb[keep][:, :2].numpy()
        fl = infos[i - 1].get('annos') or {}
        names = np.asarray(fl.get('name', []))
        nd = names != 'DontCare'
        occ = np.asarray(fl.get('occluded', []))[nd]
        trn = np.asarray(fl.get('truncated', []))[nd]
        if len(occ) != len(pl) or len(trn) != len(pl):
            occ2 = np.full(int(keep.sum()), np.nan)
            trn2 = np.full(int(keep.sum()), np.nan)
        else:
            occ2, trn2 = occ[keep], trn[keep]
        near_edge = ((centers[:, 0] <= x_min + BOUNDARY_M) |
                     (centers[:, 0] >= x_max - BOUNDARY_M) |
                     (centers[:, 1] <= y_min + BOUNDARY_M) |
                     (centers[:, 1] >= y_max - BOUNDARY_M))
        for k in range(len(labs)):
            ci = int(cls_arr[k])
            if ci < 0 or ci >= len(CLASS_NAMES):
                continue
            name = CLASS_NAMES[ci]
            if labs[k] >= 0.5:
                pos_count[name] += 1
                continue
            total_neg += 1
            is_edge = bool(near_edge[k])
            is_occ = bool(occ2[k] >= OCCLUDED_THR) \
                if np.isfinite(occ2[k]) else False
            is_trn = bool(trn2[k] >= TRUNCATED_THR) \
                if np.isfinite(trn2[k]) else False
            if is_edge:
                matrix['near_range_edge'][name] += 1
            elif not (np.isfinite(occ2[k]) and np.isfinite(trn2[k])):
                matrix['flags_unknown'][name] += 1
            elif is_occ:
                matrix['occluded_ge2'][name] += 1
            elif is_trn:
                matrix['truncated_ge08'][name] += 1
            else:
                matrix['true_disappear'][name] += 1
        if n_pairs % 500 == 0:
            print(f'[P4-n3] {n_pairs} pairs, {total_neg} neg, '
                  f'{time.time()-t0:.0f}s', flush=True)

    reading = dict(
        schema='fw_v1_autopsy_p4n3_v1', probe='P4n3_writeback_existence_census',
        generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        builder='laca me_rssm.future_write.build_future_write_target '
                '(existence semantics) on writeback-tree data pipeline',
        n3_config=args.n3_config, match_dist=match_dist,
        n_pairs=n_pairs,
        n_ann_box_label_mismatch_skipped=int(n_ann_mismatch),
        n_neg=int(total_neg), pos_per_class=pos_count,
        neg_mode_x_class=matrix, elapsed_sec=round(time.time() - t0, 1),
        note='existence-semantics census for line-revival intelligence; '
             'n3 actual objective is median-split residual (§264.1) whose '
             'labels are matched pairs only')
    with open(args.out, 'w') as fh:
        json.dump(reading, fh, indent=2, sort_keys=True)
    print('[P4-n3]', json.dumps(dict(n_pairs=n_pairs, n_neg=total_neg)),
          flush=True)


if __name__ == '__main__':
    main()
