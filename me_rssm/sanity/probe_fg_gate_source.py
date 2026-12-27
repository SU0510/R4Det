#!/usr/bin/env python3
"""P0-3: is there a deployable foreground gate, and does foreground move?

Read-only, single-GPU, no training, no AP eval.  Answers two questions the
fg-gated enhancement design depends on:

  1. GATE SOURCE QUALITY.  The FRPN proposal layers already predict a BEV
     foreground mask logit at inference time, before (former) and after
     (latter) the RSSM (R4Det.py:1317-1321/1449-1453), supervised by the GT
     rasterized mask.  We measure, cell-level over the full val set:
       - recall / precision of binarized sigmoid(logit) @ thresholds vs GT
       - soft average precision of sigmoid(logit) vs GT
     for both former and latter logits.  A gate source is usable if its
     foreground recall is high (missing fg cells cannot be enhanced).

  2. FOREGROUND DISPLACEMENT.  How much does the GT foreground move between
     consecutive frames?  Mask IoU(t, t+1), new/disappeared cell fractions,
     and per-class box displacement (rotated-BEV IoU + center distance).
     If foreground barely moves, "predict fg change" degenerates to
     "enhance current fg" and the idea should be restated.

Also: recall of the CURRENT frame's FRPN mask against the NEXT frame's GT
mask (can today's predicted mask already cover where fg will be?).

Usage:
  CUDA_VISIBLE_DEVICES=7 python me_rssm/sanity/probe_fg_gate_source.py \
    --config configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py \
    --checkpoint /data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/epoch_18.pth \
    --out /data/lurui/work_dirs/fg_gate_source_ep18_seed0_20261031/report.json

Smoke: ... --num-samples 16
"""

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path

warnings.filterwarnings('ignore')
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from me_rssm.sanity.probe_history_necessity import (  # noqa: E402
    fingerprint, sha256_file,
)
from me_rssm.sanity.fg_probe_common import (  # noqa: E402
    GTMaskCache, mask_average_precision, bev_pair_stats,
)

THRESHOLDS = (0.3, 0.5, 0.7)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--num-samples', type=int, default=0,
                        help='0 = full val set')
    parser.add_argument('--samples-per-gpu', type=int, default=2)
    parser.add_argument('--workers', type=int, default=2)
    return parser.parse_args()


class IndexSubset(torch.utils.data.Dataset):
    def __init__(self, dataset, indices):
        self.dataset = dataset
        self.indices = list(indices)
        self.CLASSES = dataset.CLASSES
        self.flag = np.zeros(len(self.indices), dtype=np.uint8)
        self.test_mode = getattr(dataset, 'test_mode', True)

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        return self.dataset[self.indices[index]]


def image_index(info):
    return int(info['image']['image_idx'])


def binarize_stats(prob, gt, threshold):
    pred = prob > threshold
    pos = int(gt.sum())
    tp = int((pred & gt).sum())
    fp = int((pred & ~gt).sum())
    fn = int((~pred & gt).sum())
    return dict(
        threshold=threshold,
        recall=(tp / pos if pos else None),
        precision=(tp / (tp + fp) if tp + fp else None),
        pred_fraction=float(pred.mean()),
        tp=tp, fp=fp, fn=fn, n_pos=pos)


def main():
    args = parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ('5', '6', '7'):
        raise SystemExit('set CUDA_VISIBLE_DEVICES to exactly one of 5,6,7')

    import training_old_version
    training_old_version.use_old_version()
    import mmcv
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    raw_cfg = Config.fromfile(args.config)
    raw_workers = raw_cfg.data.get('val', {}).get(
        'workers_per_gpu', raw_cfg.data.get('workers_per_gpu', 2))
    cfg = compat_cfg(raw_cfg)
    setup_multi_processes(cfg)
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    infos = dataset.data_infos
    total = len(dataset)
    if args.num_samples:
        step = max(1, total // args.num_samples)
        seeds = list(range(0, total, step))[:args.num_samples]
    else:
        seeds = list(range(total))
    print('[subset] %d/%d val samples' % (len(seeds), total))

    cfg.model.meta_info = dict(
        project_name=Path(args.config).stem,
        figures_path='/tmp/r4det_fg_gate_source_figures')
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    GP_MSF_NON_PERSISTENT_KEYS = frozenset({
        'cross_attention.offset_bounds',
        'cross_attention.z_refs',
        'cross_attention._pos_enc'})
    LOSS_POS_WEIGHT_KEYS = frozenset({
        'proposal_layer_former.ce_loss.pos_weight',
        'rangeview_foreground.ce_loss.pos_weight'})
    SAFE_TO_SKIP = GP_MSF_NON_PERSISTENT_KEYS | LOSS_POS_WEIGHT_KEYS
    ckpt = torch.load(args.checkpoint, map_location='cpu')
    raw_state = ckpt.get('state_dict', ckpt)
    raw_state = {('.'.join(k.split('.')[1:]) if k.startswith('module.')
                  else k): v for k, v in raw_state.items()}
    result = model.load_state_dict(raw_state, strict=False)
    if result.missing_keys:
        raise RuntimeError('missing keys: %s' % sorted(result.missing_keys))
    extra = set(result.unexpected_keys) - SAFE_TO_SKIP
    if extra:
        raise RuntimeError('unexpected keys: %s' % sorted(extra))
    model.CLASSES = dataset.CLASSES
    model.eval()
    parallel = MMDataParallel(model, device_ids=[0])
    parallel.cuda(0).eval()

    # The no2d_igdr recipe builds only the FORMER FRPN (latter requires
    # use_backward_projection, R4Det.py:565-569; train logs likewise carry
    # bev_mask_*_former only).  Gate-source quality is measured on whatever
    # the deployed recipe actually has.
    available = [name for name in ('proposal_layer_former',
                                   'proposal_layer_latter')
                 if getattr(model, name, None) is not None]
    if not available:
        raise RuntimeError(
            'no FRPN proposal layer built -- gate-source probe is '
            'meaningless without FRPN logits')

    state_sha = fingerprint(model.state_dict())
    sources = {str(Path(p).resolve()): sha256_file(p) for p in (
        args.config, args.checkpoint, __file__,
        ROOT / 'me_rssm/sanity/fg_probe_common.py',
        ROOT / 'mmdet3d/models/detectors/R4Det.py',
        ROOT / 'mmdet3d/models/fusion_layers/rssm_fusion.py')}

    masks = GTMaskCache(model, dataset)
    captured = {}          # position -> {'former': (H,W) logit, 'latter': ...}
    stash = {}
    keys_present = tuple(
        name.split('_')[-1] for name in available)  # 'former' / 'latter'

    def make_hook(key):
        def hook(_module, _inputs, output):
            stash[key] = output.detach()
            return output
        return hook

    h_former = (model.proposal_layer_former.register_forward_hook(
        make_hook('former'))
        if model.proposal_layer_former is not None else None)
    h_latter = (model.proposal_layer_latter.register_forward_hook(
        make_hook('latter'))
        if model.proposal_layer_latter is not None else None)

    seed_set = set(seeds)
    seed_pos = {idx: pos for pos, idx in enumerate(seeds)}
    loader_dataset = IndexSubset(dataset, seeds)
    loader = build_dataloader(
        loader_dataset, samples_per_gpu=args.samples_per_gpu,
        workers_per_gpu=args.workers or raw_workers, dist=False,
        shuffle=False, seed=0)
    started = time.time()
    progress = mmcv.ProgressBar(len(loader_dataset))
    batch_offset = 0
    try:
        for data in loader:
            stash.clear()
            with torch.no_grad():
                results = parallel(return_loss=False, rescale=True, **data)
            for i in range(len(results)):
                index = seeds[batch_offset + i]
                if index not in seed_set:
                    continue
                entry = {}
                for key in keys_present:
                    entry[key] = stash[key][i, 0].float().cpu()
                captured[seed_pos[index]] = entry
            batch_offset += len(results)
            progress.update(len(results))
    finally:
        if h_former is not None:
            h_former.remove()
        if h_latter is not None:
            h_latter.remove()

    if fingerprint(model.state_dict()) != state_sha:
        raise SystemExit('probe mutated model weights; aborting')

    # ---- aggregate mask-quality and displacement stats -------------------
    per_logit = {k: {t: dict(tp=0, fp=0, fn=0, n_pos=0)
                     for t in THRESHOLDS} for k in keys_present}
    ap_accum = {k: [] for k in keys_present}
    next_recall_accum = {k: [] for k in keys_present}
    iou_accum = []
    cell_accum = dict(n_union=0, n_a_new=0, n_a_gone=0, n_a_both=0, n_pairs=0)
    displacement = []
    class_names = list(dataset.CLASSES)

    for pos, index in enumerate(seeds):
        entry = captured.get(pos)
        if entry is None:
            continue
        mask_cur = masks.get(index).numpy()
        probs = {key: torch.sigmoid(entry[key]).numpy()
                 for key in keys_present}
        for key, prob in probs.items():
            for t in THRESHOLDS:
                pred = prob > t
                st = per_logit[key][t]
                st['tp'] += int((pred & mask_cur).sum())
                st['fp'] += int((pred & ~mask_cur).sum())
                st['fn'] += int((~pred & mask_cur).sum())
                st['n_pos'] += int(mask_cur.sum())
            ap = mask_average_precision(prob, mask_cur)
            if ap is not None:
                ap_accum[key].append(ap)
        if index + 1 < total and (image_index(infos[index + 1])
                                  - image_index(infos[index]) == 1):
            mask_next = masks.get(index + 1).numpy()
            inter = int((mask_cur & mask_next).sum())
            union = int((mask_cur | mask_next).sum())
            if union:
                iou_accum.append(inter / union)
            cell_accum['n_a_new'] += int((mask_next & ~mask_cur).sum())
            cell_accum['n_a_gone'] += int((mask_cur & ~mask_next).sum())
            cell_accum['n_a_both'] += inter
            cell_accum['n_union'] += union
            cell_accum['n_pairs'] += 1
            for key, prob in probs.items():
                pos_n = int(mask_next.sum())
                tp = int(((prob > 0.5) & mask_next).sum())
                if pos_n:
                    next_recall_accum[key].append(tp / pos_n)
            displacement.append(bev_pair_stats(
                dataset, model, index, index + 1,
                class_names=class_names))

    mask_quality = {}
    for key in keys_present:
        mask_quality[key] = dict(
            binarized={
                str(t): dict(
                    threshold=t,
                    recall=(st['tp'] / st['n_pos'] if st['n_pos'] else None),
                    precision=(st['tp'] / (st['tp'] + st['fp'])
                               if st['tp'] + st['fp'] else None),
                    pred_fraction=None, tp=st['tp'], fp=st['fp'],
                    fn=st['fn'], n_pos=st['n_pos'])
                for t, st in per_logit[key].items()},
            soft_ap_mean=(float(np.mean(ap_accum[key]))
                          if ap_accum[key] else None),
            soft_ap_median=(float(np.median(ap_accum[key]))
                            if ap_accum[key] else None),
            next_frame_recall_mean=(
                float(np.mean(next_recall_accum[key]))
                if next_recall_accum[key] else None),
        )

    n_pairs = cell_accum['n_pairs']
    displacement_summary = {}
    for cls in class_names:
        rows = [d[cls] for d in displacement if cls in d]
        with_boxes = [r for r in rows if r.get('n_boxes', 0) > 0
                      and 'center_disp_mean' in r]
        if not with_boxes:
            displacement_summary[cls] = dict(n_frames_with_boxes=0)
            continue
        displacement_summary[cls] = dict(
            n_frames_with_boxes=len(with_boxes),
            center_disp_mean=float(np.mean(
                [r['center_disp_mean'] for r in with_boxes])),
            center_disp_median=float(np.median(
                [r['center_disp_median'] for r in with_boxes])),
            iou_max_mean=(float(np.mean([r['iou_max_mean']
                                         for r in with_boxes]))
                          if with_boxes[0].get('iou_max_mean') is not None
                          else None))

    payload = dict(
        meta=dict(
            config=str(Path(args.config).resolve()),
            checkpoint=str(Path(args.checkpoint).resolve()),
            probe=str(Path(__file__).resolve()),
            cuda_visible_devices=visible,
            n_samples=len(seeds), n_full_val=(args.num_samples == 0),
            state_sha=state_sha, state_sha_unchanged=True,
            sources=sources, seconds=time.time() - started),
        mask_quality=mask_quality,
        gt_displacement=dict(
            mask_iou_mean=(float(np.mean(iou_accum)) if iou_accum else None),
            mask_iou_median=(float(np.median(iou_accum))
                             if iou_accum else None),
            n_pairs=n_pairs,
            cell_fractions=(
                dict(
                    a_new=cell_accum['n_a_new'] / cell_accum['n_union'],
                    a_gone=cell_accum['n_a_gone'] / cell_accum['n_union'],
                    a_both=cell_accum['n_a_both'] / cell_accum['n_union'])
                if cell_accum['n_union'] else None),
            per_class=displacement_summary),
        per_sample_displacement=displacement,
    )
    with open(out, 'w') as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)

    print('\n[P0-3 gate source] n=%d pairs=%d keys=%s'
          % (len(seeds), n_pairs, keys_present))
    for key in keys_present:
        mq = mask_quality[key]
        line = '  %-6s softAP=%s' % (
            key, _f(mq['soft_ap_mean']))
        for t, st in mq['binarized'].items():
            line += '  @%s R=%s P=%s' % (
                t, _f(st['recall']), _f(st['precision']))
        print(line + '  nextR=%s' % _f(mq['next_frame_recall_mean']))
    print('  GT mask IoU(t,t+1) mean=%s median=%s; cells a_new=%s '
          'a_gone=%s a_both=%s' % (
              _f(payload['gt_displacement']['mask_iou_mean']),
              _f(payload['gt_displacement']['mask_iou_median']),
              _f((payload['gt_displacement']['cell_fractions'] or {})
                 .get('a_new')),
              _f((payload['gt_displacement']['cell_fractions'] or {})
                 .get('a_gone')),
              _f((payload['gt_displacement']['cell_fractions'] or {})
                 .get('a_both'))))
    for cls, row in displacement_summary.items():
        print('  disp %-10s %s' % (cls, row))
    print('[json] %s' % out)
    return 0


def _f(value):
    return 'n/a' if value is None else format(value, '.4f')


if __name__ == '__main__':
    raise SystemExit(main())
