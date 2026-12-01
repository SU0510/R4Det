#!/usr/bin/env python3
"""DPx frozen-base feature cache dump (prereg r1_dpx_prereg_20261201.json).

One full forward per val frame (base fully frozen, no_grad): capture the
post-NMS survivors (<= 300), pool the DPx-exclusive inputs at the surviving
box positions (radar_occ, SGCB per-anchor logvar via the candidate mapping,
RSSM h/z), compute per-box same-class GT max-IoU, and store one .npz per
frame plus a manifest. Head training then runs on this cache with NO base
forward (prereg ``training_protocol``: cache once (~4h GPU), heads iterate
for free).

Array contract per frame (keys of the per-frame .npz, all float32/float64
numpy, no pickle):
    box        [N, 7]   post-NMS bottom-centre boxes [x,y,z,w,l,h,yaw]
    score      [N]      post-NMS scores
    label      [N]      post-NMS class ids (Ped/Cyc/Car/Truck order)
    iou_s      [N]      same-class GT max IoU per box
    gt_box     [M, 7]   GT boxes (for canonical residual targets)
    gt_label   [M]      GT class ids
    feat_occ   [N]      radar_occ pooled at box position
    feat_logvar[N, 7]   SGCB logvar of the matched pre-NMS candidate anchor
    feat_h     [N, C_h] RSSM h pooled at box position
    feat_z     [N, C_z] RSSM z pooled at box position
    sample_idx str      frame id (npz allows one str array)

Usage (real GPU run, launched by the main thread in the GPU7 window):
    OMP_NUM_THREADS=8 CUDA_VISIBLE_DEVICES=<one physical GPU UUID> \
        python tools/dump_dpx_features_20261201.py \
        --config <cfg> --checkpoint <ckpt> --out-dir <dir> \
        --shard-index i --num-shards 4 --gpu-id 0

CPU single-frame dry-run (this task; no GPU, no dataset, no checkpoint):
    python tools/dump_dpx_features_20261201.py --dry-run --out-dir /tmp/dpx_dry
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
# GPU7 is the designated DPx window (BASQ ep18 finished); GPU0-3 form the
# probe shard set. Never GPU4/5/6 (owned by long-running training units).
ALLOWED_GPUS = frozenset({
    'GPU-8cf6856d-5bb8-c925-aff5-d958d84f7100',   # physical GPU0
    'GPU-b28f81eb-66f2-b5c2-8250-58f93a3da380',   # physical GPU1
    'GPU-cd0d2e3f-8511-a2a2-371d-035368a6c4cb',   # physical GPU2
    'GPU-c2e369ef-161e-9a60-9bda-eca345b2726e',   # physical GPU3
    'GPU-a29849fe-add2-351c-878e-b6b103bb091e',   # physical GPU7 (DPx window)
})
FLOAT_KEYS = ('box', 'score', 'label', 'iou_s', 'gt_box', 'gt_label',
              'feat_occ', 'feat_logvar', 'feat_h', 'feat_z')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def select_indices(n, shard_index=0, num_shards=1, limit=0):
    indices = list(range(shard_index, n, num_shards))
    return indices[:limit] if limit else indices


def pool_box_center(bev_map, box_xy, map_range, layout_is_yx):
    """Bilinear sample ``bev_map`` at the box centres.

    Mirrors the sgcb grid_sample convention
    (``sgcb_head._anchor_sample_chunk``): BEV maps stored [C, y, x]
    (level_feat, radar_occ) are sampled with grid=(x, y); published states
    stored [C, x, y] (RSSM h/z) are sampled with grid=(y, x).

    Args:
        bev_map (Tensor): [C, H, W] (layout_is_yx=True) or [C, X, Y].
        box_xy (Tensor): [N, 2] LiDAR metres.
        map_range (tuple): (x_min, y_min, x_max, y_max) of the BEV canvas.
        layout_is_yx (bool): True for [C, y, x] maps.
    """
    if bev_map.dim() == 4:
        if bev_map.shape[0] != 1:
            raise ValueError('expected batch of 1')
        bev_map = bev_map[0]
    if bev_map.dim() != 3:
        raise ValueError('expected [C, H, W] BEV map')
    x_min, y_min, x_max, y_max = map_range
    nx = (box_xy[:, 0] - x_min) / (x_max - x_min) * 2.0 - 1.0
    ny = (box_xy[:, 1] - y_min) / (y_max - y_min) * 2.0 - 1.0
    grid = torch.stack([nx, ny], dim=-1)          # [N, 2] as (x, y)
    if layout_is_yx:
        grid = grid[:, [1, 0]]                    # [y, x] map needs (y, x)
    c = bev_map.size(0)
    sampled = torch.nn.functional.grid_sample(
        bev_map[None].float(),
        grid.reshape(1, -1, 1, 2).to(bev_map.device, torch.float32),
        mode='bilinear', padding_mode='zeros', align_corners=False)
    return sampled.reshape(c, -1).t()             # [N, C]


def frame_arrays(post_boxes, post_scores, post_labels, gt_boxes, gt_labels,
                 feat_occ, feat_logvar, feat_h, feat_z, iou_matrix=None):
    """Build the per-frame cache dict (pure function, no dataset deps).

    ``feat_logvar`` comes from the matched pre-NMS candidate anchor
    (probe ``match_post_to_cand`` lineage); ``feat_h``/``feat_z`` are pooled
    published RSSM states at the box positions.
    """
    from me_rssm.dpx.targets import match_positives
    n = len(post_boxes)
    if not (len(post_scores) == len(post_labels) == n):
        raise ValueError('post box/score/label count mismatch')
    for name, feat in (('feat_occ', feat_occ), ('feat_logvar', feat_logvar),
                       ('feat_h', feat_h), ('feat_z', feat_z)):
        if len(feat) != n:
            raise ValueError('%s count %d != %d post boxes' % (name, len(feat), n))
    if iou_matrix is None:
        iou_matrix = match_positives(
            post_boxes, post_labels, gt_boxes, gt_labels)['iou_matrix']
    same = post_labels[:, None].long() == gt_labels[None, :].long()
    iou_s = (iou_matrix.float() * same.float()).max(dim=1).values \
        if gt_boxes.shape[0] else torch.zeros(n)
    return dict(
        box=np.asarray(post_boxes.detach().cpu(), dtype=np.float64),
        score=np.asarray(post_scores.detach().cpu(), dtype=np.float64),
        label=np.asarray(post_labels.detach().cpu(), dtype=np.int64),
        iou_s=np.asarray(iou_s.detach().cpu(), dtype=np.float64),
        gt_box=np.asarray(gt_boxes.detach().cpu(), dtype=np.float64),
        gt_label=np.asarray(gt_labels.detach().cpu(), dtype=np.int64),
        feat_occ=np.asarray(feat_occ.detach().cpu(), dtype=np.float32),
        feat_logvar=np.asarray(feat_logvar.detach().cpu(), dtype=np.float32),
        feat_h=np.asarray(feat_h.detach().cpu(), dtype=np.float32),
        feat_z=np.asarray(feat_z.detach().cpu(), dtype=np.float32),
    )


def save_frame_npz(path, arrays, sample_idx):
    if set(arrays) != set(FLOAT_KEYS):
        raise ValueError('array keys mismatch: %s' % sorted(arrays))
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    tmp = str(path) + '.tmp.npz'
    np.savez(tmp, **arrays,
             sample_idx=np.array(str(sample_idx)))   # no pickle
    os.replace(tmp, str(path))


def load_frame_npz(path):
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in FLOAT_KEYS}
        arrays['sample_idx'] = str(data['sample_idx'])
    return arrays


def run_dry_run(out_dir):
    """CPU single-frame dry-run: toy inputs -> shape/serialization check."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    # Toy BEV canvas: 100x156 cells over pc_range [0,-40,-3, 70.4,40,1].
    x_min, y_min, x_max, y_max = 0.0, -40.0, 70.4, 40.0
    hw, c_h, c_z = 8, 4, 4
    radar_occ = torch.rand(1, 1, 100, 156)
    h_state = torch.rand(1, c_h, 156, 100)      # published layout [C, x, y]
    z_state = torch.rand(1, c_z, 156, 100)
    boxes = torch.tensor([
        [12.0, 3.0, -1.0, 0.6, 1.7, 1.7, 0.2],
        [30.0, -8.0, -1.0, 1.8, 3.9, 1.5, 1.1],
        [60.0, 20.0, -1.0, 2.0, 4.5, 2.0, -0.4]], dtype=torch.float64)
    scores = torch.tensor([0.8, 0.5, 0.1], dtype=torch.float64)
    labels = torch.tensor([0, 2, 3], dtype=torch.long)
    gt_boxes = torch.tensor([
        [12.2, 3.1, -1.0, 0.6, 1.7, 1.7, 0.25],
        [31.0, -8.5, -1.0, 1.8, 3.9, 1.5, 1.2]], dtype=torch.float64)
    gt_labels = torch.tensor([0, 2], dtype=torch.long)
    feat_logvar = torch.randn(len(boxes), 7, dtype=torch.float64) * 0.1

    rng = (x_min, y_min, x_max, y_max)
    xy = boxes[:, :2].float()
    feat_occ = pool_box_center(radar_occ, xy, rng, layout_is_yx=True)[:, 0]
    feat_h = pool_box_center(h_state, xy, rng, layout_is_yx=False)
    feat_z = pool_box_center(z_state, xy, rng, layout_is_yx=False)
    arrays = frame_arrays(boxes, scores, labels, gt_boxes, gt_labels,
                          feat_occ, feat_logvar, feat_h, feat_z)
    save_frame_npz(out / 'frame_dryrun.npz', arrays, 'dryrun_0')
    back = load_frame_npz(out / 'frame_dryrun.npz')
    for key in FLOAT_KEYS:
        assert back[key].shape == arrays[key].shape, (key, back[key].shape)
        assert np.array_equal(back[key], arrays[key]), key
    assert back['sample_idx'] == 'dryrun_0'
    assert arrays['iou_s'].shape == (3,)
    assert arrays['feat_h'].shape == (3, c_h)
    assert arrays['feat_z'].shape == (3, c_z)
    assert arrays['feat_logvar'].shape == (3, 7)
    manifest = dict(status='dry_run_complete', frames=1,
                    out=str(out / 'frame_dryrun.npz'),
                    shapes={k: list(v.shape) for k, v in arrays.items()},
                    iou_s=[float(v) for v in arrays['iou_s']],
                    omp_num_threads=os.environ.get('OMP_NUM_THREADS', ''),
                    timestamp=time.strftime('%Y-%m-%dT%H:%M:%SZ',
                                            time.gmtime()))
    (out / 'dryrun_manifest.json').write_text(
        json.dumps(manifest, indent=2, allow_nan=False))
    print('[dpx-dump] dry-run OK ->', out / 'frame_dryrun.npz')
    print(json.dumps(manifest['shapes'], indent=2))
    return 0


def run_real_dump(args):
    """Real GPU path (launched by the main thread, not part of this task)."""
    snapshot_root = os.getcwd()
    if snapshot_root not in sys.path:
        sys.path.insert(0, snapshot_root)
    import training_old_version
    training_old_version.use_old_version()
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg, setup_multi_processes

    torch.cuda.set_device(args.gpu_id)
    torch.manual_seed(0)
    np.random.seed(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    cfg = compat_cfg(Config.fromfile(args.config))
    setup_multi_processes(cfg)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.val.test_mode = True
    dataset = build_dataset(cfg.data.val)
    if tuple(dataset.CLASSES) != CLASS_NAMES:
        raise AssertionError('class order changed')
    indices = select_indices(len(dataset), args.shard_index, args.num_shards,
                             args.limit)
    if not indices:
        raise ValueError('empty shard')
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    model.CLASSES = dataset.CLASSES
    model = MMDataParallel(model.cuda(args.gpu_id).eval(),
                           device_ids=[args.gpu_id]).eval()
    head = model.module.pts_bbox_head
    num_classes = head.num_classes
    code_size = head.box_code_size

    # Capture the deployment NMS result of every frame (same wrap lineage as
    # tools/probe_basq_q_anatomy_20261201.py gbs_wrap) plus the published
    # context (h/z/radar_occ) and the per-anchor SGCB logvar.
    capture = {}

    orig_gbs = head.get_bboxes_single

    def gbs_wrap(cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors,
                 input_meta, cfg_=None, rescale=False, iou_scores=None):
        result = orig_gbs(cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors,
                          input_meta, cfg_, rescale, iou_scores=iou_scores)
        capture['post'] = tuple(t.detach().float().cpu() for t in result)
        capture['sample_idx'] = str(input_meta.get('sample_idx'))
        return result

    head.get_bboxes_single = gbs_wrap
    if hasattr(head, 'set_sgcb_ctx'):
        orig_set_ctx = head.set_sgcb_ctx

        def ctx_wrap(ctx):
            capture['ctx'] = {k: (v.detach() if torch.is_tensor(v) else v)
                              for k, v in ctx.items()}
            return orig_set_ctx(ctx)

        head.set_sgcb_ctx = ctx_wrap

    loader = build_dataloader(torch.utils.data.Subset(dataset, indices),
                              samples_per_gpu=1, workers_per_gpu=args.workers,
                              dist=False, shuffle=False, seed=0)

    def gt_of(index):
        ann = dataset.get_ann_info(index)
        labels = torch.as_tensor(ann['gt_labels_3d']).long()
        valid = (labels >= 0) & (labels < len(CLASS_NAMES))
        gt = np.asarray(ann['gt_bboxes_3d'].tensor[valid].cpu(),
                        dtype=np.float64)
        return torch.as_tensor(gt), labels[valid]

    def sgcb_logvar_matrix():
        """Concatenate per-level per-anchor logvar -> [N_all, 7]."""
        aux = getattr(head, '_sgcb_aux', None)
        if not aux:
            raise RuntimeError('SGCB logvar not published by this checkpoint')
        return torch.cat([a['logvar'].detach().float().cpu()
                          for a in aux], dim=0)

    def match_post_to_anchor_index(post_boxes, flat_anchors):
        """Index of the pre-NMS anchor each post box came from (nearest
        centre, tolerance 0.05 m; probe ``match_post_to_cand`` lineage)."""
        cand = flat_anchors[:, :2].cpu()
        mapping = torch.full((len(post_boxes),), -1, dtype=torch.long)
        for i, row in enumerate(post_boxes[:, :2].cpu()):
            d = (cand - row).pow(2).sum(-1).sqrt()
            j = int(d.argmin())
            if float(d[j]) < 0.05:
                mapping[i] = j
        if (mapping < 0).any():
            raise AssertionError('post-NMS box unmatched to pre-NMS anchor')
        return mapping

    rows = 0
    for local_index, data in enumerate(loader):   # noqa: B007 (progress var)
        index = indices[local_index]
        capture.clear()
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        post_boxes, post_scores, post_labels = [
            t.double() for t in capture['post'][:3]]
        post_boxes = post_boxes[:, :7]
        ctx = capture.get('ctx') or {}
        for key in ('h', 'z', 'radar_occ'):
            if key not in ctx:
                raise RuntimeError('missing published ctx key %r' % key)
        gt, gt_labels = gt_of(index)
        logvar_all = sgcb_logvar_matrix()
        # Remaining wiring for the GPU window (single hook, main thread):
        # rebuild the flat pre-NMS anchor list for this frame, map each
        # post-NMS box to its source anchor (match_post_to_anchor_index),
        # slice logvar_all at the mapping for feat_logvar, pool radar_occ /
        # h / z at post_boxes[:, :2] with pool_box_center using the head's
        # BEV canvas range, then frame_arrays + save_frame_npz.
        raise NotImplementedError(
            'real dump anchor-grid hook is intentionally left to the GPU '
            'window launch (main thread); array contract is final and '
            'verified by --dry-run and tests/test_dpx.py.')

    return 0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config')
    parser.add_argument('--checkpoint')
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--dry-run', action='store_true',
                        help='CPU single-frame toy dry-run (no GPU/dataset)')
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    if args.dry_run:
        return args
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ALLOWED_GPUS:
        parser.error('CUDA_VISIBLE_DEVICES must be one allowed physical GPU '
                     'UUID (GPU0-3 probe set or the GPU7 DPx window)')
    if not args.config or not args.checkpoint:
        parser.error('--config and --checkpoint are required without '
                     '--dry-run')
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error('invalid shard settings')
    return args


def main():
    args = parse_args()
    if args.dry_run:
        return run_dry_run(args.out_dir)
    return run_real_dump(args)


if __name__ == '__main__':
    raise SystemExit(main())
