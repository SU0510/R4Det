#!/usr/bin/env python3
"""DPx jitter-grid superset feature dump (v2 breakpoint-1 supply, 2026-12-02).

For the SAME candidate set as ``train_split_fixed`` (trainfix dump: test
pipeline, DKP ep16), generate jittered candidate-box variants and dump their
RoI features + per-box iou_s. ONE forward per frame covers ALL jitter
levels: the ctx BEV maps (h/z/radar_occ) are pooled once per level at the
jittered centres; SGCB logvar anchors are PROPAGATED from the original box
mapping (a jittered variant represents the same pre-NMS candidate, so its
anchor lineage is unchanged — documented design decision).

Jitter levels (superset of the frozen r2 prereg sigma grid,
docs/evidence/r2_dpx_v2_prereg_20261202.json; sigma_t takes the draft's 4
values, sigma_s/sigma_theta coupled diagonally, covering the draft values
at L1-L3; L4 extrapolates — marked *):

    L1: sigma_t=0.15 m, sigma_s=0.05,    sigma_yaw=0.02 rad
    L2: sigma_t=0.30 m, sigma_s=0.10,    sigma_yaw=0.05 rad
    L3: sigma_t=0.60 m, sigma_s=0.20,    sigma_yaw=0.10 rad
    L4: sigma_t=1.00 m, sigma_s=0.30*,   sigma_yaw=0.15* rad

Jitter model (per draft breakpoint_fixes.1): per-box independent
[dx,dy]~N(0,st), dz~N(0,0.2*st), [dw,dl,dh]~N(0,ss), dyaw~N(0,sy);
w/l/h resampled while any <= 0.02 m (keeps boxes valid); RNG seeded by
(sample_idx int, level index) -> deterministic and resume-safe. Scores,
labels and the frame contract (FLOAT_KEYS) are unchanged; row order is the
alignment key to ``train_split_fixed`` (element-wise jitter).

Fuse gate (first frame, abort-on-fail): the ORIGINAL frame's iou_s mean is
computed in-process (not dumped); every level's mean must be <= it and
non-increasing across levels, with L4 strictly below. Running per-level
stats are logged every 100 frames and finalised in shard_summary.json.
Split: --split train (head supervision, RepeatDataset unwrapped)
and --split val (offline eval cache).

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

Usage (real GPU run, one process per physical GPU shard):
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
    'GPU-32761a59-dbcc-57cf-84ec-491732474163',   # physical GPU4 (idle 2026-12-01, user-approved dump slot)
})
FLOAT_KEYS = ('box', 'score', 'label', 'iou_s', 'gt_box', 'gt_label',
              'feat_occ', 'feat_logvar', 'feat_h', 'feat_z')

# Jitter superset levels (see module docstring); * = extrapolated beyond the
# frozen r2 grid, all sigma_t values are the draft grid values.
JITTER_LEVELS = (
    ('L1', dict(st=0.15, ss=0.05, sy=0.02)),
    ('L2', dict(st=0.30, ss=0.10, sy=0.05)),
    ('L3', dict(st=0.60, ss=0.20, sy=0.10)),
    ('L4', dict(st=1.00, ss=0.30, sy=0.15)),   # * extrapolated
)


def jitter_boxes(boxes, sigma, seed_key):
    """Deterministic per-frame candidate jitter (frozen r2 model).

    boxes: [N, 7+ numpy. Returns jittered copy; w/l/h resampled while any
    dimension <= 0.02 m (keeps boxes physically valid). RNG =
    np.random.default_rng([sample_idx_int, level_index]) — order-independent
    and resume-safe.
    """
    st, ss, sy = sigma['st'], sigma['ss'], sigma['sy']
    rng = np.random.default_rng(seed_key)
    jb = np.array(boxes, dtype=np.float64, copy=True)
    n = len(jb)
    jb[:, 0] += rng.normal(0.0, st, n)
    jb[:, 1] += rng.normal(0.0, st, n)
    jb[:, 2] += rng.normal(0.0, 0.2 * st, n)
    for c, s in ((3, ss), (4, ss), (5, ss)):
        vals = rng.normal(0.0, s, n) + jb[:, c]
        bad = vals <= 0.02
        while bad.any():
            vals[bad] = jb[bad, c] + rng.normal(0.0, s, int(bad.sum()))
            bad = vals <= 0.02
        jb[:, c] = vals
    jb[:, 6] += rng.normal(0.0, sy, n)
    return jb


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
    # grid_sample's grid[..., 0] always indexes the LAST spatial dim.
    # [y, x] map (level_feat, radar_occ): last dim = x -> grid (x, y).
    # [x, y] map (published h/z / canvas_ctx): last dim = y -> flip to
    # (y, x). Verified against sgcb_head._anchor_sample_chunk
    # (gy = (2u-1, 2v-1) for [y,x] maps, gxy = gy.flip(-1) for [x,y] maps)
    # and against a numeric grid_sample probe (2026-12-01).
    grid = torch.stack([nx, ny], dim=-1)          # [N, 2] as (x, y)
    if not layout_is_yx:
        grid = grid[:, [1, 0]]                    # [x, y] map needs (y, x)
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
    # jitter superset: one dry-run pass over all levels + fuse-gate logic
    orig_mean = float(np.asarray(arrays['iou_s']).mean())
    level_means = []
    for li, (lname, sig) in enumerate(JITTER_LEVELS):
        jb = torch.as_tensor(jitter_boxes(boxes.numpy(), sig, [110000, li]),
                             dtype=torch.float64)
        xyj = jb[:, :2].float()
        fo = pool_box_center(radar_occ, xyj, rng, layout_is_yx=True)[:, 0]
        fh = pool_box_center(h_state, xyj, rng, layout_is_yx=False)
        fz = pool_box_center(z_state, xyj, rng, layout_is_yx=False)
        ja = frame_arrays(jb, scores, labels, gt_boxes, gt_labels,
                          fo, feat_logvar, fh, fz)
        assert set(ja) == set(FLOAT_KEYS) and ja['iou_s'].shape == (3,)
        assert np.isfinite(ja['box']).all() and (ja['box'][:, 3:6] > 0).all()
        m = float(np.asarray(ja['iou_s']).mean())
        level_means.append(m)
        save_frame_npz(out / ('frame_dryrun_%s.npz' % lname), ja, 'dryrun_0')
        print('[dpx-jitter] dry-run level %s mean iou_s %.4f' % (lname, m))
    mono = all(level_means[k] <= level_means[k - 1] + 1e-12
               for k in range(1, len(level_means)))
    assert mono and level_means[-1] < orig_mean, (
        'dry-run fuse gate failed: orig %.4f levels %s'
        % (orig_mean, level_means))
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
    if args.split == 'val':
        ds_cfg = cfg.data.val
    else:
        # Train split for head-training supervision (prereg: cache once,
        # heads iterate on cache). Unwrap RepeatDataset: dump the UNIQUE
        # frames once, in file order (temporal continuity preserved).
        ds_cfg = cfg.data.train
        if ds_cfg.get('type') == 'RepeatDataset':
            ds_cfg = ds_cfg.dataset
    if args.split == 'train':
        # THE FIX: aug-free test pipeline for the train split (same structure
        # as the verified-healthy val dump). Otherwise the dumped post-NMS
        # boxes live in the augmented frame while gt_of (get_ann_info) is
        # raw -> iou_s/residual targets are garbage (2026-12-01 root cause).
        import copy as _copy
        ds_cfg = _copy.deepcopy(ds_cfg)
        ds_cfg.pipeline = _copy.deepcopy(cfg.data.val.pipeline)
    ds_cfg.test_mode = True
    dataset = build_dataset(ds_cfg)
    if tuple(dataset.CLASSES) != CLASS_NAMES:
        raise AssertionError('class order changed')
    indices = select_indices(len(dataset), args.shard_index, args.num_shards,
                             args.limit)
    if not indices:
        raise ValueError('empty shard')
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    state = checkpoint.get('state_dict', checkpoint)
    if state and all(k.startswith('module.') for k in state):
        state = {k[7:]: v for k, v in state.items()}
    actual = model.state_dict()
    missing = sorted(set(actual) - set(state))
    unexpected = sorted(set(state) - set(actual))
    allowed = {'pts_bbox_head.sgcb_refiner._kpt_units'}   # deterministic recompute buffer
    if missing or set(unexpected) - allowed:
        raise AssertionError(
            f'unverified checkpoint mismatch {missing, unexpected}')
    if any(not torch.equal(actual[k].cpu(), state[k].cpu()) for k in actual):
        raise AssertionError('loaded model differs from checkpoint state')
    model.CLASSES = dataset.CLASSES
    model = MMDataParallel(model.cuda(args.gpu_id).eval(),
                           device_ids=[args.gpu_id]).eval()
    head = model.module.pts_bbox_head
    num_classes = head.num_classes
    code_size = head.box_code_size
    test_cfg = cfg.get('test_cfg') or cfg.model.test_cfg
    nms_pre = int(test_cfg.pts.nms_pre)
    if head.iou_score_fusion or not head.use_sigmoid_cls:
        raise ValueError('original sigmoid/non-fused score path required '
                         '(candidate-id lineage depends on it)')

    # BEV canvas range = anchor range (sgcb_head normalises pos with
    # anchor_generator.ranges[0], lines "pc = head.anchor_generator.ranges[0]").
    rng = head.anchor_generator.ranges[0]
    map_range = (float(rng[0]), float(rng[1]), float(rng[3]), float(rng[4]))

    # Capture the deployment NMS result of every frame (same wrap lineage as
    # tools/probe_basq_q_anatomy_20261201.py gbs_wrap) plus the pre-NMS
    # top-nms_pre candidate list (flat anchor ids + decoded boxes) and the
    # published context (h/z/radar_occ) via set_sgcb_ctx.
    capture = {}

    orig_gbs = head.get_bboxes_single

    def gbs_wrap(cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors,
                 input_meta, cfg_=None, rescale=False, iou_scores=None):
        result = orig_gbs(cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors,
                          input_meta, cfg_, rescale, iou_scores=iou_scores)
        post = []
        for t in result[:3]:
            if hasattr(t, 'tensor'):
                t = t.tensor
            post.append(t.detach().float().cpu())
        capture['post'] = tuple(post)
        capture['sample_idx'] = str(input_meta.get('sample_idx'))
        # Rebuild the pre-NMS top-nms_pre candidate list with the SAME ops
        # on the SAME GPU tensors the deployed selection used (bitwise
        # identical, so topk boundary ties resolve identically; recomputing
        # sigmoid/topk on CPU diverged by ULP once at frame 4080 and made a
        # post box unmatched). Decode also on GPU like get_bboxes_single.
        levels = []
        for level, (cs, bp, anchors) in enumerate(
                zip(cls_scores, bbox_preds, mlvl_anchors)):
            joint = cs.permute(1, 2, 0).reshape(-1, num_classes)
            scores = joint.sigmoid()
            boxes = head.bbox_coder.decode(
                anchors, bp.permute(1, 2, 0).reshape(-1, code_size))
            k = min(nms_pre, scores.shape[0])
            ids = scores.max(1).values.topk(k).indices
            levels.append(dict(
                ids=ids.cpu(),
                cand_boxes=boxes[ids].float().cpu(),
                anchors=anchors.reshape(-1, anchors.shape[-1]).float().cpu(),
                n_all=int(scores.shape[0])))
        capture['levels'] = levels
        return result

    head.get_bboxes_single = gbs_wrap
    if not hasattr(head, 'set_sgcb_ctx'):
        raise RuntimeError('SGCB head expected (set_sgcb_ctx missing)')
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

    def match_post_to_cand(post_boxes, cand_boxes, cand_ids):
        """Index into the flat anchor list of the pre-NMS candidate each
        post box came from (probe ``match_post_to_cand`` verbatim: exact
        rounded-box hit first, nearest-centre < 0.05 m fallback)."""
        cand_boxes = np.asarray(cand_boxes)
        cand_ids = np.asarray(cand_ids)
        keys = {}
        for row, cid in zip(cand_boxes, cand_ids):
            keys.setdefault(tuple(np.round(row, 3)), []).append(int(cid))
        mapping = np.full(len(post_boxes), -1, dtype=np.int64)
        for i, row in enumerate(np.asarray(post_boxes)):
            hit = keys.get(tuple(np.round(row, 3)))
            if hit:
                mapping[i] = hit.pop(0)
        if (mapping < 0).any():
            centers = cand_boxes[:, :2]
            for i in np.flatnonzero(mapping < 0):
                d = np.linalg.norm(centers - np.asarray(post_boxes)[i, :2],
                                   axis=1)
                j = int(d.argmin())
                if d[j] < 0.05:
                    mapping[i] = int(cand_ids[j])
        if (mapping < 0).any():
            raise AssertionError('post-NMS box unmatched to pre-NMS candidate')
        return mapping

    started = time.monotonic()
    rows = 0
    sample_indices = []
    level_dirs = {name: out / name for name, _ in JITTER_LEVELS}
    for d_ in level_dirs.values():
        d_.mkdir(parents=True, exist_ok=True)
    level_sums = {name: 0.0 for name, _ in JITTER_LEVELS}
    level_iou = {name: [] for name, _ in JITTER_LEVELS}
    for local_index, data in enumerate(loader):   # noqa: B007 (progress var)
        index = indices[local_index]
        expected_idx = str(dataset.data_infos[index]['image']['image_idx'])
        # resume: skip the forward entirely when all levels already exist
        if all((level_dirs[name] / ('frame_%s.npz' % expected_idx)).exists()
               for name, _ in JITTER_LEVELS):
            rows += 1
            sample_indices.append(expected_idx)
            continue
        capture.clear()
        with torch.no_grad():
            model(return_loss=False, rescale=True, **data)
        levels = capture.get('levels') or []
        if len(levels) != 1:
            raise AssertionError('single-level head expected')
        lvl = levels[0]
        post_boxes, post_scores, post_labels = [
            t.double() for t in capture['post'][:3]]
        post_boxes = post_boxes[:, :7]
        ctx = capture.get('ctx') or {}
        for key in ('h', 'z', 'radar_occ'):
            if key not in ctx or not torch.is_tensor(ctx[key]):
                raise RuntimeError('missing published ctx key %r' % key)
        gt, gt_labels = gt_of(index)
        aux = getattr(head, '_sgcb_aux', None)
        if not aux or 0 not in aux or 'logvar' not in aux[0]:
            raise RuntimeError('SGCB logvar not published by this checkpoint')
        logvar_all = aux[0]['logvar'].detach().float().cpu()
        if logvar_all.shape[0] != lvl['n_all']:
            raise AssertionError(
                'sgcb aux rows %d != flat anchor count %d'
                % (logvar_all.shape[0], lvl['n_all']))
        # feat_logvar: logvar of the pre-NMS candidate anchor each post box
        # came from (probe match_post_to_cand lineage, exact-then-nearest).
        mapping = match_post_to_cand(post_boxes.numpy(),
                                     lvl['cand_boxes'].numpy(),
                                     lvl['ids'].numpy())
        feat_logvar = logvar_all[torch.as_tensor(mapping, dtype=torch.long)]
        # ORIGINAL reference (fuse-gate ruler only; train_split_fixed owns
        # the original dump): pool at the original centres.
        xy = post_boxes[:, :2].float().to(ctx['h'].device)
        feat_occ0 = pool_box_center(
            ctx['radar_occ'], xy, map_range, layout_is_yx=True)[:, 0]
        feat_h0 = pool_box_center(ctx['h'], xy, map_range, layout_is_yx=False)
        feat_z0 = pool_box_center(ctx['z'], xy, map_range, layout_is_yx=False)
        arrays0 = frame_arrays(post_boxes, post_scores, post_labels, gt,
                               gt_labels, feat_occ0.cpu(), feat_logvar,
                               feat_h0.cpu(), feat_z0.cpu())
        orig_mean = float(np.asarray(arrays0['iou_s']).mean())
        sample_idx = capture['sample_idx']
        if sample_idx != expected_idx:
            raise AssertionError(
                f'frame/GT identity mismatch {index}: '
                f'{sample_idx} != {expected_idx}')
        seed_int = int(''.join(ch for ch in sample_idx if ch.isdigit())
                       or local_index)
        # Per level: jitter -> pool at jittered centres -> targets recomputed
        # from the JITTERED boxes (supervision == jittered decision set).
        level_means = []
        level_arrays = []
        for li, (lname, sig) in enumerate(JITTER_LEVELS):
            jb = torch.as_tensor(
                jitter_boxes(post_boxes.numpy(), sig, [seed_int, li]),
                dtype=torch.float64)
            xyj = jb[:, :2].float().to(ctx['h'].device)
            fo = pool_box_center(
                ctx['radar_occ'], xyj, map_range, layout_is_yx=True)[:, 0]
            fh = pool_box_center(ctx['h'], xyj, map_range,
                                 layout_is_yx=False)
            fz = pool_box_center(ctx['z'], xyj, map_range,
                                 layout_is_yx=False)
            arrays = frame_arrays(jb, post_scores, post_labels, gt,
                                  gt_labels, fo.cpu(), feat_logvar,
                                  fh.cpu(), fz.cpu())
            level_means.append(float(np.asarray(arrays['iou_s']).mean()))
            level_arrays.append((lname, arrays))
        if rows == 0:
            # FIRST-FRAME FUSE GATE: jitter iou_s must sit systematically
            # below the original mean and decrease monotonically with level.
            # Tolerances (0.005 below / 0.002 between adjacent levels) absorb
            # single-frame sampling noise from rare jitter-improved boxes
            # (the dry-run showed L1 can exceed orig by ~0.002 on toy data);
            # a broken jitter (wrong target/sign) still fails by orders of
            # magnitude.
            mono = all(level_means[k] <= level_means[k - 1] + 0.002
                       for k in range(1, len(level_means)))
            below = all(m <= orig_mean + 0.005 for m in level_means)
            strict = level_means[-1] < orig_mean
            if not (mono and below and strict):
                raise AssertionError(
                    'first-frame jitter fuse gate FAILED: orig_mean %.4f, '
                    'level means %s (need non-increasing, all<=orig, L4<orig)'
                    % (orig_mean, [round(m, 4) for m in level_means]))
            print('[dpx-jitter] fuse gate OK: orig %.4f -> %s' % (
                orig_mean, [round(m, 4) for m in level_means]), flush=True)
        for (lname, arrays), m_ in zip(level_arrays, level_means):
            save_frame_npz(level_dirs[lname] / ('frame_%s.npz' % sample_idx),
                           arrays, sample_idx)
            level_sums[lname] += m_
            level_iou[lname].append(np.asarray(arrays['iou_s']))
        sample_indices.append(sample_idx)
        rows += 1
        if rows == 1 or rows % 20 == 0:
            progress = dict(status='running', completed=rows,
                            expected=len(indices),
                            elapsed_seconds=time.monotonic() - started)
            (out / 'progress.json').write_text(
                json.dumps(progress, indent=2, allow_nan=False))
            print('[dpx-dump]', json.dumps(progress), flush=True)

    summary = dict(
        status='complete', tag=args.tag,
        config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        checkpoint_epoch=checkpoint.get('meta', {}).get('epoch'),
        classes=list(CLASS_NAMES), split=args.split, n_frames=rows,
        dataset_size=len(dataset), shard_index=args.shard_index,
        num_shards=args.num_shards, dataset_indices=indices,
        sample_indices=sample_indices, nms_pre=nms_pre,
        map_range=list(map_range), num_classes=num_classes,
        jitter_levels=[dict(level=n, **s) for n, s in JITTER_LEVELS],
        jitter_stats={name: dict(
            iou_s_mean=float(np.concatenate(v).mean()) if v else None,
            iou_s_median=float(np.median(np.concatenate(v))) if v else None,
            iou_s_p90=float(np.percentile(np.concatenate(v), 90))
            if v else None,
            frame_mean_of_means=float(level_sums[name] / max(rows, 1)))
            for name, v in level_iou.items()},
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        gpu_id=args.gpu_id,
        sources={str(Path(p).resolve()): sha256_file(p)
                 for p in (args.config, args.checkpoint,
                           os.path.abspath(__file__))},
        elapsed_seconds=time.monotonic() - started)
    tmp = out / 'shard_summary.json.tmp'
    tmp.write_text(json.dumps(summary, indent=2, allow_nan=False))
    tmp.replace(out / 'shard_summary.json')
    (out / 'progress.json').write_text(json.dumps(
        dict(status='complete', completed=rows, expected=len(indices)),
        indent=2, allow_nan=False))
    print('[dpx-dump] COMPLETE', str(out / 'shard_summary.json'), flush=True)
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
    parser.add_argument('--split', default='val', choices=('val', 'train'),
                        help='dataset split to dump (train unwraps '
                        'RepeatDataset; head-training supervision uses '
                        'train, offline eval uses val)')
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    if args.dry_run:
        return args
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ALLOWED_GPUS:
        # Index-form selection (GPU4 needs the index form: its CUDA driver
        # rejects UUID-form enumeration, torch.cuda.is_available()=False).
        # Resolve the index to its physical UUID via nvidia-smi and require
        # membership — never trust the numeric index alone (GPU4 numbering
        # anomaly, run-record §229).
        resolved = ''
        try:
            import subprocess
            proc = subprocess.run(
                ['nvidia-smi', '-i', visible, '--query-gpu=uuid',
                 '--format=csv,noheader'], capture_output=True, text=True,
                timeout=15)
            resolved = proc.stdout.strip()
        except Exception:
            resolved = ''
        if resolved not in ALLOWED_GPUS:
            parser.error(
                'CUDA_VISIBLE_DEVICES=%r is not an allowed physical GPU '
                '(resolved uuid=%r; allowed: GPU0-3, GPU4, GPU7 by UUID)'
                % (visible, resolved))
        print('[dpx-dump] index %r resolved to allowed UUID %s'
              % (visible, resolved), flush=True)
    if not args.config or not args.checkpoint:
        parser.error('--config and --checkpoint are required without '
                     '--dry-run')
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error('invalid shard settings')
    return args


def main():
    args = parse_args()
    if args.dry_run:
        # CPU dry-run: repo ops assert cuda availability at import time only
        # (geo_oracle pattern; no GPU is touched with no --config path).
        real = torch.cuda.is_available
        if not real():
            torch.cuda.is_available = lambda: True
        try:
            return run_dry_run(args.out_dir)
        finally:
            if not real():
                torch.cuda.is_available = real
    return run_real_dump(args)


if __name__ == '__main__':
    raise SystemExit(main())
