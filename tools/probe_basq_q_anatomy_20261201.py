#!/usr/bin/env python3
"""BASQ quality-branch anatomy + post-NMS oracle probe (strictly read-only).

Per frame, two forwards:
  Pass A (deployed): capture pre-NMS top-1000 candidates (class-agnostic
  joint-score ordering, identical to the deployed nms_pre selection on the
  fused scores), the deployment NMS results (<=300), full-field quality-delta
  (delta-q) stats and an anchor-level SGCB geometric-gate anatomy
  (gate vs GT IoU vs |geometric delta|).
  Pass B (shuffle): same frame again, with the quality head fed a spatially
  permuted radar_occ and anchor-permuted SGCB aux (logvar/gate); the shuffled
  delta-q is read at the Pass-A candidate anchors (index lookup, so the
  candidate set is identical by construction; the shuffle RNG is seeded per
  frame from the dataset index).

Mode --mode gate_only (external SGCB arms without a quality head): only the
gate anatomy + deployment-change captures run; no delta-q/shuffle arrays.

Run from the snapshot root (cwd = /data/lurui/source/r4det_sgcbq_20261125)
with CUDA_VISIBLE_DEVICES set to ONE physical GPU UUID from the GPU0-3 set.
Never touches GPU5/6/7. No git operations, no writes outside --out-dir.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
ALLOWED_GPUS = frozenset({
    'GPU-8cf6856d-5bb8-c925-aff5-d958d84f7100',   # physical GPU0
    'GPU-b28f81eb-66f2-b5c2-8250-58f93a3da380',   # physical GPU1
    'GPU-cd0d2e3f-8511-a2a2-371d-035368a6c4cb',   # physical GPU2
    'GPU-c2e369ef-161e-9a60-9bda-eca345b2726e',   # physical GPU3
})
HIST_BINS = 32
GATE_OPEN = 0.5
GROUPS = ('pos50', 'mid25', 'bg')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def select_indices(n, shard_index=0, num_shards=1, limit=0):
    indices = list(range(shard_index, n, num_shards))
    return indices[:limit] if limit else indices


def r5(values):
    return [round(float(v), 5) for v in values]


class Acc:
    """Exact pooled second-moment accumulator (mergeable across shards)."""

    def __init__(self):
        self.n = 0
        self.s = {}
        self.p = {}

    def add(self, arrays):
        if self.n == 0:
            self.s = {k: 0.0 for k in arrays}
        self.n += len(next(iter(arrays.values())))
        for k, v in arrays.items():
            self.s[k] += float(v.sum())
        names = list(arrays)
        for i, a in enumerate(names):
            for b in names[i:]:
                key = f'{a}|{b}'
                self.p[key] = self.p.get(key, 0.0) + \
                    float((arrays[a] * arrays[b]).sum())

    def state(self):
        return dict(n=self.n, s=dict(self.s), p=dict(self.p))


def group_of(iou_any):
    out = np.empty(len(iou_any), dtype=object)
    out[:] = 'bg'
    out[np.asarray(iou_any) >= 0.25] = 'mid25'
    out[np.asarray(iou_any) >= 0.5] = 'pos50'
    return out


class GateAnatomy:
    """Pooled anchor-level gate anatomy: per proxy class x group."""

    def __init__(self, num_anchors):
        self.num_anchors = num_anchors
        self.acc = {c: {g: Acc() for g in GROUPS} for c in range(4)}
        self.acc_all = {c: Acc() for c in range(4)}
        self.hist = {c: {g: [0] * HIST_BINS for g in GROUPS}
                     for c in range(4)}
        self.hist_all = {c: [0] * HIST_BINS for c in range(4)}
        self.open = {c: {g: 0 for g in GROUPS} for c in range(4)}

    def add_frame(self, proxy, gate, iou_any, iou_sp, adelta):
        groups = group_of(iou_any)
        for c in range(4):
            m = proxy == c
            if not m.any():
                continue
            vals = dict(gate=gate[m], iou_any=iou_any[m], iou_sp=iou_sp[m],
                        adelta=adelta[m])
            self.acc_all[c].add(vals)
            hist, _ = np.histogram(vals['gate'].astype(np.float64),
                                   bins=HIST_BINS, range=(0.0, 1.0))
            self.hist_all[c] = [a + int(b) for a, b in
                                zip(self.hist_all[c], hist)]
            for gname in GROUPS:
                sel_full = m & (groups == gname)
                if not sel_full.any():
                    continue
                sub = {k: v[sel_full] for k, v in
                       dict(gate=gate, iou_any=iou_any, iou_sp=iou_sp,
                            adelta=adelta).items()}
                self.acc[c][gname].add(sub)
                hist, _ = np.histogram(sub['gate'].astype(np.float64),
                                       bins=HIST_BINS, range=(0.0, 1.0))
                self.hist[c][gname] = [a + int(b) for a, b in
                                       zip(self.hist[c][gname], hist)]
                self.open[c][gname] += int((sub['gate'] > GATE_OPEN).sum())

    def state(self):
        return dict(
            per_group={str(c): {g: self.acc[c][g].state() for g in GROUPS}
                       for c in range(4)},
            per_class_all={str(c): self.acc_all[c].state() for c in range(4)},
            hist=self.hist, hist_all=self.hist_all, open_count=self.open)


class CandidateAcc:
    """Pooled candidate-level per-class accumulators.

    argmax: candidates whose argmax class == c, variables at class c.
    allcand: ALL top-1000 candidates, variables read at class c.
    """

    def __init__(self, with_shuffle):
        self.with_shuffle = with_shuffle
        self.argmax = {c: Acc() for c in range(4)}
        self.allcand = {c: Acc() for c in range(4)}

    def add_frame(self, cls, dq_mat, dq_s_mat, iou_s, raw_mat):
        cls = np.asarray(cls)
        for c in range(4):
            m = cls == c
            if m.any():
                self.argmax[c].add(dict(dq=dq_mat[m, c], iou=iou_s[m],
                                        raw=raw_mat[m, c]))
            arrays = dict(dq=dq_mat[:, c], iou=iou_s, raw=raw_mat[:, c])
            if self.with_shuffle:
                d, w = dq_mat[:, c], dq_s_mat[:, c]
                arrays.update(dq_s=w, diff2=(d - w) * (d - w))
            self.allcand[c].add(arrays)

    def state(self):
        return dict(argmax={str(c): self.argmax[c].state() for c in range(4)},
                    allcand={str(c): self.allcand[c].state() for c in range(4)})


class ProbeState:
    def __init__(self, mode):
        self.mode = mode
        self.capture_active = False
        self.shuffle_active = False
        self.shuffle_seed = 0
        self.chunk_deltas = []
        self.refiner = {}          # level -> dict(pre_bbox_pred, delta)
        self.gbs = None
        self.gbs_calls = 0


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out-dir', required=True)
    parser.add_argument('--mode', choices=('full', 'gate_only'), default='full')
    parser.add_argument('--gpu-id', type=int, default=0)
    parser.add_argument('--limit', type=int, default=0)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--shard-index', type=int, default=0)
    parser.add_argument('--num-shards', type=int, default=1)
    parser.add_argument('--tag', default='')
    args = parser.parse_args()
    visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
    if visible not in ALLOWED_GPUS:
        parser.error('CUDA_VISIBLE_DEVICES must be one physical GPU UUID from '
                     'the GPU0-3 probe set (never GPU5/6/7)')
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        parser.error('invalid shard settings')
    return args


def main():
    args = parse_args()
    snapshot_root = os.getcwd()
    if snapshot_root not in sys.path:
        sys.path.insert(0, snapshot_root)
    import training_old_version
    training_old_version.use_old_version()
    from tools.pre_nms_geometry import pairwise_iou64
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
    started = time.monotonic()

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
    cfg.model.meta_info = dict(
        project_name=Path(args.config).stem, figures_path=str(out / 'figures'))
    (out / 'figures').mkdir(parents=True, exist_ok=True)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    state = checkpoint.get('state_dict', checkpoint)
    if state and all(k.startswith('module.') for k in state):
        state = {k[7:]: v for k, v in state.items()}
    actual = model.state_dict()
    missing = sorted(set(actual) - set(state))
    unexpected = sorted(set(state) - set(actual))
    allowed = {'cross_attention.offset_bounds', 'cross_attention.z_refs',
               'cross_attention._pos_enc',
               'pts_bbox_head.sgcb_refiner._kpt_units',
               'pts_bbox_head._quality_class_weights',
               'pts_bbox_head.quality.class_channel_mask'}
    if missing or set(unexpected) - allowed:
        raise AssertionError(
            f'unverified checkpoint mismatch {missing, unexpected}')
    if any(not torch.equal(actual[k].cpu(), state[k].cpu()) for k in actual):
        raise AssertionError('loaded model differs from checkpoint state')
    model.CLASSES = dataset.CLASSES
    model = MMDataParallel(model.cuda(args.gpu_id).eval(),
                           device_ids=[args.gpu_id]).eval()
    head = model.module.pts_bbox_head
    if head.iou_score_fusion or not head.use_sigmoid_cls:
        raise ValueError('original sigmoid/non-fused score path required')
    has_quality = bool(getattr(head, 'use_quality', False))
    if args.mode == 'full' and not has_quality:
        raise ValueError('--mode full requires a quality head')
    if args.mode == 'gate_only' and has_quality:
        raise ValueError('--mode gate_only expects a head without quality')
    test_cfg = cfg.get('test_cfg') or cfg.model.test_cfg
    nms_pre = int(test_cfg.pts.nms_pre)
    num_classes = head.num_classes
    num_anchors = head.num_anchors
    code_size = head.box_code_size
    num_proxy = num_anchors // 2      # 4 sizes x 2 rotations per location

    digest_before = hashlib.sha256()
    for k in sorted(actual):
        digest_before.update(actual[k].detach().cpu().numpy().tobytes())
    digest_before = digest_before.hexdigest()

    st = ProbeState(args.mode)

    # ---- wrappers (installed for the whole run; Pass A is unaffected) ----
    orig_refiner_forward = head.sgcb_refiner.forward
    orig_chunk = head.sgcb_refiner._anchor_chunk

    def chunk_wrap(level_feat, h, z, radar_occ, canvas, pos, offsets_norm,
                   mode_ids, kpt_params=None, extent=None, **kw):
        d, lv, g = orig_chunk(level_feat, h, z, radar_occ, canvas, pos,
                              offsets_norm, mode_ids, kpt_params, extent, **kw)
        st.chunk_deltas.append(d.detach())
        return d, lv, g

    def refiner_forward_wrap(head_, level_feat, level_index, bbox_pred,
                             cbm=None):
        st.chunk_deltas = []
        result = orig_refiner_forward(head_, level_feat, level_index,
                                      bbox_pred, cbm=cbm)
        st.refiner[level_index] = dict(
            pre_bbox_pred=bbox_pred.detach().float().cpu(),
            delta=torch.cat(st.chunk_deltas, dim=1).detach().float().cpu())
        st.chunk_deltas = []
        return result

    head.sgcb_refiner._anchor_chunk = chunk_wrap
    head.sgcb_refiner.forward = refiner_forward_wrap

    if has_quality:
        orig_quality_forward = head.quality.forward

        def quality_wrap(x, cls_score, bbox_pred, ctx):
            if st.shuffle_active:
                gen = torch.Generator()
                gen.manual_seed(int(st.shuffle_seed))
                ctx = dict(ctx)
                ro = ctx['radar_occ']
                flat = ro.detach().reshape(ro.shape[0], ro.shape[1], -1)
                perm = torch.randperm(flat.shape[-1], generator=gen)
                ctx['radar_occ'] = flat[:, :, perm].reshape(
                    ro.shape).contiguous()
                aux = ctx.get('sgcb_aux')
                if aux is not None:
                    aux = dict(aux)
                    n = aux['logvar'].shape[0]
                    pa = torch.randperm(n, generator=gen)
                    aux['logvar'] = aux['logvar'][pa.to(aux['logvar'].device)]
                    aux['gate'] = aux['gate'][pa.to(aux['gate'].device)]
                    ctx['sgcb_aux'] = aux
            return orig_quality_forward(x, cls_score, bbox_pred, ctx)

        head.quality.forward = quality_wrap

    orig_gbs = head.get_bboxes_single

    def gbs_wrap(cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors,
                 input_meta, cfg_=None, rescale=False, iou_scores=None):
        result = orig_gbs(cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors,
                          input_meta, cfg_, rescale, iou_scores=iou_scores)
        st.gbs_calls += 1
        if not st.capture_active:
            return result
        if st.gbs is not None:
            raise AssertionError('unexpected second captured get_bboxes_single')
        levels = []
        for level, (cs, bp, anchors) in enumerate(
                zip(cls_scores, bbox_preds, mlvl_anchors)):
            joint = cs.permute(1, 2, 0).reshape(-1, num_classes).float().cpu()
            scores = joint.sigmoid()
            boxes = head.bbox_coder.decode(
                anchors, bp.permute(1, 2, 0).reshape(-1, code_size)
            ).float().cpu()
            k = min(nms_pre, scores.shape[0])
            ids = scores.max(1).values.topk(k).indices
            qdelta = None
            if has_quality:
                qdelta = head._quality_deltas[level][0].permute(
                    1, 2, 0).reshape(-1, num_classes).float().cpu()
            gate = head._sgcb_aux[level]['gate'].reshape(-1).float().cpu()
            pre_bbox_pred = st.refiner[level]['pre_bbox_pred']
            levels.append(dict(
                ids=ids, joint=joint, boxes=boxes, gate=gate, qdelta=qdelta,
                anchors=anchors.reshape(-1, anchors.shape[-1]).float().cpu(),
                bp_flat=bp.permute(1, 2, 0).reshape(-1, code_size).float().cpu(),
                pre_flat=pre_bbox_pred[0].permute(1, 2, 0).reshape(
                    -1, code_size).float().cpu(),
                n_anchors=int(scores.shape[0]),
                sample_idx=str(input_meta.get('sample_idx'))))
        st.gbs = dict(levels=levels, result=result)
        return result

    head.get_bboxes_single = gbs_wrap

    # ---- helpers --------------------------------------------------------
    def write_json(path, value):
        path = Path(path)
        tmp = path.with_suffix(path.suffix + '.tmp')
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False))
        tmp.replace(path)

    def gt_of(index):
        ann = dataset.get_ann_info(index)
        labels = torch.as_tensor(ann['gt_labels_3d']).long()
        valid = (labels >= 0) & (labels < len(CLASS_NAMES))
        gt = np.asarray(ann['gt_bboxes_3d'].tensor[valid].cpu(),
                        dtype=np.float64)
        return gt, labels[valid].numpy()

    def iou_against(boxes, gt, gt_lab, box_cls=None):
        """Per box: (max IoU over all GT, max IoU over same-class GT)."""
        n = len(boxes)
        zeros = np.zeros(n, dtype=np.float64)
        if n == 0 or len(gt) == 0:
            return zeros, zeros.copy()
        iou, _ = pairwise_iou64(np.asarray(boxes, dtype=np.float64), gt)
        iou_any = iou.max(axis=1)
        if box_cls is None:
            return iou_any, iou_any.copy()
        same = np.zeros(n, dtype=np.float64)
        for c in range(num_classes):
            m = box_cls == c
            gtm = gt_lab == c
            if m.any() and gtm.any():
                same[m] = iou[np.ix_(np.flatnonzero(m),
                                     np.flatnonzero(gtm))].max(axis=1)
        return iou_any, same

    def match_post_to_cand(post_boxes, cand_boxes, cand_ids):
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

    def find_pts_bbox(output):
        if isinstance(output, dict):
            if 'pts_bbox' in output:
                return output['pts_bbox']
            for value in output.values():
                hit = find_pts_bbox(value)
                if hit is not None:
                    return hit
        elif isinstance(output, (list, tuple)):
            for value in output:
                hit = find_pts_bbox(value)
                if hit is not None:
                    return hit
        return None

    # anchor layout check: (location-major, anchor-minor); proxy class of an
    # anchor = size index = (anchor id within location) // 2 (2 rotations per
    # size, sizes listed in class order Ped/Cyc/Car/Truck).
    anchor_layout_checked = False

    def proxy_map(n_all):
        base = np.repeat(np.arange(num_proxy), 2)
        assert num_anchors == len(base), (num_anchors, len(base))
        full = np.tile(base, n_all // num_anchors)
        assert len(full) == n_all
        return full

    def check_anchor_layout(anchors_all):
        grp = anchors_all.reshape(-1, num_anchors, anchors_all.shape[-1])
        centers = grp[..., :2]
        assert bool(torch.allclose(centers.max(1).values,
                                   centers.min(1).values, atol=1e-4)), \
            'unexpected anchor layout: centres vary within location group'
        expected = torch.tensor(head.anchor_generator.sizes,
                                dtype=torch.float32)
        for size_id in range(num_proxy):
            got = grp[0, 2 * size_id:2 * size_id + 2, 3:6]
            assert bool(torch.allclose(got, expected[size_id], atol=1e-3)), \
                f'anchor size/proxy mismatch at size {size_id}: {got}'

    loader = build_dataloader(torch.utils.data.Subset(dataset, indices),
                              samples_per_gpu=1, workers_per_gpu=args.workers,
                              dist=False, shuffle=False, seed=0)
    with_shuffle = args.mode == 'full'
    cand_acc = CandidateAcc(with_shuffle=with_shuffle)
    gate_anatomy = GateAnatomy(num_anchors)
    sdelta_residual_max = 0.0
    rows_written = 0

    with open(out / 'frames.jsonl', 'w', buffering=1) as stream:
        for local_index, data in enumerate(loader):
            index = indices[local_index]
            gt, gt_labels_all = gt_of(index)
            st.gbs = None
            st.gbs_calls = 0
            st.refiner = {}
            st.capture_active = True
            st.shuffle_active = False

            # ---------------- Pass A (deployed) ----------------
            with torch.no_grad():
                outputs = model(return_loss=False, rescale=True, **data)
            if st.gbs_calls != 1 or st.gbs is None:
                raise AssertionError('expected exactly one captured head call')
            if len(st.gbs['levels']) != 1:
                raise AssertionError('single-level head expected')
            lvl = st.gbs['levels'][0]
            ids = lvl['ids'].numpy()
            joint = lvl['joint'].numpy()
            boxes = lvl['boxes'].numpy()
            gate_all = lvl['gate'].numpy()
            qdelta = (lvl['qdelta'].numpy() if lvl['qdelta'] is not None
                      else np.zeros_like(joint))
            anchors_all = lvl['anchors']
            if not anchor_layout_checked:
                check_anchor_layout(anchors_all)
            proxy_all = proxy_map(lvl['n_anchors'])

            cls_all = joint.argmax(1)
            cls = cls_all[ids]
            rows = np.arange(len(ids))
            raw_prob = 1.0 / (1.0 + np.exp(-(joint - qdelta)))
            dq_cand = qdelta[ids, cls]
            iou_any_c, iou_same_c = iou_against(boxes[ids], gt,
                                                gt_labels_all, cls)

            # ---- anchor-level gate anatomy (all N anchors) --------------
            geo_delta = st.refiner[0]['delta'][0].reshape(-1, code_size).numpy()
            pre_all = head.bbox_coder.decode(anchors_all,
                                             lvl['pre_flat']).numpy()
            post_all = head.bbox_coder.decode(anchors_all,
                                              lvl['bp_flat']).numpy()
            res = np.abs((post_all - pre_all) - gate_all.reshape(-1, 1) *
                         geo_delta)
            sdelta_residual_max = max(sdelta_residual_max, float(res.max()))
            iou_any_a, iou_sp_a = iou_against(post_all, gt, gt_labels_all,
                                              proxy_all)
            adelta_all = np.linalg.norm(geo_delta, axis=1)

            # ---- deployment NMS results --------------------------------
            if has_quality:
                pts = find_pts_bbox(outputs)
                if pts is None:
                    raise AssertionError('pts_bbox results not found')
                post_boxes = pts['boxes_3d'].tensor.detach().float().cpu()
                post_scores = pts['scores_3d'].detach().float().cpu()
                post_labels = pts['labels_3d'].detach().long().cpu()
                if not torch.allclose(post_scores,
                                      torch.as_tensor(np.asarray(
                                          st.gbs['result'][1].cpu())).float(),
                                      atol=1e-5):
                    raise AssertionError('captured result != model output')
            else:
                post_boxes = st.gbs['result'][0].tensor.detach().float().cpu()
                post_scores = st.gbs['result'][1].detach().float().cpu()
                post_labels = st.gbs['result'][2].detach().long().cpu()
            post_boxes = post_boxes[:, :7]
            mapping = match_post_to_cand(post_boxes, boxes[ids], ids)
            iou_any_p, iou_same_p = iou_against(post_boxes.numpy(), gt,
                                                gt_labels_all,
                                                post_labels.numpy())
            gate_p = gate_all[mapping]
            sdelta_p = (post_all - pre_all)[mapping]
            pre_boxes_p = pre_all[mapping]
            iou_pre_p = iou_against(pre_boxes_p, gt, gt_labels_all,
                                    post_labels.numpy())[1]
            d_center = np.linalg.norm(sdelta_p[:, :2], axis=1)
            d_size = np.linalg.norm(sdelta_p[:, 3:6], axis=1)
            d_yaw = np.abs(sdelta_p[:, 6])

            sample_idx = lvl['sample_idx']
            expected_idx = str(
                dataset.data_infos[index]['image']['image_idx'])
            if sample_idx != expected_idx:
                raise AssertionError(
                    f'frame/GT identity mismatch {index}: '
                    f'{sample_idx} != {expected_idx}')

            row = dict(
                dataset_index=int(index),
                sample_idx=sample_idx,
                n_gt=int(len(gt)),
                n_anchors=int(lvl['n_anchors']),
                n_cand=int(len(ids)),
                n_post=int(len(post_boxes)),
                dq_rms=float(np.sqrt((qdelta ** 2).mean())),
                dq_absmax=float(np.abs(qdelta).max()),
                cands=dict(
                    cls=cls.tolist(),
                    raw=r5(raw_prob[ids, cls]),
                    dq=r5(dq_cand),
                    dq_all=[r5(v) for v in qdelta[ids]],
                    joint=r5(joint[ids, cls]),
                    gate=r5(gate_all[ids]),
                    iou_s=r5(iou_same_c),
                    iou_a=r5(iou_any_c)),
                post=dict(
                    box=[[round(float(v), 4) for v in b]
                         for b in post_boxes.numpy()],
                    score=r5(post_scores.numpy()),
                    label=[int(v) for v in post_labels.tolist()],
                    iou_s=r5(iou_same_p),
                    iou_a=r5(iou_any_p),
                    gate=r5(gate_p),
                    pre_box=[[round(float(v), 4) for v in b]
                             for b in pre_boxes_p],
                    d_center=r5(d_center), d_size=r5(d_size), d_yaw=r5(d_yaw),
                    iou_pre=r5(iou_pre_p)),
            )

            # ---------------- Pass B (quality-input shuffle) -------------
            dq_s_mat = None
            if with_shuffle:
                st.gbs = None
                st.gbs_calls = 0
                st.refiner = {}
                st.capture_active = True
                st.shuffle_active = True
                st.shuffle_seed = 1_000_003 + int(index)
                with torch.no_grad():
                    model(return_loss=False, rescale=True,
                          **copy.deepcopy(data))
                st.shuffle_active = False
                ds = head._quality_deltas[0][0].permute(
                    1, 2, 0).reshape(-1, num_classes).float().cpu().numpy()
                dq_s_mat = ds[ids]
                row['dq_s_all'] = [r5(v) for v in dq_s_mat]
                row['dq_s_rms'] = float(np.sqrt((ds ** 2).mean()))
                row['dq_s_absmax'] = float(np.abs(ds).max())

            # ---- accumulate pooled statistics ---------------------------
            gate_anatomy.add_frame(proxy_all, gate_all, iou_any_a, iou_sp_a,
                                   adelta_all)
            cand_acc.add_frame(cls, qdelta[ids],
                               (dq_s_mat if dq_s_mat is not None
                                else np.zeros_like(qdelta[ids])),
                               iou_same_c, raw_prob[ids])


            stream.write(json.dumps(row, allow_nan=False) + '\n')
            rows_written += 1
            if local_index == 0 or (local_index + 1) % 20 == 0:
                progress = dict(status='running', completed=rows_written,
                                expected=len(indices),
                                elapsed_seconds=time.monotonic() - started)
                write_json(out / 'progress.json', progress)
                print('[q-anatomy]', json.dumps(progress), flush=True)

    digest_after = hashlib.sha256()
    for k in sorted(model.module.state_dict()):
        digest_after.update(
            model.module.state_dict()[k].detach().cpu().numpy().tobytes())
    if digest_after.hexdigest() != digest_before:
        raise AssertionError('probe changed model state')

    summary = dict(
        status='complete', mode=args.mode, tag=args.tag,
        config=str(Path(args.config).resolve()),
        checkpoint=str(Path(args.checkpoint).resolve()),
        checkpoint_epoch=checkpoint.get('meta', {}).get('epoch'),
        classes=list(CLASS_NAMES), split='val', n_frames=rows_written,
        dataset_size=len(dataset), shard_index=args.shard_index,
        num_shards=args.num_shards, dataset_indices=indices,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        gpu_id=args.gpu_id, nms_pre=nms_pre,
        num_anchors=num_anchors, num_proxy=num_proxy, has_quality=has_quality,
        sdelta_residual_max=sdelta_residual_max,
        state_digest_before=digest_before,
        sources={str(Path(p).resolve()): sha256_file(p)
                 for p in (args.config, args.checkpoint,
                           os.path.abspath(__file__))},
        gate_anatomy=gate_anatomy.state(),
        cand=cand_acc.state() if with_shuffle else None,
        elapsed_seconds=time.monotonic() - started)
    write_json(out / 'shard_summary.json', summary)
    write_json(out / 'progress.json', dict(status='complete',
                                           completed=rows_written,
                                           expected=len(indices)))
    print('[q-anatomy] COMPLETE', str(out / 'shard_summary.json'), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
