#!/usr/bin/env python3
"""Read-only candidate audit, schema 2: safe geometry and explicit stage losses.

Not AP or official moderate recall: GT is dataset.get_ann_info, without all
KITTI difficulty/ignore/one-to-one matching rules. Never modifies predictions.
"""
from __future__ import annotations
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from tools.pre_nms_geometry import pairwise_iou64, independent_iou64

CLASS_NAMES = ('Pedestrian', 'Cyclist', 'Car', 'Truck')
MIXED_THRESHOLDS = {0: .25, 1: .25, 2: .5, 3: .5}
DEFAULT_THRESHOLDS = (.25, .5)
STAGES = ('raw', 'pre_nms', 'score_eligible', 'after_nms', 'post_nms')


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def tensor_digest(value):
    """Exact values, structure, shape and dtype, including box containers."""
    import torch
    h = hashlib.sha256()
    def visit(x):
        if isinstance(x, torch.Tensor):
            x = x.detach().cpu().contiguous()
            h.update(str((str(x.dtype), tuple(x.shape))).encode())
            h.update(x.numpy().tobytes())
        elif isinstance(x, dict):
            for key in sorted(x):
                h.update(str(key).encode()); visit(x[key])
        elif isinstance(x, (list, tuple)):
            h.update(str(type(x)).encode())
            for item in x: visit(item)
        elif hasattr(x, 'tensor'):
            visit(x.tensor)
        else:
            h.update(repr(x).encode())
    visit(value)
    return h.hexdigest()


def select_indices(n, shard_index=0, num_shards=1, limit=0):
    if num_shards < 1 or not 0 <= shard_index < num_shards or limit < 0:
        raise ValueError('invalid shard/limit')
    indices = list(range(shard_index, n, num_shards))
    return indices[:limit] if limit else indices


def summarize_iou_matrix(iou, pred_labels, pred_scores, gt_labels,
                         thresholds=DEFAULT_THRESHOLDS,
                         pred_class_scores=None, score_thr=0.):
    import numpy as np
    iou = np.asarray(iou, dtype=np.float32)
    labels = np.asarray(pred_labels, dtype=np.int64)
    scores = np.asarray(pred_scores, dtype=np.float32)
    gt = np.asarray(gt_labels, dtype=np.int64)
    if iou.size == 0:
        iou = np.zeros((len(labels), len(gt)), dtype=np.float32)
    if iou.shape != (len(labels), len(gt)) or scores.shape != (len(labels),):
        raise ValueError('IoU/score/label dimensions disagree')
    if not np.isfinite(iou).all() or (iou < 0).any() or (iou > 1).any():
        raise ValueError('nonphysical IoU cannot enter coverage statistics')
    cls = None if pred_class_scores is None else np.asarray(pred_class_scores)
    if cls is not None and cls.shape != (len(labels), len(CLASS_NAMES)):
        raise ValueError('class scores must have shape [N,C]')
    rows = []
    for j, label in enumerate(gt):
        if not 0 <= label < len(CLASS_NAMES):
            raise ValueError('ignored/unknown GT label must be excluded explicitly')
        values = iou[:, j]
        best = int(values.argmax()) if len(values) else -1
        maximum = float(values[best]) if best >= 0 else 0.
        same = labels == label
        eligible = (cls[:, label] > score_thr) if cls is not None else (same & (scores > score_thr))
        argmax_iou = float(values[same].max()) if same.any() else 0.
        eligible_iou = float(values[eligible].max()) if eligible.any() else 0.
        mixed = MIXED_THRESHOLDS[int(label)]
        rows.append(dict(gt_index=j, label=int(label), max_iou=maximum,
                         max_argmax_iou=argmax_iou, max_class_eligible_iou=eligible_iou,
                         best_pred_label=int(labels[best]) if best >= 0 else -1,
                         best_pred_score=float(scores[best]) if best >= 0 else 0.,
                         mixed_threshold=mixed, geometry_mixed=maximum >= mixed,
                         argmax_mixed=argmax_iou >= mixed, eligible_mixed=eligible_iou >= mixed,
                         geometry_at={str(float(t)): maximum >= t for t in thresholds},
                         eligible_at={str(float(t)): eligible_iou >= t for t in thresholds}))
    return dict(count=len(gt), candidate_count=len(labels), gt_rows=rows)


def pairwise_bottom_iou3d(prediction, target, chunk_size=8192):
    """Compatibility entry point, backed by independent float64 clipping."""
    import torch
    a = torch.as_tensor(prediction)
    b = torch.as_tensor(target)
    values, _ = pairwise_iou64(a.detach().cpu().numpy(), b.detach().cpu().numpy(), chunk_size)
    return torch.from_numpy(values).to(a.device)


def _fuse_candidate_scores(head, scores, quality_map):
    """Mirror the deployed Q-only score fusion before nms_pre top-k."""
    if not getattr(head, 'iou_score_fusion', False):
        return scores
    if quality_map is None:
        raise ValueError('quality map required for fused candidate scores')
    quality_channels = head.num_anchors * (
        head.num_classes if head.iou_per_class else 1)
    if quality_map.ndim != 3 or quality_map.shape[0] != quality_channels:
        raise ValueError(
            'quality map channel layout mismatch: '
            f'quality={tuple(quality_map.shape)}, channels={quality_channels}')
    from mmdet3d.models.dense_heads.iou3d_quality import (
        fuse_iou3d_scores, fuse_iou3d_scores_per_class)
    if head.iou_per_class:
        quality = quality_map.permute(1, 2, 0).reshape(-1, head.num_classes)
        return fuse_iou3d_scores_per_class(
            scores, quality, head.iou_score_classes)
    quality = quality_map.permute(1, 2, 0).reshape(-1)
    return fuse_iou3d_scores(
        scores, quality, head.num_classes, head.iou_score_classes)


def _decode_candidate_sets(head, cls_scores, bbox_preds, dir_preds, anchors, cfg,
                           iou_scores=None):
    import torch
    raw_boxes, raw_scores, pre_boxes, pre_scores, per_level = [], [], [], [], []
    if getattr(head, 'iou_score_fusion', False) and (
            iou_scores is None or len(iou_scores) != len(cls_scores)):
        raise ValueError('quality map required for every feature level')
    for level, (cs, bp, anchor) in enumerate(zip(cls_scores, bbox_preds, anchors)):
        scores = cs.permute(1,2,0).reshape(-1,head.num_classes).sigmoid()
        quality_map = None if iou_scores is None else iou_scores[level]
        if (quality_map is not None and
                tuple(quality_map.shape[1:]) != tuple(cs.shape[1:])):
            raise ValueError('quality map spatial layout mismatch')
        scores = _fuse_candidate_scores(head, scores, quality_map)
        boxes = head.bbox_coder.decode(anchor, bp.permute(1,2,0).reshape(-1,head.box_code_size))
        if not torch.isfinite(scores).all():
            raise ArithmeticError('nonfinite classification scores')
        raw_boxes.append(boxes.detach().cpu()); raw_scores.append(scores.detach().cpu())
        ids = torch.arange(len(scores), device=scores.device)
        k = cfg.get('nms_pre', -1)
        if k > 0 and len(scores) > k:
            ids = scores.max(1).values.topk(k).indices
        pre_boxes.append(boxes[ids].detach().cpu()); pre_scores.append(scores[ids].detach().cpu())
        per_level.append(dict(level=level, raw_count=len(scores), pre_count=len(ids)))
    return dict(raw_boxes=torch.cat(raw_boxes), raw_class_scores=torch.cat(raw_scores),
                pre_boxes=torch.cat(pre_boxes), pre_class_scores=torch.cat(pre_scores), per_level=per_level)


class Capture:
    def __init__(self, head):
        self.head, self.record, self.calls = head, None, 0
        self.original = head.get_bboxes_single
        self.enabled = True

    def __enter__(self):
        def wrapped(cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors,
                    input_meta, cfg=None, rescale=False, iou_scores=None):
            if not self.enabled:
                return self.original(cls_scores,bbox_preds,dir_cls_preds,mlvl_anchors,
                                     input_meta,cfg,rescale,iou_scores=iou_scores)
            self.calls += 1
            actual_cfg = self.head.test_cfg if cfg is None else cfg
            # Preserve deployed return values, then replay only postprocessing with
            # an upper bound that provably disables final max_num truncation.
            result = self.original(cls_scores,bbox_preds,dir_cls_preds,mlvl_anchors,
                                   input_meta,cfg,rescale,iou_scores=iou_scores)
            unchanged = tensor_digest(result)
            sets = _decode_candidate_sets(self.head,cls_scores,bbox_preds,dir_cls_preds,mlvl_anchors,actual_cfg,
                                          iou_scores=iou_scores)
            unlimited_cfg = copy.deepcopy(actual_cfg)
            unlimited_cfg['max_num'] = len(sets['pre_boxes'])*self.head.num_classes+1
            unlimited = self.original(cls_scores,bbox_preds,dir_cls_preds,mlvl_anchors,
                                      input_meta,unlimited_cfg,rescale,iou_scores=iou_scores)
            if tensor_digest(result) != unchanged:
                raise AssertionError('diagnostic postprocessing mutated deployed predictions')
            self.record = dict(sample_idx=str(input_meta.get('sample_idx')), raw=sets,
                               score_thr=float(actual_cfg.get('score_thr',0.)),
                               configured_max_num=int(actual_cfg.max_num))
            for prefix, output in (('post',result),('unlimited',unlimited)):
                self.record[prefix+'_boxes'] = output[0].tensor.detach().float().cpu()
                self.record[prefix+'_scores'] = output[1].detach().float().cpu()
                self.record[prefix+'_labels'] = output[2].detach().long().cpu()
            return result
        self.head.get_bboxes_single = wrapped
        return self

    def __exit__(self, *exc):
        self.head.get_bboxes_single = self.original


def _stage_report(candidate, gt_boxes, gt_labels, thresholds, score_thr, seed):
    import numpy as np
    a = candidate['boxes'].numpy()
    b = gt_boxes.numpy()
    iou, receipt = pairwise_iou64(a,b)
    labels, scores = candidate['labels'].numpy(), candidate['scores'].numpy()
    result = summarize_iou_matrix(iou,labels,scores,gt_labels.numpy(),thresholds,
                                 candidate.get('class_scores'),score_thr)
    # All geometry/argmax/class-eligible winners, threshold-adjacent pairs and
    # deterministic random pairs: independent GEOS check on EVERY frame/stage.
    checks = set()
    rng = np.random.RandomState(seed)
    cls = candidate.get('class_scores')
    for j, label in enumerate(gt_labels.tolist()):
        if not len(a): continue
        checks.add((int(iou[:,j].argmax()),j))
        for mask in (labels == label,
                     (cls[:,label].numpy()>score_thr) if cls is not None else ((labels==label)&(scores>score_thr))):
            ids = np.flatnonzero(mask)
            if len(ids): checks.add((int(ids[iou[ids,j].argmax()]),j))
        for threshold in thresholds:
            checks.add((int(np.abs(iou[:,j]-threshold).argmin()),j))
    if len(a) and len(b):
        checks.update((int(rng.randint(len(a))),int(rng.randint(len(b)))) for _ in range(16))
    maximum_error = 0.
    for i,j in sorted(checks):
        error = abs(float(iou[i,j])-independent_iou64(a[i],b[j]))
        maximum_error = max(maximum_error,error)
        if error > 2e-6:
            raise ArithmeticError(f'independent polygon check failed: error={error}, pair={i,j}')
    for j,row in enumerate(result['gt_rows']):
        best = int(iou[:,j].argmax()) if len(a) else -1
        row['best_pred_box'] = a[best,:7].tolist() if best>=0 and row['max_iou']>0 else None
    receipt.update(independent_pairs=len(checks),independent_max_abs_error=maximum_error)
    result['numerics'] = receipt
    return result


def analyze_frame(record, gt_boxes, gt_labels, device=None, thresholds=DEFAULT_THRESHOLDS):
    import torch
    gt_boxes = torch.as_tensor(gt_boxes,dtype=torch.float32).cpu()
    gt_labels = torch.as_tensor(gt_labels,dtype=torch.long).cpu()
    raw = record['raw']
    stages = {}
    for name, prefix in (('raw','raw'),('pre_nms','pre')):
        cls = raw[prefix+'_class_scores']
        stages[name] = dict(boxes=raw[prefix+'_boxes'], scores=cls.max(1).values,
                            labels=cls.argmax(1),class_scores=cls)
    pre = stages['pre_nms']
    eligible = pre['scores'] > record['score_thr']
    stages['score_eligible'] = {k:v[eligible] for k,v in pre.items()}
    for name,prefix in (('after_nms','unlimited'),('post_nms','post')):
        stages[name] = dict(boxes=record[prefix+'_boxes'],scores=record[prefix+'_scores'],labels=record[prefix+'_labels'])
    reports = {name:_stage_report(value,gt_boxes,gt_labels,thresholds,record['score_thr'],17+i)
               for i,(name,value) in enumerate(stages.items())}
    rows = []
    for j,label in enumerate(gt_labels):
        row = dict(gt_index=j,label=int(label),gt_box=gt_boxes[j,:7].tolist(),
                   range_m=float(torch.linalg.vector_norm(gt_boxes[j,:2])))
        for name,report in reports.items():
            row[name] = report['gt_rows'][j]
        # Geometry is nested at every step; class eligibility is nested too,
        # unlike argmax-label diagnostics (multiclass NMS can use non-argmax).
        for left,right in zip(STAGES,STAGES[1:]):
            for key in ('max_iou','max_class_eligible_iou'):
                if row[right][key] > row[left][key]+2e-5:
                    raise AssertionError(f'candidate subset violation {left}->{right} {key}')
        rows.append(row)
    return dict(sample_idx=record['sample_idx'],candidate_counts={k:len(v['boxes']) for k,v in stages.items()},
                configured_max_num=record['configured_max_num'],score_thr=record['score_thr'],
                per_level=raw['per_level'],gt_rows=rows,
                numerics={k:v['numerics'] for k,v in reports.items()})


def aggregate(frames):
    rows = [g for f in frames for g in f['gt_rows']]
    def summarize(subset):
        n = len(subset)
        result = dict(count=n,stages={},losses={})
        for stage in STAGES:
            result['stages'][stage] = {
                key:sum(g[stage][key] for g in subset)/n if n else None
                for key in ('geometry_mixed','argmax_mixed','eligible_mixed','max_iou','max_class_eligible_iou')}
            for kind in ('geometry_at','eligible_at'):
                result['stages'][stage][kind] = {
                    str(t):sum(g[stage][kind][str(t)] for g in subset)/n if n else None
                    for t in DEFAULT_THRESHOLDS}
        for left,right in zip(STAGES,STAGES[1:]):
            result['losses'][left+'->'+right] = {
                key:sum(g[left][key] and not g[right][key] for g in subset)
                for key in ('geometry_mixed','eligible_mixed')}
        return result
    return dict(all=summarize(rows),by_class={name:summarize([g for g in rows if g['label']==i]) for i,name in enumerate(CLASS_NAMES)},
                by_range={name:summarize([g for g in rows if lo<=g['range_m']<hi])
                          for name,lo,hi in (('0-20m',0,20),('20-40m',20,40),('40m+',40,float('inf')))})


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,sort_keys=True,allow_nan=False))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('config','checkpoint','out-dir'): parser.add_argument('--'+arg,required=True)
    parser.add_argument('--gpu-id',type=int,default=0)
    parser.add_argument('--limit',type=int,default=0)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--shard-index',type=int,default=0)
    parser.add_argument('--num-shards',type=int,default=1)
    parser.add_argument('--parity-interval',type=int,default=100)
    args = parser.parse_args()
    if args.workers<0 or args.parity_interval<1:
        parser.error('workers >= 0 and parity-interval >= 1 required')
    visible = os.environ.get('CUDA_VISIBLE_DEVICES','')
    if visible not in ('5','6','7'): parser.error('exactly one physical project GPU5/6/7 required')
    import numpy as np
    import torch
    import training_old_version
    training_old_version.use_old_version()
    from mmcv import Config
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset,build_dataloader
    from mmdet3d.models import build_model
    try:
        from mmdet.utils import compat_cfg,setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg,setup_multi_processes
    torch.cuda.set_device(args.gpu_id)
    torch.manual_seed(0);np.random.seed(0)
    torch.backends.cudnn.deterministic=True;torch.backends.cudnn.benchmark=False
    out = Path(args.out_dir);out.mkdir(parents=False,exist_ok=False)
    started = time.monotonic()
    cfg = compat_cfg(Config.fromfile(args.config));setup_multi_processes(cfg)
    cfg.model.pretrained,cfg.model.train_cfg=None,None
    cfg.data.val.test_mode=True
    dataset = build_dataset(cfg.data.val)
    if tuple(dataset.CLASSES) != CLASS_NAMES: raise AssertionError('class order changed')
    indices = select_indices(len(dataset),args.shard_index,args.num_shards,args.limit)
    if not indices: raise ValueError('empty shard')
    cfg.model.meta_info=dict(project_name=Path(args.config).stem,figures_path=str(out/'figures'))
    (out/'figures').mkdir()
    model = build_model(cfg.model,test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model,args.checkpoint,map_location='cpu')
    state=checkpoint.get('state_dict',checkpoint)
    if state and all(k.startswith('module.') for k in state): state={k[7:]:v for k,v in state.items()}
    actual=model.state_dict()
    missing=sorted(set(actual)-set(state));unexpected=sorted(set(state)-set(actual))
    allowed={'cross_attention.offset_bounds','cross_attention.z_refs','cross_attention._pos_enc'}
    if missing or set(unexpected)-allowed: raise AssertionError(f'unverified checkpoint mismatch {missing,unexpected}')
    if any(not torch.equal(actual[k].cpu(),state[k].cpu()) for k in actual):
        raise AssertionError('loaded model differs from checkpoint state')
    model.CLASSES=dataset.CLASSES
    model=MMDataParallel(model.cuda(args.gpu_id).eval(),device_ids=[args.gpu_id]).eval()
    head=model.module.pts_bbox_head
    if not head.use_sigmoid_cls:
        raise ValueError('sigmoid score path required')
    before=tensor_digest(model.module.state_dict())
    # Never slice data_infos: temporal history indexing must see the full dataset.
    loader=build_dataloader(torch.utils.data.Subset(dataset,indices),samples_per_gpu=1,
                           workers_per_gpu=args.workers,dist=False,shuffle=False,seed=0)
    reports=[];parity_checks=0;ignored_gt=0
    with Capture(head) as capture, open(out/'frames.jsonl','w',buffering=1) as stream:
        for local_index,data in enumerate(loader):
            index=indices[local_index]
            capture.record=None;capture.calls=0
            if local_index % args.parity_interval == 0:
                # Same data and same RNG state: no model/loader mutation by the audit.
                capture.enabled=False
                with torch.random.fork_rng(devices=[args.gpu_id]),torch.no_grad():
                    reference=model(return_loss=False,rescale=True,**copy.deepcopy(data))
                reference_hash=tensor_digest(reference)
                capture.enabled=True
            with torch.no_grad(): outputs=model(return_loss=False,rescale=True,**data)
            if len(outputs)!=1 or capture.record is None or capture.calls!=1:
                raise AssertionError('requires one sample and one head call')
            if local_index % args.parity_interval == 0:
                if tensor_digest(outputs)!=reference_hash: raise AssertionError('wrapped/unwrapped output parity failed')
                parity_checks+=1
            ann=dataset.get_ann_info(index)
            labels=torch.as_tensor(ann['gt_labels_3d'])
            valid=(labels>=0)&(labels<len(CLASS_NAMES));ignored_gt+=int((~valid).sum())
            frame=analyze_frame(capture.record,ann['gt_bboxes_3d'].tensor[valid].cpu(),labels[valid])
            frame['dataset_index']=index
            expected_id = str(dataset.data_infos[index]['image']['image_idx'])
            if frame['sample_idx'] != expected_id:
                raise AssertionError(f'frame/GT identity mismatch {index}: {frame["sample_idx"]} != {expected_id}')
            reports.append(frame)
            stream.write(json.dumps(frame,allow_nan=False)+'\n')
            if local_index==0 or (local_index+1)%10==0:
                progress=dict(status='running',completed=len(reports),expected=len(indices),
                              elapsed_seconds=time.monotonic()-started,parity_checks=parity_checks)
                write_json(out/'progress.json',progress)
                print('[pre-nms-v2]',json.dumps(progress),flush=True)
    after=tensor_digest(model.module.state_dict())
    if before!=after: raise AssertionError('audit changed model state')
    ids=[f['sample_idx'] for f in reports]
    if len(set(ids))!=len(ids): raise AssertionError('duplicate frame IDs in shard')
    report=dict(schema_version=2,status='complete',config=str(Path(args.config).resolve()),
                checkpoint=str(Path(args.checkpoint).resolve()),checkpoint_epoch=checkpoint.get('meta',{}).get('epoch'),
                classes=list(CLASS_NAMES),split='val',n_frames=len(reports),dataset_size=len(dataset),
                shard_index=args.shard_index,num_shards=args.num_shards,dataset_indices=indices,
                cuda_visible_devices=visible,gpu_id=args.gpu_id,ignored_gt_count=ignored_gt,
                mixed_thresholds=MIXED_THRESHOLDS,thresholds=DEFAULT_THRESHOLDS,
                source_commit=os.environ.get('PRENMS_SOURCE_COMMIT'),
                sources={str(Path(p).resolve()):sha256_file(p) for p in
                         (args.config,args.checkpoint,cfg.data.val.ann_file,__file__,ROOT/'tools/pre_nms_geometry.py')},
                scope='diagnostic candidate coverage; NOT official AP/moderate recall; no one-to-one matching',
                numerical_method='float64 convex clipping; independent GEOS checks per frame/stage',
                state_digest_before=before,state_digest_after=after,parity_checks=parity_checks,
                elapsed_seconds=time.monotonic()-started,aggregate=aggregate(reports),frames=reports)
    write_json(out/'report.json',report)
    write_json(out/'progress.json',dict(status='complete',completed=len(reports),expected=len(indices)))
    print('[pre-nms-v2] COMPLETE',str(out/'report.json'),flush=True)
    return 0


if __name__=='__main__':
    raise SystemExit(main())
