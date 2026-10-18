#!/usr/bin/env python3
"""Prepare / smoke / export / oracle / cache-fit a frozen box-query reader.

No command is run implicitly. GPU commands refuse occupied non-5/6/7 cards.
CPU preflight does not claim real CUDA/data-path verification.
"""
import argparse
import copy
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# Same evaluator PTX compatibility setting as the project runtime launcher.
os.environ.setdefault('NUMBA_CUDA_FORCE_PTX_VERSION', '82')
# Match the registered source before ANY bbox/dataset imports (also in workers).
import training_old_version
training_old_version.use_old_version()


def standalone(name):
    spec = importlib.util.spec_from_file_location('bq_' + name, ROOT / ('me_rssm/box_query/' + name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


protocol = standalone('protocol')


def gpu_guard(gpu):
    if gpu not in (5, 6, 7):
        raise RuntimeError('only physical GPUs 5/6/7 are permitted')
    text = subprocess.check_output(['nvidia-smi', '--id=' + str(gpu),
        '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
    memory, utilization = [int(x.strip()) for x in text.strip().split(',')]
    if memory > 1024 or utilization > 5:
        raise RuntimeError('GPU %d occupied (%d MiB, %d%%); no job started' % (gpu, memory, utilization))
    os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu)
    return dict(physical_gpu=gpu, before_memory_mib=memory, before_utilization=utilization)


def seed_all(seed):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.autograd.set_detect_anomaly(False)


def source_model(plan, out, cuda=False):
    import torch
    from mmcv import Config
    from mmdet3d.models import build_model
    from mmdet3d.core.bbox.structures import lidar_box3d, box_3d_mode
    if not (lidar_box3d.TRAINING_OLD_VERSION and box_3d_mode.TRAINING_OLD_VERSION):
        raise RuntimeError('bbox modules were imported before legacy Box3D activation')
    import logging
    from mmcv.utils import get_logger
    get_logger('mmcv', log_level=logging.ERROR)
    cfg = Config.fromfile(plan['source_config'])
    cfg.model.type = 'BoxQueryR4Det'
    cfg.model.pretrained = None
    cfg.model.box_query_reader = plan['reader']
    cfg.model.meta_info = dict(project_name='TJ4D_box_query_v1', figures_path=str(out / 'figures'))
    before_logging = logging.root.manager.disable
    logging.disable(logging.INFO)
    try:
        model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'), test_cfg=cfg.get('test_cfg'))
    finally:
        logging.disable(before_logging)
    checkpoint = torch.load(plan['source_checkpoint'], map_location='cpu')
    state = checkpoint['state_dict']
    state = {k[7:] if k.startswith('module.') else k: v for k,v in state.items()}
    if any('ocgr' in k for k in state):
        raise RuntimeError('OCGR checkpoint is not a valid frozen source')
    # These geometric constants became non-persistent after the registered run.
    # Accept them ONLY after equality against this exact configured source.
    for key in ('cross_attention.offset_bounds','cross_attention.z_refs','cross_attention._pos_enc'):
        if key in state:
            value = model
            for field in key.split('.'):
                value = getattr(value, field)
            if not torch.equal(state[key].cpu(), value.cpu()):
                raise RuntimeError('source geometric constant changed: ' + key)
            del state[key]
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected or any(not k.startswith('box_query_reader.') for k in missing):
        raise RuntimeError('source checkpoint mismatch: ' + str((missing, unexpected)))
    if tensor_digest(model) != plan['expected_source_parameter_sha256']:
        raise RuntimeError('frozen source tensor digest differs from registered checkpoint')
    if cuda:
        model.cuda()
    model.eval()
    return model, cfg


def dataset_for(plan, split):
    from mmcv import Config
    from mmdet3d.datasets import build_dataset
    cfg = Config.fromfile(plan['source_config'])
    spec = copy.deepcopy(dict(cfg.data.val))
    spec.pop('samples_per_gpu', None)
    if split == 'train':
        spec['ann_file'] = 'data/TJ4D/TJ4D_infos_train.pkl'
    spec['test_mode'] = True
    return build_dataset(spec)


def batch_for(dataset, index):
    from mmcv.parallel import collate, scatter
    return scatter(collate([dataset[index]], samples_per_gpu=1), [0])[0]


def observe(model, data):
    return model.observe(data['points'], data['img_metas'], data['img'])


def same_predictions(a, b):
    import torch
    if len(a) != len(b):
        return False
    return all(torch.equal(x['pts_bbox'][k].tensor if k == 'boxes_3d' else x['pts_bbox'][k],
                           y['pts_bbox'][k].tensor if k == 'boxes_3d' else y['pts_bbox'][k])
               for x,y in zip(a,b) for k in ('boxes_3d','scores_3d','labels_3d'))


def validate_pipeline_gt(dataset, index, actual, labels):
    """Compare coordinates after the loader's existing non-target filter.

    Keep raw annotation/ignore entries for records and official evaluation.
    LoadAnnotations3D removes exactly label -1, not arbitrary valid objects.
    """
    import torch
    ann = dataset.get_ann_info(index)
    expected_labels = torch.as_tensor(ann['gt_labels_3d']).cpu().long()
    expected_boxes = ann['gt_bboxes_3d'].tensor.detach().cpu().float()
    keep = expected_labels != -1
    actual = actual.detach().cpu().float()
    labels = labels.detach().cpu().long()
    if (actual.shape != expected_boxes[keep].shape or
            not torch.allclose(actual, expected_boxes[keep], atol=2.e-6, rtol=0) or
            not torch.equal(labels, expected_labels[keep])):
        sample_id = dataset.data_infos[index]['image']['image_idx']
        raise RuntimeError('pipeline GT does not match deterministic source coordinates '
                           '(index=%s sample_id=%s)' % (index, sample_id))
    return ann


def sample_record(dataset, index, baseline, observation=None, data=None):
    import torch
    if data is not None:
        ann = validate_pipeline_gt(dataset, index,
            data['gt_bboxes_3d'][0][-1].tensor, data['gt_labels_3d'][0][-1])
    else:
        ann = dataset.get_ann_info(index)
    pred = baseline[0]['pts_bbox']
    result = dict(index=index, sample_id=int(dataset.data_infos[index]['image']['image_idx']),
                  boxes=pred['boxes_3d'].tensor.detach().cpu().float(),
                  scores=pred['scores_3d'].detach().cpu(), labels=pred['labels_3d'].detach().cpu(),
                  gt_boxes=ann['gt_bboxes_3d'].tensor.cpu().float(),
                  gt_labels=torch.as_tensor(ann['gt_labels_3d']).long())
    if observation is not None:
        result['observation'] = dict(
            bev=observation['bev'][0].detach().cpu().half(),
            img_feats=[f[0].detach().cpu().half() for f in observation['img_feats']],
            points=observation['points'][0].detach().cpu().float(),
            lidar2img=observation['lidar2img'][0].detach().cpu().float(),
            image_hw=observation['image_hw'])
    return result


def tensor_digest(model):
    return protocol.source_tensor_digest(model)


def audit_gt(args, plan):
    """CPU-only full current-frame pipeline coverage; source is never built."""
    import torch
    seed_all(plan['seed'])
    started = time.time()
    report = dict(plan_sha256=protocol.sha256(args.plan), passed=False,
                  cpu_only=True, source_model_built=False, splits={})
    splits = ('train', 'val') if args.split == 'all' else (args.split,)
    failures = []
    for role in splits:
        dataset = dataset_for(plan, role)
        checked, ignored, other_frames = 0, 0, 0
        for index in range(len(dataset)):
            # Same current-frame path used by N4; no unnecessary history I/O.
            data = dataset.prepare_test_data(index)
            try:
                ann = validate_pipeline_gt(dataset, index,
                    data['gt_bboxes_3d'].data.tensor, data['gt_labels_3d'].data)
                count = int((torch.as_tensor(ann['gt_labels_3d']) == -1).sum())
                ignored += count
                other_frames += int(count > 0)
            except Exception as exc:
                failures.append(dict(split=role,index=index,error=str(exc)))
            checked += 1
            if checked % 250 == 0:
                print('audit-gt', role, checked, '/', len(dataset), flush=True)
        report['splits'][role] = dict(checked=checked, dataset_count=len(dataset),
            ignored_non_target_boxes=ignored, frames_with_non_target=other_frames)
    report.update(failures=failures, passed=not failures,
                  cuda_initialized=torch.cuda.is_initialized(), seconds=time.time()-started)
    protocol.write_json(args.out, report)
    print(json.dumps(report, indent=2))
    if failures or report['cuda_initialized']:
        raise RuntimeError('full GT pipeline audit failed; see report')


def preflight(args, plan):
    import torch
    seed_all(plan['seed'])
    split = protocol.read_json(ROOT / plan['split_file'])
    core = standalone('reader')
    reader = core.BoxQueryReader(**plan['reader'])
    free = shutil.disk_usage(args.out.parent).free if args.out.parent.exists() else shutil.disk_usage(ROOT).free
    report = dict(plan_sha256=protocol.sha256(args.plan), real_data=False,
                  cpu_checks=True, launch_ready=False,torch_cpu_threads=torch.get_num_threads(),
                  train_fit=len(split['fit']), train_calibration=len(split['calibration']),
                  groups=len(split['groups']),screen_fit=len(split['screen_fit']),
                  screen_calibration=len(split['screen_calibration']), reader_parameters=sum(p.numel() for p in reader.parameters()),
                  storage_free_gib=free / 2**30, cuda_compute=False,
                  pending=['real_data_smoke','full_val_source_AP_replay','oracle_effect_space'])
    if args.production_shapes:
        import resource
        start = time.time()
        boxes = torch.tensor([[25.,0.,-1.,2.,4.,2.,.3]]).repeat(300,1)
        labels = torch.tensor([2,3]).repeat(150)
        scores = torch.ones(300)*.8
        points = torch.randn(2500,5)
        points[:,:3] = points[:,:3]*torch.tensor([15.,15.,1.])+torch.tensor([25.,0.,0.])
        obs = dict(bev=torch.randn(256,248,216),
                   img_feats=[torch.randn(256,h,w) for h,w in [(120,160),(60,80),(30,40)]],
                   points=points,lidar2img=torch.tensor([[320.,-400.,0.,0.],[240.,0.,-400.,0.],
                       [1.,0.,0.,0.],[0.,0.,0.,1.]]),image_hw=(480,640))
        result = reader(boxes,scores,labels,obs)
        identity = torch.equal(result['boxes'],boxes)
        target = boxes.clone();target[:,2] += .3
        losses = reader.loss(result,boxes,labels,target,labels)
        sum(losses.values()).backward()
        finite = all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in reader.parameters())
        if not identity or not finite or not all(bool(torch.isfinite(x)) for x in losses.values()):
            raise RuntimeError('production-size synthetic CPU contract failed')
        report['production_cpu'] = dict(queries=300,radar_points=2500,zero_identity=identity,
            finite_backward=finite,seconds=time.time()-start,max_rss_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024.)
        del result,losses,obs
        reader.zero_grad(set_to_none=True)
    if args.build_source:
        # Legacy registry asserts CUDA availability even for CPU construction.
        # Visibility is allowed-card-only; every model parameter stays on CPU.
        visible = os.environ.get('CUDA_VISIBLE_DEVICES', '')
        if visible not in ('5','6','7'):
            raise RuntimeError('CPU model construction needs one allowed CUDA-visible card (no kernels run)')
        model, cfg = source_model(plan, args.out.parent, cuda=False)
        model.train(True)
        active = [n for n,p in model.named_parameters() if p.requires_grad]
        assert active and all(n.startswith('box_query_reader.') for n in active)
        assert all(not m.training for n,m in model.named_modules()
                   if n and not n.startswith('box_query_reader'))
        assert all(p.device.type == 'cpu' for p in model.parameters())
        if tensor_digest(model) != plan['expected_source_parameter_sha256']:
            raise RuntimeError('source tensor hash mismatch')
        report.update(source_loaded_exactly=True, frozen_trainable_names=len(active),
                      source_parameter_sha256=tensor_digest(model))
        data = dataset_for(plan, 'train')
        sample = data[split['fit'][0]]
        ann = data.get_ann_info(split['fit'][0])
        assert torch.allclose(sample['gt_bboxes_3d'].data[-1].tensor, ann['gt_bboxes_3d'].tensor,atol=2.e-6,rtol=0)
        assert torch.equal(sample['gt_labels_3d'].data[-1],torch.as_tensor(ann['gt_labels_3d']))
        report['pipeline_gt_coordinates_verified'] = True
        report['real_pipeline_cpu_loaded'] = True
        report['pipeline_keys'] = sorted(sample)
        from mmcv import Config
        from mmdet3d.datasets import build_dataset
        prepared = Config.fromfile(str(ROOT / 'me_rssm/configs/TJ4D-box_query_v1.py'))
        wrapped = build_dataset(prepared.data.train)
        assert len(wrapped) == len(split['fit']) and len(wrapped.dataset) == len(split['frame_ids'])
        assert wrapped.indices == split['fit']
        wrapped_sample = wrapped[0]
        assert wrapped_sample['img_metas'].data[-1]['sample_idx'] == sample['img_metas'].data[-1]['sample_idx']
        report['resolved_config_and_original_history_subset'] = True
        report['legacy_box3d'] = training_old_version.get_old_version()
        counts = {}
        for role in ('screen_fit','screen_calibration'):
            current = {name:0 for name in data.CLASSES}
            frames = {name:0 for name in data.CLASSES}
            for index in split[role]:
                labels = data.get_ann_info(index)['gt_labels_3d']
                for cls,name in enumerate(data.CLASSES):
                    n = int((labels == cls).sum())
                    current[name] += n
                    frames[name] += int(n > 0)
            counts[role] = dict(gt_counts=current,frames_with_class=frames)
        report['screen_class_coverage'] = counts
        # Check local-coordinate geometry against the repository's actual box corners.
        from mmdet3d.core.bbox import LiDARInstance3DBoxes
        boxes = torch.tensor([[4.,2.,-1.,2.,4.,1.5,.4]])
        relative = torch.cartesian_prod(torch.tensor([-.5,.5]),torch.tensor([-.5,.5]),torch.tensor([-.5,.5]))
        a = core.local_points(boxes, relative[None])[0].numpy()
        b = LiDARInstance3DBoxes(boxes).corners[0].numpy()
        import numpy as np
        a = a[np.lexsort(a.T[::-1])]
        b = b[np.lexsort(b.T[::-1])]
        if not np.allclose(a,b,atol=2e-6):
            raise RuntimeError('local sampling does not match framework box corners')
        report['framework_corners_match'] = True
    protocol.write_json(args.out, report)
    print(json.dumps(report, indent=2))


def smoke(args, plan):
    gpu = gpu_guard(args.gpu)
    import torch
    from mmdet3d.models.detectors.R4Det import R4Det
    seed_all(plan['seed'])
    model, cfg = source_model(plan, args.out.parent, cuda=True)
    dataset = dataset_for(plan, 'train')
    split = protocol.read_json(ROOT / plan['split_file'])
    indices = [split['fit'][0],split['fit'][3],split['fit'][len(split['fit'])//2]]
    before = tensor_digest(model)
    optimizer = torch.optim.AdamW(model.box_query_reader.parameters(), lr=plan['optimizer']['lr'])
    checks, rows = [], []
    core = standalone('reader')
    a = torch.tensor([[4.,2.,-1.,2.,4.,2.,.4],[4.5,1.,-.6,3.,6.,3.,-.7]])
    b = a.clone();b[:,0] += .7;b[:,6] -= .25
    for three_d in (False,True):
        checks.append(torch.allclose(core.overlaps(a,b,three_d),core.overlaps(a.cuda(),b.cuda(),three_d).cpu(),atol=2.e-5,rtol=0))
    delta_before = [layer.delta.weight.detach().clone() for layer in model.box_query_reader.layers]
    for index in indices:
        data = batch_for(dataset, index)
        raw_points = data['points'][0][-1].detach().clone()
        model.eval()
        with torch.no_grad():
            baseline, observation = observe(model, data)
            with model.frozen_source_mode():
                reference = R4Det.simple_test(model, data['points'], copy.deepcopy(data['img_metas']), data['img'])
            identity = model.simple_test(data['points'], data['img_metas'], data['img'])
        # Every iteration has possibly-trained reader weights, so compare exact
        # identity only on the first step; bypass identity on every sample.
        checks.append(same_predictions(baseline,reference))
        checks.append(torch.equal(raw_points,observation['points'][0]))
        if index == indices[0]:
            checks.append(same_predictions(baseline,identity))
        old_mode = model.box_query_mode
        model.box_query_mode = 'identity'
        with torch.no_grad():
            bypass = model.simple_test(data['points'], data['img_metas'], data['img'])
        model.box_query_mode = old_mode
        checks.append(same_predictions(baseline,bypass))
        protected = (baseline[0]['pts_bbox']['labels_3d'] < 2)
        checks.append(torch.equal(baseline[0]['pts_bbox']['boxes_3d'].tensor[protected],
                                  identity[0]['pts_bbox']['boxes_3d'].tensor[protected]))
        model.train(True)
        optimizer.zero_grad()
        losses = model.forward_train(**data)
        loss = sum(losses.values())
        checks.append(bool(torch.isfinite(loss)))
        loss.backward()
        checks.append(all(p.grad is None for n,p in model.named_parameters()
                          if not n.startswith('box_query_reader.')))
        checks.append(all(p.grad is None or bool(torch.isfinite(p.grad).all())
                          for p in model.box_query_reader.parameters()))
        grad_norm = torch.nn.utils.clip_grad_norm_(model.box_query_reader.parameters(),plan['optimizer']['grad_clip'])
        checks.append(bool(torch.isfinite(grad_norm)))
        optimizer.step()
        rows.append(dict(index=index,loss=float(loss.detach()),
                         losses={k:float(v.detach()) for k,v in losses.items()},grad_norm=float(grad_norm),
                         bev_shape=list(observation['bev'].shape),
                         image_shapes=[list(f.shape) for f in observation['img_feats']],
                         full_cache_bytes_per_frame=sum(f[0].numel()*2 for f in observation['img_feats'])+
                         observation['bev'][0].numel()*2))
    geometry_updated = any(not torch.equal(old,layer.delta.weight) for old,layer in zip(delta_before,model.box_query_reader.layers))
    checks.append(geometry_updated)
    checks.append(tensor_digest(model) == before)
    report = dict(plan_sha256=protocol.sha256(args.plan), real_data=True, passed=all(checks),
                  checks=checks, rows=rows,gpu=gpu, geometry_parameters_updated=geometry_updated, source_parameters_unchanged=checks[-1],source_parameter_sha256=before,
                  anomaly_effective=torch.is_anomaly_enabled(), peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20)
    protocol.write_json(args.out,report)
    if not report['passed']:
        raise RuntimeError('real-data smoke failed; see report')
    print(json.dumps(report,indent=2))


def export_indices(args, plan, count):
    if args.limit < 0:
        raise RuntimeError('limit must be nonnegative')
    if args.screen_sample:
        if args.kind != 'features' or args.split != 'train' or args.limit:
            raise RuntimeError('screen-sample requires train features and no --limit')
        split = protocol.read_json(ROOT / plan['split_file'])
        return sorted(split['screen_fit'] + split['screen_calibration'])
    return list(range(min(args.limit or count, count)))


def export(args, plan):
    gpu_guard(args.gpu)
    import torch
    seed_all(plan['seed'])
    if args.out.exists():
        raise RuntimeError('export destination exists; no overwrite/implicit resume')
    args.out.mkdir(parents=True)
    model, cfg = source_model(plan, args.out, cuda=True)
    dataset = dataset_for(plan, args.split)
    indices = export_indices(args, plan, len(dataset))
    records, files, predicted_bytes = [], [], None
    started = time.time()
    for step, index in enumerate(indices):
        data = batch_for(dataset, index)
        with torch.no_grad():
            baseline, observation = observe(model, data)
        record = sample_record(dataset, index, baseline, observation if args.kind == 'features' else None, data)
        if args.kind == 'features':
            path = args.out / ('%06d.pt' % index)
            torch.save(record, path)
            files.append(dict(index=index, path=path.name, sha256=protocol.sha256(path), sample_id=record['sample_id']))
            if step == 0:
                predicted_bytes = path.stat().st_size * len(indices)
                free = shutil.disk_usage(args.out).free
                allowed = free - plan['storage_reserve_gib'] * 2**30
                if predicted_bytes > allowed:
                    raise RuntimeError('requested feature cache exceeds free disk/reserve; choose --screen-sample or smaller pilot')
            if shutil.disk_usage(args.out).free < plan['storage_reserve_gib'] * 2**30:
                raise RuntimeError('feature cache reached disk reserve; stopping')
        else:
            records.append(record)
        if step % 50 == 0:
            print('export', step + 1, '/', len(indices), flush=True)
    if args.kind == 'predictions':
        path = args.out / 'predictions.pt'
        torch.save(records, path)
        files = [dict(path=path.name, sha256=protocol.sha256(path))]
    manifest = dict(version=1, plan_sha256=protocol.sha256(args.plan), split=args.split, kind=args.kind,
                    full_dataset=indices == list(range(len(dataset))), screen_subset=args.screen_sample,
                    indices=indices, count=len(indices), dataset_count=len(dataset), files=files,
                    source_parameter_sha256=tensor_digest(model), legacy_box3d=training_old_version.get_old_version(),
                    pipeline_gt_coordinates_verified=True,
                    predicted_requested_cache_bytes=predicted_bytes, seconds=time.time()-started)
    protocol.write_json(args.out / 'manifest.json', manifest)
    print(json.dumps({k:v for k,v in manifest.items() if k not in ('files', 'indices')}, indent=2))


def load_manifest(path, plan_path, kind=None, full=True):
    data = protocol.read_json(path / 'manifest.json')
    if data['plan_sha256'] != protocol.sha256(plan_path) or (kind and data['kind'] != kind):
        raise RuntimeError('cache provenance/kind mismatch')
    if full and not data['full_dataset']:
        raise RuntimeError('pilot/incomplete cache cannot enter formal fit/AP gate')
    plan = protocol.read_json(plan_path)
    if (data.get('source_parameter_sha256') != plan.get('expected_source_parameter_sha256') or
            data.get('legacy_box3d') is not True or not data.get('pipeline_gt_coordinates_verified')):
        raise RuntimeError('cache source/legacy coordinates not verified')
    indices = data['indices']
    if len(indices) != data['count'] or indices != sorted(set(indices)):
        raise RuntimeError('cache index coverage/uniqueness mismatch')
    if data['full_dataset'] and indices != list(range(data['dataset_count'])):
        raise RuntimeError('cache falsely claims full coverage')
    if data['kind'] == 'features' and [f['index'] for f in data['files']] != indices:
        raise RuntimeError('feature manifest order/coverage mismatch')
    if len({f['path'] for f in data['files']}) != len(data['files']):
        raise RuntimeError('duplicate cache filenames')
    for item in data['files']:
        if protocol.sha256(path / item['path']) != item['sha256']:
            raise RuntimeError('cache shard changed: ' + item['path'])
    return data


def load_record(path, item):
    import torch
    record = torch.load(path / item['path'], map_location='cpu')
    if record['index'] != item['index'] or record['sample_id'] != item['sample_id']:
        raise RuntimeError('cache record/manifest sample mismatch')
    return record


def official_predictions(records, boxes=None):
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    return [dict(pts_bbox=dict(boxes_3d=LiDARInstance3DBoxes(r['boxes'] if boxes is None else boxes[i]),
                              scores_3d=r['scores'],labels_3d=r['labels'])) for i,r in enumerate(records)]


def evaluate(dataset, predictions, out):
    # Use the project's unchanged evaluator, not a best-IoU proxy.
    return {k:float(v) for k,v in dataset.evaluate(predictions,pklfile_prefix=str(out)).items()}


def main_ap(metrics):
    key='pts_bbox/KITTI/Overall_3D_moderate'
    if key not in metrics:
        raise RuntimeError('official Overall key missing; do not guess a replacement')
    return metrics[key]


def oracle(args, plan):
    if not args.cpu_only:
        gpu_guard(args.gpu)
    import torch
    core=standalone('reader')
    manifest=load_manifest(args.dump,args.plan,'predictions',full=not args.cpu_only)
    records=torch.load(args.dump/'predictions.pt',map_location='cpu')
    if manifest['split']!='val':
        raise RuntimeError('G0 must use the registered validation split')
    if [r['index'] for r in records] != manifest['indices']:
        raise RuntimeError('prediction dump order/coverage mismatch')
    output={name:[] for name in ['z','z_h','z_h_dims','bounded_z_h_dims']}
    for record in records:
        original=record['boxes'];labels=record['labels'];gt=record['gt_boxes'];gl=record['gt_labels']
        for name in output:
            modified=original.clone()
            for cls in (2,3):
                pi=(labels==cls).nonzero().flatten(); gi=(gl==cls).nonzero().flatten()
                if not len(pi) or not len(gi):continue
                value,assigned=core.overlaps(original[pi],gt[gi],False).max(-1)
                keep=value>=plan['reader']['assign_bev_iou']
                indices=pi[keep];target=gt[gi[assigned[keep]]]
                if not len(indices):continue
                new=original[indices].clone()
                if name in ('z_h','z_h_dims','bounded_z_h_dims'):new[:,5]=target[:,5]
                if name in ('z_h_dims','bounded_z_h_dims'):new[:,3:5]=target[:,3:5]
                new[:,2]=core.box_centres(target)[:,2]-new[:,5]/2
                if name == 'bounded_z_h_dims':
                    base = original[indices]
                    requested = torch.cat(((core.box_centres(new)[:,2:3]-core.box_centres(base)[:,2:3])/base[:,5:6],
                                           (new[:,3:6]/base[:,3:6]).log()),-1)
                    # Match the exact reader's attainable total bounds, not an unbounded GT replacement.
                    ratio = requested / requested.new_tensor(plan['reader']['bounds'])
                    code = ratio.clamp(-1+1.e-6,1-1.e-6).atanh()
                    new = core.update_boxes(base, code, plan['reader']['bounds'])
                before=core.overlaps(original[indices],target).diagonal()
                after=core.overlaps(new,target).diagonal()
                modified[indices]=torch.where((after>=before)[:,None],new,original[indices])
            output[name].append(modified)
    report=dict(plan_sha256=protocol.sha256(args.plan),full_val=manifest['full_dataset'],
                reference_ap_verified=False,best_oracle_gain=None,bounded_oracle_gain=None,
                source_parameter_sha256=manifest['source_parameter_sha256'],
                caveat='GT attribute replay, fixed scores/slots, greedy matching; NOT deployable or strict mathematical upper bound')
    args.out.parent.mkdir(parents=True,exist_ok=True)
    torch.save(output,args.out.with_suffix('.pt'))
    if not args.cpu_only:
        dataset=dataset_for(plan,'val')
        baseline=evaluate(dataset,official_predictions(records),args.out.parent/'oracle_base')
        reference=main_ap(baseline)
        report.update(baseline=baseline,reference_ap_verified=abs(reference-plan['expected_source_overall_3d'])<=plan['source_ap_tolerance'])
        report['oracles']={name:evaluate(dataset,official_predictions(records,boxes),args.out.parent/('oracle_'+name)) for name,boxes in output.items()}
        report['best_oracle_gain']=max(main_ap(v)-reference for v in report['oracles'].values())
        report['bounded_oracle_gain']=main_ap(report['oracles']['bounded_z_h_dims'])-reference
    protocol.write_json(args.out,report)
    print(json.dumps(report,indent=2))


def make_gate(args,plan):
    smoke_report=protocol.read_json(args.smoke)
    oracle_report=protocol.read_json(args.oracle)
    for report in (smoke_report,oracle_report):
        if report.get('plan_sha256')!=protocol.sha256(args.plan):
            raise RuntimeError('evidence belongs to a different protocol')
    gate=dict(ready=True,plan_sha256=protocol.sha256(args.plan),
              smoke_report=str(args.smoke.resolve()),oracle_report=str(args.oracle.resolve()),
              evidence_sha256={str(x.resolve()):protocol.sha256(x) for x in [args.smoke,args.oracle]})
    protocol.write_json(args.out,gate)
    try:protocol.validate_gate(args.out,args.plan)
    except Exception:
        args.out.unlink()
        raise
    print('launch gate ready:',args.out)


def to_device(observation,device):
    return {k:([x.to(device).float() for x in v] if k=='img_feats' else
               v.to(device).float() if hasattr(v,'to') else v) for k,v in observation.items()}


def fit_cache(args,plan):
    protocol.validate_gate(args.gate,args.plan)
    gpu_guard(args.gpu)
    import torch
    core=standalone('reader')
    seed_all(plan['seed'])
    tm=load_manifest(args.train_cache,args.plan,'features')
    vm=load_manifest(args.val_cache,args.plan,'features')
    if tm['split']!='train' or vm['split']!='val':
        raise RuntimeError('train/val cache roles swapped')
    split=protocol.read_json(ROOT/plan['split_file'])
    if tm['count']!=len(split['frame_ids']) or vm['count']!=2040:
        raise RuntimeError('cache coverage mismatch')
    if [item['sample_id'] for item in tm['files']] != split['frame_ids']:
        raise RuntimeError('full training cache sample order mismatch')
    if args.out.exists() and not args.resume:
        raise RuntimeError('fit output exists; require explicit resume checkpoint')
    args.out.mkdir(parents=True,exist_ok=True)
    protocol.archive_status(args.out)
    reader=core.BoxQueryReader(**plan['reader']).cuda()
    reader.use_image=args.arm in ('image','both')
    reader.use_radar=args.arm in ('radar','both')
    optimizer=torch.optim.AdamW(reader.parameters(),lr=plan['optimizer']['lr'],weight_decay=plan['optimizer']['weight_decay'])
    start=1
    if args.resume:
        saved=torch.load(args.resume,map_location='cpu')
        if (saved['plan_sha256']!=protocol.sha256(args.plan) or saved['arm']!=args.arm or
                saved['cache_manifests']!=[protocol.sha256(args.train_cache/'manifest.json'),protocol.sha256(args.val_cache/'manifest.json')]):
            raise RuntimeError('resume recipe mismatch')
        reader.load_state_dict(saved['reader']);optimizer.load_state_dict(saved['optimizer'])
        start=saved['reader_epoch']+1
        torch.set_rng_state(saved['rng']);torch.cuda.set_rng_state(saved['cuda_rng'])
    dataset=dataset_for(plan,'val')
    # Stream even this metadata pass: all validation features exceed host RAM.
    static=[]
    for item in vm['files']:
        record=load_record(args.val_cache,item)
        static.append({k:v for k,v in record.items() if k!='observation'})
        del record
    if [r['sample_id'] for r in static] != [int(x['image']['image_idx']) for x in dataset.data_infos]:
        raise RuntimeError('validation cache sample order mismatch')
    baseline=evaluate(dataset,official_predictions(static),args.out/'baseline')
    if abs(main_ap(baseline)-plan['expected_source_overall_3d'])>plan['source_ap_tolerance']:
        raise RuntimeError('cached baseline AP does not reproduce registered checkpoint')
    protocol.write_json(args.out/'baseline_ap.json',baseline)
    curve_path=args.out/'curve.json'
    curves=protocol.read_json(curve_path) if args.resume else []
    curves=protocol.resume_curve(curves,start,args.out,'reader_epoch')
    if [r['reader_epoch'] for r in curves]!=list(range(1,start)):
        raise RuntimeError('resume curve/checkpoint coverage mismatch')
    for epoch in range(start,plan['reader_epochs']+1):
        reader.train();indices=list(split['fit']);random.Random(plan['seed']+epoch).shuffle(indices)
        total=0.;fit_components={};optimizer.param_groups[0]['lr']=plan['optimizer']['lr']*(.1+.9*.5*(1+math.cos(math.pi*(epoch-1)/plan['reader_epochs'])))
        for index in indices:
            record=load_record(args.train_cache,tm['files'][index])
            obs=to_device(record['observation'],'cuda')
            mask=(record['labels']==2)|(record['labels']==3)
            boxes=record['boxes'][mask].cuda();labels=record['labels'][mask].cuda();scores=record['scores'][mask].cuda()
            optimizer.zero_grad();result=reader(boxes,scores,labels,obs)
            losses=reader.loss(result,boxes,labels,record['gt_boxes'].cuda(),record['gt_labels'].cuda())
            loss=sum(losses.values())
            if not torch.isfinite(loss):raise RuntimeError('nonfinite reader loss')
            loss.backward();norm=torch.nn.utils.clip_grad_norm_(reader.parameters(),plan['optimizer']['grad_clip'])
            if not torch.isfinite(norm):raise RuntimeError('nonfinite reader gradients')
            optimizer.step();total+=float(loss.detach())
            for key,value in losses.items():fit_components[key]=fit_components.get(key,0.)+float(value.detach())
        reader.eval();calibration=0.;calibration_components={}
        with torch.no_grad():
            for index in split['calibration']:
                r=load_record(args.train_cache,tm['files'][index])
                mask=(r['labels']==2)|(r['labels']==3)
                b=r['boxes'][mask].cuda();l=r['labels'][mask].cuda()
                result=reader(b,r['scores'][mask].cuda(),l,to_device(r['observation'],'cuda'))
                current_losses=reader.loss(result,b,l,r['gt_boxes'].cuda(),r['gt_labels'].cuda())
                calibration+=float(sum(current_losses.values()))
                for key,value in current_losses.items():calibration_components[key]=calibration_components.get(key,0.)+float(value)
        outputs={name:[] for name in ('geometry','quality')}
        diagnostics={name:{} for name in outputs}
        with torch.no_grad():
            for file in vm['files']:
                r=load_record(args.val_cache,file);mask=(r['labels']==2)|(r['labels']==3)
                original=r['boxes'];b=original[mask].cuda();l=r['labels'][mask].cuda()
                result=reader(b,r['scores'][mask].cuda(),l,to_device(r['observation'],'cuda'))
                for mode in outputs:
                    chosen=result['boxes']
                    if mode=='quality':chosen=torch.where((result['refined_quality']>result['original_quality']+plan['quality_margin'])[:,None],chosen,b)
                    new=original.clone();new[mask]=chosen.cpu()
                    assert torch.equal(new[~mask],original[~mask])
                    outputs[mode].append(new)
                    stats=core.geometry_diagnostics(original,new,r['labels'],r['gt_boxes'],r['gt_labels'],r['observation']['points'])
                    for group,values in stats.items():
                        target=diagnostics[mode].setdefault(group,{k:0 for k in values})
                        for key,value in values.items():target[key]+=value
        metrics={mode:evaluate(dataset,official_predictions(static,boxes),args.out/('R_ep%d_%s'%(epoch,mode))) for mode,boxes in outputs.items()}
        curves.append(dict(reader_epoch=epoch,fit_loss=total/len(indices),calibration_loss=calibration/len(split['calibration']),
            fit_components={k:v/len(indices) for k,v in fit_components.items()},
            calibration_components={k:v/len(split['calibration']) for k,v in calibration_components.items()},
            metrics=metrics,geometry_proxy_diagnostics=diagnostics))
        protocol.write_json(curve_path,curves)
        checkpoint=dict(reader=reader.state_dict(),optimizer=optimizer.state_dict(),reader_epoch=epoch,
                        source_epoch=plan['source_epoch'],arm=args.arm,plan_sha256=protocol.sha256(args.plan),
                        cache_manifests=[protocol.sha256(args.train_cache/'manifest.json'),protocol.sha256(args.val_cache/'manifest.json')],
                        rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state())
        temporary=args.out/'checkpoint.tmp';torch.save(checkpoint,temporary)
        temporary.replace(args.out/('reader_epoch_%d.pth'%epoch))
        print('reader epoch',epoch,'geometry AP',main_ap(metrics['geometry']),flush=True)
    summary={}
    history=protocol.recorded_curves(args.out,curves)
    for mode in ('geometry','quality'):
        rows=[r for r in curves if 12<=r['reader_epoch']<=16]
        peak=max(history,key=lambda r:main_ap(r['metrics'][mode]))
        saved_peak=max(curves,key=lambda r:main_ap(r['metrics'][mode]))
        summary[mode]=dict(window=[r['reader_epoch'] for r in rows],n=len(rows),
            window_metrics={k:sum(r['metrics'][mode][k] for r in rows)/len(rows) for k in rows[0]['metrics'][mode]},
            all_epoch_peak=dict(value=main_ap(peak['metrics'][mode]),reader_epoch=peak['reader_epoch']),
            best_saved=dict(value=main_ap(saved_peak['metrics'][mode]),reader_epoch=saved_peak['reader_epoch']))
    protocol.write_json(args.out/'summary.json',summary)
    primary=summary['geometry']['window_metrics']
    delta={k:primary[k]-baseline[k] for k in primary}
    effect=(main_ap(primary)-main_ap(baseline)>=plan['target_overall_gain'] and
            all(delta['pts_bbox/KITTI/'+cls+'_3D_moderate_strict']>=0 for cls in ('Car','Truck')) and
            all(abs(delta['pts_bbox/KITTI/'+cls+'_3D_moderate_strict'])<=plan['source_ap_tolerance'] for cls in ('Pedestrian','Cyclist')))
    protocol.write_json(args.out/'FINISHED.json',dict(exit_ok=True,effect_gate_passed=effect,
        last_reader_epoch=plan['reader_epochs'],plan_sha256=protocol.sha256(args.plan),
        primary_window_delta=delta))


def fit_screen(args,plan):
    standalone('screen').run(args,plan,sys.modules[__name__])


def parser():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan',type=Path,default=protocol.DEFAULT_PLAN)
    sub=p.add_subparsers(dest='command',required=True)
    for command in ('preflight','audit-gt','smoke','export','oracle','gate','fit-cache','fit-screen'):
        s=sub.add_parser(command)
        s.add_argument('--out',type=Path,required=True)
        if command in ('smoke','export','oracle','fit-cache','fit-screen'):s.add_argument('--gpu',type=int,default=5)
        if command=='audit-gt':
            s.add_argument('--split',choices=['all','train','val'],default='all')
        if command=='preflight':
            s.add_argument('--build-source',action='store_true')
            s.add_argument('--production-shapes',action='store_true')
        if command=='export':
            s.add_argument('--split',choices=['train','val'],required=True)
            s.add_argument('--kind',choices=['features','predictions'],default='predictions')
            s.add_argument('--limit',type=int,default=0)
            s.add_argument('--screen-sample',action='store_true')
        if command=='oracle':
            s.add_argument('--dump',type=Path,required=True)
            s.add_argument('--cpu-only',action='store_true')
        if command=='gate':
            s.add_argument('--smoke',type=Path,required=True);s.add_argument('--oracle',type=Path,required=True)
        if command=='fit-screen':
            s.add_argument('--screen-cache',type=Path,required=True)
            s.add_argument('--gate',type=Path,required=True)
            s.add_argument('--resume',type=Path)
        if command=='fit-cache':
            s.add_argument('--train-cache',type=Path,required=True);s.add_argument('--val-cache',type=Path,required=True)
            s.add_argument('--gate',type=Path,required=True);s.add_argument('--arm',choices=['bev','image','radar','both'],required=True)
            s.add_argument('--resume',type=Path)
    return p


def main():
    os.chdir(ROOT)
    args=parser().parse_args();plan=protocol.read_json(args.plan)
    out_existed=args.out.exists()
    functions={'preflight':preflight,'audit-gt':audit_gt,'smoke':smoke,'export':export,'oracle':oracle,'gate':make_gate,'fit-cache':fit_cache,'fit-screen':fit_screen}
    try:
        protocol.verify_inputs(plan)
        functions[args.command](args,plan)
    except Exception as exc:
        failure=dict(passed=False,ready=False,real_data=False,command=args.command,
                     plan_sha256=protocol.sha256(args.plan),error=type(exc).__name__+': '+str(exc))
        if args.command in ('preflight','smoke','oracle','gate'):
            protocol.write_json(args.out,failure)
        elif args.out.exists() and (not out_existed or getattr(args,'resume',None)):
            protocol.write_json(args.out/'FAILED.json',failure)
        raise


if __name__=='__main__':
    main()
