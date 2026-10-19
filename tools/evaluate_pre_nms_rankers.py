#!/usr/bin/env python3
"""Single-forward, quota-preserving pre-NMS quality-ranking counterfactual."""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random
import sys
import time

PRIMARY = 'pts_bbox/KITTI/Overall_3D_moderate'
SOURCE = Path(os.environ['R4DET_FROZEN_SOURCE']).resolve()
sys.path.insert(0, str(SOURCE))
import training_old_version
training_old_version.use_old_version()

def _load_rankers():
    path = Path(__file__).with_name('pre_nms_rankers.py')
    spec = importlib.util.spec_from_file_location('_r4det_pre_nms_rankers', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

RANKERS = _load_rankers()
RANKER_MODES = (
    'quota_sqrt_car_truck',
    'quota_quality_car_truck',
    'quota_sqrt_truck',
    'quota_quality_truck',
)


def write(path, value):
    path = Path(path)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + '\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def cpu_output(x):
    import torch
    if isinstance(x, dict):
        return {key: cpu_output(value) for key, value in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(cpu_output(value) for value in x)
    if isinstance(x, torch.Tensor) or hasattr(x, 'tensor'):
        return x.to('cpu')
    return x


def deployment_result(result):
    """Convert a head tuple to the dict returned by the deployed detector."""
    from mmdet3d.core import bbox3d2result
    if not isinstance(result, tuple) or len(result) != 3:
        raise AssertionError('unexpected head result layout')
    bboxes, scores, labels = result
    return bbox3d2result(bboxes, scores, labels)


def deployment_dump(value):
    """Normalize one cached frame to the deployed ``pts_bbox`` mapping."""
    from mmdet3d.core import bbox3d2result
    if isinstance(value, tuple) and len(value) == 3 and not isinstance(value, dict):
        bboxes, scores, labels = value
        return {'pts_bbox': bbox3d2result(bboxes, scores, labels)}
    if isinstance(value, dict) and 'pts_bbox' in value:
        return value
    raise AssertionError('unexpected cached frame output layout')


def ranked_postprocess(head, cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors,
                      input_meta, cfg, mode, selection_stats):
    """Copy the frozen head postprocess, changing only quota-preserving topK."""
    import numpy as np
    import torch
    from mmdet3d.models.dense_heads import anchor3d_head as ah

    if cfg.get('nms_pre', -1) != 1000 or cfg.get('max_num', -1) != 300:
        raise AssertionError('unexpected postprocessing configuration')
    if head.iou_score_fusion:
        raise AssertionError('runner requires the source head to keep score fusion off')
    if len(head._iou_preds) != len(cls_scores):
        raise AssertionError('quality side-channel level mismatch')
    mlvl_bboxes, mlvl_scores, mlvl_dir_scores = [], [], []
    for level, (cls_score, bbox_pred, dir_cls_pred, anchors) in enumerate(
            zip(cls_scores, bbox_preds, dir_cls_preds, mlvl_anchors)):
        if dir_cls_pred is not None:
            dir_cls_flat = dir_cls_pred.permute(1, 2, 0).reshape(-1, 2)
            dir_cls_score = dir_cls_flat.argmax(dim=-1)
        else:
            dir_cls_score = None
        cls_flat = cls_score.permute(1, 2, 0).reshape(-1, head.num_classes)
        scores = cls_flat.sigmoid() if head.use_sigmoid_cls else cls_flat.softmax(-1)
        bbox_flat = bbox_pred.permute(1, 2, 0).reshape(-1, head.box_code_size)
        if dir_cls_score is None:
            dir_cls_score = bbox_flat.new_zeros(bbox_flat.shape[0], dtype=torch.long)
        quality_map = head._iou_preds[level][0]
        if quality_map.ndim != 3 or quality_map.shape[1:] != cls_score.shape[1:]:
            raise AssertionError('quality map layout mismatch')
        quality = quality_map.permute(1, 2, 0).reshape(-1)
        topk_inds, stats = RANKERS.quality_quota_topk(scores, quality, 1000, mode)
        selection_stats[mode]['levels'] += 1
        selection_stats[mode]['replaced'] += stats['replaced']
        selection_stats[mode]['overlap_sum'] += stats['overlap'] * 1000
        for class_id, count in enumerate(stats['quotas']):
            selection_stats[mode]['quotas'][class_id] += count
        anchors = anchors[topk_inds, :]
        bbox_flat = bbox_flat[topk_inds, :]
        scores = scores[topk_inds, :]
        dir_cls_score = dir_cls_score[topk_inds]
        mlvl_bboxes.append(head.bbox_coder.decode(anchors, bbox_flat))
        mlvl_scores.append(scores)
        mlvl_dir_scores.append(dir_cls_score)

    mlvl_bboxes = torch.cat(mlvl_bboxes)
    mlvl_bboxes_for_nms = ah.xywhr2xyxyr(input_meta['box_type_3d'](
        mlvl_bboxes, box_dim=head.box_code_size).bev)
    mlvl_scores = torch.cat(mlvl_scores)
    mlvl_dir_scores = torch.cat(mlvl_dir_scores)
    if head.use_sigmoid_cls:
        padding = mlvl_scores.new_zeros(mlvl_scores.shape[0], 1)
        mlvl_scores = torch.cat([mlvl_scores, padding], dim=1)
    results = ah.box3d_multiclass_nms(
        mlvl_bboxes, mlvl_bboxes_for_nms, mlvl_scores,
        cfg.get('score_thr', 0), cfg.max_num, cfg, mlvl_dir_scores)
    bboxes, scores, labels, dir_scores = results
    if bboxes.shape[0] > 0:
        dir_rot = ah.limit_period(bboxes[..., 6] - head.dir_offset, 0, np.pi)
        bboxes[..., 6] = dir_rot + head.dir_offset + np.pi * dir_scores.to(bboxes.dtype)
    return input_meta['box_type_3d'](bboxes, box_dim=head.box_code_size), scores, labels


class RankingReplayHead:
    """Replay actual output plus quota-preserving rankers from one head call."""
    def __init__(self, head, digest, to_cpu):
        self.head, self.digest, self.to_cpu = head, digest, to_cpu
        self.original = head.get_bboxes_single
        self.calls = 0
        self.record = None
        self.selection_stats = {
            mode: dict(levels=0, replaced=0, overlap_sum=0., quotas=[0, 0, 0, 0])
            for mode in RANKER_MODES
        }

    def __enter__(self):
        def wrapped(cls_scores, bbox_preds, dir_cls_preds, anchors, meta,
                    cfg=None, rescale=False, iou_scores=None):
            self.calls += 1
            active = self.head.test_cfg if cfg is None else cfg
            actual = self.original(cls_scores, bbox_preds, dir_cls_preds, anchors,
                                   meta, cfg, rescale, iou_scores=iou_scores)
            before = self.digest(actual)
            outputs = {'baseline': [self.to_cpu(deployment_result(actual))]}
            for mode in RANKER_MODES:
                result = ranked_postprocess(
                    self.head, cls_scores, bbox_preds, dir_cls_preds, anchors,
                    meta, copy.deepcopy(active), mode, self.selection_stats)
                outputs[mode] = [self.to_cpu(deployment_result(result))]
            if self.digest(actual) != before:
                raise AssertionError('ranking replay mutated deployed output')
            self.record = dict(sample_idx=str(meta['sample_idx']), outputs=outputs)
            return actual
        self.head.get_bboxes_single = wrapped
        return self

    def __exit__(self, *args):
        self.head.get_bboxes_single = self.original


def runtime(args, with_model=True):
    source = Path(os.environ['R4DET_FROZEN_SOURCE']).resolve()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '3' or args.gpu != 3:
        raise ValueError('this run requires the free physical GPU3')
    sys.path.insert(0, str(source))
    import training_old_version
    training_old_version.use_old_version()
    import numpy as np
    import torch
    from mmcv import Config
    from mmdet3d.core.bbox.structures import lidar_box3d, box_3d_mode
    from mmdet3d.models.dense_heads import anchor3d_head as ah
    from mmdet3d.models.dense_heads.anchor3d_head import Anchor3DHead
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg, setup_multi_processes
    if not (lidar_box3d.TRAINING_OLD_VERSION and box_3d_mode.TRAINING_OLD_VERSION):
        raise AssertionError(
            'legacy Box3D import order failed: '
            f'training={training_old_version.__file__}, mmdet3d={ah.__file__}, '
            f'lidar={lidar_box3d.__file__}={lidar_box3d.TRAINING_OLD_VERSION}, '
            f'mode={box_3d_mode.__file__}={box_3d_mode.TRAINING_OLD_VERSION}, '
            f'sys_path={sys.path[:5]}')
    for name, module in list(sys.modules.items()):
        if name == 'training_old_version' or name.split('.')[0] in ('mmdet3d', 'me_rssm'):
            path = getattr(module, '__file__', None)
            if path and source not in Path(path).resolve().parents:
                raise AssertionError('project import escaped frozen source: ' + str(path))
    base = Path(args.base)
    plan = json.loads((base / 'preregistration.json').read_text())
    cfg = compat_cfg(Config.fromfile(plan['config']))
    setup_multi_processes(cfg)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.cuda.set_device(0); torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.autograd.set_detect_anomaly(False)
    cfg.model.pretrained, cfg.model.train_cfg = None, None
    cfg.data.val.test_mode = True
    cfg.model.meta_info = dict(project_name=Path(plan['config']).stem,
                               figures_path=str(base / 'figures'))
    (base / 'figures').mkdir(exist_ok=True)
    cfg.dump(str(base / 'resolved_config.py'))
    dataset = __import__('mmdet3d.datasets', fromlist=['build_dataset']).build_dataset(cfg.data.val)
    if len(dataset) != 2040 or tuple(dataset.CLASSES) != ('Pedestrian', 'Cyclist', 'Car', 'Truck'):
        raise AssertionError('dataset identity changed')
    paths = (plan['config'], plan['checkpoint'], cfg.data.val.ann_file,
             source / 'mmdet3d/models/dense_heads/anchor3d_head.py',
             source / 'mmdet3d/datasets/TJ4D_dataset.py',
             source / 'mmdet3d/core/evaluation/kitti_utils/eval.py',
             __file__, Path(__file__).with_name('pre_nms_rankers.py'))
    hashes = {str(Path(path).resolve()): sha(path) for path in paths}
    for path, expected in plan['expected_input_hashes'].items():
        if sha(path) != expected:
            raise AssertionError('preregistered input/source changed: ' + path)
    write(base / 'inputs.json', dict(hashes=hashes, source_root=str(source),
                                    source_commit=plan['source_commit'], checkpoint_epoch=16,
                                    gpu=3, seed=0, split='val', arms=['baseline'] + list(RANKER_MODES)))
    if not with_model:
        return base, plan, cfg, dataset, None, None, None, None, hashes, torch, ah
    model = __import__('mmdet3d.models', fromlist=['build_model']).build_model(
        cfg.model, test_cfg=cfg.get('test_cfg'))
    from mmcv.runner import load_checkpoint
    checkpoint = load_checkpoint(model, plan['checkpoint'], map_location='cpu')
    state = checkpoint['state_dict']
    if all(key.startswith('module.') for key in state):
        state = {key[7:]: value for key, value in state.items()}
    actual = model.state_dict()
    allowed = {'cross_attention.offset_bounds', 'cross_attention.z_refs', 'cross_attention._pos_enc'}
    if set(actual) - set(state) or set(state) - set(actual) - allowed:
        raise AssertionError('checkpoint key mismatch')
    if any(not torch.equal(value.cpu(), state[key].cpu()) for key, value in actual.items()):
        raise AssertionError('loaded model differs from checkpoint')
    for key in set(state) - set(actual):
        value = model
        for component in key.split('.'):
            value = getattr(value, component)
        if not torch.equal(value.cpu(), state[key].cpu()):
            raise AssertionError('historical geometric constant changed: ' + key)
    if checkpoint.get('meta', {}).get('epoch') != 16:
        raise AssertionError('wrong checkpoint epoch')
    model.CLASSES = dataset.CLASSES
    head = model.pts_bbox_head
    if not isinstance(head, Anchor3DHead) or head.test_cfg.nms_pre != 1000 or head.test_cfg.max_num != 300:
        raise AssertionError('unexpected source head/postprocessing')
    if head.iou_score_fusion or not head.use_iou_branch:
        raise AssertionError('unfused legacy quality branch required')
    return base, plan, cfg, dataset, model, checkpoint, state, actual, hashes, torch, ah


def evaluate_and_summarize(base, plan, cfg, dataset, outputs, selection_stats,
                           inference_seconds, mean_forward_ms, hashes,
                           dump_paths=None, scope='full counterfactual'):
    from me_rssm.sanity.eval_dump_c import eval_kwargs_from_cfg
    results = {}
    for name, values in outputs.items():
        eval_started = time.monotonic()
        metrics = {key: float(value) for key, value in dataset.evaluate(
            values, **eval_kwargs_from_cfg(
                cfg, 'bbox', {'pklfile_prefix': str(base / (name + '_kitti'))})).items()}
        if PRIMARY not in metrics:
            raise AssertionError('official Overall AP key missing')
        report = dict(status='complete', arm=name, gpu=3, n_frames=len(values),
                      checkpoint_epoch=16, source_commit=plan['source_commit'],
                      metrics=metrics, inference_seconds=inference_seconds,
                      evaluation_seconds=time.monotonic() - eval_started,
                      mean_forward_ms=mean_forward_ms,
                      window_mean='N/A: no training epochs',
                      all_epoch_peak='N/A: no training curve',
                      best_saved='N/A: no training curve',
                      dump=dump_paths.get(name) if dump_paths else None)
        write(base / (name + '.json'), report)
        results[name] = report
        print('[rankers] AP', name, metrics[PRIMARY], flush=True)
    if any(sha(path) != digest for path, digest in hashes.items()):
        raise AssertionError('shared inputs/source changed during run')
    reference = json.loads((base / 'reference_metrics.json').read_text())
    mismatches = {key: dict(expected=value, actual=results['baseline']['metrics'].get(key))
                  for key, value in reference.items()
                  if results['baseline']['metrics'].get(key) != value}
    baseline_ap = results['baseline']['metrics'][PRIMARY]
    arms = {}
    for name, report in results.items():
        arms[name] = dict(
            overall_3d_moderate=report['metrics'][PRIMARY],
            delta_vs_baseline=report['metrics'][PRIMARY] - baseline_ap,
            by_class={
                cls: report['metrics'][
                    'pts_bbox/KITTI/' + cls + '_3D_moderate' +
                    ('_loose' if cls in ('Pedestrian', 'Cyclist') else '_strict')]
                for cls in ('Pedestrian', 'Cyclist', 'Car', 'Truck')})
    best_name = max(RANKER_MODES, key=lambda name: results[name]['metrics'][PRIMARY])
    best_delta = results[best_name]['metrics'][PRIMARY] - baseline_ap
    baseline_class = arms['baseline']['by_class']
    class_deltas = {
        cls: arms[best_name]['by_class'][cls] - baseline_class[cls]
        for cls in baseline_class}
    transfer_guard_pass = bool(
        class_deltas['Pedestrian'] >= -plan['transfer_guard']['max_pedestrian_or_cyclist_drop']
        and class_deltas['Cyclist'] >= -plan['transfer_guard']['max_pedestrian_or_cyclist_drop']
        and max(class_deltas['Car'], class_deltas['Truck'])
        >= plan['transfer_guard']['min_car_or_truck_gain'])
    summary = dict(
        status='complete', source_epoch=16, source_commit=plan['source_commit'],
        total_source_forward_calls=2040,
        baseline_matches_reference_exactly=not mismatches,
        baseline_mismatches=mismatches, baseline_ap=baseline_ap,
        best_ranker=best_name, best_delta=best_delta,
        best_class_deltas_vs_baseline=class_deltas,
        delta_gate=bool(best_delta >= plan['success_delta']),
        transfer_guard_pass=transfer_guard_pass,
        success_gate=bool(not mismatches and best_delta >= plan['success_delta']
                          and transfer_guard_pass),
        arms=arms, selection_stats=selection_stats, scope=scope)
    write(base / 'summary.json', summary)
    write(base / 'progress.json', dict(
        status='complete', completed=2040, expected=2040, gpu=3,
        baseline_ap=baseline_ap, best_ranker=best_name, best_delta=best_delta,
        success_gate=summary['success_gate']))
    print('[rankers] COMPLETE', json.dumps(summary, indent=2), flush=True)
    return summary


def evaluate_existing(args):
    from mmcv.fileio import dump, load
    base, plan, cfg, dataset, _, _, _, _, hashes, _, _ = runtime(
        args, with_model=False)
    outputs = {}
    dump_paths = {}
    for name in ['baseline'] + list(RANKER_MODES):
        source = base / (name + '.pkl')
        values = load(str(source))
        if len(values) != 2040:
            raise AssertionError(f'{name} dump does not contain 2040 frames')
        normalized = [deployment_dump(value) for value in values]
        target = base / (name + '_deployment.pkl')
        dump(normalized, str(target))
        outputs[name] = normalized
        dump_paths[name] = str(target)
    stats_path = base / 'selection_stats.json'
    selection_stats = json.loads(stats_path.read_text()) if stats_path.exists() else None
    progress_path = base / 'progress.json'
    progress = json.loads(progress_path.read_text()) if progress_path.exists() else {}
    return evaluate_and_summarize(
        base, plan, cfg, dataset, outputs, selection_stats,
        progress.get('inference_elapsed_seconds'), progress.get('mean_forward_ms'),
        hashes, dump_paths=dump_paths,
        scope='same-checkpoint, single-forward, quota-preserving pre-NMS ranking counterfactual; evaluation from cached head outputs')


def run(args):
    if args.evaluate_only:
        return evaluate_existing(args)
    import numpy as np
    import torch
    from mmcv import dump
    from mmcv.parallel import MMDataParallel
    from mmdet3d.datasets import build_dataloader
    from mmdet3d.models import build_model
    from tools.audit_pre_nms_recall import tensor_digest

    base, plan, cfg, dataset, model, checkpoint, state, loaded_state, hashes, torch, ah = runtime(args)
    out = base
    progress = dict(status='initializing', completed=0, expected=2040, gpu=3)
    write(out / 'progress.json', progress)
    before = tensor_digest(model.state_dict())
    model = MMDataParallel(model.cuda().eval(), device_ids=[0]).eval()
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=2,
                              dist=False, shuffle=False, seed=0)
    outputs = {name: [] for name in ['baseline'] + list(RANKER_MODES)}
    sample_ids = []
    forward_seconds = 0.
    inference_started = time.monotonic()
    with RankingReplayHead(model.module.pts_bbox_head, tensor_digest, cpu_output) as replay:
        with torch.no_grad():
            for index, data in enumerate(loader):
                meta = data['img_metas']
                while not isinstance(meta, dict):
                    meta = meta.data if hasattr(meta, 'data') else meta[-1]
                sample_id = str(meta['sample_idx'])
                expected = str(dataset.data_infos[index]['image']['image_idx'])
                if sample_id != expected:
                    raise AssertionError('loader/GT identity changed')
                torch.cuda.synchronize(); tick = time.monotonic()
                model(return_loss=False, rescale=True, **data)
                torch.cuda.synchronize(); forward_seconds += time.monotonic() - tick
                if replay.calls != index + 1 or replay.record is None:
                    raise AssertionError('missing head replay record')
                if set(replay.record['outputs']) != set(outputs):
                    raise AssertionError('replay arm set changed')
                for name in outputs:
                    frame_outputs = replay.record['outputs'][name]
                    if not isinstance(frame_outputs, list) or len(frame_outputs) != 1:
                        raise AssertionError(f'arm {name} must emit exactly one prediction per frame')
                    outputs[name].extend(frame_outputs)
                sample_ids.append(sample_id)
                if index == 0 or (index + 1) % 50 == 0:
                    progress.update(status='inference', completed=index + 1,
                                    inference_elapsed_seconds=time.monotonic() - inference_started,
                                    mean_forward_ms=1000 * forward_seconds / (index + 1))
                    write(out / 'progress.json', progress)
                    print('[rankers]', json.dumps(progress), flush=True)
        selection_stats = replay.selection_stats
    inference_seconds = time.monotonic() - inference_started
    if any(len(value) != 2040 for value in outputs.values()) or len(set(sample_ids)) != 2040:
        raise AssertionError('incomplete arm outputs')
    after = tensor_digest(model.module.state_dict())
    if before != after:
        raise AssertionError('inference changed model state')
    for name, values in outputs.items():
        dump(values, str(out / (name + '.pkl')))
    write(out / 'sample_ids.json', sample_ids)
    for stats in selection_stats.values():
        stats['mean_overlap'] = stats.pop('overlap_sum') / max(stats['levels'], 1)
        stats['replaced_fraction'] = stats['replaced'] / max(stats['levels'] * 1000, 1)
    write(out / 'selection_stats.json', selection_stats)
    del loader, model, checkpoint, state, loaded_state
    torch.cuda.empty_cache()
    progress.update(status='official_evaluation', completed=2040)
    write(out / 'progress.json', progress)
    return evaluate_and_summarize(
        base, plan, cfg, dataset, outputs, selection_stats, inference_seconds,
        1000 * forward_seconds / 2040, hashes,
        dump_paths={name: str(out / (name + '.pkl')) for name in outputs},
        scope='same-checkpoint, single-forward, quota-preserving pre-NMS ranking counterfactual; not training')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--gpu', type=int, choices=(3,), required=True)
    parser.add_argument('--evaluate-only', action='store_true',
                        help='reuse cached per-arm head outputs and only normalize/evaluate them')
    args = parser.parse_args()
    try:
        run(args)
    except Exception as exc:
        base = Path(args.base)
        if base.exists():
            write(base / 'failure.json', dict(status='failed', error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
