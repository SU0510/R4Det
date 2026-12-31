#!/usr/bin/env python3
"""Single-forward, three-budget replay; shard frames before official full-val AP."""
import argparse
import copy
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import evaluate_pre_nms_budget as common  # pins legacy flag before project imports

BUDGETS = (300, 500, 1000)
SOURCE = common.SOURCE
PYTHON = '/home/lurui/envs/miniforge3/envs/r4det/bin/python'


class ReplayHead:
    """Call the unchanged head postprocessor on identical forward-output objects."""
    def __init__(self, head, digest, to_cpu):
        self.head, self.digest, self.to_cpu = head, digest, to_cpu
        self.original = head.get_bboxes_single
        self.calls = self.parity_checks = 0
        self.record = None

    def __enter__(self):
        def wrapped(cls_scores, bbox_preds, dir_cls_preds, anchors, meta,
                    cfg=None, rescale=False, iou_scores=None):
            self.calls += 1
            active = self.head.test_cfg if cfg is None else cfg
            if active['nms_pre'] != 1000 or active['max_num'] != 300:
                raise AssertionError('original head configuration changed')
            def replay(config):
                return self.original(cls_scores, bbox_preds, dir_cls_preds,
                                     anchors, meta, config, rescale,
                                     iou_scores=iou_scores)
            actual = replay(cfg)
            before = self.digest(actual)
            outputs = {1000: self.to_cpu(actual)}
            for budget in (300, 500):
                modified = copy.deepcopy(active)
                modified['nms_pre'] = budget
                outputs[budget] = self.to_cpu(replay(modified))
            if self.digest(actual) != before:
                raise AssertionError('replays mutated original output')
            if (self.calls - 1) % 100 == 0:
                if self.digest(replay(cfg)) != before:
                    raise AssertionError('same-input baseline replay parity failed')
                self.parity_checks += 1
            self.record = dict(sample_idx=str(meta['sample_idx']), outputs=outputs)
            return actual
        self.head.get_bboxes_single = wrapped
        return self

    def __exit__(self, *args):
        self.head.get_bboxes_single = self.original


def runtime(args):
    if args.gpu not in (5, 6, 7) or os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.gpu):
        raise ValueError('one physical GPU5/6/7 must be assigned explicitly')
    import random
    import numpy as np
    import torch
    from mmcv import Config
    from mmdet3d.core.bbox.structures import lidar_box3d, box_3d_mode
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg, setup_multi_processes
    if not (lidar_box3d.TRAINING_OLD_VERSION and box_3d_mode.TRAINING_OLD_VERSION):
        raise AssertionError('legacy Box3D import order failed')
    for name, module in list(sys.modules.items()):
        if name.split('.')[0] in ('mmdet3d', 'me_rssm') or name == 'training_old_version':
            path = getattr(module, '__file__', None)
            if path and SOURCE not in Path(path).resolve().parents:
                raise AssertionError('project import escaped source snapshot: ' + str(path))
    base = Path(args.base)
    plan = json.loads((base / 'preregistration.json').read_text())
    cfg = compat_cfg(Config.fromfile(plan['config']))
    setup_multi_processes(cfg)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.cuda.set_device(0); torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.autograd.set_detect_anomaly(False)
    cfg.data.val.test_mode = True
    hashes = {str(Path(p).resolve()): common.sha(p) for p in
              (plan['config'], plan['checkpoint'], cfg.data.val.ann_file,
               SOURCE / 'mmdet3d/models/dense_heads/anchor3d_head.py',
               SOURCE / 'mmdet3d/datasets/TJ4D_dataset.py',
               SOURCE / 'mmdet3d/core/evaluation/kitti_utils/eval.py',
               __file__, Path(common.__file__).resolve())}
    for p, expected in plan['expected_input_hashes'].items():
        if common.sha(p) != expected:
            raise AssertionError('preregistered input/source changed: ' + p)
    return base, plan, cfg, hashes


def check_hashes(hashes):
    if any(common.sha(p) != value for p, value in hashes.items()):
        raise AssertionError('input/source changed during execution')


def shard(args):
    import torch
    import mmcv
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    from tools.audit_pre_nms_recall import tensor_digest, select_indices
    base, plan, cfg, hashes = runtime(args)
    out = base / ('shard%d' % args.shard)
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    progress = dict(status='initializing', gpu=args.gpu, completed=0, expected=680)
    common.write(out / 'progress.json', progress)
    common.configure_budget(cfg, 1000)
    cfg.model.pretrained = cfg.model.train_cfg = None
    cfg.model.meta_info = dict(project_name=Path(plan['config']).stem, figures_path=str(out / 'figures'))
    (out / 'figures').mkdir()
    dataset = build_dataset(cfg.data.val)
    if len(dataset) != 2040 or tuple(dataset.CLASSES) != ('Pedestrian', 'Cyclist', 'Car', 'Truck'):
        raise AssertionError('unexpected dataset')
    indices = select_indices(len(dataset), args.shard, 3)
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, plan['checkpoint'], map_location='cpu')
    state = checkpoint['state_dict']
    if state and all(k.startswith('module.') for k in state):
        state = {k[7:]: v for k, v in state.items()}
    actual = model.state_dict()
    allowed = {'cross_attention.offset_bounds', 'cross_attention.z_refs', 'cross_attention._pos_enc'}
    if set(actual) - set(state) or set(state) - set(actual) - allowed:
        raise AssertionError('checkpoint key mismatch')
    if any(not torch.equal(v.cpu(), state[k].cpu()) for k, v in actual.items()):
        raise AssertionError('checkpoint value mismatch')
    for key in set(state) - set(actual):
        value = model
        for component in key.split('.'):
            value = getattr(value, component)
        if not torch.equal(value.cpu(), state[key].cpu()):
            raise AssertionError('historical geometric constant differs: ' + key)
    model.CLASSES = dataset.CLASSES
    if model.pts_bbox_head.iou_score_fusion or not model.pts_bbox_head.use_sigmoid_cls:
        raise AssertionError('source scoring path changed')
    before = tensor_digest(model.state_dict())
    if before != plan['expected_model_state_digest']:
        raise AssertionError('model differs from registered source')
    model = MMDataParallel(model.cuda().eval(), device_ids=[0]).eval()
    # Subset preserves the full underlying data_infos used by N4 history lookup.
    loader = build_dataloader(torch.utils.data.Subset(dataset, indices), samples_per_gpu=1,
                              workers_per_gpu=2, dist=False, shuffle=False, seed=0)
    predictions = {k: [] for k in BUDGETS}; sample_ids = []
    with ReplayHead(model.module.pts_bbox_head, tensor_digest, common.cpu_output) as capture:
        for local, data in enumerate(loader):
            capture.record = None
            calls = capture.calls
            with torch.no_grad():
                outputs = model(return_loss=False, rescale=True, **data)
            if len(outputs) != 1 or set(outputs[0]) != {'pts_bbox'} or capture.calls != calls + 1:
                raise AssertionError('requires one frame and one source head call')
            record = capture.record
            index = indices[local]
            expected_id = str(dataset.data_infos[index]['image']['image_idx'])
            if record['sample_idx'] != expected_id:
                raise AssertionError('current-frame identity mismatch')
            for budget in BUDGETS:
                boxes, scores, labels = record['outputs'][budget]
                result = dict(pts_bbox=dict(boxes_3d=boxes, scores_3d=scores, labels_3d=labels))
                if budget == 1000 and tensor_digest(result) != tensor_digest(outputs[0]):
                    raise AssertionError('returned baseline differs from captured original')
                predictions[budget].append(result)
            sample_ids.append(expected_id)
            if local == 0 or (local + 1) % 25 == 0:
                progress.update(status='replaying', completed=local + 1, source_forward_calls=capture.calls,
                                parity_checks=capture.parity_checks, elapsed_seconds=time.monotonic() - started)
                common.write(out / 'progress.json', progress)
                print('[replay]', json.dumps(progress), flush=True)
        parity_checks, forward_calls = capture.parity_checks, capture.calls
    after = tensor_digest(model.module.state_dict())
    if before != after or forward_calls != 680 or len(set(sample_ids)) != 680:
        raise AssertionError('incomplete/non-invariant shard')
    check_hashes(hashes)
    for budget in BUDGETS:
        mmcv.dump(predictions[budget], str(out / ('topk%d.pkl' % budget)))
    common.write(out / 'report.json', dict(status='complete', shard=args.shard, gpu=args.gpu,
        dataset_indices=indices, sample_ids=sample_ids, n_frames=680, source_forward_calls=forward_calls,
        parity_checks=parity_checks, hashes=hashes, state_digest_before=before, state_digest_after=after,
        elapsed_seconds=time.monotonic() - started))
    progress.update(status='complete', completed=680)
    common.write(out / 'progress.json', progress)


def evaluate(args):
    import mmcv
    from mmdet3d.datasets import build_dataset
    from me_rssm.sanity.eval_dump_c import eval_kwargs_from_cfg
    base, plan, cfg, hashes = runtime(args)
    out = base / ('topk_%d' % args.budget)
    out.mkdir(exist_ok=False)
    common.write(out / 'progress.json', dict(status='merging', budget=args.budget))
    dataset = build_dataset(cfg.data.val)
    rows = []; states = set(); all_ids = []
    for i in range(3):
        report = json.loads((base / ('shard%d/report.json' % i)).read_text())
        if report['status'] != 'complete' or report['shard'] != i or report['hashes'] != hashes:
            raise AssertionError('shard source/config mismatch')
        expected = list(range(i, 2040, 3))
        if report['dataset_indices'] != expected or report['n_frames'] != 680 or report['source_forward_calls'] != 680:
            raise AssertionError('shard coverage/forward count mismatch')
        if report['state_digest_before'] != report['state_digest_after'] or report['parity_checks'] < 1:
            raise AssertionError('shard invariance gate failed')
        states.add(report['state_digest_before'])
        outputs = mmcv.load(str(base / ('shard%d/topk%d.pkl' % (i, args.budget))))
        if len(outputs) != 680 or len(report['sample_ids']) != 680:
            raise AssertionError('incomplete shard predictions')
        rows.extend(zip(expected, report['sample_ids'], outputs))
        all_ids.extend(report['sample_ids'])
    rows.sort(key=lambda row: row[0])
    if [row[0] for row in rows] != list(range(2040)) or len(set(all_ids)) != 2040:
        raise AssertionError('merged frames missing/duplicated')
    if states != {plan['expected_model_state_digest']} or len(dataset) != 2040:
        raise AssertionError('source model/dataset mismatch')
    if any(sid != str(dataset.data_infos[index]['image']['image_idx']) for index, sid, _ in rows):
        raise AssertionError('merged frame/GT alignment mismatch')
    outputs = [row[2] for row in rows]
    mmcv.dump(outputs, str(out / 'predictions.pkl'))
    common.write(out / 'sample_ids.json', [row[1] for row in rows])
    common.write(out / 'progress.json', dict(status='official_evaluation', budget=args.budget, completed=2040))
    started = time.monotonic()
    metrics = {k: float(v) for k, v in dataset.evaluate(outputs, **eval_kwargs_from_cfg(
        cfg, 'bbox', {'pklfile_prefix': str(out / 'kitti')})).items()}
    if common.PRIMARY not in metrics:
        raise AssertionError('official Overall AP missing')
    check_hashes(hashes)
    common.write(out / 'report.json', dict(status='complete', budget=args.budget, n_frames=2040,
        metrics=metrics, hashes=hashes, source_commit=plan['source_commit'], checkpoint_epoch=16,
        source_forward_calls_total=2040, evaluation_seconds=time.monotonic() - started,
        window_mean='N/A: no training epochs', all_epoch_peak='N/A: no training curve'))
    common.write(out / 'progress.json', dict(status='complete', budget=args.budget,
        completed=2040, overall_3d_moderate=metrics[common.PRIMARY]))
    print('[replay] AP', args.budget, metrics[common.PRIMARY], flush=True)


def controller(args):
    base = Path(args.base)
    plan = json.loads((base / 'preregistration.json').read_text())
    locks = []
    for gpu in (5, 6, 7):
        lock = open(base.parent / ('.pre_nms_gpu%d.lock' % gpu), 'w')
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB); locks.append(lock)
        text = subprocess.check_output(['nvidia-smi', '-i', str(gpu),
            '--query-gpu=memory.used,utilization.gpu', '--format=csv,noheader,nounits'], text=True)
        memory, utilization = map(int, text.replace(',', ' ').split())
        if memory > 200 or utilization > 5:
            raise RuntimeError('GPU%d occupied; refuse launch: %s' % (gpu, text))
    for phase in ('shard', 'evaluate'):
        jobs = []
        for index, gpu in enumerate((5, 6, 7)):
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), PYTHONPATH=str(SOURCE),
                       R4DET_FROZEN_SOURCE=str(SOURCE), PYTHONWARNINGS='ignore',
                       OMP_NUM_THREADS='1', MKL_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1',
                       NUMBA_CUDA_FORCE_PTX_VERSION='82', NATTEN_LOG_LEVEL='critical')
            tag = 'shard%d' % index if phase == 'shard' else 'topk_%d' % BUDGETS[index]
            extra = ['--shard', str(index)] if phase == 'shard' else ['--budget', str(BUDGETS[index])]
            with (base / (tag + '.log')).open('ab', buffering=0) as log:
                process = subprocess.Popen([PYTHON, __file__, '--base', str(base), '--mode', phase,
                    '--gpu', str(gpu)] + extra, cwd=SOURCE, env=env, stdout=log, stderr=subprocess.STDOUT)
            jobs.append((tag, gpu, process))
        while True:
            common.write(base / 'controller.status.json', dict(status=phase,
                jobs=[dict(tag=tag, gpu=gpu, pid=p.pid, exit_code=p.poll()) for tag, gpu, p in jobs]))
            if all(p.poll() is not None for _, _, p in jobs):
                break
            time.sleep(10)
        if any(p.returncode for _, _, p in jobs):
            raise RuntimeError(phase + ' failed; preserve logs, do not evaluate partial outputs')
    reports = {str(k): json.loads((base / ('topk_%d/report.json' % k)).read_text()) for k in BUDGETS}
    baseline = reports['1000']['metrics']
    previous = json.loads((base / 'reference_metrics.json').read_text())
    mismatches = {k: dict(expected=v, actual=baseline.get(k)) for k, v in previous.items() if baseline.get(k) != v}
    summary = dict(status='complete', source_epoch=16, source_commit=plan['source_commit'],
        total_source_forward_calls=2040, fullval_frames_per_budget=2040,
        baseline_matches_previous_1000_exactly=not mismatches, baseline_mismatches=mismatches,
        arms={k: dict(metrics=r['metrics'], overall_3d_moderate=r['metrics'][common.PRIMARY],
            delta_vs_1000=r['metrics'][common.PRIMARY] - baseline[common.PRIMARY]) for k, r in reports.items()},
        scope='same-forward postprocessing counterfactual; no training; historical exact reproduction unresolved',
        training_window_mean='N/A', training_all_epoch_peak='N/A')
    common.write(base / 'summary.json', summary)
    common.write(base / 'controller.status.json', dict(status='complete', summary=str(base / 'summary.json')))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', required=True)
    p.add_argument('--mode', choices=('controller', 'shard', 'evaluate'), default='controller')
    p.add_argument('--gpu', type=int, choices=(5, 6, 7))
    p.add_argument('--shard', type=int, choices=(0, 1, 2))
    p.add_argument('--budget', type=int, choices=BUDGETS)
    args = p.parse_args()
    if args.mode == 'shard' and args.shard is None or args.mode == 'evaluate' and args.budget is None:
        p.error('shard/evaluate requires --shard/--budget')
    try:
        {'controller': controller, 'shard': shard, 'evaluate': evaluate}[args.mode](args)
    except Exception as exc:
        if args.mode == 'controller':
            path = Path(args.base) / 'controller.status.json'
        else:
            tag = 'shard%d' % args.shard if args.mode == 'shard' else 'topk_%d' % args.budget
            out = Path(args.base) / tag
            out.mkdir(exist_ok=True)
            path = out / 'failure.json'
        common.write(path, dict(status='failed', error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
