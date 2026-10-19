#!/usr/bin/env python3
"""Frozen-source, inference-only topK budget comparison; no model source edits."""
import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time

SOURCE = Path(os.environ['R4DET_FROZEN_SOURCE']).resolve()
sys.path.insert(0, str(SOURCE))
# Also runs before project imports in spawned dataloader workers.
import training_old_version
training_old_version.use_old_version()

PRIMARY = 'pts_bbox/KITTI/Overall_3D_moderate'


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


def configure_budget(cfg, budget):
    before = copy.deepcopy(cfg.model.test_cfg.pts)
    if before.nms_pre != 1000 or before.max_num != 300:
        raise ValueError('unexpected source candidate budget/cap')
    cfg.model.test_cfg.pts.nms_pre = budget
    expected = copy.deepcopy(before)
    expected.nms_pre = budget
    if cfg.model.test_cfg.pts != expected:
        raise AssertionError('unexpected postprocessing change')
    return before


def cpu_output(x):
    import torch
    if isinstance(x, dict):
        return {k: cpu_output(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(cpu_output(v) for v in x)
    if isinstance(x, torch.Tensor) or hasattr(x, 'tensor'):
        return x.to('cpu')
    return x


def run_arm(args):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(args.gpu) or args.gpu not in (5, 6, 7):
        raise ValueError('one explicitly assigned GPU5/6/7 required')
    import numpy as np
    import torch
    from mmcv import Config, dump
    from mmcv.parallel import MMDataParallel
    from mmcv.runner import load_checkpoint
    from mmdet3d.datasets import build_dataset, build_dataloader
    from mmdet3d.models import build_model
    from mmdet3d.core.bbox.structures import lidar_box3d, box_3d_mode
    from tools.audit_pre_nms_recall import tensor_digest
    from me_rssm.sanity.eval_dump_c import eval_kwargs_from_cfg
    try:
        from mmdet.utils import compat_cfg, setup_multi_processes
    except ImportError:
        from mmdet3d.utils import compat_cfg, setup_multi_processes
    if not (lidar_box3d.TRAINING_OLD_VERSION and box_3d_mode.TRAINING_OLD_VERSION):
        raise AssertionError('legacy Box3D must be active before imports')
    for name, module in list(sys.modules.items()):
        if name == 'training_old_version' or name.split('.')[0] in ('mmdet3d', 'me_rssm'):
            path = getattr(module, '__file__', None)
            if path and SOURCE not in Path(path).resolve().parents:
                raise AssertionError('project import escaped frozen source: ' + str(path))
    out = Path(args.base) / ('topk_%d' % args.budget)
    out.mkdir(exist_ok=False)
    started = time.monotonic()
    progress = dict(status='initializing', budget=args.budget, gpu=args.gpu, completed=0, expected=2040)
    write(out / 'progress.json', progress)
    cfg = compat_cfg(Config.fromfile(args.config))
    setup_multi_processes(cfg)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    torch.cuda.set_device(0)
    torch.set_num_threads(1)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.autograd.set_detect_anomaly(False)
    original_post = configure_budget(cfg, args.budget)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None
    cfg.data.val.test_mode = True
    cfg.model.meta_info = dict(project_name=Path(args.config).stem, figures_path=str(out / 'figures'))
    (out / 'figures').mkdir()
    cfg.dump(str(out / 'resolved_config.py'))
    dataset = build_dataset(cfg.data.val)
    if len(dataset) != 2040 or tuple(dataset.CLASSES) != ('Pedestrian', 'Cyclist', 'Car', 'Truck'):
        raise AssertionError('dataset identity changed')
    paths = (args.config, args.checkpoint, cfg.data.val.ann_file,
             SOURCE / 'mmdet3d/core/evaluation/kitti_utils/eval.py',
             SOURCE / 'mmdet3d/datasets/TJ4D_dataset.py', __file__)
    hashes = {str(Path(p).resolve()): sha(p) for p in paths}
    write(out / 'inputs.json', dict(hashes=hashes, source_root=str(SOURCE),
          source_commit=args.source_commit, checkpoint_epoch=16, original_postprocessing=original_post,
          effective_postprocessing=cfg.model.test_cfg.pts, seed=0, split='val'))
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location='cpu')
    state = checkpoint['state_dict']
    if all(k.startswith('module.') for k in state):
        state = {k[7:]: v for k, v in state.items()}
    actual = model.state_dict()
    allowed = {'cross_attention.offset_bounds', 'cross_attention.z_refs', 'cross_attention._pos_enc'}
    if set(actual) - set(state) or set(state) - set(actual) - allowed:
        raise AssertionError('checkpoint key mismatch')
    if any(not torch.equal(v.cpu(), state[k].cpu()) for k, v in actual.items()):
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
    if model.pts_bbox_head.test_cfg.nms_pre != args.budget or model.pts_bbox_head.iou_score_fusion:
        raise AssertionError('wrong effective head config')
    before = tensor_digest(model.state_dict())
    model = MMDataParallel(model.cuda().eval(), device_ids=[0]).eval()
    loader = build_dataloader(dataset, samples_per_gpu=1, workers_per_gpu=2,
                              dist=False, shuffle=False, seed=0)
    outputs = []; sample_ids = []; forward_seconds = 0.
    inference_started = time.monotonic()
    with torch.no_grad():
        for index, data in enumerate(loader):
            meta = data['img_metas']
            while not isinstance(meta, dict):
                meta = meta.data if hasattr(meta, 'data') else meta[-1]  # current frame is last in N4 history
            sample_id = str(meta['sample_idx'])
            if sample_id != str(dataset.data_infos[index]['image']['image_idx']):
                raise AssertionError('loader/GT identity changed: %s != %s' % (sample_id, dataset.data_infos[index]['image']['image_idx']))
            torch.cuda.synchronize(); tick = time.monotonic()
            result = model(return_loss=False, rescale=True, **data)
            torch.cuda.synchronize(); forward_seconds += time.monotonic() - tick
            if len(result) != 1:
                raise AssertionError('one output per frame required')
            outputs.extend(cpu_output(result)); sample_ids.append(sample_id)
            if index == 0 or (index + 1) % 50 == 0:
                progress.update(status='inference', completed=index + 1,
                                inference_elapsed_seconds=time.monotonic() - inference_started,
                                mean_forward_ms=1000 * forward_seconds / (index + 1))
                write(out / 'progress.json', progress)
                print('[budget]', json.dumps(progress), flush=True)
    inference_seconds = time.monotonic() - inference_started
    if len(outputs) != 2040 or len(set(sample_ids)) != 2040:
        raise AssertionError('incomplete outputs')
    after = tensor_digest(model.module.state_dict())
    if before != after:
        raise AssertionError('inference changed model state')
    dump(outputs, str(out / 'predictions.pkl'))
    write(out / 'sample_ids.json', sample_ids)
    del loader, model, checkpoint, state, actual
    torch.cuda.empty_cache()
    progress.update(status='official_evaluation', completed=2040)
    write(out / 'progress.json', progress)
    eval_start = time.monotonic()
    metrics = {k: float(v) for k, v in dataset.evaluate(outputs, **eval_kwargs_from_cfg(
        cfg, 'bbox', {'pklfile_prefix': str(out / 'kitti')})).items()}
    if PRIMARY not in metrics:
        raise AssertionError('official Overall AP key missing')
    if any(sha(p) != h for p, h in hashes.items()):
        raise AssertionError('shared inputs/source changed during run')
    report = dict(status='complete', budget=args.budget, gpu=args.gpu, n_frames=len(outputs),
                  checkpoint_epoch=16, source_commit=args.source_commit, metrics=metrics,
                  hashes=hashes, state_digest_before=before, state_digest_after=after,
                  inference_seconds=inference_seconds, forward_seconds=forward_seconds,
                  mean_forward_ms=1000 * forward_seconds / len(outputs),
                  evaluation_seconds=time.monotonic() - eval_start,
                  total_seconds=time.monotonic() - started,
                  window_mean='N/A: single checkpoint inference counterfactual, not training',
                  all_epoch_peak='N/A: no training curve; source checkpoint ep16 only')
    write(out / 'report.json', report)
    progress.update(status='complete', overall_3d_moderate=metrics[PRIMARY])
    write(out / 'progress.json', progress)
    print('[budget] COMPLETE', args.budget, metrics[PRIMARY], flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', required=True)
    p.add_argument('--config', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--source-commit', required=True)
    p.add_argument('--gpu', type=int, required=True, choices=(5, 6, 7))
    p.add_argument('--budget', type=int, required=True, choices=(1000, 3000, 6000))
    args = p.parse_args()
    try:
        run_arm(args)
    except Exception as exc:
        out = Path(args.base) / ('topk_%d' % args.budget)
        if out.exists():
            write(out / 'failure.json', dict(status='failed', error=repr(exc)))
        raise


if __name__ == '__main__':
    main()
