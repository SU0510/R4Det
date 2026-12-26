#!/usr/bin/env python3
"""Read-only 3-GPU historical batch-4 source replay. Never writes a fit gate.

Diagnostic artifact only: preserves the active plan and failed run untouched.
"""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
PY = '/home/lurui/envs/miniforge3/envs/r4det/bin/python'


def rank_indices(count, rank):
    if rank not in (0, 1, 2) or count % 12:
        raise RuntimeError('need three historical ranks with complete batches of four')
    return list(range(rank, count, 3))


def merge_records(shards, count):
    records = sorted([r for shard in shards for r in shard], key=lambda r: r['index'])
    if [r['index'] for r in records] != list(range(count)):
        raise RuntimeError('merged replay has duplicate/missing frames')
    return records


def worker(args):
    api = runpy.run_path(str(ROOT / 'tools/box_query.py'))
    p = api['protocol']
    plan = p.read_json(p.DEFAULT_PLAN)
    p.verify_inputs(plan)
    api['gpu_guard'](args.gpu)
    import torch
    from mmcv.parallel import collate, scatter
    api['seed_all'](0)  # historical source run, not reader fitting
    model, cfg = api['source_model'](plan, args.out, cuda=True)
    if cfg.data.val.get('samples_per_gpu') != 4:
        raise RuntimeError('historical batch-4 contract changed')
    dataset = api['dataset_for'](plan, 'val')
    indices = rank_indices(len(dataset), args.rank)
    records = []
    started = time.time()
    for begin in range(0, len(indices), 4):
        ids = indices[begin:begin+4]
        data = scatter(collate([dataset[i] for i in ids], samples_per_gpu=4), [0])[0]
        with torch.no_grad():
            predictions, _ = api['observe'](model, data)
        if len(predictions) != len(ids):
            raise RuntimeError('batch output coverage differs')
        for j, (index, prediction) in enumerate(zip(ids, predictions)):
            api['validate_pipeline_gt'](dataset, index,
                data['gt_bboxes_3d'][j][-1].tensor, data['gt_labels_3d'][j][-1])
            records.append(api['sample_record'](dataset, index, [prediction]))
        if begin % 40 == 0:
            print('rank', args.rank, 'export', len(records), '/', len(indices), flush=True)
    source_hash = api['tensor_digest'](model)
    if source_hash != plan['expected_source_parameter_sha256']:
        raise RuntimeError('source tensors changed')
    torch.save(records, args.out / ('rank%d.pt' % args.rank))
    p.write_json(args.out / ('rank%d.json' % args.rank), dict(
        plan_sha256=p.sha256(p.DEFAULT_PLAN), rank=args.rank, gpu=args.gpu,
        indices=indices, count=len(records), batch_size=4, source_seed=0,
        world_size=3, source_parameter_sha256=source_hash,
        seconds=time.time()-started, peak_cuda_mib=torch.cuda.max_memory_allocated()/2**20))


def main(args):
    api = runpy.run_path(str(ROOT / 'tools/box_query.py'))
    p = api['protocol']
    plan = p.read_json(p.DEFAULT_PLAN)
    p.verify_inputs(plan)
    for gpu in (5, 6, 7):
        api['gpu_guard'](gpu)
    if args.out.exists():
        raise RuntimeError('diagnostic output exists; no overwrite/resume')
    args.out.mkdir(parents=True)
    started = time.time()
    processes = []
    for rank, gpu in enumerate((5, 6, 7)):
        log = open(args.out / ('rank%d.log' % rank), 'xb')
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONWARNINGS='ignore',
            OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMBA_CUDA_FORCE_PTX_VERSION='82')
        child = subprocess.Popen([PY, '-u', __file__, '--out', str(args.out),
            '--rank', str(rank), '--gpu', str(gpu)], env=env, stdout=log,
            stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
        log.close()
        processes.append(child)
    codes = [child.wait() for child in processes]
    if any(codes):
        p.write_json(args.out/'FAILED.json', dict(exit_codes=codes, ready=False))
        raise RuntimeError('replay shard failed; see rank logs')
    # Framework imports happen only after exposing the evaluator's GPU.
    os.environ['CUDA_VISIBLE_DEVICES'] = '5'
    import torch
    shards = []
    for rank in range(3):
        meta = p.read_json(args.out / ('rank%d.json' % rank))
        if meta['plan_sha256'] != p.sha256(p.DEFAULT_PLAN):
            raise RuntimeError('plan drift during replay')
        shards.append(torch.load(args.out / ('rank%d.pt' % rank), map_location='cpu'))
    dataset = api['dataset_for'](plan, 'val')
    records = merge_records(shards, len(dataset))
    forward_seconds = time.time()-started
    metrics = api['evaluate'](dataset, api['official_predictions'](records), args.out/'batch4')
    actual = api['main_ap'](metrics)
    p.write_json(args.out/'result.json', dict(purpose='read-only replay, not training/gate',
        plan_sha256=p.sha256(p.DEFAULT_PLAN), metrics=metrics,
        reference_ap_verified=abs(actual-plan['expected_source_overall_3d'])<=plan['source_ap_tolerance'],
        historical_ap=plan['expected_source_overall_3d'], delta=actual-plan['expected_source_overall_3d'],
        batch_size=4, world_size=3, seed=0, forward_and_setup_seconds=forward_seconds,
        total_seconds=time.time()-started, gate_created=False))
    print('read-only replay done; no training/gate created', flush=True)


if __name__ == '__main__':
    os.chdir(ROOT)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--rank', type=int, choices=range(3))
    parser.add_argument('--gpu', type=int, choices=(5, 6, 7))
    args = parser.parse_args()
    if args.rank is None:
        main(args)
    elif args.gpu is None:
        parser.error('worker requires --gpu')
    else:
        worker(args)
