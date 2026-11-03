#!/usr/bin/env python3
"""Run a frozen Phase-1 candidate audit for a manifest on GPUs 5/6/7."""

import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time


PYTHON = '/home/lurui/envs/miniforge3/envs/r4det/bin/python'
GPUS = (5, 6, 7)


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    value = dict(value, updated_at_utc=utc_now())
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + '\n')
    tmp.replace(path)


def gpu_state(gpu):
    text = subprocess.check_output([
        'nvidia-smi', '-i', str(gpu),
        '--query-gpu=memory.used,utilization.gpu',
        '--format=csv,noheader,nounits',
    ], text=True)
    memory, utilization = [int(value.strip()) for value in text.split(',')]
    return memory, utilization


def wait_for_gpus():
    stable = {gpu: 0 for gpu in GPUS}
    while True:
        for gpu in GPUS:
            memory, utilization = gpu_state(gpu)
            idle = memory <= 200 and utilization <= 5
            stable[gpu] = stable[gpu] + 1 if idle else 0
            if stable[gpu] >= 2:
                continue
            print(json.dumps(dict(gpu=gpu, memory_mib=memory,
                                  utilization=utilization,
                                  idle_checks=stable[gpu])), flush=True)
        if all(value >= 2 for value in stable.values()):
            return
        time.sleep(20)


def archive_source(base, source_ref):
    root = Path(__file__).resolve().parents[1]
    commit = subprocess.check_output(
        ['git', '-C', str(root), 'rev-parse', source_ref], text=True).strip()
    (base / 'source_commit.txt').write_text(commit + '\n')
    source = base / 'source'
    source.mkdir()
    with subprocess.Popen(
            ['git', '-C', str(root), 'archive', commit],
            stdout=subprocess.PIPE) as archive:
        subprocess.run(
            ['tar', '-x', '-C', str(source)],
            stdin=archive.stdout, check=True)
        archive.stdout.close()
        if archive.wait() != 0:
            raise RuntimeError('source archive failed')
    for name in ('data', 'checkpoints', 'work_dirs'):
        target = root / name
        link = source / name
        if target.exists() and not link.exists():
            link.symlink_to(target)
    return commit, source


def run_shard(base, source, source_commit, job, gpu, shard, audit):
    job_dir = base / 'jobs' / '{}_seed{}'.format(job['arm'], job['seed'])
    shard_dir = job_dir / 'shard{}'.format(shard)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES=str(gpu),
        PYTHONPATH=str(source),
        OMP_NUM_THREADS='1',
        MKL_NUM_THREADS='1',
        OPENBLAS_NUM_THREADS='1',
        NUMBA_CUDA_FORCE_PTX_VERSION='82',
        NATTEN_LOG_LEVEL='critical',
        PRENMS_SOURCE_COMMIT=source_commit,
    )
    script = {
        'recall': 'audit_pre_nms_recall.py',
        'match_quality': 'audit_pre_nms_match_quality.py',
    }[audit]
    command = [
        PYTHON, str(source / 'tools' / script),
        '--config', job['config'],
        '--checkpoint', job['checkpoint'],
        '--out-dir', str(shard_dir),
        '--gpu-id', '0',
        '--workers', '2',
        '--shard-index', str(shard),
        '--num-shards', '3',
    ]
    with open(job_dir / 'shard{}.log'.format(shard), 'ab', buffering=0) as log:
        process = subprocess.Popen(
            command, cwd=source, env=env, stdout=log, stderr=subprocess.STDOUT)
        receipt = dict(
            status='running', gpu=gpu, shard=shard, pid=process.pid,
            command=command, started_at_utc=utc_now())
        write_json(job_dir / 'shard{}.status.json'.format(shard), receipt)
        exit_code = process.wait()
    write_json(job_dir / 'shard{}.status.json'.format(shard), dict(
        receipt, status='complete' if exit_code == 0 else 'failed',
        exit_code=exit_code, finished_at_utc=utc_now()))
    return exit_code


def merge_job(base, source, job, audit):
    job_dir = base / 'jobs' / '{}_seed{}'.format(job['arm'], job['seed'])
    script = {
        'recall': 'merge_pre_nms_audits.py',
        'match_quality': 'merge_pre_nms_match_quality.py',
    }[audit]
    command = [
        PYTHON, str(source / 'tools' / script),
        '--shards',
        *[str(job_dir / 'shard{}'.format(index) / 'report.json')
          for index in range(3)],
        '--out-dir', str(job_dir / 'merged'),
    ]
    return subprocess.call(command, cwd=source)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--source-ref', default='b403963099c1f092c95182bc72bbdde9c85e83f1')
    parser.add_argument('--audit', choices=('recall', 'match_quality'),
                        default='recall')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()

    base = Path(args.base).resolve()
    if args.resume:
        if not (base / 'source').is_dir():
            raise FileNotFoundError('resume base lacks archived source')
        source = base / 'source'
        commit = (base / 'source_commit.txt').read_text().strip()
    else:
        base.mkdir(parents=True, exist_ok=False)
    manifest = json.loads(Path(args.manifest).read_text())
    jobs = manifest['jobs']
    if len(jobs) != 6:
        raise ValueError('expected six paired checkpoints')
    if {job['seed'] for job in jobs} != {0, 1, 2}:
        raise ValueError('expected seeds 0/1/2')
    if {job['arm'] for job in jobs} != {'RSSM', 'GRU'}:
        raise ValueError('expected RSSM and GRU arms')

    locks = []
    for gpu in GPUS:
        handle = open(base.parent / '.phase1_{}_gpu{}.lock'.format(
            args.audit, gpu), 'w')
        fcntl.flock(handle, fcntl.LOCK_EX)
        locks.append(handle)

    if not args.resume:
        commit, source = archive_source(base, args.source_ref)
    shutil.copy2(Path(__file__).resolve(), source / 'tools' / Path(__file__).name)
    shutil.copy2(Path(__file__).resolve().parent / 'merge_pre_nms_match_quality.py',
                 source / 'tools' / 'merge_pre_nms_match_quality.py')
    write_json(base / 'controller.status.json', dict(
        status='running', audit=args.audit, source_ref=args.source_ref,
        source_commit=commit,
        gpus=list(GPUS), jobs=jobs, completed_jobs=[]))
    completed = []
    try:
        wait_for_gpus()
        for job in jobs:
            job_name = '{}_seed{}'.format(job['arm'], job['seed'])
            job_dir = base / 'jobs' / job_name
            merged_report = job_dir / 'merged' / 'report.json'
            if args.resume and merged_report.exists():
                completed.append(job_name)
                continue
            job_dir.mkdir(parents=True, exist_ok=True)
            write_json(job_dir / 'status.json', dict(status='running'))
            processes = []
            for gpu, shard in zip(GPUS, range(3)):
                env_gpu = gpu
                process = subprocess.Popen([
                    sys.executable, str(Path(__file__).resolve()),
                    '--shard-child', '--base', str(base),
                    '--manifest', str(Path(args.manifest).resolve()),
                    '--source-ref', args.source_ref,
                    '--audit', args.audit,
                    '--job-name', job_name, '--gpu', str(env_gpu),
                    '--shard', str(shard),
                ])
                processes.append(process)
            exits = [process.wait() for process in processes]
            if any(exits):
                write_json(job_dir / 'status.json', dict(
                    status='failed', worker_exits=exits))
                raise RuntimeError('{} shards failed: {}'.format(job_name, exits))
            merge_exit = merge_job(base, source, job, args.audit)
            if merge_exit:
                write_json(job_dir / 'status.json', dict(
                    status='merge_failed', merge_exit=merge_exit))
                raise RuntimeError('{} merge failed'.format(job_name))
            completed.append(job_name)
            write_json(job_dir / 'status.json', dict(
                status='complete', worker_exits=exits, merge_exit=merge_exit))
            write_json(base / 'controller.status.json', dict(
                status='running', audit=args.audit, source_ref=args.source_ref,
                source_commit=commit, gpus=list(GPUS), jobs=jobs,
                completed_jobs=completed))
        write_json(base / 'controller.status.json', dict(
            status='complete', audit=args.audit, source_ref=args.source_ref,
            source_commit=commit, gpus=list(GPUS), jobs=jobs,
            completed_jobs=completed))
        return 0
    finally:
        for handle in locks:
            fcntl.flock(handle, fcntl.LOCK_UN)
            handle.close()


def shard_child(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--base', required=True)
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--source-ref', required=True)
    parser.add_argument('--audit', choices=('recall', 'match_quality'),
                        required=True)
    parser.add_argument('--job-name', required=True)
    parser.add_argument('--gpu', type=int, required=True)
    parser.add_argument('--shard', type=int, required=True)
    args = parser.parse_args(argv)
    base = Path(args.base).resolve()
    jobs = json.loads(Path(args.manifest).read_text())['jobs']
    job = next(item for item in jobs if
               '{}_seed{}'.format(item['arm'], item['seed']) == args.job_name)
    source = base / 'source'
    source_commit = (base / 'source_commit.txt').read_text().strip()
    return run_shard(
        base, source, source_commit, job, args.gpu, args.shard, args.audit)


if __name__ == '__main__':
    if '--shard-child' in sys.argv:
        sys.argv.remove('--shard-child')
        raise SystemExit(shard_child(sys.argv[1:]))
    raise SystemExit(main())
