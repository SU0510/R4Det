#!/usr/bin/env python3
"""Pinned-source audit controller: wait independently for GPUs5/6/7, then merge."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[1]
PYTHON='/home/lurui/envs/miniforge3/envs/r4det/bin/python'
CFG='/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_formal24e_dense_bptt1.py'
CKPT='/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth'


def write(path,**value):
    value['updated_at']=datetime.datetime.now(datetime.timezone.utc).isoformat()
    path=Path(path);tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2));tmp.replace(path)


def worker(args):
    base=Path(args.base);gpu=args.worker;shard=gpu-5;stable=0
    receipt=base/f'gpu{gpu}.status.json'
    import fcntl
    gpu_lock=open(base.parent/f'.pre_nms_gpu{gpu}.lock','w')
    write(receipt,status='waiting_for_audit_lock',gpu=gpu)
    fcntl.flock(gpu_lock,fcntl.LOCK_EX)
    while stable<2:
        line=subprocess.check_output(['nvidia-smi','-i',str(gpu),'--query-gpu=memory.used,utilization.gpu',
                                      '--format=csv,noheader,nounits'],text=True)
        memory,util=[int(x.strip()) for x in line.split(',')]
        stable=stable+1 if memory<=200 and util<=5 else 0
        write(receipt,status='waiting_for_idle',gpu=gpu,memory_mib=memory,util_percent=util,idle_checks=stable)
        if stable<2: time.sleep(args.poll_seconds)
    env=os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(base/'source'),OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
               OPENBLAS_NUM_THREADS='1',NUMBA_CUDA_FORCE_PTX_VERSION='82',NATTEN_LOG_LEVEL='critical',
               PRENMS_SOURCE_COMMIT=(base/'source_commit.txt').read_text().strip())
    cmd=[PYTHON,str(base/'source/tools/audit_pre_nms_recall.py'),'--config',CFG,'--checkpoint',CKPT,
         '--out-dir',str(base/f'shard{shard}'),'--gpu-id','0','--workers','2',
         '--shard-index',str(shard),'--num-shards','3']
    write(receipt,status='starting',gpu=gpu,command=cmd)
    with open(base/f'shard{shard}.log','ab',buffering=0) as log:
        process=subprocess.Popen(cmd,cwd=base/'source',env=env,stdout=log,stderr=subprocess.STDOUT)
        write(receipt,status='running',gpu=gpu,pid=process.pid,command=cmd)
        rc=process.wait()
    write(receipt,status='complete' if rc==0 else 'failed',gpu=gpu,exit_code=rc)
    return rc


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base',required=True)
    p.add_argument('--source-ref',default='HEAD')
    p.add_argument('--poll-seconds',type=float,default=20.)
    p.add_argument('--worker',type=int,choices=(5,6,7))
    args=p.parse_args()
    if args.worker is not None: return worker(args)
    base=Path(args.base).resolve();base.mkdir(parents=True,exist_ok=True)
    # Refuse concurrent controller or accidental reuse of output directories.
    import fcntl
    lock=open(base/'controller.lock','w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (base/'source').exists(): raise FileExistsError('preserve existing attempt; choose a new --base')
    commit=subprocess.check_output(['git','-C',str(ROOT),'rev-parse',args.source_ref],text=True).strip()
    (base/'source_commit.txt').write_text(commit+'\n')
    snapshot=base/'source';snapshot.mkdir()
    with subprocess.Popen(['git','-C',str(ROOT),'archive',commit],stdout=subprocess.PIPE) as archive:
        subprocess.run(['tar','-x','-C',str(snapshot)],stdin=archive.stdout,check=True)
        archive.stdout.close()
        if archive.wait()!=0: raise RuntimeError('source archive failed')
    for name in ('data','checkpoints','work_dirs'):
        if not (snapshot/name).exists() and (ROOT/name).exists(): (snapshot/name).symlink_to(ROOT/name)
    processes=[]
    for gpu in (5,6,7):
        log=open(base/f'gpu{gpu}.controller.log','ab',buffering=0)
        proc=subprocess.Popen([sys.executable,str(snapshot/'tools/run_pre_nms_parallel.py'),
                               '--base',str(base),'--worker',str(gpu),'--poll-seconds',str(args.poll_seconds)],
                              stdout=log,stderr=subprocess.STDOUT)
        log.close();processes.append(proc)
    while True:
        statuses=[]
        for gpu in (5,6,7):
            path=base/f'gpu{gpu}.status.json'
            statuses.append(json.loads(path.read_text()) if path.exists() else {'gpu':gpu,'status':'starting_worker'})
        exits=[p.poll() for p in processes]
        state='partial_failure' if any(x not in (None,0) for x in exits) else 'waiting_or_running'
        write(base/'controller.status.json',status=state,source_commit=commit,
              worker_pids=[p.pid for p in processes],workers=statuses,gpus=[5,6,7])
        if all(x is not None for x in exits): break
        time.sleep(args.poll_seconds)
    if any(exits):
        write(base/'controller.status.json',status='failed',worker_exits=exits)
        return 1
    cmd=[PYTHON,str(snapshot/'tools/merge_pre_nms_audits.py'),'--shards']
    cmd += [str(base/f'shard{i}/report.json') for i in range(3)]
    cmd += ['--out-dir',str(base/'merged'),'--reference-report',
            '/data/lurui/work_dirs/pre_nms_candidate_audit_recovery_20261019/full/report.json']
    rc=subprocess.call(cmd,cwd=snapshot)
    write(base/'controller.status.json',status='complete' if rc==0 else 'merge_failed',worker_exits=exits,merge_exit=rc)
    return rc


if __name__=='__main__':
    raise SystemExit(main())
