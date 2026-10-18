#!/usr/bin/env python3
"""Explicit one-off paired-batch screening; no full-data training or implicit resume."""
import argparse
import copy
import datetime
import importlib.util
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('bq_protocol', ROOT / 'me_rssm/box_query/protocol.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)
ADDENDUM = 'docs/box_query_v1_paired_screen_addendum_20261018.md'


def migrate_predictions(old_path, new_path, source, destination):
    """Rebind only unchanged payload; never migrate smoke/oracle/launch gates."""
    old, new = p.read_json(old_path), p.read_json(new_path)
    p.verify_inputs(old)
    p.verify_inputs(new)
    normalized = copy.deepcopy(new)
    for key in ('expected_source_overall_3d', 'operational_revision'):
        normalized[key] = old[key]
    paired = normalized.pop('paired_reference')
    normalized['input_sha256'].pop(ADDENDUM)
    if normalized != old or paired['parent_plan_sha256'] != p.sha256(old_path):
        raise RuntimeError('migration changes more than the paired-reference declaration')
    manifest_path = source / 'manifest.json'
    manifest = p.read_json(manifest_path)
    if (manifest['plan_sha256'] != p.sha256(old_path) or manifest['kind'] != 'predictions'
            or manifest['split'] != 'val' or not manifest['full_dataset']
            or manifest['count'] != manifest['dataset_count'] or manifest['count'] != 2040
            or manifest['indices'] != list(range(2040))
            or manifest['source_parameter_sha256'] != new['expected_source_parameter_sha256']
            or manifest.get('legacy_box3d') is not True
            or not manifest.get('pipeline_gt_coordinates_verified')
            or len(manifest['files']) != 1 or manifest['files'][0]['path'] != 'predictions.pt'):
        raise RuntimeError('parent prediction provenance/coverage invalid')
    payload = source / 'predictions.pt'
    if p.sha256(payload) != manifest['files'][0]['sha256']:
        raise RuntimeError('parent prediction payload changed')
    if destination.exists():
        raise RuntimeError('migration output exists')
    destination.mkdir(parents=True)
    shutil.copyfile(payload, destination / payload.name)
    if p.sha256(destination / payload.name) != manifest['files'][0]['sha256']:
        raise RuntimeError('copied payload changed')
    manifest['plan_sha256'] = p.sha256(new_path)
    manifest['artifact_reuse'] = dict(parent_plan_path=str(old_path.resolve()),
        parent_plan_sha256=p.sha256(old_path), parent_manifest=str(manifest_path.resolve()),
        parent_manifest_sha256=p.sha256(manifest_path), payload_sha256=p.sha256(payload),
        reason='identical source/data/implementation; explicit batch1 paired-reference correction')
    p.write_json(destination / 'manifest.json', manifest)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.out.exists():
        raise RuntimeError('output exists; no overwrite or implicit resume')
    old_plan = ROOT / 'me_rssm/box_query/experiment_v1.json'
    plan = ROOT / 'me_rssm/box_query/experiment_v1_paired_screen.json'
    source = Path('/data/lurui/work_dirs/box_query_v1_flow_fix_20261018/prepare/val_predictions')
    env = dict(os.environ, PYTHONUNBUFFERED='1', PYTHONWARNINGS='ignore',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', NUMBA_CUDA_FORCE_PTX_VERSION='82', WANDB_MODE='disabled')
    # Independent preparation on GPU6, cache/screen on GPU5. No DDP/optimizer changes.
    for gpu in (5, 6):
        subprocess.run([sys.executable, '-c',
            "import runpy; runpy.run_path('tools/box_query.py')['gpu_guard'](%d)" % gpu],
            check=True, env=env)
    args.out.mkdir(parents=True)
    p.write_json(args.out / 'controller.json', dict(pid=os.getpid(), plan=str(plan),
        plan_sha256=p.sha256(plan), start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        formal_training_launched=False))
    stage, cache, handles, code = 'prediction_migration', None, [], 1

    def status(value):
        nonlocal stage
        stage = value
        (args.out / 'stage.txt').write_text(value + '\n')
        print(value, flush=True)

    def launch(command, filename):
        handle = (args.out / filename).open('w')
        handles.append(handle)
        process = subprocess.Popen([sys.executable, 'tools/box_query.py', '--plan', str(plan)] +
            [str(x) for x in command], env=env, stdout=handle, stderr=subprocess.STDOUT)
        return process

    def run(command, filename):
        rc = launch(command, filename).wait()
        if rc:
            raise RuntimeError('%s failed (%d); see %s' % (command[0], rc, filename))

    try:
        status(stage)
        migrate_predictions(old_plan, plan, source, args.out / 'prepare/val_predictions')
        status('screen_cache_and_preparation')
        cache = launch(['export', '--gpu', 5, '--split', 'train', '--kind', 'features',
            '--screen-sample', '--out', args.out / 'screen_cache'], 'screen_cache.log')
        run(['smoke', '--gpu', 6, '--out', args.out / 'prepare/smoke.json'], 'smoke.log')
        run(['oracle', '--gpu', 6, '--dump', args.out / 'prepare/val_predictions',
             '--out', args.out / 'prepare/oracle.json'], 'oracle.log')
        run(['gate', '--smoke', args.out / 'prepare/smoke.json', '--oracle', args.out / 'prepare/oracle.json',
             '--out', args.out / 'prepare/launch_gate.json'], 'gate.log')
        status('waiting_screen_cache')
        if cache.wait():
            raise RuntimeError('screen cache failed; see screen_cache.log')
        status('fit_screen')
        run(['fit-screen', '--gpu', 5, '--screen-cache', args.out / 'screen_cache',
             '--gate', args.out / 'prepare/launch_gate.json', '--out', args.out / 'screen'], 'screen.log')
        status('screen_finished')
        code = 0
    finally:
        if cache is not None and cache.poll() is None:
            cache.terminate()  # Only this controller's child, never unrelated GPU jobs.
            cache.wait()
        for handle in handles:
            handle.close()
        p.write_json(args.out / 'controller_exit.json', dict(exit_code=code, stage=stage,
            utc=datetime.datetime.now(datetime.timezone.utc).isoformat(), formal_training_launched=False))


if __name__ == '__main__':
    main()
