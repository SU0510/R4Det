#!/usr/bin/env python3
"""Resume the unchanged screen, replacing only full-val traversal with batch1 shards."""
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('parallel_protocol', ROOT/'me_rssm/box_query/protocol.py')
p = importlib.util.module_from_spec(spec)
spec.loader.exec_module(p)


def shard_indices(count, rank, world=3):
    if count < 0 or not 0 <= rank < world or world != 3:
        raise RuntimeError('invalid three-card partition')
    return list(range(rank, count, world))


def merge_shards(parts, count, screen):
    if len(parts) != 3:
        raise RuntimeError('missing validation shard')
    ordered = {}
    diagnostics = {a: {m: {} for m in screen.MODES} for a in parts[0]['outputs']}
    for rank, part in enumerate(parts):
        if part['indices'] != shard_indices(count, rank):
            raise RuntimeError('shard coverage/order changed')
        if len(part['static']) != len(part['indices']):
            raise RuntimeError('shard static coverage changed')
        for a, modes in part['outputs'].items():
            for mode, boxes in modes.items():
                if len(boxes) != len(part['indices']):
                    raise RuntimeError('shard output coverage changed')
                for group, values in part['diagnostics'][a][mode].items():
                    screen.add_stats(diagnostics[a][mode].setdefault(group, {}), values)
        for offset, index in enumerate(part['indices']):
            if index in ordered or part['static'][offset]['index'] != index:
                raise RuntimeError('duplicate/misordered validation frame')
            ordered[index] = (part, offset)
    if sorted(ordered) != list(range(count)):
        raise RuntimeError('incomplete validation')
    static = [ordered[i][0]['static'][ordered[i][1]] for i in range(count)]
    outputs = {a: {mode: [ordered[i][0]['outputs'][a][mode][ordered[i][1]] for i in range(count)]
                   for mode in screen.MODES} for a in diagnostics}
    return static, outputs, diagnostics


def load_api():
    import runpy
    from types import SimpleNamespace
    return SimpleNamespace(**runpy.run_path(str(ROOT/'tools/box_query.py')))


def check_execution(path):
    contract = p.read_json(path)
    if contract['base_plan_sha256'] != p.sha256(p.DEFAULT_PLAN.parent/'experiment_v1_paired_screen.json'):
        raise RuntimeError('parallel execution base plan changed')
    for file, digest in contract['input_sha256'].items():
        if p.sha256(ROOT/file) != digest:
            raise RuntimeError('parallel execution implementation changed: '+file)
    return contract


def collect(model, readers, dataset, api, screen, core, plan, rank, reference, epoch):
    import torch
    indices = shard_indices(len(dataset), rank)
    outputs = {a: {m: [] for m in screen.MODES} for a in readers}
    diagnostics = {a: {m: {} for m in screen.MODES} for a in readers}
    static = []
    with torch.no_grad():
        for step, index in enumerate(indices):
            data = api.batch_for(dataset, index)
            baseline, observed = api.observe(model, data)
            record = api.sample_record(dataset, index, baseline, data=data)
            if not all(torch.equal(record[k], reference[index][k]) for k in ('boxes','scores','labels')):
                raise RuntimeError('batch1 source differs from paired full-val artifact at index %d' % index)
            static.append(record)
            obs = dict(bev=observed['bev'][0].detach().half().float(),
                img_feats=[f[0].detach().half().float() for f in observed['img_feats']],
                points=observed['points'][0].detach().float(),
                lidar2img=observed['lidar2img'][0].detach().float(), image_hw=observed['image_hw'])
            inputs = screen.record_inputs(record, obs, 'cuda')
            for arm, reader in readers.items():
                result = reader(*inputs[:4])
                for mode, boxes in screen.selected_outputs(result, record, plan['quality_margin']).items():
                    outputs[arm][mode].append(boxes)
                    stats = core.geometry_diagnostics(record['boxes'], boxes, record['labels'],
                        record['gt_boxes'], record['gt_labels'], obs['points'].cpu())
                    for group, values in stats.items():
                        screen.add_stats(diagnostics[arm][mode].setdefault(group, {}), values)
            if step % 100 == 0:
                print('parallel val',epoch,'rank',rank,step+1,'/',len(indices),flush=True)
    return dict(indices=indices, static=static, outputs=outputs, diagnostics=diagnostics)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--execution-protocol', type=Path, required=True)
    parser.add_argument('--screen-cache', type=Path)
    parser.add_argument('--gate', type=Path)
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--reference', type=Path, required=True)
    parser.add_argument('--worker', type=int, choices=(1,2))
    parser.add_argument('--snapshot', type=Path)
    args = parser.parse_args()
    os.chdir(ROOT)
    check_execution(args.execution_protocol)
    args.plan = ROOT/'me_rssm/box_query/experiment_v1_paired_screen.json'
    args.gpu = 5 if args.worker is None else 5+args.worker
    api = load_api()
    plan = p.read_json(args.plan)
    p.verify_inputs(plan)
    api.gpu_guard(args.gpu)
    import torch
    api.seed_all(plan['seed'])
    api.load_manifest(args.reference, args.plan, 'predictions')
    reference = torch.load(args.reference/'predictions.pt',map_location='cpu')
    screen, core = api.standalone('screen'), api.standalone('reader')
    if args.worker is not None:
        saved = torch.load(args.snapshot,map_location='cpu')
        if (saved['plan_sha256'] != p.sha256(args.plan) or
                saved['execution_sha256'] != p.sha256(args.execution_protocol)):
            raise RuntimeError('validation snapshot protocol mismatch')
        model, _ = api.source_model(plan, args.out, cuda=True)
        model.eval()
        readers = {}
        for arm in plan['screen']['arms']:
            reader = core.BoxQueryReader(**plan['reader']).cuda()
            reader.load_state_dict(saved['readers'][arm])
            reader.use_image, reader.use_radar = arm in ('image','both'), arm in ('radar','both')
            readers[arm] = reader.eval()
        dataset = api.dataset_for(plan,'val')
        part = collect(model, readers, dataset, api, screen, core, plan, args.worker, reference, saved['epoch'])
        if api.tensor_digest(model) != plan['expected_source_parameter_sha256']:
            raise RuntimeError('worker changed frozen source')
        torch.save(part,args.out/('rank%d.pt'%args.worker))
        return

    def validate(model, readers, dataset, run_args, run_plan, run_api, run_core, epoch, previous, device='cuda'):
        directory = args.out/('parallel_S_ep%d'%epoch)
        directory.mkdir()  # Never accept stale shards from an earlier attempt.
        snapshot = directory/'readers.pt'
        torch.save(dict(readers={a:{k:v.detach().cpu() for k,v in r.state_dict().items()} for a,r in readers.items()},
            plan_sha256=p.sha256(args.plan), execution_sha256=p.sha256(args.execution_protocol), epoch=epoch),snapshot)
        jobs, handles = [], []
        try:
            for rank in (1,2):
                handle=(directory/('rank%d.log'%rank)).open('w');handles.append(handle)
                command=[sys.executable,str(Path(__file__).resolve()),'--worker',str(rank),
                    '--out',str(directory),'--execution-protocol',str(args.execution_protocol),
                    '--reference',str(args.reference),'--snapshot',str(snapshot)]
                jobs.append(subprocess.Popen(command,stdout=handle,stderr=subprocess.STDOUT))
            local=collect(model,readers,dataset,api,screen,core,plan,0,reference,epoch)
            for job in jobs:
                if job.wait():raise RuntimeError('parallel validation worker failed; inspect rank logs')
            parts=[local]+[torch.load(directory/('rank%d.pt'%rank),map_location='cpu') for rank in (1,2)]
            static, outputs, diagnostics=merge_shards(parts,len(dataset),screen)
            baseline=api.evaluate(dataset,api.official_predictions(static),args.out/('S_ep%d_base'%epoch))
            if abs(api.main_ap(baseline)-plan['expected_source_overall_3d'])>plan['source_ap_tolerance']:
                raise RuntimeError('parallel source AP changed')
            metrics={a:{mode:api.evaluate(dataset,api.official_predictions(static,boxes),
                args.out/('S_ep%d_%s_%s'%(epoch,a,mode))) for mode,boxes in modes.items()} for a,modes in outputs.items()}
            p.write_json(directory/'verified.json',dict(frames=len(static),source_predictions_exact=True,
                batch_size=1,shards=3,baseline_ap=api.main_ap(baseline),execution_sha256=p.sha256(args.execution_protocol)))
            return metrics,diagnostics,baseline,static
        finally:
            for job in jobs:
                if job.poll() is None:job.terminate();job.wait()
            for handle in handles:handle.close()

    # Original sealed training loop, optimizer, RNG resume, reporting and gates.
    # Only the explicitly registered validation traversal is replaced.
    screen.validate_online = validate
    p.write_json(args.out/'parallel_execution.json',dict(pid=os.getpid(),
        execution_sha256=p.sha256(args.execution_protocol),base_plan_sha256=p.sha256(args.plan),
        resume=str(args.resume),training_gpu=5,validation_gpus=[5,6,7]))
    try:
        screen.run(args,plan,api)
    except Exception as exc:
        p.write_json(args.out/'FAILED.json',dict(error=type(exc).__name__+': '+str(exc),
            plan_sha256=p.sha256(args.plan),execution_sha256=p.sha256(args.execution_protocol)))
        raise


if __name__=='__main__':
    main()
