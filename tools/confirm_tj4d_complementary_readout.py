#!/usr/bin/env python3
"""Locked readout-seed replication, conditional on one frozen source and reused val.

No architecture, target, data, score-fusion or epoch selection changes. Three
fit jobs reuse caches; three val shards share source once for all ten pairs.
This is NOT independent-source or held-out-data confirmation.
"""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))


def cache_inventory(directory):
    """Cheap mutation guard, not a byte-content hash of cached tensors."""
    directory = Path(directory)
    rows = [(p.name, p.stat().st_size, p.stat().st_mtime_ns)
            for p in sorted(directory.glob('*.pt'))]
    return hashlib.sha256(json.dumps(rows).encode()).hexdigest()


def validate_plan(plan):
    if len(plan['seeds']) != 2 or len(set(plan['seeds'])) != 2:
        raise ValueError('exactly two new independent reader seeds required')
    if plan['epochs'] != 16 or plan['window'] != [12, 16]:
        raise ValueError('locked training budget/window changed')
    if plan['source_seed_independent'] or plan['heldout_data_confirmation']:
        raise ValueError('this experiment cannot claim source/data independence')
    if plan['score_rule'] != 'sqrt(source_score * predicted_original_3d_iou)':
        raise ValueError('locked score fusion changed')


def summarize(curve, source, seeds, minimum_gain=.8):
    """Per-seed windows first; epochs are never independent seed samples."""
    key = 'pts_bbox/KITTI/Overall_3D_moderate'
    classes = {'Car': 'strict', 'Truck': 'strict',
               'Pedestrian': 'loose', 'Cyclist': 'loose'}
    result = {}
    for seed in seeds:
        rows = [r for r in curve if r['seed'] == seed]
        if sorted(r['epoch'] for r in rows) != list(range(12, 17)):
            raise ValueError('missing, repeated or unexpected validation epoch')
        if any(set(r['metrics']) != set(source) for r in rows):
            raise ValueError('official metric key coverage changed')
        means = {k: sum(r['metrics'][k] for r in rows) / 5 for k in source}
        delta = {c: means[f'pts_bbox/KITTI/{c}_3D_moderate_{s}'] -
                 source[f'pts_bbox/KITTI/{c}_3D_moderate_{s}'] for c, s in classes.items()}
        peak = max(rows, key=lambda r: r['metrics'][key])
        gain = means[key] - source[key]
        protected = all(abs(delta[c]) <= .0002 for c in ('Pedestrian', 'Cyclist'))
        result[str(seed)] = dict(window=[12, 16], n=5, window_metrics=means,
            overall_delta=gain, class_delta=delta,
            all_recorded_peak=dict(epoch=peak['epoch'], value=peak['metrics'][key]),
            best_saved=dict(epoch=peak['epoch'], value=peak['metrics'][key]),
            replication_gate=gain >= minimum_gain and delta['Car'] >= 0 and
                delta['Truck'] >= 0 and protected,
            formal_effect_gate=gain >= 2 and delta['Car'] >= 0 and
                delta['Truck'] >= 0 and protected)
    return dict(per_seed=result,
        mean_of_seed_windows=sum(r['window_metrics'][key] for r in result.values()) / len(seeds),
        both_new_seeds_replicate=all(r['replication_gate'] for r in result.values()),
        formal_effect_gate_all=all(r['formal_effect_gate'] for r in result.values()),
        automatic_long_training=False,
        limitation='Reader-seed stability only: same source, fit population and previously inspected val; not independent data/source confirmation.')


def checkpoint_path(out, component, seed, epoch):
    return out / f'{component}_seed{seed}_ep{epoch}.pth'


def save_checkpoint(torch, api, out, plan_path, component, seed, epoch, model):
    torch.save(dict(component=component, seed=seed, epoch=epoch,
                    plan_sha256=api.protocol.sha256(plan_path),
                    state_dict={k: v.detach().cpu() for k, v in model.state_dict().items()}),
               checkpoint_path(out, component, seed, epoch))


def fit_image(args, plan, api, base):
    import torch
    api.gpu_guard(args.gpu)
    api.seed_all(args.seed)
    source_plan = api.protocol.read_json(Path(plan['source_plan']))
    split = api.protocol.read_json(ROOT / source_plan['split_file'])
    manifest = api.protocol.read_json(Path(plan['source_cache']) / 'manifest.json')
    screen, core = api.standalone('screen'), api.standalone('reader')
    screen.screen_manifest(manifest, split, source_plan)
    by_index = {x['index']: x for x in manifest['files']}
    # Preserve full original initialization and training supervision for both classes.
    reader = core.BoxQueryReader(**source_plan['reader']).cuda()
    reader.use_image, reader.use_radar = True, False
    optimizer = torch.optim.AdamW(reader.parameters(), **{
        k: source_plan['optimizer'][k] for k in ('lr', 'weight_decay')})
    started = time.time()
    curve = []
    for epoch in range(1, 17):
        lr = source_plan['optimizer']['lr'] * (.1 + .9 * .5 * (1 + math.cos(math.pi * (epoch - 1) / 16)))
        optimizer.param_groups[0]['lr'] = lr
        reader.train()
        indices = list(split['screen_fit'])
        random.Random(args.seed + epoch).shuffle(indices)
        losses = {}
        for index in indices:
            record = api.load_record(Path(plan['source_cache']), by_index[index])
            obs = api.to_device(record['observation'], 'cuda')
            inputs = screen.record_inputs(record, obs, 'cuda')
            screen.add_stats(losses, screen.train_step(reader, optimizer, inputs,
                                                       source_plan['optimizer']['grad_clip']))
        reader.eval()
        cal_losses = {}
        with torch.no_grad():
            for index in split['screen_calibration']:
                record = api.load_record(Path(plan['source_cache']), by_index[index])
                inputs = screen.record_inputs(record, api.to_device(record['observation'], 'cuda'), 'cuda')
                output = reader(*inputs[:4])
                values = reader.loss(output, inputs[0], inputs[2], inputs[4], inputs[5])
                screen.add_stats(cal_losses, {k: float(v) for k, v in values.items()})
        curve.append(dict(epoch=epoch, steps=len(indices), lr=lr,
            fit_losses={k: v / len(indices) for k, v in losses.items()},
            calibration_losses={k: v / len(split['screen_calibration']) for k, v in cal_losses.items()},
            seconds=time.time() - started))
        api.protocol.write_json(args.out / f'image_seed{args.seed}_curve.json', curve)
        if epoch >= 12:
            save_checkpoint(torch, api, args.out, args.plan, 'image', args.seed, epoch, reader)
        print('image', args.seed, 'ep', epoch, curve[-1], flush=True)
    api.protocol.write_json(args.out / f'image_seed{args.seed}_FINISHED.json', dict(exit_ok=True, seconds=time.time()-started))


def fit_quality(args, plan, api, base):
    import torch
    api.gpu_guard(args.gpu)
    hp = base.module()
    manifest = api.protocol.read_json(Path(plan['quality_cache']) / 'manifest.json')
    source_manifest = api.protocol.read_json(Path(plan['source_cache']) / 'manifest.json')
    by_index = {x['index']: x for x in source_manifest['files']}
    split = api.protocol.read_json(ROOT / 'docs/box_query_v1_split_20261018.json')
    if sorted(x['index'] for x in manifest['files']) != sorted(split['screen_fit'] + split['screen_calibration']):
        raise RuntimeError('quality cache coverage changed')
    records = {'fit': [], 'calibration': []}
    for item in manifest['files']:
        r = torch.load(Path(plan['quality_cache']) / item['path'], map_location='cpu')
        role = 'fit' if r['index'] in split['screen_fit'] else 'calibration'
        if item['role'] != role or r['original']['sample_id'] != by_index[r['index']]['sample_id']:
            raise RuntimeError('quality cache split/provenance changed')
        records[role].append(r)
    train = base.concatenate(records['fit'])
    cal = base.concatenate(records['calibration'])
    del records
    bins = torch.bucketize(train['scores'], torch.tensor([.01, .1, .25]))
    group = train['labels'] * 4 + bins
    _, inverse, counts = group.unique(return_inverse=True, return_counts=True)
    weights = 1. / counts[inverse].double()
    for seed in plan['seeds']:
        api.seed_all(seed)
        model = hp.HypothesisVerifier().cuda()
        optimizer = torch.optim.AdamW(model.parameters(), lr=.0003, weight_decay=.01)
        generator = torch.Generator().manual_seed(seed)
        curve, started = [], time.time()
        for epoch in range(1, 17):
            model.train()
            order = torch.multinomial(weights, len(weights), replacement=True, generator=generator)
            losses, steps = 0., 0
            for start in range(0, len(order), 256):
                batch = base.gather(train, order[start:start+256])
                optimizer.zero_grad(set_to_none=True)
                selection, quality = model(batch)
                loss = hp.verifier_loss(selection, quality, batch['iou'], batch['teacher'])
                if not torch.isfinite(loss):
                    raise RuntimeError('nonfinite quality loss')
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 10.)
                if not torch.isfinite(norm):
                    raise RuntimeError('nonfinite quality gradient')
                optimizer.step()
                losses += float(loss.detach())
                steps += 1
            model.eval()
            with torch.no_grad():
                proxy, _, _ = base.calibration(hp, model, cal, False, 256)
            curve.append(dict(epoch=epoch, steps=steps, draws=len(order), fit_loss=losses/steps,
                              calibration_proxy=proxy, seconds=time.time()-started))
            api.protocol.write_json(args.out / f'quality_seed{seed}_curve.json', curve)
            if epoch >= 12:
                save_checkpoint(torch, api, args.out, args.plan, 'quality', seed, epoch, model)
            print('quality', seed, 'ep', epoch, 'loss', losses/steps, flush=True)
        api.protocol.write_json(args.out / f'quality_seed{seed}_FINISHED.json', dict(exit_ok=True, seconds=time.time()-started))


def apply_outputs(record, refined, predicted_quality):
    """Tensor-only locked routing: no GT and no per-frame choice of rule."""
    import torch
    boxes, scores, labels = record['boxes'], record['scores'], record['labels']
    car, truck = labels == 2, labels == 3
    if predicted_quality.ndim != 1 or len(predicted_quality) != int(truck.sum()):
        raise ValueError('one original-IoU probability required per Truck')
    if not torch.isfinite(predicted_quality).all() or ((predicted_quality < 0) | (predicted_quality > 1)).any():
        raise ValueError('invalid predicted probability')
    new_boxes, new_scores = boxes.clone(), scores.clone()
    new_boxes[car] = refined[car]
    new_scores[truck] = (scores[truck] * predicted_quality).sqrt()
    if not torch.equal(new_boxes[~car], boxes[~car]) or not torch.equal(new_scores[~truck], scores[~truck]):
        raise RuntimeError('class isolation failed')
    if not torch.equal(new_boxes[:, [0, 1, 6]], boxes[:, [0, 1, 6]]):
        raise RuntimeError('fixed xy/yaw changed')
    return dict(boxes=new_boxes, scores=new_scores)


def forward(args, plan, api, base):
    import torch
    api.gpu_guard(5 + args.rank)
    api.seed_all(20261018)
    hp, core = base.module(), api.standalone('reader')
    screen = api.standalone('screen')
    source_plan = api.protocol.read_json(Path(plan['source_plan']))
    pairs = {}
    for seed in plan['seeds']:
        for epoch in range(12, 17):
            readers = []
            for component in ('image', 'quality'):
                saved = torch.load(checkpoint_path(args.out, component, seed, epoch), map_location='cpu')
                if (saved['plan_sha256'] != api.protocol.sha256(args.plan) or
                    (saved['seed'], saved['epoch'], saved['component']) != (seed, epoch, component)):
                    raise RuntimeError('checkpoint identity/protocol mismatch')
                model = core.BoxQueryReader(**source_plan['reader']) if component == 'image' else hp.HypothesisVerifier()
                model.load_state_dict(saved['state_dict'])
                if component == 'image':
                    model.use_image, model.use_radar = True, False
                readers.append(model.cuda().eval())
            pairs[f'seed{seed}_ep{epoch}'] = readers
    source, _ = api.source_model(source_plan, args.out / f'source_rank{args.rank}', cuda=True)
    dataset = api.dataset_for(source_plan, 'val')
    reference = torch.load(plan['reference'], map_location='cpu')
    indices = list(range(args.rank, len(dataset), 3))
    outputs = {k: [] for k in pairs}
    started = time.time()
    with torch.no_grad():
        for step, index in enumerate(indices):
            data = api.batch_for(dataset, index)
            prediction, observed = api.observe(source, data)
            record = api.sample_record(dataset, index, prediction, data=data)
            if not all(torch.equal(record[k], reference[index][k]) for k in ('boxes', 'scores', 'labels')):
                raise RuntimeError(f'source changed at frame {index}')
            obs = dict(bev=observed['bev'][0].detach().half().float(),
                img_feats=[f[0].detach().half().float() for f in observed['img_feats']],
                points=observed['points'][0].detach().float(),
                lidar2img=observed['lidar2img'][0].detach().float(), image_hw=observed['image_hw'])
            inputs = screen.record_inputs(record, obs, 'cuda')
            features = hp.extract_evidence(*inputs[:3], obs, plan['templates_camera_lhw'])
            truck = inputs[2] == 3
            target = (record['labels'] == 2) | (record['labels'] == 3)
            for key, (image, quality) in pairs.items():
                refined = record['boxes'].clone()
                refined[target] = image(*inputs[:4])['boxes'].cpu()
                if int(target.sum()):
                    _, predicted_quality = quality(features)
                    probability = predicted_quality[truck, 0].sigmoid().cpu()
                else:
                    probability = record['scores'].new_empty(0)
                outputs[key].append(apply_outputs(record, refined, probability))
            if step % 100 == 0:
                print('val rank', args.rank, step, '/', len(indices), 'seconds', time.time()-started, flush=True)
    if api.tensor_digest(source) != source_plan['expected_source_parameter_sha256']:
        raise RuntimeError('frozen source tensors changed')
    torch.save(dict(indices=indices, outputs=outputs, seconds=time.time()-started,
                    source_predictions_exact=True, source_tensor_digest_unchanged=True),
               args.out / f'rank{args.rank}.pt')


def evaluate(args, plan, api, base):
    import torch
    api.gpu_guard(5 + args.rank)
    api.seed_all(20261018)
    source_plan = api.protocol.read_json(Path(plan['source_plan']))
    dataset = api.dataset_for(source_plan, 'val')
    reference = torch.load(plan['reference'], map_location='cpu')
    outputs = torch.load(args.out / 'outputs.pt', map_location='cpu')
    for key in (['source'] + sorted(outputs))[args.rank::3]:
        records = reference if key == 'source' else [dict(r, **v) for r, v in zip(reference, outputs[key])]
        metrics = api.evaluate(dataset, api.official_predictions(records), args.out / key)
        api.protocol.write_json(args.out / f'{key}_ap.json', metrics)
        print('AP', key, api.main_ap(metrics), flush=True)


def launch(args, jobs):
    processes, handles = [], []
    try:
        for stage, extra in jobs:
            handle = (args.out / (stage + '_' + '_'.join(map(str, extra)) + '.log')).open('w')
            handles.append(handle)
            command = ['rtk', 'proxy', sys.executable, str(Path(__file__).resolve()),
                       '--plan', str(args.plan), '--out', str(args.out), '--stage', stage] + list(map(str, extra))
            processes.append(subprocess.Popen(command, stdout=handle, stderr=subprocess.STDOUT))
        codes = [p.wait() for p in processes]
        if any(codes):
            raise RuntimeError(f'stage failed, exit codes {codes}; inspect logs, do not automatically retry')
    finally:
        for p in processes:
            if p.poll() is None:
                p.terminate()
                p.wait()
        for h in handles:
            h.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--stage', choices=('run', 'fit-image', 'fit-quality', 'forward', 'evaluate'), default='run')
    parser.add_argument('--seed', type=int)
    parser.add_argument('--gpu', type=int)
    parser.add_argument('--rank', type=int, choices=(0, 1, 2))
    args = parser.parse_args()
    os.chdir(ROOT)
    import screen_tj4d_hypothesis_verifier as base
    api = base.audit.load_api()
    plan = api.protocol.read_json(args.plan)
    validate_plan(plan)
    for path, digest in plan['sha256'].items():
        if api.protocol.sha256(Path(path)) != digest:
            raise RuntimeError('registered file changed: ' + path)
    for key in ('source_cache', 'quality_cache'):
        if cache_inventory(plan[key]) != plan[key + '_inventory_sha256']:
            raise RuntimeError('cached tensor inventory changed: ' + key)
    if args.stage != 'run':
        if args.stage == 'fit-image' and args.seed not in plan['seeds']:
            raise RuntimeError('unregistered seed')
        return {'fit-image': fit_image, 'fit-quality': fit_quality,
                'forward': forward, 'evaluate': evaluate}[args.stage](args, plan, api, base)
    if args.out.exists():
        raise RuntimeError('refuse overwrite/restart')
    args.out.mkdir(parents=True)
    started = time.time()
    api.protocol.write_json(args.out / 'plan.json', plan)
    jobs = [('fit-image', ['--seed', seed, '--gpu', 5+i]) for i, seed in enumerate(plan['seeds'])]
    launch(args, jobs + [('fit-quality', ['--gpu', 7])])
    api.protocol.write_json(args.out / 'stage.json', dict(stage='full_val_forward', elapsed_seconds=time.time()-started))
    time.sleep(2)
    launch(args, [('forward', ['--rank', rank]) for rank in range(3)])
    import torch
    parts = [torch.load(args.out / f'rank{rank}.pt', map_location='cpu') for rank in range(3)]
    count = len(torch.load(plan['reference'], map_location='cpu'))
    for rank, part in enumerate(parts):
        if part['indices'] != list(range(rank, count, 3)):
            raise RuntimeError('shard coverage mismatch')
        if any(len(v) != len(part['indices']) for v in part['outputs'].values()):
            raise RuntimeError('shard output count mismatch')
    if any(set(part['outputs']) != set(parts[0]['outputs']) for part in parts):
        raise RuntimeError('shard pair identities mismatch')
    outputs = {key: [parts[i % 3]['outputs'][key][i // 3] for i in range(count)]
               for key in parts[0]['outputs']}
    torch.save(outputs, args.out / 'outputs.pt')
    del outputs, parts
    api.protocol.write_json(args.out / 'stage.json', dict(stage='official_evaluation', elapsed_seconds=time.time()-started))
    time.sleep(2)
    launch(args, [('evaluate', ['--rank', rank]) for rank in range(3)])
    source = api.protocol.read_json(args.out / 'source_ap.json')
    if abs(api.main_ap(source) - 42.1288) > .0002:
        raise RuntimeError('source official AP mismatch')
    curve = [dict(seed=seed, epoch=epoch,
                  metrics=api.protocol.read_json(args.out / f'seed{seed}_ep{epoch}_ap.json'))
             for seed in plan['seeds'] for epoch in range(12, 17)]
    result = summarize(curve, source, plan['seeds'], plan['replication_minimum_overall_gain'])
    result.update(source=source, seconds=time.time()-started)
    api.protocol.write_json(args.out / 'curve.json', curve)
    api.protocol.write_json(args.out / 'summary.json', result)
    api.protocol.write_json(args.out / 'FINISHED.json', dict(exit_ok=True, seconds=time.time()-started,
        both_new_seeds_replicate=result['both_new_seeds_replicate'], automatic_long_training=False))
    print('DONE', {seed: r['overall_delta'] for seed, r in result['per_seed'].items()}, flush=True)


if __name__ == '__main__':
    main()
