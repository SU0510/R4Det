#!/usr/bin/env python3
"""Pre-registered Truck w/l/h-only short screen on physical GPU4.

Training and calibration read the existing frozen-source cache.  Full val is
online and is entered only after the calibration mechanism gate passes.
"""
import argparse
import copy
import datetime
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]


def utc_now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def standalone(name, alias):
    spec = importlib.util.spec_from_file_location(
        alias, ROOT / ('me_rssm/box_query/' + name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def physical_gpu4_guard():
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '4':
        raise RuntimeError('CUDA_VISIBLE_DEVICES must be exactly 4')
    text = subprocess.check_output([
        'nvidia-smi', '--id=4',
        '--query-gpu=memory.used,utilization.gpu',
        '--format=csv,noheader,nounits'], text=True)
    memory, utilization = [int(x.strip()) for x in text.split(',')]
    if memory > 1024 or utilization > 5:
        raise RuntimeError('physical GPU4 occupied: %d MiB, %d%%' % (memory, utilization))
    return dict(physical_gpu=4, before_memory_mib=memory,
                before_utilization=utilization, device=torch.cuda.get_device_name(0))


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(4)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def move(value, device):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {key: move(item, device) for key, item in value.items()}
    if isinstance(value, list):
        return [move(item, device) for item in value]
    if isinstance(value, tuple):
        return tuple(move(item, device) for item in value)
    return value


def verify_contract(plan, out):
    for path, expected in plan['input_sha256'].items():
        actual = sha256(ROOT / path)
        if actual != expected:
            raise RuntimeError('registered input changed: %s (%s != %s)' % (path, actual, expected))
    cache = Path(plan['source_cache'])
    manifest_path = cache / 'manifest.json'
    if sha256(manifest_path) != plan['source_cache_manifest_sha256']:
        raise RuntimeError('screen-cache manifest changed')
    manifest = read_json(manifest_path)
    if (manifest['plan_sha256'] != plan['source_cache_plan_sha256']
            or manifest['split'] != 'train' or manifest['full_dataset']
            or not manifest.get('screen_subset') or manifest['count'] != 544
            or manifest['source_parameter_sha256'] != plan['expected_source_parameter_sha256']):
        raise RuntimeError('screen-cache provenance contract failed')
    split = read_json(ROOT / plan['split_file'])
    expected = sorted(split['screen_fit'] + split['screen_calibration'])
    if manifest['indices'] != expected or len(split['screen_fit']) != 432 or len(split['screen_calibration']) != 112:
        raise RuntimeError('screen split/cache coverage mismatch')
    by_index = {item['index']: item for item in manifest['files']}
    if set(by_index) != set(expected):
        raise RuntimeError('screen-cache file index mismatch')
    return cache, by_index, split


def load_record(cache, item):
    record = torch.load(cache / item['path'], map_location='cpu')
    if record['index'] != item['index'] or record['sample_id'] != item['sample_id']:
        raise RuntimeError('cache record provenance mismatch')
    return record


def truck_inputs(record, bound, device):
    mask = record['labels'] == 3
    proposals = record['boxes'][mask].to(device).float()
    scores = record['scores'][mask].to(device).float()
    labels = record['labels'][mask].to(device).long()
    truth = record['gt_boxes'].to(device).float()
    truth_labels = record['gt_labels'].to(device).long()
    targets = TARGETS.build_targets(proposals, truth, truth_labels, bound)
    return proposals, scores, labels, targets, truth, truth_labels


def train_step(reader, optimizer, record, observation, bound, clip):
    proposals, scores, labels, targets, _, _ = truck_inputs(record, bound, observation['bev'].device)
    if not len(proposals):
        return dict(loss=0., proposals=0, repairable=0, original_tp=0,
                    out_of_bound=0, strata=[0, 0, 0, 0]), 0
    optimizer.zero_grad(set_to_none=True)
    result = reader(proposals, scores, labels, observation)
    weights, strata = TARGETS.score_stratum_weights(scores)
    losses = []
    for stage in result['stages']:
        predicted = TARGETS.predicted_codes(proposals, stage)
        per_sample = F.smooth_l1_loss(
            predicted, targets['target_code'], beta=.1, reduction='none').mean(-1)
        losses.append((per_sample * weights).sum() / weights.sum())
    loss = sum(losses) / len(losses)
    if not torch.isfinite(loss):
        raise RuntimeError('nonfinite Truck size loss')
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(reader.parameters(), clip)
    if not torch.isfinite(norm):
        raise RuntimeError('nonfinite Truck size gradient')
    optimizer.step()
    counts = [int((strata == index).sum()) for index in range(4)]
    return dict(loss=float(loss.detach()), proposals=len(proposals),
                repairable=int(targets['repairable'].sum()),
                original_tp=int(targets['original_tp'].sum()),
                out_of_bound=int(targets['out_of_bound'].sum()),
                strata=counts), len(proposals)


def aggregate_rows(rows):
    total = dict(loss=0., proposals=0, repairable=0, original_tp=0,
                 out_of_bound=0, strata=[0, 0, 0, 0], steps=0)
    for row in rows:
        if not row['proposals']:
            continue
        total['loss'] += row['loss']
        total['steps'] += 1
        for key in ('proposals', 'repairable', 'original_tp', 'out_of_bound'):
            total[key] += row[key]
        total['strata'] = [a + b for a, b in zip(total['strata'], row['strata'])]
    total['loss'] /= max(total['steps'], 1)
    return total


def load_frozen_api(plan):
    snapshot = str(Path(plan['source_snapshot']).resolve())
    sys.path[:] = [snapshot] + [item for item in sys.path if item not in ('', str(ROOT))]
    spec = importlib.util.spec_from_file_location(
        'frozen_truck_size_box_query_api', Path(snapshot) / 'tools/box_query.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    if str(module.ROOT) != snapshot:
        raise RuntimeError('frozen source API root mismatch')
    return module


def subset_dataset(dataset, indices):
    result = copy.copy(dataset)
    result.data_infos = [dataset.data_infos[index] for index in indices]
    return result


def calibration_epoch(reader, cache, by_index, indices, bound, cal_dataset):
    outputs, records = [], []
    before_all, after_all, assigned_all, repairable_all = [], [], [], []
    strata_rows = {str(index): dict(repair=0, damage=0, original_tp=0,
                                    repairable=0) for index in range(4)}
    out_of_bound = 0
    with torch.no_grad():
        for index in indices:
            record = load_record(cache, by_index[index])
            obs = move(record['observation'], 'cuda')
            proposals, scores, labels, targets, truth, truth_labels = truck_inputs(
                record, bound, 'cuda')
            if len(proposals):
                result = reader(proposals, scores, labels, obs)
                refined = result['boxes']
                truck_truth = truth[truth_labels == 3]
                if len(truck_truth):
                    refined_iou = CORE.overlaps(refined, truck_truth)
                    rows = torch.arange(len(proposals), device=proposals.device)
                    after = refined_iou[rows, targets['assigned_gt']]
                else:
                    after = torch.zeros_like(targets['source_iou'])
                before = targets['source_iou']
                repair = (before < .5) & (after >= .5)
                damage = (before >= .5) & (after < .5)
                weights, strata = TARGETS.score_stratum_weights(scores)
                del weights
                for stratum in range(4):
                    mask = strata == stratum
                    row = strata_rows[str(stratum)]
                    row['repair'] += int((repair & mask).sum())
                    row['damage'] += int((damage & mask).sum())
                    row['original_tp'] += int((targets['original_tp'] & mask).sum())
                    row['repairable'] += int((targets['repairable'] & mask).sum())
                before_all.append(before[targets['repairable']].cpu())
                after_all.append(after[targets['repairable']].cpu())
                assigned_all.append(targets['assigned_gt'][targets['repairable']].cpu())
                repairable_all.append(targets['repairable'].cpu())
                out_of_bound += int(targets['out_of_bound'].sum())
                new = record['boxes'].clone()
                mask = record['labels'] == 3
                new[mask] = refined.cpu()
                if not torch.equal(new[~mask], record['boxes'][~mask]):
                    raise RuntimeError('calibration changed protected class')
                if not torch.equal(new[:, :3], record['boxes'][:, :3]):
                    raise RuntimeError('calibration changed bottom xyz')
            else:
                new = record['boxes'].clone()
            outputs.append(new)
            records.append(record)
    return dict(outputs=outputs, records=records, before=before_all,
                after=after_all, assigned=assigned_all,
                repairable=repairable_all, strata=strata_rows,
                out_of_bound=out_of_bound)


def summarize_calibration(payload):
    before = torch.cat(payload['before']) if payload['before'] else torch.empty(0)
    after = torch.cat(payload['after']) if payload['after'] else torch.empty(0)
    gains = after - before
    repair = int(((before < .5) & (after >= .5)).sum())
    damage = int(((before >= .5) & (after < .5)).sum())
    original_tp = sum(row['original_tp'] for row in payload['strata'].values())
    high = payload['strata']['3']
    net_high = high['repair'] - high['damage']
    return dict(
        repairable=int(len(before)), repaired=repair, damaged=damage,
        median_size_iou_gain=float(gains.median()) if len(gains) else 0.,
        mean_size_iou_gain=float(gains.mean()) if len(gains) else 0.,
        original_tp=original_tp, out_of_bound=payload['out_of_bound'],
        score_ge_0_25=high, net_tp_score_ge_0_25=net_high,
        original_tp_damage_fraction=(float(damage) / original_tp if original_tp else 0.),
        strata=payload['strata'])


def evaluate_calibration(api, dataset, indices, payload, out, epoch):
    subset = subset_dataset(dataset, indices)
    predictions = api.official_predictions(payload['records'], payload['outputs'])
    return api.evaluate(subset, predictions, out / ('calibration_epoch_%02d' % epoch))


def full_val(plan, api, core, out, checkpoints):
    source_plan = copy.deepcopy(plan)
    source_plan['reader'] = plan['source_reader']
    source, _ = api.source_model(source_plan, out / 'source_model', cuda=True)
    source.eval()
    dataset = api.dataset_for(plan, 'val')
    readers = {}
    for epoch, state in checkpoints.items():
        reader = core.BoxQueryReader(**plan['reader_type']).cuda()
        reader.load_state_dict(state)
        reader.eval()
        readers[epoch] = reader
    records = []
    boxes = {epoch: [] for epoch in readers}
    diagnostics = {epoch: [] for epoch in readers}
    with torch.no_grad():
        for index in range(len(dataset)):
            data = api.batch_for(dataset, index)
            baseline, observed = api.observe(source, data)
            record = api.sample_record(dataset, index, baseline, data=data)
            records.append(record)
            obs = dict(bev=observed['bev'][0].detach().half().float(),
                       img_feats=[item[0].detach().half().float()
                                  for item in observed['img_feats']],
                       points=observed['points'][0].detach().float(),
                       lidar2img=observed['lidar2img'][0].detach().float(),
                       image_hw=observed['image_hw'])
            for epoch, reader in readers.items():
                output, _ = core.refine_truck_dimensions(reader, baseline, obs)
                current = output['boxes_3d'].tensor.detach().cpu().float()
                boxes[epoch].append(current)
                if not torch.equal(current[:, :3], record['boxes'][:, :3]):
                    raise RuntimeError('full-val changed bottom xyz')
                protected = record['labels'] != 3
                if not torch.equal(current[protected], record['boxes'][protected]):
                    raise RuntimeError('full-val changed protected classes')
                proposals, _, _, targets, truth, truth_labels = truck_inputs(
                    record, plan['treatment']['bounds_log_ratio'][0], 'cuda')
                if len(proposals):
                    truck_truth = truth[truth_labels == 3]
                    if len(truck_truth):
                        refined_iou = core.overlaps(
                            output['boxes_3d'].tensor.to('cuda').float()[record['labels'].to('cuda') == 3],
                            truck_truth)
                        rows = torch.arange(len(proposals), device='cuda')
                        after = refined_iou[rows, targets['assigned_gt']]
                    else:
                        after = torch.zeros_like(targets['source_iou'])
                    diagnostics[epoch].append(dict(
                        before=targets['source_iou'].cpu(),
                        after=after.cpu(),
                        repairable=int(targets['repairable'].sum()),
                        out_of_bound=int(targets['out_of_bound'].sum())))
            if index % 100 == 0:
                print('full val', index + 1, '/', len(dataset), flush=True)
    if api.tensor_digest(source) != plan['expected_source_parameter_sha256']:
        raise RuntimeError('full val altered frozen source parameters')
    baseline_ap = api.evaluate(dataset, api.official_predictions(records),
                               out / 'full_val_source')
    if abs(api.main_ap(baseline_ap) - plan['source_reference_ap']['overall_3d_moderate']) > plan['source_ap_tolerance']:
        raise RuntimeError('online source does not reproduce registered batch1 AP')
    metrics, summaries = {}, {}
    for epoch, current in boxes.items():
        metrics[epoch] = api.evaluate(
            dataset, api.official_predictions(records, current),
            out / ('full_val_epoch_%02d' % epoch))
        before_rows = [row['before'] for row in diagnostics[epoch] if len(row['before'])]
        after_rows = [row['after'] for row in diagnostics[epoch] if len(row['after'])]
        before = torch.cat(before_rows) if before_rows else torch.empty(0)
        after = torch.cat(after_rows) if after_rows else torch.empty(0)
        summaries[epoch] = dict(
            repairable=int(sum(row['repairable'] for row in diagnostics[epoch])),
            repaired=int(((before < .5) & (after >= .5)).sum()),
            damaged=int(((before >= .5) & (after < .5)).sum()),
            median_size_iou_gain=float((after - before).median()) if len(before) else 0.,
            out_of_bound=int(sum(row['out_of_bound'] for row in diagnostics[epoch])))
    torch.save(dict(records=records, boxes=boxes), out / 'full_val_predictions.pt')
    return baseline_ap, metrics, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--plan', type=Path, default=ROOT / 'me_rssm/box_query/experiment_truck_size_repair_20261020.json')
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--preflight-only', action='store_true')
    args = parser.parse_args()
    global CORE, TARGETS
    started, stage = time.time(), 'preflight'
    out = args.out.resolve()
    receipt_path = out / 'runtime_receipt.json'
    try:
        plan = read_json(args.plan)
        if plan['budget']['gpu'] != 4:
            raise RuntimeError('plan is not registered for GPU4')
        if args.out.exists():
            raise RuntimeError('output exists; no implicit resume')
        guard = physical_gpu4_guard()
        seed_all(plan['budget']['seed'])
        receipt = dict(pid=os.getpid(), start_utc=utc_now(), plan=str(args.plan),
                       plan_sha256=sha256(args.plan), command=sys.argv,
                       cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
                       **guard)
        out.mkdir(parents=True)
        write_json(receipt_path, receipt)
        write_json(out / 'stage.json', dict(stage=stage, utc=utc_now()))
        CORE = standalone('reader', 'truck_size_train_reader')
        TARGETS = standalone('truck_size', 'truck_size_train_targets')
        cache, by_index, split = verify_contract(plan, out)
        api = load_frozen_api(plan)
        cal_dataset = api.dataset_for(plan, 'train')
        if args.preflight_only:
            target_audit = dict(frames=0, proposal_frames=0,
                                no_truck_gt_proposal_frames=0,
                                proposals=0, target_rows=0)
            for index in split['screen_fit'] + split['screen_calibration']:
                record = load_record(cache, by_index[index])
                proposals, _, _, target, _, truth_labels = truck_inputs(
                    record, plan['treatment']['bounds_log_ratio'][0], 'cuda')
                count = len(proposals)
                if len(target['target_code']) != count:
                    raise RuntimeError('cached target rows do not match Truck proposals')
                if count and not int((truth_labels == 3).sum()):
                    if target['target_code'].abs().any():
                        raise RuntimeError('no-Truck-GT frame does not target identity')
                    if (target['repairable'].any() or target['original_tp'].any()
                            or target['out_of_bound'].any()):
                        raise RuntimeError('no-Truck-GT frame has active target masks')
                    target_audit['no_truck_gt_proposal_frames'] += 1
                target_audit['frames'] += 1
                target_audit['proposal_frames'] += int(count > 0)
                target_audit['proposals'] += count
                target_audit['target_rows'] += len(target['target_code'])
            if (target_audit['frames'] != 544
                    or target_audit['target_rows'] != target_audit['proposals']):
                raise RuntimeError('full cached target audit failed')
            print('target audit', target_audit, flush=True)
            for index in (split['screen_fit'][0], split['screen_calibration'][0]):
                record = load_record(cache, by_index[index])
                obs = move(record['observation'], 'cuda')
                proposals, scores, labels, target, _, _ = truck_inputs(
                    record, plan['treatment']['bounds_log_ratio'][0], 'cuda')
                check_reader = CORE.BoxQueryReader(**plan['reader_type']).cuda().eval()
                with torch.no_grad():
                    result = check_reader(proposals, scores, labels, obs)
                if not torch.equal(result['boxes'], proposals):
                    raise RuntimeError('zero-initialized dims reader is not identity')
                print('preflight frame', index, 'Truck', len(proposals),
                      'repairable', int(target['repairable'].sum()), flush=True)
            prediction_manifest = read_json(Path(plan['source_predictions']) / 'manifest.json')
            if (prediction_manifest['plan_sha256'] != plan['source_cache_plan_sha256']
                    or prediction_manifest['count'] != 2040
                    or prediction_manifest['indices'] != list(range(2040))):
                raise RuntimeError('cached source predictions provenance mismatch')
            static = torch.load(Path(plan['source_predictions']) / 'predictions.pt',
                                map_location='cpu')
            full_dataset = api.dataset_for(plan, 'val')
            baseline = api.evaluate(
                full_dataset, api.official_predictions(static),
                out / 'preflight_cached_source')
            if abs(api.main_ap(baseline) - plan['source_reference_ap']['overall_3d_moderate']) > plan['source_ap_tolerance']:
                raise RuntimeError('cached source predictions do not reproduce 42.1288')
            cal_subset = subset_dataset(cal_dataset, split['screen_calibration'])
            cal_records = [load_record(cache, by_index[index])
                           for index in split['screen_calibration']]
            cal_metrics = api.evaluate(
                cal_subset, api.official_predictions(cal_records),
                out / 'preflight_cached_calibration')
            write_json(out / 'PREFLIGHT_OK.json', dict(
                ok=True, source_overall=api.main_ap(baseline),
                metrics=baseline, calibration_metrics=cal_metrics,
                fit_frames=432, calibration_frames=112,
                target_audit=target_audit,
                gpu=guard, plan_sha256=sha256(args.plan), utc=utc_now()))
            print('PREFLIGHT_OK', api.main_ap(baseline), flush=True)
            return 0
        reader = CORE.BoxQueryReader(**plan['reader_type']).cuda()
        optimizer = torch.optim.AdamW(
            reader.parameters(), lr=plan['budget']['lr'],
            weight_decay=plan['budget']['weight_decay'])
        curve_path = out / 'curve.json'
        curve = []
        checkpoints = {}
        baseline_cal_ap = None
        for epoch in range(1, plan['budget']['epochs'] + 1):
            stage = 'train_epoch_%d' % epoch
            write_json(out / 'stage.json', dict(stage=stage, utc=utc_now(), epoch=epoch))
            reader.train()
            lr = plan['budget']['lr'] * (
                .1 + .9 * .5 * (1 + math.cos(math.pi * (epoch - 1) / plan['budget']['epochs'])))
            optimizer.param_groups[0]['lr'] = lr
            indices = list(split['screen_fit'])
            random.Random(plan['budget']['seed'] + epoch).shuffle(indices)
            rows = []
            for position, index in enumerate(indices, 1):
                record = load_record(cache, by_index[index])
                obs = move(record['observation'], 'cuda')
                row, _ = train_step(reader, optimizer, record, obs,
                                    plan['treatment']['bounds_log_ratio'][0],
                                    plan['budget']['grad_clip'])
                rows.append(row)
                if position % 50 == 0:
                    print('epoch', epoch, 'fit', position, '/', len(indices), flush=True)
            fit = aggregate_rows(rows)
            reader.eval()
            payload = calibration_epoch(
                reader, cache, by_index, split['screen_calibration'],
                plan['treatment']['bounds_log_ratio'][0], cal_dataset)
            calendar = summarize_calibration(payload)
            metrics = evaluate_calibration(
                api, cal_dataset, split['screen_calibration'], payload, out, epoch)
            if baseline_cal_ap is None:
                subset = subset_dataset(cal_dataset, split['screen_calibration'])
                baseline_cal_ap = api.evaluate(
                    subset, api.official_predictions(payload['records']),
                    out / 'calibration_source')
                write_json(out / 'calibration_source_ap.json', baseline_cal_ap)
            truck_key = 'pts_bbox/KITTI/Truck_3D_moderate_strict'
            calendar['truck_calibration_ap'] = metrics[truck_key]
            calendar['source_truck_calibration_ap'] = baseline_cal_ap[truck_key]
            calendar['truck_calibration_ap_delta'] = metrics[truck_key] - baseline_cal_ap[truck_key]
            state = reader.state_dict()
            checkpoint_name = 'reader_epoch_%02d.pth' % epoch
            torch.save(dict(reader=state, optimizer=optimizer.state_dict(),
                            epoch=epoch, plan_sha256=sha256(args.plan),
                            source_cache_manifest_sha256=sha256(cache / 'manifest.json'),
                            rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state()),
                       out / checkpoint_name)
            if plan['budget']['comparison_window'][0] <= epoch <= plan['budget']['comparison_window'][1]:
                checkpoints[epoch] = {key: value.cpu() for key, value in state.items()}
            row = dict(epoch=epoch, lr=lr, fit=fit, calibration=calendar,
                       calibration_metrics=metrics, elapsed_seconds=time.time() - started)
            curve.append(row)
            write_json(curve_path, curve)
            write_json(out / 'progress.json', dict(
                epoch=epoch, epochs=plan['budget']['epochs'], fit=fit,
                calibration=calendar, utc=utc_now(), elapsed_seconds=time.time() - started))
            print('epoch', epoch, 'loss', fit['loss'], 'cal repair/damage',
                  calendar['repaired'], calendar['damaged'], 'cal Truck AP',
                  calendar['truck_calibration_ap'], flush=True)
        final = curve[-1]['calibration']
        gate = dict(
            repairable_count=final['repairable'] >= plan['mechanism_gate']['min_repairable_truck'],
            median_size_iou_gain=final['median_size_iou_gain'] >= plan['mechanism_gate']['median_size_iou_gain'],
            net_tp_score_ge_0_25=final['net_tp_score_ge_0_25'] > 0,
            original_tp_damage_fraction=final['original_tp_damage_fraction'] <= plan['mechanism_gate']['max_original_tp_damage_fraction'],
            truck_calibration_ap_not_below_source=final['truck_calibration_ap'] >= final['source_truck_calibration_ap'],
        )
        write_json(out / 'mechanism_gate.json', dict(passed=all(gate.values()), checks=gate,
                                                      final=final))
        if not all(gate.values()):
            write_json(out / 'FAILED.json', dict(
                exit_ok=False, reason='calibration mechanism gate failed', gate=gate,
                plan_sha256=sha256(args.plan), elapsed_seconds=time.time() - started))
            return 2
        stage = 'full_val'
        write_json(out / 'stage.json', dict(stage=stage, utc=utc_now()))
        baseline, metrics, diagnostics = full_val(
            plan, api, CORE, out, checkpoints)
        window = [epoch for epoch in range(
            plan['budget']['comparison_window'][0],
            plan['budget']['comparison_window'][1] + 1)]
        keys = metrics[window[0]].keys()
        mean = {key: sum(metrics[epoch][key] for epoch in window) / len(window) for key in keys}
        overall_key = 'pts_bbox/KITTI/Overall_3D_moderate'
        truck_key = 'pts_bbox/KITTI/Truck_3D_moderate_strict'
        protected = ['Car', 'Pedestrian', 'Cyclist']
        deltas = {key: mean[key] - baseline[key] for key in keys}
        truck_delta = deltas[truck_key]
        overall_delta = deltas[overall_key]
        truck_epoch_deltas = {epoch: metrics[epoch][truck_key] - baseline[truck_key]
                              for epoch in window}
        protected_unchanged = all(
            abs(deltas['pts_bbox/KITTI/%s_3D_moderate_strict' % name]) <= plan['source_ap_tolerance']
            for name in protected)
        gate = dict(
            truck_gain=truck_delta >= plan['full_val_gate']['truck_ap_gain_min'],
            overall_gain=overall_delta >= plan['full_val_gate']['implied_overall_gain_min'],
            positive_truck_epochs=sum(value > 0 for value in truck_epoch_deltas.values())
                >= plan['full_val_gate']['min_positive_truck_epochs'],
            protected_classes_unchanged=protected_unchanged,
        )
        peak_epoch = max(window, key=lambda epoch: metrics[epoch][overall_key])
        summary = dict(
            window=window, n=len(window), window_metrics=mean,
            window_delta=deltas, truck_epoch_deltas=truck_epoch_deltas,
            all_recorded_val_peak=dict(value=metrics[peak_epoch][overall_key],
                                       epoch=peak_epoch),
            best_saved=dict(value=metrics[peak_epoch][overall_key],
                            epoch=peak_epoch),
            source_baseline=baseline, full_val_diagnostics=diagnostics,
            gate=gate, gate_passed=all(gate.values()),
            evidence_scope='single frozen detector; reader-seed screen; not independent detector seed')
        write_json(out / 'summary.json', summary)
        write_json(out / 'FINISHED.json', dict(
            exit_ok=True, plan_sha256=sha256(args.plan),
            mechanism_gate_passed=True, full_val_gate_passed=all(gate.values()),
            elapsed_seconds=time.time() - started))
        return 0 if all(gate.values()) else 3
    except Exception as error:
        if out.exists():
            write_json(out / 'FAILED.json', dict(
                exit_ok=False, stage=stage, error=repr(error),
                elapsed_seconds=time.time() - started, utc=utc_now()))
        raise


if __name__ == '__main__':
    sys.exit(main())
