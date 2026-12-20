#!/usr/bin/env python3
"""Saved-box direction audit, NOT deployable performance or a training result.

Templates use train-fit labels only. Validation GT is used ONLY for explicitly
labelled oracle selection/ranking. Geometry, score and their interaction are
separated; original evaluation membership/bbox/ignore rules remain fixed.
"""
import argparse
import copy
import json
import os
from pathlib import Path
import pickle
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import audit_box_query_screen as audit


def dimension_templates(dimensions, count=3):
    """Deterministic log-dimension k-medians; no validation/score selection."""
    values = np.log(np.asarray(dimensions, dtype=np.float64))
    if values.ndim != 2 or values.shape[1] != 3 or len(values) < count:
        raise ValueError('insufficient dimension samples')
    centres = [np.median(values, axis=0)]
    for _ in range(count - 1):
        distance = ((values[:, None] - np.asarray(centres)[None]) ** 2).sum(-1).min(-1)
        centres.append(values[distance.argmax()])
    centres = np.asarray(centres)
    for _ in range(50):
        assignment = ((values[:, None] - centres[None]) ** 2).sum(-1).argmin(-1)
        updated = np.asarray([np.median(values[assignment == k], axis=0)
                              if np.any(assignment == k) else centres[k] for k in range(count)])
        if np.max(np.abs(updated - centres)) < 1.e-9:
            break
        centres = updated
    order = np.argsort(centres[:, 0], kind='stable')  # camera length
    return np.exp(centres[order])


def camera_boxes(anno):
    return np.concatenate((anno['location'], anno['dimensions'], anno['rotation_y'][:, None]), axis=1)


def hypotheses(anno, info, templates, offsets=(-.5, -.25, 0., .25, .5)):
    """Identity plus train-template/height candidates; fixed xy/yaw/slots.

    Tensor [N,K,7] in camera coordinates. Index0 is exact original. Candidate
    dimensions have the same total log-size bound .7 as v1. Offsets use original
    height and physical LiDAR centre-z, NOT camera y or bottom-z.
    """
    original = camera_boxes(anno)
    count = len(original)
    dims = np.repeat(anno['dimensions'][:, None], 4, axis=1)
    for cls in ('Car', 'Truck'):
        mask = anno['name'] == cls
        if mask.any():
            ratios = np.log(templates[cls][None] / dims[mask, :1])
            dims[mask, 1:] = dims[mask, :1] * np.exp(ratios.clip(-.7, .7))
    dims = np.repeat(dims[:, :, None], len(offsets), axis=2).reshape(count, -1, 3)
    delta = np.tile(np.asarray(offsets), 4)[None] * anno['dimensions'][:, 1:2]
    xyz = audit.lidar_locations(anno, info)
    locations = np.repeat(xyz[:, None], dims.shape[1], axis=1)
    locations[:, :, 2] += delta - (dims[:, :, 1] - anno['dimensions'][:, 1:2]) * .5
    transform = info['calib']['R0_rect'] @ info['calib']['Tr_velo_to_cam']
    homogeneous = np.concatenate((locations, np.ones((*locations.shape[:2], 1))), axis=-1)
    locations = (homogeneous @ transform.T)[..., :3]
    rotations = np.repeat(anno['rotation_y'][:, None, None], dims.shape[1], axis=1)
    candidates = np.concatenate((locations, dims, rotations), axis=-1)
    return np.concatenate((original[:, None], candidates), axis=1)


def score_oracle(anno, overlap, gt):
    """Max same-class GT IoU score; optimistic diagnostic, not a strict bound."""
    output = copy.deepcopy(anno)
    same = anno['name'][:, None] == gt['name'][None]
    quality = np.where(same, overlap, 0.).max(-1) if len(gt['name']) else np.zeros(len(same))
    mask = np.isin(anno['name'], ['Car', 'Truck'])
    output['score'][mask] = quality[mask]  # no threshold search, no GT-box injection
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--gpu', type=int, default=6)
    args = parser.parse_args()
    os.chdir(ROOT)
    if args.out.exists():
        raise RuntimeError('refuse overwrite')
    api = audit.load_api()
    api.gpu_guard(args.gpu)
    api.seed_all(20261018)
    import mmdet3d.core.evaluation.kitti_utils.eval as ev
    args.out.mkdir(parents=True)
    started = time.time()
    train = pickle.loads((ROOT / 'data/TJ4D/TJ4D_infos_train.pkl').read_bytes())
    split = api.protocol.read_json(ROOT / 'docs/box_query_v1_split_20261018.json')
    templates = {}
    populations = {}
    for cls in ('Car', 'Truck'):
        values = np.concatenate([i['annos']['dimensions'][i['annos']['name'] == cls]
                                 for n, i in enumerate(train) if n in set(split['fit'])])
        templates[cls] = dimension_templates(values)
        populations[cls] = dict(n=len(values), dimension_templates_camera_lhw=templates[cls].tolist(),
            dimension_p10_p50_p90=np.percentile(values, [10, 50, 90], axis=0).tolist())
    infos = pickle.loads((ROOT / 'data/TJ4D/TJ4D_infos_val.pkl').read_bytes())
    gt = [copy.deepcopy(i['annos']) for i in infos]
    original = pickle.loads((audit.BASE / 'screen_parallel/S_ep16_basepts_bbox.pkl').read_bytes())
    overlaps0 = ev.calculate_iou_partly(original, gt, 2, num_parts=200)[0]
    variants = {'source': original, 'source_score_oracle': [], 'hypothesis_oracle': [],
                'hypothesis_plus_score_oracle': []}
    coverage = {cls: dict(valid_gt=0, source_recall=0, source_recall_score025=0,
                         hypothesis_recall=0, hypothesis_recall_score025=0) for cls in ('Car', 'Truck')}
    overlaps_hyp = []
    for index, (old, truth, info, overlap0) in enumerate(zip(original, gt, infos, overlaps0)):
        candidate = hypotheses(old, info, templates)
        n, k = candidate.shape[:2]
        all_iou = ev.d3_box_overlap(candidate.reshape(-1, 7), camera_boxes(truth)).reshape(n, k, -1) if len(truth['name']) else np.zeros((n, k, 0))
        same = old['name'][:, None] == truth['name'][None]
        best = np.where(same[:, None], all_iou, 0.).max(-1) if len(truth['name']) else np.zeros((n,k))
        chosen = best.argmax(-1)
        chosen[~np.isin(old['name'], ['Car', 'Truck'])] = 0
        new = copy.deepcopy(old)
        selected = candidate[np.arange(n), chosen]
        new['location'], new['dimensions'] = selected[:, :3].astype(old['location'].dtype), selected[:, 3:6].astype(old['dimensions'].dtype)
        # Recompute after output dtype roundtrip for exact official geometry.
        overlap_new = ev.d3_box_overlap(camera_boxes(new), camera_boxes(truth)) if len(truth['name']) else np.zeros((n,0))
        overlaps_hyp.append(overlap_new)
        variants['hypothesis_oracle'].append(new)
        variants['source_score_oracle'].append(score_oracle(old, overlap0, truth))
        variants['hypothesis_plus_score_oracle'].append(score_oracle(new, overlap_new, truth))
        for cls in coverage:
            data = audit.prepare(ev, [truth], [old], cls)
            valid = np.asarray(data[2][0]) == 0
            pdmask = old['name'] == cls
            high = pdmask & (old['score'] >= .25)
            c = coverage[cls]
            c['valid_gt'] += int(valid.sum())
            for key, ov, mask in [('source_recall', overlap0, pdmask), ('source_recall_score025', overlap0, high),
                                 ('hypothesis_recall', all_iou.max(1), pdmask), ('hypothesis_recall_score025', all_iou.max(1), high)]:
                c[key] += int(((ov[mask].max(0) > .5) & valid).sum()) if mask.any() else 0
        if index % 200 == 0:
            print('hypothesis frame', index, '/', len(gt), flush=True)
    report = dict(purpose=__doc__, train_fit_population=populations, coverage=coverage, cases={},
        candidate_count=21, source_forward_calls=0, optimizer_steps=0,
        caveats=['All non-source cases use val GT: NOT deployable AP, not independent performance evidence.',
                 'Max-IoU reranking is an optimistic diagnostic, NOT a mathematically optimal AP bound.',
                 'Fixed source bbox/evaluation membership; no reproject/refilter/NMS. GT recall ignores competition.',
                 'Train-fit prototypes only; no val selection of offsets/templates/score mixtures.'])
    baseline = api.protocol.read_json(audit.BASE / 'screen_parallel/baseline_ap.json')
    for name, dt in variants.items():
        overlap = overlaps_hyp if name.startswith('hypothesis') else overlaps0
        case = {}
        for cls in ('Car', 'Truck'):
            curve = audit.official_curve(ev, overlap, audit.prepare(ev, gt, dt, cls))
            case[cls] = curve
            if name == 'source':
                expected = baseline['pts_bbox/KITTI/' + cls + '_3D_moderate_strict']
                if abs(curve['ap'] - expected) > .00006:
                    raise RuntimeError('official source mismatch')
        report['cases'][name] = case
        report['seconds'] = time.time() - started
        api.protocol.write_json(args.out / 'report.json', report)
        print('CASE', name, {c: r['ap'] for c, r in case.items()}, flush=True)
    report['inputs_sha256'] = {str(p): api.protocol.sha256(p) for p in [Path(__file__), ROOT/'docs/box_query_v1_split_20261018.json', ROOT/'data/TJ4D/TJ4D_infos_train.pkl', ROOT/'data/TJ4D/TJ4D_infos_val.pkl',audit.BASE/'screen_parallel/S_ep16_basepts_bbox.pkl']}
    api.protocol.write_json(args.out/'report.json', report)
    api.protocol.write_json(args.out/'FINISHED.json', dict(exit_ok=True, seconds=report['seconds']))


if __name__ == '__main__':
    main()
