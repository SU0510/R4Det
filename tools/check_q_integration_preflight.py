#!/usr/bin/env python3
"""One-frame Q integration deployment check; no training or AP claim."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha256_file(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def sha256_tensor(value):
    return hashlib.sha256(
        value.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def result_digest(result):
    boxes, scores, labels = result
    digest = hashlib.sha256()
    for name, value in (
            ('boxes', boxes.tensor), ('scores', scores), ('labels', labels)):
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, default=0)
    parser.add_argument('--config', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError('refuse to overwrite preflight check output')
    args.out.mkdir(parents=True)
    started = time.time()

    import training_old_version
    training_old_version.use_old_version()
    import torch
    from mmcv import Config
    from mmdet3d.core.bbox import LiDARInstance3DBoxes
    from mmdet3d.models.builder import build_head

    if not torch.cuda.is_available():
        raise RuntimeError('CUDA is required')
    torch.cuda.set_device(args.gpu)
    device = torch.device('cuda', args.gpu)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    config_path = args.config.resolve()
    cfg = Config.fromfile(str(config_path))
    if not cfg.model.pts_bbox_head.use_iou_branch:
        raise RuntimeError('checkpoint config does not enable the Q branch')

    checkpoint = torch.load(args.checkpoint, map_location='cpu')
    full_state = checkpoint.get('state_dict', checkpoint)
    head_state = {
        key[len('pts_bbox_head.'):]: value
        for key, value in full_state.items()
        if key.startswith('pts_bbox_head.')}
    if 'conv_iou.weight' not in head_state or 'conv_iou.bias' not in head_state:
        raise RuntimeError('integration checkpoint has no Q parameters')
    supervised_batches = int(head_state['_iou3d_supervised_batches'])
    if supervised_batches <= 0:
        raise RuntimeError('integration checkpoint has no Q supervision')

    def build_model(use_iou_branch):
        head_cfg = copy.deepcopy(dict(cfg.model.pts_bbox_head))
        if use_iou_branch:
            head_cfg.update(
                use_iou_branch=True,
                iou_score_fusion=False,
                train_cfg=cfg.model.train_cfg.pts,
                test_cfg=cfg.model.test_cfg.pts)
        else:
            head_cfg.update(
                use_iou_branch=False,
                iou_target_type='legacy_centerness',
                iou_per_class=False,
                iou_negative_samples=0,
                iou_geometry_samples=0,
                iou_score_fusion=False,
                iou_score_classes=None,
                train_cfg=cfg.model.train_cfg.pts,
                test_cfg=cfg.model.test_cfg.pts)
        head = build_head(head_cfg).to(device)
        head_keys = set(head.state_dict())
        selected_state = {
            key: value for key, value in head_state.items()
            if key in head_keys and (use_iou_branch or
                                     not key.startswith('conv_iou.'))}
        incompatible = head.load_state_dict(selected_state, strict=False)
        unexpected = list(incompatible.unexpected_keys)
        missing = [key for key in incompatible.missing_keys
                   if use_iou_branch or not key.startswith('conv_iou.')]
        if unexpected or missing:
            raise RuntimeError(
                f'checkpoint/head mismatch unexpected={unexpected} missing={missing}')
        head.eval()
        for parameter in head.parameters():
            parameter.requires_grad_(False)
        return head

    q_head = build_model(use_iou_branch=True)
    base_head = build_model(use_iou_branch=False)
    q_state = q_head.state_dict()
    base_state = base_head.state_dict()
    common_nonquality = sorted(set(q_state) & set(base_state))
    q_only = set(q_state) - set(base_state)
    expected_q_only = {
        'conv_iou.weight', 'conv_iou.bias', '_iou3d_supervised_batches'}
    if q_only != expected_q_only:
        raise RuntimeError(f'unexpected Q-only state keys: {sorted(q_only)}')
    if set(base_state) - set(q_state):
        raise RuntimeError('base head has state keys absent from Q head')
    mismatches = [key for key in common_nonquality
                  if not torch.equal(q_state[key], base_state[key])]
    if mismatches:
        raise RuntimeError(f'Q/base head non-quality state differs: {mismatches}')

    cache = Path(
        '/data/lurui/work_dirs/box_query_v1_screen_paired_20261018/screen_cache')
    manifest = json.loads((cache / 'manifest.json').read_text())
    item = manifest['files'][0]
    record = torch.load(cache / item['path'], map_location='cpu')
    features = [record['observation']['bev'].to(device).float()[None]]
    metadata = [dict(box_type_3d=LiDARInstance3DBoxes)]

    with torch.no_grad():
        # Forward with fusion enabled so the score side-channel is pinned to
        # this exact class-score tuple; decoding can then toggle fusion on/off.
        q_head.iou_score_fusion = True
        q_outputs = q_head(features)
        q_head.iou_score_fusion = False
        q_off = q_head.get_bboxes(*q_outputs, metadata)[0]
        base_outputs = base_head(features)
        base_off = base_head.get_bboxes(*base_outputs, metadata)[0]
        q_head.iou_score_fusion = True
        q_on = q_head.get_bboxes(*q_outputs, metadata)[0]
    q_head.iou_score_fusion = False

    q_off_boxes, q_off_scores, q_off_labels = q_off
    base_off_boxes, base_off_scores, base_off_labels = base_off
    q_on_boxes, q_on_scores, q_on_labels = q_on
    exact_pairs = dict(
        boxes=torch.equal(q_off_boxes.tensor, base_off_boxes.tensor),
        scores=torch.equal(q_off_scores, base_off_scores),
        labels=torch.equal(q_off_labels, base_off_labels))
    if not all(exact_pairs.values()):
        raise RuntimeError(f'Q-off != base/Q-off: {exact_pairs}')

    for boxes, scores in ((q_on_boxes, q_on_scores),):
        if not torch.isfinite(boxes.tensor).all() or not torch.isfinite(scores).all():
            raise RuntimeError('Q-on deployment output is nonfinite')
    scores_changed = not torch.equal(q_off_scores, q_on_scores)
    if not scores_changed:
        raise RuntimeError('Q-on did not change any deployed score')

    result = dict(
        status='passed',
        gpu_physical=4,
        gpu_visible_index=args.gpu,
        config=str(config_path),
        config_sha256=sha256_file(config_path),
        checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=sha256_file(args.checkpoint),
        checkpoint_iter=int(checkpoint.get('meta', {}).get('iter', -1)),
        record_index=int(record['index']),
        sample_id=record['sample_id'],
        gt_count=int(len(record['gt_boxes'])),
        supervised_batches=supervised_batches,
        quality_dtype=str(q_state['conv_iou.weight'].dtype),
        quality_shape=list(q_state['conv_iou.weight'].shape),
        nonquality_state_tensors_exact=len(common_nonquality),
        q_off_matches_base=exact_pairs,
        q_off_digest=result_digest(q_off),
        base_off_digest=result_digest(base_off),
        q_on_digest=result_digest(q_on),
        q_off_scores_sha256=sha256_tensor(q_off_scores),
        q_on_scores_sha256=sha256_tensor(q_on_scores),
        scores_changed=scores_changed,
        q_off_boxes=int(len(q_off_scores)),
        q_on_boxes=int(len(q_on_scores)),
        q_off_labels=sorted(int(x) for x in q_off_labels.unique().cpu()),
        q_on_labels=sorted(int(x) for x in q_on_labels.unique().cpu()),
        q_on_outputs_finite=True,
        seconds=time.time() - started,
        limitation='One cached frame checks deployment wiring/equality only; no AP.')
    (args.out / 'checks.json').write_text(
        json.dumps(result, indent=2, sort_keys=True) + '\n')
    (args.out / 'FINISHED.json').write_text(
        json.dumps(dict(exit_ok=True, seconds=time.time() - started)) + '\n')
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
