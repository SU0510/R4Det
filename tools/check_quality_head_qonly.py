#!/usr/bin/env python3
"""Real cached-frame check for the Q-only head; no training or AP claim."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'tools'))


def parameter_digest(module, prefix=None, invert=False):
    digest = hashlib.sha256()
    for name, value in sorted(module.named_parameters()):
        selected = (name.startswith(prefix) if prefix else True)
        if invert:
            selected = not selected
        if not selected:
            continue
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--gpu', type=int, default=4)
    parser.add_argument(
        '--config', type=Path,
        default=ROOT / 'configs/r4det/TJ4D-R4Det_quality_head_qonly_2e_20261023.py')
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        raise RuntimeError('refuse to overwrite precheck output')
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
    config_path = args.config.resolve()
    cfg = Config.fromfile(str(config_path))
    head_cfg = copy.deepcopy(dict(cfg.model.pts_bbox_head))
    head_cfg.update(train_cfg=cfg.model.train_cfg.pts,
                    test_cfg=cfg.model.test_cfg.pts)
    head = build_head(head_cfg).to(device)

    # The N3 producer checkpoint contains the legacy 12-channel conv_iou.
    # Q intentionally replaces it with a fresh 48-channel per-class branch,
    # so only that subtree may differ after loading; every other head tensor
    # must be bit-identical to the declared producer checkpoint. A bare head
    # needs the model prefix stripped before loading; using load_checkpoint on
    # the full-model state dict would silently load none of its head weights.
    source_checkpoint = torch.load(cfg.load_from, map_location='cpu')
    source_state = source_checkpoint.get('state_dict', source_checkpoint)
    head_source_state = {
        key[len('pts_bbox_head.'):]: value
        for key, value in source_state.items()
        if key.startswith('pts_bbox_head.') and
        not key.startswith('pts_bbox_head.conv_iou.')}
    head.load_state_dict(head_source_state, strict=False)
    nonquality_common = []
    nonquality_missing = []
    nonquality_mismatch = []
    for name, value in head.named_parameters():
        if name.startswith('conv_iou.'):
            continue
        source_key = 'pts_bbox_head.' + name
        if source_key not in source_state:
            nonquality_missing.append(source_key)
            continue
        source_value = source_state[source_key]
        if tuple(value.shape) != tuple(source_value.shape):
            nonquality_mismatch.append(dict(
                key=source_key, loaded=list(value.shape),
                source=list(source_value.shape), reason='shape'))
            continue
        if not torch.equal(value.detach().cpu(), source_value.detach().cpu()):
            nonquality_mismatch.append(dict(
                key=source_key, reason='value'))
            continue
        nonquality_common.append(source_key)
    if nonquality_missing or nonquality_mismatch:
        raise RuntimeError(
            'non-quality head initialization is not exact: '
            f'missing={nonquality_missing}, mismatch={nonquality_mismatch}')

    source_quality_shapes = {
        key: list(source_state[key].shape)
        for key in ('pts_bbox_head.conv_iou.weight',
                    'pts_bbox_head.conv_iou.bias')
        if key in source_state}

    cache = Path(
        '/data/lurui/work_dirs/box_query_v1_screen_paired_20261018/screen_cache')
    manifest = json.loads((cache / 'manifest.json').read_text())
    item = manifest['files'][0]
    record = torch.load(cache / item['path'], map_location='cpu')
    features = [record['observation']['bev'].to(device).float()[None]]
    gt = [record['gt_boxes'].to(device)]
    labels = [record['gt_labels'].to(device)]
    metadata = [dict(box_type_3d=LiDARInstance3DBoxes)]

    for parameter in head.parameters():
        parameter.requires_grad_(False)
    for parameter in head.conv_iou.parameters():
        parameter.requires_grad_(True)
    nonquality_before = parameter_digest(head, 'conv_iou.', invert=True)
    quality_before = parameter_digest(head, 'conv_iou.')

    head.train()
    outputs = head(features)
    losses = head.loss(*outputs, gt, labels, metadata)
    quality_loss = sum(losses['loss_iou'])
    if not torch.isfinite(quality_loss):
        raise RuntimeError('nonfinite quality loss')
    quality_loss.backward()
    grad_norm = torch.nn.utils.clip_grad_norm_(head.conv_iou.parameters(), 10.)
    if not torch.isfinite(grad_norm) or float(grad_norm) <= 0:
        raise RuntimeError('quality gradient is not finite and nonzero')
    optimizer = torch.optim.AdamW(head.conv_iou.parameters(), lr=5e-4)
    optimizer.step()
    if parameter_digest(head, 'conv_iou.', invert=True) != nonquality_before:
        raise RuntimeError('nonquality parameters changed')
    if parameter_digest(head, 'conv_iou.') == quality_before:
        raise RuntimeError('quality parameters did not update')

    head.eval()
    outputs = head(features)
    head.iou_score_fusion = False
    off = head.get_bboxes(*outputs, metadata)[0]
    head.iou_score_fusion = True
    score_on = head.get_bboxes(*outputs, metadata)[0]
    for boxes, scores, label_ids in (off, score_on):
        if not torch.isfinite(boxes.tensor).all() or not torch.isfinite(scores).all():
            raise RuntimeError('nonfinite deployment output')

    result = dict(
        status='passed', gpu=args.gpu, config=str(config_path),
        source_checkpoint_epoch=int(source_checkpoint.get('meta', {}).get(
            'epoch', -1)),
        source_quality_shapes=source_quality_shapes,
        nonquality_head_tensors_exact=len(nonquality_common),
        nonquality_head_tensors=nonquality_common,
        nonquality_head_missing=nonquality_missing,
        nonquality_head_mismatch=nonquality_mismatch,
        config_sha256=hashlib.sha256(config_path.read_bytes()).hexdigest(),
        source_checkpoint=cfg.load_from,
        source_checkpoint_sha256=hashlib.sha256(
            Path(cfg.load_from).read_bytes()).hexdigest(),
        quality_channels=head.conv_iou.out_channels,
        num_anchors=head.num_anchors, num_classes=head.num_classes,
        record_index=record['index'], sample_id=record['sample_id'],
        gt_count=len(record['gt_boxes']),
        quality_loss=float(quality_loss.detach()), grad_norm=float(grad_norm),
        nonquality_parameters_unchanged=True,
        quality_parameters_updated=True,
        supervised_batches=int(head._iou3d_supervised_batches),
        q_off_boxes=int(len(off[0])), q_on_boxes=int(len(score_on[0])),
        q_off_scores_finite=True, q_on_scores_finite=True,
        q_off_scores_sha256=hashlib.sha256(
            off[1].detach().cpu().numpy().tobytes()).hexdigest(),
        q_on_scores_sha256=hashlib.sha256(
            score_on[1].detach().cpu().numpy().tobytes()).hexdigest(),
        seconds=time.time() - started,
        limitation='One cached frame checks wiring/gradients only; no AP.')
    (args.out / 'checks.json').write_text(
        json.dumps(result, indent=2, sort_keys=True) + '\n')
    (args.out / 'FINISHED.json').write_text(
        json.dumps(dict(exit_ok=True, seconds=time.time() - started)) + '\n')
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == '__main__':
    main()
