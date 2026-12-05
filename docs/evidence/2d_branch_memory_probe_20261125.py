import json
import logging
import os
import sys
import tempfile

import numpy as np
import torch

REPO = '/data/lurui/source/r4det_e271dbe_writeback_20261113'
os.chdir(REPO)
sys.path.insert(0, REPO)
logging.disable(logging.CRITICAL)

from mmcv import Config
from mmdet.core import bbox2roi
from mmdet.core.mask import BitmapMasks
from mmdet3d.models import build_model

CFG = Config.fromfile(
    'configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_writeback_concat.py')
CFG.model.update(meta_info=dict(
    figures_path=tempfile.mkdtemp(prefix='mem_count_fig_'),
    project_name='tj4d_mem_count'))
model = build_model(CFG.model)
rpn = model.img_rpn_head
roi = model.img_roi_head
torch.set_num_threads(8)
torch.manual_seed(0)

BATCH = 2
H, W = 480, 640
SHAPES = [(H // s, W // s) for s in (4, 8, 16, 32, 64)]
feats = tuple(torch.randn(BATCH, 256, h, w) for h, w in SHAPES)
img_metas = [
    dict(img_shape=(H, W, 3), pad_shape=(H, W, 3), ori_shape=(H, W, 3),
         scale_factor=np.array([1., 1., 1., 1.], dtype=np.float32))
    for _ in range(BATCH)
]
GT_NUM = 12
gt_bboxes = []
gt_labels = []
gt_masks = []
proposals = []
for i in range(BATCH):
    xy = torch.rand(GT_NUM, 2) * torch.tensor([W - 120., H - 120.]) + 60.
    wh = torch.rand(GT_NUM, 2) * torch.tensor([70., 50.]) + torch.tensor([20., 20.])
    boxes = torch.cat([xy, xy + wh], dim=1).clamp(0, max(W, H) - 1)
    gt_bboxes.append(boxes)
    gt_labels.append(torch.randint(0, 4, (GT_NUM,), dtype=torch.long))
    masks = np.zeros((GT_NUM, H, W), dtype=np.uint8)
    for j, box in enumerate(boxes.tolist()):
        x1, y1, x2, y2 = [int(v) for v in box]
        masks[j, y1:y2, x1:x2] = 1
    gt_masks.append(BitmapMasks(masks, H, W))
    nms_props = torch.empty(1000, 5)
    nms_props[:128, :4] = boxes[torch.arange(128) % GT_NUM]
    rest_xy = torch.rand(1000 - 128, 2) * torch.tensor([W - 1., H - 1.])
    rest_wh = torch.rand(1000 - 128, 2) * torch.tensor([100., 100.]) + 5.
    nms_props[128:, :4] = torch.cat([rest_xy, rest_xy + rest_wh], dim=1)
    nms_props[:, 4] = torch.rand(1000)
    proposals.append(nms_props)


def measure_stage(name, fn):
    storages = {}
    calls = 0

    def pack(tensor):
        nonlocal calls
        calls += 1
        storage = tensor.untyped_storage()
        storages[storage._cdata] = storage.nbytes()
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        out = fn()
    tensors = []
    total = 0
    for ptr, nbytes in storages.items():
        tensors.append((ptr, nbytes))
        total += nbytes
    print(json.dumps({
        'stage': name,
        'saved_tensor_calls': calls,
        'unique_storages': len(storages),
        'saved_bytes': total,
        'saved_MiB': total / 2**20,
        'top_storage_MiB': sorted((b / 2**20 for _, b in tensors), reverse=True)[:20],
    }), flush=True)
    return out, total


def sum_tensors(value):
    if isinstance(value, torch.Tensor):
        return value.sum()
    if isinstance(value, dict):
        return sum((sum_tensors(v) for v in value.values()), torch.zeros(()))
    if isinstance(value, (list, tuple)):
        return sum((sum_tensors(v) for v in value), value[0].new_zeros(()))
    return value


results = {}
for p in list(rpn.parameters()) + list(roi.parameters()):
    p.grad = None

(rpn_losses, _), results['rpn_saved_bytes'] = measure_stage(
    'rpn', lambda: (lambda outs: (rpn.loss(*outs, gt_bboxes, img_metas), None))(rpn(feats)))
rpn_loss = sum_tensors(rpn_losses)
rpn_loss.backward()
rpn_loss = float(rpn_loss.detach())
print('rpn_loss', rpn_loss, flush=True)

sampling_results = []
for i in range(BATCH):
    assign_result = roi.bbox_assigner.assign(
        proposals[i], gt_bboxes[i], None, gt_labels[i])
    sampling_result = roi.bbox_sampler.sample(
        assign_result, proposals[i], gt_bboxes[i], gt_labels[i],
        feats=[lvl_feat[i][None] for lvl_feat in feats])
    sampling_results.append(sampling_result)
print('sampled', [len(s.bboxes) for s in sampling_results],
      'positive', [len(s.pos_bboxes) for s in sampling_results], flush=True)

bbox_results, results['bbox_saved_bytes'] = measure_stage(
    'bbox', lambda: roi._bbox_forward_train(
        feats, sampling_results, gt_bboxes, gt_labels, img_metas))
bbox_loss = sum_tensors(bbox_results['loss_bbox'])
bbox_loss.backward()
bbox_loss = float(bbox_loss.detach())
print('bbox_loss', bbox_loss, flush=True)

mask_results, results['mask_saved_bytes'] = measure_stage(
    'mask', lambda: roi._mask_forward_train(
        feats, sampling_results, None, gt_masks, img_metas))
mask_loss = sum_tensors(mask_results['loss_mask'])
mask_loss.backward()
mask_loss = float(mask_loss.detach())
print('mask_loss', mask_loss, flush=True)

branch_params = [p for p in list(rpn.parameters()) + list(roi.parameters())]
param_count = sum(p.numel() for p in branch_params)
grad_count = sum(p.numel() for p in branch_params if p.grad is not None)
results.update(
    branch_param_count=param_count,
    branch_trainable_param_count=sum(p.numel() for p in branch_params if p.requires_grad),
    branch_grad_param_count=grad_count,
    weight_bytes=param_count * 4,
    grad_bytes=grad_count * 4,
    adamw_state_bytes=grad_count * 8,
    static_bytes=param_count * 4 + grad_count * 12,
)
results['saved_activation_bytes'] = sum(
    results[k] for k in ('rpn_saved_bytes', 'bbox_saved_bytes', 'mask_saved_bytes'))
results['saved_activation_MiB'] = results['saved_activation_bytes'] / 2**20
results['static_MiB'] = results['static_bytes'] / 2**20
results['total_estimate_MiB'] = results['saved_activation_MiB'] + results['static_MiB']
print('RESULT ' + json.dumps(results, indent=2), flush=True)
