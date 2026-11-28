"""One-batch train smoke for the existence head (GPU, no checkpointing)."""
import os, sys, time
os.environ.setdefault('PYTHONPATH', '/data/lurui/source/r4det_laca_sgcb_20261105')
import torch
from mmcv import Config
from mmcv.parallel import MMDataParallel
from mmcv.runner import load_checkpoint
from mmdet.utils import compat_cfg, setup_multi_processes
from mmdet3d.models import build_model
from mmdet3d.datasets import build_dataloader, build_dataset

CONFIG = 'configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_existence.py'
CKPT = '/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth'

cfg = Config.fromfile(CONFIG)
cfg = compat_cfg(cfg)
setup_multi_processes(cfg)
cfg.model.pretrained = None
os.makedirs('/tmp/existence_smoke/figures_path', exist_ok=True)
cfg.model.update(meta_info=dict(figures_path='/tmp/existence_smoke/figures_path', project_name='TJ4D_existence_smoke'))
cfg.gpu_ids = [0]
cfg.data.train.test_mode = False
dataset = build_dataset(cfg.data.train)
loader = build_dataloader(dataset, samples_per_gpu=2, workers_per_gpu=0,
                          dist=False, shuffle=False)
print('dataset', len(dataset), flush=True)
data = next(iter(loader))
model = build_model(cfg.model, train_cfg=cfg.get('train_cfg'),
                    test_cfg=cfg.get('test_cfg'))
print('load', flush=True)
load_checkpoint(model, CKPT, map_location='cpu', strict=False)
model = MMDataParallel(model, device_ids=[0])
model.train()
print('forward', flush=True)
losses = model(return_loss=True, **data)
head0 = model.module.pts_bbox_head
ctx = head0.sgcb_ctx
print('ctx keys', sorted(ctx.keys()), flush=True)
print('h_cur', None if ctx.get('h_cur') is None else (tuple(ctx['h_cur'].shape), ctx['h_cur'].requires_grad, ctx['h_cur'].grad_fn is not None), flush=True)
print('detach_cls', head0.existence.detach_cls, 'use_current_hz', head0.existence.use_current_hz, flush=True)
print('loss keys', sorted(losses.keys()), flush=True)
total = 0.0
for k, v in losses.items():
    if isinstance(v, (list, tuple)):
        v = sum(v)
    if torch.is_tensor(v) and v.requires_grad:
        total = total + v
        print(k, float(v.detach().cpu()), flush=True)
print('total', float(total.detach().cpu()), flush=True)
total.backward()
head = model.module.pts_bbox_head
print('existence last grad', float(head.existence.net[-1].weight.grad.abs().sum()) if head.existence.net[-1].weight.grad is not None else None, flush=True)
print('existence first grad', float(head.existence.net[0].weight.grad.abs().sum()) if head.existence.net[0].weight.grad is not None else None, flush=True)
print('SMOKE_OK', flush=True)
