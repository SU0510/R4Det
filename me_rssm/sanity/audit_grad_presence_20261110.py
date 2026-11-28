"""50-iter grad-presence audit: is img_roi_head freezable?

Question (user 2026-11-10): the DDP smoke proved find_unused_parameters
must stay True because img_roi_head.bbox_head.shared_fcs got no grad on
iter 1. If those params NEVER receive grads in this training regime,
freezing them (requires_grad=False) is a zero-semantics change and
unlocks find_unused_parameters=False (saves the ~0.3-0.7 s/iter graph
traversal tax). If they receive grads on SOME iters, freezing would be
a silent semantics change and is forbidden.

Method: run the real train pipeline (CBM config, bs2) for 50 iters on
one GPU; after each backward, record per-parameter grad state
(none / zero / nonzero). Summary classifies every parameter into
always / sometimes / never, grouped by top-level module.

Run:  python me_rssm/sanity/audit_grad_presence_20261110.py <iters>
"""
import json
import os
import sys
from pathlib import Path

import torch

SNAPSHOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(SNAPSHOT))

import mmcv  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmdet3d.datasets import build_dataloader, build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402

ITERS = int(sys.argv[1]) if len(sys.argv) > 1 else 50
os.chdir(SNAPSHOT)  # the config chain's contract block uses os.getcwd()

cfg = Config.fromfile(str(SNAPSHOT / 'configs' / 'r4det' /
                          'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_'
                          'laca_sgcb_cbm.py'))
cfg.data.workers_per_gpu = 2
cfg.data.samples_per_gpu = 2
cfg.model.update(meta_info={'figures_path': '/tmp/cbm_audit_figures',
                            'project_name': 'grad_audit'})

dataset = build_dataset(cfg.data.train)
loader = build_dataloader(dataset, samples_per_gpu=2,
                          workers_per_gpu=2, dist=False, shuffle=True)
model = build_model(
    cfg.model, train_cfg=cfg.get('train_cfg'),
    test_cfg=cfg.get('test_cfg'))
model.init_weights()
model = MMDataParallel(model.cuda(0), device_ids=[0])
model.train()

named = list(model.named_parameters())
states = {n: {'none': 0, 'zero': 0, 'nonzero': 0} for n, _ in named}

data_iter = iter(loader)
for it in range(ITERS):
    data_batch = next(data_iter)
    out = model.train_step(data_batch, None)
    loss = out['loss']
    loss.backward()
    for n, p in named:
        if p.grad is None:
            states[n]['none'] += 1
        elif p.grad.abs().sum().item() == 0.0:
            states[n]['zero'] += 1
        else:
            states[n]['nonzero'] += 1
    model.zero_grad()
    if (it + 1) % 10 == 0:
        print(f'iter {it + 1}/{ITERS} loss={loss.item():.4f}', flush=True)

groups = {}
for n, s in states.items():
    total = s['none'] + s['zero'] + s['nonzero']
    if s['nonzero'] == total:
        cls = 'always'
    elif s['nonzero'] == 0 and s['zero'] == 0:
        cls = 'never'
    else:
        cls = 'sometimes'
    top = n.split('.')[0] if not n.startswith('img_') else \
        '.'.join(n.split('.')[:2])
    g = groups.setdefault(cls + '|' + top, [])
    g.append(n)

print('\n===== SUMMARY (iters=%d) =====' % ITERS)
for cls in ('never', 'sometimes', 'always'):
    print('\n--- %s ---' % cls)
    for key in sorted(groups):
        if key.startswith(cls):
            names = groups[key]
            print(f'  {key.split("|", 1)[1]}: {len(names)}')
            for n in names[:12]:
                print(f'    {n} {states[n]}')
            if len(names) > 12:
                print(f'    ... +{len(names) - 12} more')

out_path = SNAPSHOT / 'docs' / 'evidence' / \
    'grad_presence_audit_20261110.json'
out_path.parent.mkdir(parents=True, exist_ok=True)
json.dump({'iters': ITERS, 'states': states}, open(out_path, 'w'))
print('\nsaved', out_path)
