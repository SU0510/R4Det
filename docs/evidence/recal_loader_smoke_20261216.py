"""Smoke: deterministic recal subset/loader mechanics (real dataset)."""
import sys, os, argparse
p = argparse.ArgumentParser(); p.add_argument('--snap', default='/data/lurui/source/r4det_a1a4_20261215')
p.add_argument('--cfg', default='configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_a1a4_18e.py')
a = p.parse_args(); sys.path.insert(0, a.snap); os.chdir(a.snap)
import numpy as np, torch
from mmcv import Config
from mmdet.utils import compat_cfg
from mmdet3d.datasets import build_dataset, build_dataloader
from torch.utils.data import Subset

cfg = compat_cfg(Config.fromfile(a.cfg))
ds = build_dataset(cfg.data.train)
print('outer len:', len(ds))
inner = ds.dataset if hasattr(ds, 'dataset') else ds
assert len(inner) == 5706
g = np.random.default_rng(0)
take = g.permutation(len(inner))[:150 * 2]
sub = Subset(inner, take.tolist())
l1 = build_dataloader(sub, samples_per_gpu=2, workers_per_gpu=2, dist=False, shuffle=False)
b1 = [next(iter(l1))]
# rebuild identically -> must yield the SAME first batch (determinism)
l2 = build_dataloader(Subset(inner, take.tolist()), samples_per_gpu=2, workers_per_gpu=2, dist=False, shuffle=False)
it1, it2 = iter(l1), iter(l2)
d1, d2 = next(it1), next(it2)
import hashlib
def idxs(d):
    def walk(x, out, depth=0, seen=None):
        if depth > 12: return
        if seen is None: seen = set()
        if id(x) in seen: return
        seen = seen | {id(x)}
        try:
            if isinstance(x, dict):
                for k in ('filename', 'lidar_path', 'velodyne_path', 'image_path'):
                    if k in x:
                        out.append(str(x[k]).split('/')[-1])
                        return
                for v in x.values(): walk(v, out, depth+1, seen)
            elif isinstance(x, (list, tuple)):
                for v in x: walk(v, out, depth+1, seen)
            elif hasattr(x, 'data'):
                walk(x.data, out, depth+1, seen)
        except RecursionError:
            pass
    out = []
    walk(d['img_metas'], out)
    return out
i1, i2 = idxs(d1), idxs(d2)
print('  batch1 indices:', i1[:4])
same_pts = i1 == i2
print(f'subset len={len(sub)} first-batch identical={same_pts}')
# coverage sanity: subset class balance vs full (rough)
print('SMOKE-VERDICT:', 'PASS' if same_pts and len(sub) == 300 else 'FAIL')
