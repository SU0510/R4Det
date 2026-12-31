"""Full-config CPU preflight for the OCGR v1 candidate.

This is intentionally separate from the small head test: it proves that the
real R4Det config merges the new head switch and that the existing pretrained
checkpoint contract is unchanged except for fresh ``pts_bbox_head.ocgr_*``
keys.
"""

import os
import sys
import tempfile

import torch
from mmcv import Config
from mmdet3d.models import build_model

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if _REPO not in sys.path:
    sys.path.insert(0, _REPO)

BASE = os.path.join(
    _REPO, 'configs/r4det/',
    'TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py')
OCGR = os.path.join(
    _REPO, 'configs/r4det/',
    'TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_ocgr.py')
CKPT = os.path.join(_REPO, 'checkpoints/pretrained_tj4d.pth')


def build(path):
    cfg = Config.fromfile(path)
    cfg.model.update(meta_info=dict(
        figures_path=tempfile.mkdtemp(prefix='ocgr_preflight_'),
        project_name='ocgr_preflight'))
    return cfg, build_model(cfg.model)


def classify(model, ckpt):
    state = model.state_dict()
    keys = set(state)
    ckpt_keys = set(ckpt)
    missing = sorted(keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - keys)
    mismatch = sorted(
        k for k in keys & ckpt_keys if state[k].shape != ckpt[k].shape)
    return missing, unexpected, mismatch


def main():
    base_cfg, base = build(BASE)
    ocgr_cfg, ocgr = build(OCGR)
    head = ocgr.pts_bbox_head
    assert head.ocgr_refine is True
    assert head.ocgr_dims == (2, 3, 4, 5, 6)
    assert head.ocgr_detach_condition and head.ocgr_detach_features
    print('[PASS] real OCGR config builds and switch values are correct')

    ckpt = torch.load(CKPT, map_location='cpu')
    if isinstance(ckpt, dict) and 'state_dict' in ckpt:
        ckpt = ckpt['state_dict']
    mb, ub, xb = classify(base, ckpt)
    mo, uo, xo = classify(ocgr, ckpt)
    extra = set(mo) - set(mb)
    assert extra
    assert all(k.startswith('pts_bbox_head.ocgr_conv.') for k in extra), extra
    assert set(mb) - set(mo) == set()
    assert ub == uo
    assert xb == xo
    print('[PASS] pretrained compatibility: only fresh OCGR keys are missing')
    print('[INFO] OCGR fresh keys=%d unexpected=%d mismatched=%d' %
          (len(extra), len(uo), len(xo)))


if __name__ == '__main__':
    main()
