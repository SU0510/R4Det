#!/usr/bin/env python3
"""fwv1-h2 pre-launch acceptance: CPU build parity + ckpt + protocol audit.

Acceptance items (docs/fw_h2_prereg_20261206.md section 4):
  item 2  full-model CPU build parity: the arm and the laca_sgcb base share
          every state_dict tensor bit-for-bit; the arm ONLY adds the
          future-write head parameters;
  item 3  checkpoint load: loading the SAME load_from as the base leaves
          missing keys = base-missing + write-head only, 0 shape mismatches;
  item 5  protocol audit, two layers:
            (a) resolved-config diff arm vs laca_sgcb BASE: the write
                package is the only variable;
            (b) resolved-config diff arm vs fwv1 (the comparison arm):
                only the h2 sub-keys of the write package differ.

Usage:
  python tools/verify_h2_parity_20261206.py --out <json>
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import training_old_version  # noqa: E402
training_old_version.use_old_version()

import numpy as np  # noqa: E402
import torch  # noqa: E402
from mmcv import Config  # noqa: E402
from mmcv.utils import import_modules_from_strings  # noqa: E402

from mmdet3d.models import build_model  # noqa: E402

BASE_CFG = ('configs/r4det/'
            'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py')
FWV1_CFG = ('configs/r4det/'
            'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_'
            'future_write.py')
ARM_CFG = ('configs/r4det/'
           'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_'
           'future_write_h2.py')


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=None, help='evidence json path')
    return p.parse_args()


def diff_dicts(a, b, prefix=''):
    """Recursive diff: returns list of (path, a_value, b_value)."""
    out = []
    keys = set(a.keys()) | set(b.keys())
    for key in sorted(keys):
        path = f'{prefix}.{key}' if prefix else key
        if key not in a:
            out.append((path, '<absent>', b[key]))
        elif key not in b:
            out.append((path, a[key], '<absent>'))
        elif isinstance(a[key], dict) and isinstance(b[key], dict):
            out.extend(diff_dicts(a[key], b[key], path))
        elif a[key] != b[key]:
            out.append((path, a[key], b[key]))
    return out


def main():
    args = parse_args()
    torch.manual_seed(0)
    np.random.seed(0)

    base_cfg = Config.fromfile(BASE_CFG)
    fwv1_cfg = Config.fromfile(FWV1_CFG)
    arm_cfg = Config.fromfile(ARM_CFG)
    import_modules_from_strings(**base_cfg.custom_imports)
    for cfg in (base_cfg, fwv1_cfg, arm_cfg):
        cfg.model.pretrained = None
        figures_path = os.path.join('/tmp', 'r4det_h2_parity_figures')
        os.makedirs(figures_path, exist_ok=True)
        cfg.model['meta_info'] = {'figures_path': figures_path,
                                  'project_name': 'TJ4D'}

    # ---- item 5a: protocol audit arm vs BASE -----------------------------
    resolved_base = base_cfg._cfg_dict
    resolved_arm = arm_cfg._cfg_dict
    cfg_diff_base = diff_dicts(resolved_base, resolved_arm)
    print(f'[audit] resolved-config diff arm vs base: '
          f'{len(cfg_diff_base)} entries')
    for path, bv, av in cfg_diff_base:
        print(f'  {path}: base={bv!r} arm={av!r}')
    audit_base_ok = all(
        path.startswith('model.temporal_fusion.future_write')
        for path, _, _ in cfg_diff_base) and len(cfg_diff_base) > 0
    assert audit_base_ok, (
        'protocol audit FAIL: variables outside the write package detected')
    print('[audit] PASS (vs base): only variable = '
          'model.temporal_fusion.future_write')

    # ---- item 5b: protocol audit arm vs fwv1 (comparison arm) ------------
    resolved_fwv1 = fwv1_cfg._cfg_dict
    cfg_diff_fwv1 = diff_dicts(resolved_fwv1, resolved_arm)
    print(f'[audit] resolved-config diff arm vs fwv1: '
          f'{len(cfg_diff_fwv1)} entries')
    for path, fv, av in cfg_diff_fwv1:
        print(f'  {path}: fwv1={fv!r} arm={av!r}')
    allowed_h2_keys = {
        'model.temporal_fusion.future_write.neg_filter',
        'model.temporal_fusion.future_write.boundary_margin',
        'model.temporal_fusion.future_write.edge_layout',
        'model.temporal_fusion.future_write.e1_weight',
        'model.temporal_fusion.future_write.e2_weight',
        'model.temporal_fusion.future_write.e2_neg_class_balance',
    }
    audit_fwv1_ok = (
        {path for path, _, _ in cfg_diff_fwv1} == allowed_h2_keys)
    assert audit_fwv1_ok, (
        'protocol audit FAIL vs fwv1: diff keys are not exactly the h2 '
        f'write sub-keys: {sorted({p for p, _, _ in cfg_diff_fwv1})}')
    print('[audit] PASS (vs fwv1): only the h2 write sub-keys differ')

    # deleted v2c keys must not exist in the arm's write package (the base
    # head's use_direction_classifier is a detection-baseline key, unrelated
    # to the removed v2c write-branch regression)
    fw_package = resolved_arm.model.temporal_fusion.future_write
    banned = ('disp_regression', 'disp_head', 'disp_weight',
              'direction_regression', 'residual_head', 'median_split')
    fw_dump = str(fw_package)
    for token in banned:
        assert token not in fw_dump, (
            f'protocol audit FAIL: banned v2c-era key {token!r} present in '
            'the write package')
    print('[audit] PASS: no v2c-era disp/direction keys in the write package')

    # ---- item 2: CPU build parity ----------------------------------------
    torch.manual_seed(0)
    np.random.seed(0)
    base_model = build_model(base_cfg.model, test_cfg=base_cfg.get('test_cfg'))
    torch.manual_seed(0)
    np.random.seed(0)
    arm_model = build_model(arm_cfg.model, test_cfg=arm_cfg.get('test_cfg'))
    base_sd = base_model.state_dict()
    arm_sd = arm_model.state_dict()
    base_keys = set(base_sd.keys())
    arm_keys = set(arm_sd.keys())
    shared = base_keys & arm_keys
    arm_only = sorted(arm_keys - base_keys)
    base_only = sorted(base_keys - arm_keys)
    mismatched = []
    for key in sorted(shared):
        if not torch.equal(base_sd[key], arm_sd[key]):
            mismatched.append(key)
    print(f'[parity] shared={len(shared)} arm_only={len(arm_only)} '
          f'base_only={len(base_only)} mismatched={len(mismatched)}')
    head_keys = [k for k in arm_only if 'future_write_head' in k]
    print(f'[parity] arm-only keys: {arm_only}')
    assert not base_only, f'parity FAIL: keys missing in arm: {base_only}'
    assert arm_only == head_keys and head_keys, (
        f'parity FAIL: arm-only keys must be exactly the write head, '
        f'got {arm_only}')
    assert not mismatched, f'parity FAIL: shared tensors differ: {mismatched}'
    print('[parity] PASS: shared state_dict bit-equal; only extra = write head')

    # ---- item 3: checkpoint load ----------------------------------------
    load_from = base_cfg.load_from
    print(f'[ckpt] load_from = {load_from}')
    ckpt = torch.load(load_from, map_location='cpu')
    ckpt_sd = ckpt.get('state_dict', ckpt)
    ckpt_keys = set(ckpt_sd.keys())
    base_keys = set(base_model.state_dict().keys())
    arm_keys = set(arm_model.state_dict().keys())
    base_missing = sorted(base_keys - ckpt_keys)
    base_unexpected = sorted(ckpt_keys - base_keys)
    arm_missing = sorted(arm_keys - ckpt_keys)
    arm_unexpected = sorted(ckpt_keys - arm_keys)
    shape_mismatch = [
        k for k in sorted(ckpt_keys & arm_keys)
        if tuple(ckpt_sd[k].shape) != tuple(arm_model.state_dict()[k].shape)]
    print(f'[ckpt] base missing={len(base_missing)} '
          f'unexpected={len(base_unexpected)}')
    print(f'[ckpt] arm missing={len(arm_missing)} '
          f'unexpected={len(arm_unexpected)}')
    print(f'[ckpt] arm-vs-base extra missing keys: '
          f'{sorted(set(arm_missing) - set(base_missing))}')
    extra_missing = sorted(set(arm_missing) - set(base_missing))
    head_missing = [k for k in extra_missing if 'future_write_head' in k]
    assert extra_missing == head_missing and head_missing, (
        f'ckpt FAIL: extra missing keys must be exactly the write head, '
        f'got {extra_missing}')
    assert arm_unexpected == base_unexpected, (
        f'ckpt FAIL: unexpected-key set differs from base '
        f'({len(arm_unexpected)} vs {len(base_unexpected)})')
    print(f'[ckpt] shape mismatches (shared keys): {shape_mismatch}')
    assert not shape_mismatch, f'ckpt FAIL: shape mismatch {shape_mismatch}'
    print('[ckpt] PASS: missing keys add only the write head; 0 shape '
          'mismatches')

    evidence = dict(
        base_config=BASE_CFG, fwv1_config=FWV1_CFG, arm_config=ARM_CFG,
        protocol_audit_vs_base=dict(
            entries=len(cfg_diff_base),
            paths=[p for p, _, _ in cfg_diff_base], ok=audit_base_ok),
        protocol_audit_vs_fwv1=dict(
            entries=len(cfg_diff_fwv1),
            paths=sorted({p for p, _, _ in cfg_diff_fwv1}),
            ok=audit_fwv1_ok),
        parity=dict(shared=len(shared), arm_only=arm_only,
                    base_only=base_only, mismatched=mismatched, ok=True),
        ckpt=dict(load_from=load_from,
                  base_missing=len(base_missing),
                  base_unexpected=len(base_unexpected),
                  arm_missing=len(arm_missing),
                  arm_unexpected=len(arm_unexpected),
                  extra_missing=extra_missing,
                  shape_mismatch=shape_mismatch, ok=True),
    )
    if args.out:
        os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
        with open(args.out, 'w') as f:
            json.dump(evidence, f, indent=2)
        print(f'[verify] evidence -> {args.out}')
    print('[verify] ALL CPU ACCEPTANCE ITEMS PASSED')


if __name__ == '__main__':
    main()
