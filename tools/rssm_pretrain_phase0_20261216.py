#!/usr/bin/env python
"""Phase 0 CPU feasibility checks for the RSSM dense-pretrain arm
(docs/rssm_pretrain_arm_spec.md section 3).

Runs on CPU only (CUDA_VISIBLE_DEVICES must be empty / GPU hidden):
  1. Read checkpoints/pretrained_tj4d.pth meta config -> confirm the official
     layer-2 supervision regime (boxes off / dense aux on / freeze_images).
  2. Load the Stage A config via Config.fromfile and assert the five flags.
  3. Diff the merged model dict vs trunk n3pkg -> must differ ONLY in
     use_box3d_supervision (plus runner/evaluation outside model).
  4. Checkpoint loading account: temporal_fusion.* keys in the ckpt belong to
     the official fusion (unexpected for MotionAlignedRSSMFusion); no rssm
     keys exist (fresh) -- must match the known trunk warm-start account.

Output: docs/evidence/rssm_pretrain_phase0_20261216/phase0_report.json
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

CKPT = 'checkpoints/pretrained_tj4d.pth'
TRUNK_CFG = ('configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_'
             'bptt0_laca_sgcb_decodedkp_fw_n3pkg.py')
STAGE_A_CFG = 'configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_dense_2e.py'
OUT_DIR = 'docs/evidence/rssm_pretrain_phase0_20261216'

FLAGS = ['use_box3d_supervision', 'use_depth_supervision',
         'use_props_supervision', 'use_msk2d_supervision', 'freeze_images']


def flatten(d, prefix=''):
    out = {}
    for k, v in d.items():
        key = f'{prefix}.{k}' if prefix else k
        if isinstance(v, dict):
            out.update(flatten(v, key))
        else:
            out[key] = v
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out-dir', default=OUT_DIR)
    args = parser.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    report = {'ckpt': CKPT, 'checks': {}}

    # --- 1. meta config of the official layer-2 pretrain -----------------
    import torch
    if not torch.cuda.is_available():
        # CPU-only run: unpickling meta['config'] imports mmdet3d, whose ops
        # assert cuda availability at import time. No CUDA op is actually
        # executed for reading the meta blob, so stub the check out.
        torch.cuda.is_available = lambda: True
    ckpt = torch.load(CKPT, map_location='cpu')
    meta_cfg_text = None
    meta = ckpt.get('meta', {})
    if isinstance(meta, dict):
        meta_cfg_text = meta.get('config')
    if meta_cfg_text is None:
        # some checkpoints store the config as a plain text blob
        meta_cfg_text = ckpt.get('config')
    assert meta_cfg_text is not None, (
        f"no meta config found; meta keys = {list(meta.keys()) if isinstance(meta, dict) else type(meta)}")
    if not isinstance(meta_cfg_text, str):
        # Config dict form: flatten and read flags directly
        flat = flatten(dict(meta_cfg_text))
        flags = {f: flat.get(f) for f in FLAGS}
        flags = {k: v for k, v in flags.items() if v is not None}
    else:
        flags = {}
        for f in FLAGS:
            m = re.search(rf'^{f}\s*=\s*(True|False)', meta_cfg_text, re.M)
            if m:
                flags[f] = m.group(1) == 'True'
    report['official_layer2_flags'] = flags
    regime_ok = (flags.get('use_box3d_supervision') is False
                 and flags.get('use_props_supervision') is True
                 and flags.get('use_msk2d_supervision') is True
                 and flags.get('use_depth_supervision') is True
                 and flags.get('freeze_images') is True)
    report['checks']['official_regime_matches_design'] = regime_ok

    # --- 2/3. Stage A config asserts + merged-model diff vs trunk ---------
    from mmcv import Config
    cfg_a = Config.fromfile(STAGE_A_CFG)
    m = cfg_a.model
    assert m['use_box3d_supervision'] is False, m['use_box3d_supervision']
    assert m['use_props_supervision'] is True
    assert m['use_msk2d_supervision'] is True
    assert m['use_depth_supervision'] is True
    assert m['freeze_images'] is True
    assert m['temporal_fusion']['type'] == 'MotionAlignedRSSMFusion', \
        m['temporal_fusion']['type']
    report['checks']['stageA_five_asserts'] = True

    cfg_t = Config.fromfile(TRUNK_CFG)
    flat_a = flatten(dict(cfg_a.model))
    flat_t = flatten(dict(cfg_t.model))
    diff = {}
    for k in sorted(set(flat_a) | set(flat_t)):
        va, vt = flat_a.get(k, '<absent>'), flat_t.get(k, '<absent>')
        if va != vt:
            diff[k] = {'stageA': va, 'trunk': vt}
    report['model_dict_diff_vs_trunk'] = diff
    inside_model_only_box = (set(diff.keys()) == {'use_box3d_supervision'})
    report['checks']['model_diff_only_box_flag'] = inside_model_only_box

    non_model_diff = {}
    for section in ('runner', 'evaluation', 'load_from', 'resume_from',
                    'checkpoint_config', 'lr_config', 'optimizer'):
        va = getattr(cfg_a, section, None)
        vt = getattr(cfg_t, section, None)
        if va != vt:
            non_model_diff[section] = {'stageA': str(va), 'trunk': str(vt)}
    report['non_model_diff_vs_trunk'] = non_model_diff

    # --- 4. ckpt loading account -----------------------------------------
    sd = ckpt.get('state_dict', ckpt)
    keys = list(sd.keys())
    tf_keys = [k for k in keys if k.startswith('temporal_fusion.')]
    rssm_keys = [k for k in keys if 'rssm' in k.lower()]
    report['ckpt_account'] = {
        'total_keys': len(keys),
        'temporal_fusion_keys': len(tf_keys),
        'temporal_fusion_sample': tf_keys[:8],
        'rssm_named_keys': len(rssm_keys),
        'sgcb_named_keys': len([k for k in keys if 'sgcb' in k.lower()]),
    }
    # Official GRU-era fusion weights must be present (they become the
    # "unexpected" block) and no project-RSSM weights may exist (fresh).
    account_ok = (len(tf_keys) > 0 and len(rssm_keys) == 0)
    report['checks']['ckpt_account_matches_trunk_warmstart'] = account_ok

    ok = all(report['checks'].values())
    report['ALL_PASS'] = ok

    out_path = os.path.join(args.out_dir, 'phase0_report.json')
    with open(out_path, 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print(f'ALL_PASS={ok}')
    print(f'official_layer2_flags = {flags}')
    print(f'model diff keys = {sorted(diff.keys())}')
    print(f'ckpt: total={len(keys)} temporal_fusion={len(tf_keys)} '
          f'rssm={len(rssm_keys)}')
    print(f'written: {out_path}')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
