#!/usr/bin/env python3
"""n3v4 (BN-closure fix arm) pre-launch acceptance, v2 prereg口径
(docs/n3v4_bnclosure_prereg_20261206.md section 9 + section 4 items 2/3/5).

  item 2  CPU build parity: the FIXED code (main repo) and the n3v3
          snapshot (unfixed code) build bit-identical state_dicts from the
          SAME n3v3 config and the same seed -- the fix is code-only, so
          the expected diff is exactly zero (no new/missing keys, no
          tensor mismatch).  The two builds run in separate subprocesses
          (one code root each), each dumping per-key sha256 hashes.
  item 3  ep8 checkpoint load (v2口径: the arm resumes from n3v3
          epoch_8.pth): loading it into the fixed model leaves
          missing=unexpected=shape_mismatch=0.
  item 5  protocol audit (v2口径: 对照 = n3v3 配置): the arm RUNS THE
          n3v3 CONFIG VERBATIM -- the resolved-config diff vs the n3v3
          snapshot's copy of the same file must be exactly zero; the only
          variable is the code (rssm_fusion.py BN closure).

Usage:
  python tools/verify_n3v4_parity_20261206.py --out <json>
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys

WS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N3V3_SNAP = '/data/lurui/source/r4det_n3v3_20261204'
N3V3_CFG_NAME = ('configs/r4det/TJ4D-R4Det_official_parity_N3_18e_'
                 'rssm_bptt0_gpu6base_det_future_write_n3v3.py')
EP8_CKPT = '/data/lurui/work_dirs/n3v3_fix_18e_seed0_20261204/epoch_8.pth'

BUILD_SNIPPET = r'''
import hashlib, json, os, sys
root = sys.argv[1]
cfg_path = sys.argv[2]
sys.path.insert(0, root)
os.environ['PYTHONPATH'] = root + os.pathsep + os.environ.get('PYTHONPATH', '')
import training_old_version
training_old_version.use_old_version()
import numpy as np
import torch
torch.set_num_threads(4)
from mmcv import Config
from mmcv.utils import import_modules_from_strings
from mmdet3d.models import build_model

torch.manual_seed(0)
np.random.seed(0)
cfg = Config.fromfile(cfg_path)
import_modules_from_strings(**cfg.custom_imports)
cfg.model.pretrained = None
cfg.model['meta_info'] = {'figures_path': '/tmp/r4det_n3v4_parity_fig',
                          'project_name': 'TJ4D'}
model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
import mmdet3d.models.fusion_layers.rssm_fusion as rf
sd = model.state_dict()
out = dict(
    module_file=rf.__file__,
    has_state_neutral_wrapper='_forward_future_write_impl'
    in vars(rf.MotionAlignedRSSMFusion),
    state_dict={k: hashlib.sha256(v.detach().numpy().tobytes()
                                  + str(v.dtype).encode()
                                  + str(tuple(v.shape)).encode())
                .hexdigest() for k, v in sd.items()},
)
print('@@JSON@@' + json.dumps(out))
'''


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    return p.parse_args()


def build_hashes(root, cfg_path):
    env = dict(os.environ)
    env['OMP_NUM_THREADS'] = '4'
    # NOTE: CUDA must stay visible (GPU6 per discipline) -- the mmdet3d
    # import chain asserts without it; builds are forward-only, ~seconds
    # of GPU compute each.
    proc = subprocess.run(
        [sys.executable, '-c', BUILD_SNIPPET, root, cfg_path],
        capture_output=True, text=True, env=env, timeout=1200)
    for line in proc.stdout.splitlines():
        if line.startswith('@@JSON@@'):
            return json.loads(line[len('@@JSON@@'):])
    raise RuntimeError(f'build subprocess failed for {root}:\n'
                       f'{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}')


def main():
    args = parse_args()
    ws_cfg = os.path.join(WS, N3V3_CFG_NAME)
    snap_cfg = os.path.join(N3V3_SNAP, N3V3_CFG_NAME)

    # ---- item 5: protocol audit (config identity) -----------------------
    with open(ws_cfg, 'rb') as fh:
        ws_cfg_bytes = fh.read()
    with open(snap_cfg, 'rb') as fh:
        snap_cfg_bytes = fh.read()
    cfg_file_identical = ws_cfg_bytes == snap_cfg_bytes

    # ---- item 2: CPU build parity (fixed code vs n3v3 snapshot code) ----
    fixed = build_hashes(WS, ws_cfg)
    snap = build_hashes(N3V3_SNAP, snap_cfg)
    fk, sk = set(fixed['state_dict']), set(snap['state_dict'])
    shared = fk & sk
    fixed_only = sorted(fk - sk)
    snap_only = sorted(sk - fk)
    mismatched = sorted(k for k in shared
                        if fixed['state_dict'][k] != snap['state_dict'][k])
    parity_ok = (not fixed_only and not snap_only and not mismatched)

    # ---- item 3: ep8 ckpt load into the FIXED model ----------------------
    import training_old_version  # noqa: E402
    training_old_version.use_old_version()
    import numpy as np  # noqa: E402
    import torch  # noqa: E402
    from mmcv import Config  # noqa: E402
    from mmcv.utils import import_modules_from_strings  # noqa: E402
    from mmdet3d.models import build_model  # noqa: E402
    torch.manual_seed(0)
    np.random.seed(0)
    cfg = Config.fromfile(ws_cfg)
    import_modules_from_strings(**cfg.custom_imports)
    cfg.model.pretrained = None
    cfg.model['meta_info'] = {'figures_path': '/tmp/r4det_n3v4_parity_fig',
                              'project_name': 'TJ4D'}
    model = build_model(cfg.model, test_cfg=cfg.get('test_cfg'))
    ckpt = torch.load(EP8_CKPT, map_location='cpu')
    ckpt_sd = ckpt.get('state_dict', ckpt)
    model_keys = set(model.state_dict().keys())
    ckpt_keys = set(ckpt_sd.keys())
    missing = sorted(model_keys - ckpt_keys)
    unexpected = sorted(ckpt_keys - model_keys)
    shape_mismatch = [
        k for k in sorted(ckpt_keys & model_keys)
        if tuple(ckpt_sd[k].shape) != tuple(model.state_dict()[k].shape)]
    meta_epoch = ckpt.get('meta', {}).get('epoch', None)
    ckpt_ok = (not missing and not unexpected and not shape_mismatch)

    evidence = dict(
        schema='n3v4_parity_ckpt_protocol_v1',
        prereg='docs/n3v4_bnclosure_prereg_20261206.md section 9 (v2)',
        fixed_module_file=fixed['module_file'],
        snap_module_file=snap['module_file'],
        fixed_code_has_state_neutral_wrapper=(
            fixed['has_state_neutral_wrapper']),
        snap_code_has_state_neutral_wrapper=(
            snap['has_state_neutral_wrapper']),
        protocol_audit=dict(
            ws_cfg=ws_cfg, snap_cfg=snap_cfg,
            config_file_byte_identical=cfg_file_identical,
            note='n3v4 runs the n3v3 config verbatim; the ONLY variable '
                 'is the rssm_fusion.py BN-closure code',
            ok=cfg_file_identical),
        parity=dict(
            shared=len(shared), fixed_only=fixed_only,
            snap_only=snap_only, mismatched=mismatched, ok=parity_ok),
        ckpt_ep8=dict(
            ckpt=EP8_CKPT, meta_epoch=meta_epoch,
            missing=missing, unexpected=unexpected,
            shape_mismatch=shape_mismatch, ok=ckpt_ok),
        overall_ok=bool(parity_ok and ckpt_ok and cfg_file_identical),
    )
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(evidence, fh, indent=2)
    print(json.dumps({k: (v if not isinstance(v, dict) else
                          {kk: vv for kk, vv in v.items()
                           if kk != 'state_dict'})
                      for k, v in evidence.items()}, indent=2))


if __name__ == '__main__':
    main()
