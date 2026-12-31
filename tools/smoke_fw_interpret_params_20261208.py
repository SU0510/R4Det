#!/usr/bin/env python3
"""CPU-side parameter/path smoke for the fw_interpret GPU7 pipeline (§288.x).

Zero GPU, zero model build: verifies every path, config, snapshot marker and
checkpoint the pipeline tools/fw_interpret_gpu7_20261208.sh will touch for
the n3v4 amplitude readout (probe_bev_state_readout_20261206.py) and the
h2 AUC probe (probe_h2_auc_20261208.py), so a malformed invocation fails
here instead of after the GPU7 trigger.

Checks:
  1. n3v4 snapshot: exists, no .git (snapshot discipline), BN-closure code
     in place (``_forward_future_write_impl`` in rssm_fusion.py);
  2. n3v4 snapshot configs load via mmcv Config.fromfile: the n3v3-named
     treatment config AND the det control config;
  3. det control snapshot facts: det work_dir ckpt inventory (currently
     epoch_18.pth only -- recorded as a pairing constraint);
  4. probe tool parity: workspace probe_bev_state_readout_20261206.py vs the
     copy inside the n3v4 snapshot (sha256; mismatch = must sync before the
     GPU run);
  5. h2 side: snapshot exists, h2 config loads, current h2 ckpt inventory;
  6. bev probe CLI accepts the exact planned argument set (argparse dry run).

Usage:
  OMP_NUM_THREADS=4 python tools/smoke_fw_interpret_params_20261208.py \
    --out docs/evidence/fw_interpret_20261208/param_smoke.json
"""
import argparse
import hashlib
import json
import os
import sys
import time

WS_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N3V4_SNAPSHOT = '/data/lurui/source/r4det_n3v4_20261206'
N3V4_FW_CFG = ('TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_'
               'gpu6base_det_future_write_n3v3.py')
N3V4_DET_CFG = 'TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det.py'
N3V4_WD = '/data/lurui/work_dirs/n3v4_bnclosure_18e_seed0_20261206'
DET_WD = ('/data/lurui/work_dirs/'
          'official_parity_N3_18e_rssm_bptt0_gpu6base_det_seed0_20261128')
H2_SNAPSHOT = '/data/lurui/source/r4det_h2_20261206'
H2_CFG = ('TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_'
          'laca_sgcb_future_write_h2.py')
H2_WD = '/data/lurui/work_dirs/horizon_h2_18e_seed0_20261206'
BEV_PROBE_WS = os.path.join(WS_ROOT, 'tools',
                            'probe_bev_state_readout_20261206.py')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def ckpt_inventory(work_dir):
    eps = []
    if os.path.isdir(work_dir):
        for name in os.listdir(work_dir):
            if name.startswith('epoch_') and name.endswith('.pth'):
                try:
                    eps.append(int(name[len('epoch_'):-len('.pth')]))
                except ValueError:
                    pass
    return sorted(eps)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    checks = {}
    notes = []

    # 1. n3v4 snapshot ------------------------------------------------------
    checks['n3v4_snapshot_exists'] = os.path.isdir(N3V4_SNAPSHOT)
    checks['n3v4_snapshot_no_git'] = checks['n3v4_snapshot_exists'] and \
        not os.path.exists(os.path.join(N3V4_SNAPSHOT, '.git'))
    fusion = os.path.join(N3V4_SNAPSHOT,
                          'mmdet3d/models/fusion_layers/rssm_fusion.py')
    checks['n3v4_bnclosure_code_in_place'] = os.path.exists(fusion) and \
        '_forward_future_write_impl' in open(fusion).read()

    # 2. n3v4 configs load (Config.fromfile only -- no model build) ---------
    sys.path.insert(0, N3V4_SNAPSHOT)
    os.environ['PYTHONPATH'] = N3V4_SNAPSHOT + os.pathsep + \
        os.environ.get('PYTHONPATH', '')
    try:
        from mmcv import Config  # noqa: E402
        fw_cfg_path = os.path.join(N3V4_SNAPSHOT, 'configs/r4det',
                                   N3V4_FW_CFG)
        det_cfg_path = os.path.join(N3V4_SNAPSHOT, 'configs/r4det',
                                    N3V4_DET_CFG)
        cfg_fw = Config.fromfile(fw_cfg_path)
        cfg_det = Config.fromfile(det_cfg_path)
        checks['n3v4_configs_load'] = True
        notes.append('n3v4 treatment cfg + det cfg both load via '
                     'Config.fromfile')
    except Exception as exc:  # noqa: BLE001
        checks['n3v4_configs_load'] = False
        notes.append(f'config load failed: {exc}')

    # 3. det control ckpt inventory -----------------------------------------
    det_eps = ckpt_inventory(DET_WD)
    checks['det_ep18_ckpt_exists'] = 18 in det_eps
    notes.append(f'det ckpt epochs on disk: {det_eps} (pairing constraint: '
                 'det对照 only where the same-epoch det ckpt exists)')

    # 4. probe tool parity ----------------------------------------------------
    probe_snap = os.path.join(N3V4_SNAPSHOT, 'tools',
                              'probe_bev_state_readout_20261206.py')
    checks['bev_probe_in_n3v4_snapshot'] = os.path.exists(probe_snap)
    if checks['bev_probe_in_n3v4_snapshot']:
        h_ws, h_snap = sha256(BEV_PROBE_WS), sha256(probe_snap)
        checks['bev_probe_hash_parity'] = h_ws == h_snap
        if not checks['bev_probe_hash_parity']:
            notes.append('workspace vs snapshot probe hash mismatch -- sync '
                         'the workspace copy into the snapshot before the '
                         'GPU run')

    # 5. h2 side --------------------------------------------------------------
    checks['h2_snapshot_exists'] = os.path.isdir(H2_SNAPSHOT)
    checks['h2_snapshot_no_git'] = checks['h2_snapshot_exists'] and \
        not os.path.exists(os.path.join(H2_SNAPSHOT, '.git'))
    try:
        # Text-level check only: loading BOTH snapshots' configs in ONE
        # process double-registers the same custom mmcv hooks
        # ('KLScaleSchedulerHook is already registered') -- an artifact of
        # this combined smoke, not of the real runs (each probe process
        # pins ONE snapshot; the h2 probe's own CPU smoke validates the
        # real Config.fromfile load in its own process).
        cfg_text = open(os.path.join(
            H2_SNAPSHOT, 'configs/r4det', H2_CFG)).read()
        checks['h2_config_edge_layout_same_target'] = \
            "edge_layout='same_target'" in cfg_text or \
            'edge_layout="same_target"' in cfg_text
    except Exception as exc:  # noqa: BLE001
        checks['h2_config_edge_layout_same_target'] = False
        notes.append(f'h2 config text check failed: {exc}')
    h2_eps = ckpt_inventory(H2_WD)
    notes.append(f'h2 ckpt epochs on disk at smoke time: {h2_eps}')

    # 6. bev probe argparse dry run (planned argument set) -------------------
    import importlib.util
    spec = importlib.util.spec_from_file_location('bev_probe', BEV_PROBE_WS)
    mod = importlib.util.module_from_spec(spec)
    argv_backup = sys.argv
    try:
        sys.argv = ['probe_bev_state_readout_20261206.py',
                    '--snapshot-root', N3V4_SNAPSHOT,
                    '--config', fw_cfg_path,
                    '--checkpoint', os.path.join(N3V4_WD, 'epoch_12.pth'),
                    '--out', '/tmp/fw_interpret_param_smoke_dryrun.json',
                    '--frames', '300']
        spec.loader.exec_module(mod)  # defines parse_args; main() guarded
        parsed = mod.parse_args()
        checks['bev_probe_argparse_accepts_planned_args'] = (
            parsed.frames == 300 and
            parsed.snapshot_root == N3V4_SNAPSHOT)
    except SystemExit as exc:  # argparse rejection
        checks['bev_probe_argparse_accepts_planned_args'] = False
        notes.append(f'bev probe argparse rejected planned argv: {exc}')
    finally:
        sys.argv = argv_backup

    report = dict(
        schema='fw_interpret_param_smoke_v1',
        generated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),
        n3v4_snapshot=N3V4_SNAPSHOT, h2_snapshot=H2_SNAPSHOT,
        det_workdir=DET_WD, n3v4_workdir=N3V4_WD,
        det_ckpts=det_eps, h2_ckpts=h2_eps,
        checks=checks, notes=notes,
    )
    ok = all(checks.values())
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, 'w') as fh:
        json.dump(report, fh, indent=2, sort_keys=True)
    print(json.dumps(checks, indent=2, sort_keys=True))
    for n in notes:
        print('[note]', n)
    print('PARAM_SMOKE_OK' if ok else 'PARAM_SMOKE_FAIL')
    sys.exit(0 if ok else 2)


if __name__ == '__main__':
    main()
