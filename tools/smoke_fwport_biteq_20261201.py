"""Bit-equality smoke for the fw-n3 port into the writeback snapshot tree.

Phase A: ported tree + future_write config (fw head present, zero-identity;
         the future-write branch runs but never touches the detection path).
Phase B: same tree + gpu6base_det base config (no future_write).
Both load the SAME completed gpu6base_det checkpoint; the detection losses
of every batch must match bitwise. Keys containing 'future_write' are
excluded from comparison (they exist only in phase A).

Run from the snapshot tree root with CUDA_VISIBLE_DEVICES pinned to GPU6.
"""
import argparse, json, os, random, time

import numpy as np
import torch


def set_seed():
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def build(config_path, ckpt_path):
    from mmcv import Config
    from mmdet3d.models import build_model
    cfg = Config.fromfile(config_path)
    cfg.model.update(meta_info=dict(
        figures_path='/tmp/fwport_smoke_figures',
        project_name='tj4d_fwport_biteq'))
    os.makedirs('/tmp/fwport_smoke_figures', exist_ok=True)
    model = build_model(cfg.model)
    ckpt = torch.load(ckpt_path, map_location='cpu')
    state = ckpt.get('state_dict', ckpt)
    missing, unexpected = model.load_state_dict(state, strict=False)
    unexpected = [k for k in unexpected]
    model = model.to('cuda:0').train()
    from mmcv.parallel import MMDataParallel
    model = MMDataParallel(model, device_ids=[0])
    return model, cfg, missing, unexpected


def loss_snapshot(outputs):
    keep = {}
    for key, value in outputs.items():
        if 'future_write' in key:
            continue
        if torch.is_tensor(value):
            keep[key] = value.detach().float().cpu()
    return keep


def run_phase(config_path, ckpt_path, loader, iters, tag):
    set_seed()
    model, cfg, missing, unexpected = build(config_path, ckpt_path)
    print(f'[{tag}] missing={len(missing)} unexpected={len(unexpected)}',
          flush=True)
    snaps = []
    t0 = time.time()
    done = 0
    it = iter(loader)
    with torch.no_grad():
        while done < iters:
            # Re-seed BEFORE pulling the batch so the pipeline's per-sample
            # augmentation RNG is identical across phases at every step.
            set_seed()
            data = next(it)
            outputs = model(return_loss=True, **data)
            snaps.append(loss_snapshot(outputs))
            done += 1
            if done % 25 == 0:
                print(f'[{tag}] {done}/{iters} '
                      f'{(time.time() - t0) / done:.2f}s/iter', flush=True)
    del model
    torch.cuda.empty_cache()
    print(f'[{tag}] done {done} iters in {time.time() - t0:.0f}s', flush=True)
    return snaps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--fw-config', required=True)
    ap.add_argument('--base-config', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--iters', type=int, default=400)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()

    from mmdet3d.datasets import build_dataloader, build_dataset
    from mmcv import Config
    set_seed()
    cfg = Config.fromfile(args.fw_config)
    dataset = build_dataset(cfg.data.train)
    loader = build_dataloader(
        dataset, samples_per_gpu=2, workers_per_gpu=0,
        shuffle=False, dist=False)

    t0 = time.time()
    snaps_fw = run_phase(
        args.fw_config, args.ckpt, loader, args.iters, 'A-fw')
    snaps_base = run_phase(
        args.base_config, args.ckpt, loader, args.iters, 'B-base')

    report = {'iters_requested': args.iters,
              'iters_compared': min(len(snaps_fw), len(snaps_base)),
              'wall_s': round(time.time() - t0, 1),
              'mismatches': [], 'compared_keys': 0}
    n_mismatch = 0
    for bi, (a, b) in enumerate(zip(snaps_fw, snaps_base)):
        assert set(a) == set(b), (bi, set(a) ^ set(b))
        for key in a:
            report['compared_keys'] += 1
            if not torch.equal(a[key], b[key]):
                diff = (a[key] - b[key]).abs().max().item()
                report['mismatches'].append({
                    'batch': bi, 'key': key, 'max_abs_diff': diff,
                    'a': float(a[key]), 'b': float(b[key])})
                n_mismatch += 1
                if n_mismatch <= 10:
                    print(f'MISMATCH batch {bi} {key} '
                          f'max|d|={diff:.3e} a={a[key].item():.6f} '
                          f'b={b[key].item():.6f}', flush=True)
    report['bit_equal'] = n_mismatch == 0
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, 'w') as f:
        json.dump(report, f, ensure_ascii=False, indent=1)
    print(json.dumps({k: report[k] for k in
                      ('bit_equal', 'iters_compared', 'compared_keys',
                       'wall_s')}, ensure_ascii=False), flush=True)
    print('saved:', args.out, flush=True)


if __name__ == '__main__':
    main()
