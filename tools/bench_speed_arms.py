import argparse
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', required=True)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--out', required=True)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--iters', type=int, default=80)
    parser.add_argument('--seed', type=int, default=0)
    return parser.parse_args()


def main():
    args = parse_args()
    config_path = Path(args.config).resolve()
    repo = config_path.parents[2]
    os.chdir(repo)
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))

    import training_old_version
    training_old_version.use_old_version()

    import numpy as np
    import torch
    from mmcv import Config
    from mmcv.parallel import collate, scatter
    from mmcv.runner import build_optimizer, load_checkpoint
    from mmdet3d.datasets import build_dataset
    from mmdet3d.models import build_model
    from torch.utils.data import DataLoader

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.autograd.set_detect_anomaly(False)

    cfg = Config.fromfile(str(config_path))
    cfg.model.update(meta_info=dict(
        figures_path=tempfile.mkdtemp(prefix='speed_arm_bench_'),
        project_name='tj4d_speed_arm_bench'))
    model = build_model(cfg.model)
    load_checkpoint(
        model, args.checkpoint, map_location='cpu', strict=False, logger=None)
    optimizer = build_optimizer(model, cfg.optimizer)
    model = model.cuda().train()

    dataset = build_dataset(cfg.data.train)
    loader = DataLoader(
        dataset,
        batch_size=cfg.data.samples_per_gpu,
        shuffle=False,
        num_workers=cfg.data.workers_per_gpu,
        collate_fn=lambda x: collate(
            x, samples_per_gpu=cfg.data.samples_per_gpu))
    batch = next(iter(loader))
    batch = scatter(batch, [torch.cuda.current_device()])[0]

    def step():
        optimizer.zero_grad(set_to_none=True)
        losses = model(return_loss=True, **batch)
        loss, log_vars = model._parse_losses(losses)
        if not torch.isfinite(loss):
            raise RuntimeError('non-finite total loss')
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=35.0, norm_type=2)
        optimizer.step()
        torch.cuda.synchronize()
        return float(loss.detach()), float(grad_norm), log_vars

    for _ in range(args.warmup):
        step()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    times = []
    losses = []
    grad_norms = []
    allocated = []
    reserved = []
    for _ in range(args.iters):
        start = time.perf_counter()
        loss_value, grad_norm, _ = step()
        times.append(time.perf_counter() - start)
        losses.append(loss_value)
        grad_norms.append(grad_norm)
        allocated.append(torch.cuda.memory_allocated() / 2**20)
        reserved.append(torch.cuda.memory_reserved() / 2**20)

    gpu_uuid = None
    try:
        output = subprocess.check_output([
            'nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
            '--format=csv,noheader'
        ], text=True)
        for line in output.splitlines():
            uuid, pid = [part.strip() for part in line.split(',')]
            if pid == str(os.getpid()):
                gpu_uuid = uuid
                break
    except Exception:
        pass

    result = dict(
        config=str(config_path),
        checkpoint=str(Path(args.checkpoint).resolve()),
        repo=str(repo),
        gpu_uuid=gpu_uuid,
        cuda_visible_devices=os.environ.get('CUDA_VISIBLE_DEVICES'),
        matmul_allow_tf32=torch.backends.cuda.matmul.allow_tf32,
        cudnn_allow_tf32=torch.backends.cudnn.allow_tf32,
        float32_matmul_precision=torch.get_float32_matmul_precision(),
        warmup=args.warmup,
        iters=args.iters,
        batch_size=cfg.data.samples_per_gpu,
        time_mean_s=statistics.mean(times),
        time_median_s=statistics.median(times),
        time_p10_s=sorted(times)[max(0, int(0.1 * len(times)) - 1)],
        time_p90_s=sorted(times)[min(len(times) - 1, int(0.9 * len(times)))],
        loss_mean=statistics.mean(losses),
        loss_median=statistics.median(losses),
        grad_norm_mean=statistics.mean(grad_norms),
        grad_norm_median=statistics.median(grad_norms),
        memory_allocated_median_MiB=statistics.median(allocated),
        memory_reserved_median_MiB=statistics.median(reserved),
        memory_peak_allocated_MiB=torch.cuda.max_memory_allocated() / 2**20,
        memory_peak_reserved_MiB=torch.cuda.max_memory_reserved() / 2**20,
        per_iter_time_s=times,
    )
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({k: v for k, v in result.items()
                      if k != 'per_iter_time_s'}, indent=2), flush=True)


if __name__ == '__main__':
    main()
