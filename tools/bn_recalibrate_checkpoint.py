#!/usr/bin/env python3
"""BN-recalibrate a checkpoint on the val distribution (SWA diagnostic).

Standard BN-adaptation control for weight averaging: reset all BatchNorm
running statistics, set them to cumulative averaging (momentum=None), then run
the inference forward (eval mode, deterministic path) over the test dataloader
so the running stats re-estimate on the same distribution the evaluator sees.
Outputs a new checkpoint whose only changed tensors are BN buffers.

Must run as a script with PYTHONPATH pointing at the b403963 snapshot so the
same mmdet3d source is used as the offline evaluator.
"""

import argparse
import os
import sys

SNAP = "/data/lurui/source/r4det_b403963_20261022"
sys.path.insert(0, os.path.join(SNAP, "tools"))
import training_old_version  # noqa: E402

training_old_version.use_old_version()
assert training_old_version.get_old_version() is True

import torch  # noqa: E402
from torch.nn.modules.batchnorm import _BatchNorm  # noqa: E402

from mmcv import Config  # noqa: E402
from mmcv.parallel import MMDataParallel  # noqa: E402
from mmcv.runner import load_checkpoint  # noqa: E402
from mmdet.datasets import replace_ImageToTensor  # noqa: E402
from mmdet3d.datasets import build_dataloader, build_dataset  # noqa: E402
from mmdet3d.models import build_model  # noqa: E402

try:
    from mmdet.utils import compat_cfg
except ImportError:
    from mmdet3d.utils import compat_cfg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-batches", type=int, default=0,
                        help="0 = full pass over the test set")
    args = parser.parse_args()

    cfg = Config.fromfile(args.config)
    project = args.config.split("/")[-1].split(".")[0]
    if "pillar" not in project:
        figures_path = os.path.join("work_dirs", project, "figures_path")
        os.makedirs(figures_path, exist_ok=True)
        cfg.model.update(meta_info={
            "figures_path": figures_path, "project_name": project})
    cfg = compat_cfg(cfg)
    cfg.model.pretrained = None
    cfg.model.train_cfg = None

    cfg.data.test.test_mode = True
    if args.batch_size > 1:
        cfg.data.test.pipeline = replace_ImageToTensor(cfg.data.test.pipeline)

    model = build_model(cfg.model, test_cfg=cfg.get("test_cfg"))
    checkpoint = load_checkpoint(model, args.checkpoint, map_location="cpu")
    if "CLASSES" in checkpoint.get("meta", {}):
        model.CLASSES = checkpoint["meta"]["CLASSES"]
    model = model.cuda().eval()

    bn_modules = [m for m in model.modules() if isinstance(m, _BatchNorm)]
    if not bn_modules:
        raise SystemExit("no BatchNorm modules found")
    for module in bn_modules:
        module.reset_running_stats()
        module.momentum = None  # cumulative moving average
        module.train()
    print("recalibrating {} BatchNorm modules (momentum=None, "
          "cumulative)".format(len(bn_modules)))

    dataset = build_dataset(cfg.data.test)
    loader = build_dataloader(
        dataset, samples_per_gpu=args.batch_size, workers_per_gpu=2,
        dist=False, shuffle=False)
    wrapper = MMDataParallel(model, device_ids=[0])

    seen = 0
    with torch.no_grad():
        for index, data in enumerate(loader):
            wrapper(return_loss=False, rescale=True, **data)
            seen += 1
            if index % 50 == 0:
                print("batch {}/{}".format(index + 1, len(loader)), flush=True)
            if args.max_batches and seen >= args.max_batches:
                break
    for module in bn_modules:
        module.eval()

    num_batches_tracked = sum(
        int(m.num_batches_tracked.item()) for m in bn_modules
        if hasattr(m, "num_batches_tracked"))
    print("forward batches: {} (sum num_batches_tracked: {})".format(
        seen, num_batches_tracked))
    torch.save(
        {
            "meta": {
                "epoch": checkpoint.get("meta", {}).get("epoch", -1),
                "bn_recalib_tag": os.path.basename(args.out),
                "bn_recalib_batches": seen,
                "bn_recalib_batch_size": args.batch_size,
                "source_checkpoint": args.checkpoint,
            },
            "state_dict": model.state_dict(),
        },
        args.out)
    print("wrote {}".format(args.out))


if __name__ == "__main__":
    main()
