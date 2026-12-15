#!/usr/bin/env python3
"""Rebase epoch-boundary iteration bookkeeping; never alter weights/Adam state."""
import argparse
import copy
import hashlib
import json
from pathlib import Path

import torch
from mmcv import Config


def rebase_checkpoint(checkpoint, old_iters, new_iters, config_text):
    if old_iters <= 0 or new_iters <= 0:
        raise ValueError("invalid epoch length")
    meta = checkpoint["meta"]
    epoch = meta["epoch"]
    if epoch != 4 or meta["iter"] != epoch * old_iters:
        raise ValueError("expected completed epoch-4 checkpoint, no partial epoch")
    if "optimizer" not in checkpoint or not checkpoint["optimizer"].get("state"):
        raise ValueError("optimizer state missing; load_from is not continuation")
    result = checkpoint.copy()
    result["meta"] = copy.deepcopy(meta)
    result["meta"]["iter"] = epoch * new_iters
    result["meta"]["config"] = config_text
    result["meta"]["protocol_transition"] = dict(
        old_iter=meta["iter"], new_iter=epoch * new_iters,
        old_iters_per_epoch=old_iters, new_iters_per_epoch=new_iters,
        epoch=epoch, weights_and_optimizer_unchanged=True,
        paired_bs4_s0_passed=False, rng_continuity=False)
    return result


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--work-dir", required=True)
    args = parser.parse_args()
    directory = Path(args.work_dir)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "resume_epoch4_bs4.pth"
    if destination.exists():
        raise ValueError("refusing to overwrite resume artifact")
    config = Config.fromfile(args.config)
    assert config.data.samples_per_gpu == 4
    assert config.model.rssm_bptt_steps == 0
    assert config.optimizer_config.type == "OptimizerHook"
    assert "cumulative_iters" not in config.optimizer_config
    assert config.model.RCFusion.active_cells_only
    assert config.runner.max_epochs == 24
    # Use the actual grouped sampler, not ceil(dataset size / global batch).
    from mmdet3d.datasets import build_dataset
    from mmdet.datasets.samplers import DistributedGroupSampler
    dataset = build_dataset(config.data.train)
    checkpoint = torch.load(args.checkpoint, map_location="cpu")
    old_config = Config.fromstring(checkpoint["meta"]["config"], ".py")
    assert len(old_config.gpu_ids) == 3 and old_config.data.samples_per_gpu == 2
    lengths = [len(DistributedGroupSampler(dataset, samples_per_gpu=bs,
               num_replicas=3, rank=0, seed=0)) // bs for bs in (2, 4)]
    config.gpu_ids = list(range(3))
    config.work_dir = str(directory.resolve())
    config.load_from = None
    config.resume_from = str(destination.resolve())
    rebased = rebase_checkpoint(checkpoint, *lengths, config.pretty_text)
    # Only metadata was copied; tensor and optimizer objects are unchanged.
    assert rebased["state_dict"] is checkpoint["state_dict"]
    assert rebased["optimizer"] is checkpoint["optimizer"]
    torch.save(rebased, destination)
    receipt = dict(rebased["meta"]["protocol_transition"],
        source=str(Path(args.checkpoint).resolve()), source_sha256=sha256(args.checkpoint),
        resume_checkpoint=str(destination.resolve()), resume_sha256=sha256(destination),
        config=args.config, dataset_size=len(dataset), global_effective_batch=12,
        bn_microbatch=4, bptt_steps=0, anomaly="off",
        lr_schedule="unchanged epoch-based cosine; optimizer steps preserved")
    (directory / "resume_transition.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
