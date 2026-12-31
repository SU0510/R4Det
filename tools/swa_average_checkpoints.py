#!/usr/bin/env python3
"""Build SWA (uniform weight-space average) checkpoints from a run directory.

Averages floating-point tensors of the selected epoch checkpoints; non-float
tensors (e.g. ``num_batches_tracked``) and any key order mismatch are taken
from the last selected checkpoint.  Only ``meta``/``state_dict`` are written so
the result loads like a normal mmcv checkpoint for evaluation.

This is an evaluation-side diagnostic: it does not touch training recipes.
"""

import argparse
from collections import OrderedDict
from pathlib import Path

import torch


def load_state_dict(path):
    payload = torch.load(str(path), map_location="cpu")
    if not isinstance(payload, dict) or "state_dict" not in payload:
        raise ValueError("{}: not an mmcv-style checkpoint".format(path))
    return payload


def average_checkpoints(paths, out_path, tag):
    last = load_state_dict(paths[-1])
    acc = OrderedDict()
    n_float = 0
    n_fixed = 0
    for path in paths:
        payload = load_state_dict(path)
        state = payload["state_dict"]
        if list(state.keys()) != list(last["state_dict"].keys()):
            raise ValueError(
                "{}: state_dict key layout differs from {}".format(
                    path, paths[-1]))
        for key, tensor in state.items():
            if tensor.dtype.is_floating_point:
                acc[key] = acc.get(key, 0) + tensor.detach().clone()
            else:
                acc[key] = tensor.detach().clone()
    n = len(paths)
    averaged = OrderedDict()
    for key, value in acc.items():
        if torch.is_tensor(value) and value.dtype.is_floating_point:
            averaged[key] = value / n
            n_float += 1
        else:
            averaged[key] = last["state_dict"][key]
            n_fixed += 1
    out = {
        "meta": {
            "epoch": last.get("meta", {}).get("epoch", -1),
            "swa_tag": tag,
            "swa_sources": [str(p) for p in paths],
        },
        "state_dict": averaged,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(out, str(out_path))
    print("{}: {} tensors averaged over {} ckpts, {} non-float from last -> {}".format(
        tag, n_float, n, n_fixed, out_path))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument(
        "--epochs", type=int, nargs="+", required=True,
        help="even epochs to average, e.g. 12 14 16 18 20 22 24")
    parser.add_argument("--tag", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    paths = [args.run_dir / "epoch_{}.pth".format(e) for e in args.epochs]
    for path in paths:
        if not path.exists():
            raise SystemExit("missing checkpoint: {}".format(path))
    average_checkpoints(paths, args.out, args.tag)


if __name__ == "__main__":
    main()
