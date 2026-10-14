"""Spawn-child TRAINING_OLD_VERSION probe (docs/training_runs_full.md 104.20.6).

Mechanism under test
--------------------
``tools/train_vod.py`` lines 3-5 call ``training_old_version.use_old_version()``
*before* importing mmdet3d, and
``mmdet3d/core/bbox/structures/{base_box3d,lidar_box3d,box_3d_mode}.py`` freeze
that flag into a module-level constant at import time::

    TRAINING_OLD_VERSION = training_old_version.get_old_version()
    if TRAINING_OLD_VERSION == False:   # current implementation
        ...
    else:                               # legacy implementation
        ...

``mmcv.runner.dist_utils.init_dist`` sets the multiprocessing start method to
``spawn``, so every dataloader worker is a fresh interpreter whose boot sequence
(CPython 3.8 ``multiprocessing/spawn.py``) includes

    sys.modules['__main__'] = runpy.run_path(__main__.__file__,
                                             run_name='__mp_main__')

i.e. the worker re-executes the *entrypoint file* before importing the dataset
modules.  In the healthy legacy entrypoint that file IS ``tools/train_vod.py``
-> the worker sets the flag to True.  In the runpy/exec wrappers
``__main__.__file__`` is the wrapper, whose top level never calls
``use_old_version()`` -> the worker imports the box3d structures with the flag
still False and silently runs the other implementation.

This probe reproduces exactly that boot step (single CPU interpreter, no CUDA
context, no multiprocessing) and then records:

  * the flag value in the ROOT ``training_old_version`` module and in the three
    structures modules,
  * class provenance: first-line numbers + bytecode hashes of the selected
    ``LiDARInstance3DBoxes`` methods, on a *fixed* box tensor,
  * behaviour digests of the pipeline-relevant ops (corners / in_range_bev /
    flip / rotate / translate / convert_to),
  * optionally (``--samples N``) digests of the first N train-dataset items
    built with the same fixed seeds, to show the numeric consequence.

Usage:
    python me_rssm/sanity/probe_mp_child_oldver.py \
        --entry tools/train_vod.py --out /tmp/x/direct_child.json \
        --config me_rssm/configs/<cfg>.py --samples 2
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import runpy
import sys
import traceback


def _sha(buf):
    return hashlib.sha256(buf).hexdigest()[:16]


def _fingerprint():
    info = {}
    main = sys.modules.get("__main__")
    info["main_file"] = getattr(main, "__file__", None)
    info["main_name"] = getattr(main, "__name__", None)
    info["argv"] = list(sys.argv)
    info["cwd"] = os.getcwd()
    info["sys_path_head"] = sys.path[:5]
    info["pid"] = os.getpid()
    info["probe_modules_loaded"] = sorted(
        m for m in list(sys.modules) if "probe_mp_child_oldver" in m
        or "probe_worker_oldver" in m or "probe_entry_diff" in m)
    try:
        import training_old_version as tov
        info["root_flag"] = tov.get_old_version()
        info["root_file"] = getattr(tov, "__file__", None)
    except Exception as exc:  # pragma: no cover
        info["root_error"] = repr(exc)
    import importlib
    for short in ("base_box3d", "lidar_box3d", "box_3d_mode"):
        try:
            mod = importlib.import_module("mmdet3d.core.bbox.structures." + short)
            info[short + "_flag"] = getattr(mod, "TRAINING_OLD_VERSION", "MISSING")
        except Exception as exc:  # pragma: no cover
            info[short + "_error"] = repr(exc)
    try:
        import torch
        from mmdet3d.core.bbox.structures.lidar_box3d import (
            LiDARInstance3DBoxes as C,
        )
        info["cls_file"] = sys.modules[C.__module__].__file__
        for mname in ("corners", "in_range_bev", "rotate", "flip",
                      "translate", "convert_to"):
            fn = getattr(C, mname, None)
            code = getattr(fn, "__code__", None)
            info["code_" + mname] = (
                "MISSING" if fn is None
                else ("property_or_nocode" if code is None
                      else [code.co_firstlineno, _sha(code.co_code)]))
        boxes = C(torch.tensor(
            [[1.0, 2.0, 1.5, 4.0, 2.0, 1.7, 0.3],
             [-5.0, 3.0, 1.2, 4.2, 1.8, 1.6, -0.7]], dtype=torch.float32))
        beh = {}

        def digest_tensor(t, key):
            t = t.detach().to("cpu").contiguous()
            beh[key] = {"t": f"{tuple(t.shape)}/{t.dtype}",
                        "sha": _sha(t.numpy().tobytes()),
                        "sum": round(float(t.double().sum()), 6)}

        def rec(key, fn):
            try:
                out = fn()
                if isinstance(out, torch.Tensor):
                    digest_tensor(out, key)
                elif hasattr(out, "tensor"):
                    digest_tensor(out.tensor, key)
                else:
                    digest_tensor(boxes.tensor, key)
            except Exception as exc:
                beh[key] = {"error": repr(exc)[:140]}

        rec("corners", lambda: boxes.corners)
        rec("in_range_bev",
            lambda: boxes.in_range_bev([-50.0, 50.0, -50.0, 50.0]))
        rec("flip_horizontal", lambda: boxes.flip("horizontal"))
        rec("rotate", lambda: boxes.rotate(torch.tensor(0.3)))
        rec("translate", lambda: boxes.translate(torch.tensor([1.0, 2.0, 3.0])))
        rec("convert_to_cam", lambda: boxes.convert_to("camera"))
        info["behaviour"] = beh
    except Exception:  # pragma: no cover
        info["fingerprint_error"] = traceback.format_exc()
    return info


def _module_scalar_attrs():
    """Scalar module-level constants of project namespaces (completeness check).

    Catches any *other* import-time constant (beyond TRAINING_OLD_VERSION) that
    the boot file could have flipped silently.  Only bool/int/float/str are
    recorded, and only public names, so the payload stays small.
    """
    # Force the same import set in every arm before comparing, otherwise the
    # comparison is unfair (the wrappers import far less at boot).
    for forced in ("mmcv", "mmdet", "mmdet3d", "mmdet3d.apis", "mmdet3d.datasets",
                   "mmdet3d.models", "mmdet3d.core.bbox.structures",
                   "mmdet3d.training_old_version", "training_old_version",
                   "me_rssm"):
        try:
            __import__(forced)
        except Exception:
            pass
    out = {}
    prefixes = ("mmdet3d", "mmdet.", "mmcv.", "me_rssm", "tools")
    for name, mod in list(sys.modules.items()):
        if not name.startswith(prefixes) or mod is None:
            continue
        mod_file = getattr(mod, "__file__", None)
        if mod_file is None:
            continue
        vals = {}
        for attr, val in sorted(vars(mod).items()):
            if attr.startswith("_"):
                continue
            if isinstance(val, bool) or isinstance(val, (int, float, str)):
                vals[attr] = val
            elif isinstance(val, (tuple, frozenset, set)) and len(val) < 50 and \
                    all(isinstance(x, (bool, int, float, str)) for x in val):
                vals[attr] = sorted(val, key=repr)
        if vals:
            vals["__file__"] = mod_file
            out[name] = vals
    return out


def _sample_digest(config_path, n):
    """Digest first N train-dataset items with fixed seeds (main-process build)."""
    import random as _random
    import numpy as np
    import torch
    import mmcv
    from mmdet3d.datasets import build_dataset

    cfg = mmcv.Config.fromfile(config_path)
    _random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    try:
        import cv2
        cv2.setRNGSeed(0)
    except Exception:
        pass
    ds = build_dataset(cfg.data.train)
    out = {"dataset_class": type(ds).__name__, "len": len(ds), "samples": []}

    def dig(obj, depth=0):
        from mmcv.parallel import DataContainer
        if depth > 4:
            return "deep"
        if DataContainer and isinstance(obj, DataContainer):
            return dig(obj.data, depth + 1)
        if isinstance(obj, dict):
            return {str(k): dig(v, depth + 1) for k, v in list(obj.items())[:20]}
        if isinstance(obj, (list, tuple)):
            return [f"{type(obj).__name__}<{len(obj)}>"] + \
                [dig(o, depth + 1) for o in obj[:6]]
        if isinstance(obj, torch.Tensor):
            a = obj.detach().to("cpu").contiguous()
            return {"t": f"{tuple(a.shape)}/{a.dtype}",
                    "sha": _sha(a.numpy().tobytes()),
                    "sum": round(float(a.double().sum()), 6)}
        if isinstance(obj, np.ndarray):
            a = np.ascontiguousarray(obj)
            return {"a": f"{a.shape}/{a.dtype}", "sha": _sha(a.tobytes())}
        tens = getattr(obj, "tensor", None)
        if tens is not None:
            return {"box": type(obj).__name__, "tensor": dig(tens, depth + 1)}
        return {"repr": repr(obj)[:160]}

    for idx in range(n):
        item = ds[idx]
        entry = {"idx": idx}
        for key in ("img", "points", "gt_bboxes_3d", "gt_labels_3d",
                    "gt_labels", "img_metas"):
            if key in item:
                entry[key] = dig(item[key])
        out["samples"].append(entry)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entry", required=True,
                    help="entrypoint file to re-run as __mp_main__ "
                         "(or 'none' to keep this interpreter untouched)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default=None)
    ap.add_argument("--samples", type=int, default=0)
    ap.add_argument("--attrs", action="store_true",
                    help="also record scalar module-level attrs of project namespaces")
    ap.add_argument("--path0", default=None,
                    help="value to force into sys.path[0] before the re-run, to "
                         "match the real spawn-child sys.path[0] (script dir of "
                         "the training process)")
    args = ap.parse_args()

    if args.path0:
        sys.path[0] = args.path0

    payload = {"entry": args.entry, "config": args.config,
               "pythonhashseed": os.environ.get("PYTHONHASHSEED")}
    if args.entry != "none":
        abs_entry = os.path.abspath(args.entry)
        # EXACT boot step of a spawn child (CPython 3.8 spawn._fixup_main_from_path).
        payload["rerun_run_name"] = "__mp_main__"
        try:
            runpy.run_path(abs_entry, run_name="__mp_main__")
            payload["rerun_ok"] = True
        except BaseException:
            payload["rerun_ok"] = False
            payload["rerun_error"] = traceback.format_exc()
    try:
        payload["fingerprint"] = _fingerprint()
    except BaseException:  # pragma: no cover
        payload["fingerprint_error"] = traceback.format_exc()
    if args.attrs:
        try:
            import torch
            payload["module_attrs"] = _module_scalar_attrs()
            payload["anomaly_enabled"] = bool(torch.is_anomaly_enabled())
        except BaseException:
            payload["module_attrs_error"] = traceback.format_exc()
    if args.samples and args.config:
        try:
            payload["dataset"] = _sample_digest(args.config, args.samples)
        except BaseException:
            payload["dataset_error"] = traceback.format_exc()
    tmp = args.out + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True, default=str)
    os.replace(tmp, args.out)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
