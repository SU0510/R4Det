"""Spawn-worker TRAINING_OLD_VERSION probe (docs/training_runs_full.md 104.20.6).

.. warning::
   SUPERSEDED and known-failing as written.  This module spawns a process at
   *import* time (it is injected through ``custom_imports``), and a spawned
   child re-executes ``__main__.__file__`` while still inside its own
   bootstrapping phase, so the nested spawn is rejected by CPython
   (``spawn._check_not_importing_main`` -> RuntimeError).  The working,
   sequential replacement is ``me_rssm/sanity/probe_mp_child_oldver.py``
   (see 104.20.10 for the result and for the lesson: never spawn from an
   import-time hook).  Kept only as a record of the failed attempt.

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
``spawn``, so every dataloader worker is a *fresh interpreter* that re-executes
``__main__.__file__`` (``multiprocessing.spawn._fixup_main_from_path``) before
the dataset modules are imported.  In the healthy legacy entrypoint that file
IS ``tools/train_vod.py`` -> the child sets the flag to True.  In the runpy/exec
wrappers ``__main__.__file__`` is the *wrapper*, whose top level never calls
``use_old_version()`` -> the child imports the box3d structures with the flag
still False and silently runs the other implementation.

Probe (CPU only; never creates a CUDA context; aborts before train_model_vod):
  * parent fingerprint (flags + class bytecode lines/hashes + behaviour digests
    on a fixed box tensor),
  * the same fingerprint from a plain spawn child,
  * the same fingerprint from inside a REAL DataLoader worker, plus the batch
    digests that worker produced with the mmdet worker_init_fn seeding.

Enabled only when ``R4DET_WORKER_OLDVER_OUT`` is set; writes
``$R4DET_WORKER_OLDVER_OUT`` (parent), ``...child_plain.json`` and
``...worker_<id>.json``.  Nothing else is written.
"""
from __future__ import annotations

import hashlib
import json
import os
import random as _random
import sys
import traceback
from functools import partial

_OUT = os.environ.get("R4DET_WORKER_OLDVER_OUT")


def _sha(buf):
    return hashlib.sha256(buf).hexdigest()[:16]


def _write(path, payload):
    tmp = path + ".tmp"
    with open(tmp, "w") as fh:
        json.dump(payload, fh, indent=1, sort_keys=True, default=str)
    os.replace(tmp, path)


def _fingerprint():
    """Flags + box3d class provenance + behaviour digest (no CUDA)."""
    info = {}
    main = sys.modules.get("__main__")
    info["main_file"] = getattr(main, "__file__", None)
    info["main_name"] = getattr(main, "__name__", None)
    info["main_spec"] = getattr(getattr(main, "__spec__", None), "name", None)
    info["cwd"] = os.getcwd()
    info["sys_path_head"] = sys.path[:5]
    info["pid"] = os.getpid()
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
        info["cls_module"] = C.__module__
        info["cls_file"] = sys.modules[C.__module__].__file__
        for mname in ("corners", "in_range_bev", "rotate", "flip",
                      "translate", "convert_to"):
            fn = getattr(C, mname, None)
            code = getattr(fn, "__code__", None)
            info["code_" + mname] = (
                "MISSING" if fn is None
                else ("nocode" if code is None
                      else [code.co_firstlineno, _sha(code.co_code)]))
        boxes = C(torch.tensor(
            [[1.0, 2.0, 1.5, 4.0, 2.0, 1.7, 0.3],
             [-5.0, 3.0, 1.2, 4.2, 1.8, 1.6, -0.7]], dtype=torch.float32))
        beh = {}

        def rec(key, fn):
            try:
                out = fn()
                obj = out if hasattr(out, "tensor") else boxes
                t = obj.tensor.detach().to("cpu").contiguous()
                beh[key] = {"sha": _sha(t.numpy().tobytes()),
                            "sum": round(float(t.double().sum()), 6)}
            except Exception as exc:
                beh[key] = {"error": repr(exc)[:140]}

        rec("corners", boxes.corners)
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


def _child_plain(path):
    try:
        _write(path, {"kind": "plain_spawn_child",
                      "fingerprint": _fingerprint()})
    except Exception:  # pragma: no cover
        _write(path, {"kind": "plain_spawn_child",
                      "fatal": traceback.format_exc()})


def _probe_worker_init(worker_id, num_workers, rank, seed):
    """Runs INSIDE the dataloader worker: record, then seed exactly like mmdet."""
    try:
        _write(f"{_OUT}.worker_{worker_id}.json",
               {"kind": "dataloader_worker", "worker_id": worker_id,
                "fingerprint": _fingerprint()})
    except Exception:  # pragma: no cover
        pass
    from mmdet.datasets.builder import worker_init_fn as mmdet_init
    mmdet_init(worker_id, num_workers, rank, seed)


def _digest_sample(sample, depth=0):
    """Compact DataContainer-aware digest of one collated sample."""
    import numpy as np
    import torch
    from mmcv.parallel import DataContainer

    def dig(obj, d=0):
        if d > 4:
            return "deep"
        if DataContainer and isinstance(obj, DataContainer):
            return dig(obj.data, d + 1)
        if isinstance(obj, dict):
            return {str(k): dig(v, d + 1) for k, v in list(obj.items())[:20]}
        if isinstance(obj, (list, tuple)):
            return [f"{type(obj).__name__}<{len(obj)}>"] + \
                [dig(o, d + 1) for o in obj[:4]]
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
            return {"box": type(obj).__name__, "tensor": dig(tens, d + 1)}
        return {"repr": repr(obj)[:160]}

    return dig(sample, depth)


def _record():
    payload = {"kind": "parent", "fingerprint": _fingerprint()}
    try:
        import numpy as np
        import torch
        import mmcv

        # Reproduce mmcv.runner.dist_utils.init_dist (launcher=pytorch) which
        # is what makes real training workers spawn (and re-run __main__).
        torch.multiprocessing.set_start_method("spawn", force=True)
        ctx = torch.multiprocessing.get_context("spawn")
        plain_path = _OUT + ".child_plain.json"
        proc = ctx.Process(target=_child_plain, args=(plain_path,))
        proc.start()
        proc.join(timeout=900)
        payload["plain_child_exitcode"] = proc.exitcode

        cfg_path = None
        argv = list(sys.argv)
        for i, a in enumerate(argv):
            if a == "--config" and i + 1 < len(argv):
                cfg_path = argv[i + 1]
        cfg = mmcv.Config.fromfile(cfg_path)
        cfg.seed = 0
        from mmdet3d.datasets import build_dataset
        _random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)
        ds = build_dataset(cfg.data.train)
        payload["dataset_len"] = len(ds)
        from mmcv.parallel import collate
        from torch.utils.data import DataLoader
        loader = DataLoader(
            ds, batch_size=1, shuffle=False, num_workers=1, timeout=900,
            collate_fn=partial(collate, samples_per_gpu=1),
            worker_init_fn=partial(_probe_worker_init, num_workers=1,
                                   rank=0, seed=0),
            multiprocessing_context="spawn")
        payload["samples"] = []
        for i, batch in enumerate(loader):
            payload["samples"].append({"iter": i,
                                       "digest": _digest_sample(batch)})
            if i >= 1:
                break
        payload["loader_ok"] = True
        del loader
    except BaseException:  # pragma: no cover
        payload["fatal"] = traceback.format_exc()
    _write(_OUT, payload)
    raise SystemExit(0)


if _OUT:
    _record()
