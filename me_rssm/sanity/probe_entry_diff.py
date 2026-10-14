"""Read-only entrypoint-difference probe (docs/training_runs_full.md 104.20).

Motivation: executing ``tools/train_vod.py`` through a runpy/exec wrapper
collapses epoch 1 while the real ``python tools/train_vod.py`` entrypoint stays
healthy.  At iteration 1 (no optimizer step yet) radar/RSSM/depth losses are
bit-identical while image-branch losses (cls/bbox/dir/iou/bev_mask) differ, so
the divergence is already present in *data* and/or *initial weights*.

This module is injected through the config's ``custom_imports`` so that it runs
inside the real ``main()`` of ``tools/train_vod.py`` with no other change::

    --cfg-options custom_imports.imports=['mmdet3d',
        'mmdet3d.core.hook.kl_scale_scheduler','me_rssm',
        'me_rssm.sanity.probe_entry_diff']

It is a no-op unless ``R4DET_ENTRY_PROBE_OUT`` is set.  When set it
 1. records entrypoint metadata (argv, sys.path[0], __main__, old-version flag),
 2. seeds locally, builds the *train* dataset and digests the first samples,
 3. digests every parameter right after ``model.init_weights()``,
 4. aborts the run with ``SystemExit(0)`` before any optimizer step.

Nothing is written outside ``R4DET_ENTRY_PROBE_OUT``.
"""
from __future__ import annotations

import hashlib
import json
import os
import random
import sys
import traceback

_OUT = os.environ.get("R4DET_ENTRY_PROBE_OUT")

if _OUT:

    def _sha_bytes(buf):
        return hashlib.sha256(buf).hexdigest()[:16]

    def _digest(obj, limit_bytes=None):
        """Type-aware digest that never copies more than needed."""
        try:
            import numpy as np
            import torch
            from mmcv.parallel import DataContainer
        except Exception:  # pragma: no cover
            np = torch = None
            DataContainer = ()
        if isinstance(obj, (list, tuple)) and obj and not isinstance(obj[0], (int, float, str)):
            # Digest EVERY temporal frame (seq_len=4); previously only the
            # first two were covered, which could hide a later-frame diff.
            return [f"{type(obj).__name__}<{len(obj)}>"] + [_digest(o) for o in obj[:8]]
        if isinstance(obj, dict):
            return {str(k): _digest(v) for k, v in sorted(obj.items())[:25]}
        if DataContainer and isinstance(obj, DataContainer):
            return {"__dc__": _digest(obj.data)}
        if torch is not None and isinstance(obj, torch.Tensor):
            a = obj.detach().to("cpu").contiguous()
            payload = a.numpy().tobytes()
            if limit_bytes is not None:
                payload = payload[:limit_bytes]
            return {
                "t": f"{tuple(a.shape)}/{a.dtype}",
                "sha": _sha_bytes(payload),
                "sum": float(a.double().sum()),
                "mean": float(a.double().mean()),
            }
        if np is not None and isinstance(obj, np.ndarray):
            a = np.ascontiguousarray(obj)
            return {"a": f"{a.shape}/{a.dtype}", "sha": _sha_bytes(a.tobytes())}
        tens = getattr(obj, "tensor", None)  # BaseInstance3DBoxes
        if tens is not None:
            return {
                "box_type": type(obj).__name__,
                "tensor": _digest(tens),
                "extra": f"mode={getattr(obj, 'mode', None)} "
                         f"n={len(tens)}",
            }
        return {"repr": repr(obj)[:200]}

    def _record():
        payload = {}
        try:
            import numpy as np
            import torch
            import mmcv
            from mmdet3d.datasets import build_dataset

            argv = list(sys.argv)
            cfg_path = None
            for i, a in enumerate(argv):
                if a == "--config" and i + 1 < len(argv):
                    cfg_path = argv[i + 1]
            cfg = mmcv.Config.fromfile(cfg_path) if cfg_path else None

            main_mod = sys.modules.get("__main__")
            payload["meta"] = {
                "out": _OUT,
                "argv": argv,
                "argv0": argv[0],
                "sys_path0": sys.path[0],
                "sys_path_head": sys.path[:4],
                "main_module": getattr(main_mod, "__name__", None),
                "main_file": getattr(main_mod, "__file__", None),
                "cwd": os.getcwd(),
                "pythonhashseed": os.environ.get("PYTHONHASHSEED"),
                "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
                "local_rank_env": os.environ.get("LOCAL_RANK"),
                "config_path": cfg_path,
                "torch_version": torch.__version__,
                "anomaly_enabled": torch.is_anomaly_enabled(),
                "oldver_root": _digest_oldver(),
            }
            if cfg is not None:
                payload["meta"]["train_dataset_type"] = str(cfg.data.train.get("type"))
                payload["meta"]["samples_per_gpu"] = cfg.data.samples_per_gpu
                payload["meta"]["workers_per_gpu"] = cfg.data.get("workers_per_gpu")
                payload["meta"]["model_type"] = str(cfg.model.get("type"))

            # --- data: seed locally so the digest is comparable across runs.
            # Use plain seeding (no torch.cuda.* calls) so this probe never
            # initialises a CUDA context, never touches GPUs 5/6/7.
            random.seed(0)
            np.random.seed(0)
            torch.manual_seed(0)
            try:
                import cv2
                cv2.setRNGSeed(0)
            except Exception:
                pass
            ds = build_dataset(cfg.data.train)
            payload["dataset"] = {
                "class": type(ds).__name__,
                "len": len(ds),
                "flag_sha256": _sha_bytes(bytes(getattr(ds, "flag", b""))),
                "samples": [],
            }
            for idx in (0, 1, 2):
                item = ds[idx]
                entry = {"requested_idx": idx}
                imgs = item.get("img")
                if imgs is not None:
                    entry["img"] = _digest(imgs, limit_bytes=1_000_000)
                pts = item.get("points")
                if pts is not None:
                    entry["points"] = _digest(pts)
                gtb = item.get("gt_bboxes_3d")
                if gtb is not None:
                    entry["gt_bboxes_3d"] = _digest(gtb)
                gtl = item.get("gt_labels_3d", item.get("gt_labels"))
                if gtl is not None:
                    entry["gt_labels_3d"] = _digest(gtl)
                metas = item.get("img_metas")
                md = getattr(metas, "data", metas)
                if isinstance(md, (list, tuple)) and len(md) == 1:
                    md = md[0]
                if isinstance(md, dict):
                    entry["img_metas"] = {
                        k: _digest(md.get(k)) if k in
                        ("lidar2img", "depth2img", "cam2img", "img_aug_matrix",
                         "lidar_aug_matrix", "gt_depths", "bda_rot",
                         "pcd_trans", "pcd_rotation", "pcd_scale_factor")
                        else md.get(k)
                        for k in
                        ("sample_idx", "img_shape", "ori_shape", "scale_factor",
                         "flip", "pcd_horizontal_flip", "box_type_3d",
                         "box_mode_3d", "pts_filename", "filename",
                         "lidar2img", "depth2img", "cam2img", "img_aug_matrix",
                         "lidar_aug_matrix", "gt_depths", "bda_rot",
                         "pcd_trans", "pcd_rotation", "pcd_scale_factor")
                    }
                for k in sorted(item.keys()):
                    if k not in ("img", "points", "gt_bboxes_3d", "gt_labels_3d",
                                 "img_metas", "img_shape", "ori_shape",
                                 "scale_factor", "flip", "filename",
                                 "ori_lidar2img", "pad_shape", "img_norm_cfg",
                                 "pcd_vertical_flip", "pcd_horizontal_flip",
                                 "transformation_3d_flow", "box_mode_3d",
                                 "box_type_3d", "cam_aware", "sample_idx",
                                 "pts_filename"):
                        entry.setdefault("other", {})[k] = _digest(item[k])
                payload["dataset"]["samples"].append(entry)

            # --- init: wrap registry build, dump params right after init ---
            import mmdet.models.builder as mmdet_builder
            import mmdet3d.models.builder as md3d_builder

            def make_build(orig_build):
                # Assigned as an *instance* attribute, so no `self` binding:
                # mmcv calls registry.build(cfg, **kwargs).
                def probed_build(cfg, *args, **kwargs):
                    model = orig_build(cfg, *args, **kwargs)
                    # mmdet3d shares ONE registry for detectors/heads/
                    # backbones/..., so only instrument the top-level detector
                    # (built through mmdet's own DETECTORS registry).
                    if type(model).__name__ != "R4Det" or not hasattr(model, "init_weights"):
                        return model
                    orig_init = model.init_weights

                    def init_and_dump(*iargs, **kw):
                        # R4Det.init_weights() takes no arguments; forward
                        # verbatim so the hook is signature-agnostic.
                        out = orig_init(*iargs, **kw)
                        try:
                            payload["init"] = _model_digest(model)
                        except Exception:
                            payload["init_error"] = traceback.format_exc()
                        _write(payload)
                        raise SystemExit(0)

                    model.init_weights = init_and_dump
                    return model
                return probed_build

            # The detector itself is built through mmdet's DETECTORS registry,
            # submodules through mmdet3d's shared MODELS registry.
            registries = {id(r): r for r in
                          (md3d_builder.MODELS,
                           getattr(md3d_builder, 'DETECTORS', None),
                           getattr(mmdet_builder, 'DETECTORS', None),
                           getattr(mmdet_builder, 'MODELS', None))
                          if r is not None}
            for _registry in registries.values():
                _registry.build = make_build(_registry.build)

            # Hard safety net: this probe must never allocate a CUDA context on
            # GPUs 5/6/7.  If anything tries, dump what we have and abort.
            def cuda_guard(self, *args, **kwargs):
                payload.setdefault("guard", "Module.cuda() intercepted")
                try:
                    payload["init"] = _model_digest(self)
                except Exception:
                    payload["guard_error"] = traceback.format_exc()
                _write(payload)
                raise SystemExit(0)

            torch.nn.Module.cuda = cuda_guard
        except BaseException:
            payload["fatal"] = traceback.format_exc()
            _write(payload)
            raise

    def _digest_oldver():
        info = {}
        try:
            import training_old_version as root_tov
            info["root_mod"] = getattr(root_tov, "__file__", None)
            info["root_flag"] = root_tov.get_old_version()
        except Exception as exc:
            info["root_error"] = repr(exc)
        try:
            import mmdet3d.core.bbox.structures.base_box3d as bb
            info["base_box3d_flag"] = bb.TRAINING_OLD_VERSION
        except Exception as exc:
            info["base_box3d_error"] = repr(exc)
        try:
            import mmdet3d.datasets.kitti_dataset as kd
            info["dataset_class"] = [n for n in dir(kd) if n.endswith("Dataset")][:6]
        except Exception as exc:
            info["dataset_error"] = repr(exc)
        return info

    def _model_digest(model):
        import torch
        params = [(n, p) for n, p in model.named_parameters()]
        outer = {}
        for name, p in params:
            top = name.split(".")[0]
            h = hashlib.sha256()
            a = p.detach().to("cpu").contiguous().float().numpy()
            h.update(a.tobytes())
            outer.setdefault(top, []).append(f"{name}:{tuple(p.shape)}:{h.hexdigest()[:16]}")
        global_h = hashlib.sha256()
        for name, p in params:
            a = p.detach().to("cpu").contiguous().float().numpy()
            global_h.update(name.encode())
            global_h.update(a.tobytes())
        top_digest = {
            k: _sha_bytes("".join(sorted(v)).encode()) for k, v in sorted(outer.items())
        }
        return {
            "n_params": sum(p.numel() for _, p in params),
            "global_sha": global_h.hexdigest()[:16],
            "top_level_sha": top_digest,
            "first_params": {
                n: _sha_bytes(p.detach().to("cpu").contiguous().float().numpy().tobytes())
                for n, p in params[:3]
            },
        }

    def _write(payload):
        tmp = _OUT + ".tmp"
        with open(tmp, "w") as fh:
            json.dump(payload, fh, indent=1, sort_keys=True, default=str)
        os.replace(tmp, _OUT)

    _record()
