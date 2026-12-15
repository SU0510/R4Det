#!/usr/bin/env python
"""Fail-closed contract audit for the three ep1 isolation probes (section 104.19).

Each probe must be the known-good ``gpmsf_seed0`` recipe (bs2 +
GradientCumulativeOptimizerHook cumulative_iters=2, dense GP-MSF, BPTT1,
pretrained init) with exactly the declared single-variable change(s), plus
evaluation-only bookkeeping (per-epoch saving, work dir, meta_info paths).
"""
import json
import sys
from pathlib import Path

from mmcv import Config

REPO = Path(__file__).resolve().parents[2]
REF = Path(
    "/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_gpmsf_seed0/"
    "TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf.py"
)
ALL_ON = Path(
    "/data/lurui/work_dirs/fgfull_N4_no2d_igdr_arch_gpmsf_active_bptt0_bs4_"
    "fromscratch_seed0/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_"
    "gpmsf_activecells_bptt0_bs4_fromscratch.py"
)
PROBE_ROOT = Path("/data/lurui/work_dirs/gpmsf_ep1_probes")
CFG_DIR = REPO / "me_rssm" / "configs"
PREFIX = "TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf_probe_ep1_"

PROBES = [
    dict(name="bs2_active_bptt0", active=True, bptt=0,
         expect_vs_ref={"model.rssm_bptt_steps",
                        "model.RCFusion.active_cells_only"}),
    dict(name="bs2_active_bptt1", active=True, bptt=1,
         expect_vs_ref={"model.RCFusion.active_cells_only"}),
    dict(name="bs2_dense_bptt0", active=False, bptt=0,
         expect_vs_ref={"model.rssm_bptt_steps"}),
]
BOOKKEEPING = {"checkpoint_config.interval", "work_dir",
               "meta_info.figures_path", "meta_info.project_name",
               "model.meta_info.figures_path", "model.meta_info.project_name"}
ALL_ON_EXTRA = {"data.samples_per_gpu", "optimizer_config.type",
                "optimizer_config.cumulative_iters"}


def flat(obj, prefix=""):
    out = {}
    if hasattr(obj, "items"):
        for key, value in obj.items():
            out.update(flat(value, f"{prefix}{key}."))
    else:
        out[prefix[:-1]] = obj
    return out


def ignored(key):
    return key.startswith("_") or key in {"gpu_ids", "_base_"}


def diff(a, b):
    keys = {k for k in set(a) | set(b) if not ignored(k)}
    return {k for k in keys if a.get(k, "<absent>") != b.get(k, "<absent>")}


def main():
    ref = flat(Config.fromfile(str(REF)))
    all_on = flat(Config.fromfile(str(ALL_ON)))
    receipt = {"reference": str(REF), "all_on": str(ALL_ON), "probes": []}
    failures = []
    for spec in PROBES:
        cfg_path = CFG_DIR / f"{PREFIX}{spec['name']}.py"
        cfg = Config.fromfile(str(cfg_path))
        work_dir = str(PROBE_ROOT / spec["name"])
        checks = {
            "samples_per_gpu==2": cfg.data.samples_per_gpu == 2,
            "workers_per_gpu==2": cfg.data.workers_per_gpu == 2,
            "GA_hook": cfg.optimizer_config.type
            == "GradientCumulativeOptimizerHook",
            "cumulative_iters==2": cfg.optimizer_config.get("cumulative_iters")
            == 2,
            "fusion_type": cfg.model.RCFusion.type
            == "GeometryPairedMultiScaleFusion",
            "require_geo": cfg.model.RCFusion.require_geo is True,
            "active_cells_only": bool(
                cfg.model.RCFusion.get("active_cells_only", False))
            == spec["active"],
            "rssm_bptt_steps": int(cfg.model.get("rssm_bptt_steps", 1))
            == spec["bptt"],
            "pretrained_init": str(cfg.load_from).endswith(
                "checkpoints/pretrained_tj4d.pth"),
            "no_resume": cfg.get("resume_from") is None,
            "max_epochs==24": cfg.runner.max_epochs == 24,
            "ckpt_interval==1": cfg.checkpoint_config.interval == 1,
            "adamw_lr": cfg.optimizer.type == "AdamW"
            and abs(cfg.optimizer.lr - 0.00015) < 1e-12,
            "grad_clip35": cfg.optimizer_config.grad_clip.max_norm == 35,
            "work_dir": ("work_dir" not in cfg)
            or str(cfg.work_dir) == work_dir,
            "n4": cfg.model.temporal_fusion.get("seq_len", 4) == 4
            if isinstance(cfg.model.get("temporal_fusion"), dict) else True,
        }
        vs_ref = diff(ref, flat(cfg))
        expected_ref = spec["expect_vs_ref"] | BOOKKEEPING
        vs_all_on = diff(all_on, flat(cfg))
        expected_all_on = (spec["expect_vs_ref"] - {"model.RCFusion.active_cells_only",
                                                    "model.rssm_bptt_steps"}) \
            | {"model.RCFusion.active_cells_only", "model.rssm_bptt_steps"} \
            | BOOKKEEPING | ALL_ON_EXTRA
        checks["diff_vs_reference_exact"] = vs_ref <= expected_ref
        checks["diff_vs_all_on_exact"] = vs_all_on <= expected_all_on
        failed = [k for k, ok in checks.items() if not ok]
        receipt["probes"].append(dict(
            name=spec["name"], config=str(cfg_path), work_dir=work_dir,
            expected_active=spec["active"], expected_bptt=spec["bptt"],
            checks=checks, failed=failed,
            diff_vs_reference=sorted(vs_ref), diff_vs_all_on=sorted(vs_all_on),
            unexpected_vs_reference=sorted(vs_ref - expected_ref),
            unexpected_vs_all_on=sorted(vs_all_on - expected_all_on),
        ))
        failures += [f"{spec['name']}:{k}" for k in failed]
    out = REPO / "docs" / "gpmsf_ep1_probe_contract_20261014.json"
    out.write_text(json.dumps(receipt, indent=2) + "\n")
    for probe in receipt["probes"]:
        print(f"[{probe['name']}] failed={probe['failed']} "
              f"vs_ref={probe['diff_vs_reference']}")
    if failures:
        print("CONTRACT FAIL:", failures, file=sys.stderr)
        return 1
    print(f"CONTRACT PASS: {len(PROBES)} ep1 probes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
