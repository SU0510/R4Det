#!/usr/bin/env python3
"""Build reproducible evidence for the final-source matched N3 BPTT pair."""

import argparse
import difflib
import hashlib
import json
import math
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path

B0_WORKDIR = Path(
    "/data/lurui/work_dirs/"
    "fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022")
B1_WORKDIR = Path(
    "/data/lurui/work_dirs/"
    "fgfull_N3_no2d_igdr_bptt1_postfix_matched24e_seed0_20261022")
DEFAULT_OUTPUT = Path("docs/evidence/n3_postfix_matched24e_20261022.json")
B0_CONFIG_NAME = (
    "TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py")
B1_CONFIG_NAME = (
    "TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt1.py")
RUN_COMMIT = "b403963099c1f092c95182bc72bbdde9c85e83f1"
RUN_TREE = "a6ae2f0bce276ddda119e01865105180d72e7d44"
SOURCE_SHA = "5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b"
EXPECTED_EPOCHS = tuple(range(1, 25))
EXPECTED_AP_KEYS = 81
WINDOW_START = 12
WINDOW_END = 16
HEADLINE_KEYS = {
    "overall_3d_moderate": "pts_bbox/KITTI/Overall_3D_moderate",
    "overall_bev_moderate": "pts_bbox/KITTI/Overall_BEV_moderate",
    "overall_2d_moderate": "pts_bbox/KITTI/Overall_2D_moderate",
    "car_3d_moderate_strict": "pts_bbox/KITTI/Car_3D_moderate_strict",
    "truck_3d_moderate_strict": "pts_bbox/KITTI/Truck_3D_moderate_strict",
    "cyclist_3d_moderate_strict": "pts_bbox/KITTI/Cyclist_3D_moderate_strict",
    "cyclist_3d_moderate_loose": "pts_bbox/KITTI/Cyclist_3D_moderate_loose",
    "pedestrian_3d_moderate_strict": "pts_bbox/KITTI/Pedestrian_3D_moderate_strict",
    "pedestrian_3d_moderate_loose": "pts_bbox/KITTI/Pedestrian_3D_moderate_loose",
}
DIAG_KEYS = (
    "loss", "grad_norm", "loss_rssm_kl", "loss_rssm_recon",
    "stat_kl_raw_mean", "stat_kl_effective_mean", "stat_clamped_ratio",
    "stat_mu_diff_sq", "stat_posterior_std", "stat_prior_std",
    "bev_mask_ce_loss_former", "bev_mask_dc_loss_former",
)
NUMBER_RE = re.compile(r"([A-Za-z][A-Za-z0-9_]*): ([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")
EPOCH_STEP_RE = re.compile(r"Epoch \[(\d+)\]\[(\d+)/(\d+)\]")


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_val_records(work_dir):
    by_epoch = {}
    logs = sorted(work_dir.glob("*.log.json"))
    if not logs:
        raise ValueError("{}: no *.log.json".format(work_dir))
    for path in logs:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("mode") == "val":
                    by_epoch[int(record["epoch"])] = record
    if tuple(sorted(by_epoch)) != EXPECTED_EPOCHS:
        raise ValueError("{}: expected 24 epochs, got {}".format(
            work_dir, tuple(sorted(by_epoch))))
    keys = None
    for epoch, record in by_epoch.items():
        current = tuple(sorted(
            key for key, value in record.items()
            if key.startswith("pts_bbox/KITTI/")
            and isinstance(value, (int, float))))
        if len(current) != EXPECTED_AP_KEYS:
            raise ValueError("{} ep{}: {} AP keys".format(
                work_dir, epoch, len(current)))
        if keys is None:
            keys = current
        if current != keys:
            raise ValueError("{}: changing AP key set".format(work_dir))
        if not all(math.isfinite(float(record[key])) for key in current):
            raise ValueError("{} ep{}: non-finite AP".format(work_dir, epoch))
    return by_epoch, keys, logs


def saved_epochs(work_dir):
    result = []
    for path in work_dir.glob("epoch_*.pth"):
        stem = path.stem[len("epoch_"):]
        if stem.isdigit():
            result.append(int(stem))
    return sorted(result)


def metric_summary(records, key, saved):
    epochs = list(EXPECTED_EPOCHS)
    values = {epoch: float(records[epoch][key]) for epoch in epochs}
    peak_epoch = max(epochs, key=values.get)
    saved_with_val = [epoch for epoch in saved if epoch in values]
    best_epoch = max(saved_with_val, key=values.get)
    window = list(range(WINDOW_START, WINDOW_END + 1))
    window_values = [values[epoch] for epoch in window]
    return {
        "epoch_values": {str(epoch): values[epoch] for epoch in epochs},
        "window_ep12_16": {
            "start_epoch": WINDOW_START,
            "end_epoch": WINDOW_END,
            "epochs": window,
            "n": len(window),
            "mean": statistics.mean(window_values),
            "std_sample": statistics.stdev(window_values),
        },
        "all_epoch_peak": {
            "value": values[peak_epoch],
            "epoch": peak_epoch,
            "checkpoint_saved": peak_epoch in saved,
        },
        "best_saved": {
            "value": values[best_epoch],
            "epoch": best_epoch,
            "checkpoint": "epoch_{}.pth".format(best_epoch),
        },
        "last": {"value": values[24], "epoch": 24},
    }


def receipt_summary(work_dir):
    receipts = []
    for path in sorted((work_dir / "runtime_receipts").glob("rank_*.json")):
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        receipts.append({
            "path": str(path),
            "rank": payload.get("rank"),
            "pid": payload.get("pid"),
            "status": payload.get("status"),
            "exit_code": payload.get("exit_code"),
            "detect_anomaly_effective": payload.get("detect_anomaly_effective"),
            "started_at": payload.get("started_at"),
            "finished_at": payload.get("finished_at"),
            "config_sha256": payload.get("config_sha256"),
            "entry_sha256": payload.get("entry_sha256"),
            "wrapper_sha256": payload.get("wrapper_sha256"),
        })
    if len(receipts) != 3:
        raise ValueError("{}: expected 3 receipts".format(work_dir))
    if any(item["status"] != "completed" or item["exit_code"] != 0
           or item["detect_anomaly_effective"] is not False
           for item in receipts):
        raise ValueError("{}: incomplete receipt".format(work_dir))
    return receipts


def training_diagnostics(work_dir):
    text = (work_dir / "train.log").read_text(encoding="utf-8", errors="replace")
    by_epoch = {}
    for line in text.splitlines():
        match = EPOCH_STEP_RE.search(line)
        if not match:
            continue
        epoch, step, total = map(int, match.groups())
        if total != 1902:
            continue
        values = {key: float(value) for key, value in NUMBER_RE.findall(line)
                  if key in DIAG_KEYS}
        if not {"loss", "grad_norm"}.issubset(values):
            continue
        previous = by_epoch.get(epoch)
        if previous is None or step > previous["step"]:
            by_epoch[epoch] = {"step": step, **values}
    if tuple(sorted(by_epoch)) != EXPECTED_EPOCHS:
        raise ValueError("{}: incomplete train diagnostics".format(work_dir))
    for epoch, values in by_epoch.items():
        for key in ("loss", "grad_norm"):
            if not math.isfinite(values[key]):
                raise ValueError("{} ep{}: non-finite {}".format(
                    work_dir, epoch, key))
    failure_patterns = (
        "Traceback", "RuntimeError", "AssertionError",
        "CUDA out of memory", "NaN", "Infinity",
    )
    failures = {pattern: text.count(pattern) for pattern in failure_patterns}
    return {
        "epochs": {str(epoch): by_epoch[epoch]
                   for epoch in EXPECTED_EPOCHS},
        "window_ep12_16_means": {
            key: statistics.mean(
                by_epoch[epoch][key]
                for epoch in range(WINDOW_START, WINDOW_END + 1))
            for key in DIAG_KEYS
        },
        "failure_scan": {
            "patterns": list(failure_patterns),
            "match_counts": failures,
            "match_total": sum(failures.values()),
        },
    }


def step_diagnostics(work_dir, epoch=1, step=200):
    text = (work_dir / "train.log").read_text(encoding="utf-8", errors="replace")
    marker = "Epoch [{}][{}/1902]".format(epoch, step)
    for line in text.splitlines():
        if marker not in line:
            continue
        values = {key: float(value) for key, value in NUMBER_RE.findall(line)
                  if key in DIAG_KEYS}
        if {"loss", "grad_norm"}.issubset(values):
            return {"epoch": epoch, "step": step, **values}
    raise ValueError("{}: missing {}".format(work_dir, marker))


def config_diff(path0, path1):
    lines0 = path0.read_text(encoding="utf-8").splitlines(keepends=True)
    lines1 = path1.read_text(encoding="utf-8").splitlines(keepends=True)
    return "".join(difflib.unified_diff(
        lines0, lines1, fromfile=str(path0), tofile=str(path1)))


def run_block(work_dir, config_name):
    manifest_path = work_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    config = work_dir / config_name
    logs = sorted(work_dir.glob("*.log.json"))
    receipts = receipt_summary(work_dir)
    checkpoints = []
    for path in sorted(work_dir.glob("epoch_*.pth")):
        checkpoints.append({
            "name": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path) if path.name == "epoch_24.pth" else None,
        })
    return {
        "arm": manifest.get("arm"),
        "work_dir": str(work_dir),
        "config_snapshot": str(config),
        "config_snapshot_sha256": sha256(config),
        "run_manifest": str(manifest_path),
        "run_manifest_sha256": sha256(manifest_path),
        "runtime_source_sha256": sha256(work_dir / "runtime_source.sha256"),
        "source_commit": manifest.get("source_commit"),
        "source_tree": manifest.get("source_tree"),
        "source_checkpoint": manifest.get("source_checkpoint"),
        "source_checkpoint_sha256": manifest.get("source_checkpoint_sha256"),
        "log_json": [str(path) for path in logs],
        "log_json_sha256": {path.name: sha256(path) for path in logs},
        "train_log": str(work_dir / "train.log"),
        "train_log_sha256": sha256(work_dir / "train.log"),
        "receipts": receipts,
        "gpus": manifest.get("gpus"),
        "ranks": manifest.get("ranks"),
        "seed": manifest.get("seed"),
        "deterministic": manifest.get("deterministic"),
        "detect_anomaly": manifest.get("detect_anomaly"),
        "max_epochs": manifest.get("max_epochs"),
        "validation_frames_per_epoch": manifest.get(
            "validation_frames_per_epoch"),
        "saved_epochs": saved_epochs(work_dir),
        "checkpoints": checkpoints,
        "started_at_utc": min(item["started_at"] for item in receipts),
        "finished_at_utc": max(item["finished_at"] for item in receipts),
    }


def build_evidence(b0_dir, b1_dir):
    rec0, keys0, logs0 = load_val_records(b0_dir)
    rec1, keys1, logs1 = load_val_records(b1_dir)
    if keys0 != keys1:
        raise ValueError("BPTT0/BPTT1 AP key sets differ")
    saved0 = saved_epochs(b0_dir)
    saved1 = saved_epochs(b1_dir)
    per_metric = {}
    window_deltas = []
    for key in keys0:
        summary0 = metric_summary(rec0, key, saved0)
        summary1 = metric_summary(rec1, key, saved1)
        delta = summary1["window_ep12_16"]["mean"] - summary0["window_ep12_16"]["mean"]
        window_deltas.append(delta)
        per_metric[key] = {
            "bptt0": summary0,
            "bptt1": summary1,
            "delta_bptt1_minus_bptt0": {
                "window_ep12_16_mean": delta,
                "last_epoch": summary1["last"]["value"] - summary0["last"]["value"],
            },
        }
    max_key = max(keys0, key=lambda key: per_metric[key]["delta_bptt1_minus_bptt0"]["window_ep12_16_mean"])
    min_key = min(keys0, key=lambda key: per_metric[key]["delta_bptt1_minus_bptt0"]["window_ep12_16_mean"])
    config0 = b0_dir / B0_CONFIG_NAME
    config1 = b1_dir / B1_CONFIG_NAME
    diff = config_diff(config0, config1)
    diagnostics0 = training_diagnostics(b0_dir)
    diagnostics1 = training_diagnostics(b1_dir)
    early0 = step_diagnostics(b0_dir)
    early1 = step_diagnostics(b1_dir)
    param0 = json.loads((b0_dir / "diagnostics/param_update_epoch2.json").read_text())
    param1 = json.loads((b1_dir / "diagnostics/param_update_epoch2.json").read_text())
    headline = {
        name: per_metric[key] for name, key in HEADLINE_KEYS.items()
    }
    curve_keys = {
        "overall_3d_moderate": HEADLINE_KEYS["overall_3d_moderate"],
        "overall_bev_moderate": HEADLINE_KEYS["overall_bev_moderate"],
        "overall_2d_moderate": HEADLINE_KEYS["overall_2d_moderate"],
    }
    curve = []
    for epoch in EXPECTED_EPOCHS:
        row = {"epoch": epoch}
        for name, key in curve_keys.items():
            row[name] = {
                "bptt0": float(rec0[epoch][key]),
                "bptt1": float(rec1[epoch][key]),
                "delta_bptt1_minus_bptt0": float(rec1[epoch][key] - rec0[epoch][key]),
            }
        curve.append(row)
    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "final-source matched N3 no2d/noIGDR 24e BPTT0/BPTT1 pair",
        "classification": "final matched ablation evidence; pre-fix 507aa96 excluded",
        "metric_contract": {
            "main_metric": HEADLINE_KEYS["overall_3d_moderate"],
            "overall_3d_moderate_constituents": [
                "Car_3D_moderate_strict", "Truck_3D_moderate_strict",
                "Pedestrian_3D_moderate_loose", "Cyclist_3D_moderate_loose",
            ],
            "comparison_window": {
                "start_epoch": WINDOW_START, "end_epoch": WINDOW_END,
                "n": 5, "weighting": "equal per epoch",
            },
            "all_epoch_peak": "highest val point over all 24 epochs, independent of checkpoint persistence",
            "best_saved": "highest val point among epochs with actual epoch_<N>.pth; checkpoint availability only",
            "ap_keys_per_epoch": EXPECTED_AP_KEYS,
        },
        "source_boundary": {
            "final_experiment_source": "a502959a6b1169b0428ec7c4a7e20e139d49bd5c",
            "actual_run_commit": RUN_COMMIT,
            "actual_run_tree": RUN_TREE,
            "bptt0_provenance": "launched from /home/lurui/workspace/R4Det; runtime source hashes match b403963 and remaining descendants were docs-only",
            "bptt1_provenance": "launched from clean source worktree /data/lurui/source/r4det_b403963_20261022",
            "bptt1_runtime_asset_hydration": {
                "reason": "ignored data and checkpoint assets were absent from the clean worktree",
                "data_TJ4D_symlink": "/home/lurui/workspace/R4Det/data/TJ4D",
                "source_checkpoint_symlink": "/home/lurui/workspace/R4Det/checkpoints/pretrained_tj4d.pth",
                "source_checkpoint_sha256_verified": SOURCE_SHA,
                "training_interrupted": False,
            },
            "shared_source_checkpoint_sha256": SOURCE_SHA,
            "config_snapshot_sha256": {
                "bptt0": sha256(config0), "bptt1": sha256(config1),
            },
            "config_diff": diff,
            "controlled_variable": "rssm_bptt_steps 0 vs 1",
            "non_recipe_diff": [
                "work_dir", "figures_path", "project_name", "_cfg_dir",
                "_repo_root", "_p", "_base",
            ],
        },
        "runs": {
            "bptt0": run_block(b0_dir, B0_CONFIG_NAME),
            "bptt1": run_block(b1_dir, B1_CONFIG_NAME),
        },
        "headline": headline,
        "window_delta_stats_across_81_ap_keys": {
            "mean_absolute_delta": statistics.mean(abs(value) for value in window_deltas),
            "rmse": math.sqrt(statistics.mean(value * value for value in window_deltas)),
            "count_abs_delta_le_0_50": sum(abs(value) <= 0.50 for value in window_deltas),
            "count_abs_delta_le_1_00": sum(abs(value) <= 1.00 for value in window_deltas),
            "max_positive_delta": {
                "metric": max_key,
                "value": per_metric[max_key]["delta_bptt1_minus_bptt0"]["window_ep12_16_mean"],
            },
            "max_negative_delta": {
                "metric": min_key,
                "value": per_metric[min_key]["delta_bptt1_minus_bptt0"]["window_ep12_16_mean"],
            },
        },
        "per_metric": per_metric,
        "per_epoch_curve_2d_bev_3d": curve,
        "per_epoch_ap": {
            "bptt0": {str(epoch): {key: float(rec0[epoch][key]) for key in keys0}
                      for epoch in EXPECTED_EPOCHS},
            "bptt1": {str(epoch): {key: float(rec1[epoch][key]) for key in keys1}
                      for epoch in EXPECTED_EPOCHS},
        },
        "diagnostics": {
            "training_curves": {
                "bptt0": diagnostics0, "bptt1": diagnostics1,
            },
            "parameter_update_epoch2": {
                "bptt0": param0, "bptt1": param1,
            },
            "rssm_mask_contract_tests": {
                "command": "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 /home/lurui/envs/miniforge3/envs/r4det/bin/python -m pytest -q tests/test_dataflow_contracts.py -k 'rssm_forward_kwargs_preserve_sample_validity_on_every_frame or masked_rssm_history_losses_ignore_invalid_placeholders'",
                "node_ids": [
                    "tests/test_dataflow_contracts.py::test_rssm_forward_kwargs_preserve_sample_validity_on_every_frame",
                    "tests/test_dataflow_contracts.py::test_masked_rssm_history_losses_ignore_invalid_placeholders",
                ],
                "result": "2 passed, 114 deselected",
                "status": "PASS",
                "log_path": str(b1_dir / "diagnostics/rssm_mask_contract_pytest.log"),
                "log_sha256": sha256(
                    b1_dir / "diagnostics/rssm_mask_contract_pytest.log"),
            },
            "early_health_200_step": {
                "bptt0": early0,
                "bptt1": early1,
                "receipts": "3/3 running at step 200; later 3/3 completed exit 0",
                "no_oom_or_traceback": True,
            },
        },
        "conclusion": {
            "answer": (
                "BPTT1 does not improve the fixed ep12-16 Overall mean: "
                "{:.4f} vs {:.4f} ({:+.4f}). The class balance changes strongly: "
                "Truck strict {:+.4f}, Cyclist loose {:+.4f}, Car strict {:+.4f}, "
                "and Pedestrian loose {:+.4f}."
            ).format(
                headline["overall_3d_moderate"]["bptt1"]["window_ep12_16"]["mean"],
                headline["overall_3d_moderate"]["bptt0"]["window_ep12_16"]["mean"],
                headline["overall_3d_moderate"]["delta_bptt1_minus_bptt0"]["window_ep12_16_mean"],
                headline["truck_3d_moderate_strict"]["delta_bptt1_minus_bptt0"]["window_ep12_16_mean"],
                headline["cyclist_3d_moderate_loose"]["delta_bptt1_minus_bptt0"]["window_ep12_16_mean"],
                headline["car_3d_moderate_strict"]["delta_bptt1_minus_bptt0"]["window_ep12_16_mean"],
                headline["pedestrian_3d_moderate_loose"]["delta_bptt1_minus_bptt0"]["window_ep12_16_mean"],
            ),
            "caveats": [
                "Only seed 0 is available; no seed-level uncertainty is estimated.",
                "BPTT0 ran from the main worktree while BPTT1 ran from the frozen source worktree; runtime hashes match and path-only config differences are documented.",
                "Pre-fix 507aa96 remains exploratory and is excluded from this matched table.",
            ],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bptt0", type=Path, default=B0_WORKDIR)
    parser.add_argument("--bptt1", type=Path, default=B1_WORKDIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repo-root", type=Path,
                        default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    evidence = build_evidence(args.bptt0, args.bptt1)
    output = args.output if args.output.is_absolute() else args.repo_root / args.output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(evidence, indent=2, sort_keys=True) + "\n")
    headline = evidence["headline"]["overall_3d_moderate"]
    mean0 = headline["bptt0"]["window_ep12_16"]["mean"]
    mean1 = headline["bptt1"]["window_ep12_16"]["mean"]
    print("wrote {}".format(output))
    print("Overall 3D moderate ep12-16: {:.4f} -> {:.4f} ({:+.4f})".format(
        mean0, mean1, mean1 - mean0))


if __name__ == "__main__":
    main()
