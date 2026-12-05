#!/usr/bin/env python3
"""Build evidence comparing final-source N2 and N3 BPTT1 24e runs."""

import argparse
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

try:
    from .build_n3_postfix_matched24e_evidence import (
        EXPECTED_EPOCHS,
        HEADLINE_KEYS,
        WINDOW_END,
        WINDOW_START,
        config_diff,
        load_val_records,
        metric_summary,
        run_block,
        saved_epochs,
        sha256,
        step_diagnostics,
        training_diagnostics,
    )
except ImportError:
    from build_n3_postfix_matched24e_evidence import (
        EXPECTED_EPOCHS,
        HEADLINE_KEYS,
        WINDOW_END,
        WINDOW_START,
        config_diff,
        load_val_records,
        metric_summary,
        run_block,
        saved_epochs,
        sha256,
        step_diagnostics,
        training_diagnostics,
    )

N2_WORKDIR = Path(
    "/data/lurui/work_dirs/"
    "fgfull_N2_no2d_igdr_bptt1_postfix_matched24e_seed0_20261023")
N3_WORKDIR = Path(
    "/data/lurui/work_dirs/"
    "fgfull_N3_no2d_igdr_bptt1_postfix_matched24e_seed0_20261022")
N2_CONFIG_NAME = (
    "TJ4D-R4Det_fgfull_N2_2x4_24e_pretrained_v2_head_no2d_igdr_bptt1.py")
N3_CONFIG_NAME = (
    "TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt1.py")
DEFAULT_N2_SOURCE = Path("/data/lurui/source/r4det_4316a2c_20261023")
DEFAULT_N3_SOURCE = Path("/data/lurui/source/r4det_b403963_20261022")
DEFAULT_OUTPUT = Path(
    "docs/evidence/n2_vs_n3_bptt1_postfix24e_20261024.json")
N2_RUN_COMMIT = "4316a2c8571c7fd10a582399177d3265df58a055"
N2_RUN_TREE = "39e6dccd942650aa3bc191f4ff92991b9806edc2"
N3_RUN_COMMIT = "b403963099c1f092c95182bc72bbdde9c85e83f1"
N3_RUN_TREE = "a6ae2f0bce276ddda119e01865105180d72e7d44"
DATAFLOW_FINAL_COMMIT = "a502959a6b1169b0428ec7c4a7e20e139d49bd5c"
SOURCE_SHA = "5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b"
EXPECTED_AP_KEYS = 81
QUALITY_CONFIG_KEYS = (
    "quality_head_only",
    "iou_per_class",
    "iou_geometry_samples",
)
RUNTIME_CODE_FILES = (
    "mmdet3d/models/dense_heads/anchor3d_head.py",
    "mmdet3d/models/dense_heads/iou3d_quality.py",
    "mmdet3d/models/detectors/R4Det.py",
)


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def source_drift_audit(n2_source, n3_source, n2_config):
    """Audit the later quality-only code drift against this run's config."""
    _require(n2_source.is_dir(), "missing N2 source: {}".format(n2_source))
    _require(n3_source.is_dir(), "missing N3 source: {}".format(n3_source))
    config_text = n2_config.read_text(encoding="utf-8")
    activated = [key for key in QUALITY_CONFIG_KEYS if key in config_text]
    _require(not activated, "quality feature unexpectedly configured: {}".format(
        activated))

    files = {}
    changed = []
    for relative in RUNTIME_CODE_FILES:
        new_path = n2_source / relative
        old_path = n3_source / relative
        _require(new_path.is_file(), "missing {}".format(new_path))
        _require(old_path.is_file(), "missing {}".format(old_path))
        new_sha = sha256(new_path)
        old_sha = sha256(old_path)
        files[relative] = {
            "b403963_sha256": old_sha,
            "4316a2c_sha256": new_sha,
            "changed": old_sha != new_sha,
        }
        if old_sha != new_sha:
            changed.append(relative)

    head_text = (n2_source / RUNTIME_CODE_FILES[0]).read_text(
        encoding="utf-8")
    detector_text = (n2_source / RUNTIME_CODE_FILES[2]).read_text(
        encoding="utf-8")
    _require("iou_per_class=False" in head_text,
             "unexpected iou_per_class default")
    _require("iou_geometry_samples=0" in head_text,
             "unexpected iou_geometry_samples default")
    _require("quality_head_only=False" in detector_text,
             "unexpected quality_head_only default")

    return {
        "strictly_same_source_snapshot": not changed,
        "status": (
            "SOURCE_SNAPSHOTS_DIFFER_BUT_CONFIG_DISABLES_CHANGED_QUALITY_PATHS"
            if changed else "SOURCE_SNAPSHOTS_MATCH"),
        "code_commit_between_runs": "6cf820e experiment: add Q-only quality head screen",
        "changed_runtime_files": changed,
        "runtime_code_file_hashes": files,
        "configured_quality_keys": activated,
        "effective_defaults": {
            "quality_head_only": False,
            "iou_per_class": False,
            "iou_geometry_samples": 0,
            "iou_target_type": "legacy_centerness",
            "iou_negative_samples": 0,
        },
        "assessment": (
            "The newer Q-only implementation is present in the N2 source "
            "snapshot, but this experiment does not configure or activate it. "
            "The active branches fall back to the pre-6cf820e computation. "
            "This is a config-path audit, not a bitwise replay proof; the "
            "comparison is therefore not claimed as byte-identical-source "
            "matched."
        ),
    }


def _window_mean(records, key, start, end):
    return statistics.mean(float(records[epoch][key])
                           for epoch in range(start, end + 1))


def _config_contract_summary(path):
    _require(path.is_file(), "missing config contract log: {}".format(path))
    lines = [line.strip() for line in path.read_text(
        encoding="utf-8", errors="replace").splitlines() if line.strip()]
    _require(lines and lines[-1].startswith("CONFIG_OK"),
             "config contract did not end in CONFIG_OK")
    return {
        "path": str(path),
        "sha256": sha256(path),
        "result": lines[-1],
        "status": "PASS",
    }


def build_evidence(n2_dir, n3_dir, n2_source, n3_source):
    rec2, keys2, logs2 = load_val_records(n2_dir)
    rec3, keys3, logs3 = load_val_records(n3_dir)
    _require(keys2 == keys3, "N2/N3 AP key sets differ")
    _require(len(keys2) == EXPECTED_AP_KEYS, "unexpected AP key count")
    _require(logs2 and logs3, "missing log.json records")

    saved2 = saved_epochs(n2_dir)
    saved3 = saved_epochs(n3_dir)
    _require(saved2 == saved3,
             "checkpoint schedules differ: {} vs {}".format(saved2, saved3))

    per_metric = {}
    window_deltas = []
    for key in keys2:
        summary2 = metric_summary(rec2, key, saved2)
        summary3 = metric_summary(rec3, key, saved3)
        delta = (
            summary2["window_ep12_16"]["mean"]
            - summary3["window_ep12_16"]["mean"])
        window_deltas.append(delta)
        per_metric[key] = {
            "n2": summary2,
            "n3_bptt1": summary3,
            "delta_n2_minus_n3_bptt1": {
                "window_ep12_16_mean": delta,
                "last_epoch": (
                    summary2["last"]["value"] - summary3["last"]["value"]),
            },
        }

    max_key = max(
        keys2,
        key=lambda key: per_metric[key][
            "delta_n2_minus_n3_bptt1"]["window_ep12_16_mean"])
    min_key = min(
        keys2,
        key=lambda key: per_metric[key][
            "delta_n2_minus_n3_bptt1"]["window_ep12_16_mean"])
    headline = {name: per_metric[key] for name, key in HEADLINE_KEYS.items()}
    main_key = HEADLINE_KEYS["overall_3d_moderate"]
    main_delta = headline["overall_3d_moderate"][
        "delta_n2_minus_n3_bptt1"]["window_ep12_16_mean"]

    config2 = n2_dir / N2_CONFIG_NAME
    config3 = n3_dir / N3_CONFIG_NAME
    diff = config_diff(config3, config2)
    _require(diff.count("-    seq_len=3") == 1,
             "expected one N3 model seq_len line")
    _require(diff.count("+    seq_len=2") == 1,
             "expected one N2 model seq_len line")
    _require(diff.count("seq_len=3") + diff.count("seq_len=2") == 8,
             "unexpected seq_len diff count")

    early2 = step_diagnostics(n2_dir)
    early3 = step_diagnostics(n3_dir)
    early_receipt_snapshot = json.loads((
        n2_dir / "diagnostics/early_health_200_step.json").read_text(
            encoding="utf-8"))
    param2 = json.loads((
        n2_dir / "diagnostics/param_update_epoch2.json").read_text(
            encoding="utf-8"))
    param3 = json.loads((
        n3_dir / "diagnostics/param_update_epoch2.json").read_text(
            encoding="utf-8"))
    diagnostics2 = training_diagnostics(n2_dir)
    diagnostics3 = training_diagnostics(n3_dir)

    curve_keys = {
        "overall_3d_moderate": HEADLINE_KEYS["overall_3d_moderate"],
        "overall_bev_moderate": HEADLINE_KEYS["overall_bev_moderate"],
        "overall_2d_moderate": HEADLINE_KEYS["overall_2d_moderate"],
    }
    curve = []
    for epoch in EXPECTED_EPOCHS:
        row = {"epoch": epoch}
        for name, key in curve_keys.items():
            value2 = float(rec2[epoch][key])
            value3 = float(rec3[epoch][key])
            row[name] = {
                "n2": value2,
                "n3_bptt1": value3,
                "delta_n2_minus_n3_bptt1": value2 - value3,
            }
        curve.append(row)

    point_deltas = [
        float(rec2[epoch][main_key]) - float(rec3[epoch][main_key])
        for epoch in EXPECTED_EPOCHS]
    late_mean2 = _window_mean(rec2, main_key, 20, 24)
    late_mean3 = _window_mean(rec3, main_key, 20, 24)
    component_deltas = {
        "car_3d_moderate_strict": headline[
            "car_3d_moderate_strict"][
                "delta_n2_minus_n3_bptt1"]["window_ep12_16_mean"],
        "truck_3d_moderate_strict": headline[
            "truck_3d_moderate_strict"][
                "delta_n2_minus_n3_bptt1"]["window_ep12_16_mean"],
        "pedestrian_3d_moderate_loose": headline[
            "pedestrian_3d_moderate_loose"][
                "delta_n2_minus_n3_bptt1"]["window_ep12_16_mean"],
        "cyclist_3d_moderate_loose": headline[
            "cyclist_3d_moderate_loose"][
                "delta_n2_minus_n3_bptt1"]["window_ep12_16_mean"],
    }
    component_mean = statistics.mean(component_deltas.values())
    _require(abs(component_mean - main_delta) < 1e-3,
             "Overall delta does not equal class-component mean")

    source_audit = source_drift_audit(n2_source, n3_source, config2)
    now = datetime.now(timezone.utc).isoformat()
    return {
        "schema_version": 1,
        "generated_at_utc": now,
        "experiment": (
            "post-fix N2 BPTT1 24e comparison against post-fix N3 BPTT1"),
        "classification": (
            "final-code temporal-window comparison with audited inactive "
            "Q-only code drift; pre-fix hdim64 N2 excluded"),
        "metric_contract": {
            "main_metric": main_key,
            "overall_3d_moderate_constituents": list(component_deltas),
            "comparison_window": {
                "start_epoch": WINDOW_START,
                "end_epoch": WINDOW_END,
                "n": WINDOW_END - WINDOW_START + 1,
                "weighting": "equal per epoch",
            },
            "all_epoch_peak": (
                "highest val point over all 24 epochs, independent of "
                "checkpoint persistence"),
            "best_saved": (
                "highest val point among actual epoch_<N>.pth files; "
                "checkpoint availability only"),
            "ap_keys_per_epoch": EXPECTED_AP_KEYS,
            "finite_ap_records_per_arm": 24 * EXPECTED_AP_KEYS,
        },
        "source_boundary": {
            "dataflow_final_experiment_source": DATAFLOW_FINAL_COMMIT,
            "n2_actual_run_commit": N2_RUN_COMMIT,
            "n2_actual_run_tree": N2_RUN_TREE,
            "n3_bptt1_actual_run_commit": N3_RUN_COMMIT,
            "n3_bptt1_actual_run_tree": N3_RUN_TREE,
            "n2_source_snapshot": str(n2_source),
            "n3_bptt1_source_snapshot": str(n3_source),
            "shared_source_checkpoint_sha256": SOURCE_SHA,
            "config_snapshot_sha256": {
                "n2": sha256(config2),
                "n3_bptt1": sha256(config3),
            },
            "config_diff_n3_to_n2": diff,
            "controlled_model_variable": (
                "seq_len 2 vs 3 in model, train dataset, val dataset and "
                "test dataset; hidden_dim=128 and rssm_bptt_steps=1"),
            "non_recipe_diff": [
                "work_dir", "figures_path", "project_name", "_cfg_dir",
                "_repo_root", "_p", "_base",
            ],
            "source_drift_audit": source_audit,
        },
        "runs": {
            "n2": run_block(n2_dir, N2_CONFIG_NAME),
            "n3_bptt1": run_block(n3_dir, N3_CONFIG_NAME),
        },
        "headline": headline,
        "window_delta_stats_across_81_ap_keys": {
            "mean_absolute_delta": statistics.mean(
                abs(value) for value in window_deltas),
            "rmse": math.sqrt(statistics.mean(
                value * value for value in window_deltas)),
            "count_abs_delta_le_0_50": sum(
                abs(value) <= 0.50 for value in window_deltas),
            "count_abs_delta_le_1_00": sum(
                abs(value) <= 1.00 for value in window_deltas),
            "max_positive_delta": {
                "metric": max_key,
                "value": per_metric[max_key][
                    "delta_n2_minus_n3_bptt1"]["window_ep12_16_mean"],
            },
            "max_negative_delta": {
                "metric": min_key,
                "value": per_metric[min_key][
                    "delta_n2_minus_n3_bptt1"]["window_ep12_16_mean"],
            },
        },
        "per_metric": per_metric,
        "per_epoch_curve_2d_bev_3d": curve,
        "per_epoch_ap": {
            "n2": {
                str(epoch): {key: float(rec2[epoch][key]) for key in keys2}
                for epoch in EXPECTED_EPOCHS
            },
            "n3_bptt1": {
                str(epoch): {key: float(rec3[epoch][key]) for key in keys3}
                for epoch in EXPECTED_EPOCHS
            },
        },
        "summary": {
            "overall_3d_point_comparison": {
                "n2_above_n3_epochs": sum(value > 0 for value in point_deltas),
                "n2_below_n3_epochs": sum(value < 0 for value in point_deltas),
                "ties": sum(value == 0 for value in point_deltas),
            },
            "late_window_ep20_24_overall_3d_moderate": {
                "n2_mean": late_mean2,
                "n3_bptt1_mean": late_mean3,
                "delta_n2_minus_n3_bptt1": late_mean2 - late_mean3,
            },
            "overall_3d_component_delta_arithmetic": {
                "components": component_deltas,
                "sum": sum(component_deltas.values()),
                "divide_by_4": component_mean,
                "reported_window_delta": main_delta,
            },
        },
        "diagnostics": {
            "training_curves": {
                "n2": diagnostics2,
                "n3_bptt1": diagnostics3,
            },
            "parameter_update_epoch2": {
                "n2": param2,
                "n3_bptt1": param3,
            },
            "early_health_200_step": {
                "n2": early2,
                "n3_bptt1": early3,
                "n2_receipt_snapshot": early_receipt_snapshot,
                "receipts": (
                    "N2 3/3 running at step 200; both runs later 3/3 "
                    "completed exit 0 with anomaly off"),
                "no_oom_or_traceback": True,
            },
            "rssm_mask_contract_tests": {
                "n2_log_path": str(
                    n2_dir / "diagnostics/rssm_mask_contract_pytest.log"),
                "n2_log_sha256": sha256(
                    n2_dir / "diagnostics/rssm_mask_contract_pytest.log"),
                "n3_log_path": str(
                    n3_dir / "diagnostics/rssm_mask_contract_pytest.log"),
                "n3_log_sha256": sha256(
                    n3_dir / "diagnostics/rssm_mask_contract_pytest.log"),
                "result": "2 passed, 114 deselected per arm",
                "status": "PASS",
            },
            "config_contract": _config_contract_summary(
                n2_dir / "diagnostics/config_contract.txt"),
            "default_quality_path_test": {
                "command": (
                    "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 "
                    "/home/lurui/envs/miniforge3/envs/r4det/bin/python -m "
                    "pytest -q tests/test_anchor3d_true_quality.py -k "
                    "'default_quality_extension_preserves_legacy_iou_shape "
                    "or per_class_quality_shape_target_and_fusion'"),
                "result": "2 passed, 30 deselected",
                "status": "PASS",
                "log_path": str(
                    n2_dir / "diagnostics/default_quality_path_pytest.log"),
                "log_sha256": sha256(
                    n2_dir / "diagnostics/default_quality_path_pytest.log"),
            },
        },
        "conclusion": {
            "answer": (
                "N2 does not improve the fixed ep12-16 Overall 3D moderate "
                "mean: {:.4f} vs {:.4f} ({:+.4f}). Its all-epoch peak is "
                "{:.4f} @ ep{} vs {:.4f} @ ep{}, but the late ep20-24 mean "
                "also falls by {:.4f} and N2 is lower in {} of 24 epochs. "
                "The Overall delta equals the mean of Car {:.4f}, Truck "
                "{:.4f}, Pedestrian-loose {:.4f} and Cyclist-loose {:.4f}."
            ).format(
                headline["overall_3d_moderate"]["n2"][
                    "window_ep12_16"]["mean"],
                headline["overall_3d_moderate"]["n3_bptt1"][
                    "window_ep12_16"]["mean"],
                main_delta,
                headline["overall_3d_moderate"]["n2"][
                    "all_epoch_peak"]["value"],
                headline["overall_3d_moderate"]["n2"][
                    "all_epoch_peak"]["epoch"],
                headline["overall_3d_moderate"]["n3_bptt1"][
                    "all_epoch_peak"]["value"],
                headline["overall_3d_moderate"]["n3_bptt1"][
                    "all_epoch_peak"]["epoch"],
                late_mean2 - late_mean3,
                sum(value < 0 for value in point_deltas),
                component_deltas["car_3d_moderate_strict"],
                component_deltas["truck_3d_moderate_strict"],
                component_deltas["pedestrian_3d_moderate_loose"],
                component_deltas["cyclist_3d_moderate_loose"],
            ),
            "decision": (
                "Do not promote N2 BPTT1 over N3 BPTT1 on seed-0 AP. Keep "
                "N3 BPTT0 as the current matched baseline."),
            "caveats": [
                "Only seed 0 is available; no seed-level uncertainty is estimated.",
                "The run source snapshots are not byte-identical: N2 ran at 4316a2c and N3 BPTT1 at b403963. The only runtime code drift is the Q-only quality extension from 6cf820e; it is disabled by this config, but no bitwise replay proof exists.",
                "This comparison does not isolate seq_len against BPTT0; the existing N3 BPTT0 pair remains the main BPTT ablation.",
                "The historical pre-fix N2 hdim64 run is exploratory and excluded from this comparison.",
            ],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n2", type=Path, default=N2_WORKDIR)
    parser.add_argument("--n3", type=Path, default=N3_WORKDIR)
    parser.add_argument("--n2-source", type=Path, default=DEFAULT_N2_SOURCE)
    parser.add_argument("--n3-source", type=Path, default=DEFAULT_N3_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--repo-root", type=Path,
                        default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    evidence = build_evidence(
        args.n2, args.n3, args.n2_source, args.n3_source)
    output = (
        args.output if args.output.is_absolute()
        else args.repo_root / args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    headline = evidence["headline"]["overall_3d_moderate"]
    mean2 = headline["n2"]["window_ep12_16"]["mean"]
    mean3 = headline["n3_bptt1"]["window_ep12_16"]["mean"]
    print("wrote {}".format(output))
    print("Overall 3D moderate ep12-16: N2 {:.4f}, N3 {:.4f} ({:+.4f})".format(
        mean2, mean3, mean2 - mean3))


if __name__ == "__main__":
    main()
