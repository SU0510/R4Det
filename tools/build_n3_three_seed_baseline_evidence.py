#!/usr/bin/env python3
"""Build the N3/BPTT0 matched 24e three-seed paper baseline evidence.

This is a read-only aggregation of persisted logs, receipts and config
snapshots.  It does not train, evaluate, select a checkpoint or modify a run.
"""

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
        load_val_records,
        metric_summary,
        receipt_summary,
        saved_epochs,
        sha256,
        training_diagnostics,
    )
except ImportError:
    from build_n3_postfix_matched24e_evidence import (
        EXPECTED_EPOCHS,
        HEADLINE_KEYS,
        load_val_records,
        metric_summary,
        receipt_summary,
        saved_epochs,
        sha256,
        training_diagnostics,
    )


SEED_DIRS = {
    0: Path(
        "/data/lurui/work_dirs/"
        "fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022"),
    1: Path(
        "/data/lurui/work_dirs/"
        "fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed1_20261027"),
    2: Path(
        "/data/lurui/work_dirs/"
        "fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed2_20261028"),
}
CONFIG_NAME = (
    "TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py")
SOURCE_COMMIT = "b403963099c1f092c95182bc72bbdde9c85e83f1"
SOURCE_TREE = "a6ae2f0bce276ddda119e01865105180d72e7d44"
SOURCE_CONFIG_SHA256 = (
    "0c6b1799a6f4eebfcbc4a0585e92f458938e9399895177c1508406ad24ae9330")
EXPECTED_WINDOWS = {
    "ep12_16": {
        0: 38.54532,
        1: 38.07126,
        2: 36.96164,
    },
    "ep12_18": {
        0: 39.20834285714286,
        1: 37.60727142857143,
        2: 36.52108571428571,
    },
}
EXPECTED_PEAKS = {0: (42.1409, 9), 1: (40.0658, 9), 2: (39.3082, 7)}
DEFAULT_OUTPUT = Path(
    "docs/evidence/n3_three_seed_baseline_20261029.json")


def window_values(records, key, start, end):
    return {
        epoch: float(records[epoch][key])
        for epoch in range(start, end + 1)
    }


def aggregate(values):
    rounded = {str(seed): round(float(value), 6)
               for seed, value in sorted(values.items())}
    numeric = list(rounded.values())
    best_seed = min(rounded, key=lambda seed: (-rounded[seed], int(seed)))
    worst_seed = min(rounded, key=lambda seed: (rounded[seed], int(seed)))
    return {
        "n": len(numeric),
        "seeds": rounded,
        "mean": round(statistics.mean(numeric), 6),
        "std_sample": round(statistics.stdev(numeric), 6),
        "range": round(max(numeric) - min(numeric), 6),
        "best_seed": int(best_seed),
        "worst_seed": int(worst_seed),
    }


def window_summary(records_by_seed, key, start, end):
    return aggregate({
        seed: statistics.mean(window_values(records, key, start, end).values())
        for seed, records in records_by_seed.items()
    })


def validate_receipt_contract(work_dir, expected_seed):
    receipts = receipt_summary(work_dir)
    source_config_hashes = set()
    for item in receipts:
        path = Path(item["path"])
        with path.open(encoding="utf-8") as handle:
            payload = json.load(handle)
        argv = payload.get("argv_forwarded", [])
        if "--seed" not in argv:
            raise ValueError("{}: missing --seed".format(path))
        seed = int(argv[argv.index("--seed") + 1])
        if seed != expected_seed:
            raise ValueError("{}: seed {} != {}".format(
                path, seed, expected_seed))
        if "--deterministic" not in argv:
            raise ValueError("{}: missing --deterministic".format(path))
        if Path(payload.get("config", "")).name != CONFIG_NAME:
            raise ValueError("{}: unexpected config".format(path))
        source_config_hashes.add(payload.get("config_sha256"))
    if source_config_hashes != {SOURCE_CONFIG_SHA256}:
        raise ValueError("{}: source config hashes {}".format(
            work_dir, sorted(source_config_hashes)))
    return receipts


def run_provenance(work_dir, seed):
    config = work_dir / CONFIG_NAME
    logs = sorted(work_dir.glob("*.log.json"))
    receipts = validate_receipt_contract(work_dir, seed)
    checkpoints = []
    for path in sorted(work_dir.glob("epoch_*.pth")):
        checkpoints.append({
            "name": path.name,
            "size_bytes": path.stat().st_size,
            "sha256": sha256(path) if path.name == "epoch_24.pth" else None,
        })
    commit = (work_dir / "source_commit.txt").read_text(
        encoding="utf-8").strip()
    tree = (work_dir / "source_tree.txt").read_text(encoding="utf-8").strip()
    manifest = work_dir / "run_manifest.json"
    return {
        "seed": seed,
        "work_dir": str(work_dir),
        "source_commit": commit,
        "source_tree": tree,
        "source_config_sha256": SOURCE_CONFIG_SHA256,
        "config_snapshot": str(config),
        "config_snapshot_sha256": sha256(config),
        "run_manifest": str(manifest) if manifest.exists() else None,
        "run_manifest_sha256": sha256(manifest) if manifest.exists() else None,
        "runtime_source_sha256": str(work_dir / "runtime_source.sha256"),
        "runtime_source_sha256_file_sha256": sha256(
            work_dir / "runtime_source.sha256"),
        "log_json": [str(path) for path in logs],
        "log_json_sha256": {path.name: sha256(path) for path in logs},
        "train_log": str(work_dir / "train.log"),
        "train_log_sha256": sha256(work_dir / "train.log"),
        "controller_log": str(work_dir / "controller.log"),
        "controller_log_sha256": sha256(work_dir / "controller.log"),
        "started_at_utc": min(item["started_at"] for item in receipts),
        "finished_at_utc": max(item["finished_at"] for item in receipts),
        "saved_epochs": saved_epochs(work_dir),
        "checkpoints": checkpoints,
        "receipts": receipts,
    }


def assert_expected_overall(per_metric):
    key = HEADLINE_KEYS["overall_3d_moderate"]
    for window_name, expected in EXPECTED_WINDOWS.items():
        actual = per_metric[key][window_name]["seeds"]
        for seed, expected_value in expected.items():
            if abs(actual[str(seed)] - expected_value) > 5e-6:
                raise ValueError(
                    "seed{} {} Overall mismatch: {} != {}".format(
                        seed, window_name, actual[str(seed)], expected_value))
    for seed, (value, epoch) in EXPECTED_PEAKS.items():
        actual = per_metric[key]["seeds"][str(seed)]["all_epoch_peak"]
        if actual["value"] != value or actual["epoch"] != epoch:
            raise ValueError(
                "seed{} peak mismatch: {} != {}".format(
                    seed, actual, (value, epoch)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    for seed, default in SEED_DIRS.items():
        parser.add_argument("--seed{}".format(seed), type=Path, default=default)
    args = parser.parse_args()
    seed_dirs = {seed: getattr(args, "seed{}".format(seed))
                 for seed in SEED_DIRS}

    records_by_seed = {}
    keys_by_seed = {}
    logs_by_seed = {}
    for seed, work_dir in seed_dirs.items():
        records, keys, logs = load_val_records(work_dir)
        records_by_seed[seed] = records
        keys_by_seed[seed] = keys
        logs_by_seed[seed] = logs
        if tuple(records) != EXPECTED_EPOCHS:
            raise ValueError("seed{}: incomplete validation epochs".format(seed))
        if len(keys) != 81:
            raise ValueError("seed{}: expected 81 AP keys, got {}".format(
                seed, len(keys)))

    key_sets = list(keys_by_seed.values())
    if any(keys != key_sets[0] for keys in key_sets[1:]):
        raise ValueError("seed AP key sets differ")
    keys = key_sets[0]

    runs = {}
    diagnostics = {}
    for seed, work_dir in seed_dirs.items():
        runs[str(seed)] = run_provenance(work_dir, seed)
        diagnostics[str(seed)] = training_diagnostics(work_dir)
        if runs[str(seed)]["source_commit"] != SOURCE_COMMIT:
            raise ValueError("seed{}: source commit mismatch".format(seed))
        if runs[str(seed)]["source_tree"] != SOURCE_TREE:
            raise ValueError("seed{}: source tree mismatch".format(seed))
        if diagnostics[str(seed)]["failure_scan"]["match_total"] != 0:
            raise ValueError("seed{}: training failure markers".format(seed))

    per_metric = {}
    for key in keys:
        seed_summaries = {}
        window16 = {}
        window18 = {}
        for seed, records in records_by_seed.items():
            seed_summaries[str(seed)] = metric_summary(
                records, key, saved_epochs(seed_dirs[seed]))
            window16[seed] = statistics.mean(
                window_values(records, key, 12, 16).values())
            window18[seed] = statistics.mean(
                window_values(records, key, 12, 18).values())
        per_metric[key] = {
            "seeds": seed_summaries,
            "ep12_16": aggregate(window16),
            "ep12_18": aggregate(window18),
        }
    assert_expected_overall(per_metric)

    headline = {name: per_metric[key]
                for name, key in HEADLINE_KEYS.items()}
    curves = {}
    for name, key in HEADLINE_KEYS.items():
        curves[name] = {
            str(seed): {
                str(epoch): round(float(records[epoch][key]), 6)
                for epoch in EXPECTED_EPOCHS
            }
            for seed, records in records_by_seed.items()
        }

    overall = headline["overall_3d_moderate"]
    seed0_delta = {
        "overall_3d_moderate_ep12_16_seed1_minus_seed0": round(
            overall["ep12_16"]["seeds"]["1"]
            - overall["ep12_16"]["seeds"]["0"], 6),
        "overall_3d_moderate_ep12_16_seed2_minus_seed0": round(
            overall["ep12_16"]["seeds"]["2"]
            - overall["ep12_16"]["seeds"]["0"], 6),
        "overall_3d_moderate_ep12_18_seed1_minus_seed0": round(
            overall["ep12_18"]["seeds"]["1"]
            - overall["ep12_18"]["seeds"]["0"], 6),
        "overall_3d_moderate_ep12_18_seed2_minus_seed0": round(
            overall["ep12_18"]["seeds"]["2"]
            - overall["ep12_18"]["seeds"]["0"], 6),
    }

    all_ap_counts = {
        str(seed): {
            "records": len(records),
            "keys_per_record": len(keys),
            "finite_values": sum(
                math.isfinite(float(records[epoch][key]))
                for epoch in EXPECTED_EPOCHS for key in keys),
            "nonfinite_values": sum(
                not math.isfinite(float(records[epoch][key]))
                for epoch in EXPECTED_EPOCHS for key in keys),
        }
        for seed, records in records_by_seed.items()
    }
    for seed, counts in all_ap_counts.items():
        expected = len(EXPECTED_EPOCHS) * len(keys)
        if counts["finite_values"] != expected or counts["nonfinite_values"] != 0:
            raise ValueError("seed{}: invalid AP finite counts".format(seed))

    evidence = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "N3/BPTT0 postfix matched 24e three-seed paper baseline",
        "question": (
            "What are the complete seed0/seed1/seed2 summaries and the "
            "same-config run-to-run noise floor?"),
        "classification": (
            "paper baseline and seed-noise calibration; not a mechanism arm"),
        "metric_contract": {
            "primary_metric": HEADLINE_KEYS["overall_3d_moderate"],
            "overall_3d_moderate_constituents": [
                "Car_3D_moderate_strict",
                "Truck_3D_moderate_strict",
                "Pedestrian_3D_moderate_loose",
                "Cyclist_3D_moderate_loose",
            ],
            "primary_window": "ep12-16, equal epoch weight, n=5",
            "secondary_window": "ep12-18, equal epoch weight, n=7",
            "across_seed_std": "sample standard deviation, n=3",
            "all_epoch_peak": (
                "highest val point over ep1-24, independent of checkpoint "
                "persistence"),
            "best_saved": (
                "highest val among epoch_*.pth currently present on disk; "
                "checkpoint availability only"),
            "checkpoint_interval": 2,
            "expected_val_epochs": list(EXPECTED_EPOCHS),
            "expected_ap_keys_per_epoch": 81,
        },
        "source_boundary": {
            "source_commit": SOURCE_COMMIT,
            "source_tree": SOURCE_TREE,
            "source_config_sha256": SOURCE_CONFIG_SHA256,
            "config_snapshot_diff_note": (
                "Raw *.py snapshot hashes differ only because runtime-generated "
                "absolute work_dir/figures_path/tmp paths are embedded; all "
                "three receipts record the same source config SHA256."),
            "unique_variable": "seed 0 vs 1 vs 2",
        },
        "runs": runs,
        "receipts": {
            str(seed): runs[str(seed)]["receipts"] for seed in SEED_DIRS
        },
        "diagnostics": {
            "ap_finite_counts": all_ap_counts,
            "training": diagnostics,
            "run_compliance": {
                "all_three_receipts_completed_exit0_anomaly_off": True,
                "all_have_24_val_epochs": True,
                "all_have_81_finite_ap_keys_per_epoch": True,
                "all_training_failure_scans_zero": True,
            },
        },
        "headline": headline,
        "per_metric": per_metric,
        "curves_all_headline_metrics": curves,
        "seed0_pairwise_deltas": seed0_delta,
        "conclusion": {
            "overall_3d_moderate_ep12_16": overall["ep12_16"],
            "overall_3d_moderate_ep12_18": overall["ep12_18"],
            "paper_baseline_mean_pm_sample_std_ep12_16": (
                "{:.4f} +/- {:.4f}".format(
                    overall["ep12_16"]["mean"],
                    overall["ep12_16"]["std_sample"])),
            "interpretation": [
                "All three same-config baseline runs completed with finite AP.",
                "The three-seed table supersedes n=2 seed-noise estimates.",
                "Single-seed arm deltas smaller than the measured seed spread "
                "must not be promoted as stable mechanism gains.",
                "No arm is retained or rejected by this baseline evidence.",
                "Seed0 remains the preregistered paired reference for A11; "
                "the three-seed mean/std is context, not a replacement run.",
            ],
        },
        "usage_policy": {
            "paper_table": (
                "Report seed0/1/2 separately and the equal-seed mean +/- "
                "sample std; never select the best seed."),
            "arm_screening": (
                "Use the same-seed pair for an arm; use this three-seed "
                "distribution to interpret whether the effect clears noise."),
            "peak_policy": (
                "List per-seed peaks separately; do not average peaks into a "
                "synthetic curve."),
            "checkpoint_policy": (
                "best saved is not a performance ranking endpoint."),
            "a11_authorization": (
                "The frozen A11 seed0 run remains the first screen. Seed1/2 "
                "for A11 may start only after its AP and mechanism gates pass."),
        },
        "source_files": {
            "seed1_prereg": "docs/n3_seed_replicate_prereg_20261027.md",
            "seed2_prereg": "docs/n3_seed2_replicate_prereg_20261028.md",
            "seed1_evidence": "docs/evidence/n3_seed1_calibration_20261028.json",
            "builder": "tools/build_n3_three_seed_baseline_evidence.py",
            "log_json": {
                str(seed): [str(path) for path in logs_by_seed[seed]]
                for seed in SEED_DIRS
            },
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print("wrote {}".format(args.output))
    print("Overall 3D moderate ep12-16: {} +/- {}; range {}".format(
        overall["ep12_16"]["mean"],
        overall["ep12_16"]["std_sample"],
        overall["ep12_16"]["range"]))
    print("Overall 3D moderate ep12-18: {} +/- {}; range {}".format(
        overall["ep12_18"]["mean"],
        overall["ep12_18"]["std_sample"],
        overall["ep12_18"]["range"]))


if __name__ == "__main__":
    main()
