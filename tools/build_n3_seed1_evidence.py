#!/usr/bin/env python3
"""Build evidence for the N3/BPTT0 seed1-vs-seed0 calibration run."""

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
        run_block,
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
        run_block,
        saved_epochs,
        sha256,
        training_diagnostics,
    )

SEED0_DIR = Path(
    "/data/lurui/work_dirs/"
    "fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022")
SEED1_DIR = Path(
    "/data/lurui/work_dirs/"
    "fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed1_20261027")
CONFIG_NAME = (
    "TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py")
DEFAULT_OUTPUT = Path("docs/evidence/n3_seed1_calibration_20261028.json")
EXPECTED_AP_KEYS = 81


def window_mean(records, key, start, end):
    return statistics.mean(float(records[epoch][key])
                           for epoch in range(start, end + 1))


def window_block(records0, records1, key, start, end):
    seed0 = window_mean(records0, key, start, end)
    seed1 = window_mean(records1, key, start, end)
    return {
        "n": end - start + 1,
        "seed0": round(seed0, 6),
        "seed1": round(seed1, 6),
        "delta_seed1_minus_seed0": round(seed1 - seed0, 6),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed0", type=Path, default=SEED0_DIR)
    parser.add_argument("--seed1", type=Path, default=SEED1_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    records0, keys0, logs0 = load_val_records(args.seed0)
    records1, keys1, logs1 = load_val_records(args.seed1)
    if keys0 != keys1:
        raise ValueError("seed0/seed1 AP key sets differ")
    if len(keys0) != EXPECTED_AP_KEYS:
        raise ValueError("expected 81 AP keys, got {}".format(len(keys0)))
    if tuple(records0) != EXPECTED_EPOCHS or tuple(records1) != EXPECTED_EPOCHS:
        raise ValueError("expected complete ep1-24 validation records")

    saved0 = saved_epochs(args.seed0)
    saved1 = saved_epochs(args.seed1)
    all_ap = [float(records1[e][key]) for e in EXPECTED_EPOCHS for key in keys1]

    per_metric = {}
    deltas5 = []
    for key in keys1:
        summary0 = metric_summary(records0, key, saved0)
        summary1 = metric_summary(records1, key, saved1)
        delta5 = (summary1["window_ep12_16"]["mean"]
                  - summary0["window_ep12_16"]["mean"])
        deltas5.append(delta5)
        per_metric[key] = {
            "seed0": summary0,
            "seed1": summary1,
            "delta_seed1_minus_seed0": {
                "window_ep12_16_mean": round(delta5, 6),
                "window_ep12_18_mean": round(
                    window_mean(records1, key, 12, 18)
                    - window_mean(records0, key, 12, 18), 6),
                "last_epoch": round(
                    float(records1[24][key]) - float(records0[24][key]), 6),
            },
        }

    headline = {name: per_metric[key]
                for name, key in HEADLINE_KEYS.items()}
    overall5 = headline["overall_3d_moderate"][
        "delta_seed1_minus_seed0"]["window_ep12_16_mean"]
    cyclist5 = headline["cyclist_3d_moderate_loose"][
        "delta_seed1_minus_seed0"]["window_ep12_16_mean"]

    curve = []
    curve_keys = {
        "overall_3d_moderate": HEADLINE_KEYS["overall_3d_moderate"],
        "overall_bev_moderate": HEADLINE_KEYS["overall_bev_moderate"],
        "overall_2d_moderate": HEADLINE_KEYS["overall_2d_moderate"],
    }
    for epoch in EXPECTED_EPOCHS:
        row = {"epoch": epoch}
        for name, key in curve_keys.items():
            value0 = float(records0[epoch][key])
            value1 = float(records1[epoch][key])
            row[name] = {
                "seed0": round(value0, 6),
                "seed1": round(value1, 6),
                "delta_seed1_minus_seed0": round(value1 - value0, 6),
            }
        curve.append(row)

    point_deltas3d = [
        float(records1[e][HEADLINE_KEYS["overall_3d_moderate"]])
        - float(records0[e][HEADLINE_KEYS["overall_3d_moderate"]])
        for e in EXPECTED_EPOCHS]
    thresholds = {
        "overall_window_abs_delta_ge_1_0": abs(overall5) >= 1.0,
        "cyclist_window_abs_delta_ge_4_0": abs(cyclist5) >= 4.0,
    }
    if thresholds["overall_window_abs_delta_ge_1_0"]:
        decision = (
            "A-cluster arms with smaller |Delta5| are downgraded to "
            "indeterminate; no new structural arm may be justified by them.")
    elif thresholds["cyclist_window_abs_delta_ge_4_0"]:
        decision = (
            "The prior Cyclist mechanism narrative is not established; "
            "cyc_bbox_branch and threshold-aware hinge remain disabled.")
    else:
        decision = (
            "Both frozen noise thresholds are below their cutoffs. Retain the "
            "existing A-cluster reading (no arm passed retention), record the "
            "measured seed deltas, and proceed to the queued mechanism audits.")

    evidence = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "N3/BPTT0 postfix matched 24e seed1 calibration",
        "question": (
            "How large is the same-config run-to-run delta when only seed "
            "changes from 0 to 1?"),
        "classification": "seed-noise calibration; not a mechanism arm",
        "runs": {
            "seed0": run_block(args.seed0, CONFIG_NAME),
            "seed1": run_block(args.seed1, CONFIG_NAME),
        },
        "receipts": {
            "seed0": receipt_summary(args.seed0),
            "seed1": receipt_summary(args.seed1),
        },
        "metric_contract": {
            "primary": HEADLINE_KEYS["overall_3d_moderate"],
            "fixed_window_default": "ep12-16, equal epoch weight",
            "secondary_window": "ep12-18, equal epoch weight",
            "peak": "highest val point over ep1-24",
            "best_saved": "highest even-epoch checkpoint on disk",
            "seed_noise_estimate": "|seed1 - seed0| (n=2, conservative bound)",
        },
        "headline": headline,
        "window_summaries": {
            "overall_3d_moderate": {
                "ep12_16": window_block(
                    records0, records1,
                    HEADLINE_KEYS["overall_3d_moderate"], 12, 16),
                "ep12_18": window_block(
                    records0, records1,
                    HEADLINE_KEYS["overall_3d_moderate"], 12, 18),
            },
            "overall_bev_moderate": {
                "ep12_16": window_block(
                    records0, records1,
                    HEADLINE_KEYS["overall_bev_moderate"], 12, 16),
                "ep12_18": window_block(
                    records0, records1,
                    HEADLINE_KEYS["overall_bev_moderate"], 12, 18),
            },
            "overall_2d_moderate": {
                "ep12_16": window_block(
                    records0, records1,
                    HEADLINE_KEYS["overall_2d_moderate"], 12, 16),
                "ep12_18": window_block(
                    records0, records1,
                    HEADLINE_KEYS["overall_2d_moderate"], 12, 18),
            },
        },
        "per_epoch_curve_2d_bev_3d": curve,
        "per_metric": per_metric,
        "diagnostics": {
            "val_records_per_seed": 24,
            "ap_keys_per_epoch": len(keys1),
            "seed1_ap_values": len(all_ap),
            "seed1_finite_ap_values": sum(math.isfinite(v) for v in all_ap),
            "seed1_nonfinite_ap_values": sum(
                not math.isfinite(v) for v in all_ap),
            "seed1_training": training_diagnostics(args.seed1),
            "overall_3d_point_delta_abs_max": round(
                max(abs(v) for v in point_deltas3d), 6),
            "overall_3d_point_delta_abs_median": round(
                statistics.median(abs(v) for v in point_deltas3d), 6),
            "overall_3d_points_below_seed0": sum(
                v < 0 for v in point_deltas3d),
            "window_delta_stats_across_81_ap_keys": {
                "mad": round(statistics.mean(abs(v) for v in deltas5), 6),
                "rmse": round(math.sqrt(statistics.mean(
                    v * v for v in deltas5)), 6),
                "abs_le_0_50": sum(abs(v) <= 0.5 for v in deltas5),
                "abs_le_1_00": sum(abs(v) <= 1.0 for v in deltas5),
                "total_keys": len(deltas5),
            },
        },
        "preregistered_thresholds": thresholds,
        "conclusion": {
            "decision": decision,
            "measured_noise": {
                "overall_3d_moderate_ep12_16_abs_delta": round(
                    abs(overall5), 6),
                "cyclist_3d_moderate_loose_ep12_16_abs_delta": round(
                    abs(cyclist5), 6),
            },
            "interpretation": (
                "The seed1 curve is a second sample, not a replacement "
                "baseline. It must not be averaged with seed0 or mixed with "
                "arm peaks/window means."),
        },
        "source_files": {
            "prereg": "docs/n3_seed_replicate_prereg_20261027.md",
            "seed0_log_json": [str(path) for path in logs0],
            "seed1_log_json": [str(path) for path in logs1],
            "seed1_manifest_sha256": sha256(args.seed1 / "run_manifest.json"),
        },
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print(args.output)


if __name__ == "__main__":
    main()
