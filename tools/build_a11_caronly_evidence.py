#!/usr/bin/env python3
"""Build A11 Car-only rotated-3D IoU stopped-at-ep20 evidence.

Reads persisted validation logs, the controlled-stop record, ep14 independent
prediction/evaluation artifacts and audit text.  It does not train or evaluate.
"""

import argparse
import json
import math
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path

try:
    from .build_n3_postfix_matched24e_evidence import HEADLINE_KEYS, sha256
except ImportError:
    from build_n3_postfix_matched24e_evidence import HEADLINE_KEYS, sha256

BASE_WD = Path(
    "/data/lurui/work_dirs/"
    "fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022")
A11_WD = Path("/data/lurui/work_dirs/iou3d_caronly_seed0_20261029")
AUDIT_WD = Path("/data/lurui/work_dirs/a11_mechanism_audit_ep14_20261030")
DEFAULT_OUTPUT = Path(
    "docs/evidence/n3_arm11_caronly_iou_seed0_stop_ep20_20261030.json")
EXPECTED_A11_EPOCHS = tuple(range(1, 21))
EXPECTED_AP_KEYS = 81


def load_val_records(work_dir):
    records = {}
    logs = sorted(work_dir.glob("*.log.json"))
    for path in logs:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("mode") == "val":
                    records[int(record["epoch"])] = record
    return records, logs


def ap_keys(records, epoch):
    keys = tuple(sorted(
        key for key, value in records[epoch].items()
        if key.startswith("pts_bbox/KITTI/")
        and isinstance(value, (int, float))))
    if len(keys) != EXPECTED_AP_KEYS:
        raise ValueError("expected 81 AP keys, got {}".format(len(keys)))
    return keys


def saved_epochs(work_dir):
    result = []
    for path in work_dir.glob("epoch_*.pth"):
        stem = path.stem[len("epoch_"):]
        if stem.isdigit():
            result.append(int(stem))
    return sorted(result)


def window_mean(records, key, start, end):
    return statistics.mean(float(records[epoch][key])
                           for epoch in range(start, end + 1))


def metric_block(records, key, saved, epochs):
    values = {epoch: float(records[epoch][key]) for epoch in epochs}
    peak_epoch = max(epochs, key=values.get)
    saved_with_val = [epoch for epoch in saved if epoch in values]
    best_epoch = max(saved_with_val, key=values.get)
    return {
        "epoch_values": {str(epoch): values[epoch] for epoch in epochs},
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
        "last": {"value": values[max(epochs)], "epoch": max(epochs)},
    }


def parse_band(path, cls):
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(
        r"^{}\s+mod\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+([0-9.]+)\s+([0-9.]+)".format(
            re.escape(cls)), text, re.M)
    if not match:
        raise ValueError("{}: missing {} moderate band".format(path, cls))
    gt, tp, near, miss, rec5, rec25 = match.groups()
    return {
        "gt": int(gt), "tp": int(tp), "near": int(near), "miss": int(miss),
        "recall_at_0_5": float(rec5), "recall_at_0_25": float(rec25),
    }


def parse_transition(path, cls):
    text = path.read_text(encoding="utf-8", errors="replace")
    pattern = (
        r"^{}\s+\(n=(\d+)\)\s*\n"
        r"\s*arm:\s+tp\s+near\s+miss\s*\n"
        r"\s*base tp\s+(\d+)\s+(\d+)\s+(\d+)\s*\n"
        r"\s*base near\s+(\d+)\s+(\d+)\s+(\d+)\s*\n"
        r"\s*base miss\s+(\d+)\s+(\d+)\s+(\d+)"
    ).format(re.escape(cls))
    match = re.search(pattern, text, re.M)
    if not match:
        raise ValueError("{}: missing {} transition".format(path, cls))
    values = list(map(int, match.groups()))
    return {
        "n": values[0],
        "base_tp_to_arm": {"tp": values[1], "near": values[2], "miss": values[3]},
        "base_near_to_arm": {"tp": values[4], "near": values[5], "miss": values[6]},
        "base_miss_to_arm": {"tp": values[7], "near": values[8], "miss": values[9]},
    }


def parse_lost_tp(path, cls):
    text = path.read_text(encoding="utf-8", errors="replace")
    match = re.search(
        r"^{}\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)\s+(\d+)$".format(
            re.escape(cls)), text, re.M)
    if not match:
        raise ValueError("{}: missing {} lost-TP row".format(path, cls))
    lost, geo, score, both, neither = map(int, match.groups())
    return {
        "lost": lost, "geo_only": geo, "score_only": score,
        "both": both, "neither": neither,
    }


def parse_budget(path, cls):
    text = path.read_text(encoding="utf-8", errors="replace")
    result = {}
    for k in (1, 3, 5):
        pattern = (
            r"^{}\s+{}\s+\|\s+(\d+)\s+(\d+)\s+(\d+)\s+\|\s+"
            r"(\d+)\s+(\d+)\s+(\d+)\s+\|\s+([+-]\d+)"
        ).format(re.escape(cls), k)
        match = re.search(pattern, text, re.M)
        if not match:
            raise ValueError("{}: missing {} k={} budget".format(path, cls, k))
        values = list(map(int, match.groups()))
        result[str(k)] = {
            "base": {"tp": values[0], "near": values[1], "miss": values[2]},
            "a11": {"tp": values[3], "near": values[4], "miss": values[5]},
            "delta_tp": values[6],
        }
    return result


def parse_census(path, cls):
    text = path.read_text(encoding="utf-8", errors="replace")
    result = {}
    for arm in ("base", "arm"):
        match = re.search(
            r"^{}\s+{}\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+([0-9.]+)\s+"
            r"([0-9./]+)\s+([0-9.]+)".format(re.escape(cls), arm),
            text, re.M)
        if not match:
            raise ValueError("{}: missing {} {} census".format(path, cls, arm))
        result[arm] = {
            "counts_ge_0_1_0_2_0_3_0_5": list(map(float, match.groups()[:4])),
            "score_p50_p75_p95": match.group(5),
            "top1_p50": float(match.group(6)),
        }
    return result


def headline_values(metrics):
    return {name: metrics[key] for name, key in HEADLINE_KEYS.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    base, base_logs = load_val_records(BASE_WD)
    a11, a11_logs = load_val_records(A11_WD)
    if tuple(sorted(a11)) != EXPECTED_A11_EPOCHS:
        raise ValueError("A11 expected val ep1-20, got {}".format(sorted(a11)))
    base_epochs = tuple(range(1, 25))
    if tuple(sorted(base)) != base_epochs:
        raise ValueError("baseline expected val ep1-24")
    keys = ap_keys(a11, 1)
    if ap_keys(base, 1) != keys:
        raise ValueError("baseline/A11 AP key sets differ")
    for name, records, epochs in (("baseline", base, base_epochs),
                                  ("a11", a11, EXPECTED_A11_EPOCHS)):
        for epoch in epochs:
            if ap_keys(records, epoch) != keys:
                raise ValueError("{} ep{} changing AP key set".format(
                    name, epoch))
            if not all(math.isfinite(float(records[epoch][key]))
                       for key in keys):
                raise ValueError("{} ep{} non-finite AP".format(name, epoch))

    saved_base = saved_epochs(BASE_WD)
    saved_a11 = saved_epochs(A11_WD)
    per_metric = {}
    for key in keys:
        base5 = window_mean(base, key, 12, 16)
        arm5 = window_mean(a11, key, 12, 16)
        base7 = window_mean(base, key, 12, 18)
        arm7 = window_mean(a11, key, 12, 18)
        per_metric[key] = {
            "baseline_seed0": metric_block(base, key, saved_base, base_epochs),
            "a11": metric_block(a11, key, saved_a11, EXPECTED_A11_EPOCHS),
            "window_ep12_16": {
                "n": 5, "baseline": round(base5, 6), "a11": round(arm5, 6),
                "delta_a11_minus_baseline": round(arm5 - base5, 6),
            },
            "window_ep12_18": {
                "n": 7, "baseline": round(base7, 6), "a11": round(arm7, 6),
                "delta_a11_minus_baseline": round(arm7 - base7, 6),
            },
        }
    headline = {name: per_metric[key]
                for name, key in HEADLINE_KEYS.items()}
    overall = headline["overall_3d_moderate"]
    car = headline["car_3d_moderate_strict"]
    truck = headline["truck_3d_moderate_strict"]
    ped = headline["pedestrian_3d_moderate_loose"]
    cyc = headline["cyclist_3d_moderate_loose"]
    d16 = {name: block["window_ep12_16"]["delta_a11_minus_baseline"]
           for name, block in headline.items()}
    d18 = {name: block["window_ep12_18"]["delta_a11_minus_baseline"]
           for name, block in headline.items()}

    performance_checks = {
        "car_both_windows_ge_2": (
            d16["car_3d_moderate_strict"] >= 2.0
            and d18["car_3d_moderate_strict"] >= 2.0),
        "overall_both_windows_ge_1_same_sign": (
            d16["overall_3d_moderate"] >= 1.0
            and d18["overall_3d_moderate"] >= 1.0),
        "ped_loose_loss_le_1_both": (
            d16["pedestrian_3d_moderate_loose"] >= -1.0
            and d18["pedestrian_3d_moderate_loose"] >= -1.0),
        "cyc_loose_loss_le_1_both": (
            d16["cyclist_3d_moderate_loose"] >= -1.0
            and d18["cyclist_3d_moderate_loose"] >= -1.0),
        "truck_strict_loss_le_1_both": (
            d16["truck_3d_moderate_strict"] >= -1.0
            and d18["truck_3d_moderate_strict"] >= -1.0),
    }
    performance_pass = all(performance_checks.values())

    base_metrics = json.loads(
        (AUDIT_WD / "base_ep14_metrics.json").read_text(encoding="utf-8"))
    arm_metrics = json.loads(
        (AUDIT_WD / "arm_ep14_metrics.json").read_text(encoding="utf-8"))
    replay = {}
    for name, key in HEADLINE_KEYS.items():
        replay[name] = {
            "baseline": base_metrics[key],
            "a11": arm_metrics[key],
            "delta_a11_minus_baseline": round(arm_metrics[key] - base_metrics[key], 6),
        }

    base_audit = AUDIT_WD / "base_ep14_audit.log"
    arm_audit = AUDIT_WD / "arm_ep14_audit.log"
    damage_log = AUDIT_WD / "ep14_damage_decompose.log"
    mechanism = {}
    for cls in ("Pedestrian", "Cyclist", "Car", "Truck"):
        b = parse_band(base_audit, cls)
        a = parse_band(arm_audit, cls)
        mechanism[cls] = {
            "base": b, "a11": a,
            "delta_tp": a["tp"] - b["tp"],
            "delta_near": a["near"] - b["near"],
            "delta_miss": a["miss"] - b["miss"],
            "near_relative_change": (
                (a["near"] - b["near"]) / b["near"] if b["near"] else None),
        }
    car_mech = mechanism["Car"]
    mechanism_checks = {
        "car_near_miss_drop_ge_20pct": car_mech["near_relative_change"] <= -0.20,
        "car_tp_increase": car_mech["delta_tp"] > 0,
        "car_3d_strict_increases_not_only_bev_2d": (
            replay["car_3d_moderate_strict"]["delta_a11_minus_baseline"] > 0),
    }
    mechanism_pass = all(mechanism_checks.values())

    damage = {}
    for cls in ("Pedestrian", "Cyclist", "Car", "Truck"):
        damage[cls] = {
            "transition": parse_transition(damage_log, cls),
            "lost_tp": parse_lost_tp(damage_log, cls),
            "score_budget": parse_budget(damage_log, cls),
            "detection_census": parse_census(damage_log, cls),
        }

    curves = {}
    for name, key in HEADLINE_KEYS.items():
        curves[name] = {}
        for epoch in EXPECTED_A11_EPOCHS:
            curves[name][str(epoch)] = {
                "baseline": float(base[epoch][key]),
                "a11": float(a11[epoch][key]),
                "delta": round(float(a11[epoch][key]) - float(base[epoch][key]), 6),
            }

    combined_deltas = [
        block["window_ep12_16"]["delta_a11_minus_baseline"]
        for key, block in per_metric.items()]
    stop = json.loads(
        (A11_WD / "controlled_stop_reason.json").read_text(encoding="utf-8"))
    evidence = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "A11 Car-only rotated-3D IoU, seed0 stopped at ep20",
        "classification": "single-seed geometry arm; NOT RETAINED",
        "prereg": "docs/nearmiss_geometry_arm11_caronly_prereg_20261029.md",
        "unique_variable": "loss_bbox3d.class_weights=[0.0,0.0,1.0,0.0]",
        "source_boundary": {
            "source_commit": "4aadf64fa80cd5629256492c3a9c4402c71248ed",
            "source_tree": "01a819f0e3e7a7ee8fdee2dccd0d7c88eac41ce2",
            "config_sha256": "e65b70ec083291bec3d79056ca85291b1be31fc629fd638be6167865a43b387a",
            "work_dir": str(A11_WD),
            "baseline_work_dir": str(BASE_WD),
        },
        "run_boundary": {
            "started_at_utc": "2026-10-29T15:03:22Z",
            "stopped_at_utc": "2026-10-30T02:52:54Z",
            "last_completed_val_epoch": 20,
            "val_epochs": list(EXPECTED_A11_EPOCHS),
            "ap_keys_per_epoch": 81,
            "all_ap_finite": True,
            "stop": stop,
            "stop_marker": str(A11_WD / "STOPPED_INTENTIONALLY"),
            "receipt_note": (
                "SIGTERM stopped the owned process group intentionally; runtime "
                "receipts remain status=running because the process was signalled. "
                "The controller records exit_code=1 and no epoch_24."),
            "controller_log": str(A11_WD / "controller.log"),
            "saved_epochs": saved_a11,
        },
        "metric_contract": {
            "primary": HEADLINE_KEYS["overall_3d_moderate"],
            "windows": ["ep12-16 n=5", "ep12-18 n=7"],
            "std": "sample standard deviation",
            "peak": "highest val over available epochs",
            "best_saved": "highest val among currently preserved checkpoints",
            "not_comparable_as_24e": (
                "A11 stopped at ep20 because both fixed windows were complete "
                "and the preregistered primary/protection gates failed."),
        },
        "headline": headline,
        "performance_gate": {
            "checks": performance_checks,
            "pass": performance_pass,
            "deltas_ep12_16": d16,
            "deltas_ep12_18": d18,
        },
        "ep14_independent_replay": {
            "protocol": (
                "same 2040 val frames, epoch14 checkpoints, same 4aadf64 "
                "snapshot for inference; COCO-style 81 AP keys"),
            "metrics": replay,
            "all_81_signs": {
                "positive": sum(
                    arm_metrics[key] - base_metrics[key] > 0 for key in keys),
                "negative": sum(
                    arm_metrics[key] - base_metrics[key] < 0 for key in keys),
                "zero": sum(
                    arm_metrics[key] - base_metrics[key] == 0 for key in keys),
                "mean_abs_delta": round(statistics.mean(
                    abs(arm_metrics[key] - base_metrics[key]) for key in keys), 6),
            },
        },
        "mechanism_audit": {
            "protocol": (
                "per-GT best-pred rotated-3D IoU on ep14 full-val predictions; "
                "training_old_version enabled before mmdet3d import"),
            "classes": mechanism,
            "checks": mechanism_checks,
            "pass": mechanism_pass,
            "interpretation": (
                "Car TP and miss improve, but the preregistered near-miss "
                "reduction is only 8.35%, not >=20%."),
        },
        "damage_decomposition": damage,
        "curves": curves,
        "per_metric": per_metric,
        "ap_delta_distribution_ep12_16": {
            "n": len(combined_deltas),
            "positive": sum(value > 0 for value in combined_deltas),
            "negative": sum(value < 0 for value in combined_deltas),
            "zero": sum(value == 0 for value in combined_deltas),
            "mean_abs_delta": round(statistics.mean(
                abs(value) for value in combined_deltas), 6),
        },
        "verdict": {
            "performance_gate": "FAIL",
            "mechanism_gate": "FAIL",
            "retention": "NOT_RETAINED",
            "reason": (
                "Car strict and Truck strict improve, but Overall misses +1.0 "
                "in both windows; Ped/Cyc protection fails and the Car near-miss "
                "reduction misses the >=20% mechanism gate."),
            "a_cluster_decision": (
                "Stop adding IoU-loss variants. Only a separately preregistered "
                "structural isolation experiment may follow."),
            "seed_expansion": (
                "Not authorized: seed1/2 are allowed only after both AP and "
                "mechanism gates pass."),
        },
        "artifacts": {
            "base_predictions": str(AUDIT_WD / "base_ep14_pts_bbox.pkl"),
            "arm_predictions": str(AUDIT_WD / "arm_ep14_pts_bbox.pkl"),
            "base_metrics": str(AUDIT_WD / "base_ep14_metrics.json"),
            "arm_metrics": str(AUDIT_WD / "arm_ep14_metrics.json"),
            "base_audit": str(base_audit),
            "arm_audit": str(arm_audit),
            "damage_audit": str(damage_log),
            "hashes": {
                path.name: sha256(path)
                for path in (
                    AUDIT_WD / "base_ep14_pts_bbox.pkl",
                    AUDIT_WD / "arm_ep14_pts_bbox.pkl",
                    AUDIT_WD / "base_ep14_metrics.json",
                    AUDIT_WD / "arm_ep14_metrics.json",
                    base_audit, arm_audit, damage_log)
            },
            "log_json": {
                "baseline": [str(path) for path in base_logs],
                "a11": [str(path) for path in a11_logs],
            },
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print("wrote {}".format(args.output))
    print("window16 Overall {:.4f}->{:.4f} ({:+.4f}); Car {:+.4f}".format(
        overall["window_ep12_16"]["baseline"],
        overall["window_ep12_16"]["a11"],
        overall["window_ep12_16"]["delta_a11_minus_baseline"],
        car["window_ep12_16"]["delta_a11_minus_baseline"]))
    print("window18 Overall {:.4f}->{:.4f} ({:+.4f}); Car {:+.4f}".format(
        overall["window_ep12_18"]["baseline"],
        overall["window_ep12_18"]["a11"],
        overall["window_ep12_18"]["delta_a11_minus_baseline"],
        car["window_ep12_18"]["delta_a11_minus_baseline"]))
    print("mechanism: Car TP {}->{}, near {}->{}, checks={}".format(
        car_mech["base"]["tp"], car_mech["a11"]["tp"],
        car_mech["base"]["near"], car_mech["a11"]["near"],
        mechanism_checks))


if __name__ == "__main__":
    main()
