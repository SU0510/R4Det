#!/usr/bin/env python3
"""Build Doppler-action 6e observation-gate evidence from persisted logs."""

import argparse
import hashlib
import json
import math
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path

try:
    from .build_n3_postfix_matched24e_evidence import HEADLINE_KEYS
except ImportError:
    from build_n3_postfix_matched24e_evidence import HEADLINE_KEYS

DOP_WD = Path("/data/lurui/work_dirs/motion_doppler_action_6e_gate_20261030")
BASE_WDS = {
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
DEFAULT_OUTPUT = Path(
    "docs/evidence/doppler_action_6e_gate_20261030.json")
EXPECTED_EPOCHS = tuple(range(1, 7))
EXPECTED_AP_KEYS = 81
EPOCH_RE = re.compile(r"Epoch \[(\d+)\]\[(\d+)/(\d+)\](.*)")
NUMBER_RE = re.compile(
    r"([A-Za-z][A-Za-z0-9_]*): "
    r"([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")
DIAG_KEYS = (
    "loss", "grad_norm", "loss_rssm_kl", "loss_rssm_recon",
    "stat_kl_raw_mean", "stat_kl_effective_mean", "stat_clamped_ratio",
    "stat_mu_diff_sq", "stat_posterior_std", "stat_prior_std",
    "stat_doppler_available", "stat_doppler_action_abs_mean",
    "stat_doppler_action_abs_max", "stat_doppler_measured_frac",
    "stat_doppler_dynamic_frac", "bev_mask_ce_loss_former",
    "bev_mask_dc_loss_former",
)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(16 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_val(work_dir):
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


def metric_keys(record):
    return tuple(sorted(
        key for key, value in record.items()
        if key.startswith("pts_bbox/KITTI/") and isinstance(value, (int, float))))


def saved_epochs(work_dir):
    values = []
    for path in work_dir.glob("epoch_*.pth"):
        stem = path.stem[len("epoch_"):]
        if stem.isdigit():
            values.append(int(stem))
    return sorted(values)


def window_mean(records, key, start=4, end=6):
    return statistics.mean(float(records[e][key]) for e in range(start, end + 1))


def metric_block(records, key, saved):
    values = {e: float(records[e][key]) for e in EXPECTED_EPOCHS}
    peak = max(EXPECTED_EPOCHS, key=values.get)
    saved_present = [e for e in saved if e in values]
    best = max(saved_present, key=values.get)
    return {
        "epoch_values": {str(e): values[e] for e in EXPECTED_EPOCHS},
        "window_ep4_6": {
            "n": 3,
            "mean": round(statistics.mean(values[e] for e in (4, 5, 6)), 6),
        },
        "all_epoch_peak_ep1_6": {
            "value": values[peak], "epoch": peak,
            "checkpoint_saved": peak in saved,
        },
        "best_saved_ep1_6": {
            "value": values[best], "epoch": best,
            "checkpoint": "epoch_{}.pth".format(best),
        },
        "last": {"value": values[6], "epoch": 6},
    }


def parse_train_diagnostics(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    stop_marker = "Received 15 death signal"
    pre_stop = text.split(stop_marker, 1)[0]
    by_epoch = {}
    for line in pre_stop.splitlines():
        match = EPOCH_RE.search(line)
        if not match:
            continue
        epoch, step, total = map(int, match.groups()[:3])
        if total != 1902 or epoch not in EXPECTED_EPOCHS:
            continue
        values = {key: float(value) for key, value in NUMBER_RE.findall(match.group(4))
                  if key in DIAG_KEYS}
        if not {"loss", "grad_norm"}.issubset(values):
            continue
        previous = by_epoch.get(epoch)
        if previous is None or step > previous["step"]:
            by_epoch[epoch] = {"step": step, **values}
    if tuple(sorted(by_epoch)) != EXPECTED_EPOCHS:
        raise ValueError("incomplete train diagnostics: {}".format(sorted(by_epoch)))
    for epoch, values in by_epoch.items():
        for field in ("loss", "grad_norm", "stat_doppler_available",
                      "stat_doppler_action_abs_mean",
                      "stat_doppler_action_abs_max"):
            if not math.isfinite(values[field]):
                raise ValueError("ep{} non-finite {}".format(epoch, field))
    failures = {pattern: pre_stop.count(pattern) for pattern in (
        "Traceback", "RuntimeError", "AssertionError", "CUDA out of memory",
        "NaN", "Infinity")}
    return {
        "epochs": {str(e): by_epoch[e] for e in EXPECTED_EPOCHS},
        "window_ep4_6_means": {
            key: round(statistics.mean(by_epoch[e][key] for e in (4, 5, 6)), 6)
            for key in DIAG_KEYS if all(key in by_epoch[e] for e in (4, 5, 6))
        },
        "pre_stop_failure_scan": {
            "patterns": list(failures), "match_counts": failures,
            "match_total": sum(failures.values()),
        },
        "controlled_stop_traceback": "Traceback" in text.split(stop_marker, 1)[1],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    dop, dop_logs = load_val(DOP_WD)
    if tuple(sorted(dop)) != EXPECTED_EPOCHS:
        raise ValueError("Doppler expected ep1-6 val")
    keys = metric_keys(dop[1])
    if len(keys) != EXPECTED_AP_KEYS:
        raise ValueError("expected 81 AP keys")
    baselines = {}
    for seed, path in BASE_WDS.items():
        records, logs = load_val(path)
        if metric_keys(records[1]) != keys:
            raise ValueError("seed{} AP key mismatch".format(seed))
        baselines[seed] = {"records": records, "logs": logs}
    for epoch in EXPECTED_EPOCHS:
        if metric_keys(dop[epoch]) != keys:
            raise ValueError("Doppler changing AP keys")
        if not all(math.isfinite(float(dop[epoch][key])) for key in keys):
            raise ValueError("Doppler non-finite AP")

    saved = saved_epochs(DOP_WD)
    per_metric = {}
    for key in keys:
        seed0 = window_mean(baselines[0]["records"], key)
        seed1 = window_mean(baselines[1]["records"], key)
        seed2 = window_mean(baselines[2]["records"], key)
        dop_mean = window_mean(dop, key)
        ref = [seed0, seed1, seed2]
        per_metric[key] = {
            "doppler": metric_block(dop, key, saved),
            "baseline_seed0_ep4_6": round(seed0, 6),
            "baseline_seed1_ep4_6": round(seed1, 6),
            "baseline_seed2_ep4_6": round(seed2, 6),
            "baseline_three_seed_mean": round(statistics.mean(ref), 6),
            "baseline_three_seed_std_sample": round(statistics.stdev(ref), 6),
            "delta_vs_seed0": round(dop_mean - seed0, 6),
            "delta_vs_three_seed_mean": round(
                dop_mean - statistics.mean(ref), 6),
        }
    headline = {name: per_metric[key] for name, key in HEADLINE_KEYS.items()}
    overall = headline["overall_3d_moderate"]
    deltas = {name: block["delta_vs_seed0"] for name, block in headline.items()}
    sign_deltas = [block["delta_vs_seed0"] for block in per_metric.values()]

    curves = {}
    for name, key in HEADLINE_KEYS.items():
        curves[name] = {}
        for epoch in EXPECTED_EPOCHS:
            value = float(dop[epoch][key])
            seed0 = float(baselines[0]["records"][epoch][key])
            curves[name][str(epoch)] = {
                "doppler": value, "baseline_seed0": seed0,
                "delta": round(value - seed0, 6),
            }

    diagnostics = parse_train_diagnostics(DOP_WD / "train.log")
    action_means = [diagnostics["epochs"][str(e)]["stat_doppler_action_abs_mean"]
                    for e in EXPECTED_EPOCHS]
    action_maxima = [diagnostics["epochs"][str(e)]["stat_doppler_action_abs_max"]
                     for e in EXPECTED_EPOCHS]
    availability = [diagnostics["epochs"][str(e)]["stat_doppler_available"]
                    for e in EXPECTED_EPOCHS]
    if not all(value == 1.0 for value in availability):
        raise ValueError("velocity_bev unavailable in at least one epoch")
    if not all(value > 0 for value in action_means):
        raise ValueError("Doppler action became identically zero")

    checkpoint_hashes = {
        "epoch_{}.pth".format(e): sha256(DOP_WD / "epoch_{}.pth".format(e))
        for e in EXPECTED_EPOCHS
    }
    action_stats = {
        "available_all_epochs": availability,
        "action_abs_mean_epochs": action_means,
        "action_abs_max_epochs": action_maxima,
        "action_mean_range": [min(action_means), max(action_means)],
        "action_max_range": [min(action_maxima), max(action_maxima)],
        "measured_frac_epochs": [
            diagnostics["epochs"][str(e)]["stat_doppler_measured_frac"]
            for e in EXPECTED_EPOCHS],
        "dynamic_frac_epochs": [
            diagnostics["epochs"][str(e)]["stat_doppler_dynamic_frac"]
            for e in EXPECTED_EPOCHS],
    }

    evidence = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"),
        "experiment": "Doppler action 6e observation gate",
        "classification": (
            "early motion-action gate: positive Overall signal, weak temporal "
            "stability and a large Cyclist tradeoff; not retained"),
        "prereg": "docs/motion_injection_proposals_20261028.md",
        "source_boundary": {
            "source_commit": "cbf212ec86372a7c3b5adbd479215fdd413d50b2",
            "source_tree": "65a62ef50537a04e75f133d3209e1bc866443394",
            "config_sha256": "d2ba751d67b46ba415b557fed981a010936e847eb2a80e6f8cc57a6cf067ab85",
            "rssm_fusion_sha256": "d92522fc8fbf2f7e8d4b5fa148138dca1f19ee087bcccfae492703a7a823d1f6",
            "source_checkpoint_sha256": "5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b",
            "work_dir": str(DOP_WD),
            "baseline_work_dirs": {str(k): str(v) for k, v in BASE_WDS.items()},
        },
        "run_boundary": {
            "started_at_utc": "2026-10-30T03:52:04Z",
            "ep6_stopped_at_utc": "2026-10-30T07:30:01Z",
            "last_completed_val_epoch": 6,
            "val_epochs": list(EXPECTED_EPOCHS),
            "ap_keys_per_epoch": 81,
            "all_ap_finite": True,
            "saved_epochs": saved,
            "checkpoint_sha256": checkpoint_hashes,
            "stop_marker": str(DOP_WD / "EP6_GATE_READY"),
            "receipt_note": (
                "Controlled SIGTERM leaves runtime receipts status=running; "
                "the controller records exit_code=1 with epoch_6.pth present."),
        },
        "metric_contract": {
            "primary": HEADLINE_KEYS["overall_3d_moderate"],
            "primary_window": "ep4-6, equal epoch weight, n=3",
            "secondary_display": "full ep1-6 curve and per-epoch deltas",
            "peak": "highest val in ep1-6, independent of checkpoint persistence",
            "best_saved": "highest val among saved epoch_1..6 checkpoints",
            "numeric_pass_cutoff": None,
            "note": (
                "The preregistration names ep4-6 as the observation endpoint "
                "but does not define a numeric AP retention cutoff. Do not call "
                "this a formal method PASS."),
        },
        "headline": headline,
        "per_metric": per_metric,
        "curves": curves,
        "early_ap_distribution_ep4_6": {
            "n": len(sign_deltas),
            "positive": sum(value > 0 for value in sign_deltas),
            "negative": sum(value < 0 for value in sign_deltas),
            "zero": sum(value == 0 for value in sign_deltas),
            "mean_abs_delta": round(statistics.mean(
                abs(value) for value in sign_deltas), 6),
        },
        "doppler_training": diagnostics,
        "doppler_action_stats": action_stats,
        "interpretation": {
            "ap_direction": "POSITIVE",
            "temporal_stability": "WEAK",
            "mechanism_wiring": "PASS",
            "class_robustness": "WARN",
            "reasons": [
                "Overall 3D ep4-6 is +1.2784 vs matched seed0.",
                "The run is +1.5509 vs the three-seed baseline mean "
                "(three-seed sample std 0.4374).",
                "Only ep4 is strongly above baseline (+5.8106); ep5 and ep6 "
                "are -0.5150 and -1.4603.",
                "The ep1-6 peak is 39.3100@ep5, below baseline 40.2301@ep6.",
                "Cyclist loose is -6.5566 vs seed0; Car strict is +1.9039, "
                "Truck strict +4.2883, Ped loose +5.4783.",
                "velocity_bev is available in all six epochs and action is "
                "non-zero throughout, with finite loss/grad and no non-stop "
                "NaN/OOM/traceback.",
            ],
        },
        "verdict": {
            "formal_gate_pass": None,
            "gate_observation": "POSITIVE_SIGNAL_BUT_UNSTABLE",
            "retention": "NOT_RETAINED",
            "seed_expansion": "NOT_AUTHORIZED",
            "next_action": (
                "Before resuming or extending, freeze a new matched confirmatory "
                "protocol that predefines whether to continue this checkpoint to "
                "24e and how to gate the Cyclist tax; do not treat the 6e result "
                "as a 24e method success."),
            "mechanism_audit_available": False,
            "mechanism_audit_blocker": (
                "No matched BPTT0 baseline epoch_6.pth remains on disk; do not "
                "substitute BPTT1 or a different epoch."),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print("wrote {}".format(args.output))
    print("ep4-6 Overall {:.4f} vs seed0 {:.4f} ({:+.4f}); vs 3seed mean {:+.4f}".format(
        overall["doppler"]["window_ep4_6"]["mean"],
        overall["baseline_seed0_ep4_6"],
        overall["delta_vs_seed0"], overall["delta_vs_three_seed_mean"]))
    print("peak {:.4f}@ep{}; Cyc delta {:+.4f}".format(
        overall["doppler"]["all_epoch_peak_ep1_6"]["value"],
        overall["doppler"]["all_epoch_peak_ep1_6"]["epoch"],
        deltas["cyclist_3d_moderate_loose"]))


if __name__ == "__main__":
    main()
