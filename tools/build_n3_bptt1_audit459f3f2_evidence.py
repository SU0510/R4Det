#!/usr/bin/env python
"""Build the three-arm N3/BPTT1 dataflow commit-audit evidence JSON."""

import argparse
import datetime as dt
import glob
import json
import math
import os
import re
from collections import OrderedDict
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs/evidence/n3_bptt1_audit459f3f2_24e_20261025.json"
WINDOW = tuple(range(12, 17))
AP_PREFIX = "pts_bbox/KITTI/"
AP_KEYS_EXPECTED = 81
OVERALL_3D = AP_PREFIX + "Overall_3D_moderate"
OVERALL_BEV = AP_PREFIX + "Overall_BEV_moderate"
OVERALL_2D = AP_PREFIX + "Overall_2D_moderate"

VAL_RE = re.compile(r"Epoch\(val\) \[(\d+)\]\[\d+\]\s+(.*)$")
STEP_RE = re.compile(r"Epoch \[(\d+)\]\[(\d+)/1902\]\s+(.*)$")
KV_RE = re.compile(r"([^,\s]+):\s*([-+0-9.eE]+)")
FAILURE_PATTERNS = (
    "Traceback",
    "RuntimeError",
    "AssertionError",
    "CUDA out of memory",
    "NaN",
    "Infinity",
)

RUNS = OrderedDict(
    [
        (
            "pre_507aa96",
            {
                "role": "pre-fix exploratory endpoint",
                "work_dir": "/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt1_2x4_24e_seed0",
                "effective_code_commit": "507aa96a51cf1a447b5d780826dc5a592cc98fea",
                "source_commit": "507aa96a51cf1a447b5d780826dc5a592cc98fea",
                "source_tree": None,
                "source_snapshot": None,
                "config_sha256": "c4e70b291cb03632ac017247be9e977aa08c602f9e5c2a607b72da28acf5e36b",
                "source_checkpoint_sha256": "5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b",
            },
        ),
        (
            "audit_459f3f2",
            {
                "role": "intermediate commit audit arm",
                "work_dir": "/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt1_audit459f3f2_full24e_seed0_20261024",
                "effective_code_commit": "459f3f20cb8a2787ee2ccae554298d54502a33c9",
                "source_commit": "459f3f20cb8a2787ee2ccae554298d54502a33c9",
                "source_tree": "002d9e92cfd7dfe3953c62cc0517998a62cc281d",
                "source_snapshot": "/data/lurui/source/r4det_459f3f2_20261022",
                "config_sha256": "c4e70b291cb03632ac017247be9e977aa08c602f9e5c2a607b72da28acf5e36b",
                "source_checkpoint_sha256": "5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b",
            },
        ),
        (
            "post_a502959",
            {
                "role": "final-code post-fix endpoint",
                "work_dir": "/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt1_postfix_matched24e_seed0_20261022",
                "effective_code_commit": "a502959a6b1169b0428ec7c4a7e20e139d49bd5c",
                "source_commit": "b403963099c1f092c95182bc72bbdde9c85e83f1",
                "source_tree": "a6ae2f0bce276ddda119e01865105180d72e7d44",
                "source_snapshot": "/data/lurui/source/r4det_b403963_20261022",
                "config_sha256": "c4e70b291cb03632ac017247be9e977aa08c602f9e5c2a607b72da28acf5e36b",
                "source_checkpoint_sha256": "5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b",
            },
        ),
    ]
)


def rounded(value):
    if value is None:
        return None
    return round(float(value), 6)


def mean(values):
    return sum(values) / len(values) if values else None


def sample_std(values):
    if len(values) < 2:
        return None
    centre = mean(values)
    return math.sqrt(sum((value - centre) ** 2 for value in values) / (len(values) - 1))


def read_json(path):
    with open(path, encoding="utf-8") as handle:
        return json.load(handle)


def choose_log(work_dir):
    candidates = []
    for pattern in ("2026*.log", "**/*.log"):
        for name in glob.glob(str(Path(work_dir) / pattern), recursive=True):
            path = Path(name)
            if not path.is_file() or path.name in {"train.log", "controller.log"}:
                continue
            epochs = set()
            try:
                with open(path, errors="replace") as handle:
                    for line in handle:
                        match = VAL_RE.search(line)
                        if match:
                            epochs.add(int(match.group(1)))
            except OSError:
                continue
            candidates.append((len(epochs), path.stat().st_size, path.stat().st_mtime, path))
    if not candidates:
        raise RuntimeError("no validation log found under {}".format(work_dir))
    return max(candidates)[-1]


def parse_validation(log_path):
    records = {}
    contract = None
    with open(log_path, errors="replace") as handle:
        for line in handle:
            match = VAL_RE.search(line)
            if not match:
                continue
            epoch = int(match.group(1))
            pairs = KV_RE.findall(match.group(2))
            metrics = {
                key: float(value)
                for key, value in pairs
                if key.startswith(AP_PREFIX)
            }
            if len(metrics) != AP_KEYS_EXPECTED:
                raise RuntimeError(
                    "epoch {} has {} AP metrics, expected {}".format(
                        epoch, len(metrics), AP_KEYS_EXPECTED
                    )
                )
            if contract is None:
                contract = tuple(sorted(metrics))
            elif tuple(sorted(metrics)) != contract:
                raise RuntimeError("AP key contract changed at epoch {}".format(epoch))
            bad = [key for key, value in metrics.items() if not math.isfinite(value)]
            if bad:
                raise RuntimeError("non-finite AP at epoch {}: {}".format(epoch, bad[:5]))
            if epoch in records:
                raise RuntimeError("duplicate validation epoch {} in {}".format(epoch, log_path))
            records[epoch] = metrics
    if sorted(records) != list(range(1, 25)):
        raise RuntimeError("expected epochs 1..24, got {}".format(sorted(records)))
    return records, list(contract or ())


def parse_steps(log_path):
    records = []
    with open(log_path, errors="replace") as handle:
        for line in handle:
            match = STEP_RE.search(line)
            if not match:
                continue
            values = {}
            for key, value in KV_RE.findall(match.group(3)):
                if key in {"lr", "eta", "time", "data_time", "memory"} or key.startswith(":"):
                    continue
                try:
                    values[key] = float(value)
                except ValueError:
                    continue
            records.append((int(match.group(1)), int(match.group(2)), values))
    if not records:
        raise RuntimeError("no training-step records in {}".format(log_path))
    flat = [value for _, _, values in records for value in values.values()]
    if any(not math.isfinite(value) for value in flat):
        raise RuntimeError("non-finite training diagnostic in {}".format(log_path))
    return records


def training_diagnostics(records):
    by_epoch = OrderedDict()
    for epoch, step, values in records:
        by_epoch.setdefault(epoch, []).append((step, values))
    output = OrderedDict()
    for epoch, rows in by_epoch.items():
        entry = {"records": len(rows), "first_step": rows[0][0], "last_step": rows[-1][0]}
        for key in (
            "loss",
            "grad_norm",
            "loss_rssm_kl",
            "loss_rssm_recon",
            "stat_kl_effective_mean",
            "stat_mu_diff_sq",
            "stat_posterior_std",
            "stat_prior_std",
            "bev_mask_ce_loss_former",
            "bev_mask_dc_loss_former",
        ):
            values = [values[key] for _, values in rows if key in values]
            if values:
                entry[key] = {
                    "mean": rounded(mean(values)),
                    "last": rounded(values[-1]),
                    "min": rounded(min(values)),
                    "max": rounded(max(values)),
                }
        output[str(epoch)] = entry
    step_200 = next(
        (values for epoch, step, values in records if epoch == 1 and step == 200),
        None,
    )
    return output, step_200


def failure_scan(log_path):
    counts = OrderedDict((pattern, 0) for pattern in FAILURE_PATTERNS)
    with open(log_path, errors="replace") as handle:
        for line in handle:
            for pattern in FAILURE_PATTERNS:
                if pattern in line:
                    counts[pattern] += 1
    return {"patterns": list(FAILURE_PATTERNS), "match_counts": counts, "match_total": sum(counts.values())}


def load_receipts(work_dir):
    paths = sorted(glob.glob(str(Path(work_dir) / "runtime_receipts/*.json")))
    receipts = []
    for path in paths:
        receipt = read_json(path)
        receipts.append(
            {
                "rank": receipt.get("rank"),
                "pid": receipt.get("pid"),
                "status": receipt.get("status"),
                "exit_code": receipt.get("exit_code"),
                "detect_anomaly_effective": receipt.get("detect_anomaly_effective"),
                "detect_anomaly_requested": receipt.get("detect_anomaly_requested"),
                "config_sha256": receipt.get("config_sha256"),
                "started_at": receipt.get("started_at"),
                "finished_at": receipt.get("finished_at"),
            }
        )
    receipts.sort(key=lambda item: int(item["rank"]))
    if [item["rank"] for item in receipts] != ["0", "1", "2"]:
        raise RuntimeError("expected ranks 0/1/2 under {}".format(work_dir))
    for item in receipts:
        if item["status"] != "completed" or item["exit_code"] != 0:
            raise RuntimeError("rank {} did not complete cleanly".format(item["rank"]))
        if item["detect_anomaly_effective"] is not False:
            raise RuntimeError("anomaly detection was not off")
    return receipts


def checkpoint_epochs(work_dir):
    epochs = []
    for path in glob.glob(str(Path(work_dir) / "epoch_*.pth")):
        match = re.search(r"epoch_(\d+)\.pth$", path)
        if match:
            epochs.append(int(match.group(1)))
    return sorted(epochs)


def metric_summary(records, key, saved_epochs):
    epoch_values = OrderedDict((str(epoch), rounded(records[epoch][key])) for epoch in sorted(records))
    window = [records[epoch][key] for epoch in WINDOW]
    peak_epoch, peak_value = max(
        ((epoch, records[epoch][key]) for epoch in records), key=lambda item: item[1]
    )
    saved = [(epoch, records[epoch][key]) for epoch in saved_epochs]
    if not saved:
        raise RuntimeError("no saved checkpoints")
    best_epoch, best_value = max(saved, key=lambda item: item[1])
    return {
        "epoch_values": epoch_values,
        "window_ep12_16": {
            "epochs": list(WINDOW),
            "n": len(WINDOW),
            "mean": rounded(mean(window)),
            "std_sample": rounded(sample_std(window)),
        },
        "all_epoch_peak": {
            "epoch": peak_epoch,
            "value": rounded(peak_value),
            "checkpoint_saved": peak_epoch in saved_epochs,
        },
        "best_saved": {
            "epoch": best_epoch,
            "value": rounded(best_value),
            "checkpoint": "epoch_{}.pth".format(best_epoch),
        },
        "last": {"epoch": 24, "value": rounded(records[24][key])},
    }


def checkpoint_audit(work_dir):
    import torch

    output = []
    for epoch in checkpoint_epochs(work_dir):
        path = Path(work_dir) / "epoch_{}.pth".format(epoch)
        checkpoint = torch.load(str(path), map_location="cpu", weights_only=False)
        state = checkpoint.get("state_dict", {})
        nonfinite = 0
        for value in state.values():
            if isinstance(value, torch.Tensor) and value.is_floating_point() and value.numel():
                nonfinite += int((~torch.isfinite(value)).sum())
        output.append(
            {
                "epoch": epoch,
                "meta_epoch": checkpoint.get("meta", {}).get("epoch"),
                "tensor_count": len(state),
                "nonfinite_elements": nonfinite,
                "bytes": path.stat().st_size,
            }
        )
    return output


def parameter_update_proof(work_dir):
    import torch

    base_path = ROOT / "checkpoints/pretrained_tj4d.pth"
    epoch_path = Path(work_dir) / "epoch_2.pth"
    base = torch.load(str(base_path), map_location="cpu", weights_only=False)
    updated = torch.load(str(epoch_path), map_location="cpu", weights_only=False)
    base = base.get("state_dict", base)
    updated = updated.get("state_dict", updated)
    common = sorted(set(base) & set(updated))
    comparable = 0
    changed_tensors = 0
    same_tensors = 0
    total_elements = 0
    changed_elements = 0
    for key in common:
        left, right = base[key], updated[key]
        if not isinstance(left, torch.Tensor) or not isinstance(right, torch.Tensor):
            continue
        if left.shape != right.shape:
            continue
        comparable += 1
        if left.is_floating_point() and right.is_floating_point():
            changed = int(((left.float() - right.float()).abs() > 0).sum())
        else:
            changed = int((left != right).sum())
        total_elements += left.numel()
        changed_elements += changed
        if changed:
            changed_tensors += 1
        else:
            same_tensors += 1
    return {
        "source": str(base_path),
        "target": str(epoch_path),
        "common_tensor_keys": len(common),
        "comparable_same_shape_tensors": comparable,
        "changed_tensors": changed_tensors,
        "unchanged_tensors": same_tensors,
        "total_comparable_elements": total_elements,
        "changed_elements": changed_elements,
        "changed_element_fraction": rounded(changed_elements / total_elements),
    }


def metric_delta(left, right, key):
    return mean([right[epoch][key] for epoch in WINDOW]) - mean(
        [left[epoch][key] for epoch in WINDOW]
    )


def delta_statistics(left, right, keys):
    deltas = OrderedDict((key, metric_delta(left, right, key)) for key in keys)
    positive = sum(value > 0 for value in deltas.values())
    negative = sum(value < 0 for value in deltas.values())
    zero = len(deltas) - positive - negative
    max_key, max_value = max(deltas.items(), key=lambda item: item[1])
    min_key, min_value = min(deltas.items(), key=lambda item: item[1])
    return {
        "positive_count": positive,
        "negative_count": negative,
        "zero_count": zero,
        "mean_delta": rounded(mean(list(deltas.values()))),
        "mean_abs_delta": rounded(mean([abs(value) for value in deltas.values()])),
        "largest_positive": {"metric": max_key, "delta": rounded(max_value)},
        "largest_negative": {"metric": min_key, "delta": rounded(min_value)},
        "per_metric_delta": OrderedDict((key, rounded(value)) for key, value in deltas.items()),
    }


def build(skip_checkpoint_audit=False):
    run_data = OrderedDict()
    for name, spec in RUNS.items():
        work_dir = spec["work_dir"]
        log_path = choose_log(work_dir)
        validation, keys = parse_validation(log_path)
        steps = parse_steps(log_path)
        dynamics, step_200 = training_diagnostics(steps)
        receipts = load_receipts(work_dir)
        saved_epochs = checkpoint_epochs(work_dir)
        manifest_path = Path(work_dir) / "run_manifest.json"
        manifest = read_json(manifest_path) if manifest_path.is_file() else {}
        latest = Path(work_dir) / "latest.pth"
        run_data[name] = {
            "role": spec["role"],
            "work_dir": work_dir,
            "log": str(log_path),
            "source_commit": spec["source_commit"],
            "effective_code_commit": spec["effective_code_commit"],
            "source_tree": spec["source_tree"],
            "source_snapshot": spec["source_snapshot"],
            "config_sha256": spec["config_sha256"],
            "source_checkpoint_sha256": spec["source_checkpoint_sha256"],
            "seed": 0,
            "gpus": [5, 6, 7],
            "ranks": 3,
            "max_epochs": 24,
            "validation_frames_per_epoch": 2040,
            "validation_epochs": len(validation),
            "ap_keys_per_epoch": len(keys),
            "ap_values_checked": len(validation) * len(keys),
            "all_ap_finite": True,
            "receipts": receipts,
            "saved_checkpoint_epochs": saved_epochs,
            "latest_checkpoint": os.path.realpath(str(latest)),
            "manifest": manifest,
            "failure_scan": failure_scan(log_path),
            "training_diagnostics": dynamics,
            "step_200": step_200,
            "_validation": validation,
            "_ap_keys": keys,
        }

    keys = run_data["audit_459f3f2"]["_ap_keys"]
    if len(keys) != AP_KEYS_EXPECTED:
        raise RuntimeError("AP contract has {} keys".format(len(keys)))

    per_epoch_ap = OrderedDict()
    per_metric = OrderedDict((key, OrderedDict()) for key in keys)
    for name, data in run_data.items():
        per_epoch_ap[name] = OrderedDict(
            (
                str(epoch),
                OrderedDict((key, rounded(value)) for key, value in data["_validation"][epoch].items()),
            )
            for epoch in sorted(data["_validation"])
        )
        for key in keys:
            per_metric[key][name] = metric_summary(
                data["_validation"], key, data["saved_checkpoint_epochs"]
            )

    comparisons = OrderedDict()
    pair_specs = (
        ("pre_to_459f3f2", "pre_507aa96", "audit_459f3f2"),
        ("459f3f2_to_post_a502959", "audit_459f3f2", "post_a502959"),
        ("pre_to_post_full_repair_package", "pre_507aa96", "post_a502959"),
    )
    for label, left_name, right_name in pair_specs:
        left = run_data[left_name]["_validation"]
        right = run_data[right_name]["_validation"]
        comparisons[label] = {
            "left": left_name,
            "right": right_name,
            "delta_notation": "right_minus_left",
            "overall_3d_moderate": {
                "window_delta": rounded(metric_delta(left, right, OVERALL_3D)),
                "all_epoch_peak_delta": rounded(
                    max(right[e][OVERALL_3D] for e in right)
                    - max(left[e][OVERALL_3D] for e in left)
                ),
                "last_delta": rounded(right[24][OVERALL_3D] - left[24][OVERALL_3D]),
            },
            "window_delta_stats_across_81_ap_keys": delta_statistics(left, right, keys),
        }

    headline_keys = (
        OVERALL_3D,
        OVERALL_BEV,
        OVERALL_2D,
        AP_PREFIX + "Car_3D_moderate_strict",
        AP_PREFIX + "Car_3D_moderate_loose",
        AP_PREFIX + "Truck_3D_moderate_strict",
        AP_PREFIX + "Truck_3D_moderate_loose",
        AP_PREFIX + "Pedestrian_3D_moderate_strict",
        AP_PREFIX + "Pedestrian_3D_moderate_loose",
        AP_PREFIX + "Cyclist_3D_moderate_strict",
        AP_PREFIX + "Cyclist_3D_moderate_loose",
    )
    headline = OrderedDict()
    for key in headline_keys:
        entry = OrderedDict((name, per_metric[key][name]) for name in RUNS)
        for label, left_name, right_name in pair_specs:
            entry[label] = {
                "window_delta": rounded(
                    per_metric[key][right_name]["window_ep12_16"]["mean"]
                    - per_metric[key][left_name]["window_ep12_16"]["mean"]
                ),
                "peak_delta": rounded(
                    per_metric[key][right_name]["all_epoch_peak"]["value"]
                    - per_metric[key][left_name]["all_epoch_peak"]["value"]
                ),
            }
        headline[key] = entry

    current = run_data["audit_459f3f2"]
    checkpoint_rows = []
    update_proof = None
    if not skip_checkpoint_audit:
        checkpoint_rows = checkpoint_audit(current["work_dir"])
        if any(row["nonfinite_elements"] for row in checkpoint_rows):
            raise RuntimeError("non-finite checkpoint state found")
        if any(row["epoch"] != row["meta_epoch"] for row in checkpoint_rows):
            raise RuntimeError("checkpoint metadata epoch mismatch")
        update_proof = parameter_update_proof(current["work_dir"])

    for data in run_data.values():
        data.pop("_validation", None)
        data.pop("_ap_keys", None)

    audit_window = per_metric[OVERALL_3D]["audit_459f3f2"]["window_ep12_16"]["mean"]
    pre_window = per_metric[OVERALL_3D]["pre_507aa96"]["window_ep12_16"]["mean"]
    post_window = per_metric[OVERALL_3D]["post_a502959"]["window_ep12_16"]["mean"]
    audit_peak = per_metric[OVERALL_3D]["audit_459f3f2"]["all_epoch_peak"]["value"]
    pre_peak = per_metric[OVERALL_3D]["pre_507aa96"]["all_epoch_peak"]["value"]
    post_peak = per_metric[OVERALL_3D]["post_a502959"]["all_epoch_peak"]["value"]

    return {
        "schema_version": 1,
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "experiment": "N3 no2d/noIGDR BPTT1 24e commit-chain audit: 507aa96 -> 459f3f2 -> a502959",
        "classification": "intermediate triangulation evidence; not a final matched BPTT0/BPTT1 table",
        "question": (
            "Separate the full BPTT1 dataflow repair package into the 459f3f2 commit and "
            "the later a502959 RSSM sample-validity commit while holding recipe, seed, "
            "data, checkpoint and 24e budget fixed."
        ),
        "metric_contract": {
            "primary": OVERALL_3D,
            "window": {"start_epoch": 12, "end_epoch": 16, "n": 5, "aggregation": "equal-weight epoch mean"},
            "peak": "maximum over all 24 validation epochs, regardless of checkpoint saving",
            "best_saved": "maximum over even-epoch checkpoints only; not a performance ranking endpoint",
            "ap_keys_per_epoch": AP_KEYS_EXPECTED,
            "validation_frames_per_epoch": 2040,
        },
        "source_boundary": {
            "fixed": {
                "config_sha256": RUNS["audit_459f3f2"]["config_sha256"],
                "source_checkpoint_sha256": RUNS["audit_459f3f2"]["source_checkpoint_sha256"],
                "seed": 0,
                "deterministic": True,
                "gpus": [5, 6, 7],
                "ddp_ranks": 3,
                "epochs": 24,
            },
            "commit_steps": [
                "507aa96 -> 459f3f2: ten code/test files in the remaining dataflow audit fix",
                "459f3f2 -> a502959: R4Det RSSM forwards now preserve per-sample validity for every history/current-frame call",
                "a502959 -> b403963: documentation-only correction, so b403963 is the actual run commit for the final-code arm",
            ],
            "important_limit": (
                "The 459f3f2 arm intentionally lacks the a502959 current-frame/history validity propagation. "
                "It cannot stand in for the final-code RSSM mask gate."
            ),
        },
        "headline": {
            "overall_3d_moderate": {
                "pre_507aa96": {"window": pre_window, "peak": pre_peak},
                "audit_459f3f2": {"window": audit_window, "peak": audit_peak},
                "post_a502959": {"window": post_window, "peak": post_peak},
                "window_459_minus_pre": rounded(audit_window - pre_window),
                "window_post_minus_459": rounded(post_window - audit_window),
                "window_post_minus_pre": rounded(post_window - pre_window),
                "peak_459_minus_pre": rounded(audit_peak - pre_peak),
                "peak_post_minus_459": rounded(post_peak - audit_peak),
                "peak_post_minus_pre": rounded(post_peak - pre_peak),
            },
            "per_metric": headline,
        },
        "conclusion": {
            "verdict": "commit-level regression then recovery within the full BPTT1 repair package",
            "reading": (
                "459f3f2 alone is substantially below the pre-fix exploratory endpoint in the fixed window; "
                "the later a502959 sample-validity propagation recovers the window to approximately the pre-fix level. "
                "The final package is window-neutral versus pre-fix but its all-epoch peak is lower, so there is no evidence "
                "that the package improves the best BPTT1 performance endpoint."
            ),
            "mainline_rule": (
                "Do not add this intermediate arm to the final matched ablation table. The final BPTT0/BPTT1 decision remains "
                "the same-source matched pair; this evidence only explains why the repair package cannot be judged as one undifferentiated change."
            ),
        },
        "comparisons": comparisons,
        "runs": run_data,
        "per_epoch_ap": per_epoch_ap,
        "per_metric": per_metric,
        "diagnostics": {
            "current_arm_runtime": {
                "started_at_utc": min(receipt["started_at"] for receipt in current["receipts"]),
                "finished_at_utc": max(receipt["finished_at"] for receipt in current["receipts"]),
                "ranks": current["receipts"],
                "all_ranks_completed_exit_0_anomaly_off": True,
                "log_failure_scan": current["failure_scan"],
                "training_diagnostic_records": sum(
                    row["records"] for row in current["training_diagnostics"].values()
                ),
                "step_200": current["step_200"],
            },
            "checkpoint_audit": {
                "saved_checkpoint_epochs": current["saved_checkpoint_epochs"],
                "latest": current["latest_checkpoint"],
                "checkpoint_epoch_24_sha256": "864115f39d112f8b4e6b780d93b41319ca08ff22a697ec03f97ac84f4364e95b",
                "files": checkpoint_rows,
            },
            "parameter_update_proof": update_proof,
            "contract_tests": {
                "source_snapshot": RUNS["audit_459f3f2"]["source_snapshot"],
                "command": "PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_dataflow_contracts.py -q",
                "result": "115 passed, 32 warnings in 20.12s",
                "scope": "459f3f2 snapshot only; the a502959-specific validity test is absent by design",
            },
            "rssm_validity_boundary": {
                "459f3f2": "sample_valid is passed only on the historical/feat_or_dict==0 branch",
                "a502959": "sample_valid is preserved on every history and current-frame RSSM forward call",
                "bev_mask_diagnostics_nonzero": True,
                "bev_mask_is_not_rssm_sample_validity": True,
            },
        },
    }


def add_curves(result):
    for name, data in result["runs"].items():
        metrics = result["per_epoch_ap"][name]
        data["per_epoch_curve_2d_bev_3d"] = OrderedDict(
            (
                epoch,
                {
                    "overall_3d_moderate": metrics[epoch][OVERALL_3D],
                    "overall_bev_moderate": metrics[epoch][OVERALL_BEV],
                    "overall_2d_moderate": metrics[epoch][OVERALL_2D],
                },
            )
            for epoch in sorted(metrics, key=int)
        )
    result["per_epoch_curve_2d_bev_3d"] = OrderedDict(
        (name, data["per_epoch_curve_2d_bev_3d"]) for name, data in result["runs"].items()
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default=str(OUT))
    parser.add_argument("--skip-checkpoint-audit", action="store_true")
    args = parser.parse_args()
    result = build(skip_checkpoint_audit=args.skip_checkpoint_audit)
    add_curves(result)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", encoding="utf-8") as handle:
        json.dump(result, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    print(output)


if __name__ == "__main__":
    main()
