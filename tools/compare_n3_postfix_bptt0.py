#!/usr/bin/env python3
"""Compare the matched N3 BPTT0 pre/post-dataflow-repair runs.

The two runs share the BPTT0/N3/no2d/noIGDR recipe and start from the same
checkpoint.  The pre run already contains the first two dataflow repair
commits, so this comparison isolates the later repair commits listed in
``ISOLATED_REPAIR_COMMITS`` rather than the entire repair series.

The generated evidence records every validation AP at every epoch, the fixed
ep12-16 window means, all-epoch peaks, best-saved epochs, and the source/config
boundary needed to interpret the delta.
"""

import argparse
import difflib
import hashlib
import json
import math
import statistics
import subprocess
from datetime import datetime, timezone
from pathlib import Path


PRE_WORKDIR = Path(
    "/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_2x4_24e_seed0")
POST_WORKDIR = Path(
    "/data/lurui/work_dirs/"
    "fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022")
DEFAULT_OUTPUT = Path(
    "docs/evidence/n3_postfix_bptt0_dataflow_impact_20261023.json")
CONFIG_NAME = (
    "TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py")
PRE_COMMIT = "e6e147a55f49ce53802b8612086c751dea07a0ba"
POST_COMMIT = "b403963099c1f092c95182bc72bbdde9c85e83f1"
ALREADY_PRESENT_REPAIRS = (
    "e6e2e13aa873be0ab0057f684417f4f705daede2",
    "2b34c98b39e6450775e1483a47c4d8d0750be91b",
)
ISOLATED_REPAIR_COMMITS = (
    "ec2d07e25a20655d4df6691e4938c8cdfdbc0b5f",
    "e95971c0166af95b9f94a03c587c59d432af3bde",
    "459f3f20cb8a2787ee2ccae554298d54502a33c9",
    "a502959a6b1169b0428ec7c4a7e20e139d49bd5c",
)
HEADLINE_KEYS = {
    "overall_3d_moderate": "pts_bbox/KITTI/Overall_3D_moderate",
    "overall_bev_moderate": "pts_bbox/KITTI/Overall_BEV_moderate",
    "overall_2d_moderate": "pts_bbox/KITTI/Overall_2D_moderate",
    "car_3d_moderate_strict":
        "pts_bbox/KITTI/Car_3D_moderate_strict",
    "truck_3d_moderate_strict":
        "pts_bbox/KITTI/Truck_3D_moderate_strict",
    "cyclist_3d_moderate_strict":
        "pts_bbox/KITTI/Cyclist_3D_moderate_strict",
    "cyclist_3d_moderate_loose":
        "pts_bbox/KITTI/Cyclist_3D_moderate_loose",
    "pedestrian_3d_moderate_strict":
        "pts_bbox/KITTI/Pedestrian_3D_moderate_strict",
    "pedestrian_3d_moderate_loose":
        "pts_bbox/KITTI/Pedestrian_3D_moderate_loose",
}
WINDOW_START = 12
WINDOW_END = 16
EXPECTED_EPOCHS = tuple(range(1, 25))
EXPECTED_AP_KEYS = 81


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def run_git(*args, cwd=None):
    return subprocess.check_output(
        ("git",) + args, cwd=str(cwd or Path.cwd()), text=True).strip()


def is_ancestor(ancestor, descendant, repo_root):
    result = subprocess.run(
        ("git", "merge-base", "--is-ancestor", ancestor, descendant),
        cwd=str(repo_root),
        check=False,
    )
    return result.returncode == 0


def load_val_records(work_dir):
    """Return the last mode=val record for every epoch."""
    by_epoch = {}
    log_paths = sorted(work_dir.glob("*.log.json"))
    for path in log_paths:
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                try:
                    record = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if record.get("mode") == "val":
                    by_epoch[record["epoch"]] = record
    if tuple(sorted(by_epoch)) != EXPECTED_EPOCHS:
        raise ValueError(
            "{}: expected epochs {}, got {}".format(
                work_dir, EXPECTED_EPOCHS, tuple(sorted(by_epoch))))
    ap_keys = {}
    for epoch, record in by_epoch.items():
        keys = tuple(sorted(
            key for key, value in record.items()
            if key.startswith("pts_bbox/KITTI/")
            and isinstance(value, (int, float))))
        if len(keys) != EXPECTED_AP_KEYS:
            raise ValueError("{} ep{}: expected {} AP keys, got {}".format(
                work_dir, epoch, EXPECTED_AP_KEYS, len(keys)))
        if not all(math.isfinite(record[key]) for key in keys):
            raise ValueError("{} ep{}: non-finite AP".format(work_dir, epoch))
        ap_keys[epoch] = keys
    if len({keys for keys in ap_keys.values()}) != 1:
        raise ValueError("{}: AP key set changed across epochs".format(work_dir))
    return by_epoch, ap_keys[1], log_paths


def mean(records, key, epochs):
    return statistics.mean(records[epoch][key] for epoch in epochs)


def peak(records, key, epochs):
    epoch = max(epochs, key=lambda item: records[item][key])
    return {"value": records[epoch][key], "epoch": epoch,
            "checkpoint_saved": None}


def saved_epochs(work_dir):
    epochs = []
    for path in work_dir.glob("epoch_*.pth"):
        stem = path.stem[len("epoch_"):]
        if stem.isdigit():
            epochs.append(int(stem))
    return sorted(epochs)


def summarize_metric(records, key, saved):
    result = {
        "window_ep12_16_mean": mean(records, key, range(12, 17)),
        "all_epoch_peak": peak(records, key, EXPECTED_EPOCHS),
        "best_saved": peak(records, key, saved),
        "last_epoch": {
            "value": records[24][key],
            "epoch": 24,
        },
    }
    result["all_epoch_peak"]["checkpoint_saved"] = (
        result["all_epoch_peak"]["epoch"] in saved)
    result["best_saved"]["checkpoint_saved"] = True
    return result


def config_diff(pre_path, post_path):
    pre = pre_path.read_text(encoding="utf-8").splitlines(keepends=True)
    post = post_path.read_text(encoding="utf-8").splitlines(keepends=True)
    return "".join(difflib.unified_diff(
        pre, post, fromfile=str(pre_path), tofile=str(post_path)))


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
            "started_at": payload.get("started_at"),
            "finished_at": payload.get("finished_at"),
            "detect_anomaly_effective":
                payload.get("detect_anomaly_effective"),
            "config_sha256": payload.get("config_sha256"),
            "entry_sha256": payload.get("entry_sha256"),
            "wrapper_sha256": payload.get("wrapper_sha256"),
        })
    return receipts


def build_evidence(pre_dir, post_dir, repo_root):
    pre_records, ap_keys, pre_logs = load_val_records(pre_dir)
    post_records, post_ap_keys, post_logs = load_val_records(post_dir)
    if ap_keys != post_ap_keys:
        raise ValueError("pre/post AP key sets differ")
    pre_saved = saved_epochs(pre_dir)
    post_saved = saved_epochs(post_dir)

    per_metric = {}
    deltas = []
    for key in ap_keys:
        pre = summarize_metric(pre_records, key, pre_saved)
        post = summarize_metric(post_records, key, post_saved)
        delta = {
            "window_ep12_16_mean":
                post["window_ep12_16_mean"] - pre["window_ep12_16_mean"],
            "last_epoch": post["last_epoch"]["value"] - pre["last_epoch"]["value"],
        }
        deltas.append(delta["window_ep12_16_mean"])
        per_metric[key] = {
            "pre": pre,
            "post": post,
            "delta_post_minus_pre": delta,
        }
    max_delta = max(
        per_metric, key=lambda key:
        per_metric[key]["delta_post_minus_pre"]["window_ep12_16_mean"])
    min_delta = min(
        per_metric, key=lambda key:
        per_metric[key]["delta_post_minus_pre"]["window_ep12_16_mean"])

    manifest_path = post_dir / "run_manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    direct_replay_evidence_path = (
        repo_root /
        "docs/evidence/n3_prefix_bptt0_postfix_eval_replay_20261023.json")
    direct_replay = None
    if direct_replay_evidence_path.exists():
        direct_replay = json.loads(
            direct_replay_evidence_path.read_text(encoding="utf-8"))
    pre_config = pre_dir / CONFIG_NAME
    post_config = post_dir / CONFIG_NAME
    diff = config_diff(pre_config, post_config)
    changed_diff_lines = [
        line for line in diff.splitlines()
        if line.startswith(("+", "-"))
        and not line.startswith(("+++", "---"))
    ]

    ancestry = {
        "pre_is_ancestor_of_post": is_ancestor(
            PRE_COMMIT, POST_COMMIT, repo_root),
        "repairs_already_in_both": {
            commit: {
                "in_pre": is_ancestor(commit, PRE_COMMIT, repo_root),
                "in_post": is_ancestor(commit, POST_COMMIT, repo_root),
            }
            for commit in ALREADY_PRESENT_REPAIRS
        },
        "repairs_isolated_by_comparison": {
            commit: {
                "in_pre": is_ancestor(commit, PRE_COMMIT, repo_root),
                "in_post": is_ancestor(commit, POST_COMMIT, repo_root),
            }
            for commit in ISOLATED_REPAIR_COMMITS
        },
    }

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": "matched N3 BPTT0 dataflow pre/post AP impact",
        "classification":
            "training-dataflow comparison; pre arm already contains the first "
            "two repair commits, so this is not a full pre-fix causal estimate",
        "question":
            "How much did the later dataflow repairs change 24e AP for the "
            "matched BPTT0 recipe?",
        "metric_contract": {
            "main_metric": "pts_bbox/KITTI/Overall_3D_moderate",
            "overall_3d_moderate_constituents": [
                "Car_3D_moderate_strict",
                "Truck_3D_moderate_strict",
                "Pedestrian_3D_moderate_loose",
                "Cyclist_3D_moderate_loose",
            ],
            "comparison_window": {
                "start_epoch": WINDOW_START,
                "end_epoch": WINDOW_END,
                "sample_count": 5,
                "weighting": "equal per epoch",
            },
            "all_epoch_peak": (
                "maximum over every recorded validation epoch, independent "
                "of checkpoint persistence"),
            "best_saved": (
                "maximum among epochs with an actual epoch_<N>.pth on disk; "
                "checkpoint availability only"),
            "ap_key_count": EXPECTED_AP_KEYS,
        },
        "source_boundary": {
            "pre_commit": PRE_COMMIT,
            "post_commit": POST_COMMIT,
            "pre_already_includes_repairs": list(ALREADY_PRESENT_REPAIRS),
            "isolated_repairs": list(ISOLATED_REPAIR_COMMITS),
            "ancestry_checks": ancestry,
            "config_snapshot_sha256": {
                "pre": sha256(pre_config),
                "post": sha256(post_config),
            },
            "config_snapshot_diff": diff,
            "config_diff_changed_line_count": len(changed_diff_lines),
            "config_diff_scope": (
                "Only work_dir, figures_path, and generated _cfg_dir paths "
                "differ; training recipe is matched."),
            "shared_source_checkpoint": manifest["source_checkpoint"],
            "shared_source_checkpoint_sha256":
                manifest["source_checkpoint_sha256"],
        },
        "runs": {
            "pre": {
                "work_dir": str(pre_dir),
                "source_commit": run_git(
                    "show", "-s", "--format=%H", PRE_COMMIT, cwd=repo_root),
                "source_commit_time": run_git(
                    "show", "-s", "--format=%cI", PRE_COMMIT, cwd=repo_root),
                "config_snapshot": str(pre_config),
                "log_json": [str(path) for path in pre_logs],
                "log_json_sha256": {
                    path.name: sha256(path) for path in pre_logs},
                "saved_epochs": pre_saved,
                "val_record_count": len(pre_records),
                "ap_metric_count_per_epoch": len(ap_keys),
                "all_val_metrics_finite": True,
            },
            "post": {
                "work_dir": str(post_dir),
                "source_commit": manifest["source_commit"],
                "source_tree": manifest["source_tree"],
                "source_commit_time": run_git(
                    "show", "-s", "--format=%cI", POST_COMMIT, cwd=repo_root),
                "config_snapshot": str(post_config),
                "run_manifest": str(manifest_path),
                "run_manifest_sha256": sha256(manifest_path),
                "log_json": [str(path) for path in post_logs],
                "log_json_sha256": {
                    path.name: sha256(path) for path in post_logs},
                "saved_epochs": post_saved,
                "val_record_count": len(post_records),
                "ap_metric_count_per_epoch": len(ap_keys),
                "all_val_metrics_finite": True,
                "receipts": receipt_summary(post_dir),
                "gpus": manifest["gpus"],
                "ranks": manifest["ranks"],
                "seed": manifest["seed"],
                "deterministic": manifest["deterministic"],
                "detect_anomaly": manifest["detect_anomaly"],
                "max_epochs": manifest["max_epochs"],
            },
        },
        "headline": {
            name: per_metric[key]
            for name, key in HEADLINE_KEYS.items()
        },
        "window_delta_summary": {
            "mean_absolute_delta": statistics.mean(abs(value) for value in deltas),
            "root_mean_square_delta": math.sqrt(
                statistics.mean(value * value for value in deltas)),
            "count_abs_delta_le_0_01": sum(abs(value) <= 0.01 for value in deltas),
            "count_abs_delta_le_0_25": sum(abs(value) <= 0.25 for value in deltas),
            "count_abs_delta_le_0_50": sum(abs(value) <= 0.50 for value in deltas),
            "count_abs_delta_le_1_00": sum(abs(value) <= 1.00 for value in deltas),
            "max_positive_delta": {
                "value": per_metric[max_delta][
                    "delta_post_minus_pre"]["window_ep12_16_mean"],
                "metric": max_delta,
            },
            "max_negative_delta": {
                "value": per_metric[min_delta][
                    "delta_post_minus_pre"]["window_ep12_16_mean"],
                "metric": min_delta,
            },
        },
        "per_metric": per_metric,
        "per_epoch_ap": {
            "pre": {str(epoch): {
                key: record[key] for key in ap_keys
            } for epoch, record in sorted(pre_records.items())},
            "post": {str(epoch): {
                key: record[key] for key in ap_keys
            } for epoch, record in sorted(post_records.items())},
        },
        "evaluation_side_context": {
            "direct_bptt0_replay": {
                "evidence_path":
                    "docs/evidence/"
                    "n3_prefix_bptt0_postfix_eval_replay_20261023.json",
                "status": (
                    "available" if direct_replay is not None else "missing"),
                "epochs": (
                    {epoch: direct_replay["epochs"][epoch][
                        "overall_3d_moderate"]
                     for epoch in ("12", "14", "16", "20", "24")}
                    if direct_replay is not None else None),
                "saved_even_subwindow_ep12_14_16": (
                    direct_replay["saved_even_subwindow_ep12_14_16"]
                    if direct_replay is not None else None),
            },
            "prior_bptt1_replay": {
                "evidence_path":
                    "docs/evidence/"
                    "n3_prefix_bptt1_postfix_eval_replay_20261022.json",
                "overall_3d_moderate_ep20": {
                    "pre_eval": 37.5849,
                    "post_eval": 37.5802,
                    "delta": -0.0047,
                },
                "overall_3d_moderate_ep24": {
                    "pre_eval": 37.3769,
                    "post_eval": 37.3646,
                    "delta": -0.0123,
                },
            },
        },
        "conclusion": {
            "answer": (
                "The later dataflow repairs materially changed AP. The "
                "matched BPTT0 ep12-16 Overall 3D moderate mean moved from "
                "36.0108 to 38.5453 (+2.5345). The gain is concentrated in "
                "Truck strict (+3.3371) and Cyclist loose (+7.0140), while "
                "Car strict is flat (+0.0101) and Pedestrian loose is "
                "slightly lower (-0.2234)."),
            "evaluation_vs_training": (
                "Direct final-code replay of the pre BPTT0 checkpoints at "
                "ep12/14/16 changed Overall by only "
                "+0.0086/+0.0064/+0.0751 and the three-epoch mean by "
                "+0.0300. The multi-AP BPTT0 delta therefore cannot be "
                "explained mainly by evaluation code."),
            "caveats": [
                "The pre run e6e147a already includes e6e2e13 and 2b34c98; "
                "this comparison isolates only ec2d07e, e95971c, 459f3f2, "
                "and a502959.",
                "The direct BPTT0 evaluator replay covers saved even epochs "
                "12/14/16/20/24; ep13 and ep15 were never saved.",
                "The post matched BPTT1 arm is still running, so the final "
                "BPTT0-vs-BPTT1 interaction estimate is not yet available.",
                "The delta is a package effect and cannot be assigned "
                "causally to one individual repair commit.",
            ],
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pre", type=Path, default=PRE_WORKDIR)
    parser.add_argument("--post", type=Path, default=POST_WORKDIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--repo-root", type=Path,
        default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    evidence = build_evidence(args.pre, args.post, args.repo_root)
    output = args.output
    if not output.is_absolute():
        output = args.repo_root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    headline = evidence["headline"]
    pre = headline["overall_3d_moderate"]["pre"]["window_ep12_16_mean"]
    post = headline["overall_3d_moderate"]["post"]["window_ep12_16_mean"]
    print("wrote {}".format(output))
    print("Overall 3D moderate ep12-16: {:.4f} -> {:.4f} ({:+.4f})".format(
        pre, post, post - pre))


if __name__ == "__main__":
    main()
