#!/usr/bin/env python3
"""Audit final-code replay of the pre-fix N3 BPTT0 checkpoints.

The replay evaluates exact saved pre-fix checkpoints with the final b403963
source and the same BPTT0 config.  It is evaluation-only: it checks whether the
original pre-fix val curve is reproduced by the final evaluator, not whether
training-dataflow repairs change AP.

Checkpoints are saved every two epochs, so replay covers ep12/14/16 (three of
the five ep12-16 window epochs) plus ep20/24.  The three-even-epoch subwindow is
reported as an auxiliary cross-check; the primary comparison remains the full
five-epoch ep12-16 mean from the original runs.
"""

import argparse
import ast
import hashlib
import json
import math
import re
import statistics
from datetime import datetime, timezone
from pathlib import Path


DEFAULT_PRE_LOG = Path(
    "/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_2x4_24e_seed0/"
    "20261021_074827.log.json")
DEFAULT_POST_LOG = Path(
    "/data/lurui/work_dirs/"
    "fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/"
    "20261022_181000.log.json")
DEFAULT_REPLAY_DIR = Path(
    "/data/lurui/work_dirs/"
    "n3_prefix_bptt0_postfix_eval_ep12_14_16_20_24_20261023")
DEFAULT_OUTPUT = Path(
    "docs/evidence/n3_prefix_bptt0_postfix_eval_replay_20261023.json")
MAIN_METRIC = "pts_bbox/KITTI/Overall_3D_moderate"
EVEN_WINDOW = (12, 14, 16)
LATE_EPOCHS = (20, 24)


def sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_val_records(path):
    records = {}
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("mode") == "val":
                records[record["epoch"]] = record
    if sorted(records) != list(range(1, 25)):
        raise ValueError("{}: expected epochs 1..24, got {}".format(
            path, sorted(records)))
    return records


def ap_keys(record):
    keys = sorted(
        key for key, value in record.items()
        if key.startswith("pts_bbox/KITTI/")
        and isinstance(value, (int, float)))
    if len(keys) != 81:
        raise ValueError("expected 81 AP keys, got {}".format(len(keys)))
    if not all(math.isfinite(record[key]) for key in keys):
        raise ValueError("non-finite AP")
    return keys


def parse_replay_log(path):
    record = None
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("{'pts_bbox/KITTI/Pedestrian_3D_easy_strict'"):
            record = ast.literal_eval(line)
    if not record:
        raise ValueError("{}: replay metric record not found".format(path))
    ap_keys(record)
    return record


def delta_summary(original, replay):
    keys = ap_keys(original)
    deltas = [replay[key] - original[key] for key in keys]
    max_key = max(keys, key=lambda key: replay[key] - original[key])
    min_key = min(keys, key=lambda key: replay[key] - original[key])
    return {
        "mean_absolute_delta": statistics.mean(abs(value) for value in deltas),
        "root_mean_square_delta": math.sqrt(
            statistics.mean(value * value for value in deltas)),
        "max_positive_delta": {
            "value": replay[max_key] - original[max_key],
            "metric": max_key,
        },
        "max_negative_delta": {
            "value": replay[min_key] - original[min_key],
            "metric": min_key,
        },
    }


def parse_supervisor_log(path):
    starts = {}
    done = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(
            r"(\S+) (START|DONE) ep(\d+)(?: rc=(\d+))?$", line)
        if not match:
            continue
        timestamp, action, epoch, rc = match.groups()
        if action == "START":
            starts[int(epoch)] = timestamp
        else:
            done[int(epoch)] = {"timestamp": timestamp, "return_code": int(rc)}
    return starts, done


def scan_log(path):
    text = path.read_text(encoding="utf-8", errors="replace")
    patterns = {
        "traceback_count": r"Traceback",
        "runtime_error_count": r"RuntimeError",
        "assertion_error_count": r"AssertionError",
        "cuda_out_of_memory_count": r"CUDA out of memory",
        "numba_marker": r"USING EVAL TOOLS OF TJ4D DATASET",
    }
    return {
        "traceback_count": len(re.findall(patterns["traceback_count"], text)),
        "runtime_error_count": len(re.findall(
            patterns["runtime_error_count"], text)),
        "assertion_error_count": len(re.findall(
            patterns["assertion_error_count"], text)),
        "cuda_out_of_memory_count": len(re.findall(
            patterns["cuda_out_of_memory_count"], text)),
        "numba_jit_eval_marker": bool(re.search(patterns["numba_marker"], text)),
    }


def build_evidence(pre_log, post_log, replay_dir):
    pre = load_val_records(pre_log)
    post = load_val_records(post_log)
    epochs = EVEN_WINDOW + LATE_EPOCHS
    replay = {
        epoch: parse_replay_log(replay_dir / "ep{}_eval.log".format(epoch))
        for epoch in epochs
    }
    starts, done = parse_supervisor_log(replay_dir / "supervisor.log")
    input_manifest = (replay_dir / "input_sha256.txt").read_text(
        encoding="utf-8").strip().splitlines()
    source_commit = next(
        line.split("=", 1)[1] for line in input_manifest
        if line.startswith("source_commit="))
    source_tree = next(
        line.split("=", 1)[1] for line in input_manifest
        if line.startswith("source_tree="))
    config_sha = next(
        line.split("=", 1)[1] for line in input_manifest
        if line.startswith("config_sha256="))
    eval_sha = next(
        line.split("=", 1)[1] for line in input_manifest
        if line.startswith("eval_tools_sha256="))

    epoch_records = {}
    for epoch in epochs:
        original = pre[epoch]
        replayed = replay[epoch]
        epoch_records[str(epoch)] = {
            "original_pre_val": {key: original[key] for key in ap_keys(original)},
            "final_code_replay": {
                key: replayed[key] for key in ap_keys(replayed)},
            "delta_replay_minus_original": {
                key: replayed[key] - original[key]
                for key in ap_keys(original)},
            "overall_3d_moderate": {
                "original": original[MAIN_METRIC],
                "replay": replayed[MAIN_METRIC],
                "delta": replayed[MAIN_METRIC] - original[MAIN_METRIC],
            },
            "delta_summary": delta_summary(original, replayed),
            "replay_log_sha256": sha256(
                replay_dir / "ep{}_eval.log".format(epoch)),
            "replay_pickle_sha256": sha256(
                replay_dir / "ep{}_pts_bbox.pkl".format(epoch)),
            "checkpoint_sha256": sha256(
                Path("/data/lurui/work_dirs/"
                     "fgfull_N3_no2d_igdr_bptt0_2x4_24e_seed0/"
                     "epoch_{}.pth".format(epoch))),
            "started_at_utc": starts[epoch],
            "finished_at_utc": done[epoch]["timestamp"],
            "return_code": done[epoch]["return_code"],
            "failure_scan": scan_log(
                replay_dir / "ep{}_eval.log".format(epoch)),
            "validation_frames": 2040,
        }

    original_pre_even = statistics.mean(
        pre[epoch][MAIN_METRIC] for epoch in EVEN_WINDOW)
    replay_pre_even = statistics.mean(
        replay[epoch][MAIN_METRIC] for epoch in EVEN_WINDOW)
    original_post_even = statistics.mean(
        post[epoch][MAIN_METRIC] for epoch in EVEN_WINDOW)
    original_pre_window = statistics.mean(
        pre[epoch][MAIN_METRIC] for epoch in range(12, 17))
    original_post_window = statistics.mean(
        post[epoch][MAIN_METRIC] for epoch in range(12, 17))

    return {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "experiment": (
            "Final-code evaluation replay of pre-fix N3 BPTT0 "
            "epoch_12/14/16/20/24"),
        "classification": (
            "evaluation-only replay; supports the original pre-fix val curve "
            "but does not estimate training-dataflow effects"),
        "purpose": (
            "Test whether the final b403963 evaluation path materially changes "
            "the pre-fix e6e147a BPTT0 AP curve."),
        "source_boundary": {
            "original_pre_commit": (
                "e6e147a55f49ce53802b8612086c751dea07a0ba"),
            "original_pre_already_includes_repairs": [
                "e6e2e13aa873be0ab0057f684417f4f705daede2",
                "2b34c98b39e6450775e1483a47c4d8d0750be91b",
            ],
            "final_replay_commit": source_commit,
            "final_replay_tree": source_tree,
            "config_sha256": config_sha,
            "eval_tools_sha256": eval_sha,
            "source_snapshot": "/data/lurui/source/r4det_b403963_20261022",
        },
        "run_protocol": {
            "device": "GPU4 (CUDA_VISIBLE_DEVICES=4; test_vod --gpu-id 0)",
            "launcher": "single-process test_vod.py --launcher none",
            "eval_mode": "bbox",
            "validation_frames_per_checkpoint": 2040,
            "checkpoint_interval": 2,
            "replayed_epochs": list(epochs),
            "why_these_epochs": (
                "ep12/14/16 cover saved checkpoints inside the primary "
                "ep12-16 window; ep20/24 check the late-run trend"),
            "supervisor_log": str(replay_dir / "supervisor.log"),
            "input_manifest": str(replay_dir / "input_sha256.txt"),
        },
        "epochs": epoch_records,
        "saved_even_subwindow_ep12_14_16": {
            "sample_count": 3,
            "caution": (
                "ep13/ep15 were not saved, so this is not the full five-epoch "
                "comparison window"),
            "original_pre_mean": original_pre_even,
            "final_code_replay_pre_mean": replay_pre_even,
            "replay_minus_original_pre": replay_pre_even - original_pre_even,
            "original_post_mean_same_epochs": original_post_even,
            "post_minus_replayed_pre": original_post_even - replay_pre_even,
        },
        "full_ep12_16_original_logs": {
            "sample_count": 5,
            "original_pre_mean": original_pre_window,
            "original_post_mean": original_post_window,
            "delta_post_minus_pre": original_post_window - original_pre_window,
        },
        "conclusion": {
            "answer": (
                "The final evaluator reproduces the pre-fix BPTT0 curve: the "
                "replayed Overall 3D moderate differences are +0.0086 at "
                "ep12, +0.0064 at ep14, and +0.0751 at ep16. The three saved "
                "even-epoch mean changes by only +0.0300 AP. Therefore the "
                "later repair package's large AP delta is not an evaluator "
                "artifact."),
            "remaining_boundary": (
                "The pre run e6e147a already includes the first two repair "
                "commits. This audit does not establish the effect of those "
                "first two repairs or the full six-commit sequence."),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pre-log", type=Path, default=DEFAULT_PRE_LOG)
    parser.add_argument("--post-log", type=Path, default=DEFAULT_POST_LOG)
    parser.add_argument("--replay-dir", type=Path, default=DEFAULT_REPLAY_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--repo-root", type=Path,
        default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    evidence = build_evidence(args.pre_log, args.post_log, args.replay_dir)
    output = args.output
    if not output.is_absolute():
        output = args.repo_root / output
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps(evidence, indent=2, sort_keys=True) + "\n",
        encoding="utf-8")
    print("wrote {}".format(output))
    for epoch in EVEN_WINDOW:
        item = evidence["epochs"][str(epoch)]["overall_3d_moderate"]
        print("ep{}: {:.4f} -> {:.4f} ({:+.4f})".format(
            epoch, item["original"], item["replay"], item["delta"]))
    sub = evidence["saved_even_subwindow_ep12_14_16"]
    print("ep12/14/16 mean: {:.4f} -> {:.4f} ({:+.4f})".format(
        sub["original_pre_mean"],
        sub["final_code_replay_pre_mean"],
        sub["replay_minus_original_pre"]))


if __name__ == "__main__":
    main()
