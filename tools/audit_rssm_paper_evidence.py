#!/usr/bin/env python3
"""Recheck paper claims against frozen run logs without changing a detector."""

import argparse
import hashlib
import json
import math
import statistics
from datetime import datetime, timezone
from pathlib import Path

try:
    from .analyze_candidate_geometry_probe import build_gate, write_json
    from .build_n3_postfix_matched24e_evidence import (
        HEADLINE_KEYS, load_val_records, metric_summary, receipt_summary,
        saved_epochs, sha256,
    )
except ImportError:
    from analyze_candidate_geometry_probe import build_gate, write_json
    from build_n3_postfix_matched24e_evidence import (
        HEADLINE_KEYS, load_val_records, metric_summary, receipt_summary,
        saved_epochs, sha256,
    )

PREFIX = "pts_bbox/KITTI/"
MAIN = PREFIX + "Overall_3D_moderate"
WINDOWS = {"ep12_16": (12, 16), "ep12_18": (12, 18), "ep18_24": (18, 24)}
DIAGNOSTICS = (
    "stat_kl_raw_mean", "stat_kl_effective_mean", "stat_clamped_ratio",
    "stat_mu_diff_sq", "stat_posterior_std", "stat_prior_std",
    "loss_rssm_recon",
)


def paired_summary(deltas):
    """Three independent paired producer seeds, never epochs as replicates."""
    if len(deltas) != 3 or not all(math.isfinite(x) for x in deltas):
        raise ValueError("expected three finite paired seed deltas")
    mean = statistics.mean(deltas)
    std = statistics.stdev(deltas)
    half_width = 4.302652729911275 * std / math.sqrt(3)
    return dict(deltas=deltas, mean=mean, sample_std=std,
                t95_df2_interval=[mean - half_width, mean + half_width],
                positive=sum(x > 0 for x in deltas),
                negative=sum(x < 0 for x in deltas))


def logged_diagnostics(paths):
    """Epoch-equal means of sampled logger records, not full-batch statistics."""
    grouped = {}
    for path in paths:
        for line in path.read_text().splitlines():
            record = json.loads(line)
            if record.get("mode") != "train":
                continue
            epoch = int(record["epoch"])
            for key in DIAGNOSTICS:
                if key in record:
                    value = float(record[key])
                    if not math.isfinite(value):
                        raise ValueError("non-finite training diagnostic: " + key)
                    grouped.setdefault(key, {}).setdefault(epoch, []).append(value)
    result = {}
    for key, epochs in grouped.items():
        means = {str(e): statistics.mean(v) for e, v in sorted(epochs.items())}
        result[key] = dict(per_epoch_logged_mean=means,
                           logged_count={str(e): len(v) for e, v in epochs.items()},
                           windows={})
        for name, (lo, hi) in WINDOWS.items():
            if all(str(e) in means for e in range(lo, hi + 1)):
                result[key]["windows"][name] = statistics.mean(
                    means[str(e)] for e in range(lo, hi + 1))
    return result


def audit_run(reference):
    work_dir = Path(reference["work_dir"])
    records, keys, paths = load_val_records(work_dir)
    expected = {item["path"]: item["sha256"] for item in reference["log_sources"]}
    actual = {str(path): sha256(path) for path in paths}
    if actual != expected:
        raise ValueError("raw log set or SHA256 drift: " + str(work_dir))
    saved = saved_epochs(work_dir)
    if not saved:
        raise ValueError("no retained checkpoints: " + str(work_dir))
    windows = {
        name: {key: statistics.mean(records[e][key] for e in range(lo, hi + 1))
               for key in keys}
        for name, (lo, hi) in WINDOWS.items()
    }
    for name, archived in reference["windows"].items():
        for metric, value in archived["means"].items():
            if not math.isclose(windows[name][PREFIX + metric], value, abs_tol=1e-9):
                raise ValueError("archived window disagrees with raw logs")
    return dict(
        work_dir=str(work_dir), log_sources=actual,
        receipts=receipt_summary(work_dir), retained_checkpoint_epochs=saved,
        windows=windows,
        headline={name: metric_summary(records, key, saved)
                  for name, key in HEADLINE_KEYS.items()},
        per_epoch_ap={str(e): {k: records[e][k] for k in keys} for e in sorted(records)},
        logged_diagnostics=logged_diagnostics(paths),
    )


def audit(phase1_path, geometry_path):
    # Read each index once: other chats may be updating their own evidence.
    phase1_bytes = phase1_path.read_bytes()
    geometry_bytes = geometry_path.read_bytes()
    phase1 = json.loads(phase1_bytes)
    geometry = json.loads(geometry_bytes)
    runs = {arm: {seed: audit_run(run) for seed, run in seeds.items()}
            for arm, seeds in phase1["runs"].items()}
    if any(set(runs[arm]) != {"0", "1", "2"} for arm in ("RSSM", "GRU")):
        raise ValueError("expected producer seeds 0/1/2 in both arms")
    paired = {
        window: {
            key: paired_summary([
                runs["RSSM"][str(s)]["windows"][window][key] -
                runs["GRU"][str(s)]["windows"][window][key] for s in range(3)
            ]) for key in runs["RSSM"]["0"]["windows"][window]
        } for window in WINDOWS
    }
    gate = build_gate(geometry["analysis_result"]["details"])
    return dict(
        schema_version=1, created_at_utc=datetime.now(timezone.utc).isoformat(),
        scope="Read-only raw-log and evidence-integrity audit; no inference or training",
        sources={str(phase1_path.resolve()): hashlib.sha256(phase1_bytes).hexdigest(),
                 str(geometry_path.resolve()): hashlib.sha256(geometry_bytes).hexdigest()},
        runs=runs, paired_windows=paired,
        geometry=dict(recomputed_gate=gate,
                      archived_gate=geometry["gate"],
                      archived_gate_matches_details=gate == geometry["gate"],
                      boundary="GT-selected candidate rows; not deployable candidate selection or AP"),
        headline=dict(primary=paired["ep12_16"][MAIN],
                      archived_verdict=phase1["preregistered_gate"]["verdict"]),
        interpretation_guards=[
            "Logged KL clamp ratios are not foreground-specific gradient measurements.",
            "RSSM versus GRU is a package comparison, not stochastic-state isolation.",
            "Negative carrier probes do not prove information absence.",
            "Three-seed intervals are descriptive and do not establish equivalence.",
            "Best saved uses checkpoints physically retained at audit time, not historical even epochs.",
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase1", type=Path, required=True)
    parser.add_argument("--geometry", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.phase1, args.geometry)
    result["auditor_sha256"] = sha256(Path(__file__))
    write_json(args.out, result)
    print(json.dumps(dict(headline=result["headline"], geometry=result["geometry"]), indent=2))


if __name__ == "__main__":
    main()
