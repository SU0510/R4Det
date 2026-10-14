#!/usr/bin/env python
"""Ep1-only probe helpers: val-1 detection + summary extraction (section 104.19).

Subcommands
-----------
val1     exit 0 iff the run has a completed epoch-1 validation record.
summary  write a JSON summary of the probe (ep1 metrics + training trajectory).
"""
import argparse
import json
import re
import statistics
import sys
from pathlib import Path

CLASSES = ("Car", "Truck", "Pedestrian", "Cyclist")
KEY = "pts_bbox/KITTI/Overall_3D_moderate"
REFERENCES = {
    "known_good_gpmsf_seed0_ep1": 16.7038,
    "all_on_bs4_active_bptt0_ep1": 0.4622,
    "seed1_no2d_igdr_ep1": 17.9825,
}


def newest_json_log(work_dir: Path):
    logs = sorted(work_dir.glob("*.log.json"), key=lambda p: p.stat().st_mtime)
    return logs[-1] if logs else None


def val_records(work_dir: Path):
    path = newest_json_log(work_dir)
    if path is None:
        return []
    out = []
    with open(path, errors="ignore") as stream:
        for line in stream:
            line = line.strip()
            if not line.startswith("{"):
                continue
            try:
                record = json.loads(line)
            except json.JSONDecodeError:
                continue
            if record.get("mode") == "val":
                out.append(record)
    return out


def cmd_val1(args):
    for record in val_records(Path(args.work_dir)):
        if int(record.get("epoch", -1)) == 1 and KEY in record:
            return 0
    return 1


def cmd_summary(args):
    work_dir = Path(args.work_dir)
    records = val_records(work_dir)
    val1 = next((r for r in records if int(r.get("epoch", -1)) == 1
                 and KEY in r), None)
    train_log = work_dir / "train.log"
    text = train_log.read_text(errors="ignore") if train_log.exists() else ""
    iters = re.findall(r"Epoch \[(\d+)\]\[(\d+)/(\d+)\]", text)
    times = [float(v) for v in re.findall(r"(?<!data_)time: ([0-9.]+)", text)]
    memory = [float(v) for v in re.findall(r"memory: ([0-9.]+)", text)]
    loss_cls = [(int(e), int(i), float(v)) for e, i, v in
                re.findall(r"Epoch \[(\d+)\]\[(\d+)/\d+\].*?loss_cls: ([0-9.]+)",
                           text)]
    loss_bbox = [(int(e), int(i), float(v)) for e, i, v in
                 re.findall(r"Epoch \[(\d+)\]\[(\d+)/\d+\].*?loss_bbox: ([0-9.]+)",
                            text)]
    per_epoch = {}
    for epoch, it, total in iters:
        per_epoch[int(epoch)] = (int(it), int(total))
    summary = {
        "name": args.name,
        "work_dir": str(work_dir),
        "config": args.config,
        "stop_reason": args.stop_reason,
        "start_utc": args.start_utc,
        "stop_utc": args.stop_utc,
        "iters_per_epoch": sorted({t for _, t in per_epoch.values()}),
        "last_train": max(per_epoch.items()) if per_epoch else None,
        "s_per_iter_median": round(statistics.median(times), 3) if times else None,
        "s_per_iter_steady": round(statistics.median(times[1:]), 3)
        if len(times) > 1 else None,
        "memory_torch_mib_max": max(memory) if memory else None,
        "epoch_1_ckpt": (work_dir / "epoch_1.pth").exists(),
        "val_epochs": sorted({int(r["epoch"]) for r in records}),
        "references": REFERENCES,
    }
    if val1 is None:
        summary["ep1_val"] = None
        summary["ep1_overall_3d_moderate"] = None
    else:
        summary["ep1_val"] = {
            "iter": val1.get("iter"),
            "overall": {span: val1.get(f"pts_bbox/KITTI/Overall_3D_{span}")
                        for span in ("easy", "moderate", "hard")},
            "overall_bev": {span: val1.get(f"pts_bbox/KITTI/Overall_BEV_{span}")
                            for span in ("easy", "moderate", "hard")},
            "overall_2d": {span: val1.get(f"pts_bbox/KITTI/Overall_2D_{span}")
                           for span in ("easy", "moderate", "hard")},
            "per_class_3d_moderate_strict": {
                c: val1.get(f"pts_bbox/KITTI/{c}_3D_moderate_strict")
                for c in CLASSES},
            "per_class_3D_moderate_loose": {
                c: val1.get(f"pts_bbox/KITTI/{c}_3D_moderate_loose")
                for c in CLASSES},
        }
        summary["ep1_overall_3d_moderate"] = val1.get(KEY)
    summary["loss_cls_trace"] = [
        dict(epoch=e, iter=i, loss_cls=v, loss_bbox=b)
        for (e, i, v), (_, _, b) in zip(loss_cls, loss_bbox)]
    payload = json.dumps(summary, indent=2, sort_keys=True)
    if args.out:
        Path(args.out).write_text(payload + "\n")
    print(payload)
    return 0


def cmd_gate(args):
    """Exit 4 when a pre-registered early-epoch AP floor is violated."""
    rules = {int(k): float(v) for k, v in
             (item.split(":") for item in args.rules.split(","))}
    for record in val_records(Path(args.work_dir)):
        epoch = int(record.get("epoch", -1))
        value = record.get(KEY)
        floor = rules.get(epoch)
        if value is None or floor is None:
            continue
        if value < floor:
            print(f"GATE_TRIPPED epoch={epoch} value={value} floor={floor}")
            return 4
    return 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    val1 = sub.add_parser("val1")
    val1.add_argument("--work-dir", required=True)
    val1.set_defaults(func=cmd_val1)
    summ = sub.add_parser("summary")
    summ.add_argument("--work-dir", required=True)
    summ.add_argument("--name", required=True)
    summ.add_argument("--config", default="")
    summ.add_argument("--stop-reason", default="")
    summ.add_argument("--start-utc", default="")
    summ.add_argument("--stop-utc", default="")
    summ.add_argument("--out", default="")
    summ.set_defaults(func=cmd_summary)
    gate = sub.add_parser("gate")
    gate.add_argument("--work-dir", required=True)
    gate.add_argument("--rules", required=True,
                      help='e.g. "1:5.0,2:10.0" (epoch:AP floor)')
    gate.set_defaults(func=cmd_gate)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
