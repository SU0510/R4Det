#!/usr/bin/env python
"""Diagnostic entry: byte-for-byte legacy exec semantics, forced anomaly mode.

Why this exists (section 104.20, 2026-10-14):
  `tools/dist_train.sh` (legacy) is healthy; `tools/dist_train_runtime.sh`
  (runpy wrapper, commit c85516b) collapses ep1 -- independently of the
  bs4/active/BPTT0 flags, the fusion file version and the anomaly setting.
  This entry keeps the legacy execution semantics
    * the file is executed with __name__ == "__main__" (so
      `if __name__ == '__main__': main()` runs exactly as in legacy),
    * __file__ / sys.argv[0] are the *relative* paths legacy used,
    * sys.path[0] is the `tools/` directory, exactly as `python tools/train_vod.py`,
  and changes exactly one thing: the import-time
  `torch.autograd.set_detect_anomaly(True)` inside tools/train_vod.py is
  redirected to the requested mode.

Usage (inside torch.distributed.launch):
  diag_entry_legacy_exec.py --anomaly on|off --config CFG --seed 0 ...
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[2]
ENTRY_REL = "tools/train_vod.py"

# Legacy semantics include tools/train_vod.py's FIRST action: set the
# repo-root training_old_version flag before anything imports mmdet3d.  Spawned
# dataloader workers re-execute __main__.__file__ (this file) and would
# otherwise leave the flag False, silently switching
# mmdet3d.core.bbox.structures.* to the current box3d implementation
# (docs/training_runs_full.md 104.20.10).
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import training_old_version  # noqa: E402
training_old_version.use_old_version()


def run_entry(argv=None):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--anomaly", choices=("on", "off"), required=True)
    options, forwarded = parser.parse_known_args(argv)

    entry = ROOT / ENTRY_REL
    desired = options.anomaly == "on"
    original = torch.autograd.set_detect_anomaly

    def forced(enabled=True, check_nan=True):
        # train_vod.py calls this at import time with True; honour the request.
        original(desired, check_nan=check_nan)

    torch.autograd.set_detect_anomaly = forced
    old_argv = list(sys.argv)
    old_path0 = sys.path[0]
    tools_dir = str(ROOT / "tools")
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    sys.path[0] = tools_dir
    sys.argv = [ENTRY_REL] + forwarded
    namespace = {
        "__name__": "__main__",
        "__file__": ENTRY_REL,
        "__builtins__": __builtins__,
        "__doc__": None,
        "__package__": None,
        "__spec__": None,
        "__loader__": None,
    }
    try:
        code = compile(entry.read_text(), ENTRY_REL, "exec")
        exec(code, namespace)
    finally:
        torch.autograd.set_detect_anomaly = original
        sys.argv = old_argv
        sys.path[0] = old_path0


if __name__ == "__main__":
    run_entry()
