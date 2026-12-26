#!/usr/bin/env python3
"""CPU smoke wrapper for probe_stateful_audit_20261206.py (zero GPU, 1 batch).

The n3v4/n3v3 snapshot's ``mmdet3d.ops.locatt`` asserts
``torch.cuda.is_available()`` at IMPORT time, so a bare
``CUDA_VISIBLE_DEVICES= python probe_stateful_audit...`` dies before doing
anything (documented for h2 in docs/training_runs_full.md section 288.4).
This wrapper applies the same hard-CPU pattern as
tools/probe_h2_auc_20261208.py WITHOUT modifying the audit probe of record
(hash-pinned in the snapshots):

  1. before the probe module is imported: patch
     torch.cuda.is_available -> True and device_count -> 1 (import-time
     assert passes; nothing initializes a CUDA context);
  2. wrap mmcv.runner.load_checkpoint (the probe imports it by name, so the
     patch binds) to flip is_available/device_count back to False/0 AFTER
     the checkpoint load -- from then on every runtime cuda guard takes the
     CPU branch and any UNGUARDED .cuda() raises (fail-fast);
  3. torch.cuda.memory_allocated()/empty_cache() are no-ops while CUDA is
     uninitialized (is_initialized() False), so the probe's memory prints
     stay on CPU.

GPU smoke of the same probe is the GPU pipeline's job (CUDA_VISIBLE_DEVICES
= GPU7 UUID); this wrapper exists only for the phase2 prep-time CPU smoke.

Usage:
  CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=4 python \
    tools/smoke_stateful_audit_cpu_20261208.py -- <audit probe args...>
"""
import runpy
import sys

import torch

_Real_is_available = torch.cuda.is_available
_Real_device_count = torch.cuda.device_count

torch.cuda.is_available = lambda: True     # stage 1: import-time assert
torch.cuda.device_count = lambda: 1

import mmcv.runner as _mmcv_runner  # noqa: E402

_Real_load_checkpoint = _mmcv_runner.load_checkpoint


def _load_checkpoint_then_flip(*args, **kw):
    ret = _Real_load_checkpoint(*args, **kw)
    # stage 2: flip AFTER ckpt load -> runtime guards take the CPU branch,
    # unguarded .cuda() raises (zero-GPU guarantee from here on)
    torch.cuda.is_available = _Real_is_available
    torch.cuda.device_count = _Real_device_count
    print('[smoke-wrapper] checkpoint loaded; cuda guards flipped off '
          '(unguarded .cuda() now raises)', flush=True)
    return ret


_mmcv_runner.load_checkpoint = _load_checkpoint_then_flip

# stage 3: the audit probe (unlike the h2 probes) never wraps the model in
# MMDataParallel on --device cpu, so raw DataContainers from the dataloader
# reach the model and R4Det.forward_train crashes ('DataContainer' object
# is not iterable).  Patch build_dataloader (the probe imports it by name)
# so the loader yields CPU-scattered batches -- the exact unwrap the h2
# probes apply per batch (mmcv.parallel.scatter(data, [-1])[0]).
import mmcv.parallel as _mp  # noqa: E402
import mmdet3d.datasets as _m3d  # noqa: E402

_Orig_build_dataloader = _m3d.build_dataloader


class _CPUScatterLoader:
    def __init__(self, loader):
        self._loader = loader

    def __len__(self):
        return len(self._loader)

    def __iter__(self):
        for batch in self._loader:
            yield _mp.scatter(batch, [-1])[0]


def _build_dataloader_cpu(*args, **kw):
    return _CPUScatterLoader(_Orig_build_dataloader(*args, **kw))


_m3d.build_dataloader = _build_dataloader_cpu

if len(sys.argv) < 2:
    raise SystemExit(__doc__)
argv = sys.argv[1:]
if argv and argv[0] == '--':
    argv = argv[1:]  # optional separator between wrapper and probe args
if not argv:
    raise SystemExit(__doc__)
probe_path = argv[0]
sys.argv = [probe_path] + argv[1:]
runpy.run_path(probe_path, run_name='__main__')
