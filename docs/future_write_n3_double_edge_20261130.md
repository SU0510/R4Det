# N=3 double-edge future-write (implementation record, 2026-11-30)

## Scope and control

- Base control: `configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py`
- Treatment: `configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_future_write_n3.py`
- Unique modeling delta: `temporal_fusion.future_write_*` (`future-write head + two-edge loss`).
- Unchanged: N=3, `rssm_bptt_steps=0`, pretrained initialization,
  samples/GPU, workers, LR, scheduler, horizon, GA, seed and deterministic flags.

## Edge definition and labels

The two supervised edges are consecutive and directed old -> new:

| edge | frames | temporal weight |
|---|---|---:|
| old | `t-2 -> t-1` | 1 |
| recent | `t-1 -> t` | 2 |

Each valid sample greedily matches source GT to **same-class** target GT by
nearest LiDAR BEV centre within `<= 2.0 m` (deterministic one-to-one, nearest
first, source/target index as tie breakers). Only matched pairs supervise.
For each pair the displacement `target_centre - source_centre` is computed, the
per-sample median displacement vector is treated as the dominant ego/scene
flow and subtracted, and the scalar residual `||disp - flow||` measures how far
the object moved relative to its own clip. Residuals are pooled across the
batch and split at their median: the top `ceil(n/2)` are positive, the rest
negative. Samples with fewer than two matched pairs (cannot estimate a flow)
and samples with degenerate identical residuals (no relative-motion signal)
are dropped. Missing/invalid frames are masked out and never converted into
negatives.

The head samples a `3x3` average of `h/z` around each source centre
(`future_write_context_radius=1`), matching the preregistered 3x3 state-context
contract rather than the earlier reference implementation's no-op radius.

Matching limitation: this is centre-distance matching in the LiDAR BEV plane;
it does not check box size, yaw, velocity, occlusion, or identity across a
track, so the label is a **relative-motion proxy**, not a verified track
association. The 2 m gate is explicit in the treatment config and must stay
fixed for the matched comparison.

## Sparse-supervision fix (2026-11-30)

The preregistered persistence label ("present within 2 m in the next frame")
was degenerate on TJ4D. A full-train scan of all consecutive frame pairs
(5,672 pairs / 24,095 source objects) gave **96.2 % positive** at the 2 m gate
(Cyclist 97.9 %, Pedestrian 98.6 %, Car 95.2 %, Truck 95.3 %), so most
per-GPU batches contained only positives. With the class-balanced BCE gated on
both classes present, the GPU6 smoke saw `loss_rssm_future_write == 0` on
**6/8** iterations and never supervised both edges in one batch. Opening BCE
on all-positive batches would collapse the head to a constant positive logit,
so the fix changes the target rather than the gate.

Why the median split and not a fixed threshold: per-clip median displacement
ranged from 0.067 m (p5) to 1.188 m (p95) due to ego speed, so any absolute
threshold makes roughly half the clips single-class (measured: ~44-50 % of
clips all-one-class for thresholds 0.15-0.30 m). Removing the per-sample median
displacement vector and splitting the residual at its batch median keeps both
classes. The residual is also not a range shortcut: correlation of the
flow-removed residual with range is -0.03, and with forward distance 0.005.

Real-data validation of the new builder (CPU, real `Tr_velo_to_cam` to LiDAR,
real `point_cloud_range`, 2-sample batches): 1,188/1,410 (84.3 %) consecutive
batches have both classes; only 1/1,410 is residual-degenerate and the rest are
object-poor clips with `<2` matched pairs in both samples. Real training
shuffles clips (`DistributedGroupSampler`), so independent-sample coverage is
~`1 - 0.15^2 ≈ 98 %`, versus 25 % before.

## Compute graph and gradient boundary

The main detector still runs N=3 with `rssm_bptt_steps=0`: history backbone /
LACA / main BEV outputs remain outside the graph. The detector records detached
pre-fusion BEV observations for `t-2` and `t-1`. After the history pass it runs
a private future-only RSSM rollout from a detached zero clip-entry state:

```
o_(t-2).detach, o_(t-1).detach
          |
          v
alignment -> encoder -> posterior mean -> transition
    s_(t-2) = RSSM_write(o_(t-2), s_entry)
    s_(t-1) = RSSM_write(o_(t-1), s_(t-2))   # BPTT retained
          |                         |
          +---- future head at source GT centres
                    old = 1/3, recent = 2/3 after effective-edge normalization
```

The target frame `t` is **not** an input: its observation, radar, posterior and
detector graph are not touched. Only target GT builds persistence labels.

Future loss can update the RSSM encoder, deformable alignment, transition,
posterior mean and future-write head. It cannot update camera/radar backbones,
LACA, the detector/heads, the RSSM decoder, reconstruction path or output
projection. Input observations are detached inside the branch, so no detector
graph is connected. BN runs in eval mode only for the private branch; running
statistics, BN train flags, persistent `h/z`, and CPU RNG are restored/unchanged.

## Loss and logging

- Each edge uses class-balanced BCE: mean positive BCE and mean negative BCE
  are averaged with equal class weight.
- Edges with empty candidates or only one class contribute zero and are excluded
  from temporal weight normalization; they are still logged with valid/positive/
  negative counts.
- Available edges are normalized by their weights. With both edges active the
  combined loss is `(1/3) * old + (2/3) * recent`; with one active edge its
  effective weight is 1.
- Per-edge logs: `stat_future_write_{old,recent}_{bce,valid,pos,neg,available,logit_std}`.
- Overall logs: `loss_rssm_future_write`, `stat_future_write_bce`,
  `stat_future_write_valid_edges`. Diagnostics must not contain `loss` because
  mmdet's `_parse_losses` sums every key containing that substring into the
  reported total.
- The pending loss is popped exactly once by current-frame `extract_feat` and is
  cleared by `reset_state`; there is no cross-iteration carry.

## Validation performed

- `py_compile`: passed for implementation, tests, CPU smoke, GPU smoke and
  treatment config.
- New tests: `23 passed` (`tests/test_future_write_n3.py`), adding to the prior
  coverage: `all_matched_objects_still_yield_balanced_labels` (the 6/8
  failure mode: every object persists, loss must stay `> 0` with both
  classes), `relative_motion_removes_per_sample_ego_flow` (common ego shift is
  dropped, differential motion is kept), `median_split_labels_deterministic_and_balanced`,
  and `sample_with_single_match_is_skipped`.
- Existing RSSM regression script: `85 tests` passed
  (`mmdet3d/models/fusion_layers/test_rssm_fusion.py`, CPU with no GPU use).
- CPU toy smoke: `tools/smoke_future_write_n3_20261130.py` passed all checks,
  including `loss_positive`, `old_both_classes`, `recent_both_classes`,
  `grad_finite`, `both_edges_supervised == 2` and `all_matched_labels_balanced`;
  observed `loss_rssm_future_write = 0.0945`, old/recent each 3 pos + 3 neg.
- GPU smoke hard gate: `me_rssm/sanity/smoke_fgfull_gpu.py` now requires (with
  future-write enabled) the future-write loss non-zero on at least
  `ceil(iters/2)` iterations, `old+recent` supervised together at least once,
  and all future-write graph gradients finite. It fails the smoke otherwise.
- Full treatment model CPU build: passed; 57,406,681 parameters, future head
  66,049 parameters, `torch.cuda.is_initialized() == False`.
- Full base/treatment CPU state comparison: 1,127 shared tensors,
  `missing=0`, `mismatch=0`; treatment adds exactly 6
  `temporal_fusion.future_write_head.*` tensors. Evidence:
  `docs/evidence/future_write_n3_20261130/full_model_cpu_build.json`.
- Post-fix GPU6 real-data smoke (2026-11-30, physical UUID
  `GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2`, 8 iters, samples_per_gpu=2):
  `nonzero 7/8`, `both-edges 7/8`, `grad_finite=True`, peak 15.49 GiB,
  2/2 val forwards OK. Every supervised edge logged 15 pos + 15 neg;
  iter-1 combined loss 0.0890 = (1/3)·0.0925 + (2/3)·0.0872. Log:
  `docs/evidence/future_write_n3_20261130/gpu6_smoke_fixed_20261130.log`.
- Diagnostic stat keys are named `stat_future_write_bce` /
  `stat_future_write_{old,recent}_bce`: mmdet `_parse_losses` sums every key
  containing `loss`, so the earlier `stat_*_loss` names inflated the reported
  total loss (gradients were detached and unaffected). A regression asserts no
  non-`loss_*` key in the training dict contains that substring.

The CPU smoke is not a full detector/backbone run and says nothing about AP.
Before launch, the main agent still must run the repository's GPU6 base-vs-
treatment smoke/parity gate under the prescribed systemd launch protocol.

## Formal comparison command draft (do not run here)

`tools/dist_train_runtime.sh` enforces `CUDA_VISIBLE_DEVICES` in `{5,6,7}` and
relies on `python` being on `PATH`, so it **cannot** run a UUID-locked systemd
unit (it exits `Only GPUs 5/6/7 allowed` and has no `python` under systemd).
The form below reproduces the launcher body with the absolute r4det
interpreter so physical GPU6 is pinned by UUID regardless of enumeration order.

Preflight smoke on the same physical UUID (must pass before any run):

```bash
repo=/home/lurui/workspace/R4Det
gpu_uuid=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2  # physical GPU6
config=configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_future_write_n3.py
loginctl show-user lurui -p Linger   # must be yes
rtk proxy env CUDA_VISIBLE_DEVICES="$gpu_uuid" PYTHONWARNINGS=ignore \
  /home/lurui/envs/miniforge3/envs/r4det/bin/python \
  me_rssm/sanity/smoke_fgfull_gpu.py 8 "$config"
# pass gate: nonzero >= 4/8, both-edges >= 1, grad_finite=True
```

Formal paired runs (one physical GPU, sequential, same protocol).  Start
exactly **one** arm per invocation; the treatment unit must not be started
until the base unit has finished (`systemctl --user is-active` reports
`inactive`/`failed`) and its curve has been reviewed.  The unit runs
`tools/run_arm_systemd.sh`, which adds `--resume-from WORK_DIR/latest.pth`
when a checkpoint exists, so `Restart=on-failure` continues a crashed run
instead of retraining from epoch 0; a normal exit (code 0) is never restarted.

```bash
repo=/home/lurui/workspace/R4Det
gpu_uuid=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2

launch_arm () {  # $1=unit $2=config $3=workdir $4=master_port
  systemd-run --user --unit="$1" \
    --property=WorkingDirectory="$repo" \
    --setenv=CUDA_VISIBLE_DEVICES="$gpu_uuid" \
    --setenv=TMPDIR=/tmp \
    --setenv=NUMBA_CUDA_FORCE_PTX_VERSION=82 \
    --setenv=NCCL_P2P_DISABLE=1 --setenv=NCCL_IB_DISABLE=1 \
    --setenv=OMP_NUM_THREADS=1 --setenv=MKL_NUM_THREADS=1 \
    --setenv=PYTHONFAULTHANDLER=1 --setenv=NATTEN_LOG_LEVEL=critical \
    --setenv=PYTHONPATH="$repo" \
    --property=Restart=on-failure --property=RestartSec=30 \
    --property=StartLimitIntervalSec=600 --property=StartLimitBurst=3 \
    "$repo/tools/run_arm_systemd.sh" "$2" "$3" "$4"
}

# Step 1 only: base. Start treatment only after this unit has completed and
# the base curve has been reviewed.
launch_arm fw-n3-base-24e-seed0 \
  configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py \
  /data/lurui/work_dirs/future_write_n3_base_24e_seed0_20261130 29511

# Step 2 (later, never concurrently): treatment.
launch_arm fw-n3-treatment-24e-seed0 \
  configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_future_write_n3.py \
  /data/lurui/work_dirs/future_write_n3_treatment_24e_seed0_20261130 29512
```

Then verify per the repository launch rules: unit `ActiveState/SubState`,
`MainPID`, `/proc/<MainPID>/cgroup` under `user@1001.service/app.slice/`,
runtime receipt `running`, physical UUID, and the first finite iteration.
