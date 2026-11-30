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

For each edge, source GT centres are labelled positive iff the next frame has
an unused target GT with the **same class label** and LiDAR BEV centre distance
`<= 2.0 m`. Matching is deterministic greedy one-to-one, nearest first, then
source/target index as tie breakers. Unmatched in-range source objects are
valid negatives. Invalid/missing source-target pairs are masked out and are
never converted into negatives.

The head samples a `3x3` average of `h/z` around each source centre
(`future_write_context_radius=1`), matching the preregistered 3x3 state-context
contract rather than the earlier reference implementation's no-op radius.

Matching limitation: this is centre-distance matching in the LiDAR BEV plane;
it does not check box size, yaw, velocity, occlusion, or identity across a
track. Objects that move more than 2 m between adjacent frames are negatives.
The threshold is explicit in the treatment config and must stay fixed for the
matched comparison.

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
- Per-edge logs: `stat_future_write_{old,recent}_{loss,valid,pos,neg,available,logit_std}`.
- Overall logs: `loss_rssm_future_write`, `stat_future_write_loss`,
  `stat_future_write_valid_edges`.
- The pending loss is popped exactly once by current-frame `extract_feat` and is
  cleared by `reset_state`; there is no cross-iteration carry.

## Validation performed

- `py_compile`: passed for implementation, tests and treatment config.
- New tests: `19 passed` (`tests/test_future_write_n3.py`), covering off parity,
  state-dict/init compatibility, edge indices, class/spatial matching,
  DataContainer-like wrapper unwrapping, N=2 single-edge compatibility,
  2:1 normalization, valid/single-class/empty edges, BPTT gradient from recent
  loss to earlier local RSSM, decoder/prior/output/input gradient exclusion,
  BN/RNG/persistent-state parity, 3x3 state context, backward after a later main-frame BN update,
  invalid-frame reset, pending cleanup,
  detector `forward_train` loss merge, and config single-delta.
- Existing RSSM regression script: `85 tests` passed
  (`mmdet3d/models/fusion_layers/test_rssm_fusion.py`, CPU with no GPU use).
- Full treatment model CPU build: passed; 57,406,681 parameters, future head
  66,049 parameters, `torch.cuda.is_initialized() == False`.
- Full base/treatment CPU state comparison: 1,127 shared tensors,
  `missing=0`, `mismatch=0`; treatment adds exactly 6
  `temporal_fusion.future_write_head.*` tensors. Evidence:
  `docs/evidence/future_write_n3_20261130/full_model_cpu_build.json`.
- CPU toy smoke: `tools/smoke_future_write_n3_20261130.py` passed all checks;
  evidence: `docs/evidence/future_write_n3_20261130/cpu_smoke.json`.

The CPU smoke is not a full detector/backbone run and says nothing about AP.
Before launch, the main agent still must run the repository's GPU6 base-vs-
treatment smoke/parity gate under the prescribed systemd launch protocol.

## Formal comparison command draft (do not run here)

Use one physical GPU6 UUID for both arms, sequential, same launcher and systemd
user-service protection. Replace the work-dir names only if an existing
directory collision is found. Before either command, verify
`loginctl show-user lurui -p Linger` is `yes`; after launch verify the unit
cgroup, receipt, physical UUID and first finite iteration per the repository
training-launch rules.

```bash
repo=/home/lurui/workspace/R4Det
gpu_uuid=GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2  # physical GPU6

systemd-run --user --unit=fw-n3-base-24e-seed0 \
  --property=WorkingDirectory="$repo" \
  --setenv=CUDA_VISIBLE_DEVICES="$gpu_uuid" \
  --setenv=TMPDIR=/tmp \
  --property=Restart=on-failure --property=RestartSec=30 \
  --property=StartLimitIntervalSec=600 --property=StartLimitBurst=3 \
  /bin/bash tools/dist_train_runtime.sh \
    configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0.py \
    1 --detect-anomaly off --deterministic --seed 0 \
    --work-dir /data/lurui/work_dirs/future_write_n3_base_24e_seed0_20261130

systemd-run --user --unit=fw-n3-treatment-24e-seed0 \
  --property=WorkingDirectory="$repo" \
  --setenv=CUDA_VISIBLE_DEVICES="$gpu_uuid" \
  --setenv=TMPDIR=/tmp \
  --property=Restart=on-failure --property=RestartSec=30 \
  --property=StartLimitIntervalSec=600 --property=StartLimitBurst=3 \
  /bin/bash tools/dist_train_runtime.sh \
    configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_bptt0_future_write_n3.py \
    1 --detect-anomaly off --deterministic --seed 0 \
    --work-dir /data/lurui/work_dirs/future_write_n3_treatment_24e_seed0_20261130
```
