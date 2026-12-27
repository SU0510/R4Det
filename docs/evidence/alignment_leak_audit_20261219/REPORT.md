# Alignment leak audit — A1/A2/A3 (Stage A v4 ep3 warm start)

Date: 2026-12-19 UTC (18:20+8)
GPU: GPU7 (`GPU-a29849fe-add2-351c-878e-b6b103bb091e`)
Status: **read-only audit complete; no optimizer step, no checkpoint saved, no ablation training started.**

## Setup

- Clean architecture snapshot: `/data/lurui/source/r4det_stageB_arch_20261219`
  - `SNAPSHOT_BASE = c737921499d65fd5c10a6b7994599f05cf1c4fe4`
- Checkpoint: `/data/lurui/work_dirs/predpretrain_stageA_v4_global_l1_weighted_seed0_gpu5_20261218/epoch_3.pth`
  - sha256: `e92c925fa29cf067799542de45a136b35fa1cb53ac45171208b3b1e75dfac520`
- Configs:
  - A1: `configs/r4det/TJ4D-R4Det_arch_A1_aligned_bev_18e.py`
  - A2: `configs/r4det/TJ4D-R4Det_arch_A2_aligned_sgcb_18e.py`
  - A3: `configs/r4det/TJ4D-R4Det_arch_A3_strict_bev_18e.py`
- Entry: `/data/lurui/work_dirs/alignment_leak_audit_20261219/probe_alignment_leak.py`
  - includes `training_old_version.use_old_version()`
  - `--strict-deterministic`, `seed=0`, fixed batch-size=1, fixed dataset index `[10188]`
  - one real N=3 sequence forward (`fusion_calls=3`), feature shape `[1, 256, 216, 248]`
  - `L_det_box` from `pts_bbox_head.loss`; backward only for gradient norms.
- JSON: `docs/evidence/alignment_leak_audit_20261219/leak_audit.json`

## 1. Alignment isolation (same main-path `_deform_align`)

Fixed `h_prev/z_prev`, vary only current-frame feature:
- `zero = zeros_like(feat_cur)`
- `other = first history-frame feature` (`first_history_frame`)

Base norms (cur): `h_offset=4750.15`, `z_offset=2211.77`, `h_mask_mean=0.0465`,
`h_aligned=238.98`, `z_aligned=319.07`, `mu_p=1824.93`.

| Quantity | feat_zero | feat_other |
|---|---:|---:|
| `h_offset` rel-L2 / max-abs | **0.9746** / 309.34 | **0.1195** / 22.89 |
| `z_offset` rel-L2 | **0.9413** | **0.2036** |
| `h_mask` abs mean-diff / max-diff | 0.3585 / 0.8869 | 0.0240 / 0.9124 |
| `z_mask` max-diff | 0.999999 | 0.9704 |
| `h_aligned` rel-L2 / max-abs | **3.631** / 2.170 | **0.8888** / 2.680 |
| `z_aligned` rel-L2 | **5.422** | **0.8707** |
| `mu_p` rel-L2 / max-abs | **1.3385** / 5.016 | **0.6860** / 6.623 |

All three arms share the same main path and produce identical isolation numbers.
This confirms current-frame dependence at all three levels:
1. `_deform_align` offset/mask depends on current `feat`;
2. `h_aligned/z_aligned` inherit the dependence;
3. `transition -> prior_mu` inherits it: `mu_p` changes strongly.

## 2. Consumer leakage

### A1 (`bev_residual`)

- `_last_aligned_prior_mu` inherits the full leak:
  - zero: rel-L2 **1.3385** (max-abs 5.016)
  - other: rel-L2 **0.6860** (max-abs 6.623)
- `aligned_prior_output()` residual is **0.0** for both variants at clean init because
  `aligned_prior_gate` is zero-initialized (`gate_abs_mean=0`, `residual_norm=0`).
  Therefore the A1 residual-output leak is **not directly observable at clean init**;
  once the gate opens it will inherit the `mu_p` dependence above.
- A1 initialized keys missing from StageA ckpt: 5 (`aligned_prior_readout.*`,
  `aligned_prior_gate.s_conv.*`, `stat_conv.*`), expected new consumer params.
- `L_det_box` gradients at init: `align_h_offset_mask=0.3913`,
  `align_h_deform_conv=0.0738`, `align_z_offset_mask=1.1265`,
  `align_z_deform_conv=0.2288`, `transition=0.2267`, `prior_mu=0.0`,
  `encoder=1.5070`, `posterior_mu=1.6080`, `output_proj=1.2297`,
  `aligned_prior_gate=1.1766`, `aligned_prior_readout=0.0`.

### A2 (`sgcb_readout`)

- `_last_aligned_prior_mu` inherits the same leak (1.3385 / 0.6860).
- Evidence map output `[1,258,216,248]` changes massively:
  - zero: rel-L2 **0.9835** (max-abs 13.49)
  - other: rel-L2 **0.6280** (max-abs 15.19)
- Missing keys at init: 9 (includes `pts_bbox_head.prior_readout.*` and aligned-prior
  modules), expected new modules.
- `L_det_box` grads: shared align/transition/encoder/posterior/output norms match A1;
  `prior_mu=0.0`, `aligned_prior_readout=0.0`, `aligned_prior_gate=0.0`,
  `pts_bbox_head_prior_readout=6.0115`.

### A3 (strict history control)

- Missing keys at init: 2 (`temporal_fusion.history_gate.weight/bias`), expected zero-init gate.
- `A3_strict_current_feat_swap_max_abs_diff = 0.0`.
- Caveat: `strict_residual_norm = 0.0` at clean init because the strict gate is also
  zero-initialized; this makes the current-feature swap check a **zero-residual**
  check at init. The strict branch code does not read current `feat`; a non-zero-gate
  control should be re-run once the gate is opened/trained.
- `L_det_box` grads: shared align/transition/encoder/posterior/output same;
  `prior_mu=0.0` at init (zero gate blocks prior path); `history_gate=0.9079`.

## 3. Readout / interpretation rules

- **Confirmed current-frame leak in A1/A2 aligned prior (`mu_p`, and A2 evidence)**:
  offset/mask/h_aligned/z_aligned/mu_p all change when current `feat` changes.
- **A1 residual at clean init is zero** because of zero-init gate; do not report A1
  output leak as zero forever; use `_last_aligned_prior_mu` leak as the causal caveat.
- **A3 strict swap is 0.0**, as required, with the zero-residual caveat above.
- **Causality caveat**: A1/A2 aligned prior inherits observation/current-frame
  dependence. Therefore the clean A0–A3 architecture ranking **cannot** be read as
  proof that "aligned prior is better than strict history"; an alignment ablation
  (removing current-frame offset dependence / identity alignment / strict-history prior)
  is required after the clean A0–A3 matrix finishes.
- No ablation training started; per plan, stop after this read-only audit.

## 4. Status

- GPU7: released (1 MiB / 0%).
- Probe: 24.5 s wall time; all three arms completed; `grad_error=null`.
- No changes to `mmdet3d/`, `me_rssm/` or repo commits; no checkpoints saved.
