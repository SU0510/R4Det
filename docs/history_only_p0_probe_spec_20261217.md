# P0 history-only RSSM consumer short-probe spec (2026-12-17)

Read-only / short dry-run feasibility probes before any training arm. No
model weights updated; no formal training launched. GPU5 only when free.

## Ready scripts

- `tools/probe_history_only_p0_20261217.py` — P0-1 leakage, P0-3 gradient path,
  P0-4 input contract/normalization.
- `tools/run_history_only_p0_gpu5_20261217.sh` — guarded launcher (physical
  GPU5 UUID `GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745`; aborts if used >500 MiB).
  Runs 2-sample smoke then 8-sample full; evidence under
  `docs/evidence/history_only_p0_20261217/`.

## Prototype strict history-only branch (probe-only)

At current frame, before ordinary fusion:

```text
h_next = transition(z_{t-1}, h_{t-1})   # identity alignment, no current feat
mu_p   = prior_mu(h_next)
S_hist = output_proj(mu_p)
```

No current-frame `feat`, no `encoder`, no posterior, no `_deform_align` offset
from current feat. This is a probe prototype, not a production module.

## P0-1 — strict history-only leakage

- normal vs `current_feat_perturb` (current feat flipped along W before
  ordinary fusion; strict branch computed from pre-current h/z):
  **S_hist rel-L2 must be 0**; ordinary output B/O changes.
- normal vs `normal_repeat`: determinism sanity (S_hist rel-L2 = 0).
- normal vs `history_reset` / `state_transplant`: strict branch must change
  (history sensitivity), transplant donor excluded from comparison.
- Gate: leak check exact; if not, stop and fix branch before any training.

## P0-3 — dry-run gradient path

Probe-only `Conv1x1 + MSE to zeros` aux head on `S_hist`; `torch.autograd.grad`
without optimizer step/weight update. Check:

- `transition`, `prior_mu`, `output_proj`, `aux_head` gradients non-zero;
- `encoder`, `posterior_*`, `align_*`, `prior_logstd` unused/zero;
- no current-feat/posterior path into `S_hist`.
- This is graph-path only, NOT target-quality/AP evidence.

## P0-4 — input contract / normalization

On normal scene report `S_hist` vs B: norm ratio, cos, orth residual, channel
RMS, spatial-DC/channel-common/rank-1 stats, own-RMS normalized norm ratio.
Purpose: avoid the `S≈7×B`, nearly orthogonal input-contract trap from §341.

## P0-2 — object-level target feasibility (next short script)

After P0-1/P0-3 graph gates pass, prepare the object-level target probe:
compare frozen-feature linear/shallow probe on `S_hist` vs `B` for candidate
targets (future existence / occluded existence / center / depth residual /
future write), with history reset as negative control. Gate: history-only
must beat B-only and static baseline; B-only must not saturate oracle.

## Launch (when GPU5 free)

```bash
bash tools/run_history_only_p0_gpu5_20261217.sh
```

Smoke is the 2-sample pass; if any assert/NaN/leak fails, stop; do not launch
formal training.
