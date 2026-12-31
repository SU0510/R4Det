# P0 history-only RSSM short probe (2026-12-17, GPU5, read-only)

Tool: `tools/probe_history_only_p0_20261217.py`; launcher:
`tools/run_history_only_p0_gpu5_20261217.sh`; GPU5 UUID
`GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745`; trunk ep13; 8 fixed val samples
(2-sample smoke + full 8, total 39.45s, GPU released). Missing keys 0;
unexpected `pts_bbox_head.sgcb_refiner._kpt_units` (same as earlier probes).
Strict prototype branch (probe-only): `h_next = transition(z_{t-1}, h_{t-1})`
(identity alignment, no current feat) → `prior_mu` → `output_proj` = `S_hist`.

## P0-1 leakage / determinism — PASS

- `normal_repeat`: S_hist rel-L2 = 0 (all 8), cos≈0.999994 (float dot precision), norm ratio 1.0.
- `current_feat_perturb` (current feat flipped, ordinary B perturbs rel-L2
  1.378): S_hist rel-L2 = **0** (all 8), cos≈0.999994, norm ratio 1.0.
  ⇒ no current-feat leakage through the strict prototype branch.
- History sensitivity: `history_reset` rel-L2 median **2.771** (cos .464,
  norm .324); `state_transplant` rel-L2 **0.734** (cos .736; donor excluded,
  n=7). History states do drive S_hist.

## P0-3 gradient path — PASS (graph path only; not target quality/AP)

Probe-only Conv1x1 aux head + MSE-to-zeros; autograd.grad no optimizer step
(2 samples). Grad norms / RMS:

| group | sample0 norm / rms | sample1 norm / rms |
|---|---|---|
| prior_mu | 40.14 / 0.0523 | 35.87 / 0.0467 |
| transition | 65.64 / 0.0349 | 59.41 / 0.0316 |
| output_proj | 56.54 / 0.0736 | 48.58 / 0.0632 |
| aux_head | 196.71 / 12.27 | 169.73 / 10.59 |
| prior_logstd, encoder, posterior_mu/logstd, align_h/z_offset_mask, align_h/z_deform_conv | **0** | **0** |

⇒ aux pressure reaches transition/prior_mu/output_proj, not encoder/posterior/alignment/prior_logstd.

## P0-4 contract / normalization (8 samples)

`S_hist/B` norm median **9.658** (mean 8.831, p10–p90 6.046–11.029);
cos median 0.0182; orth residual over S_hist 0.9998; B channel-common 0.896 /
rank-1 0.934 / spatial-DC 0.0309; S_hist spatial-DC 0.529 / rank-1 0.584 /
channel-common 0.00093; channel RMS median 4.833 vs B 0.560 (8.26×);
after own per-channel RMS normalization S_hist norm / B norm median 1.761.
⇒ strict branch still needs independent normalization before injection.

## Caveats / next

- P0-3 loss is dummy zero target → proves only gradient path, not object target.
- Strict prototype uses identity transition and existing trunk prior_mu;
  not yet a production branch (needs ego-motion/geometry alignment + real target).
- Subset only (8 val samples), no full-val AP.
- Next: P0-2 target feasibility probe (history-only vs B-only vs static baseline
  on object-level/future-existence/occluded-existence targets), then short
  training smoke only after gates pass.
