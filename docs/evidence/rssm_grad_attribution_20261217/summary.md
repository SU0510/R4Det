# RSSM per-loss gradient attribution probe (2026-12-17, GPU5)

Tool: `tools/probe_rssm_grad_attribution_20261217.py`
Question: which RSSM sub-modules receive gradient from each isolated training
loss term, and how much of the KL gradient survives per-element free-nats?

Method (read-only, train mode, 8 batches x bs2 = 16 samples, fixed permutation
seed 0, depth-loss computation stubbed to `{}` because it sits before the RSSM;
BN running buffers restored; no checkpoint written):
- Trunk: `TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py`,
  `trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/epoch_13.pth`
  (workspace code; bptt0, future_write on, 3D box supervision on, kl_scale=1.0).
- Stage A: `TJ4D-R4Det_rssmpretrain_stageA_predictive_2e.py`,
  `predpretrain_stageA_2e_seed0_gpu6_20261217/epoch_1.pth`
  (bptt2, future_write off, foreground-weighted forecast + posterior 4ch recon,
  3D box supervision off, kl_scale=1.0; epoch 1 was the saved checkpoint at
  probe time while the run was in epoch 2).
- Each isolated term is run through its own fresh deterministic forward+
  backward pass (fresh forward is required: `retain_graph` across terms OOMs
  through the checkpointed backbone producers; the bptt2/fw
  `_FutureStateCheckpoint` writes parameter grads as a side effect, so grads
  are read from `p.grad`, not `autograd.grad(inputs=params)`).
- KL raw counterfactual = same batch/seed forward with `fusion.free_nats=0`.

## Module gradient norms (median over 8 batches)

`L2 norm` over all trainable params of the named module. `0` = no grad tensor
or exact zero. Full per-batch numbers, RMS, min/max and param counts are in the
two JSON files.

### Trunk ep13 (bptt0 + future_write)

| term | output_proj | posterior_mu | posterior_logstd | encoder | transition | prior_mu | prior_logstd |
|---|---:|---:|---:|---:|---:|---:|---:|
| `L_det` (total, = box+sgcb) | 0.2762 | 0.3359 | 0.01562 | 0.3471 | 0.2064 | 0 | 0 |
| `L_det_box` (cls+bbox+dir) | 0.1821 | 0.2270 | 0.00881 | 0.2154 | 0.1217 | 0 | 0 |
| `L_det_sgcb` (existence+gate) | 0.1518 | 0.1874 | 0.00896 | 0.1903 | 0.1034 | 0 | 0 |
| `L_KL` (clamped) | 0 | 0.04603 | 0.000406 | 0.00628 | 0.000930 | 0.000997 | 4.23e-5 |
| `L_recon` | 0 | 0.01296 | 0.00132 | 0.00348 | 0.000219 | 0 | 0 |
| `L_props_latter` | 0.00651 | 0.00789 | 0.000471 | 0.00670 | 0.00508 | 0 | 0 |
| `L_props_former` | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

`L_fw` was active in only 3/8 batches (`stat_future_write_valid_edges>0`), so
its median is 0. On the 3 active batches: encoder = 0.0285 / 0.0464 / 0.0219,
transition = 0.0139 / 0.0315 / 0.0109, output_proj = 0, prior = 0.

Requested ratios for `L_det` (median [min, max]):
- `transition / output_proj` = **0.8408** [0.5459, 0.9133]
- `posterior_mu / output_proj` = 1.240 [1.147, 1.324]
- `encoder / output_proj` = 1.305 [1.083, 1.572]
- `prior_mu / output_proj` = **0** (exact zero); `prior_logstd / output_proj` = **0**
- `L_det_box`: transition/out = 0.8314 [0.5442, 1.0867], prior = 0
- `L_det_sgcb`: transition/out = 0.7571 [0.4816, 0.9235], prior = 0

Free-nats clamp suppression (median clamped/raw grad-norm ratio):
`prior_mu 0.00828` [0.00571, 0.01256], `prior_logstd 0.000234`,
`transition 0.00306`, `encoder 0.0188`, `posterior_mu 0.160`,
`posterior_logstd 0.00151`.
Stats: `stat_kl_raw_mean 0.4544`, `stat_kl_effective_mean 1.0003`,
`stat_clamped_ratio 0.99914` (99.914% of elements clamped).

### Stage A ep1 (bptt2 + forecast + posterior recon)

| term | output_proj | posterior_mu | posterior_logstd | encoder | transition | prior_mu | prior_logstd | head |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `L_forecast` | 0 | 0.02747 | 0.000644 | 0.01520 | 0.02406 | 0 | 0 | occ_pred_head 0.06346 |
| `L_post_recon` | 0 | 0.5573 | 0.00769 | 0.4977 | 0.03202 | 0 | 0 | posterior_occ_head 4.053 |
| `L_KL` (clamped) | 0 | 0.1580 | 0.004335 | 0.02920 | 0.002617 | 0.001561 | 0.000568 | — |
| `L_props_latter` | 0.05341 | 0.1668 | 0.001622 | 0.1033 | 0.02709 | 0 | 0 | — |
| `L_props_former` | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

Free-nats clamp suppression (median clamped/raw grad-norm ratio):
`prior_mu 0.01687` [0.01204, 0.02007], `prior_logstd 0.00506`,
`transition 0.00361`, `encoder 0.0819`, `posterior_mu 0.2681`,
`posterior_logstd 0.0300`.
Stats: `stat_kl_raw_mean 0.6277`, `stat_kl_effective_mean 1.0023`,
`stat_clamped_ratio 0.99201` (99.20% of elements clamped).

## Conclusions

1. **Prior heads receive zero gradient from every loss except KL** (structural,
   in both configs): `L_det*`, `L_recon`, `L_fw`, `L_props_latter`,
   `L_forecast`, `L_post_recon` all give exactly 0 to `prior_mu/prior_logstd`.
   `L_forecast` reads raw `h_{t-1}` and `L_post_recon` reads `(h_t,z_t)`; prior
   is not on either path.
2. **The only prior signal is heavily truncated by free-nats**: per-element
   floor `free_nats=1.0` leaves only 0.086% of trunk latent elements (99.914%
   clamped) and 0.80% of Stage A elements (99.20% clamped) carrying gradient;
   prior_mu keeps 0.83% (trunk) / 1.69% (Stage A) of its unclamped KL gradient,
   prior_logstd 0.023% / 0.51%.
3. **Trunk `L_det` does reach the current-frame transition, but with no
   temporal credit**: on bptt0 the transition gradient is only in-frame via
   `h_t -> posterior_mu/logstd concat` (`transition/output_proj = 0.84`), while
   `prior = 0` and history states are detached (`rssm_bptt_steps=0`,
   future_write burn-in). Pure box head and SGCB auxiliary have the same shape
   (box 0.83, sgcb 0.76).
4. **Stage A forecast trains dynamics but not prior**: `L_forecast` gives
   `transition 0.0241` (~similar to `posterior_mu 0.0275`) plus occ head
   0.0635; `L_post_recon` is posterior/encoder-dominated (0.557/0.498,
   post-recon head 4.05) with transition 17x smaller (0.0320). Prior_mu from
   the whole KL term is 0.00156, ~15x smaller than forecast's transition grad
   and ~357x smaller than post_recon's posterior_mu grad.
5. Sanity: `L_props_former` (pre-fusion) is exactly 0 on all RSSM modules;
   `L_props_latter` (post-fusion) enters via output_proj/z, prior 0.

Caveats: gradient norms do not equal Adam update or AP contribution; only 8
batches (16 samples) from one fixed permutation; Stage A is epoch_1 (middle
checkpoint; the run was in epoch 2); trunk ep13 probed with current workspace
code (the old n3v4 snapshot is no longer on disk; config branches for n3pkg are
unchanged). L_det total loss value is negative on these batches because of the
`loss_sgcb_nll` term; use magnitudes/per-component split above.

Raw evidence: `trunk_ep13_grad_attr.json` (sha config
`afbebf85…`, ckpt `d2547065…`), `stageA_ep1_grad_attr.json` (sha config
`866f4fa9…`, ckpt `75ec2135…`), logs alongside.
