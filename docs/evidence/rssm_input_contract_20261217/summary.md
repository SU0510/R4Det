# RSSM input-contract + history-dependence baseline (Step 0, 2026-12-17, GPU5)

Tool: `tools/probe_rssm_input_contract_20261217.py`
Read-only eval-mode probe on trunk ep13
(`trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/epoch_13.pth`,
config `...fw_n3pkg.py`). 24 val samples from a fixed rng(0) permutation
(dataset len 2040), bs=1, official val pipeline without full AP evaluation
(subset only). Four scenes on the same samples: normal, normal_repeat,
history_reset (fusion h/z cleared immediately before current-frame fusion),
state_transplant (donor sample 0's pre-current h/z injected before current
frame; donor sample excluded from feature comparison, n=23).
Wrappers are probe-only monkeypatches; weights untouched; no ckpt written.

## Input contract (main channel O = B + S, verified o_minus_b_minus_s_rel ~1e-8)

| metric (24 samples) | median | mean | p10–p90 |
|---|---:|---:|---:|
| `||S||/||B||` | 7.102 | 8.386 | 4.689–13.631 |
| `cos(S,B)` | 0.0452 | 0.0478 | 0.0312–0.0638 |
| `||S - proj_B(S)|| / ||S||` | 0.9990 | 0.9987 | 0.9980–0.9995 |
| B channel-common energy fraction | 0.893 | 0.836 | 0.719–0.928 |
| B spatial-DC energy fraction | 0.0327 | 0.0460 | 0.0260–0.0724 |
| B rank-1 energy fraction | 0.929 | 0.896 | 0.776–0.968 |
| S spatial-DC energy fraction | 0.500 | 0.516 | 0.410–0.651 |
| S channel-common energy fraction | 0.00115 | 0.00113 | 0.00084–0.00140 |
| S rank-1 energy fraction | 0.540 | 0.562 | 0.469–0.682 |
| B channel RMS median | 0.543 | 0.593 | 0.261–0.939 |
| S channel RMS median | 3.610 | 3.537 | 3.052–3.918 |

Reading: S is ~7× B amplitude, nearly orthogonal to B, and carries a very
different common-mode structure (B: channel-common spatial map; S: spatial DC).
B-only vs B+S is therefore a magnitude/distribution ablation, not a clean
state-content test.

## History-dependence baseline (head input = `pts_feats[0]`, pred summary)

| scene | head-input rel L2 median | cos median | norm ratio | abs score-sum delta mean | abs score-max delta mean | abs n-box delta mean |
|---|---:|---:|---:|---:|---:|---:|
| normal_repeat | 0.0 | 0.999992 | 1.0 | 0.0 | 0.0 | 0.0 |
| history_reset | 0.667 | 0.772 | 0.973 | 3.851 | 0.0569 | 7.75 |
| state_transplant | 0.232 | 0.973 | 0.998 | 7.034 | 0.155 | 7.75 |

- normal_repeat exact rel-L2=0, all fusion/pred deltas=0 → probe determinism PASS.
- reset: h_norm median delta −354.2, z_norm −1053.4, SGCB aligned h/z → 0,
  S/B median delta −3.51; head-input changes strongly.
- transplant: h_norm +36.6, z_norm −15.9, SGCB aligned z +329.1;
  head-input rel L2 0.232; pred deltas above.
- This is a 24-sample feature/prediction baseline, **not full-val AP**. Existing
  full-val §326 baseline on the same ckpt remains A=46.6452, B=35.3343,
  B′=1.9751.

Evidence: `trunk_ep13_contract_probe.json`, `full.log`; smoke:
`smoke_2samples.json`, `smoke.log`.
