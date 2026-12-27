# StageB v1 (GPU6) low-plateau diagnosis (2026-12-19)

Scope: read-only diagnosis of `/data/lurui/work_dirs/predpretrain_stageB_n3pkg_18e_seed0_gpu6_20261217`
(StageB v1 config: trunk n3pkg verbatim + StageA v1 `pretrained_rssm_pred.pth`, bptt0, fw on,
boxes on, free_nats=1.0). No GPU6 training process was modified.

## 1. AP / training symptom

Val Overall_3D_moderate (Peak-3 baseline trunk = 45.9742):

| ep | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Overall 3D mod | 29.7957 | 31.7022 | 40.4117 | 38.8560 | 39.6721 | **44.0722** | 41.1545 | 41.9503 |

At 07:47 UTC ep9 was ~3950/5706, still below trunk; ep4–8 oscillates in 38.9–44.1 with
peak 44.07 at ep6, then 41.15/41.95. Train losses keep falling while val AP does not:
ep4→8 median `loss_cls` 0.155→0.110, `loss_bbox` 0.344→0.232.

## 2. Weight drift from StageA v1 initialization (relative L2 of parameter deltas)

StageB v1 `epoch_8.pth` vs `/work_dirs/predpretrain_stageA_2e_seed0_gpu6_20261217/pretrained_rssm_pred.pth`
(parameter weights/bias only; buffers excluded). At ep8:

| module | rel L2 drift | module | rel L2 drift |
|---|---:|---|---:|
| `tf.align_z_offset_mask` | **1.9077** | `tf.posterior_mu` | 0.4359 |
| `tf.align_h_offset_mask` | **1.6935** | `depth_net` | 0.4343 |
| `tf.prior_mu` | **1.0339** | `tf.prior_logstd` | 0.3531 |
| `tf.decoder` | **1.0239** | `tf.align_h_deform_conv` | 0.3299 |
| `tf.transition` | **0.8505** | `tf.align_z_deform_conv` | 0.3065 |
| `cross_attention` | 0.5076 | `tf.posterior_logstd` | 0.2772 |
| `tf.output_proj` | 0.5045 | `tf.encoder` | 0.2584 |
| `pts_bbox_head` | 0.4606 | `rangeview_foreground` | 0.0693 |
| `pts_backbone` | 0.0519 | `pts_neck` | 0.0351 |
| `backward_projection` | 0.0221 | `img_backbone` | 0.0000 |

Drift already at ep1: alignment masks 0.70–0.75, transition 0.3087, posterior_mu 0.2188,
output_proj 0.1869, while pts_backbone 0.0206 and img_backbone 0.0000. By ep2 prior_mu
drift becomes 0.4272; `temporal_fusion.future_write_head.*` (6 parameters) is missing from the
StageA v1 init and is randomly initialized in StageB v1.

## 3. StageB v1 epoch_8 gradient attribution (1 train batch, seed0)

`docs/evidence/stageB_v1_diagnosis_20261219/stageB_v1_ep8_grad_attr.json`

| term/module | transition | posterior_mu | encoder | output_proj | prior_mu | rssm_all |
|---|---:|---:|---:|---:|---:|---:|
| `L_det` | 0.1995 | 0.5533 | 0.6783 | 0.2590 | **0** | 1.2919 |
| `L_det_box` | 0.1751 | 0.5057 | 0.5717 | 0.2104 | **0** | 1.1314 |
| `L_det_sgcb` | 0.0477 | 0.1401 | 0.1824 | 0.0791 | 0 | 0.3358 |
| `L_KL` | 0.00275 | 0.09257 | 0.03524 | 0 | 0.00181 | 0.1053 |
| `L_fw` | 0.01037 | 0.02937 | 0.02736 | 0 | 0 | 0.1094 |
| `L_props_latter` | 0.00997 | 0.01936 | 0.02642 | 0.01357 | 0 | 0.0509 |

`L_det_box / L_KL`: transition **63.8×**, posterior_mu **5.46×**, encoder **16.2×**,
rssm_all **10.75×**; `L_det_box` gives zero to `prior_mu`, while KL's prior_mu grad is
0.00181. In the same batch `stat_clamped_ratio` = 0.99753, `stat_kl_raw_mean` = 0.4227,
`stat_kl_effective_mean` = 1.0022, `stat_posterior_std` = 0.4673.

Training log medians (ep2→ep9): `posterior_std` 0.762→0.508; `prior_std` 1.000→0.884;
`stat_clamped_ratio` 0.982→0.9984; `loss_rssm_kl` 0.129→1.001 (floor); `loss_rssm_fw`
~0.0033–0.004; `loss_rssm_recon` 0.0053→0.0020.

## Interpretation

- Detection supervision strongly rewrites the StageA-v1-initialized RSSM/alignment path
  (alignment −170–190% relative L2, transition −85%, output_proj −50%), while large
  detection gradients flow through posterior/encoder and **not** through `prior_mu`.
- The prior path is only fed by KL, and KL is ~99.75% clamped by `free_nats=1.0`; detection
  has no route to prior. This is consistent with the low plateau being a conflict/drift
  between detection's current-frame posterior shortcut and the StageA dynamic prior, not a
  problem that more epochs or a higher KL ramp alone will fix.
- Evidence boundary: single-batch gradient snapshot, weight drift is not an AP causal proof;
  however the direction is consistent with the AP plateau and with the need to keep the
  history/prior consumer and grounded auxiliaries in StageB v4.
