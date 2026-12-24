# Stage B v4 ep3 validation and final-candidate selection (2026-12-19)

Read-only / short-smoke validation on GPU5 (`GPU-31776cd7-...`) and GPU7
(`GPU-a29849fe-...`), all against Stage A v4 `epoch_3.pth`
(`sha256 e92c925f...`, snapshot base `9616dcf988`).  No checkpoints were
written and no formal 18e run was launched.  Baseline StageB v1 on GPU6 was
not touched.

Raw outputs/logs:
- baseline 300: `/data/lurui/work_dirs/stageB_v4_strong_ep3_smoke300_gpu5_20261219/`
- KL2x 300: `/data/lurui/work_dirs/stageB_v4_strong_ep3_kl2x_smoke300_gpu5_20261219/`
- KL4x 300: `/data/lurui/work_dirs/stageB_v4_strong_ep3_kl4x_smoke300_gpu7_20261219/`
- postocc4 300: `/data/lurui/work_dirs/stageB_v4_strong_ep3_postocc4_smoke300_gpu7_20261219/`
- 8-seed gradient probe: `/data/lurui/work_dirs/stageB_v4_ep3_balance_probe_20261219/` (`summary_8seed.json`)
- gate/gradient dynamics probe: `/data/lurui/work_dirs/stageB_v4_gate_probe_20261219/` (`dyn_kl2x_300.json`)

## 1. 300-iter control matrix (same ep3 init, seed0, aux 4/2 unless noted)

All four runs were protected systemd-user training smokes stopped at iter300,
bs2, deterministic, no checkpoint saved.  All losses finite, clamp ratio 0,
peak memory 21.26-21.29 GiB train (probe peak 20.82 GiB), ~2.38-2.48 s/iter.

| arm | KL beta dyn/rep | iter300 KL raw | iter300 mu_diff_sq | pri/post std | cls / bbox | peak KL raw (iter) | verdict |
|---|---|---:|---:|---:|---:|---:|---|
| base | .125/.0125 | .3458 | .4932 | .880/.793 | .6863 / 1.1625 | .5564 (150) | stable but KL/prior-posterior divergence high |
| KL2x | .25/.025 | .1869 | .2593 | .923/.857 | .6868 / 1.1494 | .3373 (100) | clearly healthier than base |
| **KL4x** | .5/.05 | **.1603** | **.2492** | **.977/.926** | **.6823 / 1.1419** | .3182 (200) | best final health and detection loss |
| postocc4 | .125/.0125, post_occ 4.0 | .2950 | .3723 | .867/.770 | .6863 / 1.1713 | .5670 (150) | KL raw improves vs base but std lower / bbox worse; reject |

16 trajectories are recorded at iter50/100/150/200/250/300 in the raw logs.
KL2x and KL4x both show early KL divergence increase then recovery; KL4x
finishes with the lowest raw KL / mu_diff, highest prior/posterior std, and
lowest bbox/classification loss.  Forecast/post_recon at iter300 were
essentially tied (KL4x .445/.0231 vs KL2x .439/.0231 vs base .438/.0217;
postocc4 .434/.0363).

## 2. 8-seed ep3 gradient attribution (same config sha `c54dd9d8`, aux 4/2, KL1x)

Raw `summary_8seed.json`; 8 seeds, bs2, gate warm1, depth loss stubbed.
Shares are ratiometric `(sum auxiliary grad norms)/L_det_box` medians; they
are not directional gradient cancellation.

| module | median aux/det | det/KL median | det/forecast | det/post_recon | det/props_latter |
|---|---:|---:|---:|---:|---:|
| transition | 15.8% | 523.9x | 9.8x | 77.5x | 28.7x |
| posterior_mu | 8.3% | 274.5x | 45.5x | 39.5x | 35.8x |
| posterior_logstd | 5.6% | 754.8x | 59.0x | 182.2x | 35.7x |
| encoder | 9.2% | 501.9x | 25.8x | 34.2x | 34.6x |
| prior_mu | 1.4% | 250.3x | zero | zero | 113.8x |
| history_gate | det_box->gate .9827; KL->gate 0 | — | — | — | — |

Strict-branch invariance across all 8 seeds: current-featur swap
`max_abs_diff=0.0`; gate warm1 param norm median .0629, residual norm .8914.
Gate warm gradient median 1.2577.  Fore/post_recon still send zero gradient to
prior_mu (same structural property as Stage A).

Projection of linear term scaling on the same batches:
- posterior_occ 2->4: transition 15.8->17.6%, posterior_mu 8.3->11.2%,
  logstd 5.6->6.3%, encoder 9.2->11.9%; prior unchanged.
- KL 2x: transition 16.1%, post_mu 8.7%, logstd 5.7%, encoder 9.4%, prior 1.8%.
- KL 4x: transition ~16.5%, post_mu ~9.3%, logstd ~6.0%, encoder ~9.8%,
  prior ~2.5%; det/KL still ~63-189x.
Postocc4 was actually run (row 1): its trajectory rejected the projection-based
hope that stronger posterior aux alone is better.  KL4x still leaves
posterior_mu/logstd/encoder shares below the earlier 12-14% target: watch
item, not a reason to add uncontrolled aux weight in the same change.

## 3. Gate/history-consumer dynamics (KL2x config, 300 microsteps, GA6=50 opt steps)

Probe `probe_training_dynamics.py` (bs2, real optimizer/clip, seed0, 932.9s,
peak 20.82 GiB, missing only zero-init gate keys, unexpected `_kpt_units`):
- gate param norm after opt steps: .051 -> .150 -> .269 -> .423 (last);
- iter299: gate |mean| .144, |max| .817, residual norm 1266 (s_norm 5237),
  gate grad norm .083, prior_mu grad .0091, transition grad .159;
- KL raw .0405 -> peak .2364 (iter150) -> .1348; mu_diff .0325 -> .3738 ->
  .2087; post/prior std .921/.941 -> .909/.960 -> .925/.974; clamp 0; all
  finite; detection losses fall.
Gate opens early and keeps growing; strict branch is active, not a dead
parameter set.  This probe used KL2x, not KL4x; KL only changes the KL term,
so the gate mechanism is expected to transfer, but the formal run must still
monitor gate/residual under the final config.

## 4. Final-candidate decision

Create `configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v4_final_ep3_18e.py`
with:
- `load_from = Stage A v4 epoch_3.pth` (explicit ep3, not ep2);
- `forecast_occ 4.0`, `posterior_occ 2.0`, strict history consumer,
  bptt2, future_write=None, box/SGCB/proposal protocol unchanged;
- **KL beta dyn/rep = 0.5 / 0.05 (4x)**, no free nats, kl_scale=1.0.

Rationale: KL4x is the only tested change that improves all of final raw KL,
mu_diff, prior/posterior std and detection losses simultaneously; postocc4
was worse; base had the largest transient divergence.  Caveat: selection is
from single-seed 300-iter smokes and mechanism gradients, not val AP; this is
the strongest provisional final candidate, not an AP claim.  Before formal
18e: clean `/data` (20G free, 97% used), cut a fresh snapshot containing this
config with `SNAPSHOT_BASE`, launch by protective unit with `--deterministic
--seed 0`, and monitor KL raw/clamp, std, gate/residual, per-loss gradients,
and val AP per epoch against same-protocol baselines.
