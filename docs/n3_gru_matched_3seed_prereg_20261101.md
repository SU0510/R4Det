# N3 / BPTT0 corrected-dataflow matched GRU 3-seed preregistration

Status: **FROZEN BEFORE GRU RESULTS** (2026-11-01, UTC)

Phase-0 source of truth:
`docs/evidence/phase0_stage0_completion_20261101.json`, committed as
`43e652d experiment: complete phase-0 attribution audit`. Its decision is
`STAGE0_CLOSED. Do not add a new network module. Next required comparison is
corrected matched GRU/deterministic latent; Q-only remains a separate
selection signal.`

This preregistration launches only the matched GRU half of that next
comparison. It does not treat the Q-only producer gain as an RSSM gain.

## 1. Question and sign convention

For seed \(s\), define the epoch-window score

\[
M_{a,s}(w)=\frac{1}{|w|}\sum_{e\in w}
\mathrm{Overall3DModerate}_{a,s,e},
\quad w=\{12,13,14,15,16\}.
\]

The primary paired treatment effect is

\[
\Delta_s=M_{\mathrm{RSSM},s}(w)-M_{\mathrm{GRU},s}(w).
\]

Positive \(\Delta_s\) means RSSM is better. Only the three seed-level
\(\Delta_s\) values are independent replicates. The five epochs are averaged
inside each seed; they are never counted as five independent samples.

This experiment answers the first gate:

> On corrected dataflow, does the RSSM temporal module beat a matched
> deterministic deformable-recurrent GRU module?

It does not by itself isolate posterior sampling, prior, KL, or stochastic
latent value. A deterministic-latent contrast is still required before making
a stochastic-mechanism claim.

## 2. Frozen treatment and control

Treatment is the already completed corrected N3/BPTT0 RSSM mainline:

* `seq_len=3`, `rssm_bptt_steps=0`;
* no 2D image RPN/ROI branch and no IGDR instance-map path;
* same shared BEV producer, head, auxiliary losses, optimizer, schedule,
  validation split, evaluator and postprocessing as the corrected mainline.

Control is `TemporalDeformableFusionBaseline` with the same resolved protocol.
The RSSM-only KL scale scheduler hook is absent because the GRU emits no KL
term. That removal is part of removing the RSSM objective, not an independently
optimized treatment.

Control config:
`configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_24e_pretrained_v2_head_no2d_igdr_temporal_baseline.py`

Resolved contract:

* batch per rank `2`, optimizer cumulative iterations `2` (effective batch 12
  over three DDP ranks);
* AdamW, base LR `1.5e-4`, 24 epochs, deterministic run, anomaly detection off;
* validation every epoch on all 2040 frames;
* checkpoint interval 2, but evaluation is independent of checkpoint saving;
* public top-k, per-class NMS and common `max_num` remain unchanged.

The preflight must record finite core 3D losses and gradients, two non-empty
validation forwards, and a frozen source path before training starts.

## 3. Provenance and pairing

Frozen source snapshot:

* path: `/data/lurui/source/r4det_b403963_20261022`;
* commit: `b403963099c1f092c95182bc72bbdde9c85e83f1`;
* tree: `a6ae2f0bce276ddda119e01865105180d72e7d44`.

Initialization: `checkpoints/pretrained_tj4d.pth`, SHA-256
`5e158ff5108bf120e9352a0918190e568c9bad9ae791e9eef598f3395754a09b`.

Inherited corrected RSSM configuration SHA-256:
`0c6b1799a6f4eebfcbc4a0585e92f458938e9399895177c1508406ad24ae9330`.

The three RSSM controls are:

| seed | work directory | ep12-16 Overall 3D moderate |
|---:|---|---:|
| 0 | `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022` | 38.5453 |
| 1 | `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed1_20261027` | 38.0713 |
| 2 | `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed2_20261028` | 36.9616 |

Their seed mean is 37.8594 with sample standard deviation 0.8128. This is a
description of the RSSM arm, not evidence of a treatment effect without the
matched GRU arm.

Matched GRU work directories:

`/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_gru_seed{0,1,2}_20261101`

Each DDP3 run uses GPU 5, 6 and 7. Runs are serial: seed 0 must complete and
pass all runtime receipts before seed 1 starts, and likewise for seed 2.

## 4. Endpoints and statistics

Primary endpoint:

`pts_bbox/KITTI/Overall_3D_moderate`, ep12-16 mean, seed-paired RSSM minus GRU.

Report for the three paired \(\Delta_s\):

* individual seed deltas;
* mean \(\bar\Delta\);
* sample standard deviation \(s_\Delta\);
* two-sided 95% Student-t interval with `df=2` and
  \(t_{0.975,2}=4.30265273\):
  \(\bar\Delta\pm t\,s_\Delta/\sqrt{3}\);
* number of positive, negative and exactly tied seeds.

Secondary descriptive endpoints, with no independent-epoch test:

* ep12-18 `Overall_3D_moderate` when all seven epochs exist;
* full-run peak epoch and value for each arm;
* `Overall_BEV_moderate`, `Overall_2D_moderate`;
* class terms used by the Overall definition:
  `Car_3D_moderate_strict`, `Truck_3D_moderate_strict`,
  `Pedestrian_3D_moderate_loose`, `Cyclist_3D_moderate_loose`.

The primary test is not replaced by a favorable secondary endpoint.

## 5. Frozen decision gates

The guard is evaluated on the same ep12-16 window:

* mean RSSM-minus-GRU `Overall_2D_moderate >= -0.10`;
* mean RSSM-minus-GRU `Overall_BEV_moderate >= -0.10`;
* each of the four class terms has mean RSSM-minus-GRU `>= -0.30`.

A guard failure cannot be hidden by a positive primary mean.

### RSSM-specific PASS

All three conditions hold:

1. \(\bar\Delta\ge +0.30\) AP;
2. at least 2 of 3 seed deltas are positive;
3. the guard passes.

This supports retaining RSSM over the matched deterministic recurrent control,
subject to the separate deterministic-latent mechanism test.

### Practical equivalence / simplify

The entire 95% interval lies inside `[-0.30, +0.30]`. In that case the current
three-seed evidence does not justify the RSSM module's extra objective and
state machinery; simplify to the deterministic latent/GRU family unless a
predeclared mechanism endpoint provides independent reproducible value.

### GRU favored

\(\bar\Delta\le -0.30\) and at least 2 of 3 deltas are negative. Stop RSSM
module tuning on this mainline and use the deterministic recurrent path as the
new baseline.

### Unresolved

Any other pattern is unresolved. Do not declare either architecture superior.
Do not launch another network module merely to break the tie; first inspect
candidate geometry, ranking, retention and NMS effects under the Phase-0
decomposition.

## 6. Reporting discipline and stop rules

Every run must report the ep12-16 interval mean, its full 24-epoch peak with
epoch number, and `best saved` separately if checkpoint availability is
discussed. `best saved` is not used for performance ranking.

Training success requires:

* final `epoch_24.pth`;
* exactly three rank receipts with `status=completed`, `exit_code=0` and
  anomaly detection off;
* validation records for epochs 1 through 24, including every ep12-16 metric;
* matching frozen source commit/tree, config hash, and initialization hash.

Failure stops the serial chain. A run is never silently overwritten or resumed
as though it were the same preregistered replicate.

If the GRU contrast is equivalent or GRU-favored, network expansion stops.
If RSSM passes this gate but a later matched deterministic-latent test makes
the latent mechanism non-identifiable, the research focus moves to the
Phase-0-observed bottleneck: candidate geometry and discrete candidate
selection. No new module is proposed before those two questions are answered.

## 7. Interpretation boundary

Passing this comparison establishes only that the complete RSSM temporal
module beats the complete matched deformable GRU module on this protocol. It
does not establish that posterior sampling, KL, prior prediction, or
reconstruction is the causal source. Conversely, failure of the complete RSSM
module does not prove that every latent component is useless in isolation; it
does prove that the current complete package has no demonstrated current-
mainline value and should not be expanded without a new falsifiable mechanism
hypothesis.
