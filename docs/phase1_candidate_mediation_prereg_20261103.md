# Phase-1 winner/loser candidate mediation preregistration

Status: **FROZEN BEFORE CANDIDATE AUDIT RESULTS** (2026-11-03, UTC)

## 1. Purpose and scope

Phase 1 ended `UNRESOLVED`: the corrected-dataflow matched GRU three-seed
ep12-16 paired RSSM-minus-GRU result is
`+1.8499 / -0.1969 / -2.0423`, mean `-0.1298`, sample std `1.9470`.
The seed-level sign is unstable and the 95% interval is
`[-4.9664, +4.7069]`. This is neither RSSM superiority, formal GRU
superiority, nor equivalence.

This preregistration asks where that instability occurs in the detector's
candidate pipeline. It is read-only. It does not train, tune postprocessing, or
add a network module.

## 2. Fixed checkpoints and pairing

The fixed audit epoch is **ep24**, the final saved checkpoint shared by all six
runs. Both arms use the same corrected N3/BPTT0 dataflow, head, evaluator,
public top-k, per-class NMS and common `max_num=300`.

| seed | Phase-1 ep12-16 RSSM minus GRU | intended role |
|---:|---:|---|
| 0 | +1.8499 | RSSM wins |
| 1 | -0.1969 | near tie |
| 2 | -2.0423 | GRU wins |

Checkpoint pairs:

- RSSM seed0: `fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/epoch_24.pth`
- RSSM seed1: `fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed1_20261027/epoch_24.pth`
- RSSM seed2: `fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed2_20261028/epoch_24.pth`
- GRU seed0/1/2: `fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_gru_seed{0,1,2}_20261101/epoch_24.pth`

Ep24 is selected only because it is the common final checkpoint. It is not
selected by AP peak or by a favorable seed.

## 3. Frozen candidate-stage audit

For every checkpoint, run the full 2040-frame TJ4D validation split through:

1. `tools/audit_pre_nms_recall.py` schema 2:
   `raw -> pre_nms(topK=1000) -> score_eligible -> after_nms -> post_nms(max_num=300)`;
2. `tools/audit_pre_nms_match_quality.py`:
   official-style moderate one-to-one candidate-space matching at
   `pre_nms`, `after_nms`, and `post_nms`, plus score/quality ranking
   correlations.

Both audits must prove deployed-output parity, unchanged model state, complete
dataset-index coverage, finite geometry, and source/checkpoint hashes. The
three GPUs are used as non-overlapping index shards for each checkpoint. Runs
use GPUs 5, 6, and 7 only.

The analysis joins GT rows by `(sample_idx, gt_index, label)`. For each class
and distance stratum, it reports:

- coverage at every stage;
- RSSM-only and GRU-only GT gains/losses;
- exclusive losses at `raw -> topK`, `topK -> NMS`,
  `NMS -> max_num`;
- one-to-one matched TP changes at `pre`, `after`, and `post`;
- the fraction of architecture disagreement that survives to the final
  candidate set;
- score/quality ranking diagnostics without calling them AP.

These candidate-space counts are not official AP and are not an additive AP
decomposition.

## 4. Frozen history battery

Reuse the existing RSSM ep24 history reports for seeds 0/1/2. Run the same core
arms on the three GRU ep24 checkpoints:

`reference`, `identity`, `current_only`, `shuffle_history`,
`reverse_history`.

`reference` is the deployed path; `identity` must be bit-exact. The GRU
instrumentation and evaluator must match the existing RSSM battery. The
primary comparison is each arm's Overall 3D moderate delta from its own
reference, paired by seed between RSSM and GRU.

The intervention battery is diagnostic. It does not establish a trained
current-only net effect and cannot replace a separately trained no-temporal
control.

## 5. Decision mapping

The audit does not create a new AP claim by itself. It chooses the next
experiment:

- RSSM/GRU disagreement already present in raw geometry: prioritize geometry,
  observation quality, alignment, and supervision.
- Good raw candidates lost at top-k: prioritize ranking and candidate
  retention.
- Good top-k candidates lost at NMS: prioritize suppression and candidate
  interaction.
- Good after-NMS candidates lost at `max_num`: prioritize public output budget
  and class competition.
- Final candidate coverage comparable but ranking diagnostics and AP differ:
  prioritize score calibration/ranking.
- No candidate-stage difference explains the seed pattern: stop candidate
  mediation and reconsider whether the seed-level AP swing is dominated by
  evaluator-sensitive ordering rather than a stable state-model mechanism.

No new network module is authorized by this audit. Any follow-up that changes
training, NMS, budgets, or the state model requires a separate preregistration
and matched control.

## 6. Reporting

Every completed audit records the interval mean and all-epoch peak as
**not applicable** because it is inference-only. Full per-frame and per-GT
receipts, source hashes, checkpoint epoch, and run timestamps must be retained.
The final Phase-1 settlement remains `UNRESOLVED` regardless of the mediation
result.
