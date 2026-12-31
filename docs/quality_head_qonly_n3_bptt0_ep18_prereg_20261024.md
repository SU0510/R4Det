# Q-only matched corrected-dataflow preregistration (2026-10-24)

## Question

On a producer trained end-to-end under the final repaired dataflow, does a
box-conditioned, per-class rotated-3D-IoU quality branch improve candidate
ranking when it is the **only** trainable module?

这条实验替换的是旧 Q screen 的起点，不重复旧的错误比较：旧 source
checkpoint 训练于 legacy `.long()` BEV 行为，用最终 `floor()` 代码直接评估时
绝对 AP 只有 30.2612；旧 Q 的 `+1.0407` 只能作为固定 checkpoint 下的相对信号。
本实验使用在最终数据流下完整训练的 N3/BPTT0 producer。

## Frozen provenance

- Producer work_dir:
  `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022`
- Producer source commit: `b403963099c1f092c95182bc72bbdde9c85e83f1`
- Required dataflow-repair ancestor: `a502959` (`fix(rssm): mask
  current-frame sample validity`)
- Producer training manifest:
  `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022/run_manifest.json`
- Checkpoint: `epoch_18.pth`
- Checkpoint SHA256:
  `dcbbd876afbd826fcb8c924640aff6b5283eb66f2b0eef3df4ffd854c1888129`
- Q config:
  `configs/r4det/TJ4D-R4Det_quality_head_qonly_n3_bptt0_ep18_2e_20261024.py`
- Q config SHA256:
  `d4a5feeaefd05204058eeb8e7cfd52fa1db8f6ff19a2efa7347085af8ecb5ed3`

### Checkpoint selection rule

`epoch_18` is the **best saved** validation point of the N3/BPTT0 run:
Overall 3D moderate `41.3900 @ ep18`. The all-epoch peak is `42.1409 @ ep9`,
but ep9 has no saved weight. This rule was fixed before launching the Q branch
and before producing any Q off/on metric. No checkpoint may be changed after
seeing Q results.

## Training protocol

- Seed 0; one GPU, GPU4 only; deterministic; anomaly detection off.
- Final repaired dataflow source; do not revert `floor()`.
- `seq_len=3`, `rssm_bptt_steps=0`, N3/BPTT0 producer.
- Only `pts_bbox_head.conv_iou.weight` and `.bias` may update.
- All backbone, image/radar neck, depth/LSS, fusion, RSSM, classification,
  direction and box-regression parameters are frozen and non-Q modules eval.
- Q branch: per-class 48-channel output, aligned bottom-center rotated 3D IoU,
  32 assigned-background samples plus 2048 geometry samples.
- Inference fusion: `sqrt(p_class * p_quality)` for Car and Truck only;
  Pedestrian and Cyclist scores are byte-identical. Fusion acts before topK/NMS.
- Optimizer: AdamW, lr `5e-4`, weight decay `0.01`, gradient clip 10,
  cumulative iters 2, cosine schedule, 2 epochs.
- Same budget and recipe as the prior Q screen; the unique intended variable is
  the corrected-dataflow producer checkpoint.

## Required preflight

1. Config resolves to N3, `seq_len=3`, `rssm_bptt_steps=0`.
2. The producer and config hashes above are recorded by the runtime receipt.
3. Every non-`conv_iou` head parameter loads bit-identically from `epoch_18`.
4. The only trainable parameters are `pts_bbox_head.conv_iou.weight/.bias`;
   all other modules remain eval.
5. Q loss is finite with nonzero gradient; Q-off and Q-on deployment outputs
   are finite and Q-on changes the selected scores through the declared path.
6. Dataflow contract and Q/freeze unit tests pass.

Any failed preflight blocks training; it is not waived by editing the gate.

## Evaluation protocol

- Same checkpoint, same 2040 validation frames, deterministic.
- Q-off and Q-on both evaluated; `samples_per_gpu=4`, `workers_per_gpu=2`.
- Also evaluate the untouched producer `epoch_18` Q-off as a provenance check.
  Its Overall 3D moderate should reproduce the training-time `41.3900` within
  `0.25` AP; otherwise the producer/evaluator handoff must be investigated
  before interpreting Q.
- Report all 81 metrics, not only Overall.
- Primary endpoint: Q-on `epoch_2` minus Q-off `epoch_2`.
- Early signal: Q-on `epoch_1` plus the full two-epoch curve; it cannot replace
  the primary endpoint.
- Report Car/Truck 3D, BEV and 2D; Pedestrian/Cyclist 3D protection;
  Overall 3D/BEV/2D; and duplicate/FP diagnostics if available.

## Promotion gate (fixed before results)

All conditions must hold:

1. Overall 3D moderate gain `>= +0.20` AP.
2. Car 3D moderate strict or Truck 3D moderate strict gain `>= +0.20` AP.
3. Neither Pedestrian nor Cyclist 3D moderate strict loses more than `0.50` AP.
4. Overall 2D moderate does not lose more than `0.50` AP.
5. No NaN/Inf, checkpoint-load regression, or non-Q parameter change.

Car 2D moderate strict is a mandatory reported guardrail. Because Q only
reranks existing Car/Truck candidates, a large Car 2D loss cannot be hidden by a
Truck gain even if conditions 1--4 pass; such a result is labelled
`mixed / not promoted` pending a separately preregistered fix.

## Decision after this screen

- **PASS**: preregister one independent seed or a 4-epoch confirmation. Do not
  launch a long run directly.
- **FAIL**: archive Q as a negative result under the corrected producer and stop
  adding Q variants.
- **MIXED**: keep the exact off/on result and diagnose which class/score
  transition caused the tradeoff; do not tune weights or seeds post hoc.

This screen is a ranking-mechanism test, not an absolute SOTA claim.
