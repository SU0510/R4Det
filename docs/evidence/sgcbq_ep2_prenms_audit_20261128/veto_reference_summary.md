# SGCB-Q epoch_2.pth pre-NMS audit — BASQ veto reference (2026-11-28)

- Checkpoint: /data/lurui/work_dirs/sgcbq_seed0_gpu7_18e_20261125/epoch_2.pth (GPU7-trained, fresh lineage)
- Tool: tools/audit_pre_nms_recall.py schema v2, 4-shard parallel (GPU0-3, --allow-short-test-gpu), merged with all gates:
  status=complete, 2040/2040 frames, parity_checks 24/24, state digest invariant, coverage no-gap/no-dup
- Provenance: shards report.json in shards/shard{0..3}; merged report.json; tool commits bd966dc/3c8c39a
- Semantics: geometry_mixed coverage of GT at each deployment stage; NOT official AP

| class | GT | raw geom | topK/pre_nms | score_eligible | after_nms | post_nms(final) |
|---|---:|---:|---:|---:|---:|---:|
| Pedestrian | 999 | 98.9990% | 55.9560% | 55.9560% | 55.4555% | 54.4545% |
| Cyclist | 2153 | 98.9317% | 71.3888% | 71.3888% | 70.8778% | 70.3669% |
| Car | 4361 | 89.0392% | 75.8312% | 75.8312% | 73.2630% | 71.3139% |
| Truck | 1404 | 60.2564% | 47.4359% | 47.4359% | 44.9430% | 44.3732% |

Veto usage: BASQ ep2 audit must show, per class, pre_nms and post_nms coverage >= these values
(flat: no regression in candidate-pool composition or NMS survival); ranking AUC and
score-vs-IoU calibration additionally collected per lit card 11 §7.4.

## AUC & calibration reference (computed offline from report.json frames, 2026-11-28)

AUC = Mann-Whitney P(score_eligible_GT > score_noneligible_GT) at each stage, per class.
Calibration = mean best_pred_score binned by the candidate's true max IoU (real_iou contract: monotone).

| class@stage | AUC | eligible/total |
|---|---:|---:|
| Pedestrian@pre_nms | 0.3133 | 559/999 |
| Cyclist@pre_nms | 0.3858 | 1537/2153 |
| Car@pre_nms | 0.5041 | 3307/4361 |
| Truck@pre_nms | 0.4172 | 666/1404 |
| Pedestrian@post_nms | 0.3289 | 525/999 |
| Cyclist@post_nms | 0.4579 | 1512/2153 |
| Car@post_nms | 0.5657 | 3003/4361 |
| Truck@post_nms | 0.3811 | 565/1404 |

Calibration (pre_nms, mean score by true-IoU bin):
- Pedestrian: 0.0-0.1 bin = **0.6803** (highest!), 0.1-0.2 = 0.1867, 0.2-0.3 = 0.2434, 0.7-1.0 = 0.2777 — non-monotone, anti-ordered at the bottom
- Cyclist: 0.0-0.1 = 0.6497 (highest!), 0.7-1.0 = 0.5559
- Car: 0.0-0.1 = 0.6499 (highest!), 0.7-1.0 = 0.4258
- Truck: 0.0-0.1 = 0.6467 (highest!), 0.7-1.0 = 0.4550

Reading: at ep2 the deployed field is ANTI-informative for 3/4 classes (AUC < 0.5 = random;
Ped 0.31 = actively prefers wrong boxes), and near-zero-IoU boxes carry the highest mean scores
in every class — the "confident wrong box" signature, quantified. These are the frozen veto
references; BASQ ep2 must show AUC > 0.5 per class and strictly increasing calibration toward
monotonicity (script: this analysis, rerun on BASQ report.json).
