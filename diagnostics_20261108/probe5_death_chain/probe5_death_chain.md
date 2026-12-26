# Probe 5: missed-GT death chain (anchor / score / NMS)

- frames: 480 (uniform val subsample)
- checkpoint: `/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth`
- config: `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py` (v1 SGCB-ON arm, same as probe4)
- test_cfg: {'nms_pre': 1000, 'max_num': 300, 'nms_post': 300, 'score_thr': 0.0, 'nms_thr': 0.5, 'use_rotate_nms': True}; dir_offset=0.0
- GT per class (subsample): {'Pedestrian': 227, 'Cyclist': 483, 'Car': 1017, 'Truck': 327}
- GPU4 protocol: free floor 4096 MiB, training-pid own-memory ceiling 9500 MiB
- memory log (10 samples, every 50 frames): free min/max = 5940/8090 MiB; training own alloc min/max = 7262/7262 MiB; training pid alive in every sample = True
- memory-guard deviation: The pre-registered 12 GiB free-memory rule assumes only the training process plus this bs1 probe on GPU4. During this run a THIRD-PARTY read-only probe session (diagnostics_20261108/probe5_cbm_off_ep6, two full-val evals) occupied 3.7+3.9 GiB, so total free memory never reached 12 GiB although the training process own allocation stayed flat at ~7262 MiB. The guard therefore watches the training process own allocation and keeps a 4 GiB free floor.
- bucket priority: nms > score > anchor; IoU thr 0.10; raw-score thr 0.05; pre-NMS score thr 0.3; NMS-suppression BEV thr 0.5

## Self-check vs probe4 (final-output match rate)

| class | n_GT | n_matched | match rate | probe4 full | delta |
|---|---|---|---|---|---|
| Pedestrian | 227 | 144 | 0.634 | 0.634 | +0.000 |
| Cyclist | 483 | 423 | 0.876 | 0.880 | -0.004 |
| Car | 1017 | 843 | 0.829 | 0.828 | +0.001 |
| Truck | 327 | 203 | 0.621 | 0.630 | -0.009 |

## Death-chain core table (share of missed GT)

| class | n_missed | anchor (1) | score (2) | nms (3) |
|---|---|---|---|---|
| Pedestrian | 83 | 65 (78.3%) | 18 (21.7%) | 0 (0.0%) |
| Cyclist | 60 | 49 (81.7%) | 11 (18.3%) | 0 (0.0%) |
| Car | 174 | 164 (94.2%) | 10 (5.8%) | 0 (0.0%) |
| Truck | 124 | 124 (100.0%) | 0 (0.0%) | 0 (0.0%) |

## By distance


### Pedestrian (n_missed=83)

| distance | n_missed | anchor | score | nms |
|---|---|---|---|---|
| <20m | 6 | 3 (50%) | 3 (50%) | 0 (0%) |
| 20-40m | 27 | 18 (67%) | 9 (33%) | 0 (0%) |
| >40m | 50 | 44 (88%) | 6 (12%) | 0 (0%) |

### Cyclist (n_missed=60)

| distance | n_missed | anchor | score | nms |
|---|---|---|---|---|
| <20m | 3 | 1 (33%) | 2 (67%) | 0 (0%) |
| 20-40m | 15 | 10 (67%) | 5 (33%) | 0 (0%) |
| >40m | 42 | 38 (90%) | 4 (10%) | 0 (0%) |

### Car (n_missed=174)

| distance | n_missed | anchor | score | nms |
|---|---|---|---|---|
| <20m | 3 | 3 (100%) | 0 (0%) | 0 (0%) |
| 20-40m | 50 | 46 (92%) | 4 (8%) | 0 (0%) |
| >40m | 121 | 115 (95%) | 6 (5%) | 0 (0%) |

### Truck (n_missed=124)

| distance | n_missed | anchor | score | nms |
|---|---|---|---|---|
| <20m | 2 | 2 (100%) | 0 (0%) | 0 (0%) |
| 20-40m | 20 | 20 (100%) | 0 (0%) | 0 (0%) |
| >40m | 102 | 102 (100%) | 0 (0%) | 0 (0%) |

## Anchor-score separation (matched vs missed GT)

| class | raw3 med matched | raw3 p90 matched | raw3 med missed | raw3 p90 missed | matched <0.05 | missed <0.01 | missed <0.05 | missed <0.1 |
|---|---|---|---|---|---|---|---|---|
| Pedestrian | 0.603 | 0.838 | 0.023 | 0.073 | 0.7% | 25.3% | 78.3% | 94.0% |
| Cyclist | 0.743 | 0.942 | 0.022 | 0.133 | 2.1% | 18.3% | 81.7% | 86.7% |
| Car | 0.848 | 0.961 | 0.007 | 0.036 | 3.9% | 59.8% | 94.2% | 99.4% |
| Truck | 0.683 | 0.944 | 0.004 | 0.015 | 7.9% | 79.8% | 100.0% | 100.0% |

## Pre-NMS coverage of missed GTs

| class | n_missed | pre overlap (any score) | ...score>0.05 | ...score>0.1 | ...score>0.3 | pre max class score median |
|---|---|---|---|---|---|---|
| Pedestrian | 83 | 18 | 0 | 0 | 0 | 0.000 |
| Cyclist | 60 | 5 | 0 | 0 | 0 | 0.000 |
| Car | 174 | 64 | 0 | 0 | 0 | 0.000 |
| Truck | 124 | 14 | 1 | 0 | 0 | 0.000 |

## Sub-causes

| class | (1) no anchor@3m | (1) anchors<0.05, no pre box | (1) anchors<0.05, pre box exists | (2) raw 0.05-0.3 | (2) raw >=0.3 | (3) NMS-suppressed | (3) other(max_num) |
|---|---|---|---|---|---|---|
| Pedestrian | 0 | 52 | 13 | 18 | 0 | 0 | 0 |
| Cyclist | 0 | 46 | 3 | 7 | 4 | 0 | 0 |
| Car | 20 | 104 | 60 | 10 | 0 | 0 | 0 |
| Truck | 23 | 110 | 14 | 0 | 0 | 0 | 0 |

## Radar support: matched vs missed GT

| class | matched radar=0 | matched radar med | matched dist med | missed radar=0 | missed radar med | missed dist med |
|---|---|---|---|---|---|---|
| Pedestrian | 20.8% | 2.0 | 19.6 m | 77.1% | 0.0 | 42.4 m |
| Cyclist | 20.6% | 4.0 | 29.1 m | 68.3% | 0.0 | 41.9 m |
| Car | 12.7% | 10.0 | 30.2 m | 59.8% | 0.0 | 49.6 m |
| Truck | 7.9% | 23.0 | 32.9 m | 46.0% | 2.0 | 55.9 m |

## Final-output score distribution per class (max_num saturation)

| class | n_boxes | score median | score p95 | max | <0.05 |
|---|---|---|---|---|---|
| Pedestrian | 50300 | 0.025 | 0.101 | 0.891 | 78.9% |
| Cyclist | 67490 | 0.034 | 0.118 | 0.963 | 71.7% |
| Car | 15276 | 0.000 | 0.389 | 0.976 | 74.0% |
| Truck | 10577 | 0.000 | 0.101 | 0.984 | 90.7% |

## Radar support per bucket

| class | bucket | n | radar=0 | radar median | 3D-IoU>0.1 with ANY-class final box |
|---|---|---|---|---|---|
| Pedestrian | anchor | 65 | 52 | 0.0 | 13 |
| Pedestrian | score | 18 | 12 | 0.0 | 5 |
| Pedestrian | nms | 0 | 0 | n/a | 0 |
| Cyclist | anchor | 49 | 30 | 0.0 | 2 |
| Cyclist | score | 11 | 11 | 0.0 | 1 |
| Cyclist | nms | 0 | 0 | n/a | 0 |
| Car | anchor | 164 | 99 | 0.0 | 54 |
| Car | score | 10 | 5 | 2.5 | 4 |
| Car | nms | 0 | 0 | n/a | 0 |
| Truck | anchor | 124 | 57 | 2.0 | 12 |
| Truck | score | 0 | 0 | n/a | 0 |
| Truck | nms | 0 | 0 | n/a | 0 |

## Final output saturation

- frames at max_num=300: 471/480
- mean predictions per frame: 299.3 (per class: Pedestrian 104.8, Cyclist 140.6, Car 31.8, Truck 22.0)
