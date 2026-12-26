# Probe 5: missed-GT death chain (anchor / score / NMS)

- frames: 3 (uniform val subsample)
- bucket priority: nms > score > anchor; IoU thr 0.10; raw-score thr 0.05; pre-NMS score thr 0.3; NMS-suppression BEV thr 0.5

## Self-check vs probe4 (final-output match rate)

| class | n_GT | n_matched | match rate | probe4 full | delta |
|---|---|---|---|---|---|
| Pedestrian | 2 | 2 | 1.000 | 0.634 | +0.366 |
| Cyclist | 2 | 2 | 1.000 | 0.880 | +0.120 |
| Car | 4 | 4 | 1.000 | 0.828 | +0.172 |
| Truck | 1 | 1 | 1.000 | 0.630 | +0.370 |

## Death-chain core table (share of missed GT)

| class | n_missed | anchor (1) | score (2) | nms (3) |
|---|---|---|---|---|
| Pedestrian | 0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Cyclist | 0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Car | 0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |
| Truck | 0 | 0 (0.0%) | 0 (0.0%) | 0 (0.0%) |

## By distance


### Pedestrian (n_missed=0)

| distance | n_missed | anchor | score | nms |
|---|---|---|---|---|
| <20m | 0 | 0 (0%) | 0 (0%) | 0 (0%) |
| 20-40m | 0 | 0 (0%) | 0 (0%) | 0 (0%) |
| >40m | 0 | 0 (0%) | 0 (0%) | 0 (0%) |

### Cyclist (n_missed=0)

| distance | n_missed | anchor | score | nms |
|---|---|---|---|---|
| <20m | 0 | 0 (0%) | 0 (0%) | 0 (0%) |
| 20-40m | 0 | 0 (0%) | 0 (0%) | 0 (0%) |
| >40m | 0 | 0 (0%) | 0 (0%) | 0 (0%) |

### Car (n_missed=0)

| distance | n_missed | anchor | score | nms |
|---|---|---|---|---|
| <20m | 0 | 0 (0%) | 0 (0%) | 0 (0%) |
| 20-40m | 0 | 0 (0%) | 0 (0%) | 0 (0%) |
| >40m | 0 | 0 (0%) | 0 (0%) | 0 (0%) |

### Truck (n_missed=0)

| distance | n_missed | anchor | score | nms |
|---|---|---|---|---|
| <20m | 0 | 0 (0%) | 0 (0%) | 0 (0%) |
| 20-40m | 0 | 0 (0%) | 0 (0%) | 0 (0%) |
| >40m | 0 | 0 (0%) | 0 (0%) | 0 (0%) |

## Sub-causes

| class | (1) no anchor@3m | (1) anchors but <0.05 | (2) raw 0.05-0.3 | (2) raw >=0.3 | (2) w/ pre overlap | (2) w/o pre overlap | (3) NMS-suppressed | (3) other(max_num) |
|---|---|---|---|---|---|---|---|---|
| Pedestrian | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Cyclist | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Car | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |
| Truck | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 |

## Radar support per bucket

| class | bucket | n | radar=0 | radar median | 3D-IoU>0.1 with ANY-class final box |
|---|---|---|---|---|---|
| Pedestrian | anchor | 0 | 0 | n/a | 0 |
| Pedestrian | score | 0 | 0 | n/a | 0 |
| Pedestrian | nms | 0 | 0 | n/a | 0 |
| Cyclist | anchor | 0 | 0 | n/a | 0 |
| Cyclist | score | 0 | 0 | n/a | 0 |
| Cyclist | nms | 0 | 0 | n/a | 0 |
| Car | anchor | 0 | 0 | n/a | 0 |
| Car | score | 0 | 0 | n/a | 0 |
| Car | nms | 0 | 0 | n/a | 0 |
| Truck | anchor | 0 | 0 | n/a | 0 |
| Truck | score | 0 | 0 | n/a | 0 |
| Truck | nms | 0 | 0 | n/a | 0 |

## Final output saturation

- frames at max_num=300: 3/3
- mean predictions per frame: 300.0 (per class: Pedestrian 84.7, Cyclist 167.7, Car 34.7, Truck 13.0)
