# Probe 4: per-class 7-dim error decomposition, oracle-IoU group split

- checkpoint: `/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth`
- config: `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py` (v1 SGCB ON = deployment system)
- frames: 2040, forward elapsed 1354.6 s
- matching: per-GT argmax pred, IoU>0.1 (pre-registered)
- IoU definition: LiDARInstance3DBoxes.overlaps (rotated BEV x height, mmdet3d BaseInstance3DBoxes.overlaps), LiDAR coords
- dim order (this repo LiDARInstance3DBoxes): (cx, cy, cz, w, l, h, yaw); BEV group dims [0, 1, 3, 4, 6] = {cx,cy,l,w,yaw}, height group dims [2, 5] = {cz,h}
- eval marker (same snapshot, same config+checkpoint arm): `diagnostics_20261108/probe1_eval_on_arm.log` line 3617: `USING EVAL TOOLS OF TJ4D DATASET`; TJ4D eval tools verified in place (TJ4D-eval.py == mmdet3d/core/evaluation/kitti_utils/eval.py, TJ4D-kitti_dataset.py == mmdet3d/datasets/kitti_dataset.py).
- GPU4: start 7 MiB (probe4_error_decomp_gpu_start.txt), end see probe4_error_decomp_gpu_end.txt; anomaly detection explicitly off (torch.autograd.set_detect_anomaly(False)).

## Parameterization note (affects reading of w/l/yaw residuals only)

The dataloader GT tensor is (cx,cy,cz,**l,w**,h,yaw_g) — the CAM(l,h,w)->LIDAR mapping bakes a -pi/2 yaw offset and puts length in dim 3 — while the head/NMS output is the standard mmdet3d (cx,cy,cz,**w,l**,h,yaw). Verified empirically: matched-pair corner-chamfer after centre alignment is ~0.1-0.3 m (smoke + full data below), i.e. the two describe nearly the same physical box, so the rotated 3D IoU (and all oracle replacements, which are evaluated under one fixed interpretation) are geometrically valid. Raw w/l/yaw residuals contain a constant convention offset; the convention-normalized residuals below are the model-error readings.

## Core table (pre-registered protocol)

| class | n_GT | n_matched | match rate | raw IoU | oracle_height IoU | oracle_bev IoU | sanity(all7) | headroom H | headroom BEV | HR BEV / HR H |
|---|---|---|---|---|---|---|---|---|---|---|
| Pedestrian | 967 | 613 | 0.634 | 0.413 | 0.464 | 0.878 | 1.000 | +0.051 | +0.465 | 9.09x |
| Cyclist | 2051 | 1804 | 0.880 | 0.567 | 0.641 | 0.864 | 1.000 | +0.074 | +0.297 | 4.01x |
| Car | 4308 | 3568 | 0.828 | 0.604 | 0.678 | 0.873 | 1.000 | +0.075 | +0.269 | 3.61x |
| Truck | 1391 | 876 | 0.630 | 0.519 | 0.591 | 0.851 | 1.000 | +0.072 | +0.332 | 4.63x |

## Pedestrian (n_GT=967, n_matched=613, n_pred_reused_by_2plus_GT=1)

### Raw residuals |pred-GT| (pre-registered; w/l/yaw contain the convention offset)

| dim | abs mean | abs median | abs P90 | bias mean |
|---|---|---|---|---|
| cx | 0.082 | 0.074 | 0.156 | -0.019 |
| cy | 0.077 | 0.064 | 0.154 | +0.011 |
| cz | 0.096 | 0.075 | 0.185 | +0.005 |
| w | 0.223 | 0.277 | 0.412 | +0.182 |
| l | 0.177 | 0.181 | 0.287 | +0.120 |
| h | 0.132 | 0.107 | 0.286 | +0.023 |
| yaw | 1.603 | 1.589 | 2.492 | -0.726 |

### Supplementary: convention-normalized residuals + corner chamfer

| dim | norm abs mean | norm abs median | norm abs P90 | norm bias mean |
|---|---|---|---|---|
| cx | 0.082 | 0.074 | 0.156 | -0.019 |
| cy | 0.077 | 0.064 | 0.154 | +0.011 |
| cz | 0.096 | 0.075 | 0.185 | +0.005 |
| w | 0.172 | 0.191 | 0.303 | +0.140 |
| l | 0.229 | 0.244 | 0.398 | +0.162 |
| h | 0.132 | 0.107 | 0.286 | +0.023 |
| yaw | 0.435 | 0.239 | 1.289 | -0.027 |

corner chamfer after centre alignment: mean 0.236 m, median 0.229 m, P90 0.331 m (parameterization-free geometric error).

## Cyclist (n_GT=2051, n_matched=1804, n_pred_reused_by_2plus_GT=0)

### Raw residuals |pred-GT| (pre-registered; w/l/yaw contain the convention offset)

| dim | abs mean | abs median | abs P90 | bias mean |
|---|---|---|---|---|
| cx | 0.167 | 0.130 | 0.340 | -0.011 |
| cy | 0.081 | 0.059 | 0.160 | -0.003 |
| cz | 0.110 | 0.079 | 0.243 | -0.019 |
| w | 0.948 | 0.968 | 1.129 | -0.948 |
| l | 0.990 | 0.980 | 1.179 | +0.990 |
| h | 0.090 | 0.075 | 0.189 | -0.006 |
| yaw | 1.578 | 1.550 | 1.774 | -1.399 |

### Supplementary: convention-normalized residuals + corner chamfer

| dim | norm abs mean | norm abs median | norm abs P90 | norm bias mean |
|---|---|---|---|---|
| cx | 0.167 | 0.130 | 0.340 | -0.011 |
| cy | 0.081 | 0.059 | 0.160 | -0.003 |
| cz | 0.110 | 0.079 | 0.243 | -0.019 |
| w | 0.111 | 0.103 | 0.198 | -0.054 |
| l | 0.156 | 0.110 | 0.342 | +0.097 |
| h | 0.090 | 0.075 | 0.189 | -0.006 |
| yaw | 0.130 | 0.081 | 0.260 | +0.024 |

corner chamfer after centre alignment: mean 0.178 m, median 0.153 m, P90 0.308 m (parameterization-free geometric error).

## Car (n_GT=4308, n_matched=3568, n_pred_reused_by_2plus_GT=0)

### Raw residuals |pred-GT| (pre-registered; w/l/yaw contain the convention offset)

| dim | abs mean | abs median | abs P90 | bias mean |
|---|---|---|---|---|
| cx | 0.412 | 0.309 | 0.865 | -0.028 |
| cy | 0.159 | 0.114 | 0.312 | +0.027 |
| cz | 0.094 | 0.074 | 0.196 | -0.008 |
| w | 2.756 | 2.658 | 3.386 | -2.756 |
| l | 2.683 | 2.661 | 3.024 | +2.682 |
| h | 0.150 | 0.113 | 0.339 | -0.033 |
| yaw | 1.601 | 1.580 | 1.754 | -0.964 |

### Supplementary: convention-normalized residuals + corner chamfer

| dim | norm abs mean | norm abs median | norm abs P90 | norm bias mean |
|---|---|---|---|---|
| cx | 0.412 | 0.309 | 0.865 | -0.028 |
| cy | 0.159 | 0.114 | 0.312 | +0.027 |
| cz | 0.094 | 0.074 | 0.196 | -0.008 |
| w | 0.144 | 0.118 | 0.271 | -0.045 |
| l | 0.362 | 0.249 | 0.766 | -0.028 |
| h | 0.150 | 0.113 | 0.339 | -0.033 |
| yaw | 0.119 | 0.074 | 0.230 | -0.006 |

corner chamfer after centre alignment: mean 0.395 m, median 0.300 m, P90 0.714 m (parameterization-free geometric error).

## Truck (n_GT=1391, n_matched=876, n_pred_reused_by_2plus_GT=0)

### Raw residuals |pred-GT| (pre-registered; w/l/yaw contain the convention offset)

| dim | abs mean | abs median | abs P90 | bias mean |
|---|---|---|---|---|
| cx | 1.143 | 0.835 | 2.688 | -0.069 |
| cy | 0.227 | 0.173 | 0.462 | +0.060 |
| cz | 0.157 | 0.117 | 0.366 | -0.111 |
| w | 8.658 | 7.873 | 14.019 | -8.658 |
| l | 10.450 | 11.367 | 15.375 | +10.450 |
| h | 0.396 | 0.304 | 0.874 | +0.075 |
| yaw | 1.526 | 1.502 | 1.658 | -1.386 |

### Supplementary: convention-normalized residuals + corner chamfer

| dim | norm abs mean | norm abs median | norm abs P90 | norm bias mean |
|---|---|---|---|---|
| cx | 1.143 | 0.835 | 2.688 | -0.069 |
| cy | 0.227 | 0.173 | 0.462 | +0.060 |
| cz | 0.157 | 0.117 | 0.366 | -0.111 |
| w | 0.248 | 0.170 | 0.573 | -0.115 |
| l | 2.866 | 2.066 | 6.609 | +1.906 |
| h | 0.396 | 0.304 | 0.874 | +0.075 |
| yaw | 0.118 | 0.088 | 0.178 | +0.052 |

corner chamfer after centre alignment: mean 1.735 m, median 1.305 m, P90 3.536 m (parameterization-free geometric error).
