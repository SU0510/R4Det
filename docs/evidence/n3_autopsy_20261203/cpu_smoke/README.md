# CPU 侧验证证据（2026-12-03，ep2 ckpt，2 batches，全 CPU 计算）

- `p1n3_ep2_smoke_readings.json`：A 链（capture --probe p1n3 --device cpu
  → analyze）端到端通过，2 batches 12 候选，pooled AUC 0.361，
  old/recent 逐边 AUC 0.333/0.444（样本量极小仅验证链路）。
- `..._p2n3_readings.json`：P2-n3 负例分类链路通过（n_neg=6）。
- `f_smoke.json`：F edge-decomp 链路通过（old/recent 逐边 AUC+BCE+
  损失占比 0.363/0.637 ≈ w1:w2 归一）。
- `b_smoke.json`：B 双读出链路通过（train==val 同一 smoke 捕获，
  linear 1.0 / mlp 0.944，仅验证链路；真实中期读数见上层
  b_dual_readout.json）。
- `d_p4_smoke.json`：D 普查链路通过（20 pairs / 5 neg）。
- E/G smoke 读数（20 pairs）在 /data/lurui/work_dirs/n3_autopsy_20261203/
  smoke_cpu/e_median_ceiling_train.json（未拷贝，链路与全量同脚本）。

全部 smoke 的 import 可见性用空闲 GPU4（mmdet3d ops import 时 assert
cuda available；--device cpu 不创建 CUDA context，不占显存），计算全在 CPU。
