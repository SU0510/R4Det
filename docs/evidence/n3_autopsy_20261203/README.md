# n3 终态自动审计探针套件（n3_autopsy_20261203）

fw-n3-wbtree（`future_write_n3_gpu6base_18e_seed0_20261201_wbtree`，unit
`fw-n3-wbtree-gpu6`，18e）今晚自然结束后由 watcher 自动触发的终态审计，
是 v1 验尸（§263/§264）的 n3 对等物 + 3 个机制差异新探针。产出为
writeback 树下一步修改设计提供证据。

触发链：`tools/fw_watch_20261203.sh`（n3 settlement `.done` 后一次性
nohup）→ `tools/n3_autopsy_pipeline_20261203.sh`（本目录
`pipeline.log` + 逐步 `status/*.json`）。全量 GPU 步骤全部排在 G5
disp-shuffle 探针（`docs/evidence/v2ac_g5_20261203/.done`）之后、
GPU6 显存 <2GB 时执行。

## 探针清单 / 判定口径

| 探针 | 脚本 | 回答什么问题 | 判定口径 |
|---|---|---|---|
| A / P1-n3-final | `probe_fw_v1_autopsy_20261202.py`（capture --probe p1n3 + analyze）+ `a_p1n3_trend.json` 拼接 | ep18 终态 n3 头在自己中位分裂目标上的可读性 + ep12/16 中期趋势 | AUC（正类 = `_median_split_labels` 的残差上中位半区），全 val |
| B / P3-n3-final | `probe_n3_dual_readout_20261203.py` | 残差标签信息在不在冻结 h/z 行里？线性还是非线性可读？ | LogisticRegression(C=1) vs MLP(128) 的 val AUC；train 子集(400 seqs)拟合、val 同 ckpt 评估 |
| C / P5-n3 | `audit_pre_nms_recall_p5_20261203.py`（= 3f3d287 版，运行时复制进 wb 树使 ROOT 指向 wb 代码） | n3 ep18 vs 对照 gpu6base_det ep18 的 preNMS candidate 覆盖差异 | preNMS coverage（geometry/eligible mixed @ Ped/Cyc .25, Car/Truck .5），2 shards 全 val，非官方 AP |
| D / P4-n3 | `probe_n3_p4_census_20261203.py` | 存在性语义下这条数据线的负例结构（line-revival 情报） | 近边/遮挡≥2/截断≥0.8/真消失 四分类 × 类别（纯 CPU，laca 存在性 builder + wb 数据管线） |
| E / median-ceiling | `probe_n3_median_ceiling_20261203.py` | batch-pool 中位分裂后标签是否退化：残差是否低于 BEV 空间分辨率、标签是否≈绝对位移排序 | 残差幅度分位数 vs 0.32m 格距 / §265 0.253m、0.86m 常数；cos(disp,flow) 一致率；\|disp\| 对标签的 AUC；中位附近翻转歧义带占比 |
| F / edge-decomp | `probe_n3_edge_decomp_20261203.py` | old(w1)/recent(w2) 双边哪条在提供监督、哪条是噪声 | 逐边头 AUC + 类平衡 BCE（`future_write_loss` 精确公式）+ 组合损失占比（w1:w2 归一） |
| G / ego-residual | `probe_n3_median_ceiling_20261203.py`（同一次遍历输出） | 逐类中位流扣除后的残差幅度分布，量化"分辨率不足"假设 | 逐类残差分位数 vs 格距 |

A/B/E/F/G/D 全部只用 writeback 树自己的代码与 config
（`TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_gpu6base_det_future_write_n3.py`）；
唯一例外是 D 按其定义复用 laca 树的 v1 存在性 builder。

## GPU 纪律（重要偏差，有先例）

本机 torch 2.0.1+cu118 **无法从 UUID 形式 CUDA_VISIBLE_DEVICES 初始化
CUDA**（`RuntimeError: No CUDA GPUs are available`；NVML 可见但 runtime
不认）。因此 pipeline 采用与 2026-12-03 P5 重试相同的
用户已批准先例（`docs/evidence/fw_v1_autopsy_20261202/p5_index_uuid_deviation.log`）：
先用 `nvidia-smi -i <index>` 校验物理 index 6 的 UUID ==
`GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2`（不匹配则放弃全部 GPU 步骤），
通过后才导出字面 index 6。CPU 步骤 `OMP_NUM_THREADS=4`，仅以空闲 GPU4
作 import 可见性（mmdet3d ops 在 import 时 assert cuda available；
`--device cpu` 路径不创建任何 CUDA context，不占显存）。

## 中期读数来源（拼接用）

- ep4/6/8/10：`/data/lurui/work_dirs/fw_v1_autopsy_20261202/n3/` 下
  `p3_n3_ep{4,6,8,10}_{train,val}.pt`（训练子集 400 seqs / val 100 batches，
  当时跨卡在 GPU5 捕获）
- ep12：同目录 `p1n3_capture.pt`（全 val 1020 batches）
- 读数：`p1n3_readings.json`（ep12 AUC 0.5700）、`p3n3_readings.json`

## 状态

- CPU 侧已跑通并出全量读数：D、E、G、F（ep12）、B（ep4-10 中期段）。
- 待 GPU6（pipeline 自动执行）：A ep18/ep16 捕获+分析、B ep18 捕获、
  C 双臂 preNMS 审计。
