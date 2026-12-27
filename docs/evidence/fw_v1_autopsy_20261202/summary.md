# fw_v1 GPU 验尸 + n3 包 全量读数（finish pass 自动生成 2026-12-03T03:44:01+0000）

v1 主体读数见 §263（commit 6bb791a）；本文件为 n3 包 + P5 补全。

## v1 终态结算（pts_bbox/KITTI/Overall_3D_moderate）

- Peak-3 Mean = **46.624**（epochs [16, 15, 14]）
- Best Val = **46.9088**（epoch 15）
- ep12-16：mean 46.058 / median 46.4701

## P1 写头 AUC（v1 ep18, val）

- n_cand=8462 pos=8105 neg=357, AUC overall=**0.8538146905893758**
- Car: AUC=0.8717724047288044 (n=4190)
- Cyclist: AUC=0.8770103436770104 (n=2062)
- Pedestrian: AUC=0.7246789586768599 (n=974)
- Truck: AUC=0.7562824394463669 (n=1236)

- P1-ext：train AUC=0.935554984017342 / val AUC=0.8538146905893758 / gap=0.08174029342796629

## P2 负例四分解剖（v1, neg=357）

|mode|Car|Cyclist|Pedestrian|Truck|
|---|---|---|---|---||
|flags_unknown|15|5|6|5|
|near_range_edge|36|2|0|8|
|occluded_ge2|10|5|2|36|
|true_disappear|154|25|13|27|
|truncated_ge08|4|0|0|4|

## P3′ 线性持久性探针（v1 vs base）

|arm|ep|fit_train_auc|val_auc|n_train|n_val|
|---|---|---|---|---|---||
|v1|2|1.0|0.7275641025641025|1669|541|
|v1|4|1.0|0.8936480186480187|1669|541|
|v1|6|1.0|0.8378496503496504|1669|541|
|v1|8|1.0|0.7980769230769231|1669|541|
|v1|10|1.0|0.8111888111888111|1669|541|
|v1|12|1.0|0.8433857808857808|1669|541|
|v1|14|1.0|0.6921620046620046|1669|541|
|v1|16|1.0|0.659965034965035|1669|541|
|v1|18|1.0|0.5559440559440559|1669|541|
|base|12|1.0|0.7505827505827506|1669|541|
|base|18|1.0|0.8541666666666666|1669|541|

## P4 训练集负例盘点（v1, pairs=5672 neg=858）

|mode|Car|Cyclist|Pedestrian|Truck|
|---|---|---|---|---||
|near_range_edge|46|7|4|16|
|occluded_ge2|72|38|12|18|
|true_disappear|334|71|94|99|
|truncated_ge08|22|6|3|16|

## n3 包（跨卡诊断：n3/对照训练在 GPU6，捕获在 GPU5）

### P1-n3 双边头 AUC（/data/lurui/work_dirs/future_write_n3_gpu6base_18e_seed0_20261201_wbtree/epoch_12.pth）

- n_cand=15664 pos=7989 neg=7675, AUC pooled = **0.5700271097514783**
- edge old: AUC=0.5745551767491046 (n=7822 pos=3989)
- edge recent: AUC=0.5653153956272774 (n=7842 pos=4000)

labels = median-split 残差（匹配对），非存续标签；keep/kill 门按 §262.5。

### P2-n3 负例四分解剖（neg=7675）

|mode|Car|Cyclist|Pedestrian|Truck|
|---|---|---|---|---||
|flags_unknown|824|48|87|173|
|near_range_edge|109|38|12|64|
|occluded_ge2|842|37|39|365|
|true_disappear|2332|1505|590|389|
|truncated_ge08|122|6|0|93|

### P3-n3 线性持久性探针（n3 单臂趋势）

|arm|ep|fit_train_auc|val_auc|n_train|n_val|
|---|---|---|---|---|---||
|n3|10|0.8347132480346885|0.5281408859840233|3063|903|
|n3|8|0.8248008955973558|0.4465691181377455|3067|903|
|n3|6|0.8087248379283777|0.5226059392726059|3067|903|
|n3|4|0.7983880098924347|0.5872342931166461|3067|903|

对照（gpu6base_det, writeback 树）仅 epoch_18 在盘，与 n3 (≤ep12) 无共同 ckpt → 暂为 n3 单臂趋势；配对需对照 ep≤12。

## n3 标签语义定谳 + 正确的逐边读数（2026-12-03 收尾，tools/probe_n3_label_semantics_20261203.py）

### 标签语义（公式级，writeback 树源码核实）

- 来源：`/data/lurui/source/r4det_e271dbe_writeback_20261113/me_rssm/future_write.py`
  （`build_batch_future_write_target` + `_median_split_labels` + `future_write_loss`）。
- 公式：同类 GT 最近邻贪心一对一匹配（BEV 中心距 ≤2 m，labels≥0，PC-range 过滤）
  → `disp_i = c_target − c_source` → 每样本 `flow = median_j(disp_j)`（每样本 ≥2 对）
  → 残差 `residual_i = ||disp_i − flow||` → **按 step 池**（该边该 batch 的全部匹配对）
  中位切分：top ceil(n/2) 残差 = 1，其余 = 0；全等退化时该边丢弃。
  loss = 类平衡 BCE（两类齐备才开），双边按权重 1:2 归一化合并（1/3 old + 2/3 recent）。
- **结论：n3 目标是二元的，但不是存在性/存续标签**——0 类与 1 类都是"匹配成功"
  （即两帧中都存在的）对象，标签语义 = "相对本 clip 主导流的运动强弱（超过/不超过
  中位数）"。**v1 式存在性 AUC（对照 0.854）在 n3 上结构性地不可计算**：候选集合只含
  匹配对，消失对象从不被写头评分（本 capture 中 n_unmatched_scored = 0）。
- 演变链：§258.1 预登记的是 persistence 标签（未匹配源 GT = 负例）→ §262.1 修订为
  残差中位切分（persistence 在 TJ4D 上 96.2% 正例、类平衡 BCE 退化）。§262.5 的
  "AUC≈0.5 → 掐"门写在修订之后，应按 n3 原生目标解读。

### P1-n3 正确读数（从 p1n3_capture.pt 重算；残差重建验证：15664 对 / 1778 边 label 0 mismatch、中心逐位一致 → 读数可信）

|edge|n|binary-target AUC|Spearman(logits, residual)|残差自检 AUC|
|---|---:|---:|---:|---:|
|old|7822|0.5746|0.164|0.896|
|recent|7842|0.5653|0.128|0.898|
|pooled|15664|0.5700|0.148|—|

逐类（binary-target AUC / Spearman）：old — Car 0.565/0.158、Cyc 0.528/0.010、
Ped 0.594/**−0.283**、Truck 0.531/0.139；recent — Car 0.574/0.150、Cyc 0.500/−0.084、
Ped 0.562/**−0.295**、Truck 0.527/0.194。

- 与前任 P1-n3 读数一致（0.5700 / 0.5746 / 0.5653 逐位复现），但语义定谳为
  "对训练目标的 AUC"，不是存在性 AUC。
- **公平度量建议（§262.5 门）**：n3 上应门控于 ① binary-target AUC（头对其自身
  训练目标的判别）与 ② Spearman(logits, residual)（连续排序能力）；两者测得分别
  ≈0.57 与 ≈0.13-0.16，均接近机会水平但非 0.5/0。**不得与 v1 的 0.854 数值对比**
  （标签语义不同 + 候选域不同：v1 含消失负例，n3 全为匹配对）。阈值设定与
  keep/kill 决定留用户 + 主会话。Ped 的连续 Spearman 为负而 binary AUC 为正，
  是 step 池中位切分与全局排序的差异所致，解读时注意。
- 读数文件：`n3_p1_existence_readings.json`（本目录 + work_dirs n3/ 各一份）。

### P3-n3 收尾确认

- p3n3_analyze 已成功（ep4/6/8/10 单臂，val AUC 0.587/0.523/0.447/0.528，无稳定趋势）。
- 配对对照（gpu6base_det, writeback 树）仍不可行：对照盘上仅 epoch_18，与 n3 捕获
  （ep4-10）无共同 epoch；n3 现训至 ep13，若需配对须等 n3 ep18 或对照补捕获。

## P5 preNMS 审计：被 GPU5 驱动层显存异常阻塞（2026-12-03 04:0xZ，未跑成）

- 前两次失败为机械原因（父目录未建 → 已修；v1 ckpt 含训练期遗留的
  `pts_bbox_head.sgcb_refiner._kpt_units` 键 → 值与现行代码常量逐位一致，
  已做等值剥离副本 `/data/lurui/tmp/p5_retry_20261203/epoch_18_kptstripped.pth`，
  sha256 f6545b28...，审计工具自带的逐键位校验会复核其余全部键）。
- 第三次起被硬件级异常挡死：**GPU5 只剩 110 MiB 可用显存**。
  - 时间线：03:00-03:38Z n3 P1 捕获在 GPU5 正常跑完 2295s；04:04Z 起任何
    >100 MiB 的 CUDA 分配一律 OOM（3 次 audit smoke + 直接 torch 探针，确定性复现）。
  - 矛盾读数：`torch.cuda.mem_get_info`（CVD=5）free=110.3 MiB 且 1 GiB cudaMalloc
    失败；而 `nvidia-smi -i 5` 显示 Used=1 MiB / Free=24080 MiB / **无任何 compute 进程**
    → ~24.4 GiB 被本命名空间不可见的持有者占用（GPU4 同时处于 ERR! 且有一个
    PID=[N/A] 的外来 compute 进程，宿主另有一个挂了 9.5 天的 D 状态
    `tee /sys/bus/pci/rescan`，驱动进程枚举已部分失效）。
  - 已排除：前任 finish watcher unit（03:39 其 P5 已失败，bash 因运行中脚本被改
    而错乱、>100% CPU 空转，确认无 GPU 子进程后已于 04:08Z 停止）；8 个其余
    CUDA 进程均为两条在跑训练的 dataloader spawn worker，CUDA_VISIBLE_DEVICES
    锁定各自父卡（GPU6/GPU7）。
- 结论与下一步：审计每 shard 需 ~4-6 GiB，GPU5 现状不可用。需用户级处置
  （找出/清掉外来持有者，或驱动重载/重启——后者会杀掉 n3(ep13/18) 与 dkpdet，
  须用户决策）。管线脚本已就绪：`tools/p5_prenms_audit_20261203.sh`
  （含 mkdir 修复、UUID 每次发射前复核、显存门控、2 帧 smoke 门），
  GPU5 恢复后一条命令重跑；本轮不做 keep/kill 判断，Ped/Cyc 增益通道归因
  待 P5 出数后补。

## 大文件落盘

- captures: `/data/lurui/work_dirs/fw_v1_autopsy_20261202/`（含 n3/ 与 p5_audit_*/shards+merged）
- P5 偏差说明: `p5_index_uuid_deviation.log`（03:39 首核 + 03:59 复核，index↔UUID 两核通过）
