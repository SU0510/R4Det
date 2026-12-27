# OCGR 预登记：候选框条件化几何精修（2026-10-17）

## 1. 研究问题与决策

当前主线从 GP-MSF / RSSM 融合继续堆叠，已经多次出现“内部诊断有局部改善、Overall 3D moderate 不稳定或不动”的情况。现有归因显示：

- Car strict 近失配样本中约 70.3% 已满足 BEV 条件，但 3D 仍失败；
- Car 近失配中，oracle 只修 z 就能修复约 62.9%；
- Truck 的主要 oracle 受益集中在 size + height，约 67.0%；
- 当前融合分支已学习但任务输出效应约 3%，雷达证据覆盖不足，继续堆全局融合的收益依据不足；
- prior prediction、拉长 BPTT、全局 Transformer 均没有形成稳定 Overall 提升证据。

因此本次预登记的主候选不是“再换一种全局融合”，而是：

> **OCGR（Object/Candidate-Conditioned Geometry Refinement）**：保留现有 dense Anchor3DHead 粗检测，在粗回归输出的条件下，对 z、尺寸和 yaw 做有界 residual 精修。

第一版实现是**dense candidate-conditioned head refinement**，不是完整的二阶段 RoI detector；它用于以最低新增系统复杂度验证“几何读出是当前主要 AP 瓶颈”这一假设。若该版本通过机制门，再升级为原图 FPN + radar 局部重采样的候选框证据读取器；不能把第一版结果宣称为完整多模态 RoI 机制。

## 2. 可证伪假设

### H1：几何读出瓶颈

现有粗检测器已经产生足够召回的正候选，但 z、尺寸、yaw 的系统误差阻碍 strict 3D IoU。对粗回归结果进行受控精修，应优先改善 Car strict 和 Truck strict 的 3D 通过率，而不是只改变分类分数。

### H2：非退化

因为 refinement 从零初始化、只作用于预登记的几何维、带有界 residual，并保留原始粗分支，所以应避免 Ped/Cyc 因共享分类或全局融合改变而出现大幅回退。

### H3：机制可解释性

如果 AP 提升来自 OCGR，应同时观察到：

1. Car 的“BEV 过线但 3D 不过”数量下降；
2. Car z / size / yaw 误差下降；
3. Truck size / height 误差下降；
4. refined 预测的 TP→FN 不显著增加；
5. 变化不是只靠 score/NMS 重新排序，而是来自几何误差与 IoU 通过率改善。

若 AP 上升但以上几何证据不改善，只记录为性能现象，不宣称 H1 成立。

## 3. 唯一变量与明确非目标

### 唯一变量

在现有 `TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py` 配方上，仅打开：

- `pts_bbox_head.ocgr_refine=True`；
- refinement 输入为当前 BEV feature 与 coarse bbox code；
- 只输出并加入 `[dz, dw, dl, dh, d\theta]` 五个预登记维度；
- residual 使用 `tanh` 有界，初始 final layer 为零；
- 初始验证阶段对 coarse condition 与 feature 使用 detach，避免抢走主干梯度；
- coarse `conv_cls / conv_reg / conv_dir_cls`、RSSM、GP-MSF/ConcatConv、数据、优化器和训练日程保持不变。

### 非目标

- 不改 prior prediction、BPTT、seq_len 或 RSSM latent；
- 不同时更换 GP-MSF/RCFusion；
- 不加入全局 Transformer；若后续升级，只允许作为候选框局部证据读取器；
- 不用 GT 生成推理期 candidate/mask；
- 不改分类 logits；
- 不把 dense OCGR v1 写成完整二阶段 detector。

## 4. 验收门与停止条件

### 4.1 训练前硬门（必须全部通过）

- 默认配置构建成功；
- baseline checkpoint 在 `strict=False` 下仅产生 OCGR 新参数 missing keys，不出现 unexpected keys；
- OCGR 关闭时与旧 head 输出逐位等价；
- OCGR 开启但 final layer 零初始化时，分类、回归、方向输出逐位等价；
- residual 只写入五个预登记几何维；
- forward/backward 无 NaN，梯度存在；
- 训练入口使用 `tools/dist_train_runtime.sh ... --detect-anomaly off`，并确认三 rank receipt；
- 使用 numba-jit eval 版本，日志出现 `USING EVAL TOOLS OF TJ4D DATASET`；
- 不使用 GT 作为 refinement 输入。

### 4.2 正式训练性能门

主比较口径固定为：

- 区间均值：ep12–16 五轮等权均值；
- 全轮峰值：所有有 val 记录 epoch 的最高单点，写成“值 @ epoch”；
- best saved：实际保存权重中的 val 最高点，仅用于 checkpoint 可用性。

默认同 seed 与当前 no2d_igdr 基线配对。只有在以下条件同时满足时，OCGR 才进入论文候选：

- Overall 3D moderate ep12–16 mean 至少高于同 seed baseline **+2.0 AP**；
- Car strict 有稳定改善，且不是单靠 Ped/Cyc 或 Truck 回退换来的；
- Pedestrian loose、Cyclist loose 的窗口均值均不低于 baseline −0.5 AP；
- Truck strict 不出现明显下降；
- refined TP→FN 不出现与净提升同量级的增加。

若低于 +2.0 AP，但几何机制门明确通过，则记为机制有效但效果不足，停止继续堆模块，转向候选框局部原图/radar evidence 版本。若 AP 不变且机制门不通过，停止 OCGR 路线。

## 5. 逐轮记录与诊断

正式训练必须保留：

- 完整逐 epoch Overall、BEV、Car strict、Truck strict、Ped loose、Cyc loose 曲线；
- ep12–16 各项逐项均值；
- 全轮峰值及 epoch；
- best saved 及 epoch；
- OCGR residual RMS、按类别/anchor 的激活量、梯度范数；
- Car BEV-pass/3D-fail、z/size/yaw 误差；
- Truck size/height 误差；
- TP→FN / FN→TP 配对矩阵；
- 按 radar support（0、1–2、3–9、10–29、≥30 点）和距离分层；
- 粗候选召回是否下降；
- 配置快照、checkpoint、git commit、源文件 hash、运行时 receipt。

不得只报告一个 `BEST`，不得用单点峰值代替区间均值。

## 6. 低成本验证顺序（不启动完整 24e）

1. CPU 单测与 config build；
2. 单 batch forward/backward，检查 identity、梯度和维度；
3. 450-iter 冒烟或最短可用训练，确认 loss、显存、iter time 和 residual 量级；
4. 从 baseline checkpoint 做短验证，确认无加载/推理契约问题；
5. 只有训练前硬门和短跑结果均通过，才允许启动 GPU 5/6/7 的正式 24e。

短跑不能作为 AP 结论，只能作为可运行性和数值稳定性证据。

## 7. 实际结果与状态（正式训练完成后更新，2026-10-18）

- 预登记日期：2026-10-17；
- 训练次数：`n=1（正式 24e seed0，完成 ep15 val 后停止）`；
- 区间均值：`ep12–15，4 个 val 记录，Overall 3D moderate = 38.2466`；
- 全轮峰值：`Overall 3D moderate = 38.8429 @ epoch 14`；
- best saved：`Overall 3D moderate = 38.8429 @ epoch 14`（ep15 未保存）；
- 代码状态：dense OCGR v1 已实现；
- CPU head preflight：`PASS`（逐位 identity、几何维隔离、forward/backward 有限且梯度存在）；
- full config preflight：`PASS`（真实 OCGR config build；pretrained compatibility 仅新增 `pts_bbox_head.ocgr_conv.*` missing keys）；
- 参数增量：OCGR v1 head branch `199,804` parameters（当前 6 anchors × 7-code、64 hidden channels）；
- GPU real-batch smoke：`PASS`，1 train step + 2 val samples，峰值显存 8.90 GiB；
- 正式训练：GPU 5/6/7 上启动的 seed0 run 已在 ep15 val 完成后停止，work-dir `/data/lurui/work_dirs/ocgr_v1_dense_seed0`；
- runtime receipts：rank0/1/2 均确认 `anomaly=off`；
- 启动时资源：GPU 5/6/7 约 19.3/20.0/19.3 GiB；
- 训练前短跑命令：`CUDA_VISIBLE_DEVICES=5 /home/lurui/envs/miniforge3/envs/r4det/bin/python me_rssm/sanity/smoke_fgfull_gpu.py 1 configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_ocgr.py`；
- 结论：dense OCGR v1 未通过 AP 门；ep12–14 相对同 seed baseline 的 Overall 均值差为 `−1.0779 AP`，BEV 提升而 3D 下降。KL free-nats clamp 与 baseline 共同存在，不能单独归因于本次退化。完整曲线、逐类拆解和止损依据见 `docs/training_runs_full.md` §113.4–113.6。
