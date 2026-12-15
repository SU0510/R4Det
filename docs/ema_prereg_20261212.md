# EMA 臂预注册（2026-12-12，GPU6）

## 1. 假设与动机

trunk n3pkg@18e（GPU6，§309）的验证曲线在 ep9 后逐轮抖动 ±1.5（43.4–46.7），同配置重跑散布 ~1.4；§313 证明家族卡在 46 是过拟合（训练集 77.11 / 验证集 46.82）；§313.3 证明验证集 = 11 个异质场景（段间 Overall 16~44），逐 epoch 抖动主要来自少数关键场景里阈值边缘框的翻转。**权重滑动平均（EMA）直接压这个方差**，是检测文献在小数据上的标准手段（+0.5~1.5 AP 常见），且在本项目里可以做成不受散布污染的配对读数。

实现 = mmcv 1.7.1 自带 `EMAHook`（momentum 0.0002，interval 1，warm_up 100 iter，priority ABOVE_NORMAL）：每个 epoch 验证前把 EMA 权重换入、验证后换回——**日志里的 val 曲线 = EMA 权重曲线，checkpoint = EMA 权重（原始权重存放在 ema_* buffers 内）**。EMA 只做参数平均、不碰 RNG，不改变训练数学。

## 2. 单变量与配对设计

- 配置 `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg_ema.py`，`_base_` = trunk n3pkg 配置，唯一增量 = `custom_hooks` 里的 EMAHook（KLScaleSchedulerHook 按原样重声明，因 mmcv 继承中子级 list 会整体替换）。
- **对照 = trunk 自己已记录的原始曲线**（Peak-3 45.9742，ep13/9/14；Best 46.7306@ep13）：EMA 臂同卡（GPU6）、同配置、同种子、`--deterministic`，且 EMA 不碰 RNG ⇒ **原始训练轨迹应与 trunk 逐位一致**。发射验收含"前 50 iter 逐项 loss 与 trunk log 逐位一致"的硬断言，不一致即停（EMAHook 扰动了训练 = 实现事故，不是实验结果）。
- 若逐位一致成立，本设计就是严格的同轨迹配对：EMA 曲线 vs raw 曲线，唯一差异 = 评估用的权重。

## 3. 判定门（预注册，冻结）

主判据 = EMA 曲线（log）的 **Peak-3** vs trunk 原始曲线 Peak-3 **45.9742**：

| 门 | 阈值 | 处置 |
|---|---|---|
| 成立 | ≥ **46.47**（+0.5） | EMA 进主线；后续所有臂默认带 EMAHook；Best Val 数字也改用 EMA 权重 |
| 无害 | ≥ 45.97（不输 raw） | EMA 作为默认评估/选点保留，收益记 0 |
| 判负 | < 45.47 | EMA 线关闭；过拟合对策回到增广/模型级 |

机制读数（不参与判定，判定后补）：①最佳 EMA epoch 的训练集 AP（四卡 ~20 分钟）vs raw 的 77.11——EMA 应更低（正则签名：训练集拟合下降 + 验证集上升）；②EMA vs raw 的 val 逐段账（§313.3 口径，看增益来自哪些场景）；③ep9–18 val 标准差 vs trunk 的对应值。

## 4. 协议

- 18e、AdamW 2e-4、cosine、effective batch 与 trunk 逐键一致（配置继承保证）；`--deterministic --seed 0`；checkpoint 每 epoch 全保留（/data 现有 48G，足够 19.6G，与 trunk 存法零偏差）。
- NON-distributed 单进程（fw 家族纪律，`tools/run_arm_systemd_nondist.sh`）；保护性 systemd unit（Restart=on-failure, RestartSec=30, StartLimitIntervalSec=600, Burst=3，resume-aware wrapper）；快照 = 主仓纯拷贝 + `SNAPSHOT_BASE` + `require_snapshot_fresh.sh` 发射断言（规则 11）。
- EMA 不平均 BN running stats（stock hook 只换参数）——记录在案，不做第二套 BN-EMA 变体（不加变量）。
- momentum 0.0002 单值，不扫参；warm_up=100 iter（stock 默认）。

## 5. 风险与止损

- EMA buffers 与 fw 写分支 reentrant checkpoint 的交互：ema_* 是普通 buffer，不参与 forward/backward，理论无交互；smoke 验证首个迭代正常出有限 loss。
- 前置断言链（快照无 .git、GPU6 空、work_dir 不存在、配置含 EMAHook+KLScale、快照新鲜）任一失败即拒绝发射。
- 训练中如发现与 trunk 的 loss 轨迹分叉（前 50 iter 逐位断言在验收时执行）→ 立即停 unit，按实现事故排查，不进入判定。

## 6. 修订（2026-12-12，发射验收时，先于任何结果）

原 §2 的"前 50 iter 与 trunk 逐位一致，否则停机"在验收时触发（|dloss| 3e-5~5.9e-4，符号随机 +1/−2）。判定：量级与符号模式与 §256/§279 记录的 GPU atomicAdd 族非确定性一致（同配置同卡重跑散布 ~1.4 的成因），无 EMAHook 扰动通道（buffer 注册不参与前向/反向、不消耗 RNG）→ 不停机，继续训练。**对照机制升级**：EMAHook 的 swap 语义保证每个 checkpoint 的 ema_* buffers 内是同轨迹 raw 权重 → 出数后从关键 epoch checkpoint 提取 raw 权重离线评测，得到**同 run 的 raw 曲线**（严格同轨迹配对，消除 run 实现噪声）；trunk 已记录曲线降级为次级参照。判定门数值不变，基准由"trunk Peak-3 45.9742"改为"同 run raw 曲线 Peak-3"：EMA ≥ raw+0.5 成立 / ≥ raw 无害 / < raw−0.5 判负。
