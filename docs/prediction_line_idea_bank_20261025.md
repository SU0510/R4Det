# 预测线 Idea Bank（2026-10-25 冻结，供 2026-10-25 → 11-25 独立执行）

> 配套 `docs/prediction_line_plan_20261025.md`（v2 执行序列，下称"执行计划"）。
> 本文是**想法银行**：≈45 个方向，每个附 假设 / 机制理由 / 怎么做 / 怎么验证 /
> **证伪条件（kill）** / 成本 / 接入点。此后无人可商量，故每条都必须自带 kill 标准——
> 你要的不是相信它们，而是高效地淘汰它们。
> 用法：每周从 Tier-1 队列取 1–2 个，穿插在执行计划的 slot 里；每周留一个"便宜验证日"
> 跑 A/E 类（零训练）想法。**淘汰一个想法也是产出，记进 §13 淘汰日志。**

---

## 0. 判别框架：先问三个问题再动手

1. **杠杆是哪类？** 压力 P（迫使无观测出力）/ 目标 T（预测什么）/ 结构 S（怎么算）/
   评估 E（怎么测）/ 训练动力学 X（怎么优化）/ 数据 D（喂什么）。
   单变量原则 = 一次只动一类里的一格。
2. **机制故事是什么？** 能否一句话说清"为什么这个改动会让 prior 赢过 persistence"。
   说不清的（纯"也许更好"）排 Tier-3。
3. **多快能杀？** 优先便宜可杀的：探针/分析类（小时级）> config-only 12e（1 天）>
   改代码 12e（2 天）。同等假设强度下，永远先跑便宜的。

**全月最重要的认知锚点**：persistence 赢，是因为 BEV 场景 80% 是静态的且帧率高
（相邻帧几乎不变）。所以一切好想法都在做以下三件事之一：
(a) **别让 prior 与 persistence 比复制场景**——把预测目标改成残差/运动/新生物；
(b) **把"复制"这部分白送给它**——先 warp 再预测（利用已有 alignment）；
(c) **只在预测有意义的地方施压**——运动区域、丢弃帧、新目标出现处。

---

## 1. 探针效度检验（E 类，最优先——先证明尺子是直的）

> 执行计划的 G-probe 是所有判决的尺子。下列负控制**必须在 W1 内完成**，
> 否则后面所有 PASS/FAIL 都可能是探针伪影。

- **E-1 时间打乱控制**：把探针的序列帧顺序随机打乱后重跑。预期：prior 与
  persistence 的 cal_r2 都应塌到 ~0（帧序无效时谁都预测不了）。
  **kill 探针的条件**：若打乱后 prior 仍 >0.2，说明探针在测序列无关的东西（泄漏），
  先修探针再谈一切。
- **E-2 随机初始化控制**：probe 一个未经训练（或 1-iter）的融合权重。预期 cal_r2≈0。
  排除"任何权重都能过门"的退化解。
- **E-3 更强对手——flow-persistence**： rival 从 `e_t` 升级为 `align(e_t)`（用融合自己
  的 deformable alignment warp 到 t+1 再当 persistence）。若 prior 打得过裸
  persistence 打不过 flow-persistence ⇒ **运动补偿才是缺失机制**，直接触发 S-2。
  这个控制同时是论文最硬的 related-baseline。
- **E-4 探针-AP 一致性**：同一 ckpt，probe 的 next_frame cal_r2 与 C1(k=1) AP 保持率的
  相关性（跨 ≥6 个在盘 ckpt）。若不相关，"latent 预测好"≠"prior 路径可用"，两个
  端点要分开claim。

## 2. A 类：零训练分析（每天都能做，论文分析章的原材料）

- **A-1 跨 run 元分析散点**（便宜、独此一家）：对在盘 ~8–12 个 ckpt（run10、
  no2d_igdr 各 seed、mci_v2、mci_pred、balanced_pred、gpmsf armA、18e…）各跑一次
  §107 探针，画 "AP(ep12–16) vs prior cal_r2" 散点。三个可能结果都有论文价值：
  正相关（时序特征好 ⇔ 预测好）/ 负相关（**"检测最优特征是反预测的"**——惊人且
  可写）/ 无关（时序融合的价值不在预测——支持止损叙事）。
- **A-2 Doppler 误差地图**（利用 4D radar 独有的径向速度；`me_rssm/radar_motion_chain.py`
  已有 MOTION_STAT_CHANNELS）：把 |mu_q−mu_p| 逐 cell 图与雷达 Doppler 密度图求空间
  相关。**假设**：prior 误差集中在运动目标上。若成立：(i) 论文机制图"预测难点=运动"；
  (ii) 触发 T-7（Doppler 加权预测损失）。若不成立（误差与运动无关）：prior 连
  "哪里难"都不知道，问题比预想严重，利好 S 类结构改动。
- **A-3 std 校准检验**：prior_std（exp(logstd_p)）与实际 |e_{t+1}−e_t| 的相关性 /
  reliability curve。**假设**：当前 std 头是装饰（不校准）。若不校准 → T-8（NLL
  innovation 损失）有了明确动机，且"不确定性可用"这条消费者线提前排雷。
- **A-4 预测价值天花板（oracle future）**：分析脚本把检测头喂"偷看了 t+1 的 posterior"
  （把 t+1 的观测在 t 步就给 posterior），量 AP 增益 = 预测信息的价值上限。
  **这是全月最关键的定向实验**：oracle 增益 <0.3 AP ⇒ 预测永远不是 AP 杠杆，论文
  走"机制+鲁棒性"叙事，止损无悔；oracle 增益 ≥1.5 AP ⇒ 值得为它烧掉所有 Tier-1。
- **A-5 冷启动曲线**：eval 时前 k 帧不给观测（prior-only burn-in），k=0..3 的 AP 衰减。
  mainline vs drop-trained 对比 = 最直观的论文鲁棒性图。
- **A-6 逐类/逐距离保持率**：C1(k=1) 的 AP 保持率按类（Truck vs Ped）和距离段拆。
  假设：远距/小目标保持率低（BEV 分辨率下远物难预测）。
- **A-7 新生目标可预报性**：用 GT 检查"t+1 新出现（t 帧无匹配 GT）的框"，问 h_t/
  prior 对其所在 cell 是否已有响应（线性探针即可）。**假设**：新生物是 persistence
  失败的唯一来源，也是预测唯一能赚的分。若 prior 对新生物 0 响应 ⇒ 预测=外推运动
  而非"看见未来"，叙事按此写。
- **A-8 SWA/BN 复用**：用 `tools/swa_average_checkpoints.py` 对 ep8–12 平均、
  `tools/bn_recalibrate_checkpoint.py` 以 drop 模式重校 BN，各跑一次探针。
  假设：prior 路径的 train/eval BN 失配压低了探针读数（warp 后统计量漂移）。
  若 SWA/BN-recalib 抬升 cal_r2 ≥0.03 ⇒ 免费的机制增益，且所有历史探针读数需重标。

## 3. P 类：压力变体（drop 之外）

- **P-1 连续段丢弃**（Tier-1）：不是逐帧独立 Bernoulli，而是以概率 q 整段丢 2 帧
  （forcing h≥2 rollout）。机制：单步 drop 时 prior 只需学会"惯性外推一步"；
  连续丢弃才逼迫多步动力学。实现：drop 逻辑改为段采样（小代码）。验证：探针
  two_step 轴提升显著大于 next_frame 轴。kill：two_step 不升或训练不稳。
- **P-2 空间 patch 丢弃**（Tier-3，创意高成本中）：对 e_t 的 BEV 网格随机遮 25% 的
  patch（CoarseDropout on encoder input），迫使 prior 补全被遮区域 = 空间预测
  （遮挡鲁棒）。与全帧 drop 正交。验证：C1 变体——patch 遮挡下 AP 保持率。
- **P-3 模态不对称丢弃**（Tier-2，接雷达-相机卖点）：丢弃时保留雷达、遮相机
  （或反之），即"跨模态预测"。注意：当前 RSSM 在融合后 BEV 上操作，需在上游
  分模态出 BEV 才可行——实现重，只有在"雷达可单独成 BEV"的管线存在时才启动。
  先查 `ConcatConvFusion` 前的中间产物是否可拆。
- **P-4 反课程**（Tier-2）：p 从 0.5 衰减到 0.15（early 高压）。机制：pretrained
  起训时检测头还"新鲜"，早期高压塑造 prior 的表示；后期降压保 AP。与执行计划
  LD-3（正课程）互为对照，二选一先跑 LD-3。
- **P-5 软丢弃**（Tier-2）：不硬丢，把 e_t 加重噪声/模糊（σ 可调）。机制：硬丢造成
  的分布突变可能让 BN/损失不稳（已在 ep1 观察到 clamped 漂移），软丢弃是连续插值。
  若 LD-3 课程也压不稳，退到此格。

## 4. T 类：预测目标（预测什么）

- **T-1 对齐残差目标**（Tier-1，可能是全银行最值钱的一条）：把 innovation 目标从
  `e_{t+1} − e_t` 换成 `e_{t+1} − align(e_t)`（用融合自己的 deformable alignment 把
  当前观测 warp 到下一帧再作 persistence 基底），predictor 只学 flow 之外的残差。
  机制：等于把"运动补偿"白送给 prior，预测目标只剩真正难的部分。实现小（复用
  `_deform_align`）。验证：探针 margin 提升；kill：align 引入的梯度噪声让训练变差。
  **与 S-2 是同一思想的目标侧/结构侧版本，先跑哪个取决于 S-2 实现量。**
- **T-2 下一帧 BEV 前景 mask 预测**（Tier-1）：predictor 从 (h_t, mu_p) 出 t+1 的
  前景 mask logits，监督用 t+1 已有的 bev_mask 监督通路（`bev_mask_ce/dc` 基建在）。
  机制：分类式目标免疫"回归到均值"（82% 公共模问题），且天然聚焦物体而非背景。
  验证：mask 预报 AP（对 t+1 GT mask）+ 探针；kill：mask 太易学（背景主导）无信息。
- **T-3 未来框辅助检测**（Tier-1）：prior-rolled 特征过检测头，对 t+1 的 GT 框算
  检测损失（GT 在序列内就有）。机制：预测被直接锚定在任务上，最强的任务对齐压力。
  实现中（需在 history 帧循环里加一次 head 前向——显存 +~15%，先 100-iter 冒烟）。
  验证：探针 + C1；kill：显存爆/辅助梯度压垮主损失（权重需小，0.1–0.3）。
- **T-4 对比预测（CPC 式）**（Tier-2）：不回归，让 (h_t,mu_p) 从 K 个候选 e 中
  InfoNCE 挑出真 e_{t+1}（负例=同 batch 其他序列的 e_{t+1}）。机制：判别式目标
  对多解性鲁棒（未来本质多模态，回归必然坍到均值）。实现小。kill：acc 饱和太快
  （任务退化为实例识别）。
- **T-5 双向一致性**（Tier-3）：同时预测 t−1（后向）。机制：物理一致性正则。
- **T-6 多步 overshoot**（Tier-2）：h=1,2,3 的 innovation 目标各一损失（P-1 的目标侧
  配对）。与 P-1 二选一先跑（P-1 更根本）。
- **T-7 Doppler 加权预测损失**（Tier-2，依赖 A-2 成立）：innovation 损失逐 cell 乘
  雷达运动强度，只在"动的地方"施压。机制：静态区域的 innovation 是噪声，稀释梯度。
- **T-8 NLL innovation**（Tier-3，依赖 A-3）：把 innovation 回归改为高斯 NLL
  （predictor 出 μ,σ），迫使 std 头真正校准 → 直接产出可用的不确定性。
- **T-9 scale 归一**（Tier-3，免费试）：对 e 残差做 DreamerV3 式 symlog/单位方差
  归一，防远近距离幅度差。config 不行，小代码；只在 pred_loss 不降时试。

## 5. S 类：结构（怎么算）

- **S-1 冻结-蒸馏两阶段**（Tier-1，几乎免费！）：从 mainline 已训 ckpt（如 ep8/ep12）
  resume，**冻结 posterior/encoder/检测头/decoder，只训 prior+transition+predictor**，
  目标=匹配冻结后的 posterior（KL dyn-only + innovation）。机制：当前 KL 是移动靶
  （posterior 随检测训练漂移），蒸馏不收敛；冻结后 prior 有一个稳定老师。成本
  最低（改优化器 param 组冻结 + 6e 续训 ≈ 半 slot）。kill：冻结后 detector BN 统计
  漂移导致 AP 掉（可用 A-8 的 BN recalib 补）。
- **S-2 流解耦：prediction = warp(persistence) + residual**（Tier-1，机制上最对症）：
  显式重构输出路径——prior 先预测一个 offset/mask 场（复用 deformable 机制），
  把 e_t warp 到 t+1 作为"预测的底"，再叠 residual。等于把 E-3 的 flow-persistence
  内化成模型组件。机制：直接实现锚点 (b)"把复制白送给它"。实现中（新 head + 改
  forward）。验证：探针对 flow-persistence（E-3）的 margin——这才是真过门。
  kill：offset 场学崩（训练不稳），退回 T-1（目标侧版本）。
- **S-3 预测门控混合**（Tier-1，优雅）：逐 cell 门 `g(h_t)∈[0,1]`，
  `z_t = g⊙mu_q + (1−g)⊙mu_p`。机制：prior 与 posterior **逐格竞争**——观测可靠的
  格子 g→1，prior 有把握的格子 g→0；drop 时 g 自然回退。附带可解释性产物
  （"模型在哪里需要看观测"热图 = 论文图）。梯度路径：prior 通过 (1−g) 分支获得
  与 posterior 同台的监督。实现小（一个 1×1 conv + 改 select 段）。验证：探针 +
  g 的空间分布与 Doppler 相关（接 A-2）；kill：g 全饱和到 1（prior 完全弃权）。
- **S-4 双时间尺度状态**（Tier-2）：slow GRU（更新慢、承载静态场景）+ fast 状态
  （帧率、承载动态）。机制：persistence 优势=静态记忆；把静态显式分给 slow 路，
  fast 路专注预测增量。实现中大。验证：fast 路单独探针 vs persistence。
- **S-5 MCI 残差载体**（已在执行计划 C-1/MC-1）。
- **S-6 去解码器**（Tier-2）：删 decoder/recon（容量让给预测），只留 KL+预测+检测。
  机制：recon 目标与检测/预测争夺容量，且 §107 时代 recon 从未产生 AP 证据。
  config 可关（recon_loss_weight=0 已有键？若无则小代码）。kill：无 recon 后 KL
  发散（recon 可能起正则作用）。
- **S-7 EMA 靶后验**（Tier-2）：KL 的 q 用 stop-grad 的 EMA 后验。机制：同 S-1 的
  移动靶问题，但在线版（不用两阶段）。实现小（EMA shadow 参数）。
- **S-8 离散隐变量**（已在执行计划 X-1；补充动机：V3 的 KL 常年贴 floor 是 by design，
  离散+unimix 让"信息量"可控）。
- **S-9 transformer 历史注意力**（Tier-3，stretch）：把 ConvGRU 换成对 4 帧 token 的
  注意力。仅当本月其他全败且三卡有富余时考虑。

## 6. X 类：训练动力学

- **X-1 prior 组独立学习率**（Tier-1，config-only！）：mmcv `paramwise_cfg` 对
  `prior_mu/prior_logstd/transition/next_frame_predictor` 加 0.3× 或 3×。机制：
  prior 的梯度被检测损失主导的共享参数稀释/淹没，独立 lr 是最小成本的重平衡。
  两个方向都值得各一 slot（先 3×——prior 需要追上）。
- **X-2 检测梯度隔离**（Tier-2）：对 prior 路径 stop-grad 检测损失（只让 KL/预测训
  prior，检测只训 posterior 侧）。机制：回答"检测梯度对 prior 是老师还是噪声"。
  若隔离后探针升 ⇒ 检测梯度在污染 prior（重要发现）；若降 ⇒ 检测梯度是必要的
  任务信号（同样重要——支持 T-3）。
- **X-3 预测损失晚启**（Tier-3）：预测项 ep6 后才开（posterior 先稳）。与 S-1 互为
  软硬版本。
- **X-4 BN 轨迹监控**（免费）：逐 epoch 记录 prior 路径上 BN 的 running mean/var 漂移
  幅度，量化"drop 模式的 train/eval 失配"有多大（配合 A-8）。

## 7. D 类：数据侧

- **D-1 时间步长增强**（Tier-1，可能白捡）：训练序列以 stride 1/2 混采（stride 2 =
  时间压缩 2×，物体在 BEV 上位移翻倍）。机制：persistence 在 stride 2 下天然变弱，
  预测被迫学真动力学；且不改任何模型代码（数据采样层）。验证：stride 2 子集上
  探针 margin；kill：stride 2 序列数不够或 AP 崩。
- **D-2 时间打乱负控制训练**（Tier-3，仅诊断）：故意用乱序序列训 4e，探针应 FAIL——
  给"探针测的是时序因果"提供训练侧证据（与 E-1 呼应）。
- **D-3 序列边界数据增强**（Tier-3）：跨样本拼接？大概率破坏物理连续性，不建议。

## 8. 组合与冲突矩阵

- **正交可叠**：P-1(压力) × T-1(目标) × X-1(动力学) ——分别动不同轴，最终载体可
  同时含三者；S-3 与 P/T 全兼容。
- **同轴互斥（别同 run 混）**：T-1 vs T-4（目标类）；S-1 vs S-7 vs X-3（都是治移动
  靶，选一个）；P-1 vs D-1（都在加大时间难度，先各自单测再考虑合）。
- **依赖链**：T-7 ← A-2；T-8 ← A-3；S-2 ← E-3（先确认 flow-persistence 是强对手再
  内化它）；A-4 决定 T-3/T-5 类"任务对齐"值不值得重仓。
- **与执行计划的接缝**：Tier-1 的 P-1/T-1/T-2/S-1/S-3/X-1/D-1 各占 1 slot，建议在
  执行计划 §4 序列跑完、载体定型**之前**不做（避免扰动消融解释）；若 DP-0 只有
  PARTIAL/FAIL，它们就是 B/C 序列的弹药库，按 §0 三问排序插入。

## 9. 建议的每周节奏（独立执行版）

| 周一–周二 | 周三 | 周四–周五 | 周末 |
|---|---|---|---|
| 机制 run（执行计划卡 或 Tier-1 idea） | **便宜验证日**：A/E 类分析 + 探针 + 文档回填 | 机制 run | 读曲线、写归因、选下周牌 |

每天 15 min：更新 §12/§13 日志（今天杀了什么/学了什么）。**独研最大的风险不是
选错方向，而是忘记为什么开始一个方向**——日志就是防这个的。

## 10. Tier-1 快速参考（前两周的默认弹药队列）

| ID | 一句话 | 成本 | 首要验证 | kill |
|---|---|---|---|---|
| E-1..E-3 | 尺子效度（乱序/随机权重/flow 对手） | 小时级 | 探针读数塌陷/对手强度 | 探针泄漏即停一切 |
| A-4 | oracle future 天花板 | 半天 | AP 增益数字 | —（本身就是决策） |
| A-2 | Doppler×prior 误差相关 | 半天 | 空间相关系数 | —（正负都有叙事） |
| S-1 | 冻结-蒸馏 prior | 半 slot | 探针 margin | BN 漂移毁 AP |
| X-1 | prior 组 3× lr | 0（config） | 探针 margin | 不升即弃 |
| T-1 | 对齐残差目标 | 1 slot | 探针 margin | 训练不稳 |
| T-2 | 下帧前景 mask 预测 | 1 slot | mask 预报 AP | 目标过易 |
| S-3 | 预测门控混合 | 1 slot | 探针 + g 图 | g 饱和 |
| P-1 | 连续段丢弃 | 1 slot | two_step 轴 | 不升/不稳 |
| D-1 | stride 1/2 混采 | 1 slot | stride2 探针 | 序列不足 |

## 11. Tier-2 / Tier-3 总表（略写，需要时回来展开）

Tier-2：T-3 未来框监督、T-4 CPC 对比、T-6 多步 overshoot、T-7 Doppler 加权、
S-4 双时间尺度、S-6 去解码器、S-7 EMA 靶、X-2 检测梯度隔离、P-4 反课程、P-5 软丢弃、
A-5/A-6/A-8 鲁棒性细化、E-4 探针-AP 一致性。
Tier-3（stretch）：P-2 空间 patch 丢、P-3 模态不对称丢、T-5 双向、T-8 NLL、T-9 symlog、
S-9 transformer 状态、D-2 乱序负控、A-7 新生目标线性探针、X-3/X-4、S-8（升级版）。

## 14. 后补想法（2026-10-25 晚，三卡并行版催生）

- **D-4 Doppler 伪 ego 动作注入**（Tier-1，本轮最有想象力的新牌）：
  假设：transition 缺 action 输入是 prior 学不会动力学的被忽视根因之一；4D radar 的
  静态杂波 Doppler ≈ −ego 径向速度，可从每帧雷达点云用稳健统计（如中位数/众数桶）
  估出标量 ego 前向速度，喂进**代码里已存在的 velocity 通路**（`action_dim>0` 即启用，
  config 注释明示）。实现：预处理/hook 估 ego 速度标量 + config `action_dim=1`，
  不改融合代码。验证：单卡 12e 探针 + 三卡 12e 臂（G10）。kill：估计的 ego 速度噪声
  过大（与真值/帧间差相关性 <0.5）或训练不稳。**这是把"数据集无 ego 位姿"这一
  记录在案的结构性缺陷变成可绕过项的唯一便宜路径。**
- **S-10 BPTT2/3**（Tier-2，三卡专属）：rssm_bptt_steps=2/3 从未测过（§104.29 只盘了
  0/1；§104.32 指出 Dreamer 是 64 帧满深反传）。先 100-iter 显存冒烟；三卡 12e 臂。
  机制：一步反传只给 transition 一帧信用；两步才让"预测→观察→修正"链成环。
  kill：显存爆或 Δ≤0。
- **S-11 对齐容量组**（Tier-2，三卡 12e ×2 臂）：align_deform_groups 1→2、
  align_kernel 3→5。机制：运动补偿容量是独立于预测的轴；若扩容后 prior 探针
  自升，说明瓶颈在 warp 不在预测目标。
- **X-5 推理时 λ 混合**（Tier-1，**零训练**）：z = λ·mu_q + (1−λ)·mu_p，λ∈{0,0.25,
  0.5,1} 在任意 ckpt 上 eval 扫描。机制：posterior 是"看帧后的过拟合读数"，
  混入 prior = 推理正则；λ 扫描曲线本身是论文图（"多少先验最优"）。若 λ=0.75
  优于 λ=1 ⇒ prior 已有可用信息（即使探针没过门）——**负结果的补偿性证据**。
- **S-13 prior-only 蒸馏学生**（Tier-2）：以 mainline 为老师，训一个只走 prior 路径的
  学生（特征对齐蒸馏），产出"无观测依赖的部署模型"——C1 鲁棒性故事的终极形态。
  24e 臂（W4 视预算）。
- **A-9 eval-only 全因子族**（Tier-1，零训练）：对每个下线 ckpt 跑
  λ-blend × BN-recalib × SWA 的小型全因子（工具齐备：bn_recalibrate/swa_average）。
  每臂下线多送 3–4 个免费读数，一个月累计 ≈ 100+ 个免费数据点。
- **S-14 反事实探针**（Tier-2，零训练）：把 val 序列中"新出现目标"的帧区域抹掉
  e_t 对应 cell，看 posterior 是否退化到 prior（即观测是否真的在被使用）——
  探针效度 E 系列的空间版补充。

## 15. Dreamer-gap predictive RSSM registry（2026-11-01）

> 本节登记的是 **新的 predictive-RSSM 载体路线**，不是重新启动已经关闭的
> `posterior-delta + 外挂 predictor` 线。登记不等于自动开跑；每次只能选一个
> WM 臂，先写预注册，再按机制门决定是否继续。

### 15.1 先固定事实边界

- 现役主线和 `PosteriorDeltaReadoutRSSMFusion` 的检测读出使用
  `z_t=mu_q`（后验）；delta 臂是 `z_t + alpha * delta_hat`，不是纯 prior 读出。
- PPR / `BalancedPriorReadoutRSSMFusion` 确实把 `[h_t, mu_p]` 接到检测读出，
  但 ep12 prior 仍低于 persistence：prior R² `0.7392` vs persistence `0.7745`，
  win `0.423`。因此“把 prior 接到 readout”与“prior 本身可预测未来”是两件事。
- `MotionAlignedRSSMFusion` 的 deformable alignment 使用当前帧 `feat_t` 对齐历史
  `h/z`，随后才生成 `mu_p`。这不是严格的 prior，存在当前观测泄漏。
- 在完整当前帧检测里，posterior 天然强于 prior；如果没有缺失观测、遮挡、延迟、
  未来帧或候选运动消费者，prior 只能做辅助正则，不能单独支撑方法收益。

### 15.2 注册队列（按潜力与信息量排序，不按实现难度排序）

| 排序 | ID | 路线 | 首要假设 | 第一道机制门 | 成本/依赖 |
|---:|---|---|---|---|---|
| 0 | **WM-0** | prior-use / frame-drop 零训练底数 | 现有 prior 在丢失当前观测时是否有任何可用信息 | `k=0/1/2` 丢帧 AP、prior vs persistence、h=1/h=2 均报告 | 只读；先于所有训练 |
| 1 | **WM-1** | 去泄漏的严格 prior | 当前帧只能进 posterior，不能先经 deformable alignment 改写 transition | prior 在 h=1 超过 persistence，h=2 不反转；same-frame 只做 sanity | 12e；依赖 WM-0 |
| 2 | **WM-2** | 紧凑、动作条件化世界状态 | 全 BEV `256×248×216` 不适合作为 Dreamer 式动力学状态；应使用前景/候选 token 或 16×16×32 compact state，并输入 ego velocity/Doppler action | compact prior 先在 latent probe 过 persistence，再允许接检测 | 代码 + 100-iter smoke + 12e；依赖 WM-0，WM-1 优先 |
| 3 | **WM-3** | prior-only 多步 rollout | 单步预测只能学平滑；必须从 `mu_p` 连续生成 h=1/2/3 状态并与未来 posterior 对齐 | h=1 超过 persistence，h=2/3 不塌缩为常数或 persistence | 优先叠加在 WM-1/WM-2 胜者上，不单独先跑 |
| 4 | **WM-4** | prior 的实际消费者 | 只有在缺失/遮挡/延迟/未来帧/候选运动场景中，prior 才能对任务产生正收益 | 指定场景 AP/保持率或未来预测指标；普通全观测 AP 只作保护门 | 评测/任务改造；依赖 WM-1/2 |
| 5 | **WM-5** | Dreamer-faithful carrier 组合 | categorical + unimix、action、长窗口 full BPTT、每步 latent loss 是一个完整语义包，不应继续拆成孤立超参网格 | 先通过 WM-2/WM-3；否则登记为负结果 | 高成本；仅 WM-2 有正信号后启动 |

**状态（2026-11-02）**：WM-0 为 `PRIOR_USE_PARTIAL`；WM-1 strict 12e 已完成，
ep8/ep12 h=1/h=2 仍为 `PRIOR_BELOW_PERSISTENCE`，strict frame-drop k1 Overall 3D
保持率仅 `0.3758`；但全量 M1-H 的 history shuffle/reverse 与 h/z transplant 均显著
降 AP，判 `M1_DEPENDENCE_ONLY`。即 state 被因果使用，但不是可预测 prior。证据
`docs/evidence/wm1_strict_prior_ep12_20261102.json`。该结果不自动授权 WM-2/WM-3；
如继续 compact world state，必须另立预注册和独立假设。

### 15.3 尝试顺序与止损

1. 先做 **WM-0**；如果 prior 连缺观测场景都没有可测价值，不要直接上紧凑状态或长 BPTT。
2. 优先做 **WM-1**，因为它用最小结构回答“当前帧泄漏是不是根因”。
3. WM-1 prediction FAIL 已关闭 strict prior/PPR 这条最小改动线；不得自动转 WM-2 或
   靠调 predictor 权重救援。若另立 WM-2，必须先给出独立预注册，并先过 compact
   latent probe，不能先用检测 AP 代替机制门。
4. 只有单步 prior 过门后，才做 **WM-3**；多步失败时不能靠降低 prediction loss 或增加 predictor 权重救。
5. **WM-4** 是预测线的真正应用验收；普通全观测检测 AP 不单独算预测能力成功。
6. **WM-5** 只在 WM-2/WM-3 已有 PASS/PARTIAL⁺ 时作为载体忠实化复现，不先跑 categorical/BPTT 网格。
7. 所有 WM 臂统一记录：固定全量 2040 帧 val、区间均值、全轮峰值、best saved、
   h=1/2/3 的 prior/persistence R² 与 win、state hash、AP 保护门和逐 epoch 诊断。

### 15.4 明确不再重复的负结果

- 继续在当前 `[h_t,mu_p]` 外加 predictor 并扫 `pred_weight`、`delta_weight`、
  `delta_alpha`；
- 只换单步绝对 future feature / JEPA / flow 目标，不同时修 state 因果结构；
- 只在 full-BEV 空间 latent 上调 free-bits、BPTT1 或 MLP 宽度；
- 把 PPR readout 的 AP 或 same-frame prior R² 当作未来预测能力。
- 把 DC-RSSM-2 的 current-frame Doppler ego-warp 改成 t-1 lagged action 当作新机制：
  640 帧实测 t-1/t 的 ego solve 位移差 q90 仅 `0.00329 m`，约 0.01 个 BEV cell；
  且 DC-RSSM-2 的 spatial warp 已有 24e 负 AP 结果（§192）。

## 12. 执行日志（每天 3 行：做了/杀了/下一步）

（空，待填）

## 13. 淘汰日志（每杀一条记一行：ID/日期/证据/一句话教训）

（空，待填）
