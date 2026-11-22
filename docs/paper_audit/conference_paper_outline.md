# 会议投稿论文大纲框架（v1，2026-11-19）

> 输入：`research_factbook.md` / `method_code_mapping.md` / `experiment_factbook.md` / `missing_evidence.md`，
> 以及 SGDet3D（RA-L 2025）与 R4Det（CVPR 2026）原文。
> 本文件只做**结构与证据编排**，不新增任何数字。所有数字均标证据等级：
> **[A]** 日志/JSON 溯源；**[B]** 单 seed / 单点 / doc-only；**[C]** 无证据或与证据冲突。

---

## 0. 先定死叙事，再写正文

### 0.1 当前证据能支撑什么、不能支撑什么

| 命题 | 现状 | 等级 | 能否写 |
|---|---|---|---|
| official_parity 主线 44.2573（ep12-16）/ 45.0920@ep13 | 日志复算一致 | A | 能，但必须标注是"配方栈 + 18e 单阶段协议" |
| matched 栈 RSSM 三 seed 37.8594±0.8128，GRU 三 seed 37.9892，Δ=−0.1298，t95 [−4.9664, 4.7069] | 区间已钉进 `tests/test_rssm_paper_evidence.py:13-19` | A | 能，只能写成"在本分辨率下无法拒绝零假设"，**不得写"等效""更优"**（§194 判决明令） |
| **时序融合 vs 无时序**（N4 24e 同协议、只改 `temporal_fusion=None`、seed0 配对） | §20：no-temporal 34.6496（ep12-16）/ 35.5903@ep20 vs RSSM seed0 38.3902 → **+3.7404 / +4.2897**；日志在盘（`work_dirs/no_temporal_N4_2x4_24e_seed0/20260824_160710.log.json`） | A（可回放；单臂单 seed） | 能写，且**必须写**；但属 N4 修复前栈，不可与 matched N3 栈拼成同一张阶梯 |
| **RSSM state 的候选级几何信息**（§200） | P0→P1 mean decoded IoU **+0.0300**；空间 roll 对照 **+0.0433**（排除"任意高维状态"解释）；GRU 侧 +0.0145（incremental **+0.0155**） | A（只读探针，同 epoch ckpt） | 能写——这是"状态确实携带 GRU 没有的信息"的直接证据 |
| **该信息能否兑现为 AP**（§185 additive readout） | real−zero **+0.0918**（< pre-reg +0.10 门）；Overall 2D −0.4988、BEV −0.2529 保护门 FAIL；§200 Truck −0.0058 → 无可用阈值 | A（三 producer） | 能写——"信息存在但读不出"是本论文的核心张力 |
| 44.26 − 37.86 = +6.40 归因 RSSM | 两线 RSSM 超参逐位相同，差异来自 2D mask/SRP/GDC/anchor/协议 | A（事实） | **不能**写成 RSSM 增益 |
| writeback concat +0.5263（44.7836 / 46.3681@ep13） | 三卡 18e 单 run | B | 能写，必须标"单 seed、待复现" |
| Q-only 部署期重排 +0.4535（两 seed）/ +0.6630（三 producer ep24） | JSON 核对通过 | A | 能写，限定"部署期"，不做训练级主张 |
| RSSM vs SOTA（SGDet3D 41.82 / R4Det 47.29 mAP3D） | 我方最好受控配置 44.26；LACA+SGCB 单卡 46.40 但三卡塌陷 | A | **不能**写 SOTA；只能作"参考点"并说明协议差异 |
| SGCB 三卡 −0.7174；单卡 +2.1417 伴 Car strict −3.1627 | 日志复算一致 | A | 只能作负结果/协议敏感性 |
| 预测线（PPR/DP/MO/post-δ/inline/bufpred/WM-2）全线负 | 多数 [doc-only] | B | 能写，作机制发现 |
| EID / VoD / FPS / 训练级 Q | 无 GPU 实验 / 无数据 | C | 不写 |

### 0.2 三条可选叙事（三选一，不可混）

| 计划 | 一句话论点 | 需要的补实验 | 目标会场 | 现在就绪度 |
|---|---|---|---|---|
| **N1（推荐，analysis-first）** | 三层结论：**循环（vs 无时序）真实有效（+3.74）；随机性（vs GRU）在检测指标上无收益；但随机状态携带 GRU 状态约 2 倍的候选级几何信息，只是现有读出兑现不了** | G0 + G1b（无时序臂进 matched/official 栈）+ G4 + G5 | RA-L / IROS / ICRA / CVPR-W | **85%，可开写** |
| **N2（gain-first，被门控）** | RSSM 时序槽 + LACA + 读出改造，在 TJ4D 上取得稳定提升 | G1（official 栈 RSSM/GRU 单变量）× 3 seed、G2（2×2 收口）、G3（writeback 第二 seed）、G5（协议对齐）；若冲 CVPR 还需 VoD | CVPR / ICCV / NeurIPS | **30%，取决于 G1** |
| N3（module paper，"我们把 RSSM 搬进 BEV"） | 提出 Motion-Aligned RSSM | —— | —— | **不可投**：审稿人一问单变量消融即崩（对应风险 R1/R2） |

**决策规则（写死）**：
- G1 若 Δ(RSSM−GRU) ≥ +1.0 且三 seed CI 不含 0 → 转 N2；否则 N1，且 G1 的负/中性结果本身作为 N1 的 Table 3。
- G2 若 2×2 矩阵给不出 LACA 的独立正贡献 → 全文不出现 LACA/SGCB 的方法主张，只进负结果表。

### 0.3 N1 的一句话骨架（三层，逐层都有 A 级证据）

> 在 4D radar-camera BEV 检测器上，我们做了一次**三级受控剥离**：
> **(i) 循环有没有用**——同协议只关掉 `temporal_fusion`，指标从 34.6496 掉到 38.3902−3.7404（N4 栈，seed0 配对，日志在盘），循环是真实增益；
> **(ii) 随机性有没有用**——把 RSSM 换成匹配的 deformable GRU，三 seed Δ=−0.13、t95 [−4.97,4.71]，**随机状态在检测指标上不可分辨**；
> **(iii) 随机状态到底带没带信息**——候选级探针显示 RSSM `h/z` 相对 pre-temporal 特征 +0.0300 IoU、相对空间 roll 对照 +0.0433、相对 GRU 特征增量 +0.0155，**信息确实存在且不是任意高维状态可比**；
> 但把它接到冻结的 quality 读头上只兑现 +0.0918（未过 +0.10 预注册门）且击穿 2D/BEV 保护门。
> 结论：**瓶颈不在状态，在读出的兑现方式**——并据此给出可部署读出（concat 写回 +0.53、Q-only +0.45/+0.66）与"何时不该上随机状态"的判断准则。

这条骨架比原版强的地方：把"负结果"升级成"信息—兑现鸿沟"，且每一层都有独立证据；风险是第 (iii) 层必须严格区分 **[信息量级]** 与 **[部署级]**，不得合并成"RSSM 提升精度"。

---

## 1. 标题 / 摘要 / 贡献点

### 1.1 标题候选
1. **What Does a Stochastic World Model Buy a 4D Radar–Camera BEV Detector? A Controlled Study of Recurrent Temporal Fusion**
2. Filtering, Not Forecasting: Diagnosing Stochastic Temporal State for 4D Radar–Camera 3D Detection
3. Where Temporal Gains Leak: A Readout-Bottleneck Analysis for 4D Radar–Camera BEV Detection

选 1（N1）或 3（若把"读出瓶颈"做成主图）。避免出现 "RSSM for 3D detection" 式 module 标题（会被按 N3 审）。

### 1.2 摘要骨架（逐句槽位，方括号为待填）

1. 背景：4D radar-camera 融合已是主流配置，R4Det/SGDet3D 用确定性时序融合取得 SOTA；但"时序模块的三层设计选择（要不要循环 / 要不要随机 / 状态怎么读出）"从未被分别检验。
2. 问题：已有工作把时序增益与配方栈（深度监督、2D 语义、anchor 配方）混在一起，无法回答任一层。
3. 做法：在 R4Det 架构上把时序槽做成可控变量：无时序 / 匹配 deformable GRU / Motion-Aligned RSSM；同一数据流、同一评估、多 seed。
4. 结果 1（A）：**循环有效**——只关闭时序模块，ep12-16 从 38.3902 掉到 34.6496（seed0 配对，Δ=−3.74）；**随机性无效**——RSSM 对 GRU 为 Δ=−0.13、t95 [−4.97, 4.71]，本设计无力分辨。
5. 结果 2（A，信息量级）：但随机状态并非无用——候选级探针显示 `h/z` 相对 pre-temporal 特征 +0.0300 IoU、相对空间 roll 对照 +0.0433、相对 GRU 特征的增量 +0.0155。
6. 结果 3（A，部署级）：该信息未能兑现——冻结 quality 读头的 additive 接入只 +0.0918（未过 +0.10 门）且击穿 2D/BEV 保护门；相反，整体读出改造有效：concat 写回 +0.53、Q-only 重排 +0.45/+0.66（三 producer 同号）。
7. 结论/准则：据此给出"循环有用、随机性中性、读出决定兑现率"的三条设计准则，并公开全部负结果与代码锚点。

### 1.3 贡献点（4 条，均可被证据表逐条兜住）

- **C1（分层剥离）** 首个把 BEV 时序槽拆成"无时序 / 确定性循环 / 随机循环"三级、并在 4D radar-camera 检测上逐级做单变量对照的工作：循环 +3.74，随机性 −0.13（CI 覆盖 0）。
- **C2（信息—兑现鸿沟）** 用候选级探针证明随机状态**确实携带**确定性基线没有的几何信息（+0.0300 vs +0.0145，空间 roll 对照 +0.0433），同时证明现有读出无法兑现（+0.0918、2D/BEV 保护门失败、Truck 负向）——把"世界模型不适合"从断言变成可测量的两段式结论。
- **C3（可部署读出）** 两个读出改造：concat 写回（+0.5263，单 seed）与冻结骨干 quality 重排（+0.4535 两 seed / +0.6630 三 producer），后者在三个独立 producer 上同号。
- **C4（可复现与负结果档案）** 统一评估协议（AP40、Overall 公式、GT 往返无损）+ 定版代码锚点 + 10+ 负结果臂的可追溯档案。

> 审稿人视角：C1+C2 是 novelty（诊断性贡献），C3 是可落地部分，C4 是复现性。**C2 必须写成"信息存在 / 兑现失败"两句话**，写成一句"RSSM 有信息所以有效"会被 §185/§200 自己的数据打脸。

---

## 2. 章节大纲（按 RA-L 6 页 / CVPR 8 页双版本给预算）

### Abstract（0.25 p）
见 §1.2。

### 1 Introduction（1 p）
- 段 1：4D radar-camera 配置与两类难题（稀疏、无 ego pose）——沿用 R4Det 的问题陈述，但**一句话交代我们不改前端**。
- 段 2：时序融合现状：R4Det DGTF（DCN 对齐 + GRU 门控，确定性）、CRN 通道堆叠、BEVFormer/VideoBEV 循环。指出共同缺口：**没有任何工作报告随机隐状态相对确定性 GRU 的单变量对照**。
- 段 3：世界模型（Dreamer 系）在驾驶感知中被反复移植，但缺少"移植是否值得"的度量。
- 段 4：我们的三个问题 Q1/Q2/Q3 + 答案预告（一句一个数字）。
- 贡献 bullets（C1–C4）。
- **图 1**：总览架构（三阶段：几何/融合 → 时序槽 → 读出），时序槽内部展开 RSSM 与 GRU 两条可替换路径。

写作纪律：Introduction 里不得出现 44.26 与 37.86 的并列；若必须给数字，只给 matched 三 seed 与 Δ/CI。

### 2 Related Work（0.75 p）
- 2.1 4D radar-camera 3D detection：RCFusion、CRN、RCBEVDet、HyDRa、CRAFT、RADIANT、CVFusion、**SGDet3D**（dual-branch + localization-aware cross-attention）、**R4Det**（PDF/DGTF/IGDR）。定位：我们以 R4Det 为基底，只动时序与读出。
- 2.2 BEV 时序融合：BEVFormer、VideoBEV、StreamPETR、DFA3D/BackwardProjection（LACA 的来源）、R4Det DGTF。强调 DGTF 是本文 RSSM 的**确定性特例**（DCN 对齐 + 门控）。
- 2.3 Latent world models：Dreamer v1–v3；说明我们只取 filtering 语义（单步、无 reward、无 rollout），并在 §4.6 给出为何 prediction 语义不适用。
- 表 0（可选，附录）：本文模块 vs SGDet3D/R4Det 的对应关系（避免审稿人误判"新瓶装旧酒"）。

### 3 Method（2 p）
#### 3.1 Base detector（0.4 p）
camera：ResNet50-FPN → GeometryDepth_Net（72 bins）→ LSS → BEV 216×248；radar：0.16 m pillar → PointPillarsScatter → SECOND/SECONDFPN → 384 通道；融合 → 256 通道 BEV；Anchor3DHead（8 anchor/格，4 类）。**明确写出"前端与检测头沿用 R4Det 接口"**，避免被要求逐模块消融。

#### 3.2 Motion-Aligned RSSM（0.8 p）
公式（与 `rssm_fusion.py:843-917` 一一对应）：
- 对齐：`(Δp,m)=Conv([x_t,h_{t-1}])`，`h̃_{t-1}=DCNv2(h_{t-1};Δp,m)`（z 同样对齐）；初始化恒等形变（有测试断言）。
- transition：ConvGRU（状态宽 256，非 128——128 只是 encoder/decoder 隐宽）。
- prior `p(z|h)`、posterior `q(z|h,e)`，对角高斯，std∈[0.1,1.0]。
- free-bits KL：**逐元素** clamp 1.0 nat；KL ramp ep0→8。
- recon：decoder 重建 RSSM 前 BEV（MSE）。
- 写回：`output = Conv(z_t) + feat`（残差）。
- 训练采样 / 推理取均值（**必须写对**，docstring 是错的）。
- 状态语义：每序列 reset；无效历史帧 `reset_for_samples`。

#### 3.3 Bounded burn-in（BPTT0）（0.3 p）
seq_len=3，burn-in=2 帧在 `no_grad` 下前向，写回前 detach。给出代价陈述：跨帧 credit 被截断，predictor 类子损失在此设置下梯度恒零（有测试与代码锚点）。这一节是 C2 的一半，也是复现性卖点（显存/速度）。

#### 3.4 Readout variants（0.5 p）
- R0：残差 add（主线）。
- R1：concat + 1×1 conv，恒等初始化（writeback concat）。
- R2：冻结骨干的 head-side quality 读出（conv_iou，12,336 参数）。
- （仅 N2）R3：SGCB anchor-wise 几何残差读出头。
用一张小图统一四种读出，说明"时序状态以何种方式进入判决层"——这是全文的机制主线。

#### 3.5 （N2 版本）LACA：pre-RSSM 观测侧 backward projection（0.3 p）

**方法节不要写 44.26 之外的任何性能数字**，数字全部留给 §4。

### 4 Experiments（3 p）
#### 4.1 Dataset & metrics（0.3 p）
TJ4DRadSet：train 5706 / val 2040（9081 GT）；KITTI 风格 AP40；strict=0.5（Car/Truck）、loose=0.25（Ped/Cyc）；`Overall_3D_moderate=(Car_s+Truck_s+Ped_l+Cyc_l)/4`。
**必须加一段"指标可比性"**：R4Det 的 mAP3D（70 m，0.5/0.25）与本口径是否逐值等价尚未验证 → 标注 `[verify]`，并写明"跨论文数字仅作参考点"。

#### 4.2 Implementation（0.2 p）
18e、DDP3、bs2×GA2、AdamW 2e-4、seq_len 3、BPTT0、KL ramp ep0→8；KL 用 numba 评估（29.1×）。**明确写出与 R4Det 论文协议的差异**（他们 15+15e 两阶段、global batch 32、4e-4）；否则 44.26 vs 47.29 会被读成"退步"。

#### 4.3 主表：受控栈阶梯（Table 1，0.4 p）
| # | 配置 | 区间均值 ep12-16 | 峰值@ep | 证据 |
|---|---|---|---|---|
| 0 | N4 24e，`temporal_fusion=None`（**另一栈**，seed0 配对） | 34.6496 | 35.5903@ep20 | A（日志在盘） |
| 1 | matched 24e + **Motion-Aligned RSSM**（3 seed） | 37.8594±0.8128 | 42.1409@ep9 (s0) | A |
| 2 | matched 24e + **deformable GRU**（3 seed，唯一变量=时序模块） | 37.9892 | 41.5683@ep7 (s2) | A |
| 3 | official_parity 18e（配方栈） | 44.2573 | 45.0920@ep13 | A |
| 4 | + writeback concat | 44.7836 | 46.3681@ep13 | B（单 seed） |
| 5 | + Q-only（部署期） | +0.4535（两 seed）/+0.6630（三 producer） | — | A |
| 6 | 单卡 LACA+SGCB（**保护门红灯**） | 46.3990 | 47.5247@ep9 | A（但 Car strict −3.16） |
| 7 | 三卡 LACA+SGCB | 43.5399 | 44.1197@ep11 | A（−0.72，不复现） |

**表格纪律**：行 0 与行 1/2 不同栈（N4 修复前 vs matched N3），**禁止跨行相减**；阶梯只在同一栈内成立。行 1/2 的 Δ 是 −0.1298，行 0→1 的 Δ 只在"若 G1b 把无时序臂搬到 matched 栈"之后才可写成同一阶梯。

> 建议把第 1–2 行单独做成 Table 3（多 seed 主对照），Table 1 只放阶梯中的"采纳路径"（3→4→5），避免把负结果塞进主表造成叙事混乱。

#### 4.4 文献对照（Table 2，0.3 p）
PointPillars/RCFusion/SGDet3D/CVFusion/R4Det 的 TJ4D val mAP3D，加脚注三条：(i) 协议不同；(ii) 我方 44.26 是 18e 单阶段；(iii) 论文不主张 SOTA。
**若 G5 未做，此表只能放附录。**

#### 4.5 核心对照（Table 3 + Figure 3，0.6 p）
**4.5a 循环 vs 无时序**：§20 同协议单变量（只改 `temporal_fusion=None`，N4 24e，3 卡 GA2，seed0 配对）：窗口 34.6496 vs 38.3902（+3.7404），峰值 35.5903@ep20 vs 39.8802@ep16（+4.2897）。该效应超出实测 seed 噪声带 ±2.2，可直接作为"循环有效"的 A 级证据；但只在 N4 栈内成立（G1b 把它搬进 matched/official 栈后即可并入同一阶梯）。
**4.5b RSSM vs GRU**：逐 seed 窗口均值、峰值@ep、配对差（+1.85 / −0.20 / −2.04）、pooled Δ、sample std、t95 CI。配图：6 条逐 epoch 曲线 + seed 包络。
文字纪律：只写"CI 覆盖 0，本设计对 <0.5 的效应对功效不足"，不写"等效"。**"显著强于无时序"与"与 GRU 不可分辨"必须分成两句、两个表**，合在一起写会被读成"循环有用所以随机也有用"。

#### 4.6 机制诊断（Table 5 + Figure 4，0.8 p，**全文最有价值的一节**）
四组证据，每组"指标 → 读数 → 解释"：
1. **随机通道被钳死**：逐元素 free-bits=1.0 → clamp 比例 [99.8%]（`stat_clamped_ratio`）；KL0 三 seed −1.05；KL 平衡化 −1.6581。解释：KL 项几乎常量化，posterior 几乎没有被 KL 塑形。
2. **预测语义不成立**：prior 三视界探针 PRIOR_BELOW_PERSISTENCE（prior 连 persistence 都打不过）；PPR/bal-PPR/post-δ/inline/bufpred 全负。
3. **时间预算只有一格**：BPTT1 −0.3191、N4 −1.0604、N2 −1.6328；BPTT0 下 next-frame predictor 梯度恒零（代码级证明）。
4. **信息存在，但兑现失败（本节核心）**：
   - 存在性（§200，候选级只读探针，同 epoch ckpt）：P0(pre-temporal local BEV + candidate geometry) → P1(+RSSM `h/z`) mean decoded IoU **+0.0300**；P1 vs 空间 roll 对照 **+0.0433**（排除"任意高维状态"）；GRU 侧 P2 相对其 P0 仅 +0.0145，RSSM 的 incremental uplift **+0.0155**（约 2×）。
   - 兑现性（§185，三 producer，冻结 Q 只训 35,840 参数）：`real−zero` **+0.0918**（< pre-reg +0.10），Overall 2D **−0.4988**、BEV **−0.2529** 保护门 FAIL；§200 中 Truck 为 **−0.0058** → 无可用阈值。
   - 解释：RSSM 的状态里确有可被几何任务读出的信息，但它的通道/空间对应关系不足以支撑一个全局 additive 读出；**信息量与可部署性是两件事**，这正是本论文与"世界模型无用"式结论的区别。
5. **读出瓶颈**：同 ckpt 同口径下 SGCB on/off +3.0724（Car strict +13.50，单卡）、writeback concat +0.5263、Q-only +0.6630，而状态侧改造全部 ≤0 → 假说：**判决层的适配比状态的丰富度更决定 AP**。
   - 反证必须写：SGCB 三卡 −0.72、warm-start +0.08、dfpt −2.69 → 该读出是"部署期补偿器"而非可训练增益。

Figure 4 建议做成**效应量—噪声带图**：横轴为各消融的 Δ，纵轴为证据等级，阴影为 seed 噪声带 ±2.2（Car ±4.6）。一眼看出"哪些效应真的越过了噪声"。

#### 4.7 负结果档案（Table 6，0.3 p）
一行一个臂：唯一变量、指标、判决、证据等级、源码锚点。含 GP-MSF（+1.95 落噪声带）、CBM（−0.21）、SWA（−0.42/−0.97）、Doppler action（+1.28 过门→24e −1.39）、Doppler mask、Truck 双锚点、CycCls。
**这一节不是凑数**：审稿人通常只看到正结果，负结果档案是 C2/C4 的证据。

#### 4.8 定性（0.2 p）
- 学习到的 offset 场与 mask 可视化（证明对齐有效）；
- 失败案例：远处 Cyc 无点云回波、重叠实例；
- （可选）BEV 状态 h/z 的 PCA 可视化，说明 z 的方差集中在少数通道——若做，必须附钳死率，否则会被质疑"看图为证"。

### 5 Discussion & Limitations（0.4 p）
- 单数据集（TJ4D）；单卡/三卡协议敏感性（SGCB 是活证据）；
- 窗口分辨率 ±2.2，3 seed 对小效应的功效不足；
- BPTT0 的跨帧 credit 截断是设计选择也是限制；
- 未做 FPS/部署对比（N2 需补）；
- 明确"我们报告的是机制与可部署读出，不是新 SOTA"。

### 6 Conclusion（0.2 p）

### Appendix / Supplement
A. 逐 epoch 全曲线（全部臂）；B. 逐类别、逐 81 项 AP（Q-only 必须给 35 正/46 负全表）；C. 配置差异表（matched vs official_parity 17 维）；D. 死梯度与不变量测试清单；E. 证据台账（claim → 数字 → 文件:行）；F. 复现锚点（tag `paper-mainline/laca-sgcb-20261119`、`writeback-eid-20261119`、诊断 JSON sha256）。

---

## 3. 图表清单（先做图，后写文）

| 编号 | 内容 | 数据来源 | 状态 |
|---|---|---|---|
| Fig.1 | 总体架构三阶段 + 时序槽双路径 | 需重绘（R4Det 风格） | 待做 |
| Fig.2 | RSSM 模块图（对齐→GRU→prior/posterior→KL→写回） | `rssm_fusion.py` | 待做 |
| Fig.3 | RSSM vs GRU 6 条逐 epoch 曲线 + seed 包络 | work_dirs 日志 | 可立即做 |
| Fig.4 | 效应量 vs 噪声带（核心图） | 全表 Δ + §111 噪声带 | 可立即做 |
| Fig.5 | 四种读出对比小图 + 结果条 | 设计图+数字 | 待做 |
| Fig.6 | offset/mask 可视化、失败案例 | 需推理 | 待做 |
| Tab.1 | 受控阶梯（4→5→6） | §4.3 | 数字齐 |
| Tab.2 | 文献参考点（带协议脚注） | R4Det/SGDet3D 原文 | 需 G5 |
| Tab.3 | 多 seed RSSM vs GRU | §194 | 数字齐 |
| Tab.4 | 链式消融（R4Det Table 4 式） | §4.3 | 数字齐 |
| Tab.5 | 机制诊断 | §4.6 | 数字齐（部分 B） |
| Tab.6 | 负结果档案 | §4.7 | 数字齐（部分 B） |

---

## 4. 投稿前实验门（按成本排序，逐条给判据）

| 门 | 内容 | 成本 | 判据 / 用途 |
|---|---|---|---|
| **G0** | 合并 `mmdet3d/kl_hook.py` + official config 回主分支；归档 `diagnostics_20261108/`；统一撞号引用规范 | 0 GPU | 1-iter 构建通过 = 关闭 M4/M14/R8 |
| **G1** | official 栈 RSSM-off（或 GRU 替换）单变量臂，18e | 1 GPU × 18e ≈ 3 d | Δ≥+1.0 且三 seed CI 不含 0 → N2；否则 N1（该结果进 Table 3/4） |
| **G1b** | matched/official 栈 no-temporal 臂（照抄 `TJ4D-R4Det_no_temporal_N4_2x4_24e_pretrained_v2.py`，只换 `_base_`） | 1 GPU × 18e ≈ 2–3 d | 把 +3.74 搬进同一栈 → Table 1 行 0 与行 1/2 合成一条合法阶梯；不做则 4.5a 只能单独成表并标"另一栈" |
| **G7** | 类别条件/可靠性门控读出：按 §200 的 Car +0.0686 / Truck −0.0058 做 selective readout（或至少做逐类 on/off） | 1 GPU × 4e（冻结） | 若 Car 单独兑现、Truck 不动 → C3 升级为"可部署且可归因"；失败则如实写成"类间不对称是读出瓶颈的直接证据" |
| **G2** | 2×2 因子矩阵 {LACA}×{SGCB} 收口（在跑） | 0（已投） | 能分离 LACA/SGCB 份额 → 决定 §3.5 与 §4.7 归属 |
| **G3** | writeback concat 第二 seed（三卡 18e） | 3 GPU × 18e ≈ 2 d | +0.53 是否复现 → B 升 A；否则降为"单 run 观察" |
| **G4** | FPS + 参数量（R4Det 报 8.3 FPS） | <0.5 GPU d | 支撑"低成本时序槽"一句话 |
| **G5** | 用 R4Det 的 mAP3D/70m 口径重算我们最好的 ckpt | 推理 | 关闭"指标可比性 [verify]"，决定 Table 2 去留 |
| G6（可选） | VoD 迁移 | 多卡多 seed | 仅在冲 CVPR 且 G1 为强正时立项 |

**最小可投集合 = G0 + G1b + G4 + G5**（N1；G1 为负也照样投，其结果进 Table 3）。
**N1 加分项 = G1 + G3 + G7**；**转 N2 的充分条件 = G1 Δ≥+1.0 且三 seed CI 不含 0 + G2 分离出 LACA 份额 + G3 复现**。

---

## 5. 审稿风险 → 正文防守（与 missing_evidence §5 对应）

| 风险 | 审稿人会问 | 正文位置与句式 |
|---|---|---|
| R1 主指标与 RSSM 无因果 | "你的 44.26 与 RSSM 有什么关系？" | §4.3 明确阶梯：44.26 来自配方栈，并列出 17 维差异表（附录 C）；正文永不并列 44.26/37.86 |
| R2 唯一对照 UNRESOLVED | "为什么用 RSSM？" | §4.5 报区间与功效分析；§4.6 给机制解释；结论落在"何时不该用随机状态" |
| R3 保护门红灯 | "SGCB 是把 Car 的分数搬到别处" | §4.6-4 与 §4.7 如实写 Car strict −3.16、三卡 −0.72；只作"读出瓶颈"证据，不作方法主张 |
| R4 单卡不复现 | —— | 单卡 46.40 与三卡 43.54 并排出现，标注"协议敏感性" |
| R5 撞号引用 | 内部一致性 | 写作前统一：§209-探针/§209-inline、§212-Bb/§212-ws、§222-P1/§223-Probe7 |
| R6 预测线全败 vs 动机 | "随机状态买到了什么？" | §4.6-1/-2 直接回答：钳死的 KL + 低于 persistence 的 prior |
| R7 Q 仅部署级 | "这不是训练贡献" | §3.4/§4.3 限定"部署期质量重排"，给 81 项 35/46 全表 |
| R8 复现性 | "能跑你的主线吗？" | G0 + 附录 F（tag + sha256 + 快照路径） |
| R9 writeback 单 seed | "第二个 seed 呢？" | G3；未完成则写"single-seed observation" |
| R10 docstring 陷阱 | 采样/均值写错 | §3.2 按 `R4Det.py:1389-1390` 写"训练采样、推理取均值" |
| R11 单数据集 | "VoD 呢？" | §5 Limitations 明写 scope；不提泛化 |
| R12 CBM 误引 | —— | 只用 §223 的 −0.21 |
| R13 把循环增益说成随机增益 | "你证明了 RSSM 有用，不就够了？" | §4.5a/4.5b 分表分句；§4.6-4 明确"信息量级 vs 部署级"；贡献点 C1 写成三级剥离而非"RSSM 有效" |

---

## 6. 句式库（写作时直接对照，避免越界）

| ❌ 不能写 | ✅ 改成 |
|---|---|
| "RSSM 比匹配基线提升 6.4 个点" | "official-parity 配方栈相对 matched 栈 +6.40；两栈 RSSM 超参完全相同，故该差异不归因于时序模块" |
| "RSSM 与 GRU 等效" / "RSSM 优于 GRU" | "在 3 seed、Δ=−0.13、95% CI [−4.97, 4.71] 下，本设计无力分辨小于约 4.7 点的效应" |
| "我们的方法达到 SOTA" | "在 18e 单阶段协议下受控配置达到 44.26；发表数字 47.29 来自 30e 两阶段协议，二者不可直接比较" |
| "SGCB 提升 +2.14" | "SGCB 在单卡筛查协议下 +2.14，同时 Car-strict −3.16；三卡协议下 −0.72，未复现" |
| "recon 损失带来收益" | 全文不出现（无单变量消融） |
| "KL ramp 有独立收益" | 全文不出现（只有 KL0 消融） |
| "随机 latent 有益"（引 §21–24） | 若引用必须标 doc-only、单 seed、不同栈 |
| "RSSM 显著强于无时序" | "关闭时序模块后 ep12-16 下降 3.74（§20，N4 栈、seed0 配对、同协议单变量）；该效应超出实测 seed 噪声带 ±2.2"——必须带栈标签，且不得与 matched 栈数字并列 |
| "RSSM 为状态读出提供了先决条件" | 拆两句："候选级探针显示 RSSM `h/z` 相对 pre-temporal 特征 +0.0300 IoU、相对空间 roll 对照 +0.0433、相对 GRU 增量 +0.0155（信息量级，§200）"；"但以 additive 方式接入冻结 quality 读头仅兑现 +0.0918 且击穿 2D/BEV 保护门（部署级，§185）" |
| "Q-only 依赖 RSSM" | "Q-only 在 RSSM producer 三 seed 上 +0.4535、三 producer +0.6630；在 GRU 栈为 +0.2074 且 CI 跨 0（GATE_FAIL/§197）；该差异提示栈依赖，但未做差异的差异检验，不作为因果主张" |

---

## 7. 与 SGDet3D / R4Det 的写法对照（借结构，不借主张）

| 维度 | SGDet3D (RA-L'25) | R4Det (CVPR'26) | 本文 |
|---|---|---|---|
| Intro 结构 | 双支路 + 对象级注意力的两点不足 | 三难点（深度/无位姿时序/小目标）→ 三模块 | 三问题（Q1/Q2/Q3）→ 对照+诊断+读出 |
| 方法组织 | 模块逐个讲 | 3.1 总览 + 3.2/3.3/3.4 模块 | 3.1 基线 + 3.2 时序槽 + 3.3 训练预算 + 3.4 读出 |
| 主表 | TJ4D/VoD vs 8 方法 | TJ4D/VoD vs 9 方法 + 即插即用表 | 受控阶梯为主表，文献只作参考点（协议脚注） |
| 消融 | 每模块一组 | 链式表 + 每模块子表（PDF 3 组 / DGTF 5 变体 / IGDR 6 变体） | 链式表 + **多 seed 对照** + 机制诊断 + 负结果档案 |
| 可借的强项 | 双数据集；模块子消融粒度 | 链式消融 + 即插即用（BEVFusion/RCBEVDet）+ FPS | 链式消融格式、即插即用思路（Q-only 可插到任意 producer） |
| 不要借 | —— | "三模块各 +3.x" 的加法叙事 | 我们无单变量增益，不能模仿"模块加法表" |

**即插即用表**：Q-only 已在三个 producer 上验证，可直接做成 R4Det Table 3 的形式（producer × ΔOverall/BEV/2D），是本文最接近"即插即用"卖点的图表。

---

## 8. 写作顺序（建议）

1. 先做 Fig.3/Fig.4（数据齐，一天）——它们决定全文叙事是否成立。
2. 写 §4.5/§4.6（最难、最需要精确措辞）。
3. 再写 §3（方法，参照代码行号逐式核对）。
4. 写 §4.3/§4.4（表格先行）。
5. Introduction/Abstract 最后写。
6. 全文过一遍 §6 句式库 + §5 风险表。

---

## 9. 与仓库记录的联动

- 本大纲不产生新实验；G1–G6 任一完成后，按 `AGENTS.md` 记录规范写入 `docs/training_runs_full.md`（区间均值 + 全轮峰值 + 逐 epoch + 逐类 + 判决），并在本文件 §4 更新门状态。
- 论文引用的每个数字，最终都要能回指到：`docs/paper_audit/experiment_factbook.md` 的节号 + work_dir 日志或 `docs/evidence/*.json`。
