# R4Det/RSSM → 顶会论文详细方案：SGCB（State-Grounded Candidate geometry Belief，候选级状态接地几何读出）

日期：2026-11-05（Asia/Shanghai）。
状态：**纸面研究方案。未训练、未运行任何实验；撰写过程只读**（两轮只读审计覆盖 `docs/training_runs_full.md` §0–206 全量、`docs/todo.md` 全量、`docs/rssm_paper_research_reset_20261104.md`、RSSM 代码与配置；外加一轮 Sparse4D v1/v2 与近邻文献补充检索）。本文档是本轮唯一新增文件。

用户锚点（不可违背）：
1. 立足 **N3 dense BEV-RSSM 主线**继续探索（RSSM 以 dense BEV 特征形式维护时序状态，不转向 object-centric）；
2. 新模块放在 **RSSM 外部**，不进 RSSM 内部；
3. 模块必须对准当前主要问题——**RSSM 几何能力偏弱**（state 有信号、读不出）及其他已诊断问题；
4. 借鉴 **Sparse4D v1/v2** 的机制思想，完成 TJ4D 化改造（无 egomotion、无时间戳、视觉+4D 雷达多模态）；
5. 遵循用户方法论：观察量化 → 消融定位根因 → 文献找缺口 → 方案逻辑讲通 → 快速验证迭代 → 多备选路线 → 补全对比 → 辅助约束收尾。

口径澄清（先裁决一处分歧）：用户表述为"N3 bptt1 主线"，但代码与记录双重证实 matched 主线**显式 pin 的是 BPTT0**（`rssm_bptt_steps=0`，N3 bptt0 config:13-18 注明防 silent-default 漂移；§104.32 定义 BPTT0=仅当前帧带梯度、历史帧全部 no_grad），且 **BPTT1 已判负**（§151：同 seed0 配对 −0.3191，Truck +5.05 但 Cyc loose −4.10，峰 42.1409@ep9→39.4481@ep6）。本文所有方案锚定 **N3/BPTT0**；若要翻 BPTT1 的案，须先给出推翻 §151 的新证据。

---

## 0. 执行摘要

三句话版本：

> **痛点**：dense BEV-RSSM 的时序状态里**有**几何信息，但**读不出来**——唯一读出通道是全局 1×1 残差写回（无空间选择性）和 Q-only 候选排序（只修选择不修几何）；几何探针证明 state 信号存在（P1−P0 +0.030）却使净 TP 下降（net crossings −54,540）。
> **方案**：在 RSSM 之外、Anchor3DHead 之前插一个候选级概率几何读出头 **SGCB**：对每个 anchor 在 deformable 对齐后的 h/z 状态与当前 BEV 上采样候选级 keypoint 特征，输出几何残差 + 校准方差 + 雷达支撑感知的**软**融合权重；零初始化、identity 起步、RSSM 权重冻结。
> **路径**：只读离线探针确认信息存在性 → 冻结 producer 短训（复用已验证的 Q-only 协议）→ 三 seed 24e 双门；DL-0 同结构确定性对照并行作为"概率包必要性"审判；全程预注册、负结果如实归档。

## 1. 方法论映射（用户八步法 → 本文结构）

| 步骤 | 本文对应章节 | 本项目状态 |
|---|---|---|
| ① 观察异常、用数据量化确认 | §2 | **已完成**（§0–206 全部量化证据），本文汇总 |
| ② 消融逐项排查、定位真正瓶颈 | §3 | 大量已排除；剩余审判（DL-0、候选级探针）列明 |
| ③ 文献调研找空白 | §4 | 六篇近邻已核验 + 本文 Sparse4D v1/v2 细化与补充检索 |
| ④ 提出方案、逻辑讲通 | §5 | SGCB 设计，每条设计决策对应证据 |
| ⑤ 快速验证、及时止损 | §6 | 复用项目已验证的 Q-only 冻结 producer 协议 + 双门制度 |
| ⑥ 多备选路线 | §8 | Q-only 工程线 / GRU 强基线 / DL-0 否定分支 / ObjectBEV 封存 |
| ⑦ 补全对比 + 残余问题辅助约束 | §7、§9 | 消融矩阵、第二数据集、逐类辅助 loss 时机 |
| ⑧ 达到投稿标准 | §9、§10 | ≥+2.0 AP（三 seed 配对、双门全过）为投稿目标 |

## 2. 现象与量化：项目证据全景（观察层）

### 2.1 主线口径与对照数字

| 项 | 数字 | 出处 |
|---|---|---|
| matched 主线（corrected N3/no2d_igdr/BPTT0）三 seed ep12–16 | `37.8594±0.8128`（极差 1.5837） | §174 |
| 全轮峰值 | 42.1409@ep9 / 40.0658@ep9 / 39.3082@ep7（均未落盘） | §174 |
| best saved（仅可用性） | 41.3900@ep18 / 39.5026@ep8 / 38.6254@ep8 | §174 |
| RSSM−GRU（三 seed 配对） | `+1.8499/−0.1969/−2.0423`，均值 **−0.1298**，95% CI [−4.97,+4.71]，1正2负 ⇒ **UNRESOLVED** | §194/201 |
| GRU 对照的 history battery | GRU current_only −25.77 / shuffle −3.53 vs RSSM −10.24/−3.41 ⇒ 两架构都依赖历史，RSSM 无独有优势 | §195.4 |
| seed 噪声基线 | sd(Overall)≈0.81–1.30；Cyc loose 跨 seed std 3.85–4.15 | §167/168/174 |
| BPTT1（对照臂） | −0.3191（Cyc −4.10）判负 | §151/157 |
| N4 重基线 | −1.0604/−1.7204（Cyc loose −4.21/−5.27）判负 | §163 |

**结论 2.1**：主线成立且可复现，但"RSSM 优于 GRU"未被证明；一切后续论证不得以 RSSM 名称或单 seed 峰值代替配对证据。

### 2.2 机制×裁决浓缩表（判负项择要；全表见训练记录）

保留/为正：数据流修复包 +2.5345（§150）；Q-only 三 producer `+0.5933/+0.4698/+0.9258` 均值 **+0.6630**（§179）；A-4 oracle 未来后验 α=0.25 配对 +0.7605 WEAK_POSITIVE（§182）；checkpoint averaging BEV +0.41（§45）。

判负（示例）：KL0 三 seed −1.05（§22/25）；低维 latent −6.5（§50）；路线 A/B/C（§54/56/61）；MAI m=−0.59（§67）；MCI m=−0.12（§68）；候选 A/A2-R/C1 门控全败（§72–88）；GP-MSF 净增益落噪声（§104）；OCGR −1.08（§113）；box-query +0.51/+1.14 未过 +2 门（§120/122）；dense-head G 系全败（§142/147/149）；近失带 A 簇全不保留（§164/165/175/189）；C3 −0.74/−1.41（§166）；Doppler action ep18 FAIL STOP −1.39/−2.08（§178）；完整 Q integration −0.40 vs seed0（共享表示损伤）（§171）；PPR prior 低于 persistence（§172）；detached quality +0.534 < Q-only（§181）；train-time pre-RSSM geometry ep14 −2.32（§205）；ObjectBEV 12e 无对照、grad 依赖裁剪、32 样本 clear/shuffle 无差异（§206）。

**结论 2.2**：全部结构级"加模块"尝试均未在 matched 三 seed 协议下稳定为正；唯一跨 producer 稳定的检测端收益是 Q-only（+0.6630），且已被因果审计定性为**纯候选选择收益**（26,751 个 GT 的 raw max IoU 改变量为 0，§190.3）。

### 2.3 机制诊断证据表（"读出"是瓶颈的证据链）

| # | 诊断 | 数字 | 出处 |
|---|---|---|---|
| D1 | KL 几乎全程被钳制：逐元素 clamp(min=1 nat) 作用在 (B,256,216,248)≈1360 万元素上 | 三 seed clamp ratio 99.8389/99.8498/99.8324%，effective KL≈1.0007；代码结构决定（`rssm_fusion.py:327-374`） | §105/201 |
| D2 | prior 预测不敌 persistence：h=1 cal_r2 0.4917 < 0.5553；h=2 0.2529 < 0.3106 | PRIOR_BELOW_PERSISTENCE | §107/107.8、§172 |
| D3 | z_t 以公共偏置为主：zero_z 使 BEV 变化 82.5%，shuffle_z 仅 4.67% | z 因果诊断 | §49 |
| D4 | 历史确被因果使用（三 seed corrected-N3 反事实）：current_only −10.2382、shuffle −3.4067 | 历史必要性成立 | §190.5 |
| D5 | state 有几何信号：几何探针 P1−P0 mean IoU +0.030013、P1−shift +0.043305 | 信息存在 | §200 |
| D6 | 但读出破坏几何：net crossings −54,540、Truck −0.005812；P0 ridge 本身使 mean IoU 0.5194→0.3263 | 读出失败 | §200 |
| D7 | 部署读出强依赖 fused BEV：regression-only 切换后 raw coverage −17.79pp、Overall −17.62 | §198 |
| D8 | 读出存在最优幅度：α=0.5→−7.87、α=0→−39.30、α≈0.9 峰 +0.48；A-4 oracle α=0.25 +0.7605、α=1.0 −14.45 | 量级契约 | §104.38/39、§182 |
| D9 | 对交付路径做硬门控严格有害：七配置中 nogate +0.7605 严格最优，gt_next 门最差 +0.1729 | 门控警示 | §184 |
| D10 | Q-only 收益纯为选择：0/26751 GT 的 IoU 被改变；interaction +0.64/+0.97/+0.70 | 选择≠几何 | §190.3/4 |
| D11 | 写回无空间选择性：`output = output_proj(z_t) + feat` 全局 1×1 残差；无独立 writer 网络 | 代码事实 | `rssm_fusion.py:902-904` |
| D12 | dense 主线无 dyn/rep 分解、无候选级 consumer | 代码事实 | `rssm_fusion.py:481/895` |

**结论 2.3（痛点的机制级表述）**：
> RSSM 几何弱，不是状态没信息（D4/D5），而是：a) 唯一的几何读出通道是无选择性的全局残差（D11）加无监督的探针式读出（D6 失败）；b) 概率分支自己的训练目标（KL/重建）与检测几何读出从未对齐（D1/D2）；c) 现有唯一有效 consumer（Q-only）被刻意限制在排序路径、不碰几何（D10）。**缺口 = 一个训练过的、候选级的、带校准的几何 consumer。**

### 2.4 与"小目标召回"案例的同构性

用户方法论的原案例：现象（小目标八成漏检）→ 消融定位（浅层特征分辨力弱）→ 缺口（同行只做空间增强、少通道自适应）→ 轻量模块补缺口 → 多尺度结构修复第一版感受野缺陷。本项目的同构链条：现象（RSSM 不敌 GRU 但历史确被使用）→ 消融定位（读出通道缺失/未对齐）→ 缺口（概率时序状态无检测接地的几何读出）→ SGCB → 量级与门控教训即"第一版复盘"对应物（D8/D9 已预先给出第一版会踩的坑）。

## 3. 根因定位：剩余审判（消融层）

以下三项是方案推进前/并行必须完成的根因确认，全部已有预注册或在册入口，**不属于新增方向**：

1. **DL-0 同结构确定性对照**（reset doc §6，DRAFT/NOT LAUNCHED）：`DeterministicMotionAlignedLatentFusion` 已存在（`rssm_fusion.py:920-1042`），移除 prior/std/采样/KL、恒用 posterior_mu。代码审计确认：detector 的 kwargs 分发按属性 gate，无 TypeError 风险；**BPTT0 下安全**（BPTT1+混合有效性 batch 才会触发 per-sample history loss RuntimeError，`R4Det.py:1418-1429`）。判定门：RSSM−deterministic ≥+0.30 且 2/3 seed 正 → 概率包值得拆解；deterministic−RSSM ≥+0.30 → 停止概率包调参、保留 GRU 强基线转确定性读出；其余 UNRESOLVED。
2. **候选级几何探针（SGCB 阶段 0，只读）**：§200 的教训是全图 ridge + GT 条件化抽取既破坏几何又不可部署（D6/D7）；§201.6 披露 P0 实际仅 30 维 descriptor。重做版本：在冻结 producer checkpoint 上，按 anchor 抽取局部 patch 特征（见 §5.2），用线性/浅层 MLP 探针预测 GT 几何残差，报告每类 R²/误差下降与分层（radar support 强/弱）。**只回答一个问题：候选级局部 patch 里是否存在可读出的几何信息。**
3. **ObjectBEV 线的有界验证**（§206.8 已列，不重复设计）：三 mode 完整 val + per-module gradient accounting；本文不依赖其结果，仅作对照路线。

## 4. 文献调研与缺口

### 4.1 项目已核验的六篇近邻（reset doc §4，原始摘要级核验）

R4Det 基座（2603.11566v2，候选级时序融合 H̃ₜ 已在基座）；CRT-Fusion（2411.03013v3，运动/占据驱动的 recurrent 时序融合）；RCBEVDet++（2409.04979，BEV+sparse/query 跨模态）；CVFusion（2507.04587，高召回 proposal+实例 refinement）；Sparse4D-Radar（2607.04098，速度一致性采样+自适应模态 gating）；SGDet3D++（2609.27671，hypothesis-conditioned evidence grounding + Doppler-verified history）。**含义**：时序融合、query 读出、可靠性门控、证据接地都不能再当创新点认领。

### 4.2 Sparse4D v1/v2 机制详解（本轮补充调研）

来源：[GitHub HorizonRobotics/Sparse4D](https://github.com/HorizonRobotics/Sparse4D)、[Sparse4D v1: arXiv 2211.10581](https://arxiv.org/abs/2211.10581)、[Sparse4D v2: arXiv 2305.14018](https://arxiv.org/abs/2305.14018)（[HTML 全文](https://arxiv.org/html/2305.14018v2)）。

| 机制 | v1 | v2 | TJ4D/本项目可用性 |
|---|---|---|---|
| 4D keypoint 跨帧采样（空间×时间关键点，多尺度/多视图加权融合） | ✅ 核心 | 被替换 | **思想可移植**：关键点采样从"图像空间+姿态驱动"改为"BEV 状态空间读出"（§5.2） |
| instance 级 recurrent 传播：anchor 由 ego pose（R,T）+ instance velocity×dt 投影到当前帧，特征原样携带、anchor 重编码 | — | ✅ 核心，O(T)→O(1) | **不可直接用**：TJ4D 无 egomotion、无时间戳（config 原注释 "TJ4D has no ego pose"）。本项目帧间几何重排已由 deformable 特征对齐承担（`rssm_fusion.py:734-752`），跨帧一致性由 RSSM 状态隐式承载 |
| depth-reweight 模块 | ✅ | **作者主动删除**，改稠密深度监督（LiDAR 仅训练） | **教训**：启发式加权模块会被端到端监督取代。SGCB 不引入硬性深度/radar 重加权，只用可学习的软权重并保留 nogate 消融臂（D9） |
| 相机参数编码、稠密深度监督防梯度坍缩 | — | ✅ | 雷达多模态下不需要；radar pillar 已提供几何先验 |
| 输入需求 | 多视图图像 | + ego motion、帧间时间间隔、上帧实例 | TJ4D 均缺前三者 ⇒ 必须走"隐式状态承载跨帧"路线 |

### 4.3 补充近邻检索（本轮）

- [Stream-PPR（IEEE，流式概率极坐标表征，camera-only）](https://ieeexplore.ieee.org/iel8/7361/4427201/11727607.pdf)：流式+概率表征最近邻，但 camera-only、极坐标、无雷达、无检测接地几何读出；与本项目已判负的 PPR 线（§172）同名不同物。
- [Doracamom（arXiv 2501.15394）](https://arxiv.org/abs/2501.15394)：camera+4D radar 联合检测/占据+时序建模，无概率状态、无候选级几何 belief。
- TRCFusion（ACM）：ConvLSTM 精炼 radar 特征——确定性循环记忆，无概率/校准维度。
- [扩散式 radar-camera 检测（2024）](https://www.computer.org/csdl/video-library/video/1WxwF7d51cc)、[AAAI 2023 radar-image association](https://ojs.aaai.org/index.php/AAAI/article/view/25270/25042)：关联/生成路线，与状态读出正交。
- 结论：**未发现同时满足"显式概率/不确定性时序状态 × 候选级几何读出 × 无 egomotion 依赖 × 4D 雷达多模态"的工作**；最接近的 CRT-Fusion、SGDet3D++、Sparse4D-Radar 各缺至少两条（§4.1）。

### 4.4 缺口陈述

> 在无 egomotion、无时间戳的视觉+4D 雷达检测中，**显式概率时序状态（RSSM）维护的 BEV 表征，能否经由一个训练过的、候选级的、校准的几何读出头，产生确定性状态与确定性门控都无法复制的检测几何收益？**

这正是 reset doc §5 主问题在本项目架构（dense BEV-RSSM）上的具体化。注意诚实边界：这是**待验证假设**，不是已证明的新颖性；DL-0 与阶段 0 探针是它的证伪前提。

## 5. 方法：SGCB 详细设计（方案层）

### 5.1 设计原则（每条对应证据）

| 原则 | 证据来源 |
|---|---|
| P1 放在 RSSM 外部、前端与 RSSM 权重冻结 | §205 教训：retrain 前端叠加几何监督 AP_GATE_FAIL（−2.32）；用户锚点 2 |
| P2 候选级（anchor/proposal 局部）而非全图 | §200 全图 ridge 失败；§190.3 Q-only 证明候选级操作可行且安全 |
| P3 零初始化残差、identity 起步 | Q-only 同模式已三 producer 复现（§179）；D8 量级契约（α 小幅最优） |
| P4 软权重、禁硬门控；nogate 臂必须保留 | §184：nogate +0.7605 严格最优 |
| P5 输出带校准方差，常方差对照臂必备 | reset doc §7.1 校准要求；防宽区间伪校准 |
| P6 不引入 egomotion/时间戳依赖 | TJ4D 数据约束 + config 注释 |
| P7 单变量推进、双门止损 | 项目 450iter/ep6 机制门 + AP 止损制度（§五阶段） |
| P8 概率收益与工程收益分开记账 | reset doc §5：Q-only 保留为工程对照，不与概率机制混为贡献 |

### 5.2 架构与数据流（含代码对接点）

```
                     (冻结) dense BEV-RSSM 主线
  bev_feats ──> MotionAlignedRSSMFusion ──> output_proj(z_t)+feat ──> bev_feats_refined ──┐
                  │  (rssm_fusion.py:853-917)      (rssm_fusion.py:902-904)  (R4Det.py:1530-1533)
                  │
                  │  publish（新增只读旁路，仿 publish_quality_context 先例 rssm_fusion.py:888-892）：
                  │    · 对齐后状态图 h_aligned, z_aligned（deformable warp 后，:853-869）
                  │    · 当前融合 BEV bev_feats（写回前）
                  ▼
  ┌─────────────────────────────────────────────────────────────────┐
  │  SGCB 头（唯一新增可训练模块，RSSM 外部）                          │
  │                                                                 │
  │  对每个 anchor a（Anchor3DHead 网格）：                            │
  │   1. keypoint 生成：anchor 中心 + BEV 足迹四角 + 顶/底中心          │
  │      （7 点；anchor 尺寸/朝向由主线解码框给出——部署无 GT）          │
  │   2. 三路特征采样（双线性）：                                      │
  │      K_a = [bev_feats(K_a), h_aligned(K_a), z_aligned(K_a)]      │
  │      + 局部 radar support 统计（支撑点数/强度/RCS 均值，只作特征）    │
  │   3. 轻量头（3×3 conv ×2 + shared MLP，<100K 参数）：              │
  │      Δa = 几何残差 (Δcx,Δcy,Δcz,Δl,Δw,Δh,Δyaw)  [末层零初始化]     │
  │      σa = 异方差方差 (softplus)                                   │
  │      wa = 融合软权重 (sigmoid；输入含 quality、σa、radar support)   │
  │   4. 融合：box_final = box_main + wa · Δa                        │
  │      （box_main 为主线 head 回归框；wa·Δa 全程有界）               │
  └─────────────────────────────────────────────────────────────────┘
                  ▼
  Anchor3DHead 训练/推理照旧（anchor3d_head.py）；Q-only 路径保留为对照（anchor3d_head.py:719-767）
```

要点：
- **部署信息路径合法**：keypoint 位置来自主线解码框（无 GT）；GT 只用于训练监督与离线诊断（reset doc §7.2 契约）。
- **不新增跨帧计算**：h/z 已由 RSSM 维护（O(1) 流式，BPTT0 状态 detach 传播），SGCB 是单帧读出，呼应 Sparse4D v2 的 O(1) 精神而不复制其机制。
- **与 Q-only 的关系**：Q-only 修排序（`iou_score_fusion`，仅 Car/Truck），SGCB 修几何；两者消融中正交组合（§7）。

### 5.3 监督与损失

1. **几何残差 L1**：正 anchor（复用 head 的 matched 正样本管线）与高 IoU 候选上，target 为主线解码框到 GT 的残差；负样本不监督（防噪声）。
2. **校准**：Gaussian NLL（异方差）+ 离线 coverage-width 检验；常方差与温度标定对照臂必备（P5）。
3. **软权重正则**：`wa` 的稀疏/有界正则（防全局偏移）；无 occupancy/深度等额外辅助监督（§205 教训：叠加监督伤共享表示；如后期需要，按方法论第⑦步"残余问题辅助 loss"再单独立项）。
4. **不 supervising RSSM**：h/z 旁路 detach 发布（同 Q-only 的 context detach，`rssm_fusion.py:888-892`）；SGCB 梯度不回流 RSSM —— 保证"主线不变量"可审计。

### 5.4 与 Sparse4D v1/v2 的机制对应（论文 Related Work 直接可用）

| Sparse4D | SGCB 对应 | 本质差异 |
|---|---|---|
| 4D keypoint 采样（v1） | 候选级 BEV keypoint 采样 | 采样域从图像特征→**概率时序状态空间**；无姿态投影 |
| ego pose+velocity 传播（v2） | deformable 对齐 + RSSM 状态隐式承载 | 显式运动先验不可得 ⇒ 隐式学习对齐（`align_h/align_z`，零初始化恒等起步） |
| depth-reweight（v1→v2 删） | radar support 软权重（可学习、nogate 对照） | 吸取 v2 教训：不做启发式硬加权 |
| O(T)→O(1) recurrent | RSSM 状态 O(1) 流式 + 单帧读出 | 不复制，只对齐复杂度主张 |

### 5.5 与已失败路线的区别（防止重蹈覆辙的对照声明）

| 失败路线 | 失败原因 | SGCB 为何不同 |
|---|---|---|
| §200 几何探针 ridge | 全图读出、GT 条件化、无训练 consumer、部署不可行 | 候选级局部 patch、部署即训练目标、有训练 consumer |
| §205 train-time pre-RSSM geometry | 重训前端+叠加监督，伤共享表示 | 前端/RSSM 冻结起步，单变量 |
| §184 前景门控交付 | 硬门控丢失交付价值 | 软权重 + nogate 臂 |
| §171 完整 Q integration | Q 梯度损伤共享表示 | SGCB 阶段 1 冻结主线；阶段 2 才联合训练并配保护门 |
| Q-only（成功但限于排序） | 无几何监督路径 | SGCB 直击几何，且以 Q-only 为显式对照（收益须 > +0.6630 口径才有独立意义） |
| ObjectBEV 线 | 对象级状态替换主线、优化不稳、历史语义未验证 | 不替换主线；dense 状态已三 seed 验证稳定 |

## 6. 验证计划（快速验证层）

统一口径：ep12–16 五轮等权均值（主）+ 全轮峰值（值@epoch）；三 seed 配对；保护门=逐类 Car/Truck strict、Ped/Cyc loose、BEV、2D 配对均值降幅 ≤0.50，任一 seed 任一保护项 >2.0 单列失稳警报（沿用 reset doc §6 阈值体系）。

| 阶段 | 内容 | 预算 | 通过门（预注册后才可执行） | 止损 |
|---|---|---|---|---|
| 0 | 候选级几何探针（只读，producer ep24 checkpoint；GPU 零占用或复用审计 guard 白名单） | 半天 | 候选级局部 patch 探针在 ≥1 类上 GT 残差预测显著优于 identity 且弱 radar 分层方向一致 | 探针失败 ⇒ 停止 SGCB，问题归因为信息缺失而非监督缺失，转 §8 备选 |
| 0b | DL-0 启动前契约 + seed0 24e（已在 todo 首条） | 1×24e | reset doc §6 硬门 | 同 reset doc |
| 1 | SGCB 冻结 producer 短训：只训 SGCB 头（扩展 `quality_head_only` 机制 `R4Det.py:533-536`），2–4e | 2–4e×1 seed | 同 checkpoint SGCB on−off 配对 ≥+0.30，且无保护项破损 | <+0.30 ⇒ 回阶段 0 复盘头容量/监督 |
| 1b | 12e 筛选（RSSM/前端仍冻结，允许 head 与 SGCB 联训） | 12e×1 seed | ep12 Overall 配对 ≥+0.45（Q-only screen 同量级）且机制门（弱 radar 分层净 TP 改善+校准 coverage 通过） | FAIL ⇒ 单变量归因（头/监督/权重）后至多重跑一次 |
| 2 | 三 seed 24e 完整对照（唯一变量=SGCB on/off） | 3×24e | AP 门 ≥+1.0（继续投入）；**投稿目标 ≥+2.0** 且胜过 matched GRU 与旧 RSSM；机制门同过 | 门失败 ⇒ 归档负结果+机制归因，转 §8 |
| 3 | 消融矩阵 + VoD 第二数据集 + scene-disjoint 确认集冻结复验 | 见 §7 | 全矩阵方向一致；VoD 方向一致（不要求同幅度） | VoD 反向 ⇒ 如实报告泛化边界 |

## 7. 消融矩阵

| 臂 | 回答的问题 |
|---|---|
| SGCB full | 主结果 |
| − state 输入（仅当前 BEV keypoint） | 收益来自时序状态还是当前特征（RSSM 必要性（读出层）） |
| − h_aligned（仅 z） / − z_aligned（仅 h） | h/z 分工 |
| 确定性 z（posterior_mu 替代采样） | 概率性 vs 容量（与 DL-0 结论交叉） |
| 常方差 σ | 校准是否承载增益 |
| shuffle h/z（同 run 内样本置换） | 状态内容 vs 通道存在性 |
| − 软权重 wa（恒 1） | 融合加权的贡献（对照 D9 警示） |
| nogate 臂（wa≡1 且无 radar 特征） | 硬性对照 |
| SGCB+Q-only 正交组合 | 排序收益与几何收益可加性 |
| 逐类 × radar support 分层 × 近失带 | 收益集中在哪（预期：弱 radar support 的 Car/Truck 几何） |

## 8. 备选路线与风险（多退路）

| 路线 | 触发条件 | 内容 |
|---|---|---|
| Q-only 工程线（已 GO） | SGCB 全线失败 | +0.6630 已三 producer 复现；以"部署期重排"小贡献 + 现象/诊断大分析仍可成文（reset doc §8.1 路径） |
| GRU 强基线 + 确定性读出 | DL-0 判 deterministic−RSSM ≥+0.30 | 概率叙事放弃；"历史状态读出"叙事（诚实边界，不冒充概率创新） |
| ObjectBEV 线 | 封存 | 完成有界验证（§3.3）后归档，不在其上叠模块 |
| 时序信用分配阶梯 | 若判定 BPTT0 截断是几何信息瓶颈 | todo 在册条目（BPTT3→流式 TBPTT→4 帧全监督，§104.32 依据）；仅在 SGCB 阶段 1 显示"信息在但梯度到不了"时启用 |

风险表：探针信息缺失（概率 30%）→ 止损于阶段 0；Cyc 高方差破保护门 → 预注册保护门+失稳警报；弱观测分层样本不足 → 阶段 0 先量化分层规模；确认集过拟合 → scene-disjoint 整段划分、历史帧不跨分区；GPU 预算 → 双门止损+只训头的阶段 1 极廉价。

## 9. 论文形态

**三贡献**（条件语气，实验成立前不写死）：
1. **现象与诊断**：稀疏 radar-camera 检测中，时序概率状态的检测收益断点——历史确被使用（−10.24）但几何读出失败（−54,540 crossings）、选择收益与几何收益分离（0/26751）；附完整失败链（§2.2）作为设计依据。
2. **方法**：SGCB——RSSM 外部的候选级状态接地几何 belief 读出；与 evidence grounding（SGDet3D++）、motion-gated fusion（CRT-Fusion）、速度一致性采样（Sparse4D-Radar）正面区分：无 egomotion 依赖、概率状态承载、校准几何输出。
3. **机制与泛化**：概率/状态必要性消融（DL-0 交叉、确定性 z 臂、shuffle 臂）+ 校准分析 + VoD 复现。

**主表**（同协议同预算，异协议另表标注不可比）：官方 R4Det（2603.11566v2 复现）/ matched RSSM（N3/BPTT0 三 seed）/ DL-0 deterministic / +SGCB。
**图**：raw→topK→NMS 候选链；弱/正常观测几何误差与净 TP；校准 coverage-width；量级契约曲线（α 扫描，§104.38/§182 资产）；性能-延时/显存；≥1 个失败场景归因。
**数据集**：TJ4DRadSet 主 + VoD 二（与基座一致；不为凑第三个数据集牺牲机制与公平性，reset doc §8）。

## 10. 执行顺序与停止条件

1. 阶段 0 探针 ∥ DL-0 契约核验（两者零冲突：探针只读、DL-0 用空闲 GPU）；
2. DL-0 seed0 → 三 seed（reset doc §6 全程）；
3. SGCB 阶段 1 → 1b → 2（每门预注册后才跑下一阶段）；
4. 机制+AP 双过 → 消融矩阵 + VoD + 确认集；
5. 冻结方法 → 独立确认 → 审查所有结论与证据对应 → 写作。

**明确不做**（继承 reset doc §9 并扩展）：不在 RSSM 内部加模块；不重训前端叠加几何监督；不扫 KL/free-bits/latent 宽度；不把 Q-only 收益记成几何；不用含糊 BEST；不在确认集上反复选结构；不为窗口好看改 ep12–16。

---

## 附录 A：关键证据速查（撰写本文所引，全部出自训练记录原文）

主线三 seed 37.8594±0.8128（§174）；RSSM−GRU −0.1298 UNRESOLVED（§194/201）；Q-only +0.6630（§179）与 0/26751（§190.3）；KL clamp 99.84/99.85/99.83%（§105/201）；PRIOR_BELOW_PERSISTENCE 0.4917<0.5553（§107）；history 反事实 current_only −10.2382（§190.5）；几何探针 +0.030013 / −54,540（§200）；regression-only −17.6151（§198）；量级契约 α=0.25 +0.7605、α=1.0 −14.4487（§182）；nogate +0.7605 最优（§184）；BPTT1 −0.3191（§151）；N4 −1.0604/−1.7204（§163）；修复包 +2.5345（§150）；§205 pre-RSSM retrain −2.3229；ObjectBEV 12e 峰 33.7649@ep11、grad 尖峰 31,056,808.8、32 样本四操作无差异（§206/206.9）。

## 附录 B：口径备注

- Q-only 多口径并存（ep18 +0.4549 / 4e +0.4275 / ep24 +0.6630），引用须分别标注（§154/156/179）。
- seed 噪声：Overall sd 0.81–1.30，Cyc loose 3.85–4.15；<1σ 的窗口差一律不作机制结论（§167/168）。
- §201.6：几何探针 P0 实际仅 30 维 descriptor（协议偏离已披露），本文阶段 0 为其候选级重做而非重复。
- 本文所有"未来实验"均为计划，不是结果；启动前须按项目规范补预注册文档并过训练启动硬性两条（anomaly off + numba-jit eval）。

## 附录 C：本轮文献来源

- [HorizonRobotics/Sparse4D（GitHub）](https://github.com/HorizonRobotics/Sparse4D)
- [Sparse4D v1：Multi-view 3D Object Detection with Sparse 4D Sampling（arXiv 2211.10581）](https://arxiv.org/abs/2211.10581)
- [Sparse4D v2：Recurrent Temporal Fusion with Sparse Model（arXiv 2305.14018）](https://arxiv.org/abs/2305.14018)（[HTML](https://arxiv.org/html/2305.14018v2)）
- [CRT-Fusion（arXiv 2411.03013）](https://arxiv.org/html/2411.03013v2)、SGDet3D++（arXiv 2609.27671）、[Doracamom（arXiv 2501.15394）](https://arxiv.org/abs/2501.15394)
- [Stream-PPR（IEEE）](https://ieeexplore.ieee.org/iel8/7361/4427201/11727607.pdf)、[扩散式 radar-camera（IEEE CSDL）](https://www.computer.org/csdl/video-library/video/1WxwF7d51cc)、[AAAI 2023 radar-image association](https://ojs.aaai.org/index.php/AAAI/article/view/25270/25042)
- 项目内已核验近邻（摘要级）：R4Det 2603.11566v2、CRT-Fusion 2411.03013v3、RCBEVDet++ 2409.04979、CVFusion 2507.04587、Sparse4D-Radar 2607.04098、SGDet3D++ 2609.27671（`docs/rssm_paper_research_reset_20261104.md` §4）
