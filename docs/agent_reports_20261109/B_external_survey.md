# B 外部调研报告：时序组件如何在 3D 检测 AP 上真正兑现（2023-2026）

日期：2026-11-09。执行者：外部调研代理（只读任务，唯一输出本文件）。
证据形态：34 篇 arXiv 全文（HTML 版逐节阅读 + 消融表逐行抽取）+ 15 个 GitHub 仓库存在性/活跃度核查 + 4 个核心仓库核心模块代码级阅读。
口径说明：所有数字均直接抄自论文消融表原文或代码文件，可按给出的 arXiv id / 仓库路径复核。证据不足处明确标注。

---

## 0. 阅读清单与可核验指针总表

### 实例/query 传播路线（全文精读）
| 论文 | arXiv | 代码 | 状态 |
|---|---|---|---|
| StreamPETR (ICCV23) | 2303.11926 | exiawsh/StreamPETR（849★，pushed 2024-06） | 全文+消融表+核心代码 |
| Sparse4D v2 | 2305.14018 | linxuewu/Sparse4D（529★，v1&v2） | 全文+消融表+核心代码 |
| Sparse4D v3 | 2311.11722 | 官方未公开（仅论文） | 全文+消融表 |
| DORT (CoRL23) | 2303.16628 | InternRobotics/DORT（69★） | 全文+消融 |
| MOTR (ECCV22) | 2105.03247 | megvii-research/MOTR（813★） | 设计+消融 |
| MUTR3D (CVPRW22) | 2205.00613 | 无官方 | 设计 |
| MOTRv2 (CVPR23) | 2211.09791 | megvii-research/MOTR | 设计+结论 |

### radar-camera 时序（全文精读）
| 论文 | arXiv | 代码 | 状态 |
|---|---|---|---|
| CRT-Fusion (NeurIPS24) | 2411.03013 | mjseong0414/CRT-Fusion（31★） | 全文+消融表+核心代码（fuse_history） |
| RCBEVDet / ++ (CVPR24→TIP) | 2403.16440 / 2409.04979 | VDIGPKU/RCBEVDet（274★，仅 zip 无 git 源码） | 全文+消融表 |
| Horizon3D (ECCV26) | 2606.31096 | geonhobang/Horizon3D（26★，**仅 README，代码未放出**） | 全文+消融表 |
| Sparse4D-Radar | 2607.04098 | 未公开 | 全文+消融表 |
| SGDet3D++ | 2609.27671 | "Code will be released"，尚未见 | 全文+消融表 |
| 4DR360 | 2607.09629 | 未公开 | 全文+消融表 |
| R4Det 基座 (CVPR26) | 2603.11566 | 未公开 | 全文+消融表 |
| Doracamom (TCSVT) | 2501.15394 | 有仓库（未深读） | 方法+主结果（SKIP 深读） |
| K-Radar (NeurIPS22 D&B) | 2206.08171 | kaist-avelab/K-Radar（620★，active 2026-06） | 基准背景 |
| Horizon3D 前作 RadarDistill (CVPR24) | — | geonhobang/RadarDistill（32★） | 存在性核查 |

### WM-for-perception（全文精读）
| 论文 | arXiv | 代码 | 状态 |
|---|---|---|---|
| ViDAR (CVPR24) | 2312.17655 | OpenDriveLab/ViDAR（354★） | 全文+消融+latent_rendering.py |
| UniWorld | 2308.07234 | 未公开 | 全文+主表 |
| UniPAD (CVPR24) | 2310.08370 | Nightmare-n/UniPAD（205★） | 全文+主表 |
| DriveWorld (CVPR24) | 2405.04390 | 未公开 | 全文+组件消融表 |
| UnO (ECCV24) | 2406.08691 | 未公开 | 全文（确认无检测 AP） |
| MIM4D | 2403.08760 | hustvl/MIM4D（79★） | 全文+时序消融 |
| OnlineBEV (T-ITS25) | 2507.08644 | 未公开 | 全文+消融（重要反例） |
| LAW-for-E2E (ICLR25) | 2406.08481 | 未公开 | 方法+定位（规划向） |

### Dreamer / object-centric WM（结论级）
| 论文 | arXiv | 结论 |
|---|---|---|
| Dreamer 4 | 2509.24527 | 纯 RL/想象训练（Minecraft），无任何检测/感知下游实验 |
| SAVi / SAVi++ | 2111.12594 / 2212.05049 | object-centric 槽位，无检测 AP |
| Soft Geometric Inductive Bias (NeurIPS26) | 2512.15493 | Clifford 多向量 object-centric 动力学，2D/3D 物理+驾驶轨迹，无检测 AP |
| Better Slots, Better Worlds (RLC26 WS) | 2608.12078 | 槽位表征质量，workshop 级 |
| Planning Limits of Latent WM | 2609.39235 | latent WM 规划能力上限（方法论相关） |
| DreamerV3 (2301.04104) 及变体 | — | 检索到的全部为 RL/探索变体，无感知检测应用 |

### 精修头族（全文+消融）
| 论文 | arXiv | 关键数字 |
|---|---|---|
| Deformable DETR | 2010.04159 | 迭代 box 精修 43.8→45.4 AP（+1.6）；梯度阻断技巧 |
| DINO | 2203.03605 | DN query ≤100 时显著增益后饱和 |

### 检索未命中（如实记录）
- **"QuebeRT"**：arXiv 全库与 GitHub 均无此名论文；任务书疑为记忆偏差（近义工作已由 DQTrack/MUTR3D/PF-Track 族覆盖，但 PF-Track/DQTrack 标题检索也未命中，未深读）。
- **"PLT"（WM 预训练向）**：无法定位对应论文；以 UniWorld/UniPAD/DriveWorld/MIM4D/ViDAR/UnO 覆盖该方向。
- SKIP 且不恋战：TrackFormer（2010 前后老文，MOTR 已覆盖其结论）、Far3D、OccWorld 细节（2311.16038，占据预测向、无检测 AP 增益主张）。

---

## 1. 核心规律：为什么实例/query 级状态携带成了主流，而密集潜状态预测几乎无人做成正贡献

### 1.1 事实层：正贡献全部来自"实例级状态 + 显式运动对齐 + 每帧梯度"，密集路线的三次正例各有严格的成立条件

**实例路线的量级证据（全部有消融表支撑）：**
- StreamPETR：单帧 31.7 mAP → 1 帧记忆 39.4（**+7.7**）→ 2 帧饱和 40.1（Table 7, 2303.11926v2）。
- Sparse4D v2：非时序 → 时序 **+9.8 mAP / +12.5 NDS**（Table 3 Exp.1 vs Exp.5, 2305.14018v2）。
- SOLOFusion：长时序 cost volume 1→16 帧 **+6.1 mAP / +7.9 mATE**（Table 4, 2210.02443v1）——注意它是 dense 路线，但载体是**多帧观测重建的 cost volume**，不是被预测的潜状态。

**密集路线的成立条件（反例细节）：**
1. **BEVDet4D（2203.17054）**：dense BEV 前后帧**直接拼接、无对齐**：mAP 31.2→29.6、NDS -1.6、mAVE 0.909→1.544（Table 3 A 行）——**纯持久化拼接是负增益**。转折点是两件事：对齐（T→R&T）+ 把回归目标从 Speed 改为 **Offset**（A 行 0.376 → C 行 0.440 → G 行 0.481 NDS，Table 3）。
2. **R4Det 基座 DGTF（2603.11566）**：dense ConvGRU 有效（+3.45 mAP，Table 6 V3 行），但增益最大的一步是 **DCNv2 运动对齐**叠加 GRU 门控；且它的 H 是**当前帧观测特征的门控聚合**，从不充当"预测 h→下一帧观测"的预测载体。
3. **OnlineBEV（2507.08644）**：单份 recurrent BEV 隐状态击败 16 帧 SOLOFusion（test +1.8 mAP/+2.0 NDS），成立条件同样是在线学习 dense 运动流对齐（MBFNet），且鲁棒性收益（motion blur 下 -4.8 vs SOLOFusion -10.5 mAP）大于干净 AP 收益。
4. **CRT-Fusion（2411.03013）的 MFE+MGTF**：dense 逐像素速度+占据监督、运动 warp 融合——**在 camera-only BEVDepth 上是负增益（NDS 47.4→46.9）**，叠加 radar 分支后才 +1.1 NDS/mAP（Table 5）。逐像素运动预测在没有 Doppler 监督时学不好。
5. **4DR360（2607.09629）**：naive 2 帧 BEV-TF 比单帧**低 0.47 mAP**；同样的历史，换成"状态索引检索 + Doppler 修正 warp"后 +1.17 mAP（Table 7/8）。
6. **DriveWorld（2405.04390）**：与本项目最直接互证——**用 RSSM 做潜动态预训练使 3D 检测显著变差**（组件表 T3：无预训练 41.6 mAP → RSSM 38.1），论文归因"RSSM 的 1D latent 无法保持上下文"。换成空间状态空间记忆 MSSM+静态场景传播+动态记忆库后修复到 42.9→43.6。

### 1.2 机制层：为什么实例级赢（论文+代码双证据）

1. **状态的结构化分解使对齐变成解析操作而非生成任务。** Sparse4D 把实例分解为 anchor（结构化、有物理意义的 box+速度）/ instance feature（隐式语义）/ anchor embedding（anchor 的编码）。跨帧传播只需对 anchor 做刚体投影（`anchor_handler.anchor_projection(T_temp2cur, timestamps)`，projects/mmdet3d_plugin/models/instance_bank.py:97），instance feature 原样携带、embedding 重编码。对齐误差被限制在结构化通道里，隐式语义不承担几何对齐责任。
2. **运动歧义被限制在前景子集上求解。** StreamPETR 记忆队列只存 top-K=256 前景 query（按分类分数），CRT-Fusion 只存占据分>阈值的 BEV cell（crtfusion.py `fuse_history`：`occ_mask = occ_pred > self.occ_mask_th`），Horizon3D 只存占据 cell 的稀疏特征 + FPS 采样的 Gaussians，4DR360 用占据 logit 做状态索引检索。密集路线要求全图每格都对运动建模——这正是 CRT-Fusion 在 camera-only 上负增益、Horizon3D 定性归因"密集卷积把时序失配扩散到全图"的原因。
3. **每帧梯度截断是标准做法，跨帧 BPTT 在成功检测器里不存在。** 三处代码证据：
   - StreamPETR `post_update_memory`：`rec_memory = topk_gather(rec_memory, topk_indexes).detach()`（streampetr_head.py:363，reference point 与 velocity 同样 detach）；
   - Sparse4D `InstanceBank.cache`：`instance_feature/anchor/confidence 全部 .detach()`（instance_bank.py:182-184）；
   - CRT-Fusion `fuse_history`：`self.his_occ_feat = self.his_occ_feat.detach()`、motion 同样 detach。
   含义：时序信息靠**前向传播的状态携带**兑现，不靠把梯度反传穿过时间修正表示。这与本项目三次实验"死梯度"的处境一致——文献的答案是干脆不给梯度，另立监督。
4. **"预测未来"在检测文献里只以两种形式兑现 AP：作为预训练 pretext，或作为实例级运动回归。** 前者（ViDAR/UniWorld/UniPAD/DriveWorld/MIM4D）的特征是：预测目标来自真实未来观测（点云/BEV/占据），模型不在推理期自消费预测结果，且必须配一个显式 readout 适配器（ViDAR 的 Latent Rendering：无它则预训练后 NDS 44.11→40.20 反而变差，有它 47.58，Table 11）；后者（DORT/Sparse4D/StreamPETR 的 velocity 回归）是 anchor 级短步长预测，直接进 box 更新。**"从 h_t 预测 e_{t+1} 残差再喂给检测器"这一形态在 2023-2026 检测文献中没有正例。**
5. **反例的边界要诚实。** OnlineBEV/R4Det-DGTF 证明"dense 循环隐状态"本身可以工作，条件是（a）状态=观测特征的门控聚合（不是先验预测）、（b）有显式/学习式运动对齐、（c）状态被检测头直接消费。我们项目失败的不是"recurrent dense"本身，而是"predictor 分支 + z 与观测同形状 + KL 先验"这个特定组合——文献里根本没人这么连。

---

## 2. 设计模式库（从代码蒸馏，逐条注明出处）

### P1 状态分解：结构化 anchor 与隐式 feature 解耦
- 出处：linxuewu/Sparse4D `projects/mmdet3d_plugin/models/instance_bank.py`（`InstanceBank`：anchor 是 `nn.Parameter`（k-means 初始化的可学习先验），`cached_feature`/`cached_anchor` 分开缓存）。
- 要点：跨帧时**只对 anchor 做几何投影**（ego pose 刚体变换），feature 不动、embedding 用小网络重编码。隐式特征永远不直接承担几何对齐。
- 对偶证据：StreamPETR 记忆五元组 `(embedding, reference_point, timestamp, egopose, velocity)`（streampetr_head.py:313-317），reference point 显式存、显式变换。

### P2 记忆写入三件套：top-K 筛选 + detach + FIFO
- StreamPETR：`torch.topk(rec_score, self.topk_proposals)` → `.detach()` → `torch.cat([rec_memory, ...])` FIFO（streampetr_head.py:361-371）。
- Sparse4D：`cache()` 中 topk + detach + `confidence_decay`（instance_bank.py:182-190：`confidence[:, :num_temp_instances] = maximum(self.confidence * decay, confidence)`——**老实例的置信度按帧衰减，构成软死亡机制**）。
- CRT-Fusion：占据阈值筛 cell + detach + sweep_time 时间戳（crtfusion.py fuse_history 尾部）。
- Horizon3D：历史 Gaussian 用 **FPS（最远点采样）而非 top-K opacity**——Table 7 消融 FPS 21.3 vs top-K 21.1 vs random 20.7 mAP（top-K 偏向高响应聚集区，FPS 空间覆盖均匀）。

### P3 新生/死亡管理
- 专用单帧层：Sparse4D v2 decoder = 1 个 Single-Frame Layer（负责新生物体选择）+ 5 个 Multi-Frame Layer；去掉 SFL **-3.5 mAP**（论文 Table 3 Exp.2/3）。
- 混合 query：StreamPETR 每帧 644 个随机初始化 + 256 个传播 query 拼接；"传播 query 直接拼入当前帧"本身 +0.7 mAP（Table 8 Propagated 列）。
- 轨迹感知标签分配：MOTR 的 tracklet-aware label assignment，把"已跟踪"与"新生"分开监督（2105.03247）。
- 供体检测器：MOTRv2 直接用预训练检测器的 proposal 初始化 track query——牺牲端到端纯度换性能，说明**传播初始化不如高质量检测先验**。

### P4 运动对齐谱系（从差到好）
1. 静态假设 warp：最差。DORT：GT 运动 +4.3 mAP、估计运动 +2.9 mAP vs 静态假设（Table 7, 2303.16628）。
2. 显式速度 warp（camera-only）：不可靠。StreamPETR 显式 MC 仅 +0.2 mAP，论文归因"早期训练误差传播"（Table 6）。
3. 隐式运动条件化（MLN）：StreamPETR 把 (egopose, Δt, v) 经 NeRF 式位置编码进 conditional LN 的 affine 参数，ego pose 隐式编码 **+2.0 mAP**，再加 Δt/v **+0.4**（Table 6）。
4. Doppler/雷达监督下的显式 warp：在 radar-camera 里重新变得有效——CRT-Fusion 稀疏 cell 速度 warp、Horizon3D 双路速度补偿（BEV 路 +1.4 mAP，Gaussian 路 +0.7 mAP/+1.2 NDS，Table 7）、4DR360 Doppler 修正（+0.51 mAP，mAVE 0.982→0.944）、Sparse4D-Radar VCS（速度一致性采样，ODS +0.51）。
5. 解耦"对齐"与"更新"：R4Det DGTF = DCNv2 对齐分支 + ConvGRU 更新分支，显式论证单门控同时处理两件事是低效的（2603.11566 §3.3）。

### P5 门控与证据准入（谁有资格改状态）
- RCBEVDet++：query 级 radar BEV 采样（+2.4 NDS/+4.2 mAP）远大于 dense CAMF 对齐（+1.2 NDS）；sparse query 特征只需线性融合层，dense BEV 才需要 channel+spatial 融合（Table IX）。
- Sparse4D-Radar AMG：单独用 mAP **-0.31**，与 VCS 合用 +1.10 ODS/+0.56 mAP（Table IV）——**可靠性门控没有干净的几何特征做前提时是负贡献**（对我们要加任何 gating 的直接警告）。
- SGDet3D++ AGR：anchor 的 yaw 对齐 box 门 + 半径门决定一个 radar return 能否进入该假设的证据池；box 门把目标回波纯度从 29.95% 提到 58.87%，去掉 box 门 -1.89 mAP。
- CRT-Fusion motion_gating：对 (current, aligned-history) 拼接特征做学习的逐帧权重（crtfusion.py `feats_cat = feats_cat * motion_weight`）。

### P6 历史保守替换（与"概率状态机制"最相邻的确定性实现）
- SGDet3D++ DVC（Doppler-Verified Correspondence）：**仅当当前径向运动与历史槽位矛盾时才替换历史**，否则保留。同容量（600-slot）对照：46.12→48.87 mAP、mAVE 0.382→0.335；机制统计：保留 96.11% 运动一致历史、矛盾召回 75.90%。加上 AGR+GCR 后 DVC 再 +3.19 mAP（Table 5/7，2609.27671）。
- 这本质上是一个**硬阈值版的贝叶斯数据关联**：它是本项目"概率 belief 在稀疏观测下是否有确定性门控不可复制收益"这一命题的**最强确定性对照**。

### P7 精修链的梯度阻断（与 SGCB 同族）
- Deformable DETR 迭代 box 精修：+1.6 AP（43.8→45.4）；关键实现细节——**梯度只回传 Δb，在前一层 box 的 σ⁻¹ 处阻断**；采样 offset 按 box 尺寸缩放（2010.04159 §"Iterative Bounding Box Refinement"）。
- Sparse4D v3 时序实例去噪：GT 加噪生成两组（近/远噪声），每组独立二分图匹配定正负（避免 DINO 的歧义），噪声实例**同样做时序传播**以匹配 recurrent 训练；单帧 DN +0.8、时序 DN +0.4 mAP。
- Horizon3D KGGI：Gaussian 初始化在 radar+camera 估计的物体 keypoint 上，+2.6 mAP/+2.9 NDS vs 随机初始化；keypoint+random 混合再 +1.1（覆盖 keypoint 漏检区）。
- 共同模式：**精修是"有界残差 + 梯度阻断 + 结构化先验初始化"，从不对整幅图做生成式重写。**

### P8 预训练型世界模型接入检测的适配器模式
- ViDAR Latent Rendering：沿 ray 分组（16 组）做可微占用/深度读出，作为"潜预测→点云监督"的接口；没有它预训练是负迁移（-3.91 NDS），有它 +3.47 NDS（Table 11, 2312.17655）。
- DriveWorld：MSSM（空间状态空间）+ 静态场景传播 + 动态记忆库 + MLN + task prompt，五个部件缺一不可（组件表 T3 各行）。
- 共同点：**潜预测从来不是检测器内的在线组件，而是离线预训练 pretext；检测收益来自初始化（+1.1~+7.5 mAP 量级），不来自推理期状态。**

---

## 3. 消融表规律

### 3.1 量级阶梯（时序组件的 AP 典型贡献）
| 组件层级 | 典型增益 | 出处 |
|---|---|---|
| 单帧 → 任一时序 | +6~+10 mAP | StreamPETR +7.7；Sparse4Dv2 +9.8；SOLOFusion 16帧 +6.1 |
| 对齐方式（在有时序前提下） | +2~+5 mAP | DORT 运动 vs 静态 +2.9；BEVDet4D offset-target +4.8 NDS；StreamPETR MLN ego +2.0 |
| 记忆管理（筛选/采样/容量） | +0.5~+2.5 | Horizon3D FPS vs random +0.6；StreamPETR 传播 query +0.7；SGDet3D++ 同容量对照 +2.75 |
| 运动细节（Δt/velocity/Doppler） | +0.4~+1.5 | StreamPETR Δt/v +0.4；Horizon3D BEV 路速度 +1.4；4DR360 Doppler +0.51 |
| 精修/去噪辅助 | +0.4~+1.6 | Deformable DETR 精修 +1.6；Sparse4Dv3 DN 合计 +1.2、QE +0.8 |
| **时序 supervision（多帧辅助损失）** | **≈0（+0.4 NDS/-0.3 mAP）** | RCBEVDet++ Table V |

### 3.2 负增益清单（文献自己承认的失败形态）
| 形态 | 数字 | 出处 |
|---|---|---|
| dense BEV 无对齐拼接 | NDS -1.6，mAVE +0.635 | BEVDet4D Table 3 A |
| naive 2帧 BEV 时序融合 | mAP -0.47 | 4DR360 Table 7 BEV-TF |
| dense 逐像素速度 warp（无 radar） | NDS -0.5 | CRT-Fusion Table 5 |
| RSSM 潜动态预训练 | mAP -3.5 | DriveWorld Table 3 |
| 可靠性门控无干净特征前提 | mAP -0.31 | Sparse4D-Radar Table IV AMG |
| ego-only 对齐（处理不了动目标） | mAP 下降 | 4DR360 Table 8 |
| 预训练潜预测无 readout 适配器 | NDS -3.91 | ViDAR Table 11 N/A 行 |

### 3.3 消融形式学（用什么证明"时序组件贡献了几多个点"）
1. **去时序基线**：非时序同模型（Sparse4Dv2 Exp.1、StreamPETR 0帧行）。
2. **换对齐**：静态假设 / ego-only / 学习对齐 / GT 运动 oracle（DORT Table 7 是范式——GT oracle 上界 4.3 mAP 说明"运动建模的天花板"）。
3. **换载体**：perspective vs object-centric vs 双路（StreamPETR Table 8；Horizon3D BEV 路 vs Gaussian 路 vs 双路，双路互补 +1.1 mAP）。
4. **同容量记忆对照**：SGDet3D++ 固定 600 slot 比较 DVC 开关——把"机制收益"与"记忆容量收益"解耦。
5. **分层诊断**：SGDet3D++ 按投影遮挡分箱报 AP@1m（轻/中/重 +4.82/+3.29/+1.56）；Horizon3D 按距离分箱；CRT-Fusion 按天气/光照分箱。**弱观测分层评估已经是 2026 radar-camera 论文的标准动作**——与本项目"弱观测/正常观测分层"方法论一致。
6. **机制统计量**：目标回波纯度（29.95%→58.87%）、矛盾召回率（75.9%）、历史保留率（96.11%）、每个 warp 位移的校准——把 AP 增益落到可解释的中介变量上。

---

## 4. 对本项目（RSSM+SGCB 栈）的映射

### 4.1 直接可用（无需改造）
- **每帧梯度截断 + 前向状态携带**（P2）：三次实验的"死梯度"在文献里是**被刻意选择的设计**而非缺陷。SGCB 的候选级读出若保持每帧梯度，与 StreamPETR/Sparse4D/CRT-Fusion 的工程共识一致；RSSM 若继续训练，跨帧 BPTT 应明确限定窗口或放弃 predictor 的跨帧梯度路径，另立监督。
- **top-K 置信度筛选 + 置信度衰减软死亡**（P2，Sparse4D confidence_decay）：直接可用于记忆队列/Z 状态的内容选择；它给"z 里该装什么"一个先验答案——只装前景、按置信度淘汰。
- **MLN 隐式运动条件化**（P4-3）：把 (egopose, Δt, v) 作为条件仿射参数注入 LN，比显式 warp 稳健（+2.0 vs +0.2 mAP）。我们现有的 alignment 分支可对照此形式做一次替换实验（单变量）。
- **弱观测/遮挡分层评估**（3.3-5）：SGDet3D++ 的投影遮挡分箱 + 机制统计量（纯度/矛盾召回/保留率）可直接搬进我们的实验协议，替换掉单纯按 radar support 分层。
- **同容量对照**（3.3-4）：与我们预注册的 matched-deterministic 对照完全同构，文献背书。

### 4.2 需要改造
- **anchor+velocity 结构化状态**（P1）：SGCB 目前只有 keypoint 采样读出；若走"实例级时序状态"，状态槽应改成 Sparse4D 式 (结构化 box/速度 + 隐式 feature + 重编码 embedding) 三元组，对齐只作用于结构化通道。z 与观测同形状的教训对应文献里"没有一家把隐式状态做成与观测同形状的全图张量"。
- **新生/死亡管理**（P3）：我们未显式处理。最小实现是 Sparse4D v2 的"单帧层负责新生"或 StreamPETR 的"随机 query 与传播 query 混合"；在 SGCB 语境下 = 每个 anchor 候选除了历史状态入口，永远保留一条当前观测初始化路径。
- **历史保守替换**（P6）：DVC 是我们概率状态机制必须击败的确定性对照。我们的"概率 belief"若不能在**同 600-slot 式预算、同 gate 位置**下胜过 DVC 式硬阈值，机制主张不成立。这是比 matched-GRU 更强的对照，且它自带机制统计量（矛盾召回、保留率）可直接复用为探针。
- **预训练式潜预测**（P8）：如果保留"预测未来"的研究趣味，唯一被验证的接入方式是离线 pretext + readout 适配器（ViDAR Latent Rendering 式），报告收益为"少标注/微调增益"，与我们"推理期检测 AP"目标不同轴。不建议作为主线。

### 4.3 与探针方法论的冲突/校准
- **PRIOR_BELOW_PERSISTENCE 与文献一致而非矛盾**：文献的"naive concat/BEV-TF/静态 warp"负增益行（3.2 清单）就是 persistence 意义上的对照，我们的探针判决与领域经验吻合。没有一篇论文宣称"纯先验预测（不借助当帧证据修正）超过持久化"。
- **latent 可预测 ≠ 世界建模成功**：DriveWorld 的 RSSM 行、ViDAR 的 N/A 行从两个方向印证：潜状态可被训练出预测目标，不等于下游几何读出受益。我们 §193 的判决在文献中有同构证据。
- **一个真正的分歧点**：文献里"概率"只出现在不确定性输出（QE 分支、centerness 校准）而非状态本身；我们主张"概率状态机制"属于文献空白，但因此**没有任何现成的概率-状态消融范式可抄**——需要自建"概率包必要性"阶梯（sample→mean、KL→0、fixed-noise），这与 reset 文档 §6 的预注册一致，文献无法替代这一步。

### 4.4 "一步到位"方案的外部证据骨架（供主线程决策，不含新设计）
最强外部组合是 Horizon3D 的混合表征（实例级 Gaussian/keypoint 路径 + 场景级稀疏 BEV 路径，双路时序互补 +1.1 mAP）+ SGDet3D++ 的证据准入与保守替换（DVC +3.19 mAP 且有同容量对照）+ Sparse4D 的结构化实例状态管理。我们的差异化空间只剩一处：**把 P5/P6 的确定性门控升级为可校准的概率 belief，并用同结构确定性对照 + 弱观测分层证明不可复制性**。这条线没有文献正例，也没有文献反例（没人试过）——是真空白，但也是必须自建验证协议的原因。

---

## 5. 空白确认：2026-11 时点"实例级时序状态 + 概率状态机制"的占位情况

### 5.1 已被占掉的地盘（不能再声称）
- **实例级时序状态本身**：彻底成熟（StreamPETR/Sparse4D 系 2023-2024 已成范式，radar-camera 侧 Horizon3D 2026 已做到"Gaussian 实例 + 稀疏 BEV 双路"）。"我们用实例级状态"不构成创新。
- **证据准入/可靠性门控**：SGDet3D++ 的 AGR（anchor 一致性语义检索）、GCR（box-owned 几何证据）、DVC（Doppler 验证历史）已把"hypothesis-conditioned evidence grounding"做成了正面贡献（reset 文档 §4 的判断维持且加强：这是摘要级核验，本轮全文确认其消融）。Sparse4D-Radar VCS/AMG、4DR360 Doppler 修正、CRT-Fusion motion gating 同属此族。
- **对象级时序传播 + 速度监督**：Sparse4D-Radar 的速度一致性采样（keypoint 速度 vs 邻域 radar 速度相似度门）与 reset 文档警惕的完全一致。

### 5.2 仍空白的（本报告逐库核查后确认）
1. **概率式对象级状态**：所有已核验的 radar-camera 检测器（CRT-Fusion/RCBEVDet++/Horizon3D/Sparse4D-Radar/SGDet3D++/4DR360/Doracamom/R4Det）的历史机制全部是**确定性**的（阈值、门控、warp、替换规则）。没有一篇维护"带不确定性的对象 belief 状态"（如校准的高斯 belief、prior/posterior 结构、可校准的保留概率）。最接近的是 SGDet3D++ DVC——但它明确定义为硬规则（"replaces history only when current radial motion contradicts it"）。
2. **object-centric WM 与检测的交叉**：SAVi→NeurIPS26（2512.15493）一路全部停留在动力学仿真/轨迹预测，没有一篇报告检测 AP；Dreamer 系（含 Dreamer 4）没有任何 3D 检测下游。**"把 object-centric 概率状态模型接进检测 AP 评估"无人做过。**
3. **概率包的机制级消融范式**：文献没有 sample→mean / KL→0 / fixed-noise 式的概率必要性阶梯（因为没人用概率状态）。这是我们要自建的协议，同时也是卖点——审稿人没有现成模板可对照，我们的探针方法论反而成为贡献的一部分。
4. 但必须诚实：**空白 ≠ 可行**。文献的确定性门控在同位置已经拿到 +0.5~+3.2 mAP；概率机制要成立，必须先在弱观测分层上证明"超越对应确定性规则"的条件增益（reset 文档 §7 的证据契约），否则就是在已占领地盘上贴概率标签。

### 5.3 空白的窗口期评估
以检索面覆盖判断：2026 下半年（2606/2607/2609 编号）radar-camera 论文仍在堆"确定性证据门控 + 双路时序"，概率状态机制未被触达。窗口存在，但 SGDet3D++ 这类"机制统计量 + 同容量对照"的工作已经把验收标准抬高了——我们的方案必须以同样的证据形态（分层 AP + 机制统计 + 同容量对照）应战。

---

## 6. 主要局限与 SKIP 声明

1. Horizon3D（ECCV26）仓库只有 README，**代码未放出**；其双路时序的工程细节（Gaussian 记忆 bank 的梯度处理等）只有论文描述，本报告 P2 的 Horizon3D 条目均为论文级而非代码级。
2. RCBEVDet 代码仓库仅以 zip 分发、未 deep-read；Sparse4D v3、SGDet3D++、4DR360、Sparse4D-Radar、OnlineBEV 无公开代码。
3. Doracamom、K-Radar、Far3D、OccWorld、UnO 做了定位级阅读（确认它们不属于"时序组件→检测 AP"主线），未逐表精读。
4. QuebeRT、PLT 两个任务书指定的名字在 arXiv/GitHub 无法定位（见 §0 未命中表），以近义工作覆盖；若主线程掌握原始出处，值得补一轮。
5. 检索语言限于英文数据库（arXiv API + GitHub + WebSearch）；TJ4DRadSet 相关的中文期刊或非 arXiv 工作未覆盖。
6. 全部 arXiv 全文基于官方 HTML 渲染版（34 篇均成功下载，python3 正则抽取，中间文件在 /tmp/wf_research/txt/），未核对 PDF 版排版差异；数字抄录自 HTML 表格，如需引用进论文请以 PDF 复核一次。

## 附：本轮实际读取过的核心代码文件清单
- exiawsh/StreamPETR `projects/mmdet3d_plugin/models/dense_heads/streampetr_head.py`（memory queue 读写、detach、MLN）
- linxuewu/Sparse4D `projects/mmdet3d_plugin/models/instance_bank.py`（anchor 投影、topk、detach、confidence_decay）、`sparse4d_head.py`
- mjseong0414/CRT-Fusion `mmdet3d/models/detectors/crtfusion.py`（fuse_history：占据稀疏记忆、速度 warp、motion gating、detach）
- OpenDriveLab/ViDAR `projects/mmdet3d_plugin/bevformer/modules/ray_operations/latent_rendering.py`（ray 分组读出适配器）
