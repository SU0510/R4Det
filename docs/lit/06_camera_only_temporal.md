# 06 可复用外部论文参考库 — camera-only 时序 3D 检测谱系

- 分支定位：看纯视觉时序机制做到过什么、在哪些条件下失效，作为 radar 通道"贡献/替代"论证的对照背景。
- 项目语境：R4Det = radar-camera 3D 检测（KITTI 口径，主指标 `pts_bbox/KITTI/Overall_3D_moderate`），当前栈 = RSSM + SGCB 逐 anchor 精修 + CBM 候选级概率 belief 记忆。
- 本分支与 B 报告（`docs/agent_reports_20261109/B_external_survey.md`）分工：B 报告主线是 radar-camera 与实例/query 传播路线（StreamPETR/Sparse4D 系）；本文件把 camera-only 各路线（dense BEV 对齐 / cost volume / query 传播 / 立体匹配）单独成谱系，**所有卡片数字均为本次从原论文 PDF/ar5iv 亲自重读核验**（来源标注表号与 arXiv 版本），与 B 报告数字出入之处在卡片"核验状态"中标明。
- 比较段见 `93_COMPARISON_camera_only.md`（四问 + 迁移边界）。

## 选篇说明

**篇目（10 篇）与路线覆盖**：

| 路线 | 篇目 |
|---|---|
| dense BEV 对齐（warp+concat/attention） | BEVDet4D、BEVFormer、BEVFormer v2 |
| 时序立体匹配（短基线动态立体） | DfM、BEVStereo |
| 长时序 cost volume（低分辨率立体） | SOLOFusion |
| 全局 query + 3D PE 时序 | PETRv2 |
| 实例级 query 传播 | StreamPETR |
| 全稀疏自适应时序采样 | SparseBEV |
| camera-only 推理 + LiDAR 几何蒸馏（对照支线） | TiG-BEV |

**必选 4 篇**（任务书指定）：BEVDet4D、SOLOFusion、BEVFormer、BEVFormer v2。全部保留。

**候选 4 篇**（任务书候选清单）：PETRv2、SparseBEV、BEVStereo、TiG-BEV。全部保留（TiG-BEV 保留理由见下）。

**新增 2 篇**：
1. StreamPETR（任务书未列，但它是 query 传播路线在 camera-only 的代表作，且是 B 报告验证过的核心参照，CBM 设计直接相关）。
2. DfM（任务书以"DfM/其他 2024-2026 新作"候选形式提及；经核验 DfM = ECCV 2022 的 KITTI 单目视频 3D 检测论文，其 §3 对时序立体几何失效条件的理论分析在整个谱系中独一无二，故纳入）。

**增删理由**：
1. **TiG-BEV 保留但降权**：它的核心是 LiDAR→camera 蒸馏而非时序机制（时序继承自 BEVDet4D 基座），保留原因是（a）提供"camera-only 深度瓶颈的第三条补偿路径"（时序立体与单目监督之外的蒸馏路线），（b）给出 BEVDet4D/BEVDet 的第三方复现数字（Table 1/2），可交叉验证。
2. **未纳入的候选与理由**：SingleBev（2304.10126）是 BEV 地图生成任务、无 3D 检测 AP 主张，不满足"检测谱系"定义；BEVStereo++（2304.04185）为期刊扩展版，与 BEVStereo 结论同构，不重复立卡；STS（2209.10089）与 SOLOFusion 高度同构且被 SOLOFusion 论文 Table 2 覆盖其数字，不立卡。
3. **2024-2026 camera-only 时序新作**：经 arXiv 检索（2026-11 时点，`multi-view 3D object detection + temporal` 按时间倒序），新作为 MambaDETR（2411.13628，SSM 做时序 query 建模）、StereoMV2D（2512.17620）、PQR3D（2609.32163）、Map-Det3D（2608.12179）等，尚未成为被广泛对照的范式节点，且时间盒内无法逐篇核验表格；全部列为"待扩展候选"记入本文件尾部，未立卡。这一空白本身是信息：camera-only 时序 2024 后的主流演进已转入端到端驾驶（UniAD 系）与占据预测，纯检测 AP 谱系在 SparseBEV（ICCV23）后基本定格。

**任务书 ID 更正记录（重要）**：任务书给出的 6 个 arXiv ID 与论文不符，已用 arXiv API + arxiv.org/abs 页面标题双重核实并更正——

| 论文 | 任务书 ID（错误） | 实际 ID（已核实） | 错误 ID 实际对应的论文 |
|---|---|---|---|
| BEVFormer | 2203.04307 | **2203.17270** | TC4TL 接触追踪论文 |
| BEVFormer v2 | 2303.17382 | **2211.10439** | 流体熵简并/爆炸 PDE 论文 |
| PETRv2 | 2206.10094 | **2206.01256** | NdNiO2 磁性 DFT 论文 |
| SparseBEV | 2306.17004 | **2308.09244** | 热力学约束 EOS 论文 |
| BEVStereo | 2206.07559 | **2209.10248** | 参数化量子电路贝叶斯学习 |
| TiG-BEV | 2305.17391 | **2212.13979** | alarm-taxis 系统全局可解性论文 |
| DfM | 2403.08182 | **2207.12988** | 3D visual grounding 论文 |

仅 BEVDet4D（2203.17054）与 SOLOFusion（2210.02443）ID 正确。

**统一口径**：nuScenes 数字均为官方 10 类 mAP/NDS/TP 误差（KITTI 口径仅 DfM 一篇，为 KITTI val AP40 Car IoU≥0.7）。

---

### BEVDet4D（ECCV 2022）— arXiv 2203.17054
**一句话定位**：dense BEV 时序的起点工作——证明"无对齐拼接历史 BEV 是负增益"，并把速度回归改造成两帧位置偏移学习，使 camera-only mAVE 首次追平 LiDAR/radar 方法。

**研究问题**：
- 单帧视觉 3D 检测在速度估计上远差于 LiDAR/radar：BEVDet 的 mAVE 0.909 约为 LiDAR CenterPoint（0.323）的 3 倍、radar-camera CenterFusion（0.540）的 1.7 倍（正文 §1）。
- 如何用最小结构改动（"few modifications"）把时序信息引入 BEV 范式，同时显著改善速度而非只涨检测。

**方法（机制细节）**：
- 基座：BEVDet（image encoder → LSS 视图变换 → BEV encoder → 检测头），四类模块全部保持不变。
- 时序载体：**只保留前一帧的 BEV 特征**（1 帧历史），与前帧特征对齐后 concat 融合，其余不变；额外计算量"negligible"。
- **对齐（T→R&T）**：
  - 目标是把前帧 BEV 特征按 ego-motion 变换到当前帧 ego 坐标系（Eq.3，双线性插值实现）。
  - 论证链：Eq.1 显示直接拼接时学习目标含 ego-motion 项；Eq.2 显示对齐后学习目标只剩目标自身在当前帧 ego 系中的运动（时间因子另除）。
  - 插值是次优解：精度损失随 BEV 分辨率提高而减小（§4.3.2）；替代方案（在视图变换内部改伪点云坐标）可避免插值但破坏 BEVDet 推理加速的前提，故默认弃用。
- **融合位置**：前帧特征先过一个**额外 BEV encoder**（2 个 residual units，通道数同输入）做"调整"，再与当前帧融合；融合在检测头之前（Table 5 的 B 位置最优）。
- **回归目标改造**：速度（Speed，m/s）退化为两帧位置偏移（Offset）——无时间因子、在当前帧 ego 系定义；这一步使"位移分布"与"速度分布"的错配消失。
- **时间间隔增广**：训练时从 12Hz 未标注 sweeps 随机采样相邻帧间隔 ∈ [3T, 27T]（T≈0.083s，即 0.25s~2.25s）；测试固定 15T（≈1.25s）；间隔方向通过三组测试时对比确定，避免训练扰动（Fig.4）。
- 损失与初始化：CenterPoint 式 head + CBGS；速度损失权重从 0.2 提到 1.0（Table 3 E 行）。

**实验设置**：
- 数据：nuScenes 700/150/150 scene 划分，10 类。
- 训练：AdamW lr 2e-4（cyclic：前 40% 线性升至 1e-3 再线性降回 0），20 epochs，总 batch 64（8×RTX 3090），Sublinear memory cost。
- 输入：Tiny 704×256（52.6M 参数）；Base 1600×640（126.6M 参数）。
- 时序帧数：1 前帧 + 当前帧 = 2 帧。
- baseline：同配置单帧 BEVDet；对照 FCOS3D/PGD/DETR3D/PETR/BEVFormer（Table 1 引用其公开数字）。

**主要结论（数字+表号）**：
- val（Table 1）：
  - BEVDet4D-Tiny **47.6 NDS / 0.338 mAP**，对 BEVDet-Tiny 39.2 / 0.312 为 **+8.4 NDS / +2.6 mAP**；FPS 15.5（基线 15.6）。
  - mAVE 0.909 → **0.337**（-62.9%）、mAOE 0.523 → 0.460（-12.0%）、mAAE 0.247 → 0.185（-25.1%）。
  - Base：**54.5 NDS / 0.421 mAP** vs BEVDet-Base 47.2 / 0.393（+7.3 NDS），1.9 FPS。
- mAVE 0.337（Tiny val）优于 radar-camera CenterFusion 的 0.540，接近 LiDAR PointPillars 的 0.323（Table 1）——首次"camera 速度追平多传感器方法"。
- test（Table 2，train+val 训练 + TTA）：**56.9 NDS / 0.451 mAP**——较 BEVFormer（R101，test 0.535）+3.4 NDS、较 BEVDet-Base（0.482）+8.7 NDS；论文强调泛化性增益（val 55.2 → test 56.9，+1.7，高于 BEVDet 的 +0.5）。

**消融要点（Table 3，BEVDet-Tiny 基线 0.312 mAP / 0.392 NDS / 0.909 mAVE）**：

| 行 | 配置 | mAP | NDS | mAVE |
|---|---|---|---|---|
| 基线 | BEVDet 单帧（Speed 目标） | 0.312 | 0.392 | 0.909 |
| A | 前帧无对齐直接拼接（Speed 目标） | 0.296 | 0.376 | **1.544** |
| B | 仅平移对齐（T）+ Speed 目标 | 0.321 | 0.393 | 1.186 |
| C | 平移对齐 + **Offset 目标** | 0.320 | 0.440 | 0.479 |
| D | C + 额外 BEV encoder | 0.323 | 0.449 | 0.479 |
| E | D + 速度损失权重 1.0 | 0.322 | 0.452 | 0.435 |
| F | 平移→**R&T**（加旋转） | 0.321 | 0.461 | 0.376 |
| G | F + 时间间隔增广 | **0.340** | **0.481** | **0.328** |

- 解读：(A) 行是**纯持久化拼接 = 全面负增益**的直接证据（mAVE 恶化 70%）；(B) 行说明"对齐了但目标仍是速度"不够——位置偏移分布与速度分布错配（时间因子未除）；(C) 行的回归目标改造是 NDS 跳变主因（+4.8 NDS）；(G) 行说明时间间隔增广便宜且有效（+1.2 mAVE）。
- Table 4（插值精度退化）：0.8m 分辨率下"变换内对齐"0.479 vs"插值对齐"0.499 mAVE（系统性退化，但保住 15.6 FPS 加速）；0.4m 分辨率下两者 45.2 vs 45.3 NDS（差异消失）。
- Table 5（融合位置）：视图变换后即融合 mAVE 0.480；**额外 BEV encoder 之后融合 0.429（最优）**；推迟到主 BEV encoder 之后 NDS 崩回 39.4、mAVE 0.838、mATE 0.691→0.720——前帧特征成为定位误导源。

**假设与局限**：
- 论文自述：插值精度退化（Table 4）；框架"just for fusing the feature from the previous frame"，主动挖掘时序留作 future work（Conclusion）。
- 读出的隐含假设：
  - ego-motion 与外参精确已知（全文无外参/位姿噪声实验）。
  - BEV 单一分辨率（0.8m）下高度信息已折叠进特征通道，对齐只在 2D BEV 平面做——动目标跨高度变化无法显式处理。
  - 两帧窗口（默认 1.25s）远短于 SOLOFusion 的 8s，定位增益有限（其 mATE 0.660 vs SOLOFusion 同量级配置 0.567，SOLOFusion Table 2 口径）。
  - Offset 回归只在"相邻两帧"语境下成立，扩展到多帧/非均匀间隔需重定义目标。

**代码**：HuangJunJie2017/BEVDet（1813★，Apache-2.0，最后 push 2024-07-04）。
- 实际读过：`configs/bevdet4d/bevdet4d-sttiny.py`——L45 `aligned=True`；L160/196/229 `sequential=True, aligned=True, trans_only=False`（ViewTransformer 参数）；L252-264 数据信息文件 `nuscenes_infos_train_4d_interval3_max60.pkl` + `min_interval=2, max_interval=9`（sweep 单位）。
- 注意：该仓库当前版本的间隔采样范围（2~9 sweeps）与论文正文 [3T, 27T]（3~27 sweeps）不一致，疑为论文 v1 后的配置迭代——**未核验**训练脚本语义。
- 对齐的运行时代码（BEV 特征 warp 实现）未深读，仅核验 config 层。

**对 R4Det 的可用点与警告**：
- 可用：
  - Table 5 的"融合位置"消融给 CBM 的记忆注入点选择提供范式——历史特征先"调整"（过轻量编码器）再融合，优于直接注入粗特征或延迟注入。
  - 回归目标去时间因子（Offset）：RSSM/SALad 系若输出运动相关量，应预测位置偏移而非速度，学习目标更稳。
  - 时间间隔增广：训练协议可直接吸收，成本近零、+1.2 mAVE 量级。
- 警告：
  - (A) 行是整个 camera-only 谱系最重要的负增益证据——任何"历史状态直接拼接"必须先过对齐关（与 B 报告 §3.2 负增益清单第一行同源）。
  - 语境差异：BEVDet4D 只有 ego-motion 对齐（无动目标补偿）；radar 通道带 Doppler，动目标对齐有更强先验（见 93 文件迁移边界）。

**核验状态**：所有数字本次自 arXiv 2203.17054 PDF（Table 1/2/3/4/5 原表）抄录。B 报告引用的"mAP 31.2→29.6、NDS -1.6、mAVE 0.909→1.544（Table 3 A 行）"与本次核验一致；B 报告的"A 行 0.376 → C 行 0.440 → G 行 0.481 NDS"表述与 Table 3 NDS 列一致。代码仅核验 config，运行时代码未读（已标注）。

---

### BEVFormer（ECCV 2022 Oral）— arXiv 2203.17270（任务书误写为 2203.04307）
**一句话定位**：spatiotemporal transformer——BEV query 通过时间自注意力（TSA）从 ego 对齐后的历史 BEV 特征取信息、通过空间交叉注意力（SCA）从多相机取信息，是 dense-BEV-attention 时序路线的范式定义者。

**研究问题**：
- 如何用 attention 把多相机图像特征与时序历史聚合为统一 BEV 表征，同时服务检测与分割。
- 相比"堆叠多帧 BEV 特征"的固定窗口做法（FIERY 等），如何以更低成本获得更长时程。

**方法（机制细节）**：
- 整体：6 层 encoder，每层 = TSA → SCA → FFN；BEV query 为网格可学习参数（200×200，格距 0.512m，范围 ±51.2m，X/Y 对称）。
- **SCA（空间交叉注意力）**：
  - 每个 BEV query 抬升为 pillar，采样 N_ref=4 个高度锚点（-5m~3m 均匀采样）。
  - 3D 参考点投影到命中相机（V_hit），对命中相机做 deformable attention（Eq.2），采样点按预测 offset 邻域取值。
- **TSA（时间自注意力）**：
  - 历史 BEV 特征 B_{t-1} 先按 ego-motion 对齐为 B'_{t-1}，与当前 query 一起作为 deformable attention 的 value（Eq.5）。
  - deformable offsets 由 **concat(Q, B'_{t-1})** 联合预测——这是"隐式运动补偿"的载体（Table 8 消融证实其必要）。
  - 序列首帧退化为自注意力（Q,Q）。
  - **recurrent 载体：只携带一帧历史**（RNN 式）。
- 训练协议：每个样本随机采样过去 2s 内 3 帧 + 当前帧共 4 帧；**前 3 帧递归生成 BEV 特征不回传梯度**，只对 t 时刻计算损失（§3.6）——跨帧梯度截断的 dense 路线先例。
- 检测头：Deformable DETR 改 3D（BEV 特征直接进 decoder，L1 框回归，无 NMS）。
- 初始化：R101-DCN 用 FCOS3D 权重；V2-99 用 DD3D 权重（nuScenes test 主配置）。
- 训练：24 epochs，lr 2e-4。

**实验设置**：
- 数据：nuScenes（700/150/150）+ Waymo（每 5 帧子采样、仅车辆类）。
- 输入：900×1600，FPN 多尺度（1/16、1/32、1/64），C=256。
- 时序帧数：4 帧（训练）。
- baseline：BEVFormer-S（同模型去时序，TSA 改自注意力）；BEV encoder 替换对照（VPN/Lift-Splat，Table 4/5）。

**主要结论（数字+表号）**：
- val（Table 2）：BEVFormer R101 **0.517 NDS / 0.416 mAP / mAVE 0.394**；BEVFormer-S **0.448 / 0.375 / 0.802**——时序组件 **+6.9 NDS / +4.1 mAP / mAVE 减半**。
- test（Table 1）：R101 **0.535 / 0.445**（mAVE 0.435）；V2-99（DD3D 预训练）**0.569 / 0.481**（mAVE 0.378）——超 DETR3D-V2-99 9.0 NDS。
- Waymo（Table 3）：IoU=0.5 L1 APH 0.280（DETR3D 0.220）；前视单相机口径 0.308（CaDNN 0.175）。
- 多任务（Table 4）：检测+分割联合训练下 BEVFormer 0.520 NDS / 46.8 car IoU（Lift-Splat 替换对照 0.410/43.0）。

**消融要点**：
- Table 5（SCA 机制，BEVFormer-S 口径，NDS）：
  - VPN 0.334 / Lift-Splat 0.397；
  - 全局 attention 0.404（训练显存 ~36G，不可扩展）；
  - deformable 只交互参考点 0.423；
  - **局部 deformable（默认）0.448**——精度与显存的最优平衡。
- Table 7（训练帧数，NDS/mAP/mAVE）：1 帧 0.448/0.375/0.802；2 帧 0.490/0.388/0.467；3 帧 0.510/0.410/0.423；**4 帧 0.517/0.416/0.394；5 帧 0.517/0.412/0.387——4 帧饱和**（2s 窗口）。
- Table 8：
  - #1 无 ego 对齐 0.510 vs #4 对齐 0.517（对齐 **+0.7 NDS**）；
  - #2 随机抽 4/5 帧 0.513（抽帧增广有效 +0.3）；
  - #3 offsets 仅由 query 预测 0.513 vs #4 由 query+历史特征联合预测 0.517（隐式运动补偿 +0.4）。
- Fig.3（可见性分箱）：按官方可见性标签分 0-40%/40-60%/60-80%/80-100% 四档，时序带来的 recall 增益在 **0-40% 可见性子集最大**——时序主要补偿遮挡。

**假设与局限**：
- 论文自述：TSA 只用前一帧，长时程靠 recurrent 隐式携带；Waymo 相机 FOV 不全导致标签裁剪。
- 读出的隐含假设：
  - BEV 监督对 image 特征是稀疏且间接的（BEVFormer v2 作者将其系统化为"perspective supervision 缺失"问题）。
  - 递归携带使 4 帧后信息饱和（Table 7）——dense 特征载体无法从更长历史获益，与 SOLOFusion 16 帧继续涨形成**载体级对照**。
  - ego 对齐只覆盖静态场景一致性，动目标完全依赖 TSA 隐式 offset。
- 代码级事实（本次实际读过）：
  - 对齐的平移量只在 `modules/transformer.py` L121-141 由 can_bus 的 Δx/Δy（含角度分解）计算，**历史 BEV 特征本身不做旋转 warp**（旋转只影响 shift 的方向分解）。
  - `modules/encoder.py` L196 官方保留 bug：`shift_ref_2d` 应为 `ref_2d.clone()`，注释声明"保留 bug 以复现论文结果"。

**代码**：fundamentalvision/BEVFormer（4645★，Apache-2.0，最后 push 2024-08-15）。
- 实际读过：`projects/mmdet3d_plugin/bevformer/modules/transformer.py`（L121-141 shift 计算、L180-196 传给 encoder）、`modules/encoder.py`（L192-209 prev_bev 与当前 query 按 batch 维拼接、L196 bug 注释）、`detectors/bevformer.py`（L253-272 推理时保存 prev_bev 与 ego delta；L158-179 obtain_history_bev 训练递归）。
- BEVFormer v2 的 `bevformerV2.py` / `transformerV2.py` 在 repo tree 中存在但本次未深读（下篇卡片标注）。

**对 R4Det 的可用点与警告**：
- 可用：
  - Table 8 的三层消融范式（对齐开关 / 抽帧增广 / offset 预测来源）可直接搬进 CBM 消融协议。
  - "前 3 帧无梯度 + 只对最后帧算损失"与 B 报告 §1.2 的代码级证据（StreamPETR/Sparse4D detach）互证：跨帧梯度截断是 camera-only 两路线的共识，RSSM 若做跨帧训练应照此限定窗口。
  - 可见性分箱评估（Fig.3）是"弱观测分层"的 camera-only 版本，与 SGDet3D++ 遮挡分箱（B 报告 §3.3-5）同构，可直接并入分层协议。
- 警告：
  - recurrent dense 携带在 4 帧（2s）饱和——CBM 若采用 dense BEV 载体，必须先画"记忆容量-窗口"曲线。
  - TSA 隐式运动补偿无显式速度监督，mAVE 0.394 仍显著差于 SOLOFusion 0.252 / StreamPETR 0.295（同 R50 量级，SOLOFusion Table 2 交叉口径）。

**核验状态**：全部数字本次自 arXiv 2203.17270 PDF（Table 1/2/5/7/8 原表）抄录；代码事实标注行号。任务书 ID 错误已更正（2203.04307 → 2203.17270）。

---

### BEVFormer v2（CVPR 2023）— arXiv 2211.10439（任务书误写为 2303.17382）
**一句话定位**：诊断出"BEV 监督对 image backbone 是稀疏且间接的"这一结构问题，用 perspective 辅助监督 + 两阶段 hybrid query 让现代大 backbone（InternImage，COCO 预训练、零 3D 预训练）在 BEV 检测上兑现。

**研究问题**：
- 为什么 camera-only 检测器必须依赖 FCOS3D/DD3D 单目 3D 预训练 backbone？
- 作者诊断：BEV 监督（a）**隐式**——损失先经 3D→2D 投影与注意力采样才作用于 image 特征；（b）**稀疏**——只有少数 object query 命中的 BEV 格参与损失。大 backbone 在这种监督下无法学到正确的 3D 编码。

**方法（机制细节）**：
- 五组件：image backbone（InternImage-B/XL，仅 COCO init）+ perspective 3D 头 + spatial encoder（同 v1）+ 重设计 temporal encoder + BEV 检测头（decoder 为 DETR 式）。
- **Perspective supervision**：
  - FCOS3D 式逐像素头（DD3D 实现、camera-aware depth 参数化），对 image 特征直接施加 dense 检测损失。
  - L_total = λ_bev·L_bev + λ_pers·L_pers，两个 λ 均为 1。
- **重设计 temporal encoder**：
  - 弃用 v1 的 recurrent TSA——作者实验：recurrent 步数 4→16 无增益（§3.4）。
  - 改为 **warp + concat**：历史 BEV 特征按 SE(3) 变换矩阵双线性 warp 到当前帧，沿通道 concat，residual blocks 降维。
  - 为控制计算量，保持历史帧数不变但**拉大采样间隔到 2s**（v1 为 0.5s 连续帧）。
- **两阶段 hybrid query**：perspective 头的 proposal 经后处理（NMS 类过滤）编码后，与 learned queries 拼成混合 query 集进 BEV decoder。
- 训练：AdamW lr 4e-4；24 epochs（主表口径）/ 48（消融口径）；nuScenes 640×1600。

**实验设置**：
- 数据：nuScenes val（消融）+ test（主表）。
- backbone：InternImage-B/XL（COCO init，无任何驾驶/深度预训练）——故意与 DD3D 预训练 V2-99 的对手拉开设定差。
- baseline：BEVFormer v1（0.569/0.481，V2-99 24ep）、PolarFormer（0.572/0.493）、PETRv2（0.582/0.490）、BEVDepth（0.600/0.503，90ep+CBGS）、BEVStereo（0.610/0.525，90ep+CBGS）。

**主要结论（数字+表号）**：
- test（Table 1）：InternImage-XL 24ep **0.634 NDS / 0.556 mAP**（mAVE 0.293、mAOE 0.317），超第二名 BEVStereo（0.610/0.525）**2.4 NDS / 3.1 mAP**；InternImage-B 0.620 / 0.540。
- 设定差要点：对手用 90ep+CBGS+DD3D 3D 预训练，本方法只用 24ep+零 3D 预训练。

**消融要点**：
- Table 2（val，无时序，R101 48ep）：

| 监督组合 | NDS | mAP | mATE | mAOE |
|---|---|---|---|---|
| Perspective Only（单阶段） | 0.412 | 0.323 | 0.737 | 0.377 |
| BEV Only（单阶段） | 0.426 | 0.355 | 0.751 | 0.429 |
| **Perspective & BEV（两阶段）** | **0.451** | **0.374** | **0.730** | 0.379 |
| BEV & BEV（双 BEV 头） | 0.428 | 0.350 | 0.750 | 0.388 |

  - P&B 对 BEV Only **+2.5 NDS / +1.9 mAP**；BEV & BEV 几乎无增益——**增益必须来自 perspective 监督，而非"第二阶段"结构本身**。
  - BEV Only 的 mATE/mAOE 比 Perspective Only 更差——BEV 监督的定位短板直接可见。
- Table 3：perspective 监督增益跨 backbone 一致：R50 +2.8、DLA-34 +3.2、R101 +2.5、V2-99 +2.6、InternImage-B +3.0（NDS）。
- Table 4：BEV Only 到 72ep 仍在涨（0.379→0.410）；P&B 48ep 即收敛（0.428）——perspective 监督本质是**优化/收敛问题**，不是能力上限问题。
- Table 5：perspective 头 DD3D（dense）0.428 > DETR3D（sparse query）0.409——**dense 直接监督是关键**；BEV 头 Group DETR 0.445 > Deformable 0.428。
- Table 6（R50，带时序，24ep）：

| 配置 | NDS | mAP |
|---|---|---|
| Baseline（Pers） | 0.478 | 0.368 |
| +图像级增广（IDA） | 0.489 | 0.386 |
| +2s 长间隔历史 | 0.498 | 0.388 |
| +双向时序（未来帧，offline） | 0.529 | 0.423 |
| All but Perspective | 0.507 | 0.397 |

  - 满配下去掉 perspective 监督损失 **2.2 NDS / 2.6 mAP**——即使在长间隔+双向时序之上，perspective 监督仍是最大单项。

**假设与局限**：
- 论文自述（Limitations）：未测试更大规模 backbone；双向 encoder 属 offline 设定。
- 读出的隐含假设：
  - perspective 头需要 3D 框 GT（与检测同源），无额外标注成本，但需要 LiDAR 级标注质量。
  - warp+concat 时序在 2s 长间隔下才展现优势——其"长时序"仍是少数几帧 concat，不是记忆机制，容量上限未探。
  - hybrid query 的 proposal 质量依赖 perspective 头收敛；弱观测下 proposal 偏置会传入 BEV 阶段（论文未做该分层）。

**代码**：无独立官方仓库；BEVFormer 主仓库含 `bevformerV2.py`、`transformerV2.py`（本次仅确认文件存在于 repo tree，未读内容，**未核验**）。论文未给完整复现脚本说明，社区实现存在但未核验。

**对 R4Det 的可用点与警告**：
- 可用：
  - "BEV 监督隐式稀疏"诊断对 CBM 直接适用：若 CBM 的 belief 读出只通过少数 anchor 候选回传梯度，等于把同样的稀疏间接监督问题引入 RSSM 侧——需要配一个直接作用于候选表征的辅助监督（对应 SGCB 逐 anchor 精修监督的角色）。
  - Table 2 的 "BEV & BEV 0.428 vs P&B 0.451" 是"加第二阶段结构 ≠ 加增益"的证据，与 MOTRv2 结论（B 报告 §2-P3）同方向：**监督信号质量 > 结构叠加**。
  - 2s 长间隔 warp+concat 是"recurrent 之外重做长时序"的最简方案；若 CBM 记忆容量受限，可直接借鉴"拉大间隔、不加帧数"。
- 警告：
  - 主表叙事是"24ep 无预训练 vs 90ep+CBGS+DD3D"的以弱打强——移植其绝对数字到其他基线时必须重设对照，不能直接引用 NDS 差值。

**核验状态**：全部数字本次自 arXiv 2211.10439 PDF（Table 1/2/3/4/5/6 原表 raw 模式核对）抄录。任务书 ID 错误已更正（2303.17382 → 2211.10439）。

---

### DfM（ECCV 2022 Oral）— arXiv 2207.12988（任务书误写为 2403.08182）
**一句话定位**：对"时序双帧立体（depth from motion）"做理论失效条件分析并给出几何感知 cost volume + 单目补偿的 KITTI 单目视频检测器——全谱系中唯一系统回答"时序立体什么时候不可用"的论文。

**研究问题**：
- 单目深度估计病态：单帧图像无绝对深度线索。
- 能否像双目系统一样，利用 ego-motion 形成的时序基线做立体匹配？其解析困难（误差累积）与内在失效模式（哪些场景匹配必然失败）是什么？

**方法（机制细节）**：
- **理论分析（§3，本篇核心价值）**：
  - 时序双帧立体的 baseline 由 ego 平移 Δx、深度方向平移 ΔD 与像素离光心距离 |u−cu| 共同决定。
  - 要形成 KITTI 双目量级（0.54m）基线：ΔD=5.4m 时需 |u−cu|=70 像素；ΔD=2.7m 时需 140 像素——**近光心、近处物体匹配精度差，远处物体反而好**。
  - ego 旋转会把目标绝对位置卷进视差计算；动目标引入相对运动估计因子——直接"视差→深度"反解误差累积。
  - **内在失效清单**：静止自车（零基线）、动目标（匹配破坏）、弱纹理（匹配歧义）。
- **几何感知 cost volume**：
  - 不做视差反解，改为差分 plane-sweep：每像素给候选深度集，重投影到另一帧按特征相似度学概率（LiDAR 投影深度监督）。
  - 位姿变换在 canonical space 进行，保证 flip/rescale 增广下的几何合理性（Table 2）。
- **单目补偿路径**：
  - 第二条路把单目语义特征 lift 到 stereo 空间，与立体路双路 3D 聚合。
  - **逐像素可学习融合权重**：学到的权重分布直接可视化出立体失效区（弱纹理路面、静止自车、动目标，Fig.5）——机制可解释性的样板。
- 结构：共享 ResNet-34+SPP backbone，geometric/semantic 双 neck；voxel 化 → BEV → hourglass → 轻量头；损失 = 深度回归 + 2D/3D 检测。
- **Pose-free 变体**：解耦 ego-pose 估计（旋转用四元数避免周期目标）+ 重投影自监督损失，摆脱位姿标注依赖。
- 输入 320×1248；两帧 = 当前帧 + 相邻前帧。

**实验设置**：
- 数据：KITTI（Car 类，val AP40，IoU≥0.7）。
- baseline：单目 SOTA（MonoFlex/PGD/GUPNet/MonoPair 等）；视频前作 Kinematic3D；另与双目 SOTA 对照定位差距。

**主要结论（数字+表号）**：
- Table 1（KITTI val，Car，3D/BEV AP40 IoU≥0.7，Easy/Mod/Hard）：
  - **DfM w/ pose：3D 29.27/20.22/17.46；BEV 38.60/27.13/24.05**。
  - DfM w/o pose：3D 26.65/18.49/15.94。
  - 单目最强 MonoFlex：3D 23.64/17.51/14.83。
  - 视频前作 Kinematic3D：3D 19.76/14.10/10.47。
  - 正文总结：3D AP 超最佳单目 **2.6~5.6**、BEV **4.2~7.5**（分难度档）。
- 与双目差距：DfM moderate 20.22 vs 双目 SOTA LIGA-Stereo **64.7 AP**——时序短基线立体远未兑现双目水平（§6.1）。

**消融要点**：
- Table 2（cost volume 与增广兼容性，3D Easy/Mod/Hard）：基线 17.41/12.93/11.60 → +flip 增广 19.13/13.92/12.62 → +rescale 增广 21.47/15.32/13.83。
- Table 3（深度来源，3D AP）：**Mono only 20.06/15.30/14.05；Stereo only 21.47/15.32/13.83；Mono+Stereo 26.61/18.82/16.47**——单路都不够，互补增益 mod 档 +5.1 AP。
- Fig.6（深度误差中位数）：前景 mono/stereo/hybrid = 5.86/3.33/2.60m；全场景 = 1.15/0.58/0.48m。
- Table 4（前帧距离）：用第 1/2/3 前帧 = 3D Easy 24.09/24.92/25.19——基线随前帧距离增大而变好，3 帧后近饱和。
- Table 5（pose-free 设计，3D AP Easy/Mod/Hard）：Euler 20.16/15.03/13.01 → 四元数 23.88/16.93/14.47 → +重投影自监督 26.65/18.49/15.94。

**假设与局限**：
- 论文自述：静止自车与动目标下立体失效，需单目补偿（Fig.5 权重可视化）；短时段内 ego 旋转不大，分析仍成立。
- 读出的隐含假设：
  - KITTI 前视单相机 + LiDAR 深度监督可用。
  - "远距离匹配更优"的结论基于前视窄 FOV；nuScenes 环视小重叠场景未验证（后续 nuScenes 时序立体走 BEVStereo/SOLOFusion 的动态采样路线）。
  - 纯时序立体路径（Stereo only）在 Hard 档甚至不如 Mono only（13.83 vs 14.05）——**单目补偿不可省略**。

**代码**：Tai-Wang/Depth-from-Motion（322★，Apache-2.0，最后 push 2022-10-11；本次未深读文件内容，仅确认仓库存在与许可）。

**对 R4Det 的可用点与警告**：
- 可用：
  - §3 的失效条件清单（静止自车/动目标/弱纹理/近光心）是 camera-only 时序立体的"适用条件表"，可整体迁移为 radar-camera 分层评估协议——radar 的真实径向速度与全天候回波恰好在这些失效区提供证据。
  - Mono+Stereo 互补（Table 3）是"异质证据融合优于任何单路"的定量背书，与 CBM"候选级证据准入"假设同构。
  - 逐像素融合权重可视化（Fig.5）是"机制中介变量"评估的范例——CBM 的 belief 概率可做同款可视化验证。
- 警告：
  - 本篇是 KITTI 前视单目谱系，数字不可与其他 9 篇（nuScenes 环视）直接横比。
  - "时序立体远差于真双目"（20.22 vs 64.7）提示：camera 时序在 radar-camera 系统里不应被当作可靠深度源，radar 直接测距仍是主证据（详见 93 文件迁移边界）。

**核验状态**：全部数字本次自 arXiv 2207.12988 PDF（Table 1/2/3/4/5 原表 + Fig.5/6 分析文字）抄录。任务书将 DfM 当作"2024-2026 新作"的记忆有误（实际 ECCV 2022），已更正并保留（理由见选篇说明）。

---

### BEVStereo（AAAI 2023）— arXiv 2209.10248（任务书误写为 2206.07559）
**一句话定位**：动态时序立体——预测 (μ, σ) 只在少量深度候选上建 cost volume 以省显存，用 EM 式迭代让候选自适应"静止自车/动目标/弱纹理"三种立体失效场景。

**研究问题**：
- 把 MVS 引入 3D 检测的两个障碍：(a) 全深度轴 cost volume 显存爆炸；(b) 传统 MVS 静态场景假设在驾驶场景失效。
- 驾驶场景的失效面统计（正文 §1）：**>10% 帧 ego 静止、约 25% 物体在动**。

**方法（机制细节）**：
- **动态深度候选**：每像素预测深度中心 μ 与范围 σ，只在 μ 邻域采样少量候选，homography warp 源帧特征建 cost volume，SimilarityNet 出逐候选置信度。
- **EM 式参数演化**（无新增可学习参数）：
  - μ 按候选置信度加权平均更新——所有候选概率同低时（静止自车/动目标，无匹配）μ 保持原值，即隐式"保守回退"。
  - σ 随 μ 置信度反向调整：置信度高缩小搜索、低则扩大。
  - 推理时可迭代 0~3 次。
- **WeightNet**：融合 mono depth 概率与 stereo 置信度（与 DfM 的双路互补同思想，但作用于 BEVDepth 深度分布层面）。
- 工程件：
  - size-aware circle NMS：NMS 半径按物体尺寸设定——class-agnostic 下传统 circle NMS 完全失效（Table 8）。
  - Efficient Voxel Pooling v2：线程映射优化，latency 最多 -40%。
- 时序配置：key frame + 其最远相邻 sweep（两帧）；训练只用 key frame 的 LiDAR GT。

**实验设置**：
- 数据：nuScenes val/test。
- 主配置：R50 256×704（CBGS 主表）；消融统一 R50 + nuImages 预训练、8 帧输入 704×256（Fig.5 帧数消融例外）。
- baseline：BEVDepth（同底座、无时序立体）；对照组 BEVDepth+朴素 MVS。
- 指标：官方检测指标 + 深度指标（SILog/Abs Rel 等）+ 训练显存。

**主要结论（数字+表号）**：
- test（Table 9）：**0.525 mAP / 0.610 NDS**（mATE 0.431、mAVE 0.357），超 BEVDepth 0.600/0.503（V2-99 90ep+CBGS）。
- val（Table 1）：BEVDepth 32.7 mAP / 43.3 NDS → BEVStereo（无 WeightNet）34.5/44.7 → 带 WeightNet **34.6/45.3**（mATE 65.3、mAOE 53.1）。
- 显存（Table 6）：BEVDepth **6.49GB**；BEVDepth+朴素 MVS **24.04GB**；BEVStereo **8.01GB**（且 mAP 34.6/NDS 45.3 反而最高）。
- 迭代次数（Table 7）：0/1/2/3 次 = NDS 43.9/44.2/45.0/45.3。

**消融要点（失效条件的直接证据）**：
- Table 3（动目标 recall，仅 velocity>1m/s 框，TH=0.5 列）：BEVDepth 28.32；BEVDepth+朴素 MVS **27.67（比单帧还差——MVS 在动目标上失效的直接数字）**；BEVStereo **29.79**。
- Table 5（静止自车帧，ego<1m/s）：BEVDepth 32.73/44.14；+MVS **31.55/43.21（同样失效）**；BEVStereo **33.12/46.68**。
- Table 4（静态物体 recall，velocity<1m/s）：BEVDepth 32.80；+MVS 33.61；BEVStereo 33.90——MVS 增益几乎全部来自静态物体（作者自述）。
- Table 8（size-aware NMS）：class-aware 下 34.6→35.1 mAP；**class-agnostic 下传统 circle NMS 崩溃（24.9 mAP/38.0 NDS），size-aware 仍 33.3/45.0**。
- Table 2（深度精度）：Abs Rel 0.155→0.152、SILog 21.74 持平——检测增益主要来自立体匹配对低纹理区深度的修正，而非整体深度指标改善。
- Table 1（WeightNet）：44.7→45.3 NDS（+0.6）。

**假设与局限**：
- 论文自述：μ 不在推理时迭代结果也基本不变——收益主要在训练期塑造更好的 μ；未与长时序方法对比（两帧立体）。
- 读出的隐含假设：
  - σ 初始化与单目深度先验质量强相关。
  - 依赖 BEVDepth 的显式深度监督栈（LiDAR 投影深度），立体分支无独立监督源。
  - 两帧窗口固定（key frame + 最远 sweep），不能利用长历史。

**代码**：Megvii-BaseDetection/BEVStereo（284★，MIT，最后 push 2022-09-22；本次未深读文件内容，仅确认仓库存在与许可）。

**对 R4Det 的可用点与警告**：
- 可用：
  - Table 3/5 是"时序立体在动目标与静止自车上系统性失效"的最干净定量证据——93 文件四问第 2 问的核心出处；radar 通道的差异化主张（Doppler 测速 + 全天候）应在这两个分层上立账。
  - "置信度低→扩大搜索、高→缩小"的 σ 自适应与 CBM 的 belief 精度自适应同构，可作为确定性对照设计。
  - Table 6 的显存三对照是"朴素 cost volume 不可部署"的证据——任何 R4Det 侧 cost volume 提案都应报这套数。
- 警告：
  - 其 μ/σ 是预测量而非带校准的概率输出——不能当作"概率机制已存在"的证据（与 B 报告 §5.2 空白确认一致）。

**核验状态**：全部数字本次自 arXiv 2209.10248 PDF（Table 1-9 原表，raw 模式重提取核对）抄录；统计量（>10% 静止帧、~25% 动物体）出自正文 §1。任务书 ID 错误已更正（2206.07559 → 2209.10248）。

---

### SOLOFusion（ICLR 2023）— arXiv 2210.02443
**一句话定位**：定义 localization potential 把"时序融合"变成可计算的设计空间，证明长时序+低分辨率与短时序+高分辨率高度互补，长时序 cost volume（16 帧）刷新当时 camera-only SOTA。

**研究问题**：
- 时序多视角检测中，时间差与特征粒度如何共同决定深度可估性？
- 在算力约束下，"更长时序"与"更高分辨率"如何权衡（二者可否互相补偿）？

**方法（机制细节）**：
- **理论**：
  - localization potential ≡ 图像特征沿深度假设的空间变化幅度（深度可分辨性的代理量）。
  - 随时间差（ego 平移）增大而增大；随特征分辨率下降而下降（∝ 有效焦距）。
  - 推论：低分辨率+长时序 与 高分辨率+短时序 可互为补偿（§4.3 trade-off；旋转影响的讨论在附录 B.3）。
- **低分辨率长时序流**：
  - 1/16 分辨率特征做 LSS 深度预测 → BEV 特征。
  - **前 16 个关键帧（0.5s 间隔 ≈ 8s 历史）的 BEV 特征按 ego-motion 对齐后 concat 成 BEV cost volume** 供检测。
  - 训练与推理都缓存历史 BEV 图（顺序处理）；因顺序处理 CBGS 不适用，以匹配迭代数替代。
- **高分辨率短时序流**：
  - 1/4 分辨率上对相邻帧做 plane-sweep MVS。
  - **Gaussian-Spaced Top-k 采样**：先取单目深度概率最高点（利用先验），对已选点邻域降权（强制探索），迭代选出 k=7 个候选深度假设；group correlation 匹配（通道压到 64）；与单目深度联合监督。
- 基座：BEVDepth（ImageNet 预训练 R50/R101）；检测头与 BEVDepth 相同。

**实验设置**：
- 数据：nuScenes（750/150/150 scene）。
- 配置：R50 256×704 CBGS、R101 512×1408 CBGS；test 主表 ConvNeXt-B 640×1600。
- 消融默认 R50 + nuImages 预训练（Table 5/6 口径）。
- 时序帧数：T=16（长时序）、k=7（短时序假设数）。

**主要结论（数字+表号）**：
- val（Table 2）：
  - R50 CBGS：**0.427 mAP / 0.534 NDS**（mATE 0.567、mAVE 0.252）。
  - 同设置对照：BEVStereo 0.372/0.500、STS 0.377/0.489、BEVDet4D 0.322/0.457、BEVDepth 0.351/0.475。
  - R101 CBGS：**0.483 / 0.582**（mATE 0.503）——超 STS **+5.2 mAP**（正文强调"更长时序带来更好定位"）。
- test（Table 3）：ConvNeXt-B 640×1600 **0.540 mAP / 0.619 NDS**（mATE 0.453、mAVE 0.276）——投稿时 camera-only 第一。

**消融要点**：
- Table 4（长时序前帧数，R50）：

| 前帧数 | mAP | NDS | mATE | mAVE |
|---|---|---|---|---|
| 0（单帧） | 0.307 | 0.347 | 0.743 | 1.148 |
| 1 | 0.316 | 0.423 | 0.734 | 0.456 |
| 2 | 0.326 | 0.434 | 0.736 | 0.382 |
| 4 | 0.349 | 0.452 | 0.701 | 0.332 |
| 8 | 0.366 | 0.465 | 0.686 | 0.317 |
| **16** | **0.377** | **0.474** | **0.655** | **0.307** |
| 41（回退） | 0.367 | 0.467 | 0.650 | 0.314 |

  - **1→16 帧 +6.1 mAP / -7.9% mATE**（B 报告引用已复核）；41 帧回落（可见区域重叠消失），16 帧饱和。
- Table 5（深度假设采样）：全 112 假设不可训（FPS 17.6→2.9、显存 3.3→8.5GB）；28 均匀采样 7.4FPS/4.2GB、mATE 0.692；7 均匀采样无增益（0.727 ≈ 单帧 0.722）；top-k 7 → 0.674；**Gaussian-Spaced top-k → 0.670 @ 11.4FPS/3.3GB**——单目先验引导有效，但邻域降权的"探索项"不可或缺。
- Table 6（两流组件，R50）：

| 配置 | FPS | 显存 | mAP | NDS | mATE |
|---|---|---|---|---|---|
| (a) BEVDepth 单帧 | 17.6 | 3.3GB | 0.321 | 0.349 | 0.722 |
| (b) +短时序 | 12.2 | 3.3GB | 0.343 | 0.389 | 0.670 |
| (c) +长时序 | 15.9 | 3.6GB | 0.386 | 0.479 | 0.650 |
| (d) 双流 | 11.4 | 3.6GB | **0.404** | **0.495** | **0.605** |

  - 短时序 mATE -5.2%、长时序 -7.2%、合计 ~-12%——**两路互补**（正文 §6.3）。
- Table 7（分辨率换时序）：半分辨率 SOLOFusion（256×704，4.9FPS/5.5GB）vs 全分辨率 BEVDepth（512×1408，1.8FPS/4.8GB）：**mAP +2.2、NDS +1.1**（正文数字），mATE 相当，FPS 约 5 倍、显存减半。
- Table 8（运行时对比，R50）：短时序模块比 STS 快 2.5 倍且定位增益更大。

**假设与局限**：
- 论文自述：顺序处理使 CBGS 不可用；16 帧后饱和（可见区域重叠消失）；缓存历史 BEV 的显存代价。
- 读出的隐含假设：
  - 长时序增益物理来源是**静态场景结构**（ego 平移提供的多视点），动目标只有 mAVE 间接受益。
  - ego-motion 精确（16 帧位姿链路累积误差未量化）。
  - cost volume 载体（多帧 BEV concat）与 recurrent 载体（BEVFormer）不同——"长时序在 dense 路线可行的条件"的关键对照证据。

**代码**：无官方仓库确认——Divadi/SOLOFusion（277★，最后 push 2023-03-15）被社区普遍引用为实现，但作者归属未逐一核验（**未核验**）；本次未读代码内容。

**对 R4Det 的可用点与警告**：
- 可用：
  - Table 4 的"帧数-增益"曲线（含饱和点 16 与回退点 41）是记忆窗口设计的标定模板——CBM 的记忆长度消融应产出同形曲线。
  - Table 6 的组件消融证明"长时序对 mAP/定位"与"短时序对 mAVE"贡献解耦——CBM 汇报增益时应做同样拆分。
  - localization potential 是可计算的中介变量（论文用真实 ego 轨迹数值化）——R4Det 可为 radar 通道定义对应量（径向可观测性）作机制探针。
- 警告：
  - 长时序增益来源是 ego 多视点平移——**静止自车场景该增益消失**（BEVStereo Table 5 旁证），radar 项目引用时必须分层。
  - 16 帧缓存的实车显存/算力可行性存疑，迁移到车载需重新评估。

**核验状态**：全部数字本次自 arXiv 2210.02443 PDF（Table 2/3/4/5/6 原表 raw 模式核对；Table 7 正文数字）抄录；B 报告引用"1→16 帧 +6.1 mAP / +7.9 mATE（Table 4）"与本次核验一致。代码仓库归属未核验（已标注）。

---

### PETRv2（ICCV 2023）— arXiv 2206.01256（任务书误写为 2206.10094）
**一句话定位**：把 PETR 的全局 3D 位置编码扩展到时序——前帧 3D 坐标经位姿变换后与当前帧 concat，靠 3D PE 隐式完成跨帧对齐（不做特征 warp），并给出 camera 时序模型对外参噪声/相机丢失/时间延迟的三项鲁棒性基准。

**研究问题**：
- 不引入显式特征对齐或 cost volume，能否让 DETR 式全局 query 检测器获得时序增益？
- 能否同时统一检测/BEV 分割/3D 车道三个任务（"unified framework"）？

**方法（机制细节）**：
- 基座 PETR：2D 特征 + 相机视锥 3D 坐标生成 3D 位置编码（3D PE）；key/value = 特征+PE，全局 attention 与 query 交互。
- **3D 坐标对齐（CA）**：
  - 前帧 t-1 的 3D 点集经 T_{l(t)}^{l(t-1)}（经全局坐标系桥接，Eq.2-3）变换到当前帧 lidar 系。
  - 两帧的 [2D 特征， 3D 坐标] 分别 concat（batch 维）后生成 PE。
  - **对齐作用在"坐标"而非"特征"上**——特征不做 warp，跨帧关联完全由 attention 学习。
- **特征引导位置编码（FPE）**：3D PE 从静态先验改为由 image 特征引导的数据依赖生成——提升对外参噪声的鲁棒性。
- 检测头：1500 det queries（test 配置）；DN-DETR 式 query 去噪扩展到 3D（GT 中心加噪 < 尺寸半宽 w/2, l/2, h/2）；focal + L1 + Hungarian。
- 多任务：seg query（25×25 patch，625 个）与 lane query（anchor line，每条 10 点）共用同一 decoder。
- 训练：AdamW lr 2e-4 cosine，24 epochs，batch 8（8×A100）。
- 时序帧数：当前帧 + 前一帧（t-1）——训练帧的具体 sweep 间隔论文正文未明确写明（**未核验**）。

**实验设置**：
- 数据：nuScenes val/test + OpenLane（车道）。
- backbone：R50/R101/V2-99；输入 800×320 与 1600×640（ms 双分辨率）。
- baseline：PETR（单帧同构）与 BEVDet4D/BEVFormer（时序对照）。

**主要结论（数字+表号）**：
- val（Table 1）：PETRv2 R101† 1600×640 **0.524 NDS / 0.421 mAP**（mAVE 0.377）vs PETR 0.442/0.370/0.865——时序 **+8.2 NDS / mAVE 减半**；R50 1600×640 0.494/0.398。
- test（Table 2）：R101 0.553/0.456；V2-99 0.582/0.490；ms V2-99 **0.591/0.508**（mAVE 0.343 vs PETR 0.808）。
- BEV 分割（Table 3）：R101 Drive IoU 0.833 / Lane 0.448（BEVFormer R101 0.801/0.257）。
- 车道（Table 4）：OpenLane F-score 51.9（同 backbone Persformer 50.5）；VoV 版 57.8/61.2（400 anchor points）。

**消融要点（Table 5，val，R50 口径）**：

| 配置 | NDS | mAP | mAVE |
|---|---|---|---|
| PETR（单帧） | 0.434 | 0.379 | 0.838 |
| PETR + CA | 0.449 | 0.381 | 0.736 |
| PETRv2（两帧、无 CA） | 0.461 | 0.384 | 0.605 |
| PETRv2 + CA | 0.482 | 0.393 | 0.429 |
| PETRv2 + CA + FPE | **0.496** | **0.401** | **0.394** |

- 解读：时序 concat 本身 +2.7 NDS；坐标对齐再 +2.1 NDS（**mAVE 0.605→0.429，对齐对速度估计贡献最大**）；FPE 再 +1.4 NDS。
- **鲁棒性（该文独有贡献）**：
  - Table 6（外参旋转噪声）：R_max=8° 时 PETRv2 mAP -4.12 / NDS -2.85；PETR+FPE -4.68/-3.42；PETR -6.33/-4.54——FPE 提升鲁棒性，**时序本身不带来显著鲁棒性增益**（作者原话）。
  - Table 7（相机时间延迟，T≈0.083s）：延迟 1T mAP 36.89（-3.19）；2T 33.99（-6.09）；3T 30.91（**-9.17**）——时间戳错位是 camera 时序最敏感的失效源之一。
  - Fig.6（相机丢失）：丢前相机 -5.05 mAP；丢后相机 **-13.19 mAP**（120° FOV 无冗余）；其余四相机平均 -2.93 mAP / -1.93 NDS——nuScenes 环视重叠小，任一相机缺失难以互补。

**假设与局限**：
- 论文自述：无局限章节；指出实践中传感器冗余必要。
- 读出的隐含假设：
  - 对齐只到 ego-motion 级（无动目标补偿），动目标关联由 attention 隐式学——test mAVE 0.343 仍逊于 StreamPETR 的显式速度传播（V2-99 test 0.241 / ViT-L 0.236，StreamPETR Table 2 口径）。
  - 全局 attention 计算量随帧数线性增长，只用 2 帧——PETR 系长时序低效（SparseBEV §1 有评述）。
  - PE 对齐依赖外参+位姿链路精确（Table 6 量化了敏感性）。

**代码**：megvii-research/PETR（1073★，LICENSE 为 PETR 系自定义文本、SPDX 标记 NOASSERTION，最后 push 2023-10-11；PETRv2 配置在该仓库 main 分支 configs/ 下）。本次未读代码内容。

**对 R4Det 的可用点与警告**：
- 可用：
  - Table 6/7/Fig.6 三项鲁棒性基准（外参噪声/相机延迟/相机丢失）是 camera-only 时序模型的"故障模式表"——radar-camera 项目评估 radar 价值时应以这三项为分层条件（radar 不依赖外参投影链路、无曝光延迟，恰是 camera 时序的脆弱面）。
  - "对齐作用于坐标而非特征"是比 BEVDet4D 特征 warp 更稳的对齐形式（attention 隐式吸收残差）——CBM 若做候选级对齐可直接借鉴（对 reference point warp，特征原样携带；与 Sparse4D anchor 投影同理，见 B 报告 P1）。
- 警告：
  - 全局 attention 时序扩展到 >2 帧不经济——作为"长时序记忆载体"不可选。
  - 其 2 帧窗口的 +2.7 NDS 基础增益不可与 SOLOFusion 16 帧增益直接比较。

**核验状态**：全部数字本次自 arXiv 2206.01256 PDF（Table 1-7 原表 raw 模式核对）抄录；训练帧间隔正文未明确，标"未核验"。任务书 ID 错误已更正（2206.10094 → 2206.01256）。

---

### StreamPETR（ICCV 2023）— arXiv 2303.11926
**一句话定位**：实例级时序传播的 camera-only 代表作——记忆队列存 top-K 目标 query（含速度/位姿/时间戳），显式 ego 对齐 + MLN 隐式运动条件化，以 27 FPS 拿到当时 SOTA 且首次在线追平 LiDAR CenterPoint。

**研究问题**：
- dense BEV 时序（BEVFormer 式）计算重、长历史难携带。
- 能否让时序信息只在少量目标 query 间流动，做到近零额外存储与计算？

**方法（机制细节）**：
- 基座：PETR 系 decoder。
- **记忆队列五元组**：{相对时间 Δt，上下文嵌入 Q^c，目标中心 Q^p，速度 v，ego 位姿 E}（论文 Algorithm 1）。
- 四阶段流水：
  1. **运动补偿**：队列内历史目标中心先按 ego pose 显式对齐到当前帧，再经 MLP ψ 生成位置编码。
  2. **MLN（motion-aware layer normalization）**：把 (E_{t-1}^t, v, Δt) 经两个线性层映射为仿射参数 γ/β，对 LN 后的位置编码与上下文嵌入做仿射调制（Eq.10-11）——ego 位姿、速度、时间差全部**隐式注入**，无显式 warp 分支。
  3. **传播 query**：上一帧 top-K query 与随机初始化 query（644+256）拼接进当前帧。
  4. **混合注意力**（当前+历史 query 自注意力）+ 图像特征 cross attention，L 层堆叠，输出后 top-K 回写队列（FIFO）。
- **记忆管理（代码级，本次读过）**：`streampetr_head.py` L360 按 score top-K=256 筛选；L362-365 对 reference_points / memory / velocity 全部 `.detach()`（跨帧梯度截断）；L371-375 新记录 concat 到队首（FIFO）；L376-378 存储的 reference point 统一到全局坐标、时间戳做偏移。
- 训练：AdamW lr 4e-4 cosine，batch 16；8 帧滑动窗口训练、在线流式推理；query 去噪（DN）稳定训练。

**实验设置**：
- 数据：nuScenes val/test + Waymo（20% 训练数据口径）。
- 主配置：R50 256×704；FPS 于 RTX3090 fp32。
- baseline：BEVDet4D / PETRv2 / BEVDepth / BEVStereo / SOLOFusion（同 backbone 同分辨率行）；消融统一 24ep 无 CBGS。

**主要结论（数字+表号）**：
- val（Table 1）：
  - R50 **0.432 mAP / 0.540 NDS**（mAVE 0.295）@ 27.1 FPS。
  - StreamPETR*（透视预训练 + 300 随机 + 128 传播 query）：0.450/0.550 @ 31.7 FPS。
  - 同设置 SOLOFusion：0.427/0.534 @ 11.4 FPS——**快 2.4 倍且更准**。
  - R101 512×1408：0.504/0.592 @ 6.4 FPS。
- test（Table 2）：V2-99 **0.550 / 0.636**；ViT-L 800×1600 **0.620 / 0.676**（mAOE 0.258）——第一个在线追平 CenterPoint（0.603/0.673）的多视角方法。
- 跟踪（Table 3）：AMOTA 0.653，超 ByteTrackv2 0.564。

**消融要点**：
- Table 7（记忆帧数 N，mAP/NDS/FPS）：

| N | mAP | NDS | FPS |
|---|---|---|---|
| 0 | 0.317 | 0.372 | 27.7 |
| 1 | 0.394 | 0.501 | 27.7 |
| 2 | 0.401 | 0.505 | 27.4 |
| 3 | 0.400 | 0.504 | 27.3 |
| 4 | 0.402 | 0.505 | 27.1 |

  - **+7.7 mAP 来自第 1 帧记忆，2 帧即饱和**（B 报告引用已复核）；作者指出 query 递归传播本身已构成长期依赖，队列只需防遗忘，默认 4 帧。
- Table 6（MLN vs 显式补偿，mAP/NDS/mAVE）：
  - 基线 0.378/0.483/0.354。
  - +显式 MC：0.380/0.481/0.379——**无增益且 mAVE 变差**（作者归因：显式运动补偿在早期训练阶段误差传播）。
  - MLN 编码 ego 位姿：0.398/0.501（+2.0 mAP/+1.8 NDS）。
  - 再加 Δt/v：0.402/0.505/0.316（+0.4/+0.4）。
  - **隐式条件化完胜显式补偿**（B 报告 P4-3 引用已复核）。
- Table 8（传播形式）：
  - 透视特征记忆+query 记忆：0.361/0.459 @ 18.9 FPS。
  - 仅 query 记忆：0.395/0.496 @ 27.1 FPS。
  - +拼接上帧传播 query：**0.402/0.505**（传播 query 拼接 **+0.7 mAP/+0.9 NDS**）。
  - 三路全开：0.402/0.503 @ 18.6 FPS——无额外增益。
  - 结论：query 级传播在精度与速度上同时最优。
- Table 10（可迁移性）：DETR3D 0.347/0.422 → Stream-DETR3D **0.396/0.490**（+4.9 mAP）——机制可移植到任意 query 检测器。
- Fig.5（动/静分层）：**动目标 mAP 仍显著落后静态目标**（时序建模后依然如此）。
- Fig.6（失败案例）：30m 外远距离目标大量 FP（camera 共性）。
- Table 9（Flash Attention）：训练 1.68→1.51 s/iter，显存 61G→27G。
- Table 5（训练帧数 W/V 双口径）：8 帧训练后流式测试 0.402/0.505 反超滑窗测试 0.396/0.501——训练窗口够长时训练-测试不一致消失。

**假设与局限**：
- 论文自述：远距离 FP（camera 共性）；训练窗口与测试流式的不一致（Table 5 已量化）。
- 读出的隐含假设：
  - top-K 筛选依赖分类分数——低分但重要的目标（远处小物体、弱观测目标）进不了记忆；与动目标分层偏弱（Fig.5）互为因果。
  - 记忆只存前景 query——场景级上下文（路面/结构）完全不入记忆，与 dense 路线信息载体正交。
  - detach 截断使跨帧只靠前向传播，无表示修正回路。

**代码**：exiawsh/StreamPETR（850★，LICENSE 文件为 PETR 系 Apache-2.0 文本（SPDX 标记 NOASSERTION），最后 push 2024-06-26）。
- 实际读过：`projects/mmdet3d_plugin/models/dense_heads/streampetr_head.py`——L70 `topk_proposals=256` 默认；L345-378 `post_update_memory` 全流程（top-K 筛选 / detach / FIFO / 全局坐标变换）；L376-378。
- MLN 类在 `models/utils/misc.py`（确认 import 于 L28，实现未逐行读）。

**对 R4Det 的可用点与警告**：
- 可用：
  - 记忆五元组结构（结构化几何 + 隐式特征 + 条件元数据）是 CBM 候选记忆的最直接形态学参照——候选应携带同款五元组并显式存速度。
  - Table 6 的"显式 MC 无效、隐式 MLN 有效"是运动条件化设计的第一决策依据（radar 侧有 Doppler 可监督，显式 warp 条件更充分；camera 通道内保持隐式）。
  - Table 7 "1 帧记忆 +7.7 mAP、2 帧饱和"给 CBM 记忆深度的默认值。
  - Table 8 证明传播 query 拼接（新生路径之外的第二入口）便宜且必要——对应 B 报告 P3"新生/死亡管理"的最小实现。
- 警告：
  - 动目标分层持续偏弱 + 远距离 FP 说明"分数 top-K 记忆准入"对弱观测目标有系统性偏见——CBM 若沿用 top-K 准入，必须在弱观测分层上额外验证（这正是概率 belief 机制的预期差异化空间，见 93 文件）。

**核验状态**：全部数字本次自 arXiv 2303.11926 PDF（Table 1/2/3/5/6/7/8/9/10 原表 raw 模式核对）抄录；B 报告 §1.1 引用（31.7→39.4→40.1，Table 7；MLN +2.0，Table 6；传播 query +0.7，Table 8）全部复核一致；代码行号复核一致（B 报告写 L361-371，实际 detach 在 L362-365、FIFO 在 L371-375，无实质出入）。

---

### SparseBEV（ICCV 2023）— arXiv 2308.09244（任务书误写为 2306.17004）
**一句话定位**：全稀疏 camera-only 检测器——BEV pillar query + 尺度自适应自注意力 + 跨帧自适应采样（速度/ego 双重 warp）+ 自适应混合，以单流 23.5 FPS 实现 55.8 NDS val 纪录，并用消融量化"ego 对齐不可或缺（-10 NDS）"。

**研究问题**：
- dense BEV 计算随分辨率平方增长；PETR 系全局注意力难用长时序。
- 能否保持 DETR3D 全稀疏结构，同时补足感受野与时序对齐能力，兼顾实时性？

**方法（机制细节）**：
- **Query 公式化**：每个 query = box 参数 [x,y,z,w,l,h,θ,vx,vy] + D 维实例特征；初始化为 BEV 空间 pillar（z=0，h≈4m），速度初始化为 0（Table 3：pillar 比 3D 参考点 +0.5 NDS/+1.4 mAP）。
- **SASA（尺度自适应自注意力）**：自注意力距离按可学习 τ 归一化（τ_D 最优，Table 4）；不同头/不同目标类别学到不同感受野（bus/truck 的 τ 大于 pedestrian，Fig.4）。
- **自适应时空采样**：
  - 线性层从 query 特征生成采样 offset，按 (w,l,h) 缩放 + 旋转（Eq.4）——采样点自适应 query 尺寸且不限范围。
  - **动目标 warp**：采样点按 query 当前速度 vx,vy 外推到前帧时刻（Eq.5-6）。
  - **ego warp**：经全局坐标系变换到前帧局部系（Eq.7）。
  - 投影各相机后 multi-scale grid_sample 取特征；T 帧各采 S=16 点 → (T×S)×D 特征堆叠。
- **自适应混合**：query 特征生成动态权重，先 channel mixing（增强目标语义）后 point mixing（Table 6：channel→point 最优）。
- **双分支（可选）**：SlowFast 式——slow 流低帧率高分辨率抓外观，fast 流高帧率低分辨率抓长时序立体；主表外默认不用。
- 训练：6 层 decoder 权重共享；T=8 帧、间隔 0.5s；900 queries（nuImages 预训练版 400）；Hungarian + focal + L1；AdamW 2e-4 cosine；刷新版对齐 StreamPETR 设置（xy 回归权重 2.0 + query 去噪）。

**实验设置**：
- 数据：nuScenes val/test。
- 消融口径：R50 704×256（nuImages 预训练）、8 帧、900 queries、24ep 无 CBGS。
- test：R101 1408×512、V2-99（DD3D init）；FPS 于 RTX3090。

**主要结论（数字+表号）**：
- test（Table 2）：
  - V2-99 24ep **62.7 NDS / 54.3 mAP**（mAVE 0.251）。
  - 双分支：63.6/55.6。
  - 加未来帧（offline）：**67.5/60.3**——超过 BEVFormer v2 InternImage-XL（64.8/58.0），backbone 参数量仅约 1/4。
- val（正文 §4.3）：
  - R50 704×256 超 SOLOFusion **+1.1 NDS/+0.5 mAP**。
  - nuImages 预训练 + 400 queries → **55.8 NDS @ 23.5 FPS**（实时纪录，Fig.1）。
  - R101 1408×512 再超 SOLOFusion **+1.8 mAP/+1.0 NDS**。

**消融要点**：
- Table 5（**时序对齐分解**，R50 val）：

| 对齐方式 | NDS | mAP | mAVE |
|---|---|---|---|
| 无对齐 | 44.4 | 34.1 | 0.510 |
| 仅 ego 对齐 | 54.2 | 43.5 | 0.281 |
| ego + 目标运动 | **55.6** | **45.4** | **0.243** |

  - **去掉 ego 对齐 -10 NDS**——作者列为第一局限（"实际 IMU 位姿可能不可靠"）。
- Table 6（自适应混合）：无混合 49.1/38.6 → 静态混合 51.8/41.9 → 自适应 channel only 53.1/42.7 → point only 53.6/43.3 → point→channel 55.4/44.6 → **channel→point 55.6/45.4**（+6.5 NDS vs 基线）。
- Table 3（query 公式化）：3D 参考点 55.1/44.0 vs **BEV pillar 55.6/45.4**——pillar 空间先验更优。
- Table 4（SASA）：MHSA 53.4/41.4；SASA τD² 54.3/43.8；**τD 55.6/45.4**；τ√D 55.1/44.3——L2 距离归一化最优。
- Fig.5（帧数/采样点）：2→8 帧 NDS 持续上升（长历史有效）；每帧 16 采样点最优——与 SOLOFusion 的帧数曲线互证。

**假设与局限**：
- 论文自述：强依赖 ego pose（-10 NDS）；latency 随帧数线性增长（特征沿时间维堆叠）。
- 读出的隐含假设：
  - 速度 warp 用 query 自身的 vx,vy 预测值（detach），早期训练速度不准时对齐噪声大——无显式速度监督时的自举问题。
  - ego 对齐隐式依赖每帧 lidar2img 投影矩阵，位姿误差直接进入采样位置。
  - 全稀疏设计无场景级记忆——遮挡目标的再现完全靠 query 传播。

**代码**：MCG-NJU/SparseBEV（474★，MIT，最后 push 2026-05-19，仍活跃）。
- 实际读过：
  - `models/sparsebev_transformer.py`——L59-62 时间差计算（img_timestamp）；L178-184 速度按时间差归一化；L285-298 速度 warp（`sampling_points[..., 0:2] - vel * time_diff`，vel 为 detach 后的 query 速度）+ scale weights + sampling_4d 调用。
  - `models/sparsebev_sampling.py`——L108-121 视角索引归一化 + multi-scale multi-view grid_sample。
- `models/sparsebev_head.py` 存在但未深读。

**对 R4Det 的可用点与警告**：
- 可用：
  - Table 5 是"时序对齐贡献分解"的模板——CBM 汇报记忆机制贡献时应拆 ego 对齐/运动对齐两层（radar 侧可加第三层：Doppler 径向速度修正）。
  - "采样点按结构化 box 缩放 + 速度外推"给 SGCB 的候选级读出提供了"几何结构化采样"的直接实现样式。
  - scale-adaptive（τ）思想可移植到 radar 回波尺度差异（不同距离/RCS 的空间支撑差异）。
- 警告：
  - -10 NDS 的 ego 依赖在 radar-camera 系统同样存在（radar 外参标定误差同样致命）——不能把"radar 不依赖 ego"当作普遍优势。
  - 全稀疏设计丢弃场景级上下文，与 R4Det 的 dense BEV 分支互补而非替代。

**核验状态**：全部数字本次自 arXiv 2308.09244 PDF（Table 2/3/4/5/6 原表 raw 模式核对；Fig.5 曲线读图）抄录；代码行号本次实际读过。任务书 ID 错误已更正（2306.17004 → 2308.09244）。

---

### TiG-BEV（AAAI 2023）— arXiv 2212.13979（任务书误写为 2305.17391）
**一句话定位**：LiDAR→camera 目标内部几何学习（连续相对 inner-depth 监督 + 目标内 keypoint 关系蒸馏），在三个 BEV 检测器上一致涨点；作为"camera 深度瓶颈的蒸馏补偿路径"对照收录（时序机制继承自 BEVDet4D 基座）。

**研究问题**：
- 现有 LiDAR→camera 蒸馏（BEVDistill 式前景稠密特征模仿）的两个缺陷：
  - 点云稀疏 → BEV 背景特征冗余有噪，稠密模仿提供无效监督。
  - camera 与 LiDAR 的 BEV 特征刻画不同模态属性（外观 vs 空间结构）——逐点强制一致是次优。

**方法（机制细节）**：
- **Inner-depth 监督**（低层几何）：
  - LiDAR 点投影进目标 mask 形成绝对深度 GT。
  - 预测深度由 categorical 分布转连续值（Eq.1，MonoDETR 式）。
  - **自适应深度参考**：每目标选预测误差最小的像素作参考点（Eq.2），目标内监督相对深度（Eq.3-4，L2）——相对化稳定了截断/遮挡目标的学习。
- **Inner-feature BEV 蒸馏**（高层语义）：
  - 每目标 BEV 框内均匀采样 N 个 keypoint，取 camera 与 LiDAR BEV 特征的 keypoint 特征。
  - **inter-channel 蒸馏**：通道间关系矩阵 C×C（Eq.5-6）——保留模态差异，只传通道结构。
  - **inter-keypoint 蒸馏**：keypoint 间关系 N×N（Eq.7-8）——传目标内部部件几何（车头/车尾相对位置）。
- Teacher：CenterPoint（voxel 0.1/0.1/0.2）。
- Student：BEVDet / BEVDet4D / BEVDepth——**推理时纯相机输入**，时序行为完全继承基座。
- 训练：BEVDet 代码库，8×A100，AdamW lr 2e-4，batch 8，2x schedule；BEVDet/BEVDet4D 上另加 dense depth 监督（对齐 BEVDepth 实践）。

**实验设置**：
- 数据：nuScenes val。
- 口径：CBGS 主表（Table 1）+ 无 CBGS 对照（Table 2）。
- backbone：R50 256×704（BEVDet/BEVDet4D）、R101 512×1408（BEVDepth）。

**主要结论（数字+表号）**：
- Table 1（CBGS val）：
  - BEVDet R50：0.298/0.379 → +TiG-BEV **0.331/0.411**（**+3.3 mAP/+3.2 NDS**；mAVE 0.860→0.784）。
  - BEVDet4D* R50：0.322/0.451 → **0.356/0.477**（+3.4/+2.6）。
  - BEVDepth* R101：0.416/0.521 → **0.440/0.544**（+2.4/+2.3）。
  - Teacher CenterPoint：0.564/0.646（参照上限）。
- Table 2（无 CBGS）：BEVDet 0.272/0.297 → **0.375/0.388**（**+10.3 mAP/+9.1 NDS**）；BEVDet4D +7.3/+5.4；BEVDepth +3.7/+2.7——弱基线下蒸馏增益放大 2~3 倍。
- Table 3（同设置 vs BEVDistill）：BEVDepth* 0.329/0.431；+BEVDistill 0.332/0.454；**+TiG-BEV 0.366/0.461**——同 baseline 上目标级几何学习 > 前景稠密模仿。

**消融要点**：
- Table 4（组件）：基线 0.329/0.431；+inner-depth 0.339/0.440；+inner-feature 0.359/0.454；两者 **0.366/0.461**——低层几何与高层语义互补。
- Table 5（深度参考点选择）：固定 3D 中心 / 2D 中心 0.358/0.452；逐对 0.360/0.458；最高置信 0.357/0.455；**自适应最小误差参考 0.366/0.461**——参考点选择本身值 **+0.8 NDS**。
- 视觉分析（Fig.7）：减少鬼影/假阳性，修正 3D 位置与朝向。

**假设与局限**：
- 论文自述：无显式局限章节。
- 读出的隐含假设：
  - 训练期必须有 LiDAR teacher 与点云（部署时无）——增益本质是"训练期几何先验注入"，不改变推理期信息量上限。
  - 推理天花板仍由相机决定：BEVDet4D+TiG 0.477 NDS 仍显著低于 LiDAR teacher 0.646。
  - 目标 mask 依赖检测 GT 与投影精度——远距稀疏目标的 inner-depth 监督本身稀疏。

**代码**：ADLab3Ds/TiG-BEV（89★，Apache-2.0，最后 push 2023-05-10；本次未读代码内容）。

**对 R4Det 的可用点与警告**：
- 可用：
  - "相对化 + 自适应参考点"是深度/误差监督设计的通用技巧——SGCB 的候选精修若加深度辅助监督，应做相对化（Table 5 证明参考点选择值 +0.8 NDS）。
  - inter-channel/inter-keypoint 关系蒸馏保留模态差异只传结构——对 radar→camera 或 camera→radar 跨模态蒸馏直接适用（比逐点模仿更适合模态差异大的场景）。
  - Table 2 的"弱基线增益放大"提醒：跨论文比较必须在同基线强度下做。
- 警告：
  - 该文的时序组件不是其贡献——引用其数字时不可当作时序机制证据。
  - 训练期 LiDAR 依赖与"camera-only 对照背景"定位不同——它是"注入额外模态监督"的路线，正好反衬纯时序路线的独立性主张。

**核验状态**：全部数字本次自 arXiv 2212.13979 PDF（Table 1-5 原表 raw 模式核对）抄录。任务书 ID 错误已更正（2305.17391 → 2212.13979）。

---

## 待扩展候选（未立卡，2026-11 检索记录）

以下 2024-2026 camera-only 时序新作经 arXiv API 检索定位（按提交时间倒序），时间盒内未核验表格，后续如需扩展按此清单起步：
- MambaDETR: Query-based Temporal Modeling using State Space Model for Multi-View 3D Object Detection — arXiv 2411.13628（SSM 做时序 query 建模，与 RSSM 叙事相邻，优先级最高）
- StereoMV2D: A Sparse Temporal Stereo-Enhanced Framework for Robust Multi-View 3D Object Detection — arXiv 2512.17620
- PQR3D: Progressive Query Refinement over Reference-Conditioned Temporal Windows — arXiv 2609.32163
- Map-Det3D: Metric Feed-Forward 3D Reconstruction Prior for Streaming Inputs — arXiv 2608.12179
- BEVStereo++ — arXiv 2304.04185（期刊扩展，结论与 BEVStereo 同构）
- STS — arXiv 2209.10089（SOLOFusion Table 2 已覆盖其数字）

## 核验覆盖与本轮边界

- **核验覆盖率**：10 篇卡片中，所有写出的表格数字（约 90 项）均于本次从 arXiv PDF（pypdf raw/layout 双模式）或 ar5iv HTML 逐表抄录；代码类陈述只写实际读过的文件与行号（StreamPETR streampetr_head.py、BEVFormer transformer.py/encoder.py/detector、SparseBEV sparsebev_transformer.py/sparsebev_sampling.py、BEVDet4D bevdet4d-sttiny.py config）。
- **未核验项清单**：BEVDet4D 仓库训练脚本与论文 [3T,27T] 的间隔范围差异；PETRv2 训练帧间隔；SOLOFusion 官方仓库归属；BEVFormer v2 代码内容；DfM / BEVStereo / TiG-BEV / PETR 代码内容。以上均已如实标注。
- **任务书 ID 更正**：6 个错误 ID 的核实记录见文件头"选篇说明"表格，原始证据为 arxiv.org/abs 页面标题与 arXiv API 双重确认。
- **SKIP 项**：无网络不可达导致的 SKIP；SingleBev/BEVStereo++/STS 按选篇理由主动排除；2024-2026 新作因时间盒列入待扩展。
