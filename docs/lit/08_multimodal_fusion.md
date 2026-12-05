# 08 · 多模态融合（含 lidar）谱系论文卡（7 篇）

> 用途：提炼"融合位置/表示/对齐机制"的通用设计律，映射到 R4Det 的 radar-camera 栈（SGCB 逐 anchor 精修 + CBM 候选级 belief）。
> 覆盖：BEVFusion、TransFusion、CMT、UniTR、IS-Fusion、SparseFusion、HGSFusion（radar-camera）。
> 同族但不在此文件：radar-camera 时序融合见 `02_radar_camera_temporal.md`；camera-only/radar-only 见 06/07；四问比较见 `95_COMPARISON_fusion_wm.md`。
> 2026-11-26 补充：长尾多模态融合与不确定性/校准边界见 `12_long_tail_3d.md`、`14_uncertainty_calibration.md`。
> 核验声明：所有数字均由本轮（2026-11-10）从 arXiv 官方 HTML（7 篇全部有官方 HTML）逐表抄录并注明表号，未转抄二手报告；每张卡片末尾有"核验状态"。代码仅记录本轮实际核查的仓库级信息（未深读源文件，卡片内只写仓库事实，不写行号）。

---

### BEVFusion-MIT（ICRA 2023，GitHub 确认；常被误引为 NeurIPS 2022——NeurIPS 2022 是另一篇同名论文 Liang et al. 2205.13790）— arXiv 2205.13542（ID 已核实：API 返回标题一致）
**一句话定位**：把 camera 与 LiDAR 特征各自转换到统一 BEV 空间后用轻量卷积融合的"范式级"工作——融合位置从点级/查询级挪到共享 BEV，配上 40× 加速的 BEV pooling 工程，证明"在哪融合"比"怎么融合"更基础。

**研究问题**：点级融合（PointPainting/MVP 系）把 camera 特征贴到 LiDAR 点上，32 线 LiDAR 下只有 <5% 的 camera 特征能匹配上点——语义有损，语义导向任务（BEV 分割）几乎失效；LiDAR-to-camera 投影则几何有损。竞争：PointPainting/MVP/TransFusion（query 级）/FUTR3D。论文的核心提问："Is LiDAR space the right place to perform sensor fusion?"

**方法（机制细节）**：
- 融合表示：camera 与 LiDAR 各自独立编码（Swin-T + FPN 图像路 / VoxelNet 点云路），camera 经 LSS 式显式深度分布 lift 到 BEV，LiDAR 压高维到 BEV——**统一 BEV 是唯一融合点**，融合本身只是 BEV feature 上接一个"few residual blocks"的全卷积 BEV encoder（作用是补偿两种模态因深度不准产生的**局部空间错位**），没有注意力、没有 query。
- 效率工程：camera-to-BEV 的 BEV pooling 占模型 80%+ 运行时（>500ms @RTX3090，模型其余部分仅 ~100ms）。优化两步：① precompute——相机内外参固定后，把每个 camera feature 点的 3D 坐标与 BEV grid 索引离线算好并按 grid 排序缓存，grid association 17ms→4ms；② interval reduction——专用 GPU kernel 每个 BEV grid 一个线程直接算区间和，去掉 prefix-sum 树归约，聚合 500ms→2ms。合计 500ms→12ms（40×）。
- 规模事实：N=6 相机、(H,W)=(32,88)、深度 [1,60]m 步长 0.5m 时，每帧产生 ~2M 个 camera feature 点（比 LiDAR 点云密两个数量级）——这是"camera 语义密度不该被点级投影丢弃"的量化依据。
- 任务头：检测头沿用 CenterPoint 式 center heatmap + 回归；分割头每类二值分割。任务无关性靠 BEV 空间承接。

**实验设置**：nuScenes（val+test）与 Waymo；Swin-T 图像 + VoxelNet 点云；256×704 图像、0.075m（检测）/0.1m（分割）体素；单模型无 TTA。指标 nuScenes mAP/NDS 与 Waymo mAP/mAPH、mIoU、MACs、RTX3090 实测延迟。

**主要结论（数字+表号）**：
- nuScenes（Table I）：BEVFusion test 70.2/72.9、val 68.5/71.4，253.2 GMACs / 119.2ms；TransFusion test 68.9/71.6、val 67.5/71.3，485.8 GMACs / 156.6ms；FUTR3D val 64.5/68.3；MVP test 66.4/70.5。**camera-only 8.4 FPS**。
- Waymo（Table II）：BEVFusion（3 帧+TTA）mAP/L2 80.8、mAPH/L2 79.5，超过一众 ensemble 方法。
- BEV 分割（Table III）：C+L 62.7 mIoU vs MVP 49.0 / PointPainting 49.1（+13.6）；camera-only BEVFusion 56.6 反超 LiDAR-only CenterPoint 48.6——与检测任务上 camera 落后 LiDAR ~20 mAP（Table I）正好相反。
- 鲁棒性（Table IV）：雨天检测 mAP 69.9 vs CenterPoint 59.2（+10.7）；夜间检测 42.8 vs 35.4（+7.4）；夜间分割 mIoU 43.6（+12.8，大于白天的 +5.7）。
- 稀疏 LiDAR（Fig 4c）：1-beam LiDAR 下 BEVFusion 比 MVP 高 ~12%；MVP 退化到 35.8 NDS（它依赖 LiDAR-only 检测器本身可用）。

**消融要点**：本版无逐模块消融表（该论文版式的核心证据在跨模态对照：camera-only vs LiDAR-only 在检测/分割两个任务上的"优势反转"），没证明的：融合算子（concat vs add vs attention）对比、camera 分支深度的敏感度——这些被后续工作（TransFusion Table 7、IS-Fusion Table 3）补齐。

**假设与局限**：论文自述：可从更准深度（BEVDepth 式 GT 深度监督）进一步受益，留给未来（§III-C 后）。隐含假设：① LiDAR 必须存在且够强（BEV 融合是"以强模态为主干、弱模态补语义/几何"，两支都单独可用是鲁棒性的来源）；② 相机标定固定（BEV pooling precompute 依赖此假设，标定漂移需重算）；③ BEV 输出空间适配所有任务——对非 BEV 输出任务（如近场 3D 精细形状）并不自然。

**代码**：github.com/mit-han-lab/bevfusion（3234★，Apache-2.0，pushed 2024-07-31；README 实读：明确写 "BEVFusion is accepted to ICRA 2023!"， venue 以此为准）。关键模块（未逐行深读）：相机路 view transformer 与 BEV pooling CUDA kernel。

**对 R4Det 的可用点与警告**：
- 可用（设计律 D1）："统一空间后轻量卷积融合"适用于 radar-camera——radar BEV 与 camera-BEV 在同一 BEV 空间做 concat+conv 是被 two-behavior 大规模验证的最廉价融合位置；R4Det 现有 radar-camera 融合若为 heavy attention，可引用 BEVFusion 证明轻量卷积 + 局部错位补偿即可拿到主增益，注意力是锦上添花。
- 可用：Table IV 的雨天/夜间分箱是"弱观测分层评估"的融合侧原型（B 报告 3.3-5 的 SGDet3D++ 分箱同族），可引用其 +10.7（雨）/+7.4（夜）说明融合收益集中在弱观测区间——与本项目"弱观测分层"协议同构。
- 警告：BEVFusion 的"5% 匹配率"论证针对 LiDAR-32 线；radar 点更稀疏（每目标个位数点），camera-to-radar 点级投影的损失比 LiDAR 更极端——这为"radar-camera 不走点级装饰、走 BEV/候选级"提供了比原文更强的论据，但不能直接搬它的数字。
- 警告：其延迟数字（119.2ms）是检测任务的；BEV pooling precompute 假设标定静态，车载 radar-camera 若在线重标定则此优化失效。

**核验状态**：全部数字本轮抄自 2205.13542 官方 HTML（Table I-IV、Fig 3-4）；venue（ICRA 2023）经 GitHub README 实读确认；"NeurIPS 2022"属另一篇 BEVFusion（Liang et al. 2205.13790，本轮 API 核实其标题 "BEVFusion: A Simple and Robust LiDAR-Camera Fusion Framework"）——两篇同名论文引用时必须区分。无出入项。

---

### TransFusion（CVPR 2022）— arXiv 2203.11496（ID 已核实：API 返回标题一致）
**一句话定位**：LiDAR query 先行、camera 后行软融合的两阶段 transformer 检测头——用 SMCA（投影 2D 中心的环形高斯掩码调制 cross-attention）实现"软关联"，证明**融合位置在 query 级 + 候选先由强模态生成**是兼顾性能与鲁棒性的结构。

**研究问题**：点级融合两宗罪：① 硬关联（标定矩阵投影）浪费稀疏点之间的密集图像语义，且对传感器错位极敏感；② 逐点 concat 不评估图像质量，弱光图像直接污染点云特征。竞争：PointPainting/PointAugmenting（点级）、MV3D/AVOD（proposal 级）。核心主张：从 hard-association 到 soft-association。

**方法（机制细节）**：
- 检测头 = 两个 transformer decoder 层串联：第 1 层从 LiDAR BEV 特征生成初始框（query 初始化见下）；第 2 层把 query 与图像特征做 cross-attention 融合再精修。
- **Query 初始化（第一层）**：input-dependent——对 LiDAR BEV 特征预测 K 类 center heatmap，取全部类 top-N 局部极大值（8-连通邻域去重）作为 query 位置与特征；category-aware——把选中候选的类别 one-hot 线性投影成 d 维 embedding 加进 query feature。目的：初始框已在目标中心附近，免去 DETR 系多层 decoder 的"query 漫游"。
- **融合（第二层）**：保留全部多视角图像特征作 memory bank（不投影、不稀疏化），用 query→image 的 cross-attention 软取特征；**SMCA**：按第一层预测框投影到图像平面的 2D 中心与最小外接圆半径 r，构造 CenterNet 式 2D 高斯权重 M，逐 head 乘上 attention map——空间先验由"候选自身的预测几何"给出，而不是由标定投影硬绑定点-像素。标定矩阵只用于选 query 落在哪个相机、及投影中心，投影不准时 attention 自适应地在附近找。
- 图像引导 query 初始化：多视角图像特征沿高度轴 collapse（利用"每个图像列至多一个物体"的几何），与 LiDAR BEV 做 cross-attention 得 F_LC，其 heatmap 与 LiDAR-only heatmap 相加后选 query——补 LiDAR 漏检（小目标/稀疏点）。
- 损失：匈牙利匹配，匹配代价 = cls BCE + L1（归一化 BEV 中心）+ IoU loss（式 1）；heatmap 用 CenterPoint penalty-reduced focal。两层 decoder 各带辅助监督。
- 训练（两阶段）：阶段 1 只训 LiDAR 路（3D backbone + 第一层 decoder + FFN）20 epochs（nuScenes，含 copy-paste 但最后 5 epochs 关闭）；阶段 2 冻结 LiDAR 路，训融合 + 图像引导初始化 6 epochs。2D backbone（DLA34，CenterNet 预训练）全程冻结；图像 448×800（与 896×1600 几乎同性能，§实现细节）。

**实验设置**：nuScenes 700/150/150 + Waymo（798/202）；VoxelNet 0.075m（nuScenes）/0.1m（Waymo）；无 TTA/ensemble；transFusion-L（单帧 LiDAR）与 TransFusion-LC 双报。

**主要结论（数字+表号）**：
- nuScenes test（Table 1）：TransFusion-L 65.5/70.2 → TransFusion-LC 68.9/71.7（融合 **+3.4 mAP/+1.5 NDS**）；TransFusion-L 超 LiDAR-only SOTA +5.2 mAP。
- Waymo L2 mAPH（Table 2）：融合对 Ped +0.3 / Cyclist +1.5，Vehicle 持平——Waymo 点云更密，图像增益小（论文归因：初始框已准 + 语义任务粗粒度）。
- 跟踪（Table 3）：AMOTA 71.8 vs CenterPoint 63.8（同跟踪器，检测换 TransFusion）。
- 夜间/白天（Table 4）：TransFusion-L 49.2（夜）/60.3（昼）；+CC（逐点 concat）夜 +0.2、昼 +3.1；+PA（PointAugmenting 式）夜 +1.8、昼 +4.0；TransFusion **夜 +6.0、昼 +5.4**——弱光下软关联优势最大。
- 丢图（Table 5）：随机丢 0/1/3/6 张图：CC 63.3→39.5（-23.8）；PA 64.2→47.0（-17.2）；TransFusion 65.6→61.7（**-3.9**）。
- 标定错位：平移误差 1m 时 TransFusion -0.49% vs PA -2.33% / CC -2.85%（Fig 5，正文数字）。
- BEV 距离分箱（Table 8）：<30m +5.1、30-50m +7.4、>50m +8.4——**融合增益随距离单调增**（LiDAR 越稀疏图像越有用）。

**消融要点**：Table 6（query 初始化）：input-dependent+category-aware 1 层 12ep = 60.0/66.8；去掉 category-aware 54.3/63.9；**换回可学习 query（input-independent）1 层仅 33.8 NDS**，加到 3 层 36 epochs 也只 46.9/57.8（比 TransFusion-L 低 9.0 NDS）——"候选从强模态的 heatmap 初始化"是整个结构成立的前提。Table 7（融合组件）：w/o Fusion 61.6 → w/o Guide 64.8 → full 65.6（融合 +4.8 mAP、图像引导初始化 +0.8 mAP；**正文声称 guide "+1.6%"，与表内 65.6−64.8=+0.8 不符，以表为准**）。同表对比融合方式：CC 63.3、PA 64.2、TransFusion 65.6，且 TransFusion 参数最少（9.47+18.34M vs PA 13.9+18.34M）。没证明的：SMCA σ 带宽的敏感度；两阶段 vs 联合训练的等价性（只给了"两阶段更好"的经验陈述）。

**假设与局限**：论文自述：Waymo 上融合增益有限（点密）；只做了 LiDAR→camera 方向。隐含假设：① 第一层 heatmap 有高召回（作者自认"point cloud 更稀疏时图像引导初始化会更有用"）；② camera 特征虽劣化时 attention 能"自适应丢弃"——其证据是丢图实验，但对"图像系统性偏差（如夜视偏色）"未验证；③ 两阶段训练假设 LiDAR 路收敛后再融合最优。

**代码**：github.com/XuyangBai/TransFusion（781★，Apache-2.0，pushed 2023-03-31，本轮 API 核查；源文件未深读）。

**对 R4Det 的可用点与警告**：
- 可用（设计律 D2，与 SGCB 最直接同构）：**"候选由强模态 heatmap 初始化 + 弱模态软融合精修"**正是 SGCB"逐 anchor 精修"的融合版——radar 侧候选（当前帧 anchor/候选框）作为 query，camera 特征作为 memory bank，SMCA 式空间先验（投影中心高斯门）与 CBM 候选级读出的"候选位置先验"完全对应；Table 6 的 33.8→66.8 NDS 说明**候选初始化质量 >> decoder 层数**，支持 SGCB 把资源花在候选质量而非堆层数。
- 可用：Table 4/5/8 的三组鲁棒性实验（夜间/丢图/错位/距离分箱）是"融合收益集中在弱观测+远距离"的证据链，可直接化入论文 Analysis；-3.9（丢 6 图）证明"弱模态失效不毁系统"需要第二层可跳过（LiDAR-only 通路保底）——CBM 若接 camera 特征应保留 radar-only 精修通路。
- 警告：TransFusion 的"强模态"是 LiDAR；radar-camera 里 radar 是弱模态，**radar heatmap 单独做 query 初始化召回可能不足**（radar 回波纯度问题，B 报告 SGDet3D++ 29.95% 起点）——若照搬，图像引导初始化（其 +0.8 mAP 组件）在 radar 语境下反而是必要组件而非可选。
- 警告：其增益前提是 camera 分支冻结+两阶段训练；端到端联合训练时 camera 梯度会改变图像特征分布，SMCA 的稳健性论证（标定错位实验）未在联合训练下复核。

**核验状态**：全部数字本轮抄自 2203.11496 官方 ar5iv/PDF 文本（Table 1-8、Fig 5）；Table 7 正文 "+1.6%" 与表格 +0.8 的出入已如实标注；B 报告未引用本文，无交叉核对项。

---

### CMT（ICCV 2023）— arXiv 2301.01283（ID 已核实：API 返回标题一致）
**一句话定位**：把 3D 坐标隐式编码进 image/point tokens 的端到端 DETR 式多模态检测器——无显式投影、无 view transformation，模态对齐全靠"每模态 token 的 3D 位置编码 + query 的双模态位置编码"，并用 masked-modal training 把单模态失效场景变成训练分布的一部分。

**研究问题**：BEVFusion 系要显式 BEV 变换、TransFusion 系两阶段——"真正的端到端多模态管线"是否可能；且多模态模型普遍在单模态失效时崩溃（TransFusion camera-miss 直接 None）。竞争：BEVFusion/TransFusion/DeepInteraction/FUTR3D。

**方法（机制细节）**：
- **Coordinates Encoding Module（CEM）**：对图像 token，每个像素映射为相机 frustum 内 d 个 3D 点（K⁻¹·(u·d_k,v·d_k,d_k)），经 T_c→L 变换到 LiDAR 坐标系，点集过 MLP 得 image PE（式 2-3）；对点云 BEV token，每个 BEV 格子沿 z 采样（实现里只采 1 个点，等价 BEV 2D 坐标编码）得 PC PE（式 4-5）。**两模态 token 被加进各自特征后，天然处于同一 3D 坐标语义下**——对齐不需要采样或投影操作。
- **Position-guided query**：n 个 anchor 点从 RoI [-54,54]×[-54,54]×[-5,3] 均匀采样，投影到 BEV 平面与图像平面，分别经 ψ_pc/ψ_im 编码后相加（式 7）作为 query PE——query 同时"知道"自己在两个模态里的位置。
- Decoder：标准 DETR 式 6 层，query 与**混合**的多模态 token 直接 cross-attention（单流，不分先后），FFN 出框。损失 = focal + L1（DETR3D 权重 ω1=2.0/ω2=0.25）。
- **Point-based query denoising（PQD）**：DN-DETR 式，但只做 center shifting 噪声（3D 框尺寸噪声不重要），加进训练。
- **Masked-modal training**：训练时以 η1=0.25 概率只用 camera、η2=0.25 概率只用 LiDAR、其余 50% 双模态——推理时单模态/双模态均可，无需改权重。单相机丢失测试也覆盖。

**实验设置**：nuScenes（9 帧 sweep 聚合）+ Argoverse2（6 epochs）；R50/R101/V2-99 图像 + VoxelNet/PointPillars 点云；256 维、6 层 decoder、voxel 0.075、图像 1600×640；20 epochs CBGS，AdamW 1e-4 cyclic，bs16@8×A100；GT sample 增广前 15 epochs。

**主要结论（数字+表号）**：
- nuScenes test（Table 1）：CMT 74.1 NDS / 72.0 mAP（当时单模型 SOTA）；CMT-L 70.1/65.3；CMT-C 48.1/42.9。**融合增益 +4.0 NDS/+6.7 mAP**；对比 TransFusion-LC 相对其 L 只有 +1.5/+3.4——端到端单流使图像贡献变大（论文 §4.3 归因）。BEVFusion 72.9/70.2、DeepInteration 73.4/70.8 为对照。
- nuScenes val（Table 2）：CMT 72.9/70.3 vs BEVFusion 71.4/68.5（+1.8 mAP）。
- **模态失效（Table 3，val）**：vanilla 训练：双模态 0.726/0.691，only-LiDAR 0.603/0.487，only-Cams 0.073/**0.000**（完全崩）；masked-modal 训练：双模态 0.729/0.703（不掉），only-LiDAR 0.681/0.617（+7.8% NDS），only-Cams 0.447/0.383（+37.4%）。
- 跨方法失效对照（Table 4，BEVFusion 用 masked-modal 重训）：TransFusion only-Cams=无法工作（两阶段依赖 LiDAR 查询）；BEVFusion* only-Cams 0.40/0.32、only-L 0.68/0.63；CMT 0.45/0.38、0.68/0.62。
- Argoverse2（Table 5）：CMT AP 0.361/CDS 0.278 vs FSF 0.332/0.255。
- 单相机丢失：平均 -0.7% NDS，前/后相机最关键（-1.1%/-0.8%）。

**消融要点**（Table 6，全部 20 epochs 无 CBGS）：(a) query PE：双 PE 0.669/0.641；只有 Im PE 0.595/0.554（**去掉 PC PE -7.4 NDS/-8.7 mAP**）；只有 PC PE 0.665/0.626（去掉 Im PE 仅 -0.4/-1.5）——query 的 LiDAR 侧位置编码是主承载，图像 PE 是次要修正。(b) PQD：无 0.626/0.584 → 有 0.669/0.641（**+4.3 NDS/+5.7 mAP**，与 DINO/Sparse4Dv3 的 DN 家族结论一致）。(c) voxel 0.075/0.1/0.125：0.669/0.671/0.655（0.1 已够）。(d) 图像 backbone R50/R101/V2-99：0.658/0.664/0.669。(e) 图像 800×320→1600×640：+1.5 NDS/+3.2 mAP（小目标为主）。(f) 点云 backbone：PointPillars 0.628/0.598 vs VoxelNet 0.669/0.641（+4.1 NDS）。没证明的：CEM 的深度采样点数 d 的敏感度；masked-modal 比例 (η1,η2) 的扫描（只用了 0.25/0.25）。

**假设与局限**：论文自述：推理速度与部署未优化（Fig 2 自测 latency 与 BEVFusion 同口径）；无对时间维度处理（单帧）。隐含假设：① 标定矩阵静态可用（CEM 需要 T_c→L）；② 两模态特征维度一致（256）直接相加可行——模态间尺度差异靠 LN 归一隐式吸收；③ masked-modal 训练不损害全模态上限（Table 3 显示 0.726→0.729 反而微升，但样本量与随机性未报方差）。

**代码**：github.com/junjie18/CMT（420★，license NOASSERTION（自定义条款），pushed 2023-10-07，本轮 API 核查；源文件未深读）。

**对 R4Det 的可用点与警告**：
- 可用（设计律 D3）：radar 侧的"BEV 坐标直接编码"（CMT PC PE）与 camera 侧"frustum 点集编码"配对，是 radar-camera 不经显式投影的对齐方案；其 Table 6(a) 的不对称结论（query 的 radar 侧编码承载主信息）暗示在 radar-camera 里**候选 query 的 radar 侧几何编码（距离/角度/多普勒）应为主、camera 侧为辅**——可对照 SGCB 读出层做单变量验证。
- 可用：masked-modal training（0.25/0.25/0.5）是雷达丢帧/相机弱光场景的现成训练策略——R4Det 的弱观测分层评估若发现"radar 缺失帧 AP 崩"，CMT 提供了被验证的修复路径且成本只是数据采样策略（Table 3：only-Cams 从 0.000 修复到 0.447）。
- 可用：PQD +4.3 NDS 再证 DN 家族收益（B 报告 P7 精修链），radar-camera 栈引入 DN 时用 center shifting 而非全维噪声即可。
- 警告：CMT 是纯 camera+LiDAR，radar 点更稀疏——"frustum 点集编码"用于 radar 时深度 d 的采样密度无先例；且其单模态鲁棒性主张依赖"两模态各自都能单独检测"（CMT-C 48.1 NDS），radar-only 若太弱（VoD 上 radar-only 47.7 EAA，HGSFusion Table 3），masked-modal 的 camera-only 兜底值会低得多。
- 警告：CMT-L 70.1 NDS 接近 SOTA 的 LiDAR-only 基线来自 9 帧 sweep 聚合 + CBGS + 大图像——与 KITTI 口径（R4Det）设置差异大，数字不可横向移植。

**核验状态**：全部数字本轮抄自 2301.01283 官方 HTML（Table 1-6 与 §4.4 正文）；B 报告未覆盖本文，无交叉核对项。

---

### UniTR（ICCV 2023）— arXiv 2308.07732（ID 已核实：API 返回标题一致；任务书若按 NeurIPS 理解需修正——arXiv comment 明确 "Accepted by ICCV2023"）
**一句话定位**：模态无关 backbone 范式——两模态 token 并行进**共享权重**的 DSVT 窗口注意力块，再交替用 2D 图像空间 / 3D 几何空间两种邻域结构做跨模态交互；证明"权重共享并行 + 两种融合空间的互补性"两个设计律。

**研究问题**：模态专用编码器串行慢；任何单一融合空间都丢信息（2D 语义稠密 / 3D 几何稀疏）。竞争：BEVFusion（BEV 单空间融合）、TransFusion（query 两阶段）。

**方法（机制细节）**：
- Tokenizer：DVFE 动态体素化（检测 (0.3,0.3,8m)）出点云 token；image patch tokenizer 8× 下采样出 32×88 图像 token。
- **Intra-modal 块**（1 个）：两模态各自按自己的空间做 DSVT dynamic set partition（LiDAR 3D 窗口 / 图像单视角 2D 窗口），**MHSA 权重跨模态共享**，并行执行。
- **Inter-modal 块**（3 个，交替 2D/3D）：① 2D 空间——LiDAR token 投影到图像平面（取首个命中视角），与图像 token 混合做 DSVT 2D partition 后同窗注意力；② 3D 空间——图像 token 用**免学习的预计算投影**赋深度：预生成伪 3D 网格点投到像平面，每个图像 token 取最近伪点的深度 unproject 回 3D，并加 2D 距离的 MLP offset 特征（式 9-10），然后与 LiDAR token 做 3D partition 混合注意力。块配置 {intra, inter2D, inter2D, inter3D}。
- 检测头沿用 BEVFusion 的 BEV encoder + 头（UniTR 只换编码器，去掉冗余 late fusion）；一步端到端训练（无两阶段预训练），对齐的多模态数据增广。
- 变体：+LSS BEV fusion（额外一次 LSS 投影拼接进 BEV unifier）为增强版。

**实验设置**：nuScenes；8×A100 AdamW；检测用 BEVFusion 框架的日程；分割用 BEVFusion 协议；A100 实测延迟；无 TTA。

**主要结论（数字+表号）**：
- 检测（Table 1 正文摘要）：UniTR val 73.1 NDS/70.0 mAP、test 74.1/72.2；+LSS 变体 val 73.3/70.5、test 74.5/72.5；延迟 88.7ms（TensorRT 50.2ms，~20Hz）；超 BEVFusion +1.7/+1.2 NDS。
- 分割（Table 2）：C+L 73.2 mIoU（+LSS 74.7）vs BEVFusion 62.7（**+10.5/+12.0**）；**UniTR 的 LiDAR-only 变体 71.2 mIoU** 也超所有 C+L 融合基线——语义任务上"强图像编码器"的价值超过融合本身。
- **2D/3D 融合互补（Table 3）**：LiDAR-only 70.5/65.9 → 只 3D 空间融合 72.0/68.5 → 只 2D 空间融合 72.5/69.0 → 双空间 73.1/70.0 → +BEV LSS 73.3/70.5。两个融合空间单独都 +1.5~2.0 NDS、叠加再 +0.6。
- **并行 vs 串行（Table 4）**：C-only 28ms/36.2 NDS；L-only 26ms/70.5；串行 C+L 51ms/72.2；**并行共享权重 33ms/72.4**（+0.2 NDS、-18ms）。
- 相机失效（Table 5）：Clean 70.5/73.3；Missing-F 68.5/72.4；Preserve-F 66.5/71.2；Stuck 68.1/71.8——各失效模式下全面高于 TransFusion/BEVFusion 同行。
- LiDAR 退化（Table 6，object failure）：无增广 LiDAR 31.3 mAP → BEVFusion 40.2、UniTR 38.3；**加增广后 BEVFusion 54.0 vs UniTR 60.2（+28.9 vs BEVFusion +22.7）**——统一表征对稀疏退化更受益。
- 块配置：Inter→Intra（浅层先融合）差、3D→2D（最后块在 2D）略差——**最后一块应在 3D**（§5.4 归因：检测输出在 3D）。

**消融要点**：Table 3/4 是本文核心消融；没证明的：inter-modal 块数的扫描（固定 3）；共享权重 vs 独立权重在"模态量级悬殊"（如 radar vs camera，点数差 100×）时的稳定性——共享 MHSA 对 token 数悬殊的模态是否被大模态淹没未讨论。

**假设与局限**：论文自述：图像 tokenizer 8× 下采样在 1600×900 长焦相机下信息损失；camera FOV 外无图像 token（LiDAR-only 兜底）。隐含假设：① 两模态 token 频率/量级可比（camera patch ~16.9k 个 vs LiDAR token 数千——共享 set partition 参数隐含两模态局部结构相似）；② 预计算伪点深度对动态相机配置稳定。

**代码**：github.com/Haiyang-W/UniTR（362★，Apache-2.0，pushed 2024-09-04，本轮 API 核查；源文件未深读）。

**对 R4Det 的可用点与警告**：
- 可用（设计律 D4）：**2D 语义空间与 3D 几何空间的双重融合互补（+1.5~2.0 NDS 各自、叠加 +2.6）**是融合位置选择的最干净消融证据——R4Det 的 camera 特征若只在 BEV/radar 坐标里被消费一次，可测试"图像透视空间读出 + BEV 空间读出"双路（与 B 报告 Horizon3D 双路互补 +1.1 mAP 互证）。
- 可用：共享权重并行 intra-modal（+0.2 NDS、18ms 减）说明 radar-camera 若各自独立 backbone，可尝试共享注意力块——但见警告①。
- 可用：Table 6 稀疏退化下的增广收益（UniTR +28.9 vs BEVFusion +22.7）——统一表征对"模态质量退化"更稳健，与 CBM"弱观测下 belief 更有用"的假设同向。
- 警告：UniTR 是 camera-LiDAR；radar 点数比 LiDAR 稀 2-3 个数量级，DSVT 窗口 partition 在 radar 上会出现大量近空窗口——共享 partition 超参（窗口大小 τ）需要按模态分别调，原文的"模态无关"主张对 radar 未验证。
- 警告：其 LiDAR-only 变体在分割上 71.2 mIoU 的启示（强编码器 > 融合）不可直接用于检测——检测的 Table 3 显示融合本身 +2.6 NDS 不可替代。

**核验状态**：全部数字本轮抄自 2308.07732 官方 HTML（Table 1-6 与 §5.4）；venue（ICCV 2023）按 arXiv comment；B 报告未覆盖本文，无交叉核对项。

---

### IS-Fusion（CVPR 2024）— arXiv 2403.15241（ID 已核实：API 返回标题一致；任务书若按 NeurIPS 2024 理解需修正）
**一句话定位**：在 BEV 场景级融合之外显式加一条"instance 级融合"支路（heatmap 选 top-K 候选→实例间 self-attn→deformable 聚合局部多模态上下文→instance-to-scene cross-attn 写回 BEV），证明 instance-scene 协同优于纯场景级融合——与 CBM 候选级机制最同构的融合论文。

**研究问题**：BEV 场景级融合把前景/背景同等对待：BEV 中实例占比极小（前景-背景严重失衡）、实例尺寸小、点云上下文稀疏，场景级融合抓不住实例局部上下文；纯 object 级方法（ObjectFusion 系）又缺与场景的协同。竞争：BEVFusion/CMT/SparseFusion/DeepInteraction。

**方法（机制细节）**：
- 输入编码：VoxelNet（0.075m）出 LiDAR BEV 特征 B_P；Swin-T（384×1056，nuImages 预训练）出多视角 PV 特征 F_I。
- **HSF（Hierarchical Scene Fusion）**：① Point-to-Grid transformer——pillar 内 ≤L=20 个点投影到图像取特征（双线性插值），pillar 内点间做 MSA 后 max-pool 成 grid 特征，赋给图像 BEV 特征 B_I；B_I 与 B_P concat 后 3×3 conv 出 B_F（式 4-6）——点-网格粒度融合，且 pillar 内点互看隐式抵抗标定噪声；② Grid-to-Region transformer——M=6 网格组成 region 内 inter-grid attention + shifted-window inter-region attention（Swin 式），出增强 BEV（式 7-8）。
- **IGF（Instance-Guided Fusion）**：① 候选选择——在增强 BEV 上跑 centerness heatmap 头（训练时每个 GT 的 3D 中心投影为 2D 高斯目标，focal loss），推理取 top-K=200 候选，线性层嵌入成实例特征；② 上下文聚合——实例间 self-attention（建模"行人群/路侧车队"共现），再对每个实例用 deformable attention（D=16 采样点）从 3×3 conv 后的 B_F 聚局部多模态上下文（式 12-13）；③ Instance-to-Scene——把聚合后的实例特征作为 key/value，BEV 每个 grid 作为 query 做 cross-attention（式 14），写回 BEV 得最终特征——**实例信息回流场景表征**。
- 检测头：TransFusion 式 transformer decoder（top 200 框），匈牙利匹配 + focal + L1。10 epochs 端到端 AdamW 1e-3 once-cycle、CBGS、AutoAlignV2 跨模态增广。

**实验设置**：nuScenes；BEV 180×180；pillar (0.6,0.6,8m)；无 TTA 单模型为主（† 为 TTA+ensemble）；对比组统一图像 encoder 口径报 FPS。

**主要结论（数字+表号）**：
- nuScenes test（Table 1）：IS-Fusion 73.0 mAP/75.2 NDS；† 76.5/77.4（新 SOTA）；对比 SparseFusion 72.0/73.8、CMT 72.0/74.1、TransFusion-LC 68.9/71.7、BEVFusion 69.2/71.8。对 TransFusion-L 基线 +7.5 mAP/+5.0 NDS。
- nuScenes val（Table 2）：IS-Fusion 72.8/74.0 @3.2 FPS vs CMT 70.3/72.9 @3.8、SparseFusion 71.0/73.1 @5.3、BEVFusion 68.5/71.4 @4.2、DeepInteraction 69.9/72.6。
- **组件消融（Table 3）**：Baseline-L（TransFusion-L 复现）65.4/70.1 → Baseline-LC（点特征搬图像特征成图像 BEV，与 B_P conv 融合）69.4/71.6（**朴素 BEV 融合 +4.0 mAP/+1.5 NDS**）→ +HSF 71.6/73.2（+2.2/+1.6）→ +IGF 70.9/72.8（+1.5/+1.2，单独优于 HSF 单独）→ 全量 72.8/74.0（HSF+IGF 协同再 +1.2/+1.2）。
- HSF 分解（Table 4b）：P2G +0.5 mAP；G2R +1.8 mAP——**大感受野的网格/区域级注意力比点级采样更重要**。
- IGF 超参（Table 4c）：K=64,D=16 69.8/72.0；**K=200,D=16 70.9/72.8**；K=200,D=32 70.6/72.7；K=300,D=16 70.4/72.5——候选数与采样邻域均饱和，收益不靠加大。

**消融要点**：Table 3 的 (b)-(d) 对照证明了"instance 级融合贡献（+1.5 mAP）与 scene 级（+2.2 mAP）互补且部分独立"；没证明的：IGF 在没有 HSF 时的表现（(d) 行是 Baseline-LC+IGF，未在 full-HSF 上单独去 IGF 做等价对照——(e) 与 (c)/(d) 的差值不是严格可加的）；IGF 写回（I2S）与仅用实例头输出（不写回）的对比。

**假设与局限**：论文自述：仅 nuScenes 验证；对超大场景/远距离未系统分析。隐含假设：① centerness heatmap 质量足够选出真候选（与 TransFusion Table 6 同一前提）；② 实例间 self-attention 的"共现先验"（行人群等）在数据分布外可能失效；③ K=200 候选预算与 nuScenes 密度匹配，KITTI 稀疏场景下预算-收益曲线未验证。

**代码**：github.com/yinjunbo/IS-Fusion（220★，Apache-2.0，pushed 2024-08-10，本轮 API 核查；源文件未深读）。

**对 R4Det 的可用点与警告**：
- 可用（设计律 D5，对 CBM 最关键）：IGF 是"候选级特征聚合 + 写回共享表征"的融合文献实例——CBM 的候选级 belief 若只用于精修头输出而不写回/影响共享表征，等于只用了 IGF 的前半段；文献支持"写回"这一步的存在价值（Table 3 (e)-(d) +1.9 mAP 是 HSF+IGF 的协同差值）。
- 可用：Table 4c 的 K/D 饱和（200/16 后不再涨）为 CBM 候选预算选择提供先验：候选收益在百级饱和，靠加预算买收益无效——与 B 报告"记忆容量 vs 机制收益要解耦"（SGDet3D++ 同容量对照）一致。
- 可用：G2R>P2G（+1.8 vs +0.5 mAP）支持"扩大感受野比细化点级对齐更划算"——R4Det 若在 radar 稀疏点级对齐上收益递减，优先扩感受野。
- 警告：IS-Fusion 的 instance 候选来自融合后的 BEV（多模态已汇合），而 SGCB/CBM 的候选来自 radar 单模态或早期特征——候选质量前提不同，IGF 的 +1.5 mAP 不能外推为"radar 候选上做实例级融合同样 +1.5"。
- 警告：全量模型端到端 10 epochs 训练在 64×GPU 级配置下完成（论文未明说 GPU 数，但 CBGS+大分辨率），KITTI 小数据复现该配置的方差未验证。

**核验状态**：全部数字本轮抄自 2403.15241 官方 HTML（Table 1-4）；venue（CVPR 2024）按 arXiv comment；B 报告未覆盖本文，无交叉核对项。

---

### SparseFusion（ICCV 2023）— arXiv 2304.14340（ID 已核实：API 返回标题一致）
**一句话定位**：两模态各跑独立单层检测器出稀疏实例候选 → camera 候选"解耦表示"投影到 LiDAR 空间 → 单层 self-attention 融合——唯一的 Sparse+Sparse→Sparse 范式，证明**候选级融合 + 先补各模态短板（cross-modality transfer）**两个设计律。

**研究问题**：dense 表示对检测任务冗余且噪声大（生成 BEV 要 500ms）；现有稀疏方法（TransFusion/UVTR/DeepInteraction/CMT）query 从 dense 特征里交互，跨模态分布差大，要叠很多层 decoder。核心观察：同一场景的图像与点云"包含同一批实例"——直接在实例级融合。

**方法（机制细节）**：
- **候选获取（并行两支）**：LiDAR 支 = TransFusion-L 单 decoder 层（heatmap 初始化 200 query × cross-attn BEV）出实例特征与框；camera 支 = deformable-DETR 扩 3D 框回归头、每视角独立 1 层 decoder（200 query）。NL=NC=200，融合层最多 400 框。
- **视角变换（Transformation）**：camera 候选是高维特征，直接坐标变换不可行——解耦：先用 camera 头回归 3D 框 b^P，投影到 LiDAR 坐标得 b^L，MLP g 编码成 box embedding；相机参数（R,t,K 展平）经 MLP m 得 camera embedding，与原实例特征相乘（保留视角无关信息、丢视角相关信息）经 h 编码；q_C^L = g(b^L) + h(q_C^P·m(R,t,K))（式 1），再过 self-attention 聚合多相机。
- **候选融合**：两支候选各经可学习投影 f_L/f_C 后 concat 成 Q_LC（式 2），一层 **self-attention** 融合——直觉：各模态检测器已编码各自优势信息，self-attention 负责跨实例、跨模态聚合，输出直接分类回归。
- **Cross-modality transfer（负迁移抑制，融合前施加）**：几何 transfer（LiDAR→camera）：点云投影成稀疏多视角深度图，编码后 concat 进图像特征——补 camera 无深度；语义 transfer（camera→LiDAR）：点投图像 max-pool 多尺度特征加进 BEV，作为 query 与多尺度图像特征 deformable attention 后替换原 query 初始化——补 LiDAR 无语义。
- 损失：L_init（两支 heatmap 的 Gaussian focal）+ γ·L_detect^camera + L_detect^trans + L_detect^LiDAR + L_detect^fusion（各自匈牙利匹配）；α=0.1, β=1, γ=1。
- 训练两阶段：先训 TransFusion-L 20 epochs（初始化 LiDAR 支并冻结）→ 全框架 6 epochs；隐藏维 128（backbone 外）；R50 用 Mask R-CNN nuImages 权重；800×448；CBGS；4×A6000 bs16。

**实验设置**：nuScenes（val/test，无 TTA）；消融用 1/5 训练集训、全 val 评。

**主要结论（数字+表号）**：
- 主表（Table 2）：val 72.8 NDS/70.4 mAP、test 73.8/72.0（当时双 SOTA）；对 TransFusion-L（70.1/65.1）融合 **+3.6 NDS/+6.3 mAP（test）**；DeepInteraction val 72.6/69.9、BEVFusion(val) 71.4/68.5、BEVFusion(Liang) 72.1/69.6。
- 分解（Table 3）：LiDAR 支+semantic transfer 71.8/68.4（**单模态支路比 TransFusion-L 基线 +1.7 NDS/+3.3 mAP**——语义 transfer 本身就值 3 个点）；camera 支+geometric transfer 43.5/40.6（PETR-R50 6 层仅 38.1/31.3）→ 视角变换后 44.3/41.5；融合后 72.8/70.4。
- 速度（Table 4）：R50 800×448 @5.6 FPS、Swin-T @5.3 FPS，均超 CMT（VoV-99 1600×640 @3.8）与 BEVFusion-Liang（1600×900 @0.8）；Swin-T 版 73.1/71.0。
- **融合算子消融（Table 5a，1/5 数据）**：MLP 67.8/64.5；cross-attention（LiDAR 候选当 query）68.6/65.8；optimal transport 68.0/65.6；**self-attention 68.8/66.4**——self-attn 最优，cross-attn 次之但"过度依赖 LiDAR 支"。
- transfer 消融（Table 5b）：仅几何 67.7/64.2；仅语义 68.4/65.7；**两个都上 68.8/66.4**——语义 transfer 收益更大。
- 视角变换消融：去掉后 66.4→65.6 mAP / 68.8→68.3 NDS。
- 并行 vs 串行（Table 5c）：串行（camera 继承 LiDAR query 位置）68.1/65.3、串行（连特征也继承）67.9/64.2，**并行 68.8/66.4**。
- 模态召回（Fig 5）：camera 支对 car/constructor vehicle/barrier 及远距离目标的单独召回贡献显著。

**消融要点**：Table 5 全套是"融合结构选择"的最完整对照（算子/transfer/变换/并行性四维）；没证明的：NL/NC 预算扫描（固定 200/200）；transfer 顺序（transfer 在融合前 vs 融合后）；camera 支换更强 backbone 的收益上限（Table 4 已给 Swin-T）。

**假设与局限**：论文自述：候选上限 400 框；单层 decoder 的召回依赖两支 heatmap 质量（同 TransFusion）。隐含假设：① 同一实例在两模态候选集里"都出现"才能被 self-attn 关联——漏检互补性靠候选冗余（400 vs GT~30-80）兜底；② camera 3D 框投影精度足以让 box embedding 对齐（弱深度时 g(b^L) 噪声大，未做标定错位实验）；③ 1/5 数据消融结论可外推到全量。

**代码**：github.com/yichen928/SparseFusion（273★，Apache-2.0，pushed 2024-08-16，本轮 API 核查；源文件未深读）。

**对 R4Det 的可用点与警告**：
- 可用（设计律 D6，与 CBM 候选级机制直接同族）：**"两模态各自出候选 → 结构化通道（框）投影对齐 → 实例特征软融合"**与 SGCB 的候选精修结构完全同构——其 Table 5a 的算子对照（self-attn > cross-attn > MLP）可直接指导 CBM 融合层选择：候选间 self-attention 比候选→dense 特征 cross-attention 更均衡利用双模态。
- 可用：transfer 消融（Table 5b）证明"先补模态短板再融合"收益大于融合层本身调优——radar-camera 语境的对应物：给 radar 支喂语义（图像语义特征注入 radar BEV query 初始化，+3.3 mAP 的对应物）、给 camera 支喂几何（radar 距离/多普勒注入图像特征）——两个方向都有文献正例。
- 可用：并行优于串行（Table 5c，+0.7/+2.2 mAP）——CBM 若考虑"camera 特征精修 radar 候选后再融合"的串行结构，文献反例在此。
- 警告：SparseFusion 的 camera 支有 43 NDS 的可用单模态检测器；radar-only 检测器弱得多（VoD ~47 EAA 是 4D radar 上限），"并行候选"在 radar-camera 下 radar 支候选纯度会低——候选冗余预算要加大或 transfer 权重要上调。
- 警告：其视角变换依赖 camera 支自己回归的 3D 框质量；radar-camera 下若用 radar 框（更准的距离）做对齐锚，方向应反过来——结构可借，方向需重设计。

**核验状态**：全部数字本轮抄自 2304.14340 官方 HTML（Table 1-5、Fig 5 正文）；B 报告未覆盖本文（其 Table 1 引用 SparseFusion 72.0/73.8 test 与本次一致），无出入。

---

### HGSFusion（AAAI 2025，radar-camera）— arXiv 2412.11489（ID 已核实：API 返回标题一致；**任务书"HGSFusion（radar-camera-lidar，2409.05x 系）"双错——实际是 radar-camera（无 lidar）、arXiv 2412.11489**）
**一句话定位**：radar-camera 融合里把"生成式思想"用于输入端：按图像实例 mask 以 Gaussian+uniform 混合分布生成稠密雷达点（RHGM），配雷达空间 pattern 增强图像 + 模态权重同步（DSM）——证明**输入级点云生成 + 确定性模态门控**在 radar-camera 上有效，且弱光下 camera 是负贡献、必须门控。

**研究问题**：4D radar 点云两大缺陷：稀疏 + DOA 角度估计误差（点落在 beamforming 峰值而非真实位置，Fig 1）；LiDAR 系的去稀疏方法（MVP 虚拟点）直接搬用效果差（radar 分布不同）。图像无深度 + 弱光特征劣化。竞争：LXL/CRN（深度+雷达修正的 view transform）、RCBEVDet、RCFusion、FUTR3D、TL-4DRCF。

**方法（机制细节）**：
- **RHGM（Radar Hybrid Generation Module）**：① 前景点——raw radar 点投图像，落在分割网络（Mask2Former）实例 mask 内的点记为前景点（带 one-hot 语义特征 s_i）；② 生成分布——前景点半径 r=51px 邻域内用 2D Gaussian（式 3，靠近前景点概率单调升），mask 内无邻近前景的区域用 uniform（式 1），mask 外概率 0（式 4 混合 PDF）；③ 生成点取最近前景点的深度与特征赋值，投回 radar 坐标系；每个 mask 生成 250 点（50 Gaussian + 200 uniform）。
- **Separate Encoding**：三类点（raw/generated/foreground）特征长度不一致，Concat/Differentiable（one-hot 点型）编码在 pillar 平均时互相干扰；Separate Encoding 把物理特征与语义特征放在特征向量的不同位置（分布式），缺的用零填充：raw=[xyz,f,0_f,0_s,c_i]，generated/foreground=[xyz,0_f,f,s_i,c_i]（c_i 点型 one-hot）——pillar 化后不同点型不互相污染。
- **DSM（Dual Sync Module）**：① Spatial Sync——radar BEV 特征经 AtrousConv+Conv+sigmoid 预测空间占据 pattern S_R（式 5），用 3D 框直接生成 GT 做 focal 监督（免额外标注），S_R 逐通道乘 image BEV 特征（式 6）——雷达位置先验补图像无深度；② Modality Sync——F_R 与增强后 F_I' concat 经 Conv+AvgPooling+Conv+sigmoid 预测逐通道模态权重 V（式 8），加权得融合特征（式 9）——**弱光时权重自动偏向 radar**。
- 检测：Radar PillarNet 雷达 backbone + 图像 backbone → 各自 BEV → DSM → anchor-based 头。25 epochs AdamW 1e-3 bs4。

**实验设置**：VoD（View of Delft）验证集（EAA AP / RoI AP，Car/Pedestrian/Cyclist）+ TJ4DRadSet 测试集（3D/BEV mAP）；官方划分；按光照分 dark/normal/shiny 三箱。

**主要结论（数字+表号）**：
- VoD val（Table 1）：HGSFusion EAA AP 58.96（Car 51.67/Ped 52.64/Cyc 72.58）、RoI AP 79.46；超 LXL（56.31/72.93）+2.65/+6.53；Car 比次优高 +5.66（FUTR3D 46.01）/…；**Cyclist 72.58 低于 LXL 77.12**（归因：自行车类近邻物体——停车架/滑板车——污染生成点质量）。
- TJ4DRadSet test（Table 2）：3D mAP 37.21 / BEV mAP 43.23，超 LXL（36.32/41.20）+0.89/+2.03。
- **组件消融（Table 3，VoD val）**：R-only 47.70/66.88；C-only 22.40/42.74；R+C 直接融合 54.82/73.27；+RHGM 57.23/74.83（**+2.41 EAA**）；+DSM 55.99/74.45（+1.17/+1.18）；全量 58.96/79.46（**对朴素融合 +4.14/+6.19**）。
- 编码策略（Table 4）：无生成点 55.99/74.45（=DSM-only）；+Concat Encoding 56.22/74.46；+Differentiable 56.55/76.92；**+Separate 58.96/79.46**——Separate Encoding 贡献 +2.41/+2.54，超过生成点本身的边际贡献的一半。
- 生成方案（Fig 6 正文）：纯 uniform 落后混合方案 0.82/3.20；纯 Gaussian 落后 1.83/3.52——混合分布最优。
- **光照分箱（Table 5，TJ4DRadSet test）**：dark：Base-R 13.19/19.61，**Base-R+C 4.27/8.42（加 camera 反而 -8.92 3D mAP！）**，HGSFusion 15.68/19.73；normal：Base-R 12.97/16.18、Base-R+C 33.50/38.93、HGSFusion 35.82/42.05；shiny：22.37/28.70 → 25.28/31.83。
- 距离分箱（Table 6 正文摘要）：近距 +7.45/+7.03（3D/BEV vs Base-R+C）；中远距离靠 radar 增强 image +4.22/+5.46。
- 空间 pattern（Table 7）：2D pattern 优于 3D（+1.90/+4.07，radar 仰角分辨率不足）；显式 GT 框监督最优（再 +2.55/+3.88）。

**消融要点**：Table 3/4/7 三层消融把"生成点（数据层）/编码（表示层）/融合门（特征层）/监督（训练层）"四个正交维度分开归因——这是融合论文里少见的分层消融范式；没证明的：生成点数量（250/mask）的敏感度；分割网络错误 mask 的传导效应（只在 cyclist 定性归因）。

**假设与局限**：论文自述：Cyclist 类下降（生成点被相似物体污染）；依赖分割网络质量。隐含假设：① 图像实例 mask 可靠（弱光下 mask 本身可能失效——RHGM 在 dark 场景的生成质量未单独评估）；② 雷达-相机标定精确（投影取 mask 依赖标定）；③ 4D radar 有仰角信息（VoD/TJ4DRadSet 是 4D radar 数据集，普通 3D radar 不可用）。

**代码**：github.com/garfield-cpp/HGSFusion（89★，Apache-2.0，pushed 2026-03-26，本轮 API 核查；源文件未深读）。

**对 R4Det 的可用点与警告**：
- 可用（设计律 D7，radar-camera 直系证据）：**Table 5 dark 行（Base-R+C 4.27 vs Base-R 13.19）是"camera 在弱观测下是负贡献"的最直接文献数字**——CBM 的"概率 belief 决定证据准入"若需要确定性对照，DSM 的模态权重（式 8-9 的逐通道 sigmoid 门）就是同位置的确定性版本；B 报告 P5（Sparse4D-Radar AMG 单独 -0.31）与本处互证：**门控需要干净的可靠性信号才能正贡献**（DSM 的信号是 radar 空间 pattern 的显式监督）。
- 可用：RHGM 证明"生成式思想"在融合谱系里的正确入口是**输入级数据合成**（稠密化 radar 点）而非特征级生成——+2.41 EAA 且可被 Separate Encoding 再放大；R4Det 若做 radar 点增广/稠密化，RHGM 的 Gaussian+uniform 混合分布与零填充分离编码是现成设计。
- 可用：Table 7 "2D pattern 优于 3D（雷达仰角不可靠）"——CBM 候选几何若依赖 radar 仰角需谨慎，俯视图（2D）证据更稳。
- 警告：HGSFusion 的增益统计在 4D radar 数据集（VoD/TJ4DRadSet）上；R4Det 的 KITTI 口径雷达若非 4D（无仰角/点更稀），生成点的深度赋值（取最近前景点）误差会更大，RHGM 收益不可直接移植。
- 警告：其 RadPillarNet/anchor 头与 SGCB 的 anchor 精修不同源；融合位置在 BEV 特征级（早融合），与 SGCB 的候选级（晚融合）不同位置——引用时注意"融合位置"维度不匹配。

**核验状态**：全部数字本轮抄自 2412.11489 官方 HTML（Table 1-5、7 与 Fig 6 正文）；任务书 ID/模态描述错误已如实修正（见卡片标题）；B 报告未覆盖本文，无交叉核对项。

---

## 谱系小结：融合位置/表示设计律（D1-D7 速查）
| 律 | 内容 | 出处（表号） |
|---|---|---|
| D1 | 统一 BEV 空间 + 轻量卷积修局部错位即可拿到主增益；弱观测（雨/夜）是融合收益集中区 | BEVFusion Table I/III/IV |
| D2 | 强模态 heatmap 初始化候选（+33 NDS 级差异）+ 弱模态软关联精修（SMCA 空间门）；融合增益随距离单调增 | TransFusion Table 6/7/8 |
| D3 | 隐式 3D 位置编码对齐：query 的点云侧编码承载主信息（-7.4 NDS 若去除）；masked-modal training（0.25/0.25）修复模态失效 | CMT Table 3/4/6a |
| D4 | 2D 语义空间与 3D 几何空间双重融合互补（各自 +1.5~2.0 NDS、叠加 +2.6）；共享权重并行省时；最后一个融合块应在 3D | UniTR Table 3/4 |
| D5 | instance 级融合与 scene 级融合互补（+1.5 vs +2.2 mAP）；候选级收益在 K≈200 饱和；实例信息可写回场景表征 | IS-Fusion Table 3/4b/4c |
| D6 | 双模态各自出候选→结构化框投影对齐→self-attention 融合（> cross-attn > MLP）；先补模态短板再融合（语义 transfer +3.3 mAP 给 LiDAR 支）；并行优于串行 | SparseFusion Table 3/5a/b/c |
| D7 | radar-camera：弱光下 camera 是负贡献（dark -8.92 mAP），需显式监督的模态权重门；生成式点云稠密化（Gaussian+uniform 混合）+分离编码是输入级正例 | HGSFusion Table 3/4/5/7 |
