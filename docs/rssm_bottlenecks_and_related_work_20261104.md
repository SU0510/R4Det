# 当前瓶颈与相关论文：性能断点、机制假说、可迁移做法

日期：2026-11-04。本文是代码/文献审查，不是新训练、推理或探针结果。

## 1. 先区分三层瓶颈

**已确认的性能断点：raw 几何与后续候选保留。** §195 的三 producer ep24
RSSM 相对 GRU，在 raw coverage 已下降约 1.31 pp，after-NMS 下降约 3.69 pp。
这些是 GT 条件化 candidate coverage，不是官方 AP，也不是随机化中介因果效应。
排序/抑制会放大损失，但不能因此认为只要重排就能修复缺失的几何候选。

**优先机制假说：状态的监督、取证粒度与 geometry readout 不匹配。**
历史特征被使用，不代表被用来修复对象的 z、height、xy、yaw。
全图重建/latent 自一致性可能给模型一条不改善目标几何的优化路径；分类与回归共用
融合特征也可能发生负迁移。这些均待匹配对照，不是已确认根因。

**论文瓶颈：概率状态的条件任务价值未被证明。** 主窗口 RSSM−GRU 三 seed
均值 −0.12978、区间跨零。约 99.84% logged KL 元素被 clamp 是训练现象，不足以
证明 collapse 或定位前景失效。不能从这些结果直接推导“要加更强 KL/attention”。

## 2. 必须纠正的 probe 控制描述

此前 §200/预注册及 result definition 把 P0 写成“pre-temporal local BEV + geometry”。
但当前 `tools/analyze_candidate_geometry_probe.py:130` 的 `fit_probe` 基础输入只有
`geometry_descriptor`。P0 的 feature_keys 为空，实际是 **30 维几何/类别/分数/距离描述符**，
并未拼接 pre-temporal local BEV。归档 P0 `feature_dim=30` 与此一致。

因此 P1−P0 只能解释为“相对几何描述符，加入 h/z 的额外 probe 信号”，不能解释为
“超过当前帧 BEV 的条件信息”。同理，shift 控制也不单独证明概率性或历史特异性。
本轮没有重跑或改变旧 gate；GATE_FAIL / NO CARRIER 仍成立，但信息归因必须收窄。
预注册保留原样以记录原计划；这项协议实现偏离需在任何论文引用前明确披露。

## 3. R4Det：改善上游几何、分开对齐与更新、引入独立实例先验

核对原文 §3.2–3.4：PDF 以深度分布、绝对/稠密伪深度、相对结构等监督改善
投影几何；DGTF 先 deformable alignment 再 gated update；IGDR 将并行 2D 实例
语义先验引入 BEV，而非只让被污染特征自我增强。

对本项目的启示：先分清 depth/投影误差、时序对齐误差、目标读出误差；RSSM 不自动
替代独立的实例证据。当前 no2d/noIGDR 主线不等于完整官方 R4Det，最终须公平比较。
不能把基座已有的 pose-free 对齐/实例引导重新声称为创新。

## 4. CVFusion：在 proposal 内重新取证，且为无雷达点候选保留取证路径

核对原文 §3.2–3.3、§4.3：第一阶段 radar-guided iterative BEV fusion 生成
高召回 proposals；第二阶段 PGF 用框内 radar points 对图像特征进行 cross-modality
attention，GGF 用 proposal 内规则 3D grids 查询图像和 BEV。GGF 特别针对框内
雷达点过少/完全没有点时 PGF 无法充分取证的问题。

对本项目的启示：局部框修正需要对象局部几何与图像证据，而不只是从同一 cell 的
h/z 回归残差。CVFusion 也有“只加雷达点 refinement 反而变差”的消融，不能以
“二阶段”这个结构名称保证成功。本项目需要验证缺的是证据、对应还是 consumer。

## 5. CRT-Fusion：给历史状态明确的运动/占据职责

核对原文 §3.2–3.3、§4.3：MFE 预测 BEV 逐像素速度与 occupancy；MGTF 根据
速度和时间间隔移动历史特征，再以当前 occupancy 筛选和递归融合。

对本项目的启示：中间量既有物理含义，又真正进入融合算子。相较“latent 能预测
下一个 latent”，更容易检验运动误差、对齐误差和最终检测之间是否连接。
但监督/坐标/数据集条件不同，不能把当前 Doppler action 直接等同于二维对象速度，
也不能在没有可用运动对应时照搬其监督。

## 6. SGDet3D++：先判断证据属于谁，再更新对象假设

核对原文方法中的 AGR、GCR、DVC：AGR 用 yaw-aligned anchor/radius 关联 radar
support 再引导 image retrieval；GCR 保留关联点的个体证据进行 anchor refinement；
DVC 先将历史 anchor 以 ego pose 对齐，再将其对象速度投影到当前视线方向，与当前
雷达径向速度比较。只有附近有 return 且明显矛盾时才判 contradiction。

对本项目的启示：邻近/对齐不等于属于同一物体；没有当前回波也不等于历史是错的。
如果要做 probability，需要超越这种确定性证据验证，证明 calibrated belief 的独立
任务增益。该文 DVC 依赖 pose/对象速度等输入，TJ4DRadSet 缺 pose 的条件不能忽略。
本条只按 arXiv v1 论述，不宣称会议录用。

## 7. GFL：质量评分要接到最终选择，定位分布要对应可评价的框

本轮仅核对作者 arXiv metadata/abstract，未做全文审查。GFL 将 localization
quality 与分类表示联合，并用分布表示 box location，以处理训练/推理不一致和定位歧义。

对本项目的启示：Q-only 的正结果说明选择质量有提升空间，但不修 raw geometry。
若引入几何概率，分布应对应物理框误差、校准和检测决策，而非任意 latent std。
GFL 是 2D dense detection 的工作，不能宣称其收益可直接迁移到本项目 3D 检测。

## 8. 当前最值得区分的两个假说

- H1：当前观测/历史没有提供足够对象局部几何证据。应先查关联、可观测性与对象条件增益。
- H2：有信息，但共享融合表示/geometry consumer 损伤定位。应使用从第一步训练的
  分支路由对照，而非测试时把已训练 head 突然换输入。

仓库已有 `docs/regression_pre_rssm_matched24e_gpu4_prereg_20261103.md`：classification/
quality 保持 fused，bbox/direction 从训练开始用 pre-RSSM BEV。它正是 H2 的一项
筛选；当前尚无最终结果。单卡 accumulation 与三卡 DDP 仍有实现差异，正结果后也需
更严格匹配确认。另需补现有 RSSM 对同结构 deterministic latent 的概率必要性对照。

不能先把 H1/H2 合并成“对象概率模块必然有效”，然后同时上新 state、loss、gate、head。

## 9. 原始来源与本轮核验范围

以下四篇成功取得作者 arXiv HTML 全文，并核对上述方法段落；正文解析副本与 HTML
响应 SHA256 存在 `/data/lurui/work_dirs/rssm_bottleneck_literature_20261104/`。
这不是全部近邻的穷尽式新颖性结论。

- R4Det: https://arxiv.org/html/2603.11566v2
  HTML SHA256: `070fb0f17cc589c5ea7024406858081c363c0d145d2c3a1cb50ab00edf614b8e`
- CRT-Fusion: https://arxiv.org/html/2411.03013v3
  HTML SHA256: `2f2b90e69533769296334f74dbc845ad2edf727c1ff2bf3bf2a160947933f47a`
- CVFusion: https://arxiv.org/html/2507.04587v1
  HTML SHA256: `5e0d088dc8b3e1bd31fff7467bd7ce1d991eb8f12e331e265f0708a7edbd6cd0`
- SGDet3Dpp: https://arxiv.org/html/2609.27671v1
  HTML SHA256: `376649bda05c20b6707b28295a7e2eb6973e661cd7510cbefab740543f13ae86`

GFL 原始摘要： https://arxiv.org/abs/2006.04388v1
对应 API 原始响应：`/data/lurui/work_dirs/rssm_bottleneck_literature_20261104/additional_arxiv_metadata.xml`。
DreamerV3 v3 HTML 请求 404；未把这次失败请求当作全文已核对证据。
