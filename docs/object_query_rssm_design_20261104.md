# 几何观测增强与对象级 Query-RSSM：设计依据与最小研究路线

日期：2026-11-04。状态：**研究设计，未实现、未训练，无性能结论**。

用户确认两条方向都研究：先改善当前帧 BEV 几何观测，再以对象级 RSSM 串联历史，
不把整张 BEV 作为 recurrent state。本文细化已有对象中心候选，不把它包装成新发现。

## 1. 对探针角色的修正

- 冻结探针不等于完全不训练：原模型冻结，读出层仍在校准/训练子集拟合。
- 探针能检查旧表示中是否存在某种可读出的信息，不能凭空补出训练没有学到的几何。
- 阳性结果只说明指定读出、划分下有可利用相关性，不证明新结构会改善检测。
- 阴性结果受表示、读出容量、标签噪声和优化限制，不能证明所有信息不存在；更不能
  否定尚未训练的几何增强或对象级 RSSM。
- 先前候选探针 P0 只有 30D 几何描述，不含当前局部 BEV；P1-P0 不是“超越当前
  BEV 的状态增量”。已披露的实现偏差不能被本路线沿用。
- 因此，**不把旧 dense-RSSM 的冻结探针结果设置为新对象路线的开工门槛**。
  新路线采用任务接地的训练实验；训练后用探针/干预辅助归因。

## 2. 原论文与官方代码的可迁移机制

### 2.1 原始 SGDet3D，不是 SGDet3D++

原作：*SGDet3D: Semantics and Geometry Fusion for 3D Object Detection Using
4D Radar and Camera*。
官方仓库：https://github.com/shawnnnkb/SGDet3D

已核对官方 README、GeometryDepth_Net.forward、BackwardProjection.forward 和
RadarPillarFeatureNet.forward；未取得原 IEEE 论文全文，不把代码推断冒充全文结论。

- 双分支融合：geometric depth completion 与 semantic radar PillarNet。
- 目标导向注意力：localization-aware cross-attention，让 BEV queries 检索图像证据。
- 发布代码中的深度前向：单目 depth volume 先由图像生成；启用 radar depth 时，
  稀疏雷达深度编码为 depth volume，再与单目 volume 聚合。额外深度分支是配置项，
  不能假设所有配方都启用、也不能假设其测试时无需额外输入。
- BackwardProjection 以 BEV embedding 和 LSS BEV 构造 queries，根据前景 proposal
  选择空间位置，并向图像特征与深度分布检索。这里的 BEV grid queries 不是跨帧
  具有对象身份的 persistent queries。
- Pillar 编码已有点相对簇中心/柱中心和速度/SNR 中心差装饰。已有输入属性被使用，
  不等于下游已经保留了可辨认、可校准的运动证据。

借鉴：先提高当前观测的几何可辨认性，而非期待 recurrent state 纠正所有源头误差。
不借鉴：把 SGDet3D++ 的 anchor graph / Doppler temporal validation 误归给原作。

### 2.2 R4Det 基础能力不能重复计作贡献

原作：https://arxiv.org/html/2603.11566v2

PDF depth、DGTF 显式对齐/门控和 IGDR 都属于原框架能力。输入 RSSM 的也不是
原始传感器，而是已经经过多模态处理的 BEV。当前 RSSM 自带
`output = output_proj(z_t) + feat`，不是完全替代 BEV 的串行瓶颈。

所以新几何增强必须点明“现有哪一类误差未被解决”，不能简单再次叠加深度、
前景门或注意力后声称新颖。独立观察器增强与历史补足必须拆开对照。

### 2.3 Sparse4D v1：对象几何引导的稀疏读证据

论文：https://arxiv.org/abs/2211.10581

- 3D anchors 与 instance features 构成稀疏假设。
- anchor 内固定/可学习关键点，投影后从多尺度、多相机、多时间图像特征采样。
- 历史采样涉及坐标变换、运动补偿，并使用深度相关信息改善特征聚合。

对本项目的意义：query 携带几何锚点，围绕可能的对象读局部证据；不是把整张
BEV 任意池化成若干 token。v1 的多帧图像聚合不是对象 RSSM posterior/prior rollout。

### 2.4 Sparse4D v2：跨帧实例记忆与当前帧观测分工

论文：https://arxiv.org/abs/2305.14018

- recurrent temporal fusion，用历史 instance features / anchors 递归携带信息，
  不重复聚合完整历史图像图。
- 历史 anchors 做 ego motion / velocity 相关投影，历史实例参与当前推理；
  高置信实例保留，仍保有发现新目标的 queries。
- 使用深度估计作为训练辅助手段，不因此将整个 dense BEV 作为历史状态。

这是最接近用户目标的结构依据：当前证据丰富，历史状态稀疏。
注意：传播 query/anchor 提供身份连续性的载体，不保证永不串目标。

### 2.5 Sparse4D v3：query 生命周期、训练与质量

论文：https://arxiv.org/abs/2311.11722
官方代码：https://github.com/HorizonRobotics/Sparse4D

- temporal instance denoising 与 decoupled attention 改善训练/实例建模。
- quality estimation 提供定位相关质量信息。
- 在实例传播基础上形成 tracking-by-attention，并维护实例 ID。

当前官方 `InstanceBank` 进一步显示：anchor、feature、confidence、instance ID
需要同步选择/缓存；同时依赖 timestamp、global transforms 做历史投影。当前 main
代码用于核对生命周期，不被冒充为版本固定的 v1/v2 实现。

借鉴：统一生命周期、几何定位与训练监督；不是机械复制全部模块。
质量估计影响排序，不能替代真实几何学习。上述工作也不是概率 RSSM。

## 3. 待训练的两级结构

### 3.1 当前帧几何观测器

保留 R4Det 当前帧 BEV 主路，输出增强观测 B_t 和可供局部查询的 evidence。
首版不同时新建多个增强模块；优先复用现有深度、图像特征、雷达统计与投影接口。

候选证据及约束：

1. 深度：使用雷达约束图像深度分布，保留有效性/歧义信息，避免只留下一个深度均值。
2. 点分布：局部点数、空间均值/离散度、有效 mask，帮助区分稀疏支持与无支持。
   无回波不等于自由空间，也不等于存在遮挡目标。
3. Doppler：保留径向速度与离散程度。径向速度不是完整二维物体速度，SNR 不是
   RCS。先确认补偿状态、单位、坐标及可用字段，再写物理一致性项。
4. 图像：3D anchor 投影附近检索语义/局部定位证据，处理投影落出视野和深度歧义。

唯一新变量应落在一个明确的几何误差上。纯 observer 增强先有独立结果，才能把
后续增益归因给 RSSM。不能默认原始 SGDet3D 的融合组件可无成本直接移植。

### 3.2 持续的对象 query bank，而非 BEV recurrent map

每个有效对象槽位维护：

    S_i = (instance_id, anchor_i, h_i, z_i, existence_i, age_i, validity_i)

- anchor：可解释的中心、尺寸、朝向；只有监督/坐标成立时才加入物理速度。
- h_i：确定性历史摘要；z_i：随机对象状态，含 prior/posterior 参数。
- instance_id：模型内部继承标识，不等于真实 GT identity。
- query feature 从状态与 anchor 编码得到；整个 B_t 不放进 recurrent state。
- bank 容量按训练集目标数量分布与召回预算确定，不因为“少量 query”任意固定为
  三五个，也不在 validation 上调到最优后声称无选择偏差。

BEV 可以成为 query 的当前观测来源。禁止“维护整张 BEV”不意味着禁止访问 BEV。

### 3.3 每个真实时间步：先预测，再观测修正

1. **传播**：上一对象状态预测当前 anchor 和 h；可用、可信的坐标变换先补偿。
2. **prior**：p(z_t^i | h_t^i) 表达在未读当前观测时的历史预测。
3. **局部读证据**：围绕预测 anchor 从当前增强 BEV、图像、雷达支持读取 e_t^i。
4. **posterior**：q(z_t^i | h_t^i, e_t^i, validity) 更新 belief。
5. **任务读出**：预测对象框、存在性和局部补足内容，并受真实检测损失约束。
6. **生命周期**：保留、短时失观测、退出、补入新 queries；完整状态元组同步更新。

正常逐帧 posterior filtering 与无观测的 multi-step prior rollout 必须分开命名。
遮挡/人工 observation dropout 时，才能测试 prior 独立维持信息；不能先读当前/未来
posterior 再称作盲预测。无观测不得把全零特征作为“确定的负证据”。

### 3.4 同一物体靠生命周期，不靠 query 编号

- 保留的 query 必须继承整组 anchor/h/z/ID/age，所有 gather/top-k 同步置换。
- 按置信度重排后，数组第 i 项不天然对应上一帧第 i 项。
- 需要新生槽位发现进场目标；离场或长期失效槽位回收，避免旧目标污染新目标。
- 明确重复 query 竞争/抑制规则，避免同一物体被多条记忆重复写回。
- 对象间 attention 可交流上下文，但不能把任意混合的状态说成严格身份继承。
- 训练 Hungarian matching 是检测监督分配，不自动提供跨帧 GT identity。
- 无真实 track IDs 时，近邻伪匹配只用于可信子集且披露噪声，不能作为全量真值。

### 3.5 BEV 写回保留主路

首版保留已有 dense detection head，以 query anchor 为中心作局部、有限支持的
feature correction，再由原 head 输出检测。不首版同时替换整套 head、引入第二套
独立结果融合，从而混入 detector 改造收益。

B_out = B_current + LocalWriteback(anchor, h, z, evidence_validity)

- 无有效历史时存在明确的 identity/fallback 路径。
- 必须检查写回位置、坐标增广、重复目标累加和有效范围。
- 零初始化残差只能保证初始兼容，不能保证训练后不破坏几何。
- query 上的框/存在性辅助监督用于约束记忆；所有对照使用相同监督与写回接口。
- 推理 bank 初始化/更新不能使用 GT boxes 或 GT identities；GT 只用于训练监督。

## 4. 训练目标：先保证对象任务，再研究概率必要性

- 保留原 detector 的损失与统一评价。
- 对象 query 的正样本定位/类别/存在性监督，以及明确的 no-object 处理。
- 原有框标签能监督 query detection；无可靠身份时不强行宣称 identity supervision。
- observation dropout 训练少量短时缺失，保留原始未屏蔽证据为训练目标、禁止其进入
  被屏蔽支路。自然遮挡与合成缺失分别报告。
- 多步 prior 损失只能用于时间/关联有效的监督对，并在训练序列内部构造，不能跨 split。
- KL 约束 prior/posterior，但 KL 有数值不等于几何 uncertainty 得到校准。
- 若论文主张几何不确定性，需显式几何分布读出及 proper scoring/calibration；
  不能把任意 latent sigma 直接当中心位置误差条。
- 首版不恢复全图 BEV 重建为核心目标，不同时叠加对比、全局预测、额外质量头。

跨帧梯度与 cache detach 要明确。简单从官方 instance bank 复制 `.detach()`，可能
只得到推理递归；不能据此声称已训练完整多步对象动态。短序列训练采用预先固定的
truncated BPTT，确定性与随机对照保持一致。

## 5. TJ4D 的现实约束

现有项目记录报告 infos 不提供完整 ego poses / timestamps，已有对象 delta 探针
也没有真实 track IDs；这不是本轮重新审计源数据后的结论，实施前应核对原始数据
与 converter，不能把“当前 infos 无字段”等同于原始数据永远不存在。

- Sparse4D 官方 bank 的 timestamp/global transform 依赖不能照搬为单位变换。
- 如果无法取得真实姿态/时间，首版明确学习传感器坐标系下的逐帧相对运动，并披露
  ego/object motion 混杂；不得声称具备真实世界坐标运动或秒级预测能力。
- Doppler 不足以唯一确定完整物体 xy velocity；已有 velocity_bev 的 vx/vy 是
  径向分解的 pseudo velocity，不是独立测得的二维真值。
- 不重新默认估计 ego-motion 一定有效；本项目已有相关历史试验，需先复用记录。
- 序列重置、非相邻帧、缺历史、batch 重排、训练增广和跨场景状态隔离必须有测试。

## 6. 分阶段的训练对照，不把两条贡献混在一起

下列是设计矩阵，不表示一次启动六个实验，更不表示已经获准占用 GPU。

| 当前观测 | 无对象记忆 | 确定性对象记忆 | 对象 RSSM |
|---|---|---|---|
| 原始 R4Det 配方 | A | C | E |
| 同一项几何增强 | B | D | F |

矩阵中的旧 dense-RSSM 不与对象 RSSM 同时叠加；其余原生组件保持一致。
A 是机制消融参考，不冒充项目当前 mainline。另保留当前 mainline 的统一配方结果作为
最终性能基准；如配方/训练执行有变化，需匹配重跑而非直接跨配置排名。

- B-A：当前观测增强本身。
- D-B：增强观测上的确定性历史补足。
- F-D：同一对象结构下概率机制的增量，不是与旧 dense GRU 跨架构比较。
- F-E 与 D-C：增强是否改善历史模块；可计算交互，但依赖随机误差与重复实验。
- E-C：概率增量是否仅在增强后出现。
- 确定性/随机对照共用 anchor、观测、生命周期、写回、对象监督及训练序列。
  去掉 prior/std/sampling/KL 是 probability-package 消融，不能叫 sampling-only。
- 新增 query 监督无历史也可能涨点：若 D/F 明显改善，追加当前帧 query adapter
  对照，区分对象读出容量和真实时间信息。不先把完整补充矩阵全跑一遍。

执行顺序：A/B 先建立 observer 对照；固定 observer 后 D/F 做相同预算短训；
结构与任务学习跑通后再补 C/E 和正式多 seed 验证。不能用短训单点选最好结构后，
只对胜者报告完整训练而隐藏筛选历史。

正式训练同时记录 ep12-16 等权均值、全轮 val 峰值+epoch、完整曲线与逐类别结果。
完整窗口不足时明示跨度与 n，不把短训窗口当正式可比结果。检测性能、关联诊断、
缺失恢复及延迟/显存分开报告。自然遮挡、雷达支持数、距离等分组规则预先固定。

## 7. 论文成立与不成立的边界

候选机制问题：**观测可用性不同的条件下，对象级概率记忆能否保留几何连续性，
并把历史证据转化为当前 3D 检测增益？**

- observer 增强有效、RSSM 无增益：观测增强成立，不能写成概率记忆成功。
- query 记忆有效、RSSM 不优于确定性：稀疏时序结构有效，概率必要性仍未成立。
- prior rollout 好、AP 不涨：预测模块有作用，未达成本项目检测目标。
- AP 涨但没有身份/缺失/校准证据：先解释检测收益，不夸大 persistent belief。
- 对象中心、persistent queries、RSSM 各自都不是新概念；组合不是自动的新颖性证明。

本轮不实现网络，不启动训练，不触碰正在运行的其他路线。先固定职责与对照，再做
最小可训练版本。原始文献下载与哈希见
`docs/evidence/object_query_rssm_primary_sources_20261104.json`。
