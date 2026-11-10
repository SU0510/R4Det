# 95 · 比较段：多模态融合谱系 × 生成式驾驶 WM 谱系（四问 + 迁移边界）

> 配套文件：`08_multimodal_fusion.md`（融合 7 篇，设计律 D1-D7）、`09_generative_driving_wm.md`（生成式 WM 8 篇）。
> 口径：所有论文/表号均可在上述两文件对应卡片内找到出处；本文不重复抄数字原文，只给出"论文名+表号+结论方向"，精确数字以卡片为准。
> 生成日期：2026-11-10。与 B 报告（docs/agent_reports_20261109/B_external_survey.md）的互证处在 §5 明确标注。

---

## 1. 两支谱系有没有共同忽略的问题？

**共同忽略 1：中间表征质量没有跨谱系的统一评测协议。** 融合谱系的一切评测终点是 AP/NDS（08 全部 7 篇），生成谱系的评测终点是 FID/FVD/FVMD/条件遵循度（09 全部 8 篇，其中 MagicDrive 用感知模型遵循度 Table 1、GAIA-2 用 FDD/FVMD+条件 IoU Fig 13 是最接近"为下游服务"的指标）。两个谱系从未在**同一表征**上同时报告两类指标——没有一篇工作问过"融合后的特征/生成出的特征，其 AP 增益与其生成/融合质量指标的相关性是多少"。唯一的例外形态：MagicDrive Table 1 用真实数据训练的 BEVFusion 在生成图上测 mAP（20.85/30.26 vs oracle 23.54/31.08），把生成质量翻译成了 AP 语言——但它没有反向做（把 AP 指标用作生成模型的训练/筛选信号）。
**共同忽略 2：时序维度在融合谱系里几乎缺席，在生成谱系里是核心却与感知脱钩。** 08 的 7 篇全部是单帧融合（BEVFusion/TransFusion/CMT/UniTR/IS-Fusion/SparseFusion/HGSFusion 的实验均为单 keyframe；radar-camera 时序在 B 报告 02 谱系，不在本分支）。生成谱系全部在做时序（GAIA/Vista/Copilot4D/OccWorld 的生成目标就是未来），但其时序能力的下游验证落在规划/预测轴，无人验证"生成的未来观测对检测器的时序组件有用"。
**共同忽略 3：概率/不确定性只在输出端出现。** 融合谱系的确定性结构（D1-D7 无一例外：卷积/注意力/硬权重门）与其输出端的不确定性（TransFusion 几何平均打分、HGSFusion DSM 的 sigmoid 权重）是断开的；生成谱系的随机性（扩散噪声/离散 diffusion）是采样手段而非校准的概率状态（Vista 的 conditional variance reward 是唯一把生成随机性转成可靠度信号的工作，§3.3）。**两支都没有维护"带不确定性的中间状态"。**这与 B 报告 §5.1 对 radar-camera 检测器的全确定性结论（2026-11 时点）互为印证，并把该结论扩展到融合谱系与生成谱系：概率状态机制在三个谱系里同时是空白。

---

## 2. 在哪些条件下容易失效（注明出处）？

**融合谱系的失效条件：**
1. **弱模态质量劣化时硬融合崩溃**：TransFusion Table 5——丢 6 张图逐点 concat（CC）-23.8 mAP、PointAugmenting 式（PA）-17.2，软关联 TransFusion 仅 -3.9；HGSFusion Table 5 dark 行——Base-R+C 比 Base-R 单模态还差 -8.92 3D mAP。失效模式：弱模态特征劣化被无条件注入。
2. **标定错位**：TransFusion Fig 5——1m 平移误差 CC -2.85%/PA -2.33%/软关联 -0.49%；BEVFusion 的 BEV pooling precompute 假设标定静态（§III-B）。
3. **模态整体缺失**：CMT Table 3/4——vanilla 训练下 camera 全失 mAP=0.000，TransFusion（两阶段依赖 LiDAR 查询）camera 全失无法工作；修复手段=masked-modal training（0.25/0.25）。
4. **单模态分支召回不足时下游融合组件失效**：TransFusion Table 6——input-independent query 1 层仅 33.8 NDS（候选初始化是整链前提）；SparseFusion Table 5c 串行继承 query 结构 67.9/68.1 vs 并行 68.8——串行会把上游候选误差放大传导。
5. **细粒度类别混淆污染生成/采样式模块**：HGSFusion Table 1——Cyclist 类低于 LXL（自行车近邻物体污染生成点）。
6. **融合增益随"强模态变密"消失**：TransFusion Table 2——Waymo（点密）融合对 Vehicle 持平、仅 Ped/Cyclist 小幅增益；Table 8 增益随距离单调增（<30m +5.1 → >50m +8.4）。推论：融合的收益上限被"强模态已解决的部分"封顶。

**生成谱系的失效条件：**
1. **训练充分度饱和**：MagicDrive Table 6——C+L 增广增益 1× schedule +2.46 mAP → 2× +0.25/+0.03；C-only 同趋势（+2.52→+0.25）。失效模式：基线容量/训练量上来后合成数据的分布补充价值归零。
2. **监督强度依赖**：OccWorld Table 1——占据预测 mIoU 随输入端感知质量坍缩（GT 占据 17.14 → TPVFormer-稠密 8.62 → 语义 LiDAR 3.56 → 自监督 0.26）；DriveDreamer-2 的生成条件全部来自 GT 标注（§3.1），检测器输出的条件质量未验证。
3. **表示粒度与可预测性的反相关**：OccWorld Table 3——token 网格 50²→100² 重建 66.38→78.12 但预测 17.14→12.38。
4. **长时序/复杂场景漂移**：GAIA-1 §9 自述自回归非实时且未处理误差累积；GAIA-2 §8 自述长时序/复杂场景时序或语义不一致；Vista 附录 A 同类限制。三篇均未给出量化漂移曲线。
5. **采样策略敏感**：GAIA-1 Fig 6——argmax 陷入重复循环、纯采样 OOD、需 top-k=50 + CFG 调度（§5.1）；Copilot4D Table 3——无 CFG Chamfer 1.40 vs CFG 0.58（-60%）。
6. **域外泛化的条件失配**：GenAD §4.2——GenAD-nus（单数据集训练）在 Waymo 上退化为源域视觉模式；Vista Table 3 Waymo 行的 Trajectory Difference 整体高于 nuScenes 行（0.893 vs 0.379 GT 上限）。

**两支共有的失效触发器**：观测条件劣化（融合：弱光/丢图；生成：训练分布外场景）+ 结构化监督缺失（融合：候选初始化弱；生成：GT 条件弱）——两条谱系都在"上游质量"上脆弱，只是上游一个是传感器、一个是标注。

---

## 3. 可互相借鉴什么？

**WM → 融合（表征先验进融合）：**
1. **生成式稠密化已是融合的输入级组件**：HGSFusion RHGM（08 卡）用 Gaussian+uniform 混合分布按图像 mask 生成稠密雷达点（Table 3 +2.41 EAA AP、Table 7 空间 pattern 显式监督再 +2.55/+3.88）——这是"生成思想进融合"的唯一成熟实例，但它用的是**规则分布采样而非学习式生成**。09 谱系的生成模型（Copilot4D 的 BEV token + 深度渲染、GAIA-2 的 3D 框条件生成）可把这一步升级为"学习式 radar 点生成/BEV 补全"——文献没有先例，是真空白。
2. **预测不确定性作为融合门控信号**：Vista §3.3 的 conditional variance reward（M 轮去噪的方差 → 动作可靠度）+ Copilot4D Table 3 的 CFG 条件放大（-60% Chamfer）提示：生成式 WM 可以输出"我对这个假设有多确定"的可校准信号。CBM 的候选级 belief 若要引入"预测式先验"，文献支持的读出形式是条件方差/CFG 增益，而不是直接读 latent（B 报告 ViDAR/DriveWorld 两条负例的教训）。
3. **数据增广通道**：MagicDrive Table 2（+2.46 mAP C+L）与 DriveDreamer-2 Table 2（+0.9~1.2 mAP StreamPETR）证明生成数据可白拿 1-2.5 mAP（在 1× schedule、真实数据受限场景）；且两者都显示**多样性 > 保真度**（DriveDreamer-2 无图像条件增广反而更好）。
4. **评测纪律反向输入**：MagicDrive Table 6 的 epoch 扫描（增益随训练衰减）是融合谱系没人做的"增广收益-训练量"协议；09 谱系的 IDM（GenAD Table 4 的 Action Prediction Error）提供了"用反演模型验证生成/预测结果与意图一致"的思路，可移植为"用检测器反演验证生成 radar 数据的标注一致性"。

**融合 → WM（评测纪律进 WM）：**
1. **弱观测分层评估**：BEVFusion Table IV（雨/夜分箱）、TransFusion Table 4/5/8（夜间/丢图/距离分箱）、HGSFusion Table 5（dark/normal/shiny 分箱）——融合谱系已把"条件分箱"做成标准动作；生成谱系没有任何一篇按场景条件分箱报告生成质量或下游增益（GAIA-2 的条件 IoU 是全局均值）。若生成增广宣称覆盖长尾，应按同一分箱协议自证。
2. **同容量/同预算对照**：IS-Fusion Table 4c（K/D 饱和扫描）、SparseFusion Table 5（四维结构消融）——生成谱系的消融普遍停留在"有无某模块"（GenAD Table 3 除外），没有"同预算下机制 A vs B"的对照（如：同算力下生成增广 vs 收集等量真实数据、VQVAE 粒度 vs 扩散步数）。
3. **融合位置选择的三层结论**（08 D1-D7 提炼）：统一空间后轻量融合（BEVFusion）→ 候选级软融合（TransFusion/SparseFusion/IS-Fusion）→ 输入级生成/稠密化（HGSFusion）构成完整的"融合位置阶梯"；生成谱系选择"在哪注入 3D 条件"时（MagicDrive 的三级条件分离编码 Table 4 vs BEVGen/BEVControl 的单条件）实际上独立重演了同一设计问题——两谱系可以互相引用对方的"位置消融"作为证据。
4. **实例级与场景级的协同**：IS-Fusion IGF 的"候选聚合 + 写回场景表征"（Table 3 (e)-(d)）在生成谱系的对应物尚未出现：OccWorld/MagicDrive 的生成条件是全场景 box 集合，没有"实例级生成 + 写回场景上下文"的结构——若生成 WM 采用 object-centric 生成（生成每实例的局部观测再合成场景），IS-Fusion 的写回机制是现成模板（与 B 报告 04 分支 object-centric WM 的空白结论衔接）。

---

## 4. 哪些问题缺少充分验证？

1. **生成数据对 radar-camera 双模态检测器的增益**：MagicDrive/DriveDreamer-2 的全部检测增益都在 camera-only 或 camera+lidar 上（BEVFusion/StreamPETR）；radar 通道没有任何生成增强实验（生成的 radar 点/BEV 特征不存在于 09 全谱系）。验证缺口：R4Det 若做，需自建 radar 通道合成方案（HGSFusion RHGM 的规则生成是唯一起点），并回答"两通道增广不一致是否引入跨模态伪影"。
2. **生成/融合增益的饱和点协议**：MagicDrive Table 6 只有 0.5×/1×/2× 三个点且只在 BEVFusion（Swin-T 轻量底座）上；"增益-训练量-基线强度"的三元曲线无系统测量。缺：在强基线（如 BEVFusion 2× 已 +0.25）上生成增广是否彻底无效、以及与"收集等量真实数据"的同预算对照。
3. **融合的标定漂移在线鲁棒性**：TransFusion Fig 5 只测了静态平移误差；在线温漂/机械振动下的连续小误差累积无人测（BEVFusion precompute 与 CMT CEM 都依赖静态标定假设）。
4. **instance 级融合 × object-centric 生成的接口**：IS-Fusion 的候选写回（08 D5）与 09 谱系的全场景生成之间没有桥——"用生成模型给候选级融合提供 counterfactual 上下文（删除/移动某实例后的场景）"无先例；MagicDrive 的前景级控制（Fig 6）已具备做 counterfactual 数据的能力但未用于融合研究。
5. **概率状态机制的对照实验**：两谱系 + B 报告覆盖的全部检测器（08 D1-D7、02 谱系、B 报告 §5.1）均为确定性中间状态；"概率 belief 在同预算、同门控位置下超越确定性规则"的比较实验在文献中不存在（B 报告 §4.3 的判断维持，本文把覆盖面扩展到融合与生成谱系）。因此 R4Det 的 CBM 若主张概率机制收益，**没有任何文献消融范式可抄**，必须自建（同 SGDet3D++ DVC 式确定性对照 + 弱观测分层 + 机制统计量）。
6. **生成 WM 的误差模式学**：GAIA/Vista/GAIA-2 均承认长时序漂移但无量化；Copilot4D 只报 Chamfer 均值——"预测误差何时从几何误差变成语义错误（物体消失/幻影目标）"的分型统计不存在。这对"能否用生成 WM 的输出直接喂检测器"是前置问题。

---

## 5. 对本项目的迁移边界

### 5.1 生成式 WM"无检测 AP 直接证据"与 B 报告 §1.1-4 是否互洽——**互洽，且互为加强**

- B 报告 §1.1-4 的结论："预测未来"在检测文献里只以两种形式兑现 AP——离线预训练 pretext（ViDAR/UniPAD/DriveWorld/MIM4D）或实例级短步长运动回归（DORT/Sparse4D/StreamPETR 的 velocity）；"从 h_t 预测 e_{t+1} 再喂检测器"的推理期形态无正例。
- 本文 09 谱系的证据把该结论从"WM 预训练谱系"扩展到"生成式 WM 谱系"：8 篇中 6 篇（GAIA-1/GAIA-2/Vista/Copilot4D/GenAD/OccWorld）**完全无检测 AP 实验**，2 篇（MagicDrive/DriveDreamer-2）有增益但**全部是数据增强性质**（推理期检测器结构不变），且 MagicDrive Table 6 证明该增益随训练充分度衰减（2× schedule +0.25 mAP）。两支谱系（03 的预训练线 + 09 的生成线）合起来的图景一致：**生成/预测的价值通道只有"数据与初始化"，没有"推理期状态消费"**。
- 需要注意的一处口径差异（引用时勿混淆）：B 报告的 DriveWorld RSSM 负例（-3.5 mAP，预训练语境）讲的是"潜状态形态不匹配则预训练负迁移"；MagicDrive Table 6 讲的是"数据增广增益随训练饱和"。两者机制不同（表示迁移 vs 数据分布），但共同支撑同一元结论——"预测未来"模块对检测 AP 的贡献必须经由离线通道（预训练/数据），且对基线强度敏感。
- 对 R4Det 的直接含义：CBM 的"概率 belief + 预测式先验"若走推理期在线消费路线（prior feed into detector），**没有文献正例背书**（这条空白在 03+09 两个谱系、08 融合谱系同时成立）；若改走离线通道（radar 数据增广/预训练 pretext），文献支持量级为 +1~2.5 mAP（MagicDrive Table 2、DriveDreamer-2 Table 2、UniPAD/ViDAR 03 卡），且必须配 readout 适配器/条件分箱验证。

### 5.2 融合设计律与"CBM 概率 belief 记忆"的冲突/互补

**互补（CBM 可直接继承的结构）：**
1. **候选级融合结构已成熟**（08 D2/D5/D6）：TransFusion 的"强模态 heatmap 初始化候选 + 软关联精修"、IS-Fusion IGF 的"候选聚合 + 写回"、SparseFusion 的"双模态并行候选 + self-attention 融合"——CBM 的候选级 belief 在结构层面有完整先例，创新空间只在"候选状态的表示是否带不确定性"，不在"候选级本身"。
2. **门控需要干净信号**（08 D7 + B 报告 P5）：HGSFusion DSM 的模态权重之所以在 dark 场景起正作用（Table 5：15.68 vs Base-R+C 4.27），是因为它的权重来源（radar 空间 pattern）有显式 GT 监督（Table 7 +2.55/+3.88）；Sparse4D-Radar AMG 无干净几何特征时 -0.31（B 报告）。CBM 的概率门若引用此证据链，需要自证"belief 的校准质量 = 干净信号"。
3. **弱观测分层协议有融合侧模板**：BEVFusion Table IV、HGSFusion Table 5 的天气/光照分箱可与 SGDet3D++ 遮挡分箱（B 报告 3.3-5）合并成 R4Det 的分层评估协议。
4. **ego/条件通道不可省**：OccWorld Table 4（w/o ego temporal 碰撞 0.60→6.23%）+ UniTR Table 4（并行省 18ms）提示：CBM 若维护场景级状态，自车状态通道与双路并行结构都有文献支持。

**冲突（CBM 主张必须跨越的文献默认）：**
1. **全部融合机制是确定性的**（D1-D7 无例外，含"最接近概率"的 DSM sigmoid 权重与 CMT masked-modal 采样）：CBM 引入概率状态 = 在零文献先例的位置引入新机制，收益主张必须靠自建对照（确定性同构版本）而非文献迁移——B 报告 §4.3/§5.2 的判断维持并加强。
2. **融合谱系的候选状态全部是"当帧重算"而非"跨帧携带"**：08 七篇的候选/查询全部从当帧特征初始化（TransFusion heatmap、IS-Fusion centerness、SparseFusion 双支检测器），没有一篇把上一帧的候选状态作为下一帧融合的输入（时序候选携带在 02 谱系：StreamPETR/Sparse4D——同样确定性）。CBM 的"belief 跨帧记忆"若要成立，需同时对抗两个谱系的默认（融合谱系：候选当帧重算；时序谱系：状态确定性）。
3. **生成的多样性 ≠ 状态的概率性**：生成谱系的"多未来采样"（GAIA-1 Fig 11、Vista）是推理期采样手段，其输出从不以概率加权形式进入任何检测器；CBM 若把"多假设 belief"类比为"多未来生成"，需注意两者机制不同——生成侧的多未来没有 AP 评测，CBM 的多假设必须过 AP。
4. **增益饱和风险**：MagicDrive Table 6 的教训对 CBM 同样适用——任何"额外信息通道"（生成数据、预测先验、概率状态）的增益都对基线训练充分度敏感；R4Det 基线若已接近 KITTI moderate 的数据量上限，这些通道的期望收益应按文献最低值预估。

### 5.3 迁移边界的操作建议（供主线程决策，不含新设计）
- **可零风险引用的**：D1-D7 设计律、MagicDrive/DriveDreamer-2 的增强增益量级（注明数据增强性质与饱和）、TransFusion/BEVFusion/HGSFusion 的分箱鲁棒性证据、Vista/Copilot4D 的"不确定性读出"形式。
- **需改造后引用的**：HGSFusion RHGM（4D radar 前提）、UniTR 共享权重（模态量级悬殊未验证）、IS-Fusion K=200 预算（KITTI 稀疏度不同）。
- **不可引用的**：任何生成 WM 论文作为"提升检测"的依据（6/8 无实验）；GAIA 系的"涌现能力"（私有不可复现）；UniTR/IS-Fusion 的 LiDAR-only 分割结果作为检测融合收益的证据。
- **真空白（R4Det 可占位）**：radar 通道生成增广（09+08 均无）；概率 belief vs 确定性门控的同位对照（08 D7 有确定性版模板可对照）；候选级跨帧概率记忆（08 候选当帧重算 + 02 时序确定性，双谱系空白）。
