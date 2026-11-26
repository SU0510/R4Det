# 92 · 方向内比较：radar-camera 时序 × WM 预训练 × object-centric 谱系

> 依据：`02_radar_camera_temporal.md`（10 篇）、`03_wm_pretraining.md`（6+1 篇）、
> `04_object_centric_wm.md`（6 篇）中本轮亲验的数字与设置。
> 所有引用数字的表号与核验状态见对应卡片；本文件只做跨论文综合，不引入新数字。
> 生成日期：2026-11-10。

---

## 1. 这些论文有没有共同忽略的问题？

**（a）状态载体全部是确定性的——不确定性只出现在输出端。**
02 组 10 篇中，维护"历史/状态"的机制共 8 处（CRT-Fusion MGTF memory bank、RCBEVDet/++ BEV 
累积与 query 采样、Horizon3D 双路 memory、Sparse4D-Radar instance 缓存传播、SGDet3D++ DVC 
历史槽、4DR360 DTF 缓存、R4Det DGTF ConvGRU 状态、Doracamom DTE 历史 warp + OnlineBEV 单份
 BEV 隐状态）
，**没有一处维护带不确定性的状态对象**（无 belief 分布、无 prior/posterior 结构、无校准保留
概率）。最接近概率形态的只有两个，且都在输出端而非状态端：
- Sparse4D-Radar VCS 的软相似度权重 S_vel=σ(E_key⊙E_rad/√C)（Table IV：
单独 AMG −0.31 mAP，VCS+AMG 合用 +1.10 ODS）——是"证据加权"，不是状态不确定性；
- 4DR360 DTF 的占据置信度×时间衰减加权平均（Eq.11；Table 8：+Doppler +0.51 mAP）
——是"读出加权"。
SGDet3D++ DVC 把"历史保留/替换"做成了硬指示函数 z_a=⊮[|ν̂−ν|>τ_v]（Eq.14）
，论文自己把它定义为 deterministic mapping。**结论：
截至 2609 编号论文，"概率式对象级状态"在 radar-camera 检测里仍无人占位**（B 报告 §5.1 结论
经本轮 10 篇逐一核验后维持）。

**（b）没有一篇把"历史机制的失效模式"作为一等公民评测。**
失效评测止步于三类：传感器失效（RCBEVDet Table 7 丢相机/radar；Doracamom Table X 外参扰动）
、天气/光照分箱（CRT-Fusion Table 4、SGDet3D++ Table 3、4DR360 Table 5）
、合成损坏（OnlineBEV Table VII motion blur/occlusion）。**没有任何一篇做：
时序记忆自身的失效分析**——记忆里的过时目标（目标驶离后 memory 残留）
、ID 切换、记忆饱和（600-slot 满载时的淘汰策略）
都只在 SGDet3D++ 的机制统计（保留率 96.11%、矛盾召回 75.90%，Table 4）
里露出一角，无人把"记忆污染率"作为独立指标报告。

**（c）跨帧梯度的处理没有论文级讨论，只有代码级事实。**
CRT-Fusion fuse_history 显式 detach（本轮实读 crtfusion.py L345/L347）；
OnlineBEV 的 HTC-loss 对 Q_t 分支阻断梯度（正文 Eq.6 下说明）；
R4Det 基座 DGTF 是逐帧 GRU 更新（无跨帧 BPTT 描述）。
即"每帧梯度截断 + 前向状态携带"是工程共识，但**没有任何论文把 BPTT 窗口长度作为消融变量**—
—这个我们项目内部的争议点（BPTT0 vs BPTT1）在文献中找不到对照表。

**（d）WM 预训练线与检测线互相不知道对方的关键失败。**
DriveWorld 证明 RSSM 潜动态预训练使检测 −3.5 mAP（Table 1）
、ViDAR 证明无读出适配器的潜预测预训练 −3.91 NDS（Table 1）
、UniWorld 证明加未来预测比静态重建检测 mAP 反降 0.6-0.7（Table 2）
——三篇彼此不引用对方的负结果，也没有一篇在 radar 模态上复测。object-centric 谱系（04 组）
则整体不知道 radar-camera 检测的存在：
SAVi++ 到 2023 年才靠 Waymo 稀疏 LiDAR 上真实数据，SGDet3D++ 式"radar 证据准入"思想在 obje
ct-centric 文献中零引用（反之亦然）。

**（e）评测口径碎片化，同一数据集两套数字。**
OmniHD-Scenes 在 Sparse4D-Radar（原论文口径，RCBEVDet ODS 45.41）
、SGDet3D++（Table 1 改编 suite，ODS 45.04）、4DR360（Table 1，ODS 45.04）三处不一致；
ManTruckScenes 的占据 GT 是 4DR360 自建导出（卫星语义+表面回放，正文 §Method）
——跨论文比较必须回原文口径，综述引用时是系统性风险。

---

## 2. 现有方法在哪些条件下容易失效？（逐条注明出处+表号）

1. **无 radar 速度监督时的逐像素运动预测**：
CRT-Fusion MFE&MGTF 在 camera-only BEVDepth 上 NDS 47.4→46.9（Table 5，负增益）
——运动 warp 机制在有 Doppler 时 +1.1、无 Doppler 时转负。
2. **naive 跨帧拼接 / 纯 ego 对齐**：4DR360 BEV-TF 2 帧比单帧 −0.47 mAP（Table 7）；
Ego-Align 单独 −0.33 mAP（Table 8）——不检索、不验运动的时序融合是负资产。
3. **可靠性门控缺乏干净输入特征**：Sparse4D-Radar AMG 单独 −0.31 mAP（Table IV）；
CRT-Fusion Sunny 分箱 54.7 低于 CRN 54.8（Table 4）——门控与运动类机制都依赖前提证据质量。
4. **高遮挡/弱观测**：SGDet3D++ 遮挡分箱 Heavy(≥50%)
 AP@1m 仅 10.33→16.74（Base→Full，Table 6）——即使全套机制，重遮挡绝对值仍低 3 倍于轻遮挡；
AGR 在 Heavy 分箱只有 +1.56（vs Light +4.82，Table 6）——语义检索类机制的收益随遮挡递减。
5. **远距离稀疏回波**：Horizon3D 距离分箱 100-150m mAP 8.9（0-25m 36.5，Table 9）；
其自述失败案例：悬空交通标志几乎无 radar 回波、Gaussian 形不成（附录 E.2）。
6. **细长/大连续目标**：
Horizon3D 稀疏 Gaussian 难覆盖 elongated 车辆（附录 E.2，per-class 中 LVeh 低于 SpaRC）；
Doracamom 全体方法 Ped/LVeh 偏低归因遮挡+特征不完整（§C.1）。
7. **恶劣天气下 camera-only 崩塌**：
CRT-Fusion Night 分箱 BEVDepth 16.8 vs CRT-Fusion 33.0（Table 4）；
K-Radar LiDAR sleet AP3D 22.7（normal 52.3，−29.6，Table 4）
——radar 在这些区间是唯一稳定证据，这正是弱观测分层的动机出处。
8. **动目标速度估计（无显式速度利用时）**：Doracamom mAVE 0.6151（Table I）
vs 显式速度利用的 Sparse4D-Radar 0.3187（Table I）/SGDet3D++ 0.3350（Table 1）
——deformable attention 隐式处理动目标的代价比显式 Doppler/速度证据高约一倍。
9. **潜状态形态不匹配**：DriveWorld RSSM 预训练 −3.5 mAP（Table 1）
、ViDAR ray-casting 读出 −3.91 NDS（Table 1）
——1D/低维潜状态承载空间上下文失败是跨两个任务线的共同失败模式。
10. **长程规划/预测目标**：
Planning Limits——5 步 rollout 对 16-53 步外目标不可靠，完美预测下 92%→41%（Fig.1）
——任何"潜状态预测远期未来"的设想都撞这堵墙。
11. **外参漂移（相对鲁棒但非零）**：Doracamom ±10cm/±1.0° ODS 44.52→43.42（Table X）；
SGDet3D++ ±10°/±1.0m 保留 41.70 mAP（正文 §4.2）——小扰动可吸收，大扰动无方法宣称免疫。

---

## 3. 不同路线之间可互相借鉴什么？

**dense 记忆 → 学什么**：
OnlineBEV 证明单份 recurrent BEV 状态可用（+8.5 NDS from recurrent，Table IV）
，条件是学习式运动对齐（+1.0 NDS）+ 一致性监督（+0.5 NDS）；
R4Det DGTF 证明"DCN 对齐分支 + GRU 更新分支解耦"优于单门控（Table 6：
V2→V4 单调上升，SE 变体 3D mAP 反降 0.85）。**可输出给其他路线**：
解耦"对齐/更新"两职能的设计准则；"状态=观测门控聚合、非预测载体"的更新规则（H_t=(1−z_t)
⊙X_t+z_t⊙H̃_t，Eq.15）。

**稀疏实例记忆 → 学什么**：SGDet3D++ 的证据准入三件套（AGR/GCR/DVC）
+ 机制统计量（纯度 29.95%→58.87%，Table 4）+ 同容量 600-slot 对照（46.12→48.87，§4.3）；
Horizon3D 的 FPS 空间均匀采样优于 top-K 响应聚集（20.7/21.1/21.3，Table 7）；
Sparse4D 的 confidence_decay 软死亡（B 报告代码级，本轮未复读）。**可输出**：
证据准入的接口设计（谁有资格改状态）与"每 +X mAP 必须配一个中介统计量"的评测规范。

**双路（实例+场景）→ 学什么**：
Horizon3D 双路互补 +1.1 mAP/+1.1 NDS（Table 5，BEV 路单独 22.5/36.3、Gaussian 路单独 21.3/
36.0）；
4DR360 的"占据状态索引检索 + Doppler 修正"证明 dense 状态要配检索与运动验证才转正（Table 7
/8 四行阶梯）。**可输出**：
实例路与场景路的分工判据（长距稀疏靠场景路累积、动目标靠实例路运动）；
两路的记忆窗口可以不同（8 帧 vs 4 帧）。

**WM 预训练 → 学什么**：读出适配器决定正负（ViDAR Table 1：−3.91 vs +3.47）；
潜状态空间形态决定正负（DriveWorld Table 1：RSSM −3.5 vs MSSM +1.3）；
预训练收益在弱时序/小数据底座上放大、在强时序检测器上递减（UniPAD Table 3：
+7.7 NDS@50% 数据 vs MIM4D Table 3：Sparse4Dv3 仅 +0.6 NDS）；
预训练目标选占据型优于渲染型（UnO Table 2：mAP 52.3 vs 20.7/39.6）。**可输出**：
若做预训练线，先答三问——读出形态、状态形态、目标形态；
预期收益锚定 +0.5~+1 NDS 级（强时序底座）。

**保守替换（DVC）→ 学什么**：仅当当前径向运动与历史矛盾才替换（Eq.14），缺证据保留（96.11%）
，同预算 +2.75 mAP/mAVE −0.047（§4.3）；它本质上把"贝叶斯数据关联"压成了单点径向速度检验。
**可输出**：
这是概率 belief 机制的确定性下界实现——概率版至少要回答"软保留概率在哪些分箱超过硬阈值"，且
必须自带 DVC 同款统计量。

**object-centric 谱系 → 学什么**：slot 质量与下游成功的可测因果链（BSBW：
r=0.96/0.94 且高段饱和）；软几何偏置（SGB）给"结构化通道承担几何"提供比硬等变更稳的参数化；
SAVi++ 证明 object 分解需要强几何监督（深度）
才能上真实数据——对应我们"候选必须由当前观测证据初始化/更新"的设计。**可输出**：
候选质量的评测指标族（ARI/mBO 式 → 检测语境的纯度/绑定精度）。

**cross-pollination 的三个具体缺口**（文献里没人拼起来的组合）：
1. DVC 式径向检验 + Horizon3D 式双路记忆（实例路用 DVC、场景路用占据置信度衰减加权）
——没人做过双路各配各的门控；
2. VCS 软相似度（Sparse4D-Radar Eq.5）+ DVC 硬替换的融合（软权重升硬替换的滞回带）
——没人做过"软到硬的连续谱"消融；
3. 概率状态 + 弱观测分箱评测——所有门控论文都报了分箱（SGDet3D++ Table 6、CRT-Fusion Table 
4、4DR360 Table 5），但没有任何概率化状态参与其中。

---

## 4. 哪些问题目前还缺少充分验证？

1. **概率状态机制的必要性**：本比较语料内未见正反例对照。所有"保留/替换"决策都是硬规则或点估计；
SGDet3D++ DVC 是本语料中的同容量对照（600-slot）
，概率版从未被构造出来——B 报告 §5.2 判断经本轮核验维持。验证要求：
同容量、同门控位置、软硬连续谱（sample→mean / KL→0 / fixed-noise 式阶梯）
、弱观测分箱——文献没有模板，需自建（reset 文档 §6 一致）。
2. **BPTT 窗口长度**：无任何论文消融；
OnlineBEV 的 HTC 梯度阻断与 CRT-Fusion 的 detach 是代码级事实而非消融变量。
我们若报 BPTT0/BPTT1 对照，可作为候选贡献；在补系统检索前不声称“首个公开”。
3. **时序组件的正交分解**：
几乎全部论文做"串行累加"式消融（Horizon3D Table 2、RCBEVDet Table 4、4DR360 Table 6）
，无一做正交因子分解（对齐方式 × 记忆容量 × 门控位置的 2×k×m 网格）。
SGDet3D++ 的 box 门隔离（−1.89 mAP）是唯一单因子隔离案例。
4. **跨数据集泛化**：02 组中只有 RCBEVDet/++（nuScenes+VoD）与 R4Det（TJ4D+VoD）
各报两个数据集，但**没有一篇报"同一模型零改动跨两个 radar 数据集"**（各数据集独立重训）；
Horizon3D/SGDet3D++/4DR360/Sparse4D-Radar 全部单数据集或"各自适配口径"复现对比（SGDet3D++ 
Table 1 自述 adapted benchmark suite）。
5. **同容量对照的普及度**：只有 SGDet3D++（600-slot DVC）做了；
CRT-Fusion 的帧数消融（Table 8）与 Horizon3D 的采样策略消融（Table 7）
接近但都不是"记忆总容量固定、机制变"的对照。
任何新记忆机制的论文若不做同容量对照，2026 年的审稿标准已不接收（SGDet3D++ 抬高了验收线）。
6. **Doppler 证据的敏感性**：VCS 的相似度默认值 s 与半径 r=0.5 经验设定（正文 §C）
、DVC 的 τ_v 无扫描、4DR360 的位移上限 τ 无扫描——三个径向速度门控都缺超参敏感性报告；
Doppler 缺失/多径污染下的退化行为无人报告。
7. **预训练→检测的机制归因**：ViDAR Table 14（收益集中在 view-transform）
是唯一做了"预训练收益定位到模块"的论文；
DriveWorld/MIM4D/UniWorld 都只报端到端下游数字，"为什么有效"停留在假设。
8. **object-centric × 检测 AP**：04 组 6 篇全部无检测 AP；
BSBW 的"slot 质量→规划成功"相关分析是唯一质量-下游因果链，检测语境的对应实验（候选质量→AP 
分箱）不存在。
9. **radar 模态进 WM 预训练**：03 组 6 篇全部 camera(+LiDAR GT)；
radar 点云/多普勒作为预训练输入或监督的研究为零——我们若做，是第一例，但因此也无收益预期可依
据。
10. **单一来源数据点**：K-Radar 的天气崩溃结论（Table 4）只有 RTNH 一个基线；
OnlineBEV 的 recurrent 正面结论只有其自己的 Table IV；
CRT-Fusion "camera-only 负增益"只有 Table 5 一行——这些关键结论都是单点证据，被后续论文复测
的次数为零（Horizon3D Table 1 复现 CRT-Fusion 为 28.8 NDS@TruckScenes，算间接的跨域复测，且
结果更差）。
