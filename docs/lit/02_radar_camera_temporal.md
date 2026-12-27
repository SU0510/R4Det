# 02 · Radar-Camera 时序融合论文卡（10 篇）

> 用途：新对话可直接加载本文件获得 radar-camera 时序方向的论文设计与代码储备。
> 核验说明：所有"主要结论"数字均由本轮从 arXiv PDF（pypdf raw 抽取）逐表抄录并注明表号；
> 与 `docs/agent_reports_20261109/B_external_survey.md`（下称 B 报告）
> 数字不一致处在"核验状态"中标注。
> 生成日期：2026-11-10。中间产物（PDF 与抽取文本）在 /tmp/lit_cards/。

---

### CRT-Fusion（NeurIPS 2024）— arXiv 2411.03013（v3, 2024-12-11）
**一句话定位**：
把"逐 BEV 像素速度预测 + 运动引导的时序 warp 融合"塞进 radar-camera BEV 检测器，证明该机制
只有在 radar 速度监督下才转得起来。

**研究问题**：radar-camera BEV 融合（CRN/RCBEVDet 一系）
都是单帧融合，动态目标跨帧错位无人处理；与 CRN（单帧融合 SOTA）
、SOLOFusion（camera-only 长时序）竞争。

**方法（机制细节）**：三模块。① MVF：RCA（Radar-Camera Azimuth attention）
把 radar BEV 特征按方位角分组（每像素取 M 个最近方位 radar 特征，Eq.1-3）
，MLP+softmax 加权注入图像透视特征后再做深度预测（雷达在深度预测"之前"介入，区别于 CRN 的占
用网格修正深度）；BEV 域再用 gated fusion 融合 radar/camera BEV。② MFE：
在融合后 BEV 上并行两个头——逐像素速度头（2×X×Y）+ 物体占据头（1×X×Y）；
GT 由"BEV cell 物理框与投影 GT 框的 IoU 比 r(x,y)≥τiou=0.5"定义（Eq.4-6）
，正样本监督 GT 速度与占据。③ MGTF：
memory bank 保存"已过 MGTF 的累积 BEV 特征"（非原始帧特征）；
对 |v|>τv=1.0 m/s 的像素做 Δ=v·ts 的整数格位移（Eq.7-8，rounding 取邻值平均）
，位移后 concat 下一帧特征并与下一帧占据图 Ot−k+1 逐元素相乘过滤无效区（Eq.9）
，迭代 N 次，最后 1×1 conv。注意：warp 用的是学到的速度场，占据门用下一帧的占据图。

**实验设置**：nuScenes（700/150/150），BEVDepth 基座；
radar 分支累积过去 6 个 sweep，PointPillars 随机初始化；R50 256×704、BEV 128×128；
R101/ConvNeXt-B 512×1408、BEV 256×256；AdamW lr 2e-4（R50）/1e-4，batch 16（R50）
/12，24 epochs，两阶段：前 6 epochs 不带 MGTF、后 18 全模型；Step Decay，grad clip 5；
增广含随机丢 radar sweep/点；主表不用 CBGS、不用 GT-AUG（附录 B）。

**主要结论（数字+表号）**：
- val R50+CBGS：NDS 59.7 / mAP 50.8；R101：62.1 / 55.4（Table 1）。test ConvNeXt-B：
64.9 / 58.3，TTA 后 65.6 / 58.9（Table 2）。
- 组件消融（Table 3）：
BEVDepth 47.5/35.1 → baseline（BEVDepth 去 CBGS + SOLOFusion 式长时序，camera-only）
47.4/37.8 → +BEV Fusion 55.4/47.8 → +RCA 56.1/48.9 → +MFE&MGTF 57.2/50.0。
- **MFE&MGTF 在 camera-only 上是负增益**：
BEVDepth 加 MFE&MGTF 47.4/37.8 → 46.9/37.3（NDS −0.5，mAVE 0.312→0.349）；
在 CRT-Fusion（有 radar）上是 +1.1 NDS/+1.1 mAP（Table 5）。
- 帧数消融（Table 8）：
0 帧 50.4/44.4 → 1 帧 55.1/47.1 → 6 帧 57.2/50.0 → 8 帧 57.3/49.7（mAP 7 帧后回落）。
- 天气分箱（Table 4，R101，Car mAP 口径见原文说明）：Night：
BEVDepth 16.8 / CRN 30.4 / CRT-Fusion 33.0；Sunny：CRT 54.7 < CRN 54.8（唯一输的分箱）。
- 视角变换消融（Table 6，单帧 CRN 基座）：RGVT 48.6/41.3、RVT 48.2/41.4、RCA 50.5/41.7。
- 超参（Table 9）：τP=0.25、τB=0.05、τv=1.0、RCA 匹配 128 网格最优。

**消融要点**：证明了（a）
逐像素速度 warp 在无 radar 速度监督时学不好（Table 5 是全方向最关键的行）；（b）
MFE&MGTF 的 +1.1 是在"已有 SOLOFusion 式长时序"之上叠加的边际值。没证明：
MGTF 相对"简单 ego warp + 门控"的单独贡献（Table 3 中 MFE&MGTF 是捆绑消融，未拆 MFE 与 MGT
F）；也没与实例级传播（StreamPETR 式）对照。

**假设与局限**：论文自述 limitation：计算成本随时序帧数线性增长（并行融合结构）
，建议未来改 recurrent 结构（§5）；峰值显存 3.754GB@7 帧 vs CRN 4.342GB（Table 10）。
隐含假设：radar Doppler/多 sweep 累积可用（速度头依赖 radar 信号学）；
nuScenes 2Hz keyframe、0.5s 步长下 1.0 m/s 的运动阈值成立。

**代码**：
github.com/mjseong0414/CRT-Fusion，31★，Apache-2.0，最后 push 2024-12-05（本轮 API 核验）。
关键文件 `mmdet3d/models/detectors/crtfusion.py`：`fuse_history`（L305 起）：
occ_mask=occ_pred>occ_mask_th（L324）、`his_occ_feat.detach()`（L345）
、his_motion detach（L347）、运动阈值 warp `sqrt(vx²+vy²)>motion_th`（L411）
、ego 补偿矩阵 rt_flow_p2c（L395-397）、motion_gating 逐帧学习权重（L429-430）。
以上行号为本轮实读（main 分支）。

**对 R4Det 的可用点与警告**：
- 可用：
Table 5 是"概率/运动状态机制必须先有可靠速度证据"的文献级反例——我们在 CBM/SGCB 中若加入运动
一致性门控，必须先验证速度证据质量（radar Doppler 有则乘势，无则该分支是负资产）。
- 可用：占据阈值筛 cell + detach + FIFO + sweep_time 的稀疏记忆实现（fuse_history）
可作为 CBM 候选记忆的确定性对照实现参考。
- 警告：MGTF 的状态是"观测特征的门控累积"，从不充当预测载体；
不要把它的正增益读成"潜状态预测有效"的证据。
- 警告：CRT-Fusion 在 TruckScenes val 上被复现为 28.8 NDS/16.9 mAP（Horizon3D Table 1）
——换域时密度 BEV 记忆的代价会放大。

**核验状态**：以上全部数字本轮直接抄自 arXiv 2411.03013v3 PDF 表格（Table 1-10 已逐一核对）
。B 报告所引"camera-only 负增益 47.4→46.9（Table 5）""双路 +1.1"与本次一致；
B 报告把 MGTF 叫"Motion-Guided Temporal Fusion"，与论文一致。未见出入。

---

### RCBEVDet（CVPR 2024）+ RCBEVDet++（期刊扩展版）— arXiv 2403.16440 / 2409.04979
**一句话定位**：radar 专用 backbone（RadarBEVNet）+ 可变形交叉注意力 BEV 对齐（CAMF）；
++ 版把融合从 dense BEV 搬进 sparse query 流水线，是"query 级 radar 采样 > dense 融合"这一
结论的最干净对照。

**研究问题**：radar 点被当 LiDAR 用（PointPillars）浪费了 RCS/Doppler 先验；
BEV 融合的对齐精度受 radar 定位噪声限制。++ 版继续问：
sparse query 检测器（SparseBEV/StreamPETR 系）该怎么接 radar？

**方法（机制细节）**：
- RadarBEVNet：双流（PointNet 式 point 分支 + transformer 分支，S=3 blocks）
+ Injection/Extraction 交叉注意力互注（Eq.5-6）+ DMSA 距离调制注意力（Softmax(QKᵀ/√d − βᵢD²)
，β 可学，β=0 退化为 vanilla attention，Eq.3-4）
+ RCS-aware BEV encoder（用 RCS 作物体尺寸先验把单点特征散布到多像素）。
- CAMF（dense 版）：
radar BEV 为 query、camera BEV 为 key/value 的双向可变形交叉注意力对齐（Eq.9-10）
→ concat → CBR 多层卷积融合（对齐-再融合，alignment-then-fusion）。
- ++ 版 sparse fusion：
把 camera sparse query 特征经 3D 绝对位置投影到 BEV 双线性采样出 sparse radar 特征；
图像 sparse 特征对 dense radar BEV 用 deformable attention，radar sparse 特征对图像 sparse
 特征用普通 cross-attention（Eq.11）
，最后**一层线性层融合**（1D 稀疏特征不需要 dense 的 channel+spatial 融合）。
- 时序（v1 主配置）：
BEVDepth 相机流上"累积前帧 BEV 特征与当前帧 concat"+ BEVDet4D 式额外 BEV encoder 调整（即无
运动对齐的朴素拼接路线，靠 radar 补运动信息）。

**实验设置**：nuScenes；两阶段训练（先训相机流，冻结后训融合）；12 epochs AdamW；CBGS；
BEVPoolv2 加速；radar 多 sweep 累积、特征含 RCS+Doppler（GRIFNet/CRN 口径）；
R50 256×704、BEV 128×128；推理 FPS 在 RTX3090 单卡 FP16 测。
++ 版消融统一在 R50/256×704/128×128。

**主要结论（数字+表号）**：
- v1 val（Table 1）：R50 56.8/45.3（NDS/mAP）
，mAVE 0.220（CRN 同骨干 56.0/49.0 但 mAVE 0.344——RCBEVDet 用 radar 换速度精度）；
V2-99 test（Table 2）63.9/55.0。
- v1 组件消融（Table 4）：BEVDepth 47.5/35.1 → +Temporal（朴素 BEV 累积）
51.9/40.5（+4.4/+5.4）
→ +PointPillar+BEVFusion 53.6/42.3 → +RadarBEVNet 55.7/45.3（+2.1/+3.0）
→ +CAMF 56.4/45.6（+0.7/+0.3）→ +Temporal Supervision（多帧辅助损失）
56.8/45.3（**NDS +0.4、mAP −0.3**）。
- v1 传感器失效（Table 7，Car mAP，随机丢输入）：表行原值——CRN(R) 64.3/57.0/43.8
（丢 0/1/3 个 radar），RCBEVDet(R) 71.6/66.1/62.1；两文正文均称 CRN 三档分别降
4.5/11.8/25.0 mAP、RCBEVDet 只降 0.9/6.4/10.4 mAP——注意正文增量与表行差值不完全
对得上（可能口径为另一组 drop 数），引用时以表行原值为准。
- ++ val（Table I）：R50 60.4/51.9（vs v1 56.8/45.3）；++ test（Table II）：
V2-99 68.7/62.6（在线口径）；ViT-L 72.7/67.3 带 † 标记（†=uses future frames，
离线口径，无 TTA/集成；摘要精确值 72.73/67.34 即同一行）。
- ++ sparse fusion 消融（Table IX）：
SparseBEV 基线 54.5/43.2 → 仅 DeformAttn 对齐 55.7/45.5（+1.2/+2.3）
→ +radar query 采样 58.1/49.7（**+2.4/+4.2**）
→ 位置编码换 sine 60.0/51.6 → 融合层换 linear 60.4/51.9。
- ++ 雷达噪声注入（Table XII）：x/y 加 U[−1,1] 噪声，RCBEVDet NDS 56.8→55.5（−1.3）
，CRN 56.0→53.7（−2.3，mAP −5.1）。
- BEV 分割（Table III）：R101 62.8 mIoU（超 BEVCar 61.0）；MOT test（Table IV）：
AMOTA 59.6 / AMOTP 0.713。

**消融要点**：证明了（a）radar query 级采样的收益（+2.4 NDS/+4.2 mAP）
大于 dense 对齐（+1.2 NDS），且 sparse 特征只需线性融合（Table IX）；（b）
多帧辅助时序监督 ≈0（Table 4 最后一行）——B 报告"时序 supervision ≈0"的直接出处；（c）
对齐-再融合 > 融合-再对齐（CRN MDCA，Fig.9 + Table XII）。没证明：
朴素 BEV 累积 (+Temporal +4.4 NDS) 与 radar 融合 (+2.1/+3.0)
 的交互项——两条链是串行相加，未做正交因子分解。

**假设与局限**：隐含假设：相机流先单独训练好再冻结（两阶段），radar 分支不参与第一阶段；
CBGS 恒开；v1 的时序是无对齐拼接（依赖 BEVDet4D 的 offset 回归路线）
，动态目标位移仍靠 radar mAVE 优势兜底。
论文未讨论 4D radar 高程信息利用（v1 用的是普通毫米波雷达点云口径）。

**代码**：
github.com/VDIGPKU/RCBEVDet，274★，无 LICENSE 文件，pushed 2025-12-10（本轮 API 核验）；
B 报告指出其以 zip 分发、无 git 源码树——本轮未深读代码，标注"未读"。

**对 R4Det 的可用点与警告**：
- 可用：Table IX 的阶梯（无对齐 → dense 对齐 → query 级采样）可直接搬进 SGCB 消融设计：
SGCB 逐 anchor 读 radar BEV 特征本质就是"query 级采样"，文献里它比 dense 融合收益大 2 倍——
这是我们已有设计的背书。
- 可用：Table 4 最后一行（时序监督 ≈0）
是"给中间时序状态加辅助损失未必有用"的证据，与本项目 wm 系列实验的多帧辅助损失结论互证。
- 警告：RCBEVDet 的 +4.4 NDS 时序增益建立在无对齐拼接 + offset 回归上（BEVDet4D 路线）
，K-Radar/TJ4D 类高动态场景不可直接移植。
- 警告：
++ 的 ViT-L 72.7 NDS 依赖 SparseBEV 底座与 DDAD/DD3D 预训练权重，与 KITTI 口径的 R4Det 不可
比。

**核验状态**：所有数字本轮抄自 2403.16440（v 最后版 PDF，Table 1-7）
与 2409.04979v1（TABLE I-XIV）。B 报告引用"query 级 +2.4 NDS/+4.2 mAP（Table IX）
""时序监督 ≈0（Table V）"——本次核验：++ 版中该表编号是 TABLE IX（正文 5.3.4）
，B 报告的"Table V"对应的是 v1 论文的 Table 4（组件消融）
与 ++ 版 TABLE V 同一内容，编号口径不同但数字一致。无实质出入。

---

### Horizon3D（ECCV 2026，Springer LNCS 版式）— arXiv 2606.31096
**一句话定位**：
Gaussian 实例路 + 稀疏 BEV 路的双路时序融合，专攻 TruckScenes 高速长距（150m）
场景，是"实例级与场景级记忆互补"的正面证据。

**研究问题**：dense BEV 在 150m 量程下算力爆炸、query 系缺场景级上下文；
如何在不建 dense BEV 的前提下同时拿到物体级细节与场景级上下文，并解决高速大位移。

**方法（机制细节）**：三模块。① KGGI：radar 支路把 radar 关键点（峰值网格）
作为 K_r 个 Gaussian 初始化位置；
camera 支路 2D keypoint head + depth head 出逐像素 objectness×depth 置信度，top-K_c 提升到
 3D 投影 BEV 作 K_c 个初始化；另加 K_rand 随机初始化补覆盖。
每个 Gaussian 参数 (m∈R², s∈R², θ, o, v∈R²)+特征 f（Eq.1）。② OCSF：
L 层 Multimodal Gaussian Encoder——以 m 为参考点、按 (s,θ)
 生成采样点 + 可学习 offset，对 radar BEV 与多视角图像做 deformable cross-attention（Eq.2，
图像采样需从 f 额外预测高度再投影）；2D 稀疏卷积让邻近 Gaussian 交互（Eq.3）
，每层回归 s/θ/o/v； refine 后按 2D 协方差 splat 到 BEV（Eq.4-5 占据概率 α(p)=1−∏(1−aᵢ(p))）
，占据 >τ 的 cell 用 Gaussian 加权池化出 object-centric BEV 特征（Eq.6）
，与稀疏 radar BEV 做 union+gating+submanifold 稀疏卷积融合。
占据监督用外扩 margin ε=4.8m 的 GT 框。③ DPTF：BEV 路——占据头+速度头（tight mask 监督）
筛前景 cell 存 memory bank，历史帧 ego 对齐 + 速度 warp（Eq.8）
，带 Δt 时间嵌入后稀疏卷积融合（过去 8 帧）；
Gaussian 路——Active Gaussian 集经 FPS 采成 History Gaussian Set（过去 4 帧，FIFO）
，per-Gaussian 速度监督"贡献最大的占据 cell 的 GT 速度"（Eq.9）
，ego+速度 warp 后并入下一帧 KGGI 的初始集合，再过 OCSF；
合并集上加 temporal self-attention。

**实验设置**：TruckScenes（747 scenes，4 相机+6 LiDAR+6 4D radar，150m 量程，官方 mAP/NDS）
；相机 V2-99（FCOS3D 初始化，following SpaRC）/R50；
radar 累积过去 10 sweeps、VoxelNeXt backbone；两阶段：单帧（KGGI+OCSF）
24 epochs → 加 DPTF 再 24 epochs；AdamW lr 1e-4 wd 1e-2；
BEV 路聚合过去 8 帧、Gaussian 路保留过去 4 帧。

**主要结论（数字+表号）**：
- val：R50 256×864：37.4 NDS/23.6 mAP（vs SpaRC 35.4/22.5，CRT-Fusion† 28.8/16.9）；
V2-99 640×960：38.4/24.1（Table 1）。test V2-99：
41.8/27.7 vs SpaRC 37.4/27.2，超 CenterPoint-V LiDAR 基线（41.0/26.7）（Table 1）。
- 组件消融（Table 2）：R-only 12.8/27.1 → +OCSF(random init)
 17.7/32.5 → +KGGI 20.3/35.4（+2.6/+2.9）→ +DPTF 23.6/37.4。
- 初始化策略（Table 3）：random 17.7/32.5；keypoint-only 19.2/34.3；
keypoint+random 20.3/35.4（混合再 +1.1）。
- 双路消融（Table 5）：BEV 路单独 22.5/36.3；Gaussian 路单独 21.3/36.0；
双路 23.6/37.4（互补 +1.1/+1.1）。
- 速度补偿（Table 6）：BEV 路 +1.4 mAP/+0.6 NDS；Gaussian 路 +0.7 mAP/+1.2 NDS。
- Gaussian 采样策略（Table 7）：random 20.7/35.8 < top-K(opacity)
 21.1/35.9 < FPS 21.3/36.0。
- 距离分箱（Table 9，mAP/NDS）：0-25m 36.5/43.0；25-50m 23.3/37.8；50-100m 17.0/32.7；
100-150m 8.9/18.4（BEVFusion 100-150m 7.4/13.9）。
- 效率（Table 8/15）：
FPS 8.5、3.236GB、总延迟 117.7ms（CRT-Fusion 2.9 FPS/7.58GB/338.8ms，其中时序融合 138.4ms）
。
- ε 消融（Table 12）：0.8→4.8m 单调升（18.6→20.3 mAP），6.4m 回落；
temporal self-attn +0.6/+1.1（Table 13）；
encoder 层数 L=2 最优（L=4 提 +0.7 mAP 但延迟翻倍，Table 14）。

**消融要点**：证明了双路互补、FPS 空间均匀采样优于 top-K 响应聚集（并给出机制解释）
、外扩占据监督带上下文增益。没证明：
Gaussian 路单独 vs 一个等参数量的 query 传播基线（SpaRC）
在同框架下的对照——双路的"实例级增益"没有与成熟实例级方法直接对表；
Gaussian 记忆的梯度处理（detach 与否）论文未说明。

**假设与局限**：论文自述失败案例（附录 E.2）：细长连续几何（其他车辆）
难被稀疏 Gaussian 覆盖；悬空交通标志几乎无 radar 回波、Gaussian 形不成。隐含假设：
4D radar（高程可用）、keypoint head 质量依赖 FCOS3D 初始化；TruckScenes 标注 2Hz。
ego pose 显式用于对齐（Eq.8）。

**代码**：geonhobang/Horizon3D——B 报告核查为仅 README、代码未放出；
本轮未在 GitHub API 名单中复查该仓（与 RadarDistill 同作者 geonhobang）
，卡片按"论文级"记录，代码条目标"未放出/未读"。

**对 R4Det 的可用点与警告**：
- 可用：双路互补 +1.1/+1.1（Table 5）支持我们"候选级实例记忆（CBM/SGCB）
+ 场景级 RSSM"并存的架构叙事——实例路与场景路有文献先例可引。
- 可用：FPS vs top-K（Table 7）直接指导 CBM 候选采样策略：
若现在用 top-conf 采样，可加一个空间均匀（FPS/分桶）变体作单变量对照。
- 可用：Table 9 距离分箱 + Table 6 分路速度补偿是弱观测分层的现成模板。
- 警告：Horizon3D 全部建立在 TruckScenes；nuScenes/KITTI 口径下"150m 长距"优势不适用；
其 Gaussian 路实现细节（记忆梯度、合并策略）论文未给全，复现成本高。

**核验状态**：所有数字本轮抄自 2606.31096 PDF（Table 1-15）。B 报告差异两处：
① B 称速度补偿"BEV 路 +1.4 mAP，Gaussian 路 +0.7 mAP/+1.2 NDS，Table 7"——实为 Table 6（Tab
le 7 是采样策略）；
② B 称 KGGI "+2.6 mAP/+2.9 NDS vs 随机初始化"——来自 Table 2（KGGI 替换随机初始化）
，Table 3 的 keypoint-only 差值是 +1.5/+1.8，B 未混用，一致。venue：
B 报告记 ECCV26，PDF 页眉为 Springer LNCS 格式（"G. Bang et al."）
，与 ECCV 一致，本轮未在 abs 页找到 comments 字段，venue 按 B 报告口径保留并注明。

---

### Sparse4D-Radar（2026，未标注 venue）— arXiv 2607.04098
**一句话定位**：Sparse4D 系 query 传播骨架接 4D radar-camera 的稀疏融合版；
贡献是把"速度一致性采样 VCS + 模态可靠性门控 AMG"做成即插即用件，并给出 AMG 单独使用为负的
干净教训。

**研究问题**：OmniHD-Scenes 上的 4D radar-camera 周视检测；
竞争 BEVFusion/RCFusion/RCBEVDet/Doracamom（dense BEV 系）。
要点是"稀疏 query 框架 + radar 物理量（速度/功率/SNR）的直接利用"。

**方法（机制细节）**：Sparse4D 系骨架：
anchor+instance 双表示、初始 anchor+instance、级联 decoder（self-attn + deformable fusion 
+ FFN + refinement，×5），末层输出缓存传播到下一帧作时序先验（recurrent，论文 §III-A）。
核心 Deformable Fusion 四步：
keypoint 生成（anchor 几何固定点 + instance 特征经线性层预测的 learnable 点）
→ 投影到图像/点云坐标系双线性采样（Eq.1-2）→ 层级加权融合（W=MLP(Fins+Eanc[+Ecam])，Eq.3-4）
→ 模态融合（concat+linear+dropout）。VCS（Velocity-Consistency Sampling）：
anchor 速度广播到各 keypoint，ball query（r=0.5m）
取邻域 radar 点速度平均池化，共享权重速度编码器出嵌入，相似度 S_vel=σ(E_key⊙E_rad/√C)
（域内）/默认值 s（域外）（Eq.5）
，逐 keypoint 乘到 radar 特征上——即"keypoint 速度与邻域 radar 速度一致才信任该 radar 特征"。
AMG（Adaptive Modality Gating）：G=σ(MLP([F″img; F″pts]))，F_fusion=MLP(G⊙F″img+(1−G)⊙F″pts)
（Eq.6-7）。损失：Focal cls + L1 box（含速度）+ Masked-L1 深度（LiDAR 投影）
，权重 2.0/0.25/0.2。

**实验设置**：OmniHD-Scenes（六相机+六 4D radar+128 线 LiDAR；
200 clips 标注、11,921 keyframes，8,321 训练/3,600 测试；4 类；检测范围 ±60m×±40m）；
图像 544×960；radar 3 帧累积、特征 [x,y,z,vx,vy,power,snr,Δt]；
除图像 encoder 用预训练外全部从头，100 epochs，AdamW lr 6e-5，cosine；
RTX A6000 训练、4090 测速。

**主要结论（数字+表号）**：
- test（Table I）：Base 47.01 mAP/57.25 ODS/mAVE 0.3368；Acc 47.57/58.35/0.3187；
vs Doracamom 39.12/46.22（+7.89 mAP/+11.03 ODS）；LiDAR 对照：
PointPillars L-128 61.15/55.54、L-32 57.24/52.66。
- 恶劣天气（night+rain，Table II）：Base 49.05/58.58，Acc 48.42/58.61（ODS 反而最高）。
- 效率（Table III）：Base 11.5 FPS/472.06 GFLOPs/53.47M；Acc 8.7 FPS/482.96G/55.46M；
Doracamom 4.2 FPS/1842.41G。
- 模块消融（Table IV，Base 已含 Deformable Fusion）：VCS 单独 +0.51 ODS/+0.03 mAP（8.9 FPS）
；AMG 单独 +0.06 ODS/**−0.31 mAP**；两者合用 +1.10 ODS/+0.56 mAP（47.57/58.35）。
- 特征采样消融（Table VI）：w/o offset 47.01/57.25；Shared offset 46.61/57.18；
Level-wise offset 44.08/56.22（mATE/mASE 最好但算力不可行）；
VCS 47.04/57.76（mAOE 0.3081、mAVE 0.3234 最低）。
- 融合方式消融（Table VII）：Concat 47.01/57.25；Attention（cross-attn 互查）40.22/53.43；
AMG 46.70/57.31（ODS/各误差最好，mAP 略低于 Concat）。

**消融要点**：证明了（a）VCS 的价值在 ODS/朝向/速度而非 mAP；（b）**可靠性门控（AMG）
没有干净几何特征做前提时是负贡献**（−0.31 mAP）
，与 VCS 合用才转正——对任何"先加 gating"方案的最直接警告；（c）
在稀疏 query 框架里 cross-attention 融合大幅劣于简单 concat/门控（Table VII）。没证明：
VCS 与 SGDet3D++ DVC 式"径向速度一致性"的差别（VCS 是软相似度权重、DVC 是硬替换规则）
，二者没有同台。

**假设与局限**：论文自述 limitation：
模块带来算力开销、4D radar 特性利用不充分、radar 特征提取次优（§V Conclusion）。隐含假设：
LiDAR 投影深度监督可用（Ldepth）；
OmniHD-Scenes 的 Doppler 为补偿后绝对速度（vxr,vyr 特征口径）；
100 epochs 长 schedule（对比 nuScenes 系 12-24 epochs）。

**代码**：B 报告核查未公开；本轮未在 GitHub API 名单复查，标"未公开/未读"。

**对 R4Det 的可用点与警告**：
- 可用：AMG 负增益（Table IV）
是本项目所有 gating 类改动的"先决条件"证据——SGCB/CBM 若加可靠性门控，必须先保证门控输入特征
（如 Doppler 一致性、回归残差）本身干净，否则纯负。
- 可用：
VCS 的"keypoint 速度 ↔ 邻域 radar 速度相似度"构造可直接改造成 CBM 候选的证据分（软权重而非
硬阈值），作为 DVC 硬规则之外的第二个确定性对照。
- 警告：其 mAVE 0.3187 依赖 OmniHD-Scenes 的 Doppler 特征质量；
KITTI 口径 radar（无 Doppler 或有限 Doppler）下不可期待同量级速度收益。
- 警告：100 epochs + 大分辨率 + 多帧累积的 schedule 与 KITTI 18e 管线不可比；
对比数字（vs Doracamom +7.89）只在 OmniHD 测试集内成立。

**核验状态**：所有数字本轮抄自 2607.04098 PDF（Table I-VII）。
B 报告"AMG 单独 mAP −0.31、合用 +1.10 ODS/+0.56 mAP（Table IV）"与本次一致。无出入。

---

### SGDet3D++（ICLR 2027）— arXiv 2609.27671
**一句话定位**：
把"每个 query 的语义检索、几何精修、时序继承"全部锚定到 anchor 自身的 4D radar 证据上（AGR
/GCR/DVC 三接口）；DVC 是"历史保守替换"的最强确定性对照，带同容量对照与机制统计量。

**研究问题**：radar return 大多不属于任何目标（噪声/杂波）
，如何让每个决策接口只用"属于当前假设"的证据。前作 SGDet3D（RA-L 2025）竞争。

**方法（机制细节）**：三接口。① AGR（Anchor-Grounded Semantic Retrieval）：
半径 ρ+yaw 对齐 3D box 成员测试把 return 分配给 anchor（Eq.5 附近）
，池化成 anchor 级证据向量 eᵢ=Φ_AGR(dᵢ)
，经 Φq 注入图像 deformable retrieval 的权重（Eq.6-7 附近）
——box 门把"目标回波纯度"从 29.95% 提到 58.87%。② GCR（Geometry-Consistent Refinement）：
保留至多 K_r 个最近关联 return，逐 return 编码（anchor 局部几何 + 强度/质量/龄期/径向 Dopp
ler，Eq.9）成 radar-token 序列，anchor feature 作 query 做带 mask 的 attention（Eq.10-11）
，结果 concat 进 box 精修表示——radar 作为可学习的证据场而非硬阈值。
③ DVC（Doppler-Verified Correspondence）：
decoder 存高置信特征+anchor 作 M 个历史槽（与当前 query 槽共享 bank index）；
ego pose+timestamp 对齐历史 anchor；
在支撑半径 ρ_DVC 内取最近 return r*_a，把 anchor 平面速度投影到该 return 视线方向得预测径向
速度 ν̂_a（Eq.13），与 ego 补偿后的 return 实测径向速度 ν(r*_a)
 比较，|ν̂−ν|>τ_v 判矛盾 z_a=1（Eq.14）；
矛盾则用第 k 个新鲜初始化的当前特征/anchor 替换该历史槽，否则保留；
**无 radar 证据时保留历史**；无可学习参数、无匈牙利匹配。

**实验设置**：
OmniHD-Scenes（改编 benchmark suite，所有对比方法共享 val split/输入/量程/评测器）
+ ManTruckScenes（4 类商用卡车场景）；MMDetection3D、AdamW、混合精度、4× RTX PRO 6000；
SGDet3D 基准行是单次指定 run，消融中的 Base 是 3 次独立 run 均值（±std）；
4DR360 的 ManTruckScenes SGDet3D 数字（†）转引自其论文。

**主要结论（数字+表号）**：
- OmniHD-Scenes test 口径（Table 1）：
SGDet3D++ 48.87 mAP/58.22 ODS/mAVE 0.3350/9.5 FPS vs 4DR360 45.05/51.40/0.6013/4.5 FPS；
Car 72.02、Ped 24.50、Rider 62.17、LVeh 36.78。
- ManTruckScenes（Table 2）：
56.39 mAP/62.19 NDS/mAVE 0.5749/15.1 FPS vs 4DR360 49.57/52.97。
- 恶劣条件（Table 3，night+rain）：49.95 mAP/58.86 ODS vs Doracamom 41.86/48.74。
- 机制统计（Table 4）：AGR heavy-occ AP@1m 10.33→11.89（+1.56）；
box 门目标回波纯度 29.95%→58.87%（+28.92），外来回波 7.15%→1.16%；
DVC 运动矛盾 F1 0.62→10.61，矛盾仅占合格历史的 0.31%，保留 96.11% 一致历史、矛盾召回 75.90
%。
- 组件消融（Table 5，3-run 均值±std）：Base 40.43±0.28/47.82±0.54；+AGR 43.94/51.24；
+GCR 44.56/52.07（单项最大）；+DVC 单独 42.29/49.74；AGR+GCR 45.68/54.59；
全开 48.87/58.22（AGR+GCR 合计 +5.25 mAP，DVC 再 +3.19）。
- 遮挡分箱（Table 6，AP@1m，按多视角投影遮挡率）：Light(<20%)
 Base 41.15 → w/AGR 45.97（+4.82）→ Full 51.24；Moderate(20-50%) +3.29；Heavy(≥50%) +1.56。
- 同容量对照：
固定 600-slot 记忆预算，DVC 使 mAP 46.12→48.87、mAVE 0.3820→0.3350（正文 §4.3）。
- box 门隔离：去掉 yaw 对齐 box 成员测试（只留半径）−1.89 mAP/−2.08 strict AP@1m。
- 资源（Table 7，A6000）：
4.2GB/66.2ms/60.7M/306.3 GFLOPs（4DR360 15.4GB/181.8ms/140.1M/1936.8G）。
- 外参扰动：
±10°/±1.0m 时保留 41.70 mAP/52.76 ODS，超独立训练对照 +10.67/+12.56（正文 §4.2 末）。

**消融要点**：这是 02 组里消融形态学最完整的论文：
3-run 均值±std、同容量 600-slot 对照、机制统计量（纯度/矛盾召回/保留率）
、遮挡分箱、box 门隔离、资源表。没证明：DVC 的 τ_v 敏感性（正文未给 τ_v 扫描）；
"概率版 DVC"（软保留概率）未探讨——这正是本项目主张的空白。

**假设与局限**：隐含假设：loader 提供的径向速度已经 ego 补偿（Eq.14 用 ν(r*_a)）；
Doppler 只解释为径向量（明确拒绝把 Doppler 当 unconstrained BEV 速度）；
memory 槽与当前 query 槽一一对应（无额外缓存）。论文没有专门 limitations 节（ICLR 格式）
，future work 提到 VLA 扩展。
注意 Table 1/2/3 的对比数字为各论文自报数字的"改编统一口径"复现/转录，非全部同环境重训。

**代码**："Code will be released"，截至本轮未见公开仓库；标"未公开/未读"。

**对 R4Det 的可用点与警告**：
- 可用（最重要）：
DVC 是 CBM 概率 belief 机制必须击败的确定性对照——同 600-slot 预算、同门控位置、自带机制统计
量（矛盾召回 75.90%/保留率 96.11%）可直接复用为探针指标。
我们若拿不出"同预算下概率 > DVC 硬阈值"的分层证据，机制主张不成立。
- 可用：Table 4 的机制统计形式（纯度、F1、保留率）
+ Table 6 遮挡分箱 = 2026 弱观测分层的标准动作，可直接搬进实验协议。
- 可用：DVC 的径向速度投影（Eq.13）
说明 Doppler 应作为标量证据参与门控，而不是当 2D 速度场——与我们 radar 分支的速度证据口径一
致。
- 警告：
其 OmniHD 数字是"改编 benchmark suite"口径，与 Sparse4D-Radar 原论文数字（同方法 RCBEVDet 
在两文中 ODS 45.04 vs 45.41）有微差，跨论文对比要回到各自原文口径。

**核验状态**：所有数字本轮抄自 2609.27671 PDF（Table 1-7 与正文 §4.2/4.3）。
B 报告引用（DVC 同容量 46.12→48.87/mAVE 0.382→0.335、纯度 29.95→58.87、保留 96.11%、矛盾召
回 75.90%、box 门 −1.89、遮挡 +4.82/+3.29/+1.56、AGR+GCR 后 DVC +3.19）全部与本次一致；
B 报告"58.87% 目标回波纯度"在 Table 4 为 Gate 行。venue：
B 报告未标注，本次从 PDF 页眉确认 "Published as a conference paper at ICLR 2027"。
无数字出入。

---

### 4DR360（2026，未标注 venue）— arXiv 2607.09629
**一句话定位**：
把语义占据作为"持久场景状态"而不是终端输出，用占据状态索引检索历史 + Doppler 修正 warp（DT
F）；给出了"naive 2 帧 BEV 时序为负、状态引导检索转正"的最干净对照表。

**研究问题**：4D radar-camera 全场景感知（检测+占据联合）；
与 SGDet3D/HGSFusion/Doracamom 竞争（OmniHD-Scenes 与 ManTruckScenes）。

**方法（机制细节）**：特征提取（image BEV + radar BEV 双向 deformable attention 融合）
→ 粗到细 voxel 层级携带场景状态。① State 路：
占据作为中间状态逐 stage 传播 + occupancy-aware voxel recovery。
② SBE（State-guided BEV Enhancement）：state-guided self-attention/cross-attention（L 层）
把显式状态回灌 BEV。③ DTF（Doppler-guided Temporal Fusion）：缓存 H_t={(V,O,T_ego,U_motion)
}；检索三步——占据状态索引 I(O,·) 选非空 voxel 做 ego 对齐（Eq.8）；
检测特征解码速度 + 占据置信度选动态前景 + radar Doppler 修正运动场，位移 Δp=clip(Δt·T·I(O,U)
, τ)（Eq.9）；双线性采样（Eq.10）；最后按占据置信度×时间衰减 λ_k 加权平均融合（Eq.11）
，Conv3D 残差更新，高度池化回灌检测 BEV。训练目标含逐 stage 中间占据损失（Eq.12）。
另构建 ManTruckScenes 可审计占据导出（LiDAR 锚定静态 + 卫星语义 + 动态物体局部表面回放）。

**实验设置**：OmniHD-Scenes（6 相机+6 4D radar，4 类检测+11 类占据）
+ ManTruckScenes（4 相机，自建 10 类占据导出，523 scenes 审计）；
所有方法共享一个 MMDetection3D contract（同步输入、时序元数据、优化器日程、增广、batch、评
测钩子——即同容量同配置对照声明）。

**主要结论（数字+表号）**：
- OmniHD test（Table 1）：
45.05 mAP/51.40 ODS/mAVE 0.6013/4.5 FPS vs SGDet3D 41.73/47.70、Doracamom 39.12/46.22。
- ManTruckScenes（Table 2）：
49.57 mAP/52.97 NDS/mATE 0.3613/mAVE 0.9442 vs HGSFusion 43.90/48.23（+5.67 mAP/+4.74 NDS）
。
- 占据（Table 3/4）：OmniHD SC IoU 35.05/mIoU 21.54（超 Doracamom +1.09/+2.90）；
ManTruck SC IoU 25.07/mIoU 31.65。
- 恶劣条件（Table 5）：44.18 mAP/51.57 ODS/23.17 mIoU（超 Doracamom +2.32/+2.83/+2.87）。
- 组件消融（Table 6，ManTruck）：Base(RCBEVDet)
 41.72/46.85/28.69 → +State 45.12/49.24/29.62（+3.40/+2.39）
→ +SBE 47.45/50.89/30.22（+2.33）→ +DTF 49.57/52.97/31.65（+2.12；合计 +7.85/+6.12/+2.96）。
- **时序视野消融（Table 7）**：Single 1 帧 47.45/50.89/30.22；BEV-TF 2 帧（naive 时序融合）
46.98/50.26/29.91（**−0.47 mAP/−0.31 mIoU，纯负增益**）；
DTF 2 帧 48.62/52.05/30.74（**+1.17**）；DTF 4 帧 49.57/52.97/31.65。
- **Doppler 消融（Table 8）**：No Temp 47.45/50.89/30.22/mAVE 1.0213；Ego Align only（4 帧）
47.12/50.45/29.96/0.9986（**ego 对齐单独为负** −0.33 mAP，mAVE 略降）；
+State Mem 49.06/52.28/30.92/0.9824；
+Doppler 49.57/52.97/31.65/0.9442（**+0.51 mAP/+0.69 NDS/mAVE 0.9824→0.9442**）。

**消融要点**：Table 7/8 是 B 报告"密集路线成立条件"论断的最强单表证据链：
naive 时序负 → ego 对齐仍负 → 状态索引检索转正 → Doppler 修正再 +0.51。没证明：
DTF 与实例级传播（StreamPETR/SGDet3D++ 式）的同框架对照——它只对照了自己的 BEV-TF 变体；
τ（位移上限 clip）未给扫描。

**假设与局限**：论文自述 limitation：
仍是感知阶段框架，未接入端到端规划/VLA（§Conclusion 后 Limitation 段）。隐含假设：
Doppler 运动场与 box 速度可融合（U 由两者共同导出）；
ManTruckScenes 占据 GT 是自建导出（卫星语义+表面回放），评测口径为自定，跨论文引用需谨慎；
4 帧时序窗口（2Hz 下 2s）。

**代码**：B 报告核查未公开；标"未公开/未读"。

**对 R4Det 的可用点与警告**：
- 可用：Table 7/8 的四行阶梯（single → naive → ego → state → +Doppler）
是我们 preregister 的"persistence/prior 对照"阶梯的文献同构版，论文写作时可直接引用其形态。
- 可用：Ego-Align 单独为负（Table 8 第二行）
说明 ego 补偿不处理动目标——CBM 的 belief 更新若只做 ego 对齐而不做运动证据检验，预期为负。
- 可用：占据置信度×时间衰减的加权平均（Eq.11）
是"概率加权记忆读出"的确定性近似实现，可作为 CBM 软读出的消融对照。
- 警告：4DR360 的 DTF 依赖占据状态质量（+State +3.40 是最大组件）；
我们的 RSSM 隐状态没有显式占据监督，直接类比会高估可迁移性。

**核验状态**：所有数字本轮抄自 2607.09629 PDF（Table 1-8）。
B 报告"naive 2 帧 −0.47 mAP（Table 7）""Doppler +0.51 mAP、mAVE 0.982→0.944（Table 8）
""ego-only 为负（Table 8）"全部与本次一致。无出入。

---

### R4Det 基座（CVPR 2026）— arXiv 2603.11566
**一句话定位**：本项目所基于的 radar-camera 3D 检测基座：PDF（全景深度融合）
+ DGTF（DCNv2 对齐分支 + ConvGRU 门控更新分支解耦的 dense 时序）
+ IGDR（2D 实例先验校准 BEV）。

**研究问题**：TJ4DRadSet/VoD 上 4D radar-camera 检测；前作/同源基线 SGDet3D（RA-L 2025）。
注意：基座论文本身**不含 RSSM**——RSSM 是本项目在其上的研究性改动。

**方法（机制细节）**：① PDF：
全景深度完成模块，四个损失分量 λ1=0.1/λabs=0.01/λdense=0.03/λ3=0.05（Table 5 消融）。
② DGTF（§3.3 + Algorithm 1）：两分支解耦"对齐"与"更新"——运动感知对齐分支：
Δp, m=Conv_offset(Concat(X_t, H_{t-1}))，H̃_{t-1}=DCNv2(H_{t-1}, Δp, m)
（**学习式运动流，无 ego pose 先验**，mask m 抑制不可靠背景）；门控更新分支：
GRU 式 r_t=σ(Conv_r(Concat(X_t,H̃_{t-1})))、H̃_t=φ(Conv_h(Concat(X_t, r_t⊙H̃_{t-1})))
、z_t=σ(Conv_z(...))、**H_t=(1−z_t)⊙X_t + z_t⊙H̃_t**（Eq.12-15）
——注意 H_t 的构成里当前观测 X_t 恒占 (1−z_t) 权重，H 是观测的门控聚合而非预测载体；
Conv_out 出 F_RC。③ IGDR：2D 实例分支（RPN 提案，训练时刻意不用 GT 框防 exposure bias）
→ 全局池化出 prototype → 以 S_BEV 为软注意力图广播成 E_BEV → E_BEV 生成 (γ,β)
 仿射校准 F_RC → 前景门 G_bg=σ(Conv_gate(ΣS_BEV)) 加权融合（Eq.16-21）。

**实验设置**：TJ4DRadSet（test val 均报）+ VoD；global batch 32；两阶段训练（同 SGDet3D）：
15 epochs 空间感知预训练（冻结 DGTF/IGDR/检测头，先练 PDF 与 2D 实例分支）
→ 15 epochs 全解冻端到端微调；AdamW lr 4e-4 cosine；随机翻转/旋转/缩放；
FPS 测试在单张 3090。

**主要结论（数字+表号）**：
- TJ4DRadSet test（Table 1）：R4Det 超 SGDet3D +5.47 mAP3D / +6.91 mAPBEV（正文口径；
表中行含 per-class）。
- VoD val（Table 2）：EAA mAP 66.69（Car 66.90/Ped 55.42/Cyc 77.75）
、DC mAP 83.68（Car 90.62/Ped 66.47/Cyc 93.96）、FPS 8.3；
对比 SGDet3D EAA 59.75、CVFusion 65.41。
- 组件消融（Table 4，TJ4D val）：baseline 45.15 BEV/39.86 3D → +PDF 46.86/41.41（+1.71）
→ +DGTF 50.41/44.86（+3.55/+3.45）→ +IGDR 54.07/47.29（+3.66/+2.43）。
- **DGTF 内部消融（Table 6）**：V0（无时序）46.86/41.41；V1 +Concat 47.82/42.01；
V2 +DCN 48.86/43.32；V3 =V2+SE 49.12/**42.47（SE 使 3D mAP 回落 0.85）**；
V4 =V2+ConvGRU（DGTF 完整）50.41/44.86。论文正文口径"+3.45 3D mAP"指 V4 相对 V0。
- IGDR 消融（Table 7）：
A none 50.41 → B softmax 融合 51.29 → C 静态替换+门 51.60 → D MLP 52.48 → E attention 52.5
2 → F Conv（完整）54.07（Cyclist 57.51→64.59）。
- 即插即用（Table 3）：BEVFusion 49.25→55.59、RCBEVDet 49.99→55.33（mAP_EAA）。

**消融要点**：证明了（a）"对齐（DCN）与更新（GRU）解耦"优于单门控包办：
Concat→DCN→ConvGRU 单调上升，且 SE（另一路容量）
反而伤 3D mAP——说明增益来自结构分工而非容量；（b）
IGDR 的关键是"生成式校准 + 前景门"而非直接融合。没证明：
DGTF 与显式 ego+速度 warp 的对照（它走的是无 ego pose 学习对齐路线，未与 CRT-Fusion/Doraca
mom 式 warp 消融对表）；hidden state 维度/容量的敏感性未报。

**假设与局限**：隐含假设：4D radar 与相机严格同步（TJ4DRadSet/VoD 平台）；
两阶段训练中第一阶段的空间预训练质量决定 DGTF/IGDR 的起点；数据集规模较小（TJ4D/VoD）
，18e 量级 schedule。论文未设 limitations 节。

**代码**：B 报告核查未公开（基座无官方仓库）；标"未公开/未读"。
本仓库内的 R4Det 实现以 docs/training_runs_full.md 与工作区代码为准（不在本卡范围）。

**对 R4Det 的可用点与警告**：
- 定位基线：Table 4 的 baseline 39.86 3D mAP（TJ4D val，无 DGTF）
与 Table 6 V0 是本项目所有 RSSM/CBM 实验的"无时序锚点"——一切时序组件增益应以此为分母口径。
- 可用：Table 6 的 V1→V2→V4 阶梯就是"matched-GRU 对照"的文献原型：
任何新时序机制先对齐 V2（DCN 对齐）再谈 GRU/概率机制的增量。
- 警告：DGTF 的 H_t 是观测门控聚合（(1−z_t)⊙X_t 项恒在）
，这从基座设计上就与"潜状态预测载体"路线不同——RSSM predictor 分支若要保留，必须处理与 DGTF
 更新规则的结构冲突（B 报告 §1.1-3 同判）。
- 警告：
B 报告把 +3.45 归到"Table 6 V3 行"，本次核验 +3.45 出自 V4 行（V3 是 SE 变体且 3D mAP 42.4
7 低于 V2）；引用时以 Table 6 V4 为准。

**核验状态**：所有数字本轮抄自 2603.11566 PDF（Table 1-7）。与 B 报告出入一处：
B 称"dense ConvGRU 有效（+3.45 mAP，Table 6 V3 行）"——本次核验 +3.45 为 DGTF 完整版（V4）
对 V0 的 3D mAP 增量，V3 是 SE 变体（且 SE 为负增益行）；机制结论不变，行号归属修正。venue：
abs 页 comments "Accepted to CVPR 2026"，本轮核验。

---

### Doracamom（IEEE TCSVT 2026）— arXiv 2501.15394
**一句话定位**：
多视角 4D radar-camera 的检测+占据联合框架，双分支时序编码器（BEV 路 + voxel 路，ego warp 
+ deformable attention），是"deformable attention 隐式处理动目标"路线的代表。

**研究问题**：OmniHD-Scenes 上联合 3D 检测与语义占据；竞争 RCBEVDet/BEVFusion/RCFusion 等。

**方法（机制细节）**：核心模块：① CVQG（Coarse Voxel Query Generation）：
低分辨率 voxel query（80×120×8）由 4D radar 几何特征 + 图像语义特征联合初始化。
② DTE（Dual-branch Temporal Encoder）：BEV 时序支路（radar BEV，全局几何）
与 voxel 时序支路（图像 voxel，细粒度语义）并行；
对齐 = 用 ego pose 序列 warp 2D/3D 参考点（P^{3D}_{t−i}=T⁻¹_{t−i}·T_t·P^{3D}_t，Eq.4-7，双
线性/三线性插值采样）
→ concat 历史特征过 Res2D/Res3D 块 → **用 deformable attention（DFA2D/DFA3D）
自适应融合当前与历史特征**（Eq.9/11）
——动目标位移不做显式速度/ Doppler warp，交给 deformable attention 的可学习 offset。
③ CMF（Cross-modal BEV-Voxel Fusion）：BEV 与 voxel 特征自适应注意力融合 + 辅助监督。
检测头 DETR 式 900 queries，推理保留 top-300。

**实验设置**：OmniHD-Scenes（主）：
点云范围 ±60/±40/−3~5m，radar 3 帧累积，特征 [x,y,z,Power,SNR,vxr,vyr]，图像 544×960，BEV 
160×240，占据 GT 160×240×16；MMDetection3D，RTX 4090D；
相机 backbone FCOS3D 预训练、4D radar encoder 继承 RadarPillarNet 从头训；
OmniHD 16 epochs lr 2e-4，VoD 16 epochs、TJ4D 20 epochs lr 1e-4；消融统一 2 时序帧。

**主要结论（数字+表号）**：
- OmniHD test 检测（Table I）：
Doracamom 39.12 mAP/46.22 ODS/mAOE 0.3545/mAVE 0.6151/4.2 FPS†；Doracamom-S（单帧）
37.60/41.31/0.8579；RCBEVDet 35.53/45.41。
- OmniHD 占据（Table II）：Doracamom SC IoU 33.96/mIoU 21.81（Doracamom-S 31.46/19.49）。
- 恶劣条件（Table III）：41.86 mAP/48.74 ODS/20.30 mIoU。
- VoD（Table V 区）：Doracamom-S EAA mAP 59.76、DC 76.99（表区数字）。
- 组件消融（Table VI）：Baseline 35.21/38.28/29.42/18.39 → +CVQG 37.01/41.48（+1.80/+3.20）
→ +DTE（2 帧）37.72/43.87 → +CMF 38.21/44.52。
- CVQG 消融（Table VII）：无初始化 36.92/42.94；仅图像 +0.31；
图像+radar 38.21/44.52（+1.29/+1.58）。
- **DTE 消融（Table VIII）**：T=1：37.60/41.31/31.46/19.49/mAVE 0.8579（单帧基线）；T=2：
Naive ConvBlock 38.13/43.96/31.85/20.15/0.6927 vs DTE 38.21/44.52/33.16/21.44/0.6686；T=4：
Naive 39.56 mAP（最高）
但 ODS/IoU/mIoU/mAVE 45.65/32.80/21.51/0.6608 vs DTE 39.12/**46.22/33.96/21.81/0.6151**。
- 外参扰动（Table X）：±2cm/±0.2° 几乎无损（ODS −0.04）；
±10cm/±1.0° ODS 43.42/mIoU 19.62（平滑下降不崩溃）。

**消融要点**：证明了 DTE 的价值集中在空间感知指标（IoU/mIoU/mAVE）而非 mAP；
动目标处理完全交给 deformable attention 时 mAVE 明显差于显式速度利用的对手（0.6151 vs Spar
se4D-Radar 0.3187、SGDet3D++ 0.3350）。没证明：
DTE 与 Doppler 显式 warp 的对照（没有该消融行）；占据与检测的损失权重敏感性。

**假设与局限**：隐含假设：radar 提供 vxr/vyr（补偿后绝对速度）作特征；FCOS3D 初始化可用；
检测+占据多任务联合训练（相互增益未拆解到 loss 权重层面）。
论文对 Ped/LVeh 低分归因于遮挡与特征不完整（正文 §C.1）。

**代码**：B 报告称有仓库未深读；本轮 GitHub API 名单未复查该仓，代码状态标"存在但未读"。
SGDet3D++ 引用它为 TCSVT 2026（36(6):7630-7645），与 abs 页 "Accepted by IEEE TCSVT" 一致。

**对 R4Det 的可用点与警告**：
- 可用：
Table VIII 的 Naive ConvBlock vs DTE 行是"时序融合结构 vs 单帧"的同容量对照模板（T 扫描 + 
融合结构扫描二维），CBM/SGCB 消融可仿此二维表格形态。
- 可用：Table X 外参扰动协议（±2/5/10cm，±0.2/0.5/1.0°）可加入本项目鲁棒性评估清单。
- 警告：
Doracamom 的时序对齐只用 ego pose + deformable attention，无速度证据——这解释了它 mAVE 相对
差；我们若沿用"无运动证据的 deformable 时序"，预期同样卡在速度/动目标上。
- 警告：
其 OmniHD 数字被 SGDet3D++/4DR360 以"改编口径"转录时均有微差（如 SGDet3D++ Table 1 中 Dora
camom ODS 46.22 与原文一致，但 mAVE 转录为 0.6151 同）；跨文引用以原文 Table I 为准。

**核验状态**：所有数字本轮抄自 2501.15394 PDF（Table I-XII）。
B 报告对本篇仅定位级阅读（未引用具体数字），无出入可查。

---

### K-Radar（NeurIPS 2022 Datasets & Benchmarks）— arXiv 2206.08171
**一句话定位**：4D radar 张量（4DRT）恶劣天气基准；
给出"LiDAR 在 sleet/heavy snow 下崩、4D radar 稳"的分层证据表，以及 RTNH（高度感知稀疏卷积）
基线。

**研究问题**：3D radar 点云（3DRT）丢失高度信息、恶劣天气下 LiDAR 失效；
构建覆盖 7 类天气条件的 4D radar 检测基准并验证高度维度价值。

**方法（机制细节）**：数据集：
35K 帧 4DRT+LiDAR 点云+环视相机+RTK-IMU，93.3K 3D 框（5 类，至 120m）
，58 sequences（Daejeon 20 + 其他），条件分箱：
weather（normal/overcast/fog/rain/sleet/light snow/heavy snow）×时间×道路结构；
4DRT 为 fwd 107° FOV（存储 12TB，360° 不可行）；基线 RTNH：
4DRT 沿高度维分层作 RTN 输入 + 高度感知稀疏卷积 + 高度特征聚合；RTN 为去高度对照。
评测 IoU 0.3 阈值 KITTI 式 AP3D/APBEV。

**实验设置**：官方 split；RTNH 与 PointPillars（LiDAR）同结构对照；
训练细节在附录（本轮未展开）。

**主要结论（数字+表号）**：
- 高度价值（Table 3）：RTNH AP3D 47.44/APBEV 58.39 vs RTN 40.12/50.67（+7.32/+7.72）
，且显存更低（421MB vs 520MB）。
- 天气分箱（Table 4）：LiDAR PointPillars sleet AP3D 22.7（normal 52.3，−29.6）
、heavy snow 29.7（−22.6）；RTNH sleet 41.5/heavy snow 44.5（normal 49.9，波动远小）；
fog 上 LiDAR 42.2 vs RTNH 52.8。

**消融要点**：基准论文的"消融"即高度维度消融（Table 3）与天气分层（Table 4）。没证明：
任何时序机制（K-Radar 无时序基线）。

**假设与局限**：论文自述：4DRT 仅前向 107° FOV（§5.1，存储约束）；
单目 4D radar 布置（非环视）；标签 IoU 0.3 阈值较松。隐含假设：
category 定义与 KITTI 对齐的 sedan/bus/truck/pedestrian/cyclist。

**代码**：github.com/kaist-avelab/K-Radar，621★，active（pushed 2026-06-26）
，无 LICENSE 文件（API 显示 none；仓库内另有数据许可说明，本轮未读具体文件）。
关键代码未读，标"未读"。

**对 R4Det 的可用点与警告**：
- 可用：
Table 4 是"radar 在相机/LiDAR 失效条件下仍是唯一稳定证据"的引用级出处——支撑 CBM 弱观测分层
的动机段。
- 可用：天气分箱 + IoU0.3 口径提醒：
若未来做 K-Radar 泛化实验，指标口径与 nuScenes 完全不同，需单列。
- 警告：RTNH 基线数字（47.44 AP3D）不可与 nuScenes/OmniHD 的 mAP/NDS 混排。
- 警告：4DRT 原始张量（而非点云）是我们栈用不到的输入形态；引用时只取其分箱方法学。

**核验状态**：Table 3/4 数字本轮抄自 2206.08171 PDF。B 报告仅作基准背景引用，无数字出入。
数据集规模（35K 帧/93.3K 框/5 类/120m/107° FOV/12TB）出自 §5.2 与 §5.1 正文。

---

### OnlineBEV（IEEE T-ITS 2025）— arXiv 2507.08644
**一句话定位**：
camera-only 的单份 recurrent BEV 隐状态击败 16 帧 SOLOFusion——"dense 循环状态可以工作，条件
是学习式运动对齐 + 一致性监督"的重要反例（注意：无 radar）。

**研究问题**：多视角 3D 感知的时序融合中，parallel 多帧融合（SOLOFusion 式 memory bank）
vs recurrent 单状态谁对；recurrent 的历史-当前错位如何解决。

**方法（机制细节）**：LSS 出当前 BEV 特征 F_t；
维护历史 BEV 隐状态 H_{t-1}（recurrent 更新，场景起始清零）。每层 transformer：
MFE（Motion Feature Extractor）对 q_{t-1}^{(l)} 与 q_t^{(l)
} 做差分编码 M=CWA(FC(q_t − q_{t-1}))（Eq.1，静态目标差分小、动目标大）；
MGWA（Motion-Guided Warping Attention）
用 M 决定 deformable attention 的 offset 与 mask，对历史 query 做对齐（Eq.2-4）
，再与当前 query concat+FFN 更新目标 query（Eq.5）；L 层后 H_t=q_t^{(L)
} 入检测头并回写 memory。HTC-loss（Heatmap-based Temporal Consistency）：
共享权重头对 H_t 与对齐后的 Ĥ_t 各出热图，L_cons=‖Q_t−Q̂_t‖²（Eq.6）
，**Qt 分支阻断梯度**（保证 Ĥ_t 向 H_t 对齐而非反向）。

**实验设置**：nuScenes val/test + Argoverse 2；R50 256×704（BEV 128×128）
/R101 512×1408/V2-99 640×1600（BEV 256×256）；两阶段：先 6 epochs 单帧（无 MBFNet/HTC）
，再 90 epochs 完整 recurrent（AdamW 2e-4，batch 32 R50 on 4×3090；
大骨干 batch 16 on 8×V100）；3 层 transformer dropout 0.1（训练开推理关）；
时序保序 dataloader，逐帧处理，历史帧 ego 补偿后再融合；不用未来帧。

**主要结论（数字+表号）**：
- val（Table I）：R50（ImageNet）超 SOLOFusion（16 帧）
+1.7 mAP/+1.1 NDS（单份历史特征 vs 16 帧）；R50（nuImages 预训练）46.3 mAP/56.0 NDS；
R101 超 StreamPETR +0.4 mAP/+0.7 NDS。
- test（Table II）：V2-99 超 SparseBEV +0.2 mAP/+0.3 NDS；
超 SOLOFusion 16 帧 +1.8 mAP/+2.0 NDS（B 报告口径的出处）。
- 消融（Table IV）：Baseline-S +recurrent → NDS +8.5；+motion-guided fusion 再 +1.0；
+HTC-loss 再 +0.5（合计 +10 NDS）；并行融合要到 17 帧才追平 recurrent；开销仅 +6.56%。
- MFE 消融（Table V）：baseline 41.4/50.9 → w diff. 41.7/51.1 → +CWA 42.1/51.4。
- Argoverse 2（Table VI）：Baseline-S 13.6 mAP；Baseline-M(17) 14.7；
OnlineBEV 15.6（+0.9/+1.9 CDS）。
- **损坏输入鲁棒性（Table VII）**：motion blur：SOLOFusion 42.7→32.2（↓10.5）
vs OnlineBEV 44.4→39.6（↓4.8）；occlusion：SOLO ↓13.0 vs OnlineBEV ↓8.8。
- 复杂度（Table VIII）：205.7 GFLOPs/79.3 内存行（R50，3090）。

**消融要点**：
证明了 recurrent 单状态的收益主体来自"recurrent 本身 +8.5 NDS"，运动对齐（+1.0）
与一致性监督（+0.5）是锦上添花；鲁棒性收益（损坏输入下差距拉大 3-7 点）大于干净 AP 收益。
没证明：radar 场景下的迁移（全篇 camera-only）；与实例级传播（StreamPETR）
在 recurrent 框架内的对照（只对表最终数字）。

**假设与局限**：隐含假设：ego pose 可得（历史帧 ego 补偿后再融合）；
nuScenes 2Hz 步长下 BEV 差分足以编码运动；90 epochs 长 schedule 的训练预算。
无 radar 模态——radar-camera 场景下 MBFNet 差分编码是否仍够（radar 点云稀疏、BEV 差分噪声大）
完全未知。

**代码**：B 报告核查未公开；标"未公开/未读"。

**对 R4Det 的可用点与警告**：
- 可用：
这是"dense recurrent 隐状态"路线的最强正面证据，且其成立条件（学习式运动对齐 + HTC 一致性监
督 + 观测门控式更新）
与 B 报告 §1.1-3 对我们项目的诊断完全同构——论文写作时作为"dense recurrent 并非天然失败"的引
用。
- 可用：HTC-loss 的"对齐分支阻断梯度"设计（Eq.6 下方说明）
与我们 fusion-only BPTT1 的梯度处理互证，可引用。
- 警告：OnlineBEV 是 camera-only。radar BEV 稀疏且多噪，逐帧差分编码（MFE）
在 radar 分支上未必有意义；不能直接把它的 +8.5 NDS 外推到 radar-camera recurrent。
- 警告：90 epochs recurrent 训练预算远大于常规 24e；
KITTI 18e 管线下 recurrent 收敛行为未知（我们自己的 BPTT 实验已提示训练不稳定风险）。

**核验状态**：所有数字本轮抄自 2507.08644 PDF（Table I-VIII）。
B 报告"test +1.8 mAP/+2.0 NDS（vs SOLOFusion 16 帧）
""motion blur −4.8 vs SOLOFusion −10.5"与本次一致（Table II/Table VII）。venue：
abs 页 "Accepted to Transactions on Intelligent Transportation Systems"。无出入。
