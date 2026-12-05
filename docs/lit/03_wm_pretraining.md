# 03 · 世界模型预训练（WM-for-Perception）论文卡（6 篇 + LAW 小节）

> 用途：新对话直接加载，获得"WM 预训练如何接入检测"方向的设计与证据储备。
> 核验说明：数字均由本轮从 arXiv PDF 逐表抄录并注明表号；与 B 报告不一致处在"核验状态"标注。
> 生成日期：2026-11-10。

---

### ViDAR（CVPR 2024 Highlight）— arXiv 2312.17655
**一句话定位**：视觉点云预测预训练（Visual Point Cloud Forecasting）：
History Encoder + 自回归 Future Decoder 预测未来 3s 点云，靠 Latent Rendering 读出适配器把
"潜预测→点云监督"接口做对，否则预训练是负迁移。

**研究问题**：4D 占据预测类 pretext（OccWorld/UniWorld 系）用离散占据网格，几何精度不足；
点云预测类（4D-Occ）需要 LiDAR 输入。
ViDAR 证明纯视觉输入也能预测点云且预训练收益超过 3D 检测监督预训练。

**方法（机制细节）**：
History Encoder = BEVFormer-base encoder（R101-DCN + FPN + 6 层 encoder，输入 5 帧历史多视
角图像）；Future Decoder = 6 层、256 维，future BEV queries 200×200（[-51.2m, 51.2m]）
，以 ego-motion 条件 e_{t+1} 自回归迭代 6 次（0.5s/步，覆盖未来 3s）；
投影层输出 200×200×16 占据体（高度 [-5m, 3m]）。**Latent Rendering**：
直接可微 ray-casting 预测深度会产生"ray-shaped features"（同 ray 网格特征趋同、无判别性，F
ig.3），故改为：① 条件概率函数——沿 ray 累积 1−p 的 cumprod 得各网格终止概率（Eq.3）；
② 特征期望函数——ray-wise 特征由 ray 上各 BEV 网格特征按条件概率加权求和（Eq.5）
，再乘回自身条件概率锐化（Eq.6）；③ multi-group 并行（16 组，每组渲染 256 通道中的 16 通道）
增几何多样性；L1 监督渲染深度。代码实现（`latent_rendering.py` L38-162，本轮实读）：
unsup_raymarching_head（2×Linear+LN+ReLU→Linear 出 pred_height 占据概率）
→ grid_sample 沿 128 步 ray 路径采样 → 1−exp(−p) 激活 → cumprod(1−p·valid)
 累积 → LoRA（reduction=16）低秩投影做特征期望 → lora_b 投回 → 乘终止概率输出。

**实验设置**：nuScenes；预训练 50 epochs AdamW lr 2e-4 cosine；
每步随机选 1 个未来预测算损失、其余 detach 省显存；下游 BEVFormer（3D 检测）/OccNet（占据）
/UniAD（PnP&P 统一框架）；fine-tune 服从各官方日程。

**主要结论（数字+表号）**：
- **结构消融（Table 1）**：无预训练 NDS 44.11；
可微 ray-casting 预训练 40.20（**−3.91，负迁移**）；Latent Rendering 47.58（+3.47）。
- 检测（Table 3）：BEVFormer R101 ImageNet 37.7/47.7 → ViDAR-cls 42.6/51.8；
vs 3D 检测监督预训练（FCOS3D）41.5/51.7 → ViDAR-3D-det 45.8/54.8（无监督超有监督）；
InternImage-B +COCO 42.9/52.0 → ViDAR-2D-det 50.1/57.6。
- 占据（Table 4）：OccNet RN101 ImageNet 24.35 → ViDAR-cls 29.57 → ViDAR-3D-det 31.67。
- 点云预测（Table 2）：1s 历史 ViDAR CD 1.11@0.5s vs 4D-Occ（LiDAR 输入）1.26；
3s 历史 1.01 vs 0.91。
- 组件消融（Table 12，附录）：
ray-casting 基线 40.20 → +条件概率函数 +7.14 NDS → +特征期望函数 → 47.58。
- 预训练结构消融（Table 14，附录）：
ViDAR 收益主要来自 view-transform 部分的预训练（44.11→47.58 全部加载；
只加载 2D backbone+FPN 仅 44.74）。
- 未来监督帧数（Table 13，附录）：0/1/3/6 帧，检测 NDS 54.04/53.73/53.60/53.81（基本持平）
，tracking AMOTA 42.12→43.79→44.74→45.10（单调升）。

**消融要点**：证明了（a）
"预测未来"作为 pretext 的收益完全依赖读出适配器的形态——同一个预测任务，ray-casting 读出是 
−3.91、Latent Rendering 是 +3.47（Table 1）；（b）
收益集中在 view-transform 几何模块（Table 14）；（c）未来监督帧数主要惠及时序型下游（跟踪）
而非检测（Table 13）。没证明：
检测任务的推理期增益——全部收益是"更好的初始化"，无在线状态消费。

**假设与局限**：论文自述 limitation：点云预测 GT 依赖 LiDAR 数据集（无 LiDAR 数据集不可用）
；自回归迭代 6 次的推理开销；仅在 nuScenes 验证。隐含假设：
BEV 网格与相机几何已知（ray 构造需要标定）；0.5s 帧间隔固定。

**代码**：
github.com/OpenDriveLab/ViDAR，354★，Apache-2.0，pushed 2025-07-02（本轮 API 核验）。
关键文件 `projects/mmdet3d_plugin/bevformer/modules/ray_operations/latent_rendering.py`（L
38 class LatentRendering；L54-60 占据头；L63-65 LoRA；L118 cumprod 条件概率；
L153-158 概率加权输出）——本轮实读。

**对 R4Det 的可用点与警告**：
- 可用：
Table 1 是本项目最重要的外部证据之一——"潜状态可训练出预测目标 ≠ 下游几何读出受益"，且给出了
正负两界的精确分界（读出接口形态）。
与我们 RSSM predictor 分支的失败模式（z 与观测同形状、KL 先验）在机制上同源：
ViDAR 的 ray-casting 行就是"预测头与下游需求不匹配"的文献实例。
- 可用：Latent Rendering 的"条件概率 × 特征期望"构造，是"从隐状态读出几何"的成熟接口设计；
若重启预测线（prediction_line_plan），读出层应按此形态设计而非直接读 z。
- 警告：ViDAR 的全部增益是离线初始化收益（+3.47 NDS on BEVFormer-s 级）
，不是推理期状态收益；不能作为"检测器内潜预测有效"的证据。
- 警告：纯视觉方案；
radar-camera 场景下"点云预测"目标可换成 radar 点云预测，但 radar 稀疏性下 L1 深度监督的信噪
比未有人验证。

**核验状态**：所有数字本轮抄自 2312.17655 PDF（Table 1-4 主文，Table 12-14 附录）。
B 报告引用"无适配器 NDS 44.11→40.20（−3.91）
，有它 47.58，Table 11"——本次核验该数字出自主文 Table 1（附录 Table 11 是 Latent Rendering
 分组数消融、Table 12 是组件消融、Table 14 是预训练结构消融）；B 引用的表号有误，数字无误。
B 引用"+3.47 NDS"与本次一致。

---

### UniWorld（2023，无 venue 标注）— arXiv 2308.07234
**一句话定位**：多相机统一预训练 = 4D 几何占据二分类（多帧 LiDAR 融合 GT）；
给出一个常被忽视的负结果：加入"未来预测"（UniWorld-4D）
在检测上反而略差于静态 3D 重建（UniWorld-3D）。

**研究问题**：单目预训练（ImageNet/深度估计）不利用多相机时空结构；与知识蒸馏（BEVDistill）
、3D 静态重建预训练（Occ-BEV）竞争。

**方法（机制细节）**：
BEV 特征 F_bev 升维成 F′_bev∈R^{C′×D×H×W}，轻量 3D 卷积 decoder（2 层）
出逐 voxel 占据概率 P；GT = 选定 keyframe 的多帧 LiDAR 融合占据（D×H×W 二值）；
focal loss（α=2、γ=0.25，Eq.1）。UniWorld-3D = 静态 3D 重建（即 Occ-BEV）；
UniWorld-4D = 在 3D 之上加未来时步预测（4D 占据）。

**实验设置**：nuScenes；预训练 24 epochs；8× A40；
下游 DETR3D/BEVFormer/BEVerse/BEVDet/BEVDepth/BEVStereo 系；R101-DCN 900×1600 口径为主。

**主要结论（数字+表号）**：
- val 检测（Table 2）：BEVFormer ImageNet 37.1/47.9 → +UniWorld-3D 39.7/50.0（+2.6/+2.1）
→ **+UniWorld-4D 39.0/50.1（mAP 反降 0.7）**；
FCOS3D 41.6/51.7 → +3D 43.8/53.4 → **+4D 43.2/53.0（反降 0.6）**；
DETR3D FCOS3D 34.9/43.4 → +3D 36.0/46.1。
- test（Table 3）：DETR3D DD3D 41.2/47.9 → +UniWorld-3D 43.1/49.6（+1.9/+1.7）。
- 多任务（Table 1，BEVerse）：NDS 0.466 → +3D 0.483 → +4D 0.484；
motion IoU 38.7→39.4/40.5（4D 的收益在 motion 任务）。
- 占据（Table 4，occ challenge）：BEVStereo 42.78 → +UniWorld-3D 45.92 mIoU。
- 论文自述：
"4D prediction allows the model to learn future information but introduces uncertainty in 
the object's position"（§4.2.1）。

**消融要点**：证明了 4D 未来预测对检测无额外增益甚至微负、对运动类任务有益。没证明：
4D 预测的时窗长度扫描；占据 GT 的 keyframe 数选择消融。

**假设与局限**：GT 依赖多帧 LiDAR（标注成本省的是 3D 框标注，不是 LiDAR 本身）；
预训练仅 24 epochs；nuScenes 单数据集。
abs 页注明与 arXiv:2305.18829 文本大量重叠（该文即 Occ-BEV 前作）。

**代码**：无官方公开仓库（B 报告核查）；标"未公开/未读"。

**对 R4Det 的可用点与警告**：
- 可用：
UniWorld-3D vs 4D 的 mAP 反差是"预测未来 pretext 不自动优于静态重建 pretext"的干净证据（Ta
ble 2 同底座对照）——支撑我们把"预测收益"限定在实例级短步长运动回归与跟踪类下游。
- 警告：其 4D 预测目标仍是占据网格（非点云/特征级）；
不能把该负结果直接外推到 ViDAR 式特征级预测（后者 Table 1 有正增益）
——两文的差异在预测目标与读出，不在"预测"本身。
- 警告：数字均为 nuScenes val R101 量级，与 KITTI 口径无关。

**核验状态**：所有数字本轮抄自 2308.07234 PDF（Table 1-4）。B 报告仅主表定位引用，无出入。

---

### UniPAD（CVPR 2024）— arXiv 2310.08370
**一句话定位**：可微神经渲染（SDF 体渲染）做统一预训练：
mask 部分输入 → 均一体素表征 → 渲染图像色+深度；
跨 LiDAR/camera/融合三种模态一律有效（+6.9~+9.1 NDS，半监督小数据下）。

**研究问题**：2D MAE/深度估计类预训练不建 3D 几何，占据/对比类点预训练泛化差；
要一个"模态无关"的 pretext。

**方法（机制细节）**：图像与点云分别 mask（图像 patch 32/ratio 0.3；点 8/0.8）
→ 各自 encoder → 统一体素表征 180×180×5 → 特征投影降维到 32 → 两个 MLP decoder（SDF 6 层、
RGB 4 层）→ 可微体渲染出颜色+深度，512 rays/图、96 点/ray；损失 = λRGB·L1(color)
 + λdepth·L1(depth)（λ=10，Eq.4）。三种省显存 ray 采样：
dilation/random/depth-aware（用 LiDAR 投影像素选 ray，效果最好 +1.0/+0.4 NDS）。

**实验设置**：nuScenes；4× A100；1600×900 输入；voxel [0.075,0.075,0.2]；
预训练 12 epochs，AdamW lr 2e-5（点）/1e-4（图）；消融统一：
fine-tune 12 epochs（图像 50% 数据）/20 epochs（点 20% 数据），无 CBGS。

**主要结论（数字+表号）**：
- val（Table 1）：UVTR-L 67.7/60.9 → +UniPAD 70.6/65.0（+2.9/+4.1）；
UVTR-C 45.0/37.2 → 47.4/41.5；UVTR-CS 48.8/39.2 → 50.2/42.8；
UVTR-M 70.2/65.4 → 73.2/69.9（+3.0/+4.5）；FCOS3D 38.4/31.1 → 40.1/33.2。
- 小数据（Table 3）：UVTR-C（50% 图像）
25.2 NDS → +UniPAD 32.9（+7.7，超 3D 检测监督预训练的 +6.5）。
- 点预训练对比（Table 4）：
UVTR-L 46.7 → ALSO 占据 +1.5 → MAE +2.1 → 对比学习 +2.5 → UniPAD **+9.1**（55.8）。
- 视角变换通用性（Table 5）：BEVDet +5.6、BEVDepth +5.2、BEVFormer +6.3 NDS。
- 模态（Table 6）：L +9.1 / C +7.7 / M +6.9 NDS。
- mask ratio（Table 8）：0.3 最优（31.9@0.1 / 32.9@0.3 / 32.3@0.5 / 31.4@0.9）
——低于 MAE 常用 0.75，因"体素→图像渲染"比"图到图重建"更难。
- 渲染技术（Table 11）：NeuS > VolSDF > UniSurf（0.4/0.1 NDS 差距）。

**消融要点**：证明了渲染式 pretext 在半监督小数据下收益最大（+7.7 NDS）
、跨模态跨视角变换通用。没证明：
时序维度（UniPAD 是单帧渲染，无跨帧目标——MIM4D 论文正是补这一维）；雷达模态（无 radar 实验）
。

**假设与局限**：论文自述 limitation：
渲染分辨率/范围受算力限制、依赖 LiDAR 深度 GT、点云 mask 依赖空间冗余假设（§Limitation）。
隐含假设：图像与点云标定对齐；depth-aware ray 采样需要 LiDAR（完全无 LiDAR 时退化为 random）
。

**代码**：
github.com/Nightmare-n/UniPAD，205★，Apache-2.0，pushed 2024-07-09（本轮 API 核验）；
核心文件未读。

**对 R4Det 的可用点与警告**：
- 可用：
Table 3/4 表明预训练收益与标注量成反比放大——若 KITTI 数据量受限，rendering-based 半监督预训
练是文献中收益最大的路线（+7~9 NDS 级）。
- 可用：mask ratio 0.3 最优（Table 8）
与"渲染比重建难"的解释，可用来校准任何 masked 预训练试验的超参先验。
- 警告：UniPAD 无时序、无 radar；
其 GT 深度来自 LiDAR——radar-camera 栈需换成 radar 深度 GT（稀疏、多径），信噪比风险未验证。
- 警告：nuScenes 1600×900 大分辨率训练；KITTI 口径分辨率与视场不同，数字不可直接移植。

**核验状态**：所有数字本轮抄自 2310.08370 PDF（Table 1-14）。B 报告仅主表定位引用，无出入。

---

### DriveWorld（CVPR 2024）— arXiv 2405.04390
**一句话定位**：4D 时空预训练（MSSM：
空间状态空间记忆 + 静态场景传播 + 动态记忆库 + MLN + task prompt）；**其组件消融直接证明：
RSSM 式潜动态预训练让 3D 检测显著变差（41.6→38.1 mAP）**——与本项目最直接互证的一篇。

**研究问题**：UniAD/BEVFormer 系只有 2D/3D 静态预训练，无 4D 时空；
如何让"世界模型式预训练"在检测上兑现。与 UniAD（未预训练）
、UniScene/BEVDistill/OccNet 竞争。

**方法（机制细节）**：MSSM（Memory State-Space Model）替换 RSSM：
确定性状态 h_t 的更新依赖 Dynamics Memory Bank 历史状态（保留长时序上下文）
，空间感知特征经保留 BEV 特征 b̂ 传递（附录 §10-11）；静态场景传播（SSP）与动态记忆库（DMB）
分离静态/动态信息；Motion-aware LayerNorm（MLN）把运动属性注入 LN 仿射参数；
task prompt 解耦多任务信息。预训练目标 = 当前+未来 3D 占据重建（BEV 特征直接重建 3D 场景）。

**实验设置**：nuScenes 预训练（†）+ OpenScene 大规模占据预训练（‡）；ResNet101-DCN；
voxel 16×200×200；lr 2e-4；预训练 24 epochs；输入 T=4 步、预测 L=4 步；
下游 BEVFormer fine-tune 24 epochs、UniAD 6+20 epochs；8× A100；
消融在 UniAD stage-1（queue length 3）。

**主要结论（数字+表号）**：
- **组件消融（Table 1）**：无预训练 41.6 mAP/51.7 NDS；
**RSSM 行 38.1/49.4（−3.5 mAP，显著负）**；MSSM 42.9/52.8（+1.3）；
MSSM+SSP 42.5/52.4（SSP 单独使检测微降）；+DMB 43.2/53.1；+MLN 43.6/53.4。
跟踪 AMOTA 在 DMB 后改善（0.365→0.373→0.379）。
- 检测主表（Table 3）：BEVFormer*（ImageNet）
37.7/47.7 → FCOS3D init 41.6/51.7 → OccNet 43.6/53.2 → UniScene 43.8/53.4 → BEVDistill 43.
9/53.6 → DriveWorld† 44.2/53.6 → ‡（OpenScene）45.2/54.5（相对 ImageNet +7.5/+6.8）。
- 数据规模（Table 2）：预训练 50% 数据 42.5/52.3；
fine-tune 用 75% 数据可保 41.8/51.8（≈全量 75% 持平，作者据此宣称省 25% 标注）。
- 论文对 RSSM 负增益的归因：
"RSSM having a 1D tensor for latent dynamics, which cannot effectively retain context info
rmation"（§4.2）；附录 §10：RSSM 压缩成 1D 张量 vs MSSM 用上下文 BEV 特征重建 3D 场景。

**消融要点**：证明了（a）预训练潜状态的**空间形态**（1D latent vs 2D/3D 空间状态）
决定检测收益正负——这是"潜状态形态与下游读出匹配"问题的最直接消融；（b）
静态/动态分离与运动条件化（MLN）缺一不可。没证明：
RSSM 的失败是否源于训练不稳定（无 loss 曲线/塌缩诊断）；
只测了 UniAD stage-1 的轻量 fine-tune 消融。

**假设与局限**：预训练目标依赖占据 GT（nuScenes/OpenScene 有 LiDAR）；
消融底座（UniAD stage-1）与主表（BEVFormer）不同，两组数字不可互推；
RSSM 行只在 nuScenes 预训练、无 OpenScene 缩放版。

**代码**：无公开官方仓库（B 报告核查）；标"未公开/未读"。

**对 R4Det 的可用点与警告**：
- 可用（最重要）：Table 1 RSSM 行（−3.5 mAP）是本项目 RSSM 实验链条的文献级同构证据：
DriveWorld 归因"1D latent 无法保持上下文"+ MSSM 用空间状态修复——与我们"z 与观测同形状、预测
分支负迁移、改结构化/空间状态"的 reset 方向互证。
论文写作的 Related Work / Analysis 直接引用。
- 可用：附录 §10 的 RSSM vs MSSM 对比段（1D 压缩 vs 上下文 BEV 重建）
可原样化入我们论文的机制论证。
- 警告：DriveWorld 的 RSSM 是"预训练 pretext"语境（预测未来占据、无在线状态消费）；
我们的 RSSM 在推理期在线携带状态——负迁移机制相关但实验设定不同，引用时需注明该差异，避免被
审稿人指出设定不匹配。
- 警告：其正收益（+7.5 mAP over ImageNet）
以 OpenScene 大规模占据预训练为前提，KITTI 规模数据拿不到同量级收益（Table 2 显示 50% 预训
练数据已掉 1.1 mAP）。

**核验状态**：所有数字本轮抄自 2405.04390 PDF（Table 1-3 与附录 §10-11）。B 报告"组件表 T3：
无预训练 41.6→RSSM 38.1，MSSM+SSP+DMB 修复到 42.9→43.6"——本次核验：表号为 Table 1（非 T3）；
"42.9→43.6"实为 MSSM 单独 42.9、+SSP 反降到 42.5、+DMB 43.2、+MLN 43.6 的非单调链（B 的表述
略去了 SSP 回落）；数字本身一致，链路描述修正。

---

### MIM4D（IJCV 2025）— arXiv 2403.08760
**一句话定位**：时空双域 masked modeling：
mask 多视角视频 → 场景流补全体素特征 → 3D 可微体渲染监督；
证明"时序窗口长度"是预训练收益的第一驱动（N=1→5：+8.8% mAP）。

**研究问题**：UniPAD 是单帧渲染，无时序；如何把 MIM 扩展到 4D 且不用标注。

**方法（机制细节）**：双 MIM：
① 深度感知采样 512 rays/图，围绕选中像素 mask patch 16，再全图 mask（size 32/ratio 0.3）；
② 场景流（scene flow）构造被 mask 掉的体素特征；③ 体素 decoder：
BEV query 128×128、短期 query 128 维、长期 query 64 维；
当前+过去 4 帧为序列、随机选 1 帧作重建对象；
渲染网络沿用 UniPAD（512 rays × 96 点，SDF+RGB MLP，λ=10）。体素特征 128×128×5。

**实验设置**：nuScenes；图像 800×450（3090 显存约束，对比的 UniPAD 同样降分辨率）；
预训练 12 epochs AdamW lr 2e-4 wd 0.01，无 CBGS、无增广；下游 UVTR（ConvNeXt-S）
与 PETR/BEVDet4D/Sparse4Dv3（R50）；fine-tune 12 epochs on 50% 数据。

**主要结论（数字+表号）**：
- 预训练对比（Table 1，UVTR ConvNeXt-S）：
ImageNet 23.0/25.2 → DD3D 25.1/26.9 → SparK 28.7/29.1 → nuImages（2D 标签）
27.7/29.4 → FCOS3D（3D 标签）29.0/31.7 → UniPAD（同分辨率）
31.1/31.0 → **MIM4D 32.2/31.8**（+0.8 mAP/+1.1 NDS over UniPAD）。
- BEV 分割（Table 2）：CVT 37.3 → +MIM4D 39.5（Setting1 IoU）；
36.3 vs 33.4（Setting2，+8.7%）。
- 检测即插（Table 3，R50）：PETR 30.9/34.9 → 31.1/35.8；BEVDet4D 31.4/44.7 → 32.5/45.0；
Sparse4Dv3 46.3/56.4 → 46.4/57.0（+0.6 NDS）。
- **时窗消融（Table 5）**：
N=1 18.2/22.2 → N=3 18.3/22.4 → N=4 18.8/22.8 → N=5 20.1/23.5（mAP +1.9/NDS +1.3，论文口径
 +8.8%/+5.9% 相对值；N=1 即 UniPAD）。
- **时序建模方式（Table 6）**：None 18.2/22.2；Warp-Cat（SOLOFusion 式对齐+concat+MLP）
18.9/22.6；Short-term 18.3/22.4；Long-term 19.5/23.2；Long+Short 20.1/23.5。

**消融要点**：证明了（a）时窗长度单调有效且到 5 帧未饱和；（b）
长期时序 transformer > Warp-Cat > 短期（Table 6）
——在预训练语境下"隐式时序注意力"胜过显式 warp+concat。没证明：
更晚停饱和点的时窗扫描（GPU 限制）；radar 模态。

**假设与局限**：场景流 GT 无（自监督），但依赖相机帧间一致性；
800×450 降分辨率是为 3090 训练妥协（对比表中 UniPAD 同降，公平但与原文 UniPAD 数字不同）；
无 radar。渲染监督仍用 LiDAR 深度。

**代码**：github.com/hustvl/MIM4D，79★，Apache-2.0，pushed 2025-05-30（本轮 API 核验）；
核心文件未读。

**对 R4Det 的可用点与警告**：
- 可用：
Table 5 的 N 扫描说明"预训练收益主要来自时序窗口供给的多视几何约束"，这对我们理解"时序在预
训练里的角色"比"在检测器里"更干净。
- 可用：Table 1 与 UniPAD 同分辨率同 schedule 对照（+0.8/+1.1）
——证明时序建模在预训练里的边际收益存在但不大；我们若做预训练线，预期收益量级以此为锚。
- 警告：所有下游是 camera-only（UVTR/PETR/BEVDet4D/Sparse4Dv3）；
radar-camera 联合预训练无先例，收益不可外推。
- 警告：
Sparse4Dv3 + MIM4D 仅 +0.6 NDS——强时序检测器上预训练边际收益快速递减，与本项目"检测器已有时
序（DGTF）"的现状一致：预训练线的期望值要按 +0.5 NDS 级别设定。

**核验状态**：所有数字本轮抄自 2403.08760 PDF（Table 1-6）。
B 报告"全文+时序消融"定位，未引用具体数字；无出入。

---

### UnO（ECCV 2024）— arXiv 2406.08691
**一句话定位**：无监督连续 4D 占据场预测（17.4M 参数小模型）：
LiDAR 原始监督 + 轻量隐式占据 decoder，占位在"预测未来占据"但**全文无检测 AP 实验**——是"WM
 预训练≠检测收益"方向的反向参照系。

**研究问题**：目标检测+轨迹预测的表征依赖稀疏/易错的物体级标注；
直接预测连续 4D 占据（3D 空间×时间）能否成为通用中间表征。竞争 4D-Occ（点云预测）
、free-space/depth-rendering 类目标。

**方法（机制细节）**：模型 = 序列 encoder（LiDAR 输入，H=5@0.6s 或 6@0.5s）
+ 4D 隐式占据 decoder（对任意连续 (x,y,z,t) 查询输出占据概率，仅 0.06M 参数）；
训练目标为原始 LiDAR 自监督占据（无需标注）；下游迁移：① 点云预测（加可微渲染头读深度）；
② BEV 语义占据预测（替换输入 z 为可学习 ψ，加轻量标签微调，BCE 监督）。

**实验设置**：Argoverse 2 / nuScenes / KITTI Odometry；
lr 8e-4 warmup 1000 iter + cosine，50k iterations，batch 16，AdamW；
每 batch 900,000 正/负查询点；评测 Chamfer/NFCD/L1/AbsRel（点云预测）
与 mAP/Soft-IoU（BEV 语义占据）。

**主要结论（数字+表号）**：
- 点云预测（Table 1）：AV2 NFCD 0.71 vs 4D-Occ 2.20；nuScenes 0.89 vs 1.40；
KITTI 0.72 vs 0.96（全部指标 SOTA，AV2 榜第一）。
- 预训练目标消融（Table 2，AV2 Sensor，下游点云预测 + BEV 语义占据）：
DEPTH-RENDERING NFCD 1.79/mAP 20.7；FREE-SPACE-RENDERING 1.16/39.6；
UNBALANCED UNO 0.84/43.6；**UNO 0.83/52.3/22.3 Soft-IoU**（占据目标 > 渲染目标）。
- 论文明确：检测类下游仅有 BEV 语义占据 mAP（语义占据查询的类别 AP），无 3D 检测 AP 实验。

**消融要点**：证明了占据场目标优于渲染类目标（Table 2）。没证明：
任何 3D 检测下游——连 BEV 语义占据都是微调后任务，非检测 AP。

**假设与局限**：LiDAR 必需（占据监督来自原始点云）；连续查询的评测协议自定（ROI ±70m/±4.5m）
；小模型（17.4M）设定与其余 WM 预训练（50M+）不同量级。论文 §1 自述定位：
为规划提供占据，不主张检测增益。

**代码**：无公开官方仓库（B 报告核查）；标"未公开/未读"。

**对 R4Det 的可用点与警告**：
- 可用：Table 2 的"占据目标 > 渲染目标"是预训练目标选择的依据：
若未来给 CBM/RSSM 加辅助监督，占据型目标比渲染型目标更被文献支持。
- 可用：连续 4D 占据场的"任意 (x,y,t)
 查询"接口设计，对 CBM 候选级查询（在候选位置/时刻查询 belief）有直接的接口借鉴价值。
- 警告：无检测 AP → 不可引用为"WM 预训练提升检测"的证据；
它只是"预测型中间表征"在非检测下游的正面案例。

**核验状态**：所有数字本轮抄自 2406.08691 PDF（Table 1-2）。
B 报告"确认无检测 AP"与本次一致。

---

### 小节：LAW——Latent World Model for E2E Driving（ICLR 2025）— arXiv 2406.08481
**定位**：规划向（非检测）：感知无关（perception-free）与感知依赖（perception-based）
两框架共用一个 latent world model——视觉 latent 跨帧 latent 预测损失（L_latent）
+ waypoint 监督；nuScenes L2/碰撞率 SOTA、NAVSIM PDMS SOTA、CARLA 闭环 SOTA。
**机制要点**：view attention 把 N 路图像特征压成 N 个视觉 latent（Eq.4）；
latent 世界模型用 deformable self-attention 做跨帧 latent 预测（训练目标 L_latent，无重建）
；waypoint query 对 latent 做 cross-attn 出轨迹（Eq.5-6）。nuScenes：
Swin-T 800×320，cosine 5e-5，batch 8，12 epochs（perception-free）；
两阶段 48+12 epochs（perception-based）。
**关键消融**（Table 4，nuScenes）：
latent prediction 对规划指标有效（B 报告定位级引用，未逐格抄录）；结论级：
latent 世界模型提升的是规划闭环指标，与检测 AP 不同轴。
**对 R4Det 的可用点**：
① 证明"latent 预测损失"可以在**完全不重建像素**的前提下兑现下游收益（规划轴）；
② 其"视觉 latent 数 N = 相机数"的压缩设计，是"状态维度远小于观测维度"的文献实例，与我们 z 
形态讨论相关。**警告**：无任何检测实验；
其 L_latent 是相邻帧 latent 一致性（类比我们的 prediction-line），不能作为检测收益证据。
**核验状态**：方法/框架/训练日程本轮从 PDF §4-5 实读；
Table 1-4 数字未逐格抄录（规划指标非本项目主指标），如实标注。
