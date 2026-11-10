# 01 实例/query 传播路线——逐篇深度卡片（7 篇）

> 用途：新对话把本文件加载进上下文即可获得该方向的论文设计与代码储备。
> 覆盖：StreamPETR、Sparse4D v2、Sparse4D v3、DORT、MOTR、MUTR3D、MOTRv2。
> 精修头族（Deformable DETR、DINO）见 `05_refinement_heads.md`；方向内四问比较见 `91_COMPARISON_instance_refinement.md`。
> 核验声明：本文件所有数字均由本次（2026-11-10）从 arXiv 官方 HTML 版逐表抄录并注明表号，未转抄自任何二手报告；每张卡片末尾有"核验状态"。B 报告（docs/agent_reports_20261109/B_external_survey.md）中与本轮读数不符之处在"核验状态"中标注。

---

### StreamPETR（ICCV 2023）— arXiv 2303.11926 (v2)
**一句话定位**：把稀疏 object query 当作时序隐状态、帧间递归传播的多视角 3D 检测器，用 motion-aware layer normalization（MLN）把 ego-pose/Δt/velocity 以条件仿射参数形式隐式注入，首次让 camera-only 在线方法追平 LiDAR 检测器的 NDS。

**研究问题**：BEV 时序（BEVDet4D/SOLOFusion 等）把 BEV 当中间表示，静态特征 warp 处理不了动目标、需要大感受野；perspective 时序（PETRv2/DETR4D/Sparse4D v1）query 与多帧图像特征反复交互，计算随帧数线性增长（O(T)）。论文提出第三条路线 object-centric：稀疏 query 本身作为传播载体，计算 O(1)。竞争对手是 SOLOFusion（当时 SOTA，16+1 帧长时序）与 PETRv2。

**方法（机制细节）**：
- - 状态载体 = memory queue（N×K，默认 N=4 帧、K=256/帧）。每帧结束后按分类分数取 top-K 前景 query，存五元组（context embedding Qc、object center Qp、velocity v、timestamp Δt、ego-pose 矩阵 E），FIFO 进出（论文 §4.2；
- 代码 `post_update_memory`，streampetr_head.py L345-367：L360 `torch.topk(rec_score, self.topk_proposals)`，L362-365 对 reference_points/memory/velocity 全部 `.detach()`，L367 `torch.cat([rec_memory, self.memory_embedding], dim=1)` FIFO 拼接）。
- 传播机制 = propagation transformer（decoder 每层两个注意力）：① hybrid attention 取代 self-attention，key/value 是「当前帧 query + 全部 memory query」的拼接（约 2k 个，远小于 image tokens，代价可忽略），同时承担去重与时序交互；② cross-attention 用 PETR 式全局注意力聚合当前帧图像特征。
- 运动对齐 = 两级：显式级，memory 中 Qp 用 E_t^{-1}·E_{t-1} 刚体投影到当前帧（静态假设）；隐式级 MLN，把 (E_{t-1}^t, v, Δt) 展平经两个线性层 ξ1/ξ2 输出仿射 (γ, β)，替换 LN 默认 affine，作用在 context embedding Qc 和位置编码 ψ(Q̃p) 上（式 10-11）。当前帧 query 的 v/Δt 零初始化，与历史 query 统一处理。
- 初始化 = 644 个随机初始化 query + 256 个上一帧传播 query 拼接（§4.3；另有 300+128 的轻量变体见表 1 注 ‡）。
- 损失 = Focal-PETR 基座损失 + query denoising（沿 DN-DETR，跟随 PETRv2）；辅助 2D 监督。
- 逐帧工作流（附录 Algorithm 1,四阶段）：① 运动补偿——读 memory 五元组,Qp 显式 Ego 投影对齐,对齐后 Q̃p 经单层 MLP ψ 生成位置编码,MLN 把 M=[E,Δt,v] 注入 Q_pe 与 Q_c;② query 生成——可学习 [Q_pe^init, Q_c^init] 与上帧传播的 [Q̃_pe^{t-1}, Q̃_c^{t-1}] 拼接;③ L 层迭代——每层 Hybrid_Attn（当前 query × 历史 query）+ Cross_Attn（当前 query × 图像 token+PETR 3D PE）;**位置编码逐层保持不变（Q_pe^{i+1} ← Q_pe^i）,只有内容向量更新**;④ Head 输出 b^t=(x,y,z,l,w,h,θ,vx,vy,cls),top-K 写回 memory。
- 训练细节（附录 A.2）：8 帧训练窗口中**前 6 帧 detach 梯度、只对最后 2 帧计算损失**——跨帧 BPTT 被工程性截断；Flash Attention 使 V2-99/1600×640 训练显存 61G→27G（Table 9）。

**实验设置**：nuScenes（700/150/150，2Hz keyframe）+ Waymo（20% 训练数据）。AdamW、batch 16、lr 4e-4 cosine；消融 24 epoch、对比 60 epoch；ViT-L 仅 24 epoch。输入 R50 256×704 / R101-V2-99 512×1408；只用 keyframe 训练与推理；无 CBGS；训练序列随机跳 1 帧做时序增强。指标 mAP/NDS/五个 TP 误差 + AMOTA。baseline = Focal-PETR（单帧）与 SOLOFusion。

**主要结论（数字+表号）**：
- Table 1（val）：R50/256×704：mAP 0.432 / NDS 0.540 / 27.1 FPS；nuImages 预训练+300/128 query 变体 0.450/0.550、31.7 FPS，超 SOLOFusion 同分辨率 0.427/0.534/11.4 FPS。R101/512×1408：0.504/0.592。
- Table 2（test）：V2-99 0.550/0.636；ViT-L 0.620/0.676/mAOE 0.258（首个与 CenterPoint 0.603/0.673 可比的在线 camera 方法）。
- Table 3（tracking test）：AMOTA 0.653 / RECALL 73.3% / IDS 1037，超 ByteTrackv2 0.564 +8.9 AMOTA、超 CenterPoint 0.638。
- Table 4（Waymo val，24ep，τ=5）：mAPL 0.399 / mAP 0.553 / mAPH 0.517；测试期把 τ 从 5 改 1 仅轻微下降（0.395/0.551/0.518），证明对传感器频率变化的适应。
- Table 10：移植到 DETR3D（Stream-DETR3D）0.347/0.422 → 0.396/0.490（+4.9 mAP/+6.8 NDS），速度几乎不变（6.3→6.2 FPS）。

**消融要点**：
- Table 7（memory 帧数 N）：0 帧 0.317/0.372 → 1 帧 0.394/0.501（+7.7 mAP）→ 2 帧 0.401/0.505 → 3 帧 0.400 → 4 帧 0.402（饱和）。1 帧记忆拿走大部分增益，之后靠递归传播继续积累。
- Table 5（训练窗口长度）：1→2→4→8→12 帧，online 测试 0.317→0.315→0.366→0.402→0.402 mAP；8 帧后 online 反超 sliding window（0.402 vs 0.396），12 帧增益有限。
- Table 6（MLN）：baseline 0.378/0.483；显式运动补偿 MC 0.380/0.481（mAP +0.2 但 NDS 反降，论文归因早期训练误差传播）；MLN+ego-pose 0.398/0.501（+2.0 mAP）；再加 Δt+v 0.402/0.505（再 +0.4）。**隐式条件化显著优于显式 warp**。
- Table 8（传播形式）：perspective 记忆 0.361/0.459/18.9 FPS；object 记忆不带传播 0.395/0.496；object+传播 query 0.402/0.505（传播本身 +0.7 mAP/+0.9 NDS）；两者叠加 0.402/0.503（无增益）——query 间全局交互已足够。
- 没证明的：K=256/帧的容量-性能曲线（只给了"确保召回"的定性理由）；MLN 各分量在 DETR3D 上的独立拆分。

**假设与局限**：
- 自述（§5.5）：远距离（>30m）目标 FP/重复预测是 camera 方法通病；室内外复杂场景下可容忍。
- 隐含假设：ego-pose 精确已知（MLN 直接消费 E 矩阵，未做位姿噪声实验）；静态假设的显式投影 + 隐式 MLN 都只建模匀速直线运动（v 标量）；训练-测试一致性靠 8 帧窗口缓解，更长的时序行为未验证；记忆筛选完全依赖分类分数质量（与 DINO 发现的"cls 分数不是 box 质量的好代理"存在张力，论文未讨论）。

**代码**：https://github.com/exiawsh/StreamPETR （850★，pushed 2024-06，LICENSE 文件为 Apache-2.0）。本次实读：`projects/mmdet3d_plugin/models/dense_heads/streampetr_head.py`（L70 `topk_proposals=256` 默认值、L345-367 `post_update_memory` 的 topk/detach/FIFO、L394 memory_center detach）。

**对 R4Det 的可用点与警告**：
- - 可直接借用的设计：① 五元组记忆（结构化几何 + 隐式特征 + 时间戳 + ego-pose）正是 CBM 候选级 belief 的确定性版本，本项目的概率扩展必须以它为同预算对照；
- ② MLN 条件仿射（ego-pose + Δt + v → LN 的 γ/β）比显式 warp 稳（+2.0 vs +0.2 mAP），若 SGCB 的对齐分支在选实现，先做 MLN 式替换实验；
- ③ top-K 前景筛选 + detach + FIFO 是文献工程共识（B 报告 P2 结论本次代码级复核成立）。
- - 警告：① 它的 KITTI 口径行为未验证——nuScenes 2Hz 下 2 帧记忆饱和，KITTI 帧率更高、序列更长，饱和点不能外推；
- ② 记忆写入按 cls 分数 top-K，而 cls 分数与 box 质量的错配正是 Sparse4Dv3 QE 要修的问题——CBM 若沿用 cls 筛选，需自带质量校准；
- ③ 它对动目标的优势来自 query 全局交互+MLN，而非显式速度补偿——把 Doppler 速度直接拿来 warp 时应引用 DORT/4DR360 的正例与 StreamPETR 的 MC 反例，说明差异来自监督来源（Doppler 有独立观测，camera velocity 是回归量）。

**核验状态**：全部数字本次直接抄自 arXiv 2303.11926v2 HTML 表格（Table 1-10 均读到原文行）；代码行号本次实测（streampetr_head.py 1038 行版本）。与 B 报告一致项：Table 7 单帧→记忆 +7.7、Table 8 传播 +0.7、Table 6 MC/MLN 数字、detach 位置 L363。无出入项。

---

### Sparse4D v2（arXiv 2023-05）— arXiv 2305.14018 (v2)
**一句话定位**：把 Sparse4D v1 的"多帧采样融合"（O(T)）改造成"实例级递归传播"（O(1)）的稀疏 3D 检测器：anchor 显式刚体投影、instance feature 原样携带、anchor embedding 重编码，配单帧层负责新生物体、CUDA 化高效形变聚合与稠密深度监督。

**研究问题**：Sparse4D v1 时序模块要把当前 anchor 投影到每个历史帧再采样，计算随帧数线性涨（v1 21.5 FPS@1帧 → 6.1 FPS@9帧，Table 1），且无法利用长期信息。与 BEV 路线（SOLOFusion/VideoBEV）和 query 路线（StreamPETR，同期）竞争。

**方法（机制细节）**：
- 实例三元组：anchor（结构化 box 状态，物理有意义）+ instance feature（图像语义）+ anchor embedding（anchor 经小网络 Ψ 的编码）。传播只需式(1)：A_t = Project(A_{t-1})，E_t = Ψ(A_t)，F_t = F_{t-1}——**隐式特征不承担几何对齐**，对齐误差被限制在结构化通道。
- anchor 定义为 11 维 {x,y,z,w,l,h,sin yaw,cos yaw,vx,vy,vz}（式 2）：位置 = R([x,y,z]+d_t·v)+T（速度补偿 + ego 刚体变换），尺寸不变，yaw 与速度向量随 R 旋转。
- 解码器 = 1 个 Single-Frame Layer（SFL）+ 5 个 Multi-Frame Layer（MFL）。SFL 只有形变聚合+FFN+refine，负责从 900 个 anchor 里筛出高置信前景；MFL 额外带 temporal cross-attention（与历史实例）+ instance self-attention。总 900 实例 = 600 时序实例（历史输出）+ 300 单帧实例（§4.2）。
- Efficient Deformable Aggregation（EDA）：把多尺度多视角采样+加权求和封装成单个 CUDA 算子，单线程复杂度 N×S（点最多投影到 2 个视角，实际 2S）。
- Camera Parameter Encoding（CPE）：把相机内外参映射到高维向量加进 instance feature 再算采样权重——修复 v1 中权重 FC 层"隐式记死训练集相机参数、换相机顺序就崩"的泛化缺陷。
- Dense Depth Supervision（DDS）：每个尺度 1×1 conv 输出等效焦距下深度，LiDAR 点监督，L1 损失，推理不激活。
- 记忆管理（代码 instance_bank.py）：cache() 中 instance_feature/anchor/confidence 全 `.detach()`（L182-184）；confidence_decay=0.6（L35）：老实例置信度按帧衰减后与新置信度取 max（L189-191）——软死亡机制；topk 选择传播实例。

**实验设置**：nuScenes val/test。R50/R101/V2-99 + FPN；R 系 ImageNet-1K 或 nuImages 预训练、V2-99 用 DD3D。全部 100 epoch AdamW、无 CBGS、图像+lidar rotation 增强、SOLOFusion 式 sequential iteration 训练。消融统一 R50+ImageNet、256×704。

**主要结论（数字+表号）**：
- Table 3（消融，val）：Exp1 无时序 0.341/0.414；Exp5 全量 0.439/0.539——**时序递归 +9.8 mAP/+12.5 NDS**。
- Table 1：v1 1帧 21.5 FPS/424M → 9帧 6.1 FPS/1149M；v2 19.4 FPS/432M（与帧数无关）。
- Table 2（EDA）：训练显存 6328→3100 MB（-51%）、最大 batch 3→8、100ep 训练时长 23.5→14.5 h；推理显存 925→432M（-53%）、FPS 13.7→20.3。
- - Table 4（val）：R50/256×704：0.439/0.539/20.3 FPS（VideoBEV 0.422/0.535，StreamPETR 0.432/0.537/26.7）；
- R101/512×1408：0.485/0.580/8.4 FPS；
- +nuImages 0.505/0.594；
- 再加未来帧（离线）0.521/0.608/7.1 FPS。低分辨率下速度低于 StreamPETR（20.3 vs 26.7），高分辨率反超（8.4 vs 6.4）——sparse 头计算量与分辨率无关。
- Table 5（test）：V2-99 0.557/0.638（StreamPETR 0.550/0.636）。

**消融要点**：
- Table 3：去掉 SFL（全部变 MFL）-3.5 mAP/-2.0 NDS（Exp2 vs Exp3）——新生选择必须有专职路径；去掉 CPE -2.0 mAP 且 mAOE 0.475→0.523（+4.8，朝向最伤）；去掉 DDS 直接训练崩溃（Exp4 mAP 0.354/mAOE 0.730，论文归因 gradient collapse）。
- 没证明的：confidence_decay=0.6 无超参消融；600/300 的实例配比无消融；时序实例数 600 vs 其他容量未扫。

**假设与局限**：
- 自述（§5）：泛化性、场景鲁棒性、远距检测均未验证；低分辨率速度劣势承认。
- 隐含假设：LiDAR 可用于训练（DDS）；ego-pose 与相机参数精确已知（anchor 投影/CPE 直接消费）；匀速模型足够（d_t·v 一阶补偿）；时序实例的"身份"由置信度衰减隐式管理，无显式轨迹概念（ID 由 v3 才引入）。

**代码**：https://github.com/linxuewu/Sparse4D （529★，MIT，pushed 2024-06；v1&v2）。本次实读：`projects/mmdet3d_plugin/models/instance_bank.py`（L12-21 topk、L35 confidence_decay=0.6、L97 `anchor_handler.anchor_projection`、L145-164 update/topk 选择、L166-198 cache 的 detach 与 decay-max）。

**对 R4Det 的可用点与警告**：
- 可直接借用：① anchor/feature/embedding 三元组是"状态分解"范式（B 报告 P1）的原始出处，SGCB 候选若要携带历史状态，应按此结构化通道做几何投影、隐式通道原样传递；② confidence_decay 是现成的软死亡先验，CBM 候选池淘汰可以直接对照（decay=0.6 每帧,无消融——需自己扫）；③ SFL/MFL 分层 = "每帧永远保留一条当帧观测初始化路径"的最小实现，对应本项目防"状态污染"的新生管理。
- - 警告：① DDS 崩溃案例（Exp4）说明稀疏检测器对辅助监督的依赖极强——R4Det 加任何稀疏读出头时,若发现早期不收敛,优先查辅助监督而不是调 lr；
- ② 它的速度来自历史帧的 GT-监督 velocity 回归（无独立观测源）,radar 场景下 velocity 有 Doppler 直接测量,投影公式里 d_t·v 的误差结构会不同,不能照搬结论；
- ③ 论文的 +9.8 mAP 是"加时序"总增益,不是"递归传播 vs 多帧采样"的对照——后者要 v1/v2 同预算对比,文献里没有干净的这一刀。

**核验状态**：Table 1-5 全部本次抄自 HTML 原表；代码行号实测。与 B 报告一致：+9.8/+12.5（Table 3 Exp1 vs Exp5）、instance_bank.py L97/L182-184。出入：B 报告写 detach 在 182-184、decay 在 182-190——decay-max 实际在 L189-191,差异 ≤2 行,以本次为准。

---

### Sparse4D v3（arXiv 2023-11）— arXiv 2311.11722 (v1)
**一句话定位**：在 v2 递归框架上加三个训练/结构改进——时序实例去噪（DN）、质量估计（centerness+yawness）、解耦注意力——并把检测器零训练改动地扩展成端到端跟踪器（推理期 ID 分配），R50 上 +3.0 mAP/+2.2 NDS/+7.6 AMOTA。

**研究问题**：稀疏检测器因一对一匹配正样本少、收敛慢于 dense；2D 的 DN-DETR/DINO 已证 DN 有效但未移植到 3D 时序递归。同时分类置信度不是 box 质量的好代理,排名失真伤 mATE。竞争对象 = v2 自身与 StreamPETR。

**方法（机制细节）**：
- Temporal Instance Denoising：GT 加噪生成 M=5 组噪声实例,噪声两档：ΔA_{i,j,1} ∈ (-x,x)（近）与 ΔA_{i,j,2} ∈ (-2x,-x)∪(x,2x)（远）。**与 DINO 的关键差异：不用"近=正/远=负"的固定标签,而是每组噪声实例独立与 GT 做二分图匹配定正负**——论文明确指出 DINO 式分配有歧义风险（远噪声可能离 GT 更近）。加注意力 mask 保证组间、噪声与可学习实例间零交互。时序 DN：每帧随机选 M'=3/5 组噪声实例按与非噪声实例相同的投影规则（ego-pose+速度补偿）传播到下一帧,特征直接作为下一帧初始化。
- Quality Estimation：centerness C=exp(-||pos_pred-pos_gt||₂)（focal loss）+ yawness Y=[sin yaw,cos yaw]_pred·[sin yaw,cos yaw]_gt（CE loss）；推理时 score = centerness × cls 置信度重排名。
- Decoupled Attention：把 v2 中 anchor embedding 与 instance feature 的"相加后算注意力"改为"拼接后算",作用在 self-attention 与 temporal cross-attention 的 multi-head 层级（比 Conditional DETR 的 per-head 拼接更外层,保留灵活性）。
- 跟踪扩展（Algorithm 1）：实例重定义为轨迹（ID+逐帧 box）；检测置信度超 T=0.25 锁定并赋予 ID,ID 永不改变；未锁定实例照常传播；掉锁实例置信度按 S=0.6 衰减参与排名;生命周期完全交给 v2 的 top-k,零训练改动、零 GT-ID 监督。
- 配置：6 层 decoder、900 实例、Nt=600 时序、embedding 256、7 固定+6 可学习 keypoint；保留 v2 的 DDS。

**实验设置**：nuScenes val/test。R50（ImageNet-1k）/R101（nuImages）/V2-99（DD3D）；100 epoch AdamW 无 CBGS；sequential iteration；输入 256×704 / 512×1408 / 640×1600。指标 mAP/NDS + AMOTA/AMOTP/IDS/Recall/MOTA/MOTAR。

**主要结论（数字+表号）**：
- Table 1（val）：R50/256×704：0.469/0.561/19.8 FPS（v2 0.439/0.539/20.3）；R101†/512×1408：0.537/0.623/8.2 FPS（v2† 0.505/0.594、StreamPETR† 0.504/0.592/6.4）。
- Table 2（test）：V2-99 0.570/0.656（v2 0.557/0.638）；mATE 0.412 显著优于 dense-BEV 系（SOLOFusion 0.453）。
- Table 3（tracking val）：R50 AMOTA 0.490/AMOTP 1.164/IDS 430，超同配置 DORT 0.424 +6.6；R101 AMOTA 0.567/IDS 557，超 DQTrack 0.407 +16.0、IDS -44.5%。
- Table 4（tracking test）：AMOTA 0.574/AMOTP 0.970/IDS 669/MOTAR 0.779——注意 AMOTA 略低于 DORT 的 0.576（ConvNeXt-B）。
- Table 6：未来 8 帧特征融合（离线）：R101 0.570→0.613/0.658→0.690（mAVE 0.202→0.144）；EVA02-L backbone 0.630/0.694；两者叠加 0.668/0.719/AMOTA 0.677,部分指标超 LiDAR 的 TransFusion-L（NDS 0.702）。

**消融要点**（Table 5，累计）：
- - v2 0.439/0.539/AMOTA 0.414 → +单帧 DN 0.447/0.548/0.445（+0.8 mAP/+0.9 NDS）→ +解耦注意力 0.458/0.551/0.472（+1.1 mAP,mAVE -1.9）→ +时序 DN 0.462/0.557/0.457（+0.4 mAP/+0.6 NDS）→ +centerness 0.463/0.554/0.466（mATE -1.8 但 mAOE 0.454→0.517 恶化）→ +yawness 0.469/0.561/0.490（合计 +3.0 mAP/+2.2 NDS/+7.6 AMOTA；
- QE 合计 mATE -2.8/mAVE -1.9）。
- Fig 6(b,c)：centerness 修复低召回/高阈值区（recall≤0.1 或 thresh≥0.95）的平移误差——机制级证据:cls 分数确实不能反映 box 质量。
- 没证明的：M=5、M'=3 的取值无消融；噪声幅度 (-x,x) 的 x 无扫参；解耦注意力与 DN 的交叉效应未单独分解。

**假设与局限**：
- 自述（§5）：跟踪是初步尝试、提升空间大；lidar/多模态扩展留作未来。
- 隐含假设：GT box 可用于构造 DN 训练对（推理期无此依赖）；ID 锁定阈值 T=0.25 全类共用；置信度衰减 S=0.6 沿用 v2 无消融；时序 DN 假设"噪声实例的跨帧投影与真实实例同样成立"——若速度回归有偏,噪声实例的对齐误差会教坏匹配。

**代码**：论文写 "Code will be released at github.com/linxuewu/Sparse4D"，本轮核查该仓库无 v3 代码（B 报告同判）。v3 代码未读（未放出）。

**对 R4Det 的可用点与警告**：
- 可直接借用：① QE 的 centerness/yawness 是"给候选打质量分"的最小成熟方案,SGCB/CBM 的候选 ranking 可以直接对照"cls-only vs cls×centerness"两臂——文献证据 mATE -2.8;② 时序 DN 把 2D 去噪移植到递归传播框架的完整配方（组独立匹配 + 噪声实例同样投影）,若 CBM 加 DN 类辅助监督,这是唯一 3D 时序先例;③ 解耦注意力（concat 代替 add）在 SGCB 的 keypoint 特征+anchor embedding 融合处可单变量验证。
- 警告：① centerness 单独用会伤 mAOE（+0.063）,必须与 yawness 配对——单加质量项的消融别只看一个 TP 指标;② v3 的 AMOTA 在 test 上并未超过 DORT（0.574 vs 0.576）,其"跟踪优势"主要在 val 配置对比——引用时别写成全面 SOTA;③ 时序 DN 的 M'=3/5 无消融,迁移时把组数当作超参而非定式。

**核验状态**：Table 1-6 全部本次抄自 HTML 原表。与 B 报告一致：单帧 DN +0.8、时序 DN +0.4 mAP、QE 合计 +0.8 mAP。出入：B 报告写"QE +0.8 mAP",论文正文也写 0.8,但按 Table 5 实算 0.469-0.462=+0.7（正文四舍五入）;B 报告未提"centerness 单用恶化 mAOE 0.517"这一关键细节。

---

### DORT（CoRL 2023，venue 依 B 报告口径，论文 HTML 未标注）— arXiv 2303.16628 (v2)
**一句话定位**：在 BEVDepth 式 dense 时序框架里显式建模动目标：候选 box 由单目检测器提出,以物体为中心的局部 3D volume 上构造考虑物体运动的时序 cost volume,递归 3 轮"建特征→回归 box+运动残差→更新特征",并用 Laplacian 分布建模残差不确定性。

**研究问题**：BEVDet4D/BEVFormer/DfM 等 cross-frame 聚合全部假设目标静态——DORT 推导出深度偏差 Δz 与物体运动成线性（式 14）,nuScenes 统计 51% 目标跨帧在动（Fig 2）,朝向/远离 ego 的运动会导致深度偏近/偏远,直接威胁决策反应时间。同时"同时估位置与运动"是鸡生蛋问题且两帧下 ill-posed——需要刚体假设+多帧约束。

**方法（机制细节）**：
- 前置检测器 PGD（单目 perspective 3D 检测器）输出候选 box+初始运动;只回归残差。
- Object-wise Local Volume：以候选 box 中心为中心的 3D RoI 体素（训练 0.8m 网格,X/Z ∈ [-5,5]m,Y ∈ [-4,2]m;测试 0.4m）,从 BEVDepth 式 2.5D frustum（深度分布加权 lift）双线性采样得到;物体级 BEV 特征 28×28×256（附录 A.1）。全局 volume 的三大问题（背景占比、检测范围预定义、对象操作不便）被绕开。
- Recurrent Dynamic Objects Modeling（k=3 轮）：每轮 ① 构造时序 cost volume——对局部体素每点 p,查前一帧 T^obj·T^ego·p 处特征（刚体假设:点运动=物体运动）;② RefineNet（6 个残差块,前三 256 通道后三 64,avg-pool 后 4 层 MLP）回归 (x,y,z,w,h,l,θ,vx,vy) 残差;③ 损失用 Laplacian 分布:L = Σ_b (√2/σ_b·||Δb̂-Δb|| + log σ_b),σ_b 是网络输出的逐属性标准差（式 15）——**不确定度感知的残差回归**;④ 多帧融合:各对帧的估计按 softmax(e^{σ}) 加权（式 16）;⑤ 用融合结果更新 box,重建 volume,进入下一轮。
- 训练损失 L = L_pv + Σ_i L_refine^i,各轮等权（式 17）。
- 跟踪 = 把当前检测按 (ego-pose + 估计速度) 反投影到过去帧,L2 最近中心贪心匹配 + Kalman filter;预处理 NMS（3D IoU 0.1）+ 置信度 0.25 过滤;连续 2 帧未匹配删除（附录 A.2）。

**实验设置**：nuScenes。R50+FPN（消融与 val）、ConvNeXt-Base（test,1600×640,体素 0.4m）;PGD 先训,递归模块 24 epoch,AdamW wd 1e-2,lr 2e-4 → 2e-5(18ep) → 2e-6(22ep);CBGS;2D 增强翻转/resize [0.36,0.55]/crop 704×256;采样过去 keyframe 序列。指标 mAP/NDS/mAVE + AMOTA/AMOTP。

**主要结论（数字+表号）**：
- Table 2（test detection）：54.5 mAP/0.44 mATE/62.5 NDS,超 SOLOFusion（54.0/61.9）0.5 mAP、mAVE 相对降 7.4%（0.25 vs 0.27）。
- Table 3（test tracking）：AMOTA 57.6/AMOTP 0.951/MOTAR 77.1,超 UVTR 51.9 +5.7。
- Table 4（val detection,R50/704×256）：2 帧输入 37.9 mAP/51.4 NDS（BEVDepth 2 帧 35.1/47.5）;8 帧 41.8/53.4（BEVDepth* 8 帧 39.8/52.3）;更长输入 43.6/54.0 ≥ SOLOFusion 16 帧 42.7/53.4。
- Table 5（val tracking）：AMOTA 42.4/AMOTP 1.264/Recall 49.2（QTrack 34.7、MUTR3D 29.4）。
- Table 6（局部 volume）：PGD+LocalVolume 33.1/40.5 ≈ BEVDepth 33.3/40.6,但 BEV FLOPS 25.2 vs 74.4。
- Table 8（换前置检测器）：DORT+BEVDepth 38.1/52.1 ≈ DORT+PGD 37.9/52.1——对前置检测器不敏感。
- Table 9（关联方式）：几何距离 42.4 AMOTA > BEV-Embedding 40.1 > PV-Embedding 36.8——纯几何关联优于学到的外观 embedding,且更简单。

**消融要点**：
- Table 7（运动建模,1 历史帧）：静态假设 35.0 mAP/47.1 NDS/0.37 mAVE;GT 运动 39.3 mAP（**+4.3,oracle 上界**）;预测运动 37.9/52.1/0.31（+2.9 mAP）。运动建模的天花板与实现值都有定量。
- Fig 5（迭代轮数曲线）：静态假设在前 1-2 轮有 ~2 mAP 增益后停滞（时序特征不准）;显式建模随轮数持续提升——递归精修的前提是特征在变准。
- 没证明的：k=3 无表格消融（只有曲线）;无 FPS 数据——3 轮逐候选建 cost volume 的推理成本未报告;Laplacian σ_b 无校准实验。

**假设与局限**：
- 自述（式 15 上下文）：匀速假设跨帧成立、刚体假设近似车辆（行人等形变目标例外,引用了文献承认监督噪声）;论文明说"some frames may contain noise (inaccurate labels, violation of rigid-body assumption)"。
- 隐含假设：ego-pose 精确;PGD 的 2D 检测召回足够高（局部 volume 的前景覆盖靠它）;每次迭代重建全部候选 volume 的算力可接受（但未报 FPS）;速度只在参考帧估计,跨帧速度波动不显式建模（靠多帧融合自适应）。

**代码**：论文给 https://github.com/SmartBot-PJLab/DORT ,该地址现重定向至 InternRobotics/DORT（69★,无 license,pushed 2024-01,仅 README 级内容）。核心 RefineNet/volume 构造代码未读（仓库无可运行训练代码）。

**对 R4Det 的可用点与警告**：
- 可直接借用：① **GT-motion oracle 消融范式（Table 7）**——R4Det 的候选对齐分支若引入 Doppler 速度,应先跑"GT 速度 oracle"定天花板,再跑"估计速度"看实现率,这一刀把"运动建模总价值"与"估计质量损失"解耦,是现成的 hypothesis 检验模板;② Laplacian 残差 + 可学习 σ_b 是把"不确定度"引入候选精修的最小先例,与 CBM 的概率 belief 主张同族,但注意 DORT 没有跨帧传播 σ_b、也没有校准实验——这正是本项目可占的位置;③ "几何距离关联 > 学习 embedding 关联"（Table 9）支持用几何/运动量做候选关联主信号。
- 警告：① DORT 是 dense-BEV 侧的动目标建模,载体是局部 cost volume 而非 query——把它的结论搬到 SGCB 时,载体差异（体素特征 vs query 向量）会改变"哪一步最容易错";② 速度估计只用参考帧单点,radar Doppler 每帧都有测量,结构上比它更适合做逐帧更新;③ 无速度/延迟数据,复现前先按 0.8m/64 通道估算局部 volume 开销。

**核验状态**：Table 2-9 全部本次抄自 HTML 原表（含补充材料 Table 8/9）。与 B 报告一致：GT +4.3/est +2.9（Table 7）。出入：无数字出入;venue（CoRL23）未能在论文内独立核实,如实标注。

---

### MOTR（ECCV 2022）— arXiv 2105.03247 (v4)
**一句话定位**：2D 多目标跟踪的"set of sequence prediction"开山作：track query 逐帧递归传播 + tracklet-aware label assignment + QIM（进出门槛/TAN 时序聚合）+ CAL 整段视频损失,完全端到端、无 NMS/IoU 匹配/ReID。

**研究问题**：tracking-by-detection（SORT/DeepSORT/ByteTrack）靠关联后处理,时序信息流被匹配步骤截断;同期的 TrackFormer/TransTrack 仍需 Track NMS/ReID/IoU 匹配。MOTR 主张 track query 就是轨迹的隐状态,把 MOT 变成序列预测。

**方法（机制细节）**：
- 基座 Deformable DETR + ResNet50。两类 query：detect query（可学习,固定 300,只负责新生物）+ track query（上一帧输出 hidden state 生成,变长集合,每个负责一条轨迹）。
- Tracklet-Aware Label Assignment（TALA）：detect query 只与"新出现 GT"二分匹配（式 1）;track query 沿用上帧分配 ω_tr^i = ω_tr^{i-1} ∪ ω_det^{i-1}（式 2）——已跟踪目标不再参与匹配,靠 decoder self-attention 抑制 detect query 重复检出已跟踪目标。
- QIM（query interaction module）：① 进出机制——训练期 hidden state 若匹配 GT 消失或 IoU<0.5 即删除;推理期 detect query 分数 > τ_en（0.8）进入,track query 连续 M 帧分数 < τ_ex（0.6）退出;② TAN（temporal aggregation network）——一个改造成本极低的 decoder layer:MHA 的 key/query = 上帧 track query + 本帧 hidden state 之和,value = hidden state,再 FFN、与新生物 hidden state 拼接成下帧 track query 集合。
- CAL（collective average loss）：整段 clip 的损失按帧累计、除以总 GT 数（式 3）;单帧损失 cls(focal)+L1+GIoU（式 4）。
- 训练增强：track query 以 p_drop=0.1 概率擦除（多造新生物样本）、以 p_insert=0.3 概率插入 FP 轨迹（模拟消失目标）;关键帧随机间隔采样。

**实验设置**：MOT17（200ep,lr×0.1@100）、DanceTrack（20ep）、BDD100K（20ep 多类）;batch=1×5 帧 clip,clip 长度按训练进度 2→5 渐增;AdamW lr 2e-4;从 COCO 预训练 Deformable DETR 初始化;输入短边 800/长边≤1533,V100 上 7.5 FPS。指标 HOTA/AssA/DetA/MOTA/IDF1/IDS。

**主要结论（数字+表号）**：
- Table 3（MOT17 test）：MOTR HOTA 57.8/AssA 55.7/IDF1 68.6/MOTA 73.4/IDS 2439——关联类指标（IDF1 +4.5）超 TransTrack/TrackFormer,但 MOTA 73.4 低于 TransTrack 74.5,更远低于 ByteTrack 80.3。
- Table 4（DanceTrack test,外观一致+运动多样）：HOTA 54.2/AssA 40.2,超 ByteTrack 47.7/32.1（**+6.5 HOTA/+8.1 AssA**）;但 DetA 73.5、MOTA 79.7 低于 OC-SORT 时代前最好检测器——检测弱、关联强。
- Table 5（BDD100K val 多类）：mMOTA 32.0/mIDF1 43.5/IDSw 3493,优于基线方法但 mIDF1 略低于 Yu et al. 44.5。
- Table 6a（组件）：无 track query 时 IDF1 仅 1.2、IDS 33198;+track query 37.1 MOTA/49.8 IDF1;+TAN 44.9/63.4;+CAL 47.5/56.1;全量 53.2/70.5/155。

**消融要点**：
- Table 6b（clip 长度）：2 帧 44.9/63.4 → 5 帧 53.2/70.5 MOTA/IDF1——CAL 的长时程训练是主要增益来源之一。
- Table 6c/d：p_drop=0.1、p_insert=0.3 最优;两者过大（0.5/0.7）都明显掉分。
- Table 6e：τ_en/τ_ex 在 0.5-0.9 范围内不敏感（±0.5 MOTA）。
- Table 6f（采样间隔）：间隔 10 最优（IDS 155）,间隔过小落入局部最优,过大（12）抓不到长程动态。
- 没证明的：TAN 相对"无 TAN 但保留进出机制"的独立拆分（6a 的 +TAN 行同时含两者）;3D/多相机扩展未做。

**假设与局限**：
- 自述 Limitations 节（明确两条）：① **新生物检测不满意——detect query 被自注意力抑制,伤新生检出,MOTA 上不去**;② 帧级 query 传播限制训练效率,VisTR 式并行解码在复杂 MOT 场景失败。
- 隐含假设：GT 身份连续可用（TALA 依赖 tracklet 身份）;单类行人为主;帧率均匀性靠随机间隔近似;进出阈值跨场景可迁移（仅消融了 MOT17 内）。

- 轨迹状态的数据结构（代码级）：每条 track instance 持有 obj_idxes（GT 身份）、matched_gt_idxes、disappear_time、iou、scores、pred_boxes/pred_logits、output_embedding、mem_bank（定长 FIFO 历史特征）与 mem_padding_mask（`models/motr.py` L454-475）——"轨迹 = 结构化状态包"的 2D 参考实现;训练期逐帧身份由 criterion.match_for_single_frame 分配（L557-559）。
- 与 Deformable DETR 的继承关系（代码级）：box 预测 = bbox_embed(hs) + inverse_sigmoid(reference) 后 sigmoid（L524-532）,reference 逐层来自 decoder 的 inter_references——即完整继承了迭代精修的参数化,只把 reference 的跨帧来源换成 track query。

**代码**：https://github.com/megvii-research/MOTR （814★,MIT LICENSE 文件,pushed 2024-01）。本次实读：`models/motr.py`（L454-475 `_generate_empty_tracks`:300 条空轨迹、obj_idxes/matched_gt_idxes/disappear_time/iou/mem_bank 字段;L515 decoder 前向以 track_instances.ref_pts 为参考点;L524-532 box 更新 = bbox_embed 输出 + inverse_sigmoid(reference) 再 sigmoid——与 Deformable DETR 同族;L545-559 后处理与训练期逐帧匹配）。

**对 R4Det 的可用点与警告**：
- 可直接借用：① TALA 的"已跟踪/新生双通道监督"是 CBM 候选池训练分配的直接模板——历史候选不参与二分匹配、固定身份监督,新候选才匹配;② p_drop/p_insert 式生命周期增强解决"进出样本稀缺",CBM 若有候选进出机制,这是现成训练技巧（最优值 0.1/0.3,过大连 P 级损伤都测出来了）;③ TAN 的实现极便宜（一个 decoder layer 的 key/query 改造）,若 SGCB 候选要聚合历史,可对照实现。
- 警告：① **detect-vs-track 冲突是这个路线的核心缺陷**（自述 Limitation①）——R4Det 的 SGCB 候选读出与 dense 头并存,天然就是 MOTRv2 式"外部检测先验"结构,应把这一点当作设计优势而非妥协;② MOTR 是 2D 行人跟踪,场景外观/运动统计与 KITTI 车辆差异大,数值不能直接对照,能迁移的是机制与消融设计;③ MOTR 训练梯度跨帧流动（无 detach）,与 StreamPETR/Sparse4D 的逐帧截断相反——哪一种对"候选级 belief"更稳,文献没有对照实验,属于本项目可自建的验证点。

**核验状态**：Table 1-6 全部本次抄自 HTML 原表;代码行号实测。与 B 报告一致：tracklet-aware label assignment、813★ 级活跃度（本轮 814★）。出入：B 报告称 MOTR repo license 未明——本次实测 LICENSE 文件为 MIT。

---

### MUTR3D（CVPR 2023 Workshop，arXiv 2022-05）— arXiv 2205.00613 (v1)
**一句话定位**：第一个多相机 3D 端到端 MOT：把 MOTR 的 track query 抬进 3D——query 持有 3D 参考点、以 DETR3D 式跨相机投影采样、速度监督驱动的参考点更新跨帧传播,另提出 ATVE/TVE 两个运动模型评估指标。

**研究问题**：camera 3D MOT 当时被 QD3DT（外观+LSTM 运动+深度排序）主导;跨相机边界目标丢失、遮挡重现、关联脆弱。MUTR3D 主张 3D track query 统一建模空间+外观,同一 query 跨帧跨相机的解码天然关联。

**方法（机制细节）**：
- 两类 query：newborn query（可学习、每帧补充）与 old query（上帧活查询）。标签分配：newborn 与新出现 GT 二分匹配;old query 首次匹配后**固定目标**,后续要么跟踪同一目标要么 ∅（式 1-2;损失 = focal cls + λ·L1 reg）。
- 3D 参考点 c_i 由 query embedding 经共享 MLP 解码（式 3）,跨 decoder 层与跨帧自回归更新;cross-attention 用 DETR3D 式投影采样（投影到全部 M 相机、4 层金字塔、sigmoid 权重求和,式 4）;query 更新 q_i ← q_i + MLP(f_c + PE(q_i)),c_i ← c_i + MLP(f_c)（式 5）。
- 3D box 10 维参数化:中心 = 参考点 + 残差（式 6）、尺寸、2D 速度、(sinθ,cosθ)。
- 运动模型：小 FFN 从 query 预测 ego 系速度、GT 监督;参考点跨帧更新 c_i ← R_{t+1}^{-1}(R_t(c_i + v·Δt) + T_t − T_{t+1})（式 7）——ego 补偿 + 一阶速度外推。
- 生命周期：推理期 newborn 分数 < τ_new=0.4 即删;old query 连续 T=5 帧分数 < τ_old=0.35 删;训练期匹配 ∅ 的按同规则删。
- 记忆库：每条活查询一个定长 FIFO 队列（沿 MOTR）,注意力模块聚合历史特征。
- **梯度行为（§4.6 明文）："no teacher-forcing is applied. During training, gradients computed in latter frames will still propagate to compute graphs in previous frames"**——与本轮其余 3D 论文全部相反,MUTR3D 训练跨帧梯度是流动的。

**实验设置**：nuScenes val/test tracking。ResNet-101-DCN + FPN（消融用 R50）;DETR3D 检测预训练、换头、3 帧 clip 训练 72 epoch。指标 AMOTA/AMOTP/Recall/MOTA/IDS + 自提 ATVE/TVE。

**主要结论（数字+表号）**：
- Table 1：val AMOTA 0.294/AMOTP 1.498/Recall 42.7%/IDS 3822,超 QD3DT 0.242/5646（+5.2）;test AMOTA 0.270/IDS 6018,超 QD3DT 0.217/6856（+5.3）。LiDAR 对照 CenterPoint 0.665——camera 系与 LiDAR 差距巨大。
- Table 2（KF 对照,同一 DETR3D 检测器）：DETR3D+KF 0.263/1.569/4698 IDS;**DETR3D+SimpleTrack 0.293/1.307/1695 IDS;MUTR3D 0.294/1.498/3822 IDS——AMOTA 只赢 0.001,AMOTP 与 IDS 反而大幅更差**。
- Table 3（运动模型评估）：TVE（最高 MOTA 召回点速度误差）MUTR3D 0.768 < DETR3D+SimpleTrack 0.836 < QD3DT 1.373;但 ATVE 1.548 劣于 SimpleTrack 1.344;LiDAR CenterPoint 0.572/0.298。
- Table 4（运动模型消融）：w/o Motion 0.215 AMOTA/4100 IDS → w/ Motion 0.234/3775——运动模型 +1.9 AMOTA。
- Table 5（训练帧数）：3 帧 0.234 → 4 帧 0.242 → 5 帧 0.251 AMOTA,训练 clip 越长越好（与跨帧梯度流动直接相关）。

**消融要点**：只有两个消融（运动模型开关、训练帧数）;T=5/τ 阈值、记忆库长度、速度监督形式均无消融。**没有证明端到端 query 传播相对"同检测器+强 KF 关联"的净优势**（Table 2 只赢 0.001 AMOTA）。

**假设与局限**：
- 自述无 limitation 节;结论只说"相信端到端可随数据量增长受益"——即承认当前收益有限。
- 隐含假设：DETR3D 检测预训练质量足够（换头重训）;相机参数已知（投影采样）;2D 速度足够（v_z=0 硬编码）;old query 身份一旦建立永不错换（无重关联机制,IDS 高的直接原因）。

**代码**：https://github.com/a1600012888/MUTR3D （207★,MIT,pushed 2022-11;a1600012888 为一作 CMU 学号,即官方仓库）。**B 报告写"无官方代码",与事实不符**。仓库代码本轮未逐行读（时间盒限制）,机制以论文为准。

**对 R4Det 的可用点与警告**：
- 可直接借用：① 式(7) 的参考点更新公式（ego 刚体 + 一阶速度）是 3D query 传播的最简对齐式,SGCB 候选若加时序,可先实现这一档再升级到 MLN;② ATVE/TVE 指标设计值得抄——把"运动模型质量"从 AMOTA 里拆出来单独评,与本项目"机制诊断量"方法论同构;③ Table 4 的运动模型开关消融（+1.9 AMOTA）是"对齐分支价值"的最小对照模板。
- 警告：① **Table 2 是整条路线最重要的反例**——同一检测器上,端到端 query 传播与精调的 SimpleTrack(KF+GIoU+两段关联)只打平 AMOTA、IDS 翻倍:query 传播的优势声明必须以"强确定性关联"为对照,而不是只打 QD3DT 这类老 baseline——这正是本项目"概率 belief 必须击败同预算确定性门控"要求的文献版;② IDS 3822/6018 暴露 old query 固定身份无重关联的缺陷——CBM 若带候选身份,必须有换/重配机制;③ 跨帧梯度流动的 72ep 训练成本与稳定性问题论文未讨论,复现风险高。

**核验状态**：Table 1-5 全部本次抄自 HTML 原表。与 B 报告出入：① B 报告"无官方代码"→ 实际存在官方 repo（a1600012888/MUTR3D,MIT）;② B 报告 venue 写 CVPRW22,常引口径为 CVPRW 2023（论文 HTML 未标 venue,两者均未独立核实,以 arXiv 2022-05 提交为准）;③ B 报告称 MUTR3D 仅"设计"级精读——本轮补齐了全部消融表数字。

---

### MOTRv2（CVPR 2023）— arXiv 2211.09791 (v2)
**一句话定位**：用预训练 YOLOX 的 proposal 作为 anchor 生成 proposal query、替换 MOTR 的 detect query,把检测先验外部化、让 MOTR 只学关联——DanceTrack HOTA 54.2→69.9（+15.7）,证明端到端 MOT 落后于 TBD 的根因是检测-关联冲突而非 query 传播本身。

**研究问题**：MOTR/TrackFormer 检测弱于 TBD（ByteTrack 等）。直接 IoU 匹配外部检测器输出会破坏端到端性质且收益小（论文试过）。解法 = 把外部检测结果变成 query 的 anchor 初始化。

**方法（机制细节）**：
- 查询锚定化：detect/track query 都改成 4D anchor 表述（DAB-DETR 式）;decoder 预测相对 anchor 的偏移 (Δx,Δy,Δw,Δh),box 预测 = anchor + offset。
- Proposal Query 生成：YOLOX（ByteTrack 权重,置信度 >0.05 全保留）输出 N_t 个 proposal;一个共享可学习 query q_s(1×D) 广播到 N_t×D,加上"proposal 置信度的 sine-cosine 编码"得到 proposal query;YOLOX box 即 anchor;另拼 10 个可学习 anchor 兜底召回 YOLOX 漏检。
- Proposal 传播：t>0 时 track query（上帧）+ proposal query（本帧）拼接进 decoder;anchor = 上帧预测 box + 本帧 YOLOX proposal;anchor 的 sine-cosine PE 作为位置嵌入。
- 训练改动：传播的 track query 按"置信度 >0.5"选择而非 GT 匹配——自然制造 FP/FN 轨迹样本,替代 MOTR 的人工 p_drop/p_insert（置 0）。
- Track Query Alignment（MOT17/MOT20 用）：MOTR 预测框与 YOLOX proposal 做 IoU>0.5 匈牙利匹配,三种独立对齐——① 替换当帧预测;② 替换下帧 track query anchor（最有效）;③ 删除未匹配预测（除 FP）。只动 box 不动 query embedding,保留端到端性质。
- Query denoising：DN-DETR 默认噪声 λ=0.4 **伤关联**（AssA 53.2→51.5）,改用 λ1=0.1/λ2=0.05 的小噪声（+2.1 DetA）。

**实验设置**：DanceTrack（5ep,clip 5,采样步长 1-10,lr 2e-4 ×0.1@4）、MOT17（50ep）、BDD100K（2.5ep,clip 4）;ResNet50,8 卡 batch 1;YOLOX 用 ByteTrack/DanceTrack 官方权重（BDD 上自训 16ep）;DanceTrack 联合 CrowdHuman 伪视频训练（41796+19370 样本）。

**主要结论（数字+表号）**：
- Table 1（DanceTrack test）：MOTRv2 69.9 HOTA/83.0 DetA/59.0 AssA/91.9 MOTA/71.7 IDF1;MOTRv2*（额外关联+val 集+4 模型集成）73.4。对比 MOTR 54.2/40.2 AssA、OC-SORT 55.1/38.3、ByteTrack 47.7/32.1——AssA 59.0 比第二名 +18.8。
- Table 2（BDD100K val 多类）：MOTRv2 43.6 mMOTA/56.5 mIDF1,超 Unicorn 41.2/54.0;MOTR*（无 YOLOX、有 box 传播）35.5/48.2——**YOLOX proposal 值 +8.1 mMOTA**。
- Table 3（MOT17 test）：62.0 HOTA/60.6 AssA/78.6 MOTA——比 MOTR（57.8/55.7）大幅提升,但仍低于 ByteTrack 63.1/80.3。
- Table 4（MOT20）：60.3 HOTA < ByteTrack 61.3;加 MOT17 联训缩至 61.0。
- Table 5（累计）：MOTR 51.7 val HOTA → +实现细节 54.8 → +box 传播 57.1 → +YOLOX&CrowdHuman 63.7 → +query denoise 64.5 →（test）69.9 → +额外关联等 73.4。

**消融要点**：
- Table 6（YOLOX × CrowdHuman）：无 CH 无 YOLOX 57.1/66.2 DetA/49.5 AssA;+YOLOX 60.7/74.8/49.6;+CH 56.7/73.7/**43.9（CH 伪视频伤关联 -5.6 AssA）**;+两者 63.7/76.6/53.2（YOLOX 使 CH 联训从伤害变增益,AssA +9.3）。
- Table 7（传播 anchor 形式）：传播完整 4D box 63.8 HOTA/53.1 AssA vs 只传中心点 61.2/49.2（**+2.6 HOTA/+3.9 AssA**）;sine-cosine PE vs 可学习 PE 无差（63.7 vs 63.8）。
- Table 8（proposal 置信度编码）：不用 63.0/51.5 AssA;线性投影 63.4/52.1;sine-cosine 63.7/53.2——置信度信息有用。
- Table 9（DN 噪声）：λ=0.4 伤关联;小噪声 +0.8 HOTA。
- Table 10（query alignment,MOT17 valhalf）：基线 75.9 MOTA/75.1 IDF1;anchor 对齐 84.3/79.0（**+8.4/+3.9**）;加删除 86.3/79.5;全开 86.8/79.7——anchor 对齐缓解传播累积误差。
- 没证明的：共享 query q_s vs 每 proposal 独立 embedding;YOLOX 置信度阈值 0.05 的敏感性。

**假设与局限**：
- 自述 Limitations：① 数据饥渴——小数据集（MOT17 215 秒）训练不足,明显欠拟合;② 交叉换位时出现重复 track query（一人两轨迹）;③ 效率:YOLOX 25 FPS + MOTR 9.5 FPS 合计仅 6.9 FPS（2080Ti）——串联外部检测器是速度瓶颈。
- 隐含假设：外部检测器与跟踪目标同分布（YOLOX 权重来自同数据域）;proposal 置信度可线性编码进 query;IoU 0.5 的 anchor 对齐在拥挤场景仍可靠。

**代码**：官方 https://github.com/megvii-research/MOTRv2 （488★,license NOASSERTION,pushed 2023-02）。本次实读：README（训练/数据组织/YOLOX 权重链接）。**B 报告把 MOTRv2 代码指向 megvii-research/MOTR,与官方仓库不符**。

**对 R4Det 的可用点与警告**：
- 可直接借用：① **"传播完整 anchor 而非中心点"（Table 7）** 对 SGCB/CBM 是零成本改动的强证据:候选状态至少携带 (x,y,z,w,l,h,yaw,v) 全维,不要只传中心/特征;② 外部检测先验做 query 初始化的完整配方（proposal query + 置信度编码 + 少量可学习兜底 anchor）——R4Det 的 dense 头天然可当 proposal 来源,这是"SGCB 候选初始化"的直接升级路线;③ anchor 对齐（Table 10）= 用当帧高置信检测修正传播候选的几何——与 CBM"当前观测修正 belief"语义一致,可作为确定性对照实现。
- 警告：① YOLOX 依赖改变了任务设定（不再纯端到端）,论文自己承认速度减半——若 R4Det 借此设计,external proposal 的开销要单独计;② 小数据集上欠拟合（MOT17 结论）——KITTI 训练量远小于 nuScenes,任何"传播+外部先验"方案在 KITTI 上的数据需求风险要预注册;③ DN 噪声 0.4 伤关联的证据（Table 9）说明**检测式辅助任务与跟踪式传播目标存在噪声尺度冲突**——CBM 若同时做检测精修与跨帧 belief,两边的 DN/噪声超参必须解耦。

**核验状态**：Table 1-10 全部本次抄自 HTML 原表。与 B 报告出入：B 报告代码指针为 megvii-research/MOTR,官方实为 megvii-research/MOTRv2（本轮已核实）;数字无出入。
