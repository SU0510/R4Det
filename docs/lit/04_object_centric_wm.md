# 04 · Object-Centric / Dreamer 谱系论文卡（7 篇，结论级短卡）

> 用途：为 R4Det 论文的 Related Work / Discussion 提供谱系定位。
> 本组卡片为结论级（每张 25-40 行），
> 数字均为本轮从 arXiv PDF 抄录或明确标注"未逐格核验"。
> 生成日期：2026-11-10。共同结论见 92_COMPARISON_radar_wm.md。

---

### DreamerV1（Dream to Control，ICLR 2020）— arXiv 1912.01603
**一句话定位**：潜空间想象训练 actor-critic 的开山之作（PlaNet RSSM + 分析梯度价值回传）
——Dreamer 谱系"V1 形态"出处，**也是 R4Det 栈在结构上最近的亲戚**（2026-12-10 定位讨论定案）。
**方法要点**（2026-12-10 ar5iv 实读口径）：
输入 64×64×3（每帧一个样本）；encoder = 4 层 conv（kernel 4、stride 2、**ReLU**，
通道 32→64→128→256 递增，valid padding → **嵌入 = 2×2×256 展平 1024 维**，
`assert hidden.shape == [1024]` 实读）；decoder = dense→1024 + 4 层反卷积回 64×64×3
（repo networks/conv.py 实读）；确定性状态 **h=200**（`hidden_size=model_size=200`，
configs.py 实读）、随机状态 **z=30**（`state_size=30` 实读）；free_nats=3.0、
divergence_scale=1.0（configs.py 实读）；
确定性转移以**动作为条件** q(s_t|s_{t-1}, a_{t-1})；潜分布 = **30 维对角高斯**；
KL 处理 β=1 + **free nits=3**（沿 PlaNet），**无 KL balancing**（balancing 是 V2 才引入）；
离散任务 β=0.1；世界模型训练 batch=50 序列 × 50 步 BPTT；imagination horizon H=15（离散 10）；
模型状态来自**采样**（非后验均值）。
**主要结论**：20 个视觉控制任务上，数据效率/计算时间/终性能超先前方法（摘要口径；
分值未逐格抄录，结论级）。
**与 R4Det 关系**（2026-12-10 定位讨论）：
① **结构最近的亲戚**：稠密空间状态（conv-RSSM）+ 对角高斯 z——R4Det 的逐 BEV cell
(h,z) 高斯 RSSM 是 V1 形态在驾驶感知域的直系变体。**引用架构出处按 V1/V3 分工**：
conv-RSSM+高斯空间状态引本文，free bits 引 PlaNet，KL balancing 引 V2/V3——
**勿把 V3 当总架构出处**（V3 的 z=32 categorical→1024 维无空间向量，与对象寻址
写入在定义上不兼容，审稿人读过 Dreamer 会抓）；
② 与 V1 的四个本质差异（论文 Discussion 素材）：动作条件 → 运动对齐 deformable align
（驾驶无动作标签，ego 运动显式处理）；50 步 BPTT+想象 → BPTT0 单步 filtering
（V1 每帧状态 230 维 vs 我们 ~5 万 cell × 512，显存算术）；采样 z → 恒 posterior mean
（随机性只剩防 prior 塌缩的正则作用）；重建像素 64×64×3 → 重建 BEV 特征 +
fw 对象寻址写入（谱系首个感知侧可训练监督）；
③ "Dreamer 谱系无感知下游"论据的最早证据点：V1 全部下游是 RL 控制指标，
无任何检测/分割实验。
**核验状态**：题目/摘要/方法主段（64×64×3、30 维高斯、β=1+free nits 3、无 KL balancing、
H=15、50×50 训练批、动作条件、采样状态）为本轮 ar5iv 实读；**encoder/decoder 规格
（k4 s2 ReLU、32→64→128→256、嵌入 1024=2×2×256）与状态宽度（h=200/z=30/free_nats=3.0）
为本轮官方 repo 实读**（dreamer/networks/conv.py + scripts/configs.py，assert 语句直证
嵌入 1024）。代码 github.com/google-research/dreamer（TF1 官方实现，本轮 API 核验
"官方"身份）。**论文正文无 V1 超参表**——进论文引用时标"官方实现口径"。

---

### DreamerV3（ICLR 2023 口径）— arXiv 2301.04104
**一句话定位**：固定超参跨 150+ 任务（Atari/ProcGen/DMLab/Crafter/Minecraft 等）
的 RSSM 世界模型 RL 基准——Dreamer 谱系的"架构常数"出处。
**方法要点**：
world model = RSSM（h_t 确定性 GRU + z_t 随机，encoder 出 posterior、predictor 出 prior，K
L 正则 + free bits）+ reward predictor + discount predictor + image reconstruction；
actor-critic 在想象轨迹上训练（§3，RSSM 公式在 L200 附近，本轮实读结构段）。关键工程常数：
free bits（KL 塌缩保护）
、两hot编码、symlog 预测、unimodal categoricals、重启 terminator 状态等。
**主要结论**：Atari 200M 帧人均分超 PPO/Rainbow/PPG；
ProcGen、DMLab、Crafter human-normalized 高于专家算法；
Minecraft 收集钻石首个固定超参基线（§4，基准数字以论文图 1 为主，本轮未逐格抄录分值）。
**与 R4Det 关系**：① 我们栈的 RSSM 公式（h/z/KL/free-bits）
全部继承自此——引用架构出处时用本文；
② 它的 z 是 32 个 categorical 的 1024 维离散潜码，**与观测不同形状、无空间结构**——DriveWor
ld 证伪的"1D/低维 latent 承载空间上下文"问题在此架构定义中已埋下；
③ 无任何感知/检测下游实验，"Dreamer 能做检测"无文献支持。
**核验状态**：架构与任务覆盖为本轮实读；基准分值未逐格抄录（结论级卡）。代码：
github.com/danijar/dreamerv3，3954★，MIT（本轮 API 核验）。

---

### Dreamer 4（2025，DeepMind）— arXiv 2509.24527
**一句话定位**：可扩展想象训练：
causal tokenizer + 交互式动力学模型的 block-causal transformer（shortcut forcing 去噪目标）
，首个纯离线数据在 Minecraft 拿钻石的 agent。
**方法要点**：
世界模型 = 因果 tokenizer（压缩视频帧为 token，block-causal transformer，下一 token 预测训
练）
+ 交互式动力学模型（输入 action+shortcut noise level+step size 的交织序列，**shortcut forc
ing** 目标去噪，保证"实时单步推理"与"任意长想象"兼得，Fig.2，本轮实读 §2-3）；
agent 在世界模型内 imagination training（actor-critic）
，少量 action 标注视频（100×少于 VPT 的数据）。
**主要结论**：Minecraft 离线拿钻石（首个纯离线）；单 GPU 实时推理；
语义交互预测大幅超先前世界模型（分值/胜率表本轮未逐格抄录，结论级）。
**与 R4Det 关系**：
① 证明"世界模型内训练 agent"的可扩展配方成熟——但全部是 RL/控制语境，无 3D 检测下游；
② 其 tokenizer+动力学分离设计与我们"特征金字塔 + RSSM 状态"的对应关系值得在 Discussion 提一
句（状态在 token 空间而非像素/BEV 空间）；
③ 若审稿人问"为什么不用 Dreamer 系做感知"，本文即"该谱系没有感知分支"的证据。
**核验状态**：设计要点与本轮实读一致；数值未逐格核验（结论级卡）。代码：
danijar 名下未见公开 repo（API 查 danijar/dreamer4 无返回），项目页 danijar.com/dreamer4。

---

### SAVi（ICLR 2022）+ SAVi++（NeurIPS 2023 口径）— arXiv 2111.12594 / 2206.07764
**一句话定位**：slot-attention 视频版谱系：
SAVi 用光流+首帧位置线索做弱监督物体分割跟踪（合成场景）；
SAVi++ 用深度信号（含 Waymo 稀疏 LiDAR）把 object-centric 学习推到真实视频。
**方法要点**：SAVi：Slot Attention 的时序扩展——slot 状态跨帧递归传播（GRU 式）
，初始 slot 由第一帧的"位置提示"（如质心/bbox）条件化，训练目标为重建+光流预测（无分割标签）
；SAVi++：slot 解码出深度图，与稀疏深度信号（LiDAR 或预测深度）
比对作监督，涌现出分割与跟踪；模型缩放后可在 Waymo Open（移动相机+动静混合场景）上工作。
**主要结论**：
SAVi 在 MOVi 合成数据上分割/跟踪大幅超全无监督法（FG-ARI 等指标，分值未逐格抄录）；
SAVi++ 首次在真实驾驶视频（Waymo）上无分割监督学出对象分割（结论级）。
**与 R4Det 关系**：
① object-centric 状态跨帧传播的谱系源头——但监督是重建/光流/深度，从未对接检测 AP；
② 其"首帧提示条件化"与我们 SGCB 候选初始化（当前观测初始化路径）在设计上同源，可引；
③ Waymo 实验证明 slot 系需要强几何监督（深度）
才能上真实数据——纯 RSSM 状态学不出 object 分解，这对我们"要不要显式候选/锚点"的讨论是直接论
据。
**核验状态**：结论级阅读（摘要+intro+方法段实读，指标分值未逐格抄录）。注意：
任务书原给 SAVi++ ID 2212.05049 有误——该 ID 实为一篇数学论文"An Overview of Complex Ellips
oids"（本轮 abs 页+PDF 首页双重证伪）；
SAVi++ 正确 ID 为 2206.07764（arXiv API 检索确认，B 报告 §0 未命中表同例处理）。
**代码**：slot-attention-video.github.io 项目页（SAVi/SAVi++ 同组）；仓库活跃度未核查。

---

### Soft Geometric Inductive Bias（NeurIPS 2026）— arXiv 2512.15493
**一句话定位**：把物体状态嵌入 Clifford 多向量（geometric algebra）
，给 object-centric 动力学一个"软"几何等变偏置——既不放弃表达力又不硬约束对称性。
**方法要点**：object-centric WM：slot 表征（物体实体）+ 动力学模型；
把每个 slot 的状态向量替换为 Clifford 多向量（几何积层实现旋转/反射等物理变换的天然参数化）
；与严格等变（E-Clifford）与非结构化 transformer 对照。评测：
2D 刚体、3D 带电粒子、WOMD（Waymo Open Motion Dataset）真实驾驶轨迹；
指标 rollout RMSE / ADE（Fig.1/Fig.3，本轮读图定性：
S-Clifford 在对称破缺区间的长程 rollout 优于两端基线）。
**主要结论**：
软几何偏置在长时程保真上超过非结构化与严格等变两种基线，尤其在对称性破缺的区间（摘要+Fig.1
 口径；分值未逐格抄录）。
**与 R4Det 关系**：
① "结构化状态通道承担几何变换、隐式通道承担其余"的思想与我们 SGCB/CBM 的"结构化 anchor + 隐
式特征"分解一致，且给出比硬等变更稳的形式——Discussion 可引；② 其评测全部是动力学轨迹（ADE）
，无检测 AP——object-centric 谱系到 2026 仍止步于轨迹/仿真；
③ 若我们把 CBM 候选状态做成多向量/几何参数化（box + 速度天然是几何量）
，本文是直接方法学出处。
**核验状态**：设计+指标定义+图定性结论为本轮实读；RMSE/ADE 数值未逐格抄录（图版数据）。
代码：
github.com/hlinander/soft-geometric-inductive-bias，0★，无 LICENSE，pushed 2026-08（本轮 A
PI 核验）。

---

### Better Slots, Better Worlds（RLC 2026 Workshop）— arXiv 2608.12078
**一句话定位**：受控研究"slot 质量决定 object-centric WM 的规划成功"：
FG-ARI/mBO 与规划成功率 Pearson r=0.96/0.94，且高质量 slot 使 proprioception/masking 等辅助
偏置变得不必要。
**方法要点**：2D PushT + 3D OGBench-Cube 的视觉 MPC；
对象 = SlotContrast 系 OCWM（slot encoder 预训练 + WM）
对照 scene-centric LeWM（全局 CLS latent）与 DINO-WM（冻结 DINOv2 patch 特征）；
沿"slot 质量"（不同 SlotContrast checkpoint）与"分布偏移"（物体外观/背景变化）两轴扫描。
**主要结论**：① 规划成功率与 FG-ARI（r=0.96）/mBO（r=0.94）
正相关但高段饱和（Fig.2，本轮实读正文数字）；
② slot 绑定良好后，proprioception 输入与 masking 偏置不再必要（去 props/mask 的消融行成立）
；
③ 分布偏移下 OCWM 比 LeWM 稳健，DINO-WM 相当——**预训练视觉表征本身是鲁棒性的重要来源**（§F
indings，本轮实读）。
**与 R4Det 关系**：① 给"表征质量→下游成功率"的因果链提供了测量模板：
我们的 CBM 候选质量（如纯度、绑定精度）与检测 AP 的相关性可以做同款相关分析（注意其警示：
高段饱和，相关≠无限增益）；② "预训练特征承担鲁棒性"的结论提醒：
CBM 的鲁棒性收益可能被 backbone 预训练质量混淆，对照实验需固定 encoder；
③ workshop 级证据，引用时注明证据强度。
**核验状态**：正文数字（r=0.96/0.94、随机策略基线 2%）本轮实读；
各环境成功率绝对值未逐格抄录。代码：未核查（B 报告：workshop 级）。

---

### The Planning Limits of Latent World Models（2026）— arXiv 2609.39235
**一句话定位**：系统测量 latent WM 的"可规划范围"（plannable range）：
5 步 rollout 只对 5-10 步外的目标给出可靠行动排序，而真实任务目标在 16-53 步之外；
**完美预测下该限制依然存在**（真模拟器上目标从 5 步移到 20 步：92%→41%）。
**方法要点**：Meta-World 操作任务 + BridgeData V2 真机；
测量"想象轨迹能否把专家动作排在随机动作之前"作为规划信号可靠性的判据；单变量扫描：
predictor 规模（×81）
、训练 rollout 长度、想象步数、冻结 encoder（V-JEPA 2/2.1、VideoMAEv2、视频-文本对比等 5 种
）。
**主要结论**（摘要+引言，本轮实读）：
① 可规划范围 ≈ 训练 rollout 长度附近的 1-2 倍，与 predictor 容量无关；
② 完美预测下范围限制仍在（92%→41%，Fig.1）——瓶颈是"想象轨迹覆盖不到目标"而非预测误差；
③ 补救：MPC 反馈 30%、想象到目标 47%、近处专家子目标 76%；
④ 在可规划范围内，用 WM 给 VLA 提议的 8 个动作做选择：65%→77%（16 任务）。
**与 R4Det 关系**：
① 这是对"潜预测作为决策信号"最冷静的测量——我们论文若主张"潜状态用于检测读出"而非"潜状态用于
预测决策"，本文是重要防御：**读出（perception）与规划（control）
对潜状态的要求不同**，检测读出是单步、短程、当下对齐的任务，恰在 WM 可靠区间内；
② 其"encoder 决定范围与闭环成功率"的结论与我们"预训练质量混淆"提醒一致；
③ 若审稿人质疑"潜状态预测离目标太远没用"，可用其 §1 的实验设计反向论证我们的读出任务在可靠
区。
**核验状态**：摘要数字（92%→41%、23%/30%/47%/76%、65%→77%、16-53 步）本轮实读；
正文各表的分环境数值未逐格抄录（结论级卡）。
