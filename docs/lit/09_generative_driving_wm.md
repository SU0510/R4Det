# 09 · 生成式驾驶世界模型谱系论文卡（8 篇）

> 用途：界定"生成式 WM 与感知/检测 AP 的关系边界"——哪些论文有下游感知证据、哪些明确无、哪些是数据增强性质。
> 覆盖：GAIA-1、GAIA-2、Vista、DriveDreamer-2、Copilot4D、GenAD（视频预测版）、OccWorld、MagicDrive。
> 同族区分：WM **预训练**接入检测（ViDAR/UniPAD/DriveWorld/MIM4D/UnO，pretext 性质）在 `03_wm_pretraining.md`；本文件全部是**视频/占据/点云生成**谱系，其中仅 MagicDrive 与 DriveDreamer-2 报告了检测 AP 增益（且都是数据增强性质）。
> 核验声明：所有数字均由本轮（2026-11-10）从 arXiv 官方 HTML（除 Vista 用 PDF 文本）逐表抄录并注明表号；每张卡片末尾有"核验状态"。"无检测 AP"结论均经全文 grep 确认（实验节与附录无 mAP/NDS 下游训练实验）。

---

### GAIA-1（Wayve 技术报告，2023，无 venue）— arXiv 2309.17080（ID 已核实：API 返回标题一致）
**一句话定位**：6.5B 参数的 next-token 视频世界模型 + 2.6B 视频扩散解码器，4700 小时私有伦敦驾驶数据训练——把世界建模完全化为无监督序列建模，展示 scaling law，但**全文没有任何感知/检测 benchmark**。

**研究问题**：既有驾驶 WM（VAE/LSTM 系）靠标注、低维 latent、保真度不足；纯视频生成模型又缺"对未来事件的预期表征"。GAIA-1 = 生成视频模型的保真度 × WM 的未来表征。

**方法（机制细节）**：
- 三组件：① **图像 tokenizer**（0.3B，2D U-Net VQ-GAN）：288×512 → D=16 下采样 → 每帧 n=576 个离散 token，词表 K=8192，bit compression ≈470；**DINO 蒸馏**（量化特征对 DINO 特征做余弦相似损失 λ=0.1）把 token 语义化（Fig 3：DINO 蒸馏后同类物体 token embedding 聚簇）；损失 = L1(0.2)+L2(2.0)+感知(0.1)+GAN(1.0)+codebook(1.0)。② **世界模型**（6.5B 自回归 transformer，d=4096）：输入序列 = 每步 [text(32 token,T5-large 编码) + image(576 token) + action(2 标量：速度+曲率)]，T=26 步 @6.25Hz（4 秒视频），总长 15860 token；**下一 image token 预测**（causal mask，式内 log p(z_t,i|z_<t,z_t,<i)）；条件 dropout（20% 无条件/40% action/40% text）。③ **视频解码器**（2.6B，3D U-Net 扩散，v-parameterization）：条件于 image token 渲染 288×512 视频，T'=7 帧窗口，多任务训练（图像生成/视频生成/自回归/插值），时间上采样 6.25→12.5→25Hz，50 步 DDIM。
- 推理细节：top-k=50 采样（argmax 陷入循环、纯采样出 OOD tail，Fig 6 用 perplexity 分布论证）；classifier-free guidance 式(3) 作用于 token logits，带 token 级线性衰减 + 帧级 cosine 衰减调度；自回归时滑动窗口。
- 训练规模：4700h @25Hz 伦敦私有数据（~420M 图），按 (经纬度/天气/行为) 反频率平衡采样（指数 0.5）；tokenizer 200k 步/4 天/32×A100；WM 100k 步/15 天/64×A100 bs128；decoder 300k 步/15 天/32×A100 bs64；验证 400 小时 geofence 切分。

**实验设置**：无标准 benchmark——只有 scaling law 曲线（Fig 8：0.65M-650M 参数模型（10000×-10× 小）在 geofenced 验证集的 cross-entropy 拟合幂律 f(x)=c+(x/a)^b，预测最终模型损失）+ 定性能力展示（Fig 9-13：长视频想象、多未来分支、行为外推如越线驾驶、对向车避让）。

**主要结论（数字+表号）**：无任何数字表格；scaling law 是全文唯一"定量"结果（Fig 8a：最终 cross-entropy 可被 <20× 计算的小模型预测）。**全文（含附录）无检测 AP、无 mIoU、无任何感知任务评测**。

**消融要点**：无（技术报告形式）。

**假设与局限**：论文自述（§9）：自回归生成非实时（但可并行）；其余为定性宣称。隐含假设：① next-token 目标在 4700h 规模下自动涌现"世界规则理解"——没有下游任务证明该表征对感知有用；② action = (速度,曲率) 二维足够刻画自车行为。

**代码**：无官方公开仓库（私有模型；本轮 GitHub 检索无 Wayve 官方 release）。

**对 R4Det 的可用点与警告**：
- 可用（对 95 比较节）：GAIA-1 是"生成式 WM ≠ 感知收益"的**最极端案例**——最大规模的驾驶 WM 完全不报告任何感知评测，其价值主张全部在"数据引擎/仿真器"层面；论文写作引用它时应明确"该路线无感知 AP 证据"而非"生成 WM 提升感知"。
- 可用：其"WM=next-token 预测"的建模选择与 Dreamer 系 RSSM 的对比（Transformer 因果序列 vs 循环状态空间）是相关工作的现成素材。
- 警告：私有数据 + 私有评测（geofence cross-entropy）——所有能力宣称不可复现核验；引用其"涌现能力"需标注为作者自述。
- 警告：其 action 条件（速度+曲率）与 KITTI 口径检测无关——不可用于支撑"action 条件对检测有用"的论证。

**核验状态**：全文（837 行 HTML 文本）逐节阅读；"无感知评测"经 grep "mAP/mIoU/NDS/AP" 确认无下游实验；数字（6.5B/2.6B/0.3B、576 token、4700h 等）抄自 §2-4 正文。无表号可注（本文无结果表）。

---

### GAIA-2（Wayve 技术报告，2025，无 venue）— arXiv 2503.20523（ID 已核实：API 返回标题一致）
**一句话定位**：8.4B latent flow-matching 世界模型——连续 latent（32× 空间压缩）+ 5 相机环绕视角 + 结构化条件（3D 框/动作/元数据/CLIP），面向安全关键场景仿真；评测指标为 FID/FDD/FVMD/条件 IoU，**仍无任何感知/检测下游实验**。

**研究问题**：GAIA-1 离散 token 慢且单相机；驾驶仿真需要多相机一致性、agent 级可控（3D 框条件）、安全关键场景生成。

**方法（机制细节）**：
- **视频 tokenizer**（encoder 85M/decoder 200M，space-time 因子化 transformer）：32× 空间 + 8× 时间下采样、latent 64 通道（总压缩 ~384-400×；"(24,448,960)→(3,14,30)"）；encoder 输出高斯分布的 μ/σ；损失 = L1(0.2)+L2(2.0)+LPIPS(0.1)+DINOv2 蒸馏(0.1)+KL(1e-6)，decoder 后段 GAN 微调（20k 步）；推理滑动窗口解码保证时序一致。
- **世界模型**（8.4B，22 个 space-time 因子化 transformer 块，C=4096/32 heads）：**flow matching** 训练（速度目标 v=x-ε，L2 损失）；flow time τ 用**双峰 logit-normal**（主峰 μ=0.5,σ=1.4 @80% + 近纯噪声 μ=-3.0,σ=1.0 @20%）——兼顾低噪学习与空间结构；**action（速度+曲率，symlog 归一化）经 adaptive layer norm 注入**（作者明确：action 影响每个空间 token，用 adaLN 当显式信息通道优于 cross-attention）；其余条件（3D 框投影 13 维特征/相机内外参+畸变/时间戳/CLIP/场景 embedding）走 cross-attention；3D 框条件带特征维 p=0.3 dropout 与实例数采样 dropout。
- 任务分布：70% 从零生成 / 20% 上下文预测 / 10% 空间 inpainting；条件变量逐个 80% dropout + 全体 10%；相机视图 10% dropout。
- 训练：25M 段 2 秒视频（2019-2024，英美德，5-6 相机，20/25/30Hz 混合帧率）；tokenizer 300k 步 bs128 @128×H100；WM 460k 步 bs256 @256×H100；输入 48 帧、(T×N×H×W)=6×5×14×30=12600 token。

**实验设置**：无标准 benchmark；指标 = FID（InceptionV3）+ **FDD**（Fréchet DINO Distance，DINOv2 ViT-L/14，448×952 输入；作者称比 FID 噪声小、饱和晚）+ **FVMD**（关键点运动特征的 Fréchet 距离，比 FVD 更合人类偏好）+ 动态 agent 条件保真（OneFormer 分割 vs 3D 框投影的类别 IoU）；均在 n=1024 从零生成样本上评（Fig 13）。

**主要结论（数字+表号）**：无结果表格；Fig 13 显示验证 loss 与各指标随训练单调改善、"验证 loss 与人类偏好相关性最强"。能力展示全部定性（Fig 4-12）：跨国家/天气/车辆平台泛化、半噪重绘（partial noising）做场景编辑、安全关键场景（自车违规驶入对向/他车急刹变道）、inpainting 插入 agent。**全文无检测 AP、无感知 benchmark**。

**消融要点**：无独立消融表；§6.2 的指标体系本身（FDD/FVMD/条件 IoU）可视为对"如何评测生成 WM"的贡献。

**假设与局限**：论文自述（§8）：长时序/复杂场景仍有时序或语义不一致；非实时；更丰富的 agent 行为建模是未来工作。隐含假设：① 3D 框条件来自自研 3D 检测器——生成数据的标注质量继承检测器误差；② 25M×2s 规模 + 平衡采样足以覆盖安全关键分布（实际安全关键场景仍靠条件外推生成）。

**代码**：无官方公开仓库（私有；样例视频在 wayve.ai/thinking/gaia-2）。

**对 R4Det 的可用点与警告**：
- 可用：其评测指标体系（FDD/FVMD/条件 adherence IoU）是"生成质量→下游可用性"的代理指标候选；若 R4Det 写相关工作对比生成 WM，可用它说明该谱系的评测停留在分布距离层面、从不落到检测 AP。
- 可用：adaLN 注入 action 优于 cross-attention 的设计选择（§2.2.1），与 StreamPETR MLN（把运动条件注入 LN 仿射参数，B 报告 P4-3）跨谱系互证——"运动/动作条件走仿射通道"在生成与检测两个谱系都被验证。
- 警告：3D 框条件特征经投影得 13 维——这说明生成谱系消费检测器的输出作为条件，与"生成 WM 提升检测"方向相反；引用时勿混。
- 警告：私有模型不可复现，其"安全关键场景可生成"宣称无量化（只有定性图）。

**核验状态**：全文（562 行 HTML 文本）逐节阅读；"无感知评测"经 grep 确认；架构数字（8.4B/85M/200M、32×/8×、C=4096、25M 段、460k 步等）抄自 §2-4 正文。无结果表。

---

### Vista（NeurIPS 2024）— arXiv 2405.17398 v5（ID 已核实：API 返回标题一致；官方 HTML 缺失，数字抄自 PDF 文本）
**一句话定位**：基于 SVD 的高分辨率（576×1024@10Hz）可泛化驾驶世界模型——latent replacement 注入动态先验（位置/速度/加速度）+ 两个保真度损失（dynamics/structure）+ 多模态 action 条件（LoRA 高效学习），并首次用 WM 自身的预测不确定性构造免 GT 的动作 reward。**无检测 AP 实验**。

**研究问题**：既有驾驶 WM 三缺陷：泛化差（只在 nuScenes）、细节保真差（远处运动物体结构崩）、action 可控性弱。竞争：DriveDreamer/Drive-WM/GenAD(视频版)/WoVoGen/DriveGAN。

**方法（机制细节）**：
- **两阶段训练**。阶段一（高保真预测）：SVD 改造——首帧作条件图、关闭噪声增广；**latent replacement** 动态先验：最多 3 个条件帧（位置+速度+加速度由三帧差分完全确定），用干净 latent z 替换对应噪声 latent n（n̂=m·z+(1-m)·n），条件帧配独立复制的 timestep embedding，不参与损失（式 1）——比通道 concat 更能吸收可变数量的条件帧；rollout 时取上段最后 3 帧作下一条件。**dynamics enhancement loss**（式 2-3）：帧间差分失配 w_i 作权重（stop-gradient）惩罚后帧——自适应聚焦动态区域；**structure preservation loss**（式 4-5）：FFT 高通提取高频结构、预测与 GT 高频特征 L2——对抗高分辨率动态预测的结构崩塌。总损失式(6)，λ1=1.0、λ2=0.1。
- 阶段二（action 可控性）：四类动作统一接口——angle&speed（逐时间戳拼接）/trajectory（2D 位移序列）/command（4 类离散）/goal point（2D 坐标）；全部转数值序列后统一 Fourier embedding 拼接，经零初始化新投影进 UNet cross-attention；**冻结 UNet + LoRA(rank 16) 适配器**（低分辨率 320×576 训 120k 步保吞吐，再高分辨率 576×1024 微调 10k 步）；**动作独立性**：每个训练样本只激活一种动作格式、其余置零——省去组合训练成本；**协作训练**：OpenDV-YouTube（无动作标注，动作置零）:nuScenes（有标注）=1:1。
- **Reward function**（§3.3）：同一 (条件帧 c, 动作 a) 从随机噪声去噪 M=5 轮，reward R(c,a)=exp[avg(-条件方差)]（式 7-8）——OOD 动作 → 生成多样性大 → 方差大 → reward 低；10 步去噪×5 轮的算力 ≤ 完整生成（50 步），且 5 步已有满意分辨力（Fig 14）。
- 训练规模：OpenDV-YouTube 过滤后 ~1735h 无标注视频 + nuScenes；阶段一 576×1024 @128×A100 20k 步（bs 256，~8 天）；阶段二 ~10 天 @8×A100；10Hz、576×1024；25 帧 @10Hz 片段。

**实验设置**：nuScenes val（5369 有效样本）FID/FVD（256×448/224×224 口径）；人类评估 2AFC（60 场景 × OpenDV-val/nuScenes/Waymo/CODA，2640 份答复，33 人）；动作可控性用 IDM 反演轨迹差（Trajectory Difference，2 秒窗）；reward 验证在未见过的 Waymo（1500 例，GT 轨迹按先验分布抖动生成劣化轨迹）。

**主要结论（数字+表号）**：
- 保真度（Table 2，nuScenes val）：Vista **FID 6.9 / FVD 89.4**；对照 Drive-WM 15.8/122.7、GenAD(视频版) 15.4/184.0、WoVoGen 27.6/417.7、DriveDreamer 52.6/452.0、DriveGAN 73.4/502.3——比最优前作 FID -55%/FVD -27%。
- 动作可控（Table 3，Trajectory Difference，nuScenes）：GT 视频 0.379；action-free 3 帧 prior 1.820；**+angle&speed 3 prior 0.832**；+trajectory 0.835——精细动作条件把轨迹差降到接近 GT 上限的 2 倍；Waymo（零样本）同趋势（GT 0.893、action-free 2.052@3prior）。
- 动态先验（Table 3 列间）：1→2→3 prior 单调降（3.785→2.597→1.820）——位置/速度/加速度三阶先验缺一不可。
- Reward（Fig 10）：Waymo 上 reward 随 L2 误差增大单调下降；case study 显示 reward 能分辨 L2 无法判断的动作优劣。

**消融要点**：消融以定性图为主（Fig 11 动态先验阶数、Fig 12 两个损失的生成对比）+ Table 3 的先验阶数列；损失权重 λ 的扫描未报。没证明的：dynamics/structure loss 的量化消融（只有视觉对比）；reward 与真实驾驶指标的（闭环）相关性。

**假设与局限**：论文自述（§5 + 附录 A）：计算效率、质量维持、训练规模三项限制。隐含假设：① 生成多样性增大 ↔ 动作不可靠（reward 的理论前提，未给因果证明）；② 三帧差分 = 完整运动学（恒定加速度假设，急变工况失效）；③ 动作格式互斥（独立激活）在推理期用户组合使用时的效果未验证。

**代码**：github.com/OpenDriveLab/Vista（910★，Apache-2.0，pushed 2025-07-02，本轮 API 核查；源文件未深读）。

**对 R4Det 的可用点与警告**：
- 可用（对 95 比较节）：Vista 的 reward = **从世界模型自身的不确定性读出动作质量**——这是"生成式 WM 的预测不确定性作为可靠性信号"的文献正例；CBM 的概率 belief 若要与生成 WM 接口，conditional variance 是已被验证的读出形式（与 B 报告 4.3"文献的概率只出现在不确定性输出而非状态本身"互洽）。
- 可用：latent replacement（条件帧干净 latent 替换噪声 latent + 独立 timestep embedding）是"把观测作为先验注入扩散"的通用技巧；若 R4Det 未来做扩散式 radar 状态预测，这是比通道 concat 更被支持的注入方式。
- 警告：Vista 的全部下游是"动作评估/规划"轴，无任何检测实验——不可引用为"WM 表征提升感知"；其 Table 3 的 Trajectory Difference 是 IDM 反演的自洽指标，与 AP 不同轴。
- 警告：训练规模（1735h+128 GPU 级）与 KITTI 口径（~7481 训练帧）差 5 个数量级，其泛化结论不可移植。

**核验状态**：数字抄自 2405.17398 PDF 文本（Table 2/3、附录 C 训练细节）；官方 HTML 缺失（v5 也无）已如实标注；venue（NeurIPS 2024）按 arXiv comment。B 报告未覆盖本文。

---

### DriveDreamer-2（AAAI 2025）— arXiv 2403.06845 v2（ID 已核实：API 返回标题一致）
**一句话定位**：LLM（GPT-3.5 微调）把用户文本转成 agent 轨迹 → HDMap 生成器（SD2.1+ControlNet）补背景 → UniMVM（SVD 统一多视角 patch）生成多视角视频——**本谱系里少数报告了下游检测/跟踪 AP 增益的论文（StreamPETR +0.9~1.2 mAP，数据增强性质）**。

**研究问题**：既有生成 WM 依赖结构化条件（3D 框/高精地图/光流）或真实图像帧——交互性差、多样性受限；多视角一致性（view-wise attention 不足 / 依赖相邻视角生成慢）。竞争：DriveDreamer（前作）、Drive-WM、MagicDrive、Panacea。

**方法（机制细节）**：
- **定制交通仿真**：① LLM 轨迹生成——18 个函数库（agent 转向/匀速/加速/刹车、行人方向/速度、保存轨迹等），人工构造 Text-to-Python-Script 对微调 GPT-3.5；用户输入（如"雨天一辆车 cut in"）→ 脚本 → ego+agent 轨迹数组。② HDMap 生成器——条件图像生成：BEV 轨迹图 T_b（3 通道，不同 agent 类别不同颜色）→ BEV HDMap H_b（3 通道：车道边界/分隔线/人行横道）；SD2.1 底座 + ControlNet 参数可训，2D conv 编码条件注入；55k 步 bs24 512×512。
- **UniMVM（Unified Multi-View Video Model）**：把 6 视角按 {FL,F,FR,BR,B,BL} 拼成空间统一图 x'∈R^{T×3×H×KW}（KW 宽），用掩码 m 控制任务：mask 未来 T-1 帧=首帧预测；mask {FL,FR,BR,B,BL}=单视角 outpainting；mask 全部=纯文本生成（式 3）——单模型完成所有多视角任务，无 cross-view 额外参数；3D 框条件不再用位置/类别 embedding（前作 DriveDreamer 的做法），直接投影到像平面作控制条件；HDMap/3D 框/图像三个 encoder 编码后与噪声 latent concat（空间对齐条件注入）。
- 训练：nuScenes（700 视频 @12Hz，~1M 帧，12Hz 标注重算）；SVD 全参数微调 200k 步 bs1、N=8 帧、K=6 视角、256×448、AdamW 5e-5、A800(80G)。

**实验设置**：生成质量 nuScenes val FID/FVD（三条件设置）；下游用 StreamPETR（R50，256×448）做 3D 检测与跟踪——用 nuScenes 训练集全部结构化条件生成视频、与真实视频混合训练。

**主要结论（数字+表号）**：
- 生成质量（Table 1）：无图像条件 FID 25.0/FVD 105.1（DriveDreamer 26.8/353.2）；1 视角视频条件 18.4/74.9（Drive-WM 3 视角条件 15.8/122.7——单视角条件仍胜其 3 视角 FVD 39%）；首帧多视角 11.2/55.7（DriveDreamer 14.9/340.8、Panacea 16.9/139.0、DrivingDiffusion 15.8/332.0）。
- **3D 检测下游（Table 2，StreamPETR val）**：真实数据基线 31.7 mAP/67.9 mAOE/33.0 mAVE/43.5 NDS；**+生成数据（首帧条件）：32.6/61.7/29.7/45.2（mAP +0.9、NDS +1.7，相对 +2.8%/+3.9%）**；**+生成数据（无图像条件）：32.9/61.5/30.4/45.4（mAP +1.2、NDS +1.9，相对 +3.8%/+4.4%）**——无图像条件的多样性更高、下游增益反而更大。
- 跟踪下游（Table 3，StreamPETR）：基线 28.9 AMOTA/1.419 AMOTP/687 IDS → +生成（首帧）31.2/1.396/542（**AMOTA +2.3，相对 +8.0%**）→ +生成（无图）31.3/1.387/593（相对 +8.3%）。
- 消融（Table 4）：SD1.4（DriveDreamer）14.9/340.8 → SVD 底座 17.2/94.6（FVD -72%，FID 反升因 cross-view 模块干扰）→ UniMVM 11.2/55.7（相对 DriveDreamer FID -30%/FVD -84%）。
- 条件消融（Table 5）=Table 1 各行（图像条件越强 FID/FVD 越好但多样性越低，Fig 8 定性）。

**消融要点**：Table 4 把"底座升级（SVD）"与"架构改造（UniMVM）"分离归因；下游实验只有总量开关（有/无生成数据），**没有消融生成数据的用量比例、质量筛选、或与其它增广方式的对照**。

**假设与局限**：论文自述：生成视频时长/分辨率有限（256×448×8 帧）；依赖 12Hz 重算标注。隐含假设：① 生成条件（轨迹/HDMap）来自 GT 标注——真实部署时条件源是检测/建图输出，误差会传导；② 下游增益随生成数据量线性（只测了"1:1 等量增广"）；③ LLM 生成的轨迹分布与真实交通分布的偏差未量化。

**代码**：github.com/f1yfisher/DriveDreamer2（272★，AAAI 2025 标注，本轮 API 搜索核查；license 字段未取到、活跃度未查 pushed_at）。

**对 R4Det 的可用点与警告**：
- 可用（对 95 比较节，最重要）：Table 2 是"生成 WM → 检测 AP"最干净的证据之一（同底座、同日程、只加数据）：**绝对增益 +0.9~+1.2 mAP / +1.7~+1.9 NDS**——但相对数字（+3.8%/+4.4%）是宣传口径，引用时必须写绝对值；且增益是**数据增强性质**（推理期检测器结构无任何变化），与 B 报告"预训练=初始化收益、非推理期状态"同一性质归类。
- 可用：无图像条件的生成数据下游增益更大（+1.2 vs +0.9 mAP）——多样性比保真度对下游更有价值；这为"生成数据用于 radar-camera 检测的增广"提供了"宁可牺牲 FID 换多样性"的方向性证据。
- 可用：跟踪 AMOTA +8.0% > 检测 mAP +2.8%（相对值）——时序类下游对生成数据的敏感度更高，与我们"时序组件"研究兴趣一致。
- 警告：StreamPETR 是 camera-only；**radar-camera 双模态检测器的生成增广没有任何文献先例**（生成的 radar 点云不存在于任何本文谱系工作）——R4Det 若做此实验属于真空白（需在 95 中作为未验证问题列出）。
- 警告：其增益建立在 nuScenes 结构化标注完整的前提上；KITTI 3D 框标注有（但无 HDMap 完整标注），HDMap 生成器这条路在 KITTI 上缺条件源。

**核验状态**：全部数字本轮抄自 2403.06845 官方 HTML（Table 1-5）；B 报告未覆盖本文。"相对 +2.8%"等口径换算已复核（31.7×1.028≈32.6，一致）。

---

### Copilot4D（ICLR 2024）— arXiv 2311.01017 v4（ID 已核实：API 返回标题一致；**任务书 2311.01774 错误，为流体力学论文，已证伪**）
**一句话定位**：VQVAE tokenizer（BEV latent + 可微深度渲染解码）+ 吸收-均匀离散扩散（MaskGIT 改造）的自回归 lidar 点云预测世界模型——生成目标是**未来 LiDAR 观测本身**，Chamfer 距离比前 SOTA 降 65-75%（1s）。**无检测 AP 实验**。

**研究问题**：驾驶 WM 规模化的两个瓶颈：① 观测空间复杂无结构（点云选损失难）；② 生成模型需可并行解码（单帧数万 token）。解法：VQVAE token 化 + 离散扩散；把 MaskGIT 重述为离散扩散并做三处改进。竞争：SPFNet/S2Net/ST3DCNN/4D-Occ（点云预测线）。

**方法（机制细节）**：
- **Tokenizer**：encoder = PointNet（逐 voxel）→ pillar 聚合 → Swin 8× 下采样 → 向量量化（codebook）；**decoder 双分支**：① 隐式表征分支——3D 神经特征网格（NFG）+ 双线性插值 + MLP + sigmoid 出占据 α，沿 ray 可微渲染期望深度 D（式 4，w_i=α_i·Π(1-α_j)）——与 ViDAR Latent Rendering 同族的"ray 读出"接口；② 粗重建分支——逐 voxel 占据二值概率，推理时作 spatial skipping 加速采样；损失 = VQ 损失 + 深度 L1 + 集中正则 + BCE（式 5）。
- **离散扩散（MaskGIT→absorbing-uniform diffusion）**：三处改动（Alg 1/2）：① 训练时 mask 后再对剩余 token 注入 ≤η=20% 均匀噪声（使扩散后验 q(x_k|x_0) 良定义）；② 损失不只算 masked 位置；③ 采样时允许对已解码 token 迭代重降噪（单模型实现，不需要 Lezama 系的两模型）。mask 调度 γ(u)=cos(uπ/2)，每步并行解码 ~1600 token（128×128 token/帧、10 步）。
- **世界模型**：spatio-temporal transformer（Swin 空间注意力逐帧 + GPT2 时间注意力跨帧，U-Net 三级融合）；ego SE(3) 位姿经两层 Linear+LN 加到各层特征开头；**三重训练目标**：50% 条件过去预测未来 / 40% 联合去噪过去+未来（更难）/ 10% 单帧无条件（为 CFG 服务）；推理自回归逐帧 + classifier-free guidance（式 2 logits 外推，w=2.0，条件 = 过去观测+动作历史）。
- 训练超参：tokenizer lr 1e-3、cosine 0.4M iter、bs16；WM lr 1e-3、cosine 0.75M iter、bs8；label smoothing 0.1；全数据集统一超参。

**实验设置**：nuScenes（2Hz：1s=2 进 2 出、3s=6 进 6 出）/ KITTI Odometry / Argoverse2 Lidar（5 进 5 出）；未来 ego 位姿作为 action 条件（区别于感知预测）；指标 Chamfer/L1 Med/AbsRel（ROI 内 = x,y∈±70m、z∈±4.5m，作者指出前人 ROI 外 GT 未裁剪导致虚高）；每数据集训 1s 与 3s 两个模型。

**主要结论（数字+表号）**：
- 主表（Table 1）：nuScenes 1s Chamfer 0.36（4D-Occ 1.41，**-74%**）；nuScenes 3s 0.58（1.40，-59%）；KITTI 1s 0.18（0.51，-65%）；L1 Med/AbsRel 同步大幅领先（nuScenes 1s L1 Med 0.10 vs 0.26）。
- AV2（Table 2）：1s 0.26 vs 4D-Occ 1.42；3s 0.55 vs 1.99。
- **CFG 消融（Table 3，nuScenes 3s）**：无 CFG w=0 Chamfer 1.40 → w=2.0 **0.58（-60%）**——过去观测+动作历史作 CFG 条件对世界建模增益巨大。
- 离散扩散 vs MaskGIT（Table 4，同 10 步 + CFG）：0.82 → 0.58（**-29%**）——三处改动的净贡献。
- 零迁移（Table 5，AV2→KITTI）：比 4D-Occ 好 4× 以上（正文）。
- tokenizer 消融（Table 7）：无 spatial skipping 的 tokenizer 重建更差（正文定性 + 表）。

**消融要点**：CFG 与离散扩散改造各 -60%/-29% 是核心消融；没证明的：动作条件的必要性（所有实验都给了未来 ego 位姿——未做无 action 消融）；10 步以外的步数-质量曲线；世界模型骨干规模的 scaling（未做）。

**假设与局限**：论文自述：仅 lidar 观测（无图像/雷达）；预测-重建完全在 latent-token 空间，语义（类别）信息在 tokenizer 里被压缩掉。隐含假设：① 未来 ego 位姿可得（给定 GT 位姿——在线部署需预测位姿，误差未评估）；② 128×128 BEV token 网格分辨率足够（±70m ROI → ~1.1m/token）；③ ROI 内评测公平性修正有效。

**代码**：无官方公开仓库（本轮 GitHub 检索仅有 0★ 第三方复现 skr3178/copilot4D；NVlabs 未 release）。

**对 R4Det 的可用点与警告**：
- 可用（对 95 比较节）：Copilot4D 是"生成目标 = 未来传感器观测"的顶配实现（Chamfer -74%），但**预测得再准也没有报告任何检测收益**——它把"预测准"与"对感知有用"的断裂展示得最干净：预测目标（点云几何）与检测目标（目标级 AP）的粒度失配；与 ViDAR Table 1（预测准但 ray-casting 读出负迁移 -3.91 NDS）互为印证。
- 可用：其"40% 联合去噪过去+未来"的目标设计（比纯 next-frame 更难）对 R4Det 若做 radar 状态预训练有直接参考——预训练目标应包含联合重建而非只预测下一帧。
- 可用：CFG +60% 的消融说明"条件放大"对观测预测至关重要——若 CBM 的先验预测分支加 CFG 式条件放大（当前观测+历史），文献支持大幅增益，且这是推理期不改结构、只改采样策略的零成本实验。
- 警告：radar 点云比 lidar 稀两个数量级，VQVAE codebook 在 radar 上的量化粒度（是否有意义的高层概念）无先例；其 ROI 口径（±70m）与 KITTI 常用范围不同，数字不可横向比较。
- 警告：无 action 消融——"世界模型依赖 ego 位姿条件"的设定使它更像"新视角合成+运动预测"，与"预测自主演化"的 WM 定义有差距，引用时需注明。

**核验状态**：全部数字本轮抄自 2311.01017 官方 HTML（Table 1-5/7 与 Alg 1/2）；任务书 ID（2311.01774）证伪记录在标题行。B 报告未覆盖本文（其 03 文件的 ViDAR 与本文 ray 读出同族，已互证）。

---

### GenAD（CVPR 2024 Highlight，视频预测版）— arXiv 2403.09630（ID 已核实：API 返回标题 "GenAD: Generalized Predictive Model for Autonomous Driving"；**任务书如按 2402.11502（同名 E2E 规划论文）理解则指向另一篇，已甄别**）
**一句话定位**：OpenDV-2K（2000 小时全球驾驶视频，nuScenes 的 374×）上两阶段训练的 SDXL 视频预测模型（causal temporal attention + decoupled spatial attention 交错插入冻结 UNet）——零样本跨数据集泛化 + 冻结编码器接 MLP 即可规划（3400× 提速）。**无检测 AP 实验**。

**研究问题**：驾驶视频预测的两大障碍：因果推理（未来须只依赖过去）与剧烈视角漂移（驾驶视频每帧像素大位移）；以及"大规模无标注驾驶视频能否训出可泛化 WM"。注意：与本文同名的 2402.11502（Zheng et al.，VAE+GRU 轨迹生成 E2E）是另一篇。

**方法（机制细节）**：
- **OpenDV-2K 数据集**：OpenDV-YouTube（全球 40+ 国、244 城，质量筛选流程 Fig 3）+ 7 个公开许可数据集合并；文本两种：BLIP-2 静帧描述经 GPT 增强的"context" + 由轨迹分类的"command"。
- **两阶段训练**：① 图像域迁移——SDXL 底座，OpenDV-2K 图文对上 text-to-image 微调（UNet 全参、文本编码器与自编码器冻结，式 1），300k 步 bs256 @32×A100；② 视频预测预训练——**Temporal Reasoning Block**（1×causal temporal attention + 2×decoupled spatial attention（水平/垂直各一，线性复杂度））交错插入每个冻结 SDXL 块前（deep interaction），新块末层零初始化；冻结 θ 只训 φ（式 2），只对被腐蚀的未来帧算损失；112.5k 步 bs64 @64 GPU；4s@2Hz 片段、256×448；文本 dropout 0.1。
- 扩展：① action-conditioned 预测（GenAD-act）：nuScenes 微调，6 waypoint 轨迹 Fourier 编码+线性投影加进 cross-attention 条件；② 规划：冻结 GenAD UNet encoder 提两帧时空特征 → MLP 出 waypoints（可训参数仅 0.8M）。

**实验设置**：零样本生成评测（OpenDV-YouTube geofenced/Waymo/KITTI/Cityscapes）+ nuScenes val FID/FVD；消融在 OpenDV-2K 子集 75k 步；动作评测用 IDM（视频→轨迹反演）的 Action Prediction Error；规划按 UniAD 协议。

**主要结论（数字+表号）**：
- 生成质量（Table 2，nuScenes val）：GenAD（OpenDV-2K 训练）**FID 15.4 / FVD 184**（零样本预测口径）；GenAD-nus（仅 nuScenes）15.4/244；DrivingDiffusion 15.8/332（需 3D 布局输入）；DriveDreamer 52.6/452；DriveGAN 73.4/502。
- 设计消融（Table 3，75k 步）：Baseline（普通 temporal attention）18.32/244.44/CLIPSIM 0.8405 → +Deep Interaction（交错插入）17.96/**201.69**（FVD -17%）→ +Temporal Causality 16.54/207.45/0.8550 → +Decoupled Spatial Attn 17.67/**189.54**/0.8652——三个组件各自贡献，causality 主要提升 CLIPSIM（与条件帧一致性）。
- 动作可控（Table 4，IDM Action Prediction Error）：GT 0.90；GenAD（text 条件）2.54；**GenAD-act（text+traj）2.02（-20.4%）**。
- 规划（Table 5，nuScenes）：GenAD 编码器冻结 + MLP（0.8M）ADE 1.23/FDE 2.31 vs UniAD 1.03/1.65（58.8M 可训）、ST-P3 2.65/3.73；**训练 10 分钟 @1×V100，比 UniAD 快 3400×**。
- 泛化（Fig 5 + 正文）：GenAD-nus 在 Waymo 上退化为 nuScenes 视觉模式，GenAD（大数据）保持合理预测。

**消融要点**：Table 3 是核心；没证明的：数据规模的消融（OpenDV 子集 vs 全量的 scaling 曲线——只有 75k 步子集消融）；动作格式的细粒度扫描。

**假设与局限**：论文自述（§5）：模型容量带来训练效率与实时部署困难；文本条件的标注质量（BLIP-2 静帧 + GPT 增强）有限。隐含假设：① 2Hz@4s 的预测窗对驾驶规划够用；② 冻结 UNet 特征"恰好"含规划所需信息（Table 5 0.8M MLP 达 UniAD 84% 水平的结论建立在 UniAD 协议可比性上）；③ command 标注（轨迹分类）与文本描述对齐。

**代码**：github.com/OpenDriveLab/DriveAGI（809★，Apache-2.0，pushed 2026-02-27，本轮 API 核查——该仓库承载 OpenDV-2K 与 GenAD；源文件未深读）。注意与 wzzheng/GenAD（499★，2402.11502 的同名论文）区分。

**对 R4Det 的可用点与警告**：
- 可用（对 95 比较节）：Table 5 的"冻结生成模型 + 0.8M 读出头 ≈ 专用规划器"是"生成式表征可被轻量 readout 消费"的正例——与 ViDAR Latent Rendering（读出适配器决定预训练成败）同族：**读出接口轻量但必须匹配任务**；对 R4Det 的启示：任何"生成式预训练后接检测"的路线，readout 设计是成败关键而非底座规模。
- 可用：causal temporal attention 对 CLIPSIM（与条件帧一致性）的增益（0.8405→0.8550）与"预测必须因果"的约束设计——若做 radar 时序预测分支，因果 mask 是被验证的正则。
- 警告：GenAD 无任何检测/感知 benchmark——其"learn a world model"宣称的全部下游证据是规划（L2/ADE）；引用它论证"WM 有感知价值"属于误引。
- 警告：256×448 低分辨率生成——与 KITTI 检测常用分辨率不同；其 FID/FVD 口径与 Vista/DriveDreamer-2 的评测集口径（5369 样本子集）均有差异，跨论文数字只能定性比较。

**核验状态**：全部数字本轮抄自 2403.09630 官方 HTML（Table 1-5）；同名论文甄别（2402.11502）已在标题行注明；B 报告未覆盖本文。

---

### OccWorld（ECCV 2024）— arXiv 2311.16038（ID 已核实：API 返回标题一致）
**一句话定位**：3D 占据 token 化（VQ-VAE）+ GPT 式空间-时间生成 transformer 的占据世界模型——联合预测场景演化与 ego 位移，在 4D 占据预测与运动规划上评测；**无检测 AP 实验**，且它是"生成 WM 的下游 = 规划而非感知"的典型。

**研究问题**：感知-预测-规划流水线每级都要 GT 标注、只建模物体级运动。用 3D 占据作场景表示（表达力/弱监督可学/模态无关三原则），世界模型直接在占据 token 上演化。竞争：UniAD/VAD/OccNet（流水线系）。

**方法（机制细节）**：
- **场景 tokenizer**：3D 占据 y∈R^{H×W×D} → 每类一个可学习 embedding 沿高度 concat 成 BEV 表示 ŷ → 2D conv encoder 下采样 d=4 → 与 codebook（512 codes × 128 维）最近邻量化（式 4）→ 2D deconv decoder 重建占据（softmax 分类占用语义）；损失 = soft + λ1·lovasz-softmax（式 7）。
- **空间-时间生成 transformer**：token 加 ego token 后：空间聚合（self-attn）→ 2×2 窗口 stride2 下采样 ×K=3 尺度 → 每尺度 6 层"逐位置时间因果注意力"（式 6，masked TA）预测下一帧 token → U-Net 聚合多尺度预测保证空间一致；ego token 另有 2 层 spatial/temporal cross-attention → ego decoder 出位移，L2 监督（式 8）。
- 两阶段训练：① tokenizer 重建；② 世界模型（token 输入用 tokenizer 编码、masked temporal attention 阻断未来）+ ego decoder；AdamW 1e-3、wd 0.01、bs1×8×4090、cosine。
- 推理：2s 历史（4 帧）自回归滚动预测 3s。

**实验设置**：4D 占据预测用 Occ3D（GT 占据 / TPVFormer-dense / TPVFormer-semanticLiDAR / SelfOcc 自监督四种输入设置 O/D/T/S）；规划用 nuScenes（L2 + 碰撞率，VAD 计量口径 †）；18.0 FPS（GT 占据输入）/2.8 FPS（端到端）。

**主要结论（数字+表号）**：
- 4D 占据预测（Table 1，mIoU avg@1s/2s/3s）：OccWorld-O（GT 占据输入）**17.14**（0s 重建 66.38、1s 25.78、2s 15.14、3s 10.51）；Copy&Paste 基线 11.33；IoU 26.63 vs 20.52。端到端：OccWorld-D（TPVFormer 稠密 GT 训练）8.62、OccWorld-T（语义 LiDAR 监督）3.56、OccWorld-S（自监督）0.26 mIoU——监督越弱坍缩越狠。
- 规划（Table 2，nuScenes）：OccWorld-O† L2 avg 0.64 / 碰撞 0.24%，vs VAD-Base† 0.72/0.22、UniAD 1.03/0.31、OccNet 2.25/0.69；OccWorld-D† 0.77/0.32；**OccWorld-S†（几乎无监督）0.99/0.76 仍有非平凡结果**。论文自述碰撞率略差于 VAD（无 freespace/box 引导）。
- tokenizer 超参（Table 3）：(50²,128,512) 最优（重建 66.38/预测 17.14）；**token 网格加密到 100² 重建 78.12 但预测掉到 12.38、FPS 18→6.7**——token 越细对"演化预测"有害。
- transformer 消融（Table 4，avg 口径）：全量 17.14/26.63/L2 1.17/碰撞 0.60；**w/o spatial attn 10.07/1.42/1.21（FPS 反升 28.6）**；w/o temporal attn 8.98/2.06/2.56；**w/o ego temporal：规划 L2 5.89 / 碰撞 6.23%（爆炸）**——ego token 的跨帧注意力对规划是决定性的，对占据预测次之。

**消融要点**：Table 3 的"表示精细度 vs 预测能力"反相关（78.12 重建 → 12.38 预测）是"生成表示的粒度选择"少见的定量证据；Table 4 的 ego 通路消融揭示"场景演化与自车决策耦合"的具体权重。没证明的：K 尺度数的扫描；预测窗长（3s）以外的 horizon；占类别别 AP（只有 mIoU）。

**假设与局限**：论文自述：碰撞率不占优（缺 freespace/box 监督）；占据表示低级、无物体级语义。隐含假设：① VQ-VAE codebook 512 个 token 能承载场景演化语义（Table 3 显示更细反而差）；② ego token 与场景 token 的联合演化假设自车影响环境（Table 4 w/o ego 预测掉 2 mIoU）。

**代码**：github.com/wzzheng/OccWorld（595★，Apache-2.0，pushed 2024-04-12，本轮 API 核查；源文件未深读）。

**对 R4Det 的可用点与警告**：
- 可用（对 95 比较节）：OccWorld 是"生成 WM 的下游评测 = 占据 mIoU + 规划 L2/碰撞，零检测 AP"的确认案例；且 Table 1 显示其端到端（感知输入）设置下预测能力随监督强度坍缩（17.14→8.62→3.56→0.26）——**"WM 的预测能力高度依赖其输入端的感知质量"**，这把"生成 WM"与"感知检测器"焊在一起：感知弱则 WM 弱，与 R4Det 以检测为主指标的立场互洽。
- 可用：Table 3 的"token 加密反而不利预测"对 CBM 的候选/状态分辨率选择有直接启示——状态粒度不是越细越好，可预测性在粗粒度上更高。
- 可用：w/o ego temporal 的规划爆炸（碰撞 0.60→6.23%）说明"自车状态必须参与时序交互"——CBM 若维护场景级 belief，ego 条件通道不可省。
- 警告：占据预测与检测 AP 的粒度差（voxel vs box）：OccWorld-O 的 1s 预测 mIoU 25.78（从 66.38 重建起点骤降）说明占据外推本身困难，不能作为"场景可被高保真预测"的证据；引用其数字时必须注明输入是 GT 占据还是端到端。

**核验状态**：全部数字本轮抄自 2311.16038 官方 HTML（Table 1-4）；B 报告 SKIP 判断（"占据预测向、无检测 AP 增益主张"）与本次精读一致。

---

### MagicDrive（ICLR 2024）— arXiv 2310.02601 v7（ID 已核实：API 返回标题一致）
**一句话定位**：3D 几何条件（3D 框/道路地图/相机位姿）+ 文本的多视角街景扩散生成模型——**本谱系对"检测 AP 影响"证据最完整的论文**：合成数据训练 BEVFusion 检测器 C+L +2.46 mAP（1× schedule），且附录给出 epoch 扫描显示增益随训练时长衰减饱和（2× 时 +0.25）。

**研究问题**：街景生成的 3D 条件控制：BEV 条件丢高度（BEVGen）、3D→2D 投影丢深度/遮挡（BEVControl）；且要为"下游感知数据合成"服务（多相机一致性 + 3D 几何精度）。竞争：BEVGen/BEVControl。

**方法（机制细节）**：
- 底座：Stable Diffusion v1.5 latent diffusion，只训新增参数；采样 UniPC 20 步 CFG 2.0。
- **三级条件分开编码**：① scene 级——文本经 CLIP 编码；相机位姿 [K,R,T]^T（7×3）逐列拼接、每个 3 维向量过 Fourier embedding 再 MLP（E_cam），得到的位姿 embedding 前置到文本 embedding 序列（h^s=[h^c,h^t]，式 2-3）走 cross-attention；② foreground 级——3D 框变长序列，每个框编码成与文本同维的向量 h^b（类别用类名 pooled embedding、位置用框信息），**像文本 token 一样走 cross-attention**；③ background 级——BEV 道路地图（8 类二值）经 ControlNet 式可训练 UNet encoder 分支（additive 注入），encoder 内含 view transformation。
- **Cross-view attention**：每个视角的 transformer 块里加入与相邻视角的 cross-attention（默认 attending 2 个邻视图；附录 Table 5：1 视图 FID 13.06 更好但 mIoU 掉，5 视图全看 14.76 且 mIoU 更差——信息干扰）。
- 视频扩展：self-attention 换 ST-Attn + 逐 transformer 块加 temporal attention，7 帧片段训练（首尾帧有框条件）；用 ASAP 插值标注可扩 16 帧 @12Hz。
- 训练：AdamW 8e-5、bs24（6 视角×4=144 图）、3000 iter warmup、γ^s=0.2；分辨率两档：224×400（0.25× 下采样，对齐 BEVGen/CVT）与 272×736（0.5×，BEVFusion 用）。

**实验设置**：nuScenes 700/150；生成质量 FID；条件遵循度 = 用真实数据训练好的感知模型跑生成图像：BEV 分割用 CVT（road/vehicle mIoU）、3D 检测用 BEVFusion（mAP/NDS）——生成图上直接测"标注是否被忠实渲染"；数据增强实验 = 用训练集条件生成等量图像与真实数据混合训 BEVFusion（增广时**随机丢弃 50% 的框**）。

**主要结论（数字+表号）**：
- 生成质量与遵循度（Table 1）：FID 16.20（224×400）/16.59（272×736）vs BEVGen 25.54、BEVControl 24.85；条件遵循度：BEVFusion 口径下生成图检测 mAP 20.85/NDS 30.26（272×736）vs 同分辨率真实图 oracle 23.54/31.08——生成图保留 ~89% mAP 的标注信息；CVT 口径 road mIoU 61.05/vehicle 27.01。
- **检测增强（Table 2，BEVFusion val）**：C-only 32.88/37.81 → **+MagicDrive 35.40/39.76（mAP +2.52 / NDS +1.95）**；C+L 65.40/69.59 → **67.86/70.72（mAP +2.46 / NDS +1.13）**。
- 分割增强（Table 3，CVT）：vehicle 36.00→40.34（+4.34）、road 74.30→79.56（+5.26）；BEVGen 增广 vehicle +0.60、road **-2.40**。
- **Epoch 扫描（Table 6，附录 F）**：C-only：0.5× schedule +3.08 mAP/+3.93 NDS → 1× +2.52/+1.95 → **2× +0.25/+0.74**；C+L：1× +2.46/+1.13 → **2× +0.25/+0.03**——训练越充分，合成数据增益越趋近 0（论文归因：轻量 backbone + 充分训练后真实数据已拟合，合成数据的"额外变化"边际价值递减）。
- 逐类（Table 7）：cone +3.10/barrier +2.53/trailer +3.19/bicycle +3.00 最大，car 仅 +1.20（基线已饱和）——**低外观多样性类别与近距类别受益最大**。
- 跨视角注意力（附录 Table 5）：attending 2 邻视图在一致性（mIoU）与质量（FID）间最优。
- BEV 条件遵循度（Table 8）：272×736 不如 224×400（裁切破坏地图纵横比一致性）。

**消融要点**：Table 4（box 编码）：分离编码（框走 cross-attention + 地图走 ControlNet 分支）优于混合；Table 5（邻视图数）与 Table 6（epoch 扫描）是本谱系少见的"超参×训练时长"矩阵。没证明的：生成数据量比例扫描（固定 1:1）；与经典增广（copy-paste/颜色抖动）的对照；生成数据单独训练（作者明说"目前只能与真实数据混训，纯合成训练是未来工作"）。

**假设与局限**：论文自述（附录 G）：合成图只能作增广与真实混训；更多用法（与生成式预训练/对比学习结合）是未来方向。隐含假设：① 3D 框标注本身正确（生成把标注误差忠实渲染）；② 50% 框随机丢弃是最优增广策略（无扫描）；③ 生成分布与真实分布的重叠足以让检测器不学出伪影捷径（未做域差诊断）。

**代码**：github.com/cure-lab/MagicDrive（1168★，Apache-2.0，pushed 2025-04-21，本轮 API 核查；源文件未深读）。

**对 R4Det 的可用点与警告**：
- 可用（对 95 比较节，核心证据）：Table 2 + Table 6 合起来给出"生成 WM → 检测 AP"的**完整边界**：有正增益（+2.5 mAP 级）但（a）只在数据增强意义上、（b）随训练充分度衰减到零（2× schedule +0.25）、（c）在弱基线（0.5× schedule +3.08）上最大——与 B 报告 §1.1-4"潜预测只在 pretext 形式兑现 AP"完全互洽：生成 WM 的检测价值 = 数据/初始化通道，不是推理期状态通道。
- 可用：Table 7 的逐类分解（低多样性/近距类别受益大）提示若给 R4Det 做生成增广，预期收益集中在 hard 类别（骑行者/锥桶）与近距——可与弱观测分层评估联用。
- 可用：其"用感知模型在生成图上测标注遵循度"（Table 1 的 mAP 20.85 vs oracle 23.54）是生成数据质量的可复现代理指标——比 FID 更贴近下游，值得借用作数据筛选门控。
- 警告：MagicDrive 只生成图像（radar 无对应物）；radar-camera 增广需要 radar 通道的合成（未有任何谱系工作做过）——R4Det 若做，雷达通道只能用非生成手段（仿真/重采样），两通道的一致性未验证。
- 警告：其增广在 BEVFusion（Swin-T 轻量底座）上有效；强底座/长训练下增益归零（Table 6）——R4Det 现有基线已训练 24+ epochs，生成增广的期望收益要按 Table 6 的 2× 行（≈0）预估，除非配合早停或数据受限场景。

**核验状态**：全部数字本轮抄自 2310.02601 官方 HTML（Table 1-8 与附录 Table 5/6/7）；B 报告未覆盖本文。

---

## 谱系小结：生成式 WM 与检测 AP 的证据光谱
| 论文 | 生成目标 | 下游评测 | 检测 AP 证据 |
|---|---|---|---|
| GAIA-1 | 离散 token 视频（4700h 私有） | 无（scaling CE + 定性） | **无，且无任何感知评测** |
| GAIA-2 | 连续 latent 视频（5 相机） | FID/FDD/FVMD/条件 IoU | **无** |
| Vista | SVD 视频（576×1024@10Hz） | FID/FVD/人类评估/IDM 轨迹差/reward | **无**（reward 是规划轴） |
| DriveDreamer-2 | SVD 多视角视频（结构条件生成） | FID/FVD + **StreamPETR 检测/跟踪** | **有：+0.9~1.2 mAP/+1.7~1.9 NDS（数据增强性质）** |
| Copilot4D | 未来 lidar 点云（离散扩散） | Chamfer/L1/AbsRel | **无** |
| GenAD(2403.09630) | SDXL 视频（OpenDV-2K 2000h） | FID/FVD/IDM/规划 ADE | **无**（规划轴） |
| OccWorld | 3D 占据 token 序列 | 4D 占据 mIoU + 规划 L2/碰撞 | **无** |
| MagicDrive | 3D 条件多视角图像 | FID + 感知模型遵循度 + **BEVFusion 检测/分割** | **有：+2.46~2.52 mAP（1×），2× 衰减到 +0.25（数据增强性质）** |
