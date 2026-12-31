# R4Det/RSSM：从实验异常到可投稿机制的研究重置

日期：2026-11-04（Asia/Shanghai）。证据截止：2026-11-03 已完成实验。
状态：**证据审计已执行；后续实验为计划，不是结果，也未启动训练。**

## 1. 总判断

现在不是缺更多模块，而是缺一条成立的因果链：

> 真实感知困难；可定位的信息瓶颈；针对瓶颈的概率状态设计；不可由确定性对照复制的检测收益。

当前只证明了“历史有用”和“某些候选质量重排有效”；没有证明完整 RSSM 稳定优于
matched GRU，也没有证明随机状态、prior 或 action 是必要机制。不能以 RSSM 名称、
非零 KL、latent 可预测或单 seed 峰值代替这些证据。

目标仍是机制创新 + `pts_bbox/KITTI/Overall_3D_moderate` 大幅提升，两项同时满足。
无法保证顶会录用；本文定义的是达到可信投稿水平的研究门，而非包装已有负结果。

## 2. 本轮实际复核了什么

执行 `tools/audit_rssm_paper_evidence.py`，输出
`docs/evidence/rssm_paper_evidence_audit_20261104.json`。

- 从六个 run 的原始 `.log.json` 重新读取全部 24 个 validation epoch；每轮 81 项 AP
  有限且键集一致，原始 log SHA256 与归档一致。
- 复核各 run 三 rank receipt，要求 completed / exit0 / anomaly off。
- 保存六 run 全部逐 epoch、逐类别 AP；重算 ep12–16、ep12–18、ep18–24
  每一项的三 seed 配对均值、sample std、df=2 的 95% t 区间。
- 全轮峰值从所有有 validation 的 epoch 取；best saved 从审计时实际存在的
  checkpoint 中取，不把“历史上逢偶数保存”当作“现在仍存在”。
- 对 candidate geometry 明细重新调用当前 `build_gate`。本轮读取到的归档已由并行
  工作修正，与明细一致；没有覆盖它，也没有把旧 GRU 负增量继续当作新结论。
- 复核三 seed logger 中的 KL clamp 等动力学统计。它们是稀疏日志采样的逐 epoch
  均值，不是每个 batch 的全集，更不是前景对象专属统计。

### 2.1 主指标：不能宣称 RSSM 优势

| 模型 / seed | ep12–16 五轮均值 | 全轮峰值（值@epoch） | best saved（仅可用性） |
|---|---:|---:|---:|
| RSSM / 0 | 38.5453 | 42.1409@9 | 41.3900@18 |
| RSSM / 1 | 38.0713 | 40.0658@9 | 39.5026@8 |
| RSSM / 2 | 36.9616 | 39.3082@7 | 38.6254@8 |
| GRU / 0 | 36.6954 | 39.0101@9 | 38.3388@18 |
| GRU / 1 | 38.2682 | 40.9025@8 | 40.9025@8 |
| GRU / 2 | 39.0040 | 41.5683@7 | 40.3852@8 |

RSSM−GRU 主窗口：`+1.84994 / −0.19694 / −2.04234`，均值 `−0.12978`，
sample std `1.94701`，95% t CI `[−4.96642,+4.70686]`，1 正 2 负。
ep12–18 均值 `−0.19438`；ep18–24 均值 `−1.08920`。

正确结论：**UNRESOLVED，未证明稳定优势；也没有证明等效或正式 GRU 优势。**
六个独立峰值不能拿来做配对显著性检验；五个 epoch 也不是五个独立 seed。

### 2.2 失败链条，而非失败清单

> **2026-11-04 补充代码核验**：几何 probe P0 的实际输入只有 30 维 geometry
> descriptor，未包含原预注册/definition 所写的 pre-temporal local BEV。
> 因此下述 P1−P0 只能证明相对几何描述符有额外信号，不能证明超过当前帧 BEV
> 的条件信息；不改变 NO CARRIER 判定。详见
> `docs/rssm_bottlenecks_and_related_work_20261104.md` §2。

1. **历史有用，但非 RSSM 独有。** §195 的两模型 history battery 都退化；
   current-only 的巨大下降仍含输入分布变化，只能作依赖性诊断，不能替代重训对照。
2. **当前差距先出现在 raw geometry。** §195 的 raw→top-k→NMS 分解支持先查
   Car/Truck 候选几何；GT coverage、one-to-one TP 和官方 AP 必须分开报告。
3. **Q-only 确有选择收益，不修 raw geometry。** §179 三 producer 为
   `+0.5933/+0.4698/+0.9258`，均值 `+0.6630`；§197 的 GRU+Q 还击穿 2D
   保护门。它是工程正信号，不是随机状态创新，也不能说所有类别/指标均获益。
4. **state 有信号，不等于可用修正。** §200 P1−P0 mean IoU `+0.030013`，
   P1−shift `+0.043305`；但相对 identity 的 mean IoU 从 `0.519359` 降到
   `0.356345`，net crossings `−54,540`，Truck 增量 `−0.005812`。
   同一 GRU P0 上的 P2 增量为 `+0.014534`，不是旧摘要的负值。
   该池由 GT 条件化抽取；只能诊断信息，不能外推部署/AP 或证明所有非线性 consumer 无效。
5. **latent forecasting 通过，不等于世界建模成功。** §193 的 WM-2 P3
   object-delta 未超过当前 posterior / shuffle；P4 为 ACTION_NOT_NECESSARY；
   compact 分支无检测收益。不能继续把 latent PASS 写成目标运动或 Doppler 因果贡献。
6. **KL 有数值，不等于 prior 得到强监督。** 主窗口三 seed 的 logged clamp ratio
   为 `99.8389% / 99.8498% / 99.8324%`，effective KL 均约 `1.0006–1.0008`。
   源码使用逐元素 `clamp(min=free_nats)`，落在下界内的元素不从该项获得梯度。
   这提示概率建模职责不足；尚未定位前景/背景、prior/posterior 的真实梯度贡献，
   不能直接宣称 posterior collapse。此前 balanced-KL/PPR 路线也已失败，禁止再扫 free-bits。

**可复用的观察**：大量修改能改善局部误差，却损伤别的类别或候选阈值；概率分支
容易完成自己的训练目标，但没有承担不可替代的检测职责。
**尚待验证的解释**：概率状态的训练目标、可观测性和检测几何读出没有对齐。
后者是 hypothesis，不是已定位根因。

## 3. 不照搬“找个模块再调好”的科研流程

用户给出的流程正确，但本项目还需补四条：

- “做了很多消融”不自动等于根因定位。一次改变 prior、sampling、KL 三项只能回答
  组合机制，不是单变量；推理时更换未训练的特征分布不能回答重训反事实。
- 小目标 `<32×32` 是案例，不是本项目已确认问题。这里优先使用 3D range、
  radar support、遮挡/截断、候选 IoU 和类别交叉分层，先量化再命名痛点。
- 在同一个 validation 上做上百次自适应选择，有选择偏差。更多 seed 不能消除它；
  需要冻结设计后的一次独立确认集或第二数据集，不再反复用确认集选结构。
- 顶会贡献不等于“新模块名 + 更多消融”。必须有确定性强对照、可部署信息路径、
  机制收益和统一协议下的实质 AP 收益。

## 4. 近邻调研：哪些说法已经不能当创新

本轮重新请求作者提交的 arXiv metadata / abstract，六篇均成功返回。题名、版本、
发布日期、API 响应 SHA256 与定位保存在
`docs/evidence/rssm_paper_primary_literature_20261104.json`。
这是**原始摘要级核验，不是全文完成或穷尽式新颖性检索**；2026 预印本不自动等于已录用。

- **R4Det，2603.11566v2**：基座已有深度融合、pose-free 时序对齐、实例引导。
  新论文必须报告“对原始 R4Det 的增量”，不能重新认领基座贡献。
- **CRT-Fusion，2411.03013v3**：运动/占据驱动的 recurrent temporal fusion 已存在。
  “首次用时序/速度做 radar-camera detection”不成立。
- **RCBEVDet++，2409.04979v1**：BEV 与 sparse/query 跨模态融合已有先例。
  换成对象/候选读出，不自动新颖。
- **CVFusion，2507.04587v1**：高召回 proposals + 多视图实例 refinement 已存在。
  增加局部几何头，不足以单独立项。
- **Sparse4D-Radar，2607.04098v1**：速度一致性采样和自适应模态 gating 已有先例。
  “雷达可靠性门控”必须给出更具体且独有的机制。
- **SGDet3D++，2609.27671v1**：摘要已经明确提出 hypothesis-conditioned evidence
  grounding 和 Doppler-verified history。“按目标假设筛选证据/验证历史”不能再当空白。

因此候选差异必须落在：**显式概率 belief 在稀疏观测下是否提供确定性门控无法复制的、
可校准且可被检测读出的几何信息**。这仍不是已证明的新颖性；全文近邻、概率跟踪/
Kalman-inspired fusion、object-centric stochastic detection 还要补齐。

## 5. 收敛为一个主问题，两条有先后顺序的验证路径

### 主问题

> 观测稀疏或不一致时，历史几何证据何时帮助当前 3D 检测？概率 belief 能否在保留
> 正常观测表现的同时，比同结构确定性状态更准确、更可靠地处理这些情况？

**主路径 A：先审判现有 RSSM 的必要性。** 不新增方法。完成同结构 deterministic
latent 对照与概率职责审计，避免把 GRU 容量/读出差异误当 stochastic value。

**有条件路径 B：检测接地的对象几何 belief。** 仅当 A 或独立任务 probe 显示概率
信息有条件增益，才允许从大背景 BEV 自重建改到对象几何目标与直接检测 consumer。
该方向在 `docs/rssm_paper_directions_20261008.md` 已提出，**不是本轮新发现**；
本轮补的是证伪条件、近邻边界和逐段落地门。

不并行铺开三套结构。Q-only 保留作工程对照，不与概率机制混为第三个论文贡献。
如果路径 A 否定现有 RSSM，保留 GRU 强基线；要么用新证据支持一次对象化重立项，
要么如实说明项目两项目标尚未完成，不能靠改标题绕过 RSSM 机制目标。

## 6. 立即下一步：DL-0 同结构确定性对照的预注册草案

状态：**DRAFT / NOT LAUNCHED**。没有结果前不得填写 PASS。

### 问题与固定量

对照 corrected N3/no2d/noIGDR/BPTT0 的完整 RSSM，使用已有
`DeterministicMotionAlignedLatentFusion`，保持 encoder、h/z 尺寸、alignment、
transition、posterior mean、decoder/reconstruction、residual readout 不变。
该类一起移除 prior/std/sampling/KL；所以它首先是“概率包必要性”对照，
**不是 sampling 单变量**。禁止将其结果直接归因为 KL 或采样。

保持训练/评估 split、24e、预训练权重、数据增强、batch、优化器、head、后处理和
GT 辅助监督不变。解析后 config diff 只能包含预注册的 fusion 类型/概率参数移除和
不适用 KL hook 移除。baseline 使用已有原始日志，不因看到结果更换 checkpoint/window。

### 启动硬门

1. 冻结源码 snapshot、配置和初始 checkpoint SHA256；核对预训练数据来源。
2. 初始化后比较所有共享 tensor；类移除层可能改变二次初始化/RNG，不能只看同 seed。
   共享参数需 fingerprint 一致；新增/移除参数与 FLOPs/显存/时间如实列出。
3. 检查当前帧/历史重建损失 mask、无效占位帧与逐样本 reset 等价。
   现有 deterministic `forward` 没有 `sample_valid` 参数；这并不自动证明错误，
   但必须验证 detector 的 kwargs 路径和无效帧契约，不能直接换类就训练。
4. 训练数据顺序/增强 seed 固定；若需要单独隔离采样效应，再为 latent noise
   使用独立 RNG，不能把采样改变引发的数据随机序列变化当作机制差。
5. runtime anomaly off、JIT evaluator、2040 帧、81 key 和 receipt 门全部通过。
   不取消或抢占并行任务；只用空闲 GPU5/6/7。

### 运行与判定

- 先 seed0 做健康筛选，ep4/8 检查 loss、finite、mask 与梯度。早停只用于工程故障/
  预注册灾难退化，不能以早期偶然领先判胜；有效比较完成 24e。
- seed0 结果只决定是否值得追加，不证明 RSSM 必要性。任何最终机制结论至少
  seed0/1/2 完整配对。seed3407/42 等并行新 run 若没有同协议对照，只能扩展噪声估计。
- 主端点仍为 ep12–16 五轮等权均值；同时报告全部曲线、逐类、全轮峰值与 best saved。
- RSSM−deterministic 的主差值若 `≥+0.30 AP`、至少 2/3 seed 正且保护门通过，
  仅视为“概率包值得继续拆解”的门；若 95% 区间跨零，不称显著优势。
- 否定方向同样预先规定：deterministic−RSSM `≥+0.30 AP`、至少 2/3 正且保护门通过，
  停止当前 dense RSSM 概率包调参；其余为 UNRESOLVED，不写等效。
- 两个方向的保护门：逐类 Car/Truck strict、Ped/Cyc loose 以及 Overall BEV/2D
  三 seed 配对均值下降不超过 `0.50 AP`；任何 seed 的任一保护项下降超过 `2.0 AP`
  单列失稳警报，不把均值掩盖的损伤写成稳定收益。阈值均为本轮提出的研究门，不是已有结果。

通过后才做最小拆分：同模块/同损失仅 sample→mean；同采样仅 KL→0；必要时
fixed-noise 控制。第一步 deterministic 对照同时移除多项，不得宣称已完成上述拆分。

## 7. 条件立项：对象几何 belief 的证据契约

以下只是待检验设计，不授权跳过第 6 节，不重复已关闭的 ridge carrier。

### 7.1 先确认痛点是否真的需要概率

从 **train 内 scene-disjoint 的 development/confirmation 划分**开始，选定一种
主要困难：自然弱 radar support 下的 Car/Truck 3D geometry。分层边界只用 train
分布冻结；必须同时报告全类别与正常 support，不能从 validation 结果反选最佳距离/类别。

先用现有输出量化：每 GT 的 raw/pre-NMS/final coverage、one-to-one TP、z/height/
xy/yaw 残差分布与尾部、不同 support 下的 history conditional gain。
零 radar return 不等于目标不存在；稀疏度本身也不等于可校准的不确定性。

概率必要性候选证据：在当前观测、h 和同容量 deterministic 表征已给定后，概率
参数仍在 held-out 对象上降低 geometry NLL/误差，并且 interval calibration 有效。
必须控制常量方差、温度校准和 fixed-noise，不能以增大预测区间换 coverage。

若没有剩余条件增益，停止概率方法立项，不另加“uncertainty gate”继续试。

### 7.2 最小实现单位

若机制证据成立，只新增一个对象几何 state/update/consumer 单位：

- 状态目标为可评估的对象中心/尺度/运动残差，而非任意全图 latent 自一致性。
- 当前 radar-camera 证据更新 prior belief；过程不确定性与观测不确定性各有监督或
  校准检验。不能因为写了 Gaussian 参数就称 Bayesian update；相关误差不可假装独立。
- state 必须直接进入训练过的 bbox/direction readout；保留分类/质量路径作对照。
  不能把推理期切换到未训练输入的 collapse 当作 pollution 被否定。
- 基础检测路径保留；新 residual 初始等于 identity，同时证明新 state/target 有梯度。
- 部署 proposal、关联与输入均不使用 GT；GT 仅用于训练监督和离线诊断。
  无 track ID 的关联须审核误配率、ego 坐标和时间间隔，不把最近邻伪匹配当真值运动。

### 7.3 最小对照矩阵

同等检测器/预算下依次比较：原始 matched GRU；原始 RSSM；确定性对象模块；
概率对象模块；概率模块无目标监督；有目标监督但无直接 consumer；概率模块的
观测可信度打乱/常量方差控制。每一步只承担一个明确问题，不全部一次上线。

重点不是增加多少消融，而是同时排除：额外参数、额外 GT、当前观测复制、无用
预测分支、宽区间伪校准、训练/验证分布变化、候选排序替代几何收益。

### 7.4 升级正式训练的双门

- **机制门**：held-out 概率条件增益、校准和弱观测 net TP 改善同时成立；正常条件
  不因大量回退/拒绝预测而退化。阈值在该 probe 开跑前另行数字化冻结。
- **检测门**：同协议三 seed ep12–16 Overall `≥+1.0 AP` 仅是继续投入门；
  项目“大幅提升”的投稿目标暂定 `≥+2.0 AP`，同时胜过旧 RSSM 与 matched GRU，
  上述类别/BEV/2D 保护门通过，报告配对区间。它是项目目标，不是顶会统一标准或性能承诺。

机制通过但 AP 不过：定位 consumer/优化，不宣称已完成方法。AP 通过但概率对照
不通过：可保留工程收益，但不能宣称 RSSM 概率创新。

## 8. 论文证据结构与写作边界

计划三项贡献，全部使用条件语气直到对应实验成立：

1. **现象与诊断**：定量揭示 sparse radar-camera detection 中历史几何证据失配、
   以及平均表征收益与阈值/检测收益的断点。负结果是设计依据，不自动构成顶会贡献。
2. **一个核心方法**：检测接地的对象概率更新与直接 geometry readout；与已有
   evidence grounding、motion-gated temporal fusion 正面区分。
3. **机制与泛化**：证明概率而非容量/辅助监督带来弱观测收益，并在未反复调参的
   第二数据集与完整 clean AP 上复现。

必需主表：官方完整 R4Det、当前 corrected RSSM/GRU、同结构 deterministic、
最终方法；注明主线关闭 2D/IGDR，不能将不同基座/训练预算混成净增益。
同输入模态、backbone、预训练、历史长度、batch、epoch、评估/AP 定义和测试时开销
才比较绝对排名；异协议结果另表、标为不可直接比较。

必需图表：24e 完整曲线与 seed 点；raw→top-k→NMS→final 候选链；
弱观测/正常观测几何误差与净 TP；校准覆盖-宽度/NLL；性能-延时/显存；
至少一个失败场景与归因。合成 dropout 只作受控 stress，不能替代自然困难分层。

数据集优先 TJ4DRadSet + VoD，与基座范围一致；不为凑“三数据集”牺牲机制与公平性。
扩第三数据集仅在覆盖不同传感/场景且预算允许时进行。确认集必须整段 scene 隔离，
历史帧也不得跨分区；正式测试集只按规则提交，不用于结构选择。

## 9. 执行顺序和停止条件

1. **本轮完成**：六 run 原始证据复算、KL 日志复核、几何 gate 一致性检查、
   六篇近邻原始摘要核验、研究主线与 DL-0 草案落盘。未训练、未改变模型。
2. **下一工作单元**：补齐 DL-0 接线/初始化/无效帧契约，冻结配置后运行 matched
   deterministic 对照；同时补全文最近邻，不同时训练新结构。
3. **概率职责成立才继续**：训练集内的对象几何/弱观测条件增益调查；未通过就停止。
4. **机制 + seed0 AP 双过门**才扩 producer seeds、VoD 和正式方法消融。
5. **投稿前**：冻结方法，独立确认，审查所有结论与对应证据；对失稳和负类如实报告。

明确不做：重复 dense ridge carrier；重启 global latent prediction；扫 KL、noise、
latent 宽度；将 Doppler action 包装成因果驱动；把 Q-only 选择收益记成 geometry；
为跑出好窗口修改 ep12–16；在并行 run 尚未结算时抢 GPU 或自动改队列。
