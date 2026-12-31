# 显式 3D box-query 多模态几何取证：文献、证据与方案（2026-10-18）

## 0. 任务边界与结论

本次任务是文献比较和结构设计，不是启动训练。未修改模型、未运行 GPU、未新增 AP。
本文是**设计与筛选判据草案**，不是参数、数据划分、运行命令均已冻结的可执行预登记。
候选数量、采样范围、损失权重、缓存与数据划分契约尚需实施前冻结；不得把本节标为“验证通过”。

**推荐主线：已有强检测器生成候选 → 显式 3D box query → 多高度原图 + 原始雷达局部重取证 → 对象级迭代几何更新。**
不优先整体换成 Sparse4D，不继续 dense OCGR v1，不同时改 prior/KL、时序关联与检测头。
这是信息读取路径的结构改变，不是同一 BEV 上再加一个 residual MLP。
推荐表示“最值得先证伪的候选”，不表示已证明能显著涨 AP。

## 1. 项目证据：哪些重复成立，哪些仍是单点诊断

| 已有证据 | 可以支持什么 | 不可以推出什么 |
|---|---|---|
| 三 seed baseline 的 Car BEV–3D 差约 15–16 AP，Truck 约 8–10 AP（训练记录 §110） | Car/Truck 的 3D 几何值得优先研究 | 所有差距都来自 z，或 query 能自动解决 |
| baseline seed0 ep14：Car 近失配 710，499/710 的 BEV 已过 0.5；这 499 中 z-oracle 修复 62.9%（§110.3） | 该 dump 的垂直位置是高价值目标 | 62.9% 的所有 Car 可修复，或能兑现为相同比例 AP；不是三 seed oracle |
| 同一 dump：Truck pure-3D 近失配 176，size+h oracle 修复 67.0%，该子集主尺寸误差中位数 2.02m | 需要对象边界/范围证据，不能仅针对 z | 所有 Truck 失败都可用尺寸修复；另有位置/召回失败 |
| Ped/Cyc BEV–3D 差较小，已有混淆/匹配问题；OCGR 与历史专属头出现类别补偿（§26–39、§113） | 第一阶段几何观测器先限 Car/Truck，隔离其它类 | Ped/Cyc 永远不需要几何，或仅靠分支隔离可保证 Car/Truck 不退化 |
| `R4Det.py:889–890` 将图像 lifting 特征按高度均值；现有 radar pillar 高度很粗 | 回原始模态重采样具有明确动机 | BEV 已完全不含高度信息——这需要 BEV-only 对照检验 |
| OCGR 的 detach 不冻结 coarse，只有合成结果回归损失（方向审计文档） | 需要真正隔离一级训练与二级能力 | 训练期干扰已被证明是 AP 下降的唯一原因 |
| GT 雷达支持统计中 Car pts0 = 694/4361 = 15.9%（`radar_support_strata_val_20261017.json`） | 不能把雷达支持当成 query 存在条件；需空点回退 | 原始点的 z 就是真实物体中心/上下边界 |

重要澄清：项目**已经有 Anchor3DHead**。Sparse4D 值得借鉴的是“每个实例携带显式框，并用框指导下一轮采样”，不是第一次给项目加 anchor。

## 2. 文献比较：借鉴机制，不搬排行榜数字

下列均为论文/官方实现等一手入口；2026 年条目仅标为预印本，不默认已经同行评审。
文献的 mAP 与本项目指标不可直接换算。nuScenes 官方检测 mAP 用地面中心距离匹配，而本项目 Overall 是 IoU 混合口径；见 [P11]。

| 论文 | 核心对象机制 | 本项目取舍 |
|---|---|---|
| [P1] Sparse4D / Sparse4D v2 | 显式 3D anchor + instance feature；框相关关键点投影取图像，逐层更新；v2 做递归时序融合 | **借空间 box-query 与迭代采样**；暂不搬时序记忆/运动补偿，也不重新学习整套全局候选 |
| [P2] TransFusion，CVPR 2022 | 由点云特征初始化对象 query，再软关联图像特征 | 借“有证据初始化 + 对象级软关联”；LiDAR 的密度/召回条件不能直接套稀疏 radar |
| [P3] CRAFT，AAAI 2023 | 图像 proposal 与 radar 在极坐标中关联，连续 cross-attention 交换空间/上下文 | 借不确定匹配和对象局部融合；不恢复项目旧 2D RPN/IGDR 就宣称实现新方法 |
| [P4] RCM-Fusion，ICRA 2024 | feature-level 雷达引导 BEV + instance-level Radar Grid Point Refinement | 是“融合后再按对象读雷达”的直接先例；我们仍需额外解决垂直/尺寸、无点与可用性问题 |
| [P5] SparseBEV，ICCV 2023 | query 自适应空间/时间/尺度采样与 mixing | 借局部采样；仓库有相关 radar-camera 变体，但不是已接入的成熟 TJ4D 配方 |
| [P6] RaCFormer，CVPR 2025 | 极坐标圆周 query 初始化、图像/BEV 跨视角取证、radar-aware depth 与时序 BEV | 借跨视角取证；其时序 BEV 不是对象级 RSSM，本轮不把候选、fusion、时序三个系统一起重写 |
| [P7] SpaRC，2024 预印本/2025 修订 | 稀疏视锥融合、距离自适应 radar 聚合、local self-attention；直接使用编码点特征 | 不能只有 radar-supported query，否则无点对象可能先天丢失；先复用现有候选最稳妥 |
| [P8] CVFusion，ICCV 2025 | 两阶段、proposal 驱动 cross-view 取证，在 VoD/TJ4DRadSet 评价 | **任务与数据最贴近的参照**；其 TJ4D test 表2 stage1-only→完整模型：mAP 36.00→40.00，但 Car 54.08→51.54。不能据此宣称各类无损 |
| [P9] Sparse4D-Radar，2026-07 预印本 | 将 radar-aware query/fusion 引入 Sparse4D 风格时序检测 | “Sparse4D + radar”本身不能再当未经比较的创新 |
| [P10] SGDet3D++，2026-09 预印本 | hypothesis-conditioned evidence grounding，面向 radar-camera 的几何取证 | 与本提案核心表述接近，必须做创新性查重；这里只作为相关工作，不声称论文机制已领先它 |

**选择不是“某个 Transformer 更强”，而是：保留已有可用候选，改为由实例几何主动取证。**
全面替换 Sparse4D 的工程/训练成本最高；free learned query 会额外引入候选学习与匹配难题；仅 radar refinement 可能取不到边界；仅 BEV refinement 则重复已有失败风险。

## 3. 方案：proposal 初始化的显式框查询观测器

```text
冻结的当前强 R4Det / RSSM / GP-MSF（不是 OCGR-trained coarse）
    ├─ 已有 Car / Truck 候选框 → box + instance feature query
    ├─ 当前帧图像 FPN（lifting / 高度均值之前）─────────┐
    ├─ 当前帧原始 4D radar 点（保留高度与有效点标记）──┼─ 对象局部取证
    └─ RSSM 增强 BEV 局部上下文───────────────────────┘
          → 小型迭代 decoder：取证 → 更新框 → 按新框重新取证
          → 中心高度 / log尺寸 + 候选级真实几何质量
          → 保留原候选作为可选输出，按部署可用质量选择

原检测器的 Ped / Cyc 最终输出逐项原样通过（不进入新 decoder）
```

### 3.1 Query 和候选：显式框不是固定 anchor 编码

- 每个 query = 解码框 `b=(x,y,z_center,w,l,h,yaw)` + 对象特征 + 类别/分数/证据可用性。
- 候选由原检测器产生，训练和推理用同一生成规则；不用 GT/GT-jitter 构造部署时不存在的候选。
- 起步先在原最终候选上做一对一几何更新，**原 score / 数量 / 顺序固定**，直接回答“几何取证本身能否改善 AP”。
- 核心正式候选再考虑 pre-NMS 候选；数量只由计算预算和预登记 proposal recall 规则定，不在 val AP 上扫 K/NMS。
- 不声称二级可找回一级完全没有覆盖的对象。候选不足时先解决候选/表示，不能继续堆 decoder。

### 3.2 图像路径：多高度取证，而不是把 BEV 再送一遍注意力

- 使用 lifting 前 FPN；按显式框生成多高度、侧面/边界和适当外扩的采样点，投影至当前帧图像。
- 固定几何点 + 少量可学习偏移；偏移范围与框尺寸相关，不在一开始允许无约束全图搜索。
- 高度采样覆盖框外一定范围，避免错 z 把全部采样锁在错误位置；尺寸更新后必须重新取样。
- token 保留相对 3D 坐标、图像尺度、可见性/越界 mask，不能在加入坐标前就把所有高度平均掉。
- 单目、截断和遮挡下图像不一定足以确定 z/尺寸；这是要测的可学习性，不是信息一定存在的承诺。

### 3.3 Radar 路径：保留 z，但不把散射点当物体边界

- 从原始点中做适度外扩的 XY/软关联，暂不按 coarse z/h 硬裁切，防止错框把真证据全部排除。
- 保留点相对 query 的 xyz、距离及已核验的点属性；配置字段未核验前不假定有 RCS/SNR，未校正 Doppler 不当真实物速。
- 显式输入支持点数/可用性，空点时走图像+上下文路径；不要用伪零点冒充真实雷达回波。
- 参考点/空 token 是缺测状态，不是“雷达认为物体不存在”。
- **必须检验 radar 是否有净增益**；如果 image-only 已达到相同 AP，不为凑多模态而保留无效分支。

### 3.4 迭代更新与目标：先抓主要误差，不让全部自由度乱动

- 初始实现少量 decoder 层，逐层 `sample(b_j) → update(b_j)`；不是固定采样一次再堆 MLP。
- 第一阶段固定 xy/yaw/class，更新 `z_center, log(w), log(l), log(h)`；Car 重点 z/h，Truck 重点尺寸/h。
  不声称这能解决 far/完全漏检/类别混淆；这些不在本阶段假设内。
- 必须统一中心高度和 bottom-z：当前 coder 最后 `z_bottom = z_center - h/2`。
  dh 会改变 bottom-z；训练、投影和评测转换必须 round-trip 对齐，防止“高度改善”来自坐标错位。
- proposal-level 分配与归一化，不直接沿用 anchor positive 的含义；前景回归与背景质量标签分开处理，避免多 proposal 对同一 GT 的重复输出被当成新增召回。
- 监督：逐层 decoded 几何目标/边界目标；质量头监督 **decoded box 对匹配 GT 的真实 3D IoU**（无效/背景设相应目标）。
  当前 head 的 `exp(-xy_dist/diag)` 是中心度，不是此目标。
- 是否加入可微 3D-overlap loss 取决于坐标与梯度实现验证；不能把不可微评测器直接叫可训练 IoU loss。
- 原框和 refined 框共享对象身份；不把两者都塞进候选导致重复框。最终质量选择只用部署可获得信息。
  质量选择的校准和门槛在 train 内部 calibration split 决定；**有 fallback 不等于理论无损**。

## 4. 训练隔离与避免“拆东墙补西墙”

### 4.1 真正冻结，而不是 detach 的语义替代

阶段一固定一级 detector 全部参数、BN/statistics、RSSM 状态初始化和 temporal 数据协议，并验证 eval-mode。
新模块关闭时必须精确重放该**同一已冻结** detector，而不是试图从 OCGR-trained 权重重建旧 baseline。
缓存数据时 detector 不可随迭代漂移；如解冻则缓存全部作废。

建议第一筛选参考固定 **arm A / BPTT1+GP-MSF seed0 ep16**，原因是有可用强权重、没有 OCGR 共适配；
需在执行预登记时写死配置/权重/数据/评测器 hash。已有细粒度 oracle 来源却是 clean baseline s0 ep14，
因此**必须先确认目标 checkpoint 是否仍有同类几何空间**，不能把单个 baseline dump 的比例搬给 arm A。
clean baseline s0 ep14 作为第二 checkpoint 的迁移检查，不在两个 checkpoint 中看结果择优报告。

### 4.2 其它类输出的硬性契约

- Ped/Cyc boxes/scores/labels 全部来自同一次 baseline 推理，逐项保持不变。
- 不再施加跨类 NMS、不重新跑全类 topK/global max_num；否则 Car/Truck 改分数也可能挤掉其它类。
- pre-NMS 扩展时，先锁定原非目标类最终结果，目标类沿用原输出预算/槽位规则；预算规则在 AP 评估前冻结。
- 通过逐样本输出 diff 和完整 AP 验证保护；不是只检查代码里有没有写 Ped/Cyc 分支。
- **Car 和 Truck 不受此无损契约保护**：必须分别测净提升，不能只看 Overall 把二者互相抵消。

### 4.3 联合训练不是默认下一步

若冻结模块已获得足够部署净收益，可以直接报告真实两阶段方法；没有规定必须端到端。
只有存在明确的上游适配瓶颈才考虑解冻；此时 coarse 独立监督和冻结 teacher 保留为显式对照，
不能再称原检测器被保护，也不能把新的冻结/联合阶段曲线混成原 24e 单配方。

## 5. 低成本、但面向明显 AP 增益的验证

### G0：候选可达空间与身份/坐标审计（先于学习）

1. 在固定参考 checkpoint 上保存原候选、score、校准、原始点/GT 标识；检查原始完整 AP 可精确复现。
2. Car/Truck 分别做属性受限 oracle 回放：z；z+h；z+h+w+l，保持 xy/yaw/score/候选约束，再走真实评测。
3. 同时记录候选 recall、重复候选和无法覆盖的 GT；GT 仅用于诊断，不进入部署路径。
4. 回放使用 GT，**不是可部署增益**；若实现用贪心匹配，它只是可达参考，不是数学严格 AP 上界。
   不能因启发式 oracle 不升就宣称此方向已被证明不可能。若保守/乐观回放都没有满足目标的空间，则本项目预算下暂停。
5. 比较 post-NMS 一对一与预定 pre-NMS 列表，只判断候选覆盖，不做一堆 val AP 超参搜索。

### G1：冻结特征的四臂可学习性实验

相同候选、目标、训练步数与尽量匹配参数量/计算预算：

| 臂 | 输入 | 主要问题 |
|---|---|---|
| A | BEV/query，容量匹配 | 是否只是旧头读出能力不足？ |
| B | A + 多高度图像局部 token | 重新读取图像是否解决垂直/边界？ |
| C | A + 原始 radar 局部 token | 原始高度证据能否泛化，是否仅有点子集有效？ |
| D | A + image + radar | 两种新证据是否互补，而非单纯容量？ |

先固定原分数/对象索引，直接评价属性更新造成的 AP；再单独打开质量选择，量化排序贡献。
这是完整实例观测器的拆解，不是用 0.1 AP 的小头“证明”大方向。

缓存仅来自训练集拟合；train 内部按 scene/sequence 划分 fit/calibration，避免相邻帧跨 split 泄漏。
val 仅按事前规定的 checkpoints/次数评估，不反复根据 val 选权重、阈值、结构。
缓存需能支持“更新框后重新采样”：保存 FPN/原始点/标定和固定 BEV，而非仅保存旧框一次 pooled feature。
保留少量预先固定 augmentation variants 或声明采用无增强冻结协议；不能把缓存协议冒充原端到端配方。
先量测 100 帧缓存体积、前向/训练吞吐与解码成本，再给时长，不承诺“几小时必出结论”。

### G2：预期效应与止损判据（草案，不是实测）

- **效应目标：固定参考 detector 的完整部署流程 Overall 净 +2.0 AP 以上**，而非 0.x。
- Ped/Cyc 逐样本输出不变；Car/Truck 两者都不降，至少一个有实质收益。
- Overall 是四项等权：非目标两类不变时，+2.0 要求 `ΔCar + ΔTruck ≥ 8.0 AP`。
  例如 +5/+3 仅是算术示例，不是预测。
- 报告官方评测 AP/PR 与属性误差、near-fail 修复、原正确框损失；代理 FN→TP/TP→FN 与官方按 score 匹配分开。
- 按无点/稀疏/密集、距离和遮挡分层；不能只在“容易几何子集”提升，却损失大批已有 TP。
- 先在一个固定 checkpoint 上过门，再到第二个既有 checkpoint 做迁移；仍不等于两次完整独立训练的统计显著性。
- 同帧配对比较降低对照差异，但新模块训练和 calibration 仍有随机性。scene-block bootstrap 可量化 val 样本不确定性，
  **不能替代 seed 方差**；不足时须在报告中保留不确定性。
- 如果 oracle 有空间但四臂均不泛化：暂停 query 路线，考虑保高度表示/监督质量，不继续加层数和调学习率。
- 如果几何改善但 AP 不升：定位 ranking/重复候选/NMS/原 TP 损失，不直接加新模块。
- 短训仅是预算筛选；失败不等于已证明长训永不改善。小幅提升也不满足本次“明显 AP 增益”的继续门槛。

正式训练仍记录原始全部逐轮/逐类曲线、默认 ep12–16 五轮等权均值及全轮峰值（值+epoch），best saved 单列。
如果阶段一是冻结 detector 上训练 reader，epoch 应标为 `R_ep`，另记来源 detector 的 `D_ep`；
不能拿 reader 的 ep12–16 和 detector 原训练 ep12–16 冒充同一训练年龄/同预算对照。
固定 source checkpoint 的 AP 是**静态成对参考**，不能重复填五次假装产生五个独立验证样本。

## 6. RSSM 创新边界与路线选择

本方案首先是**几何观测器/AP 主线**。复用 RSSM-BEV 不自动构成新的 RSSM 机制贡献；
只把 reader 叫“RSSM-aware”不满足项目论文目标，[P8–P10] 也意味着简单拼装缺乏新颖性保证。

合理的后续论文假设：由经过验证的 box-conditioned 观测器，为对象/几何状态提供可校准的观测和更新，
再比较 RSSM 预测、persistence 与 deterministic 同容量更新；在 prior 仍输 persistence 时不强迫依赖 prior。
真正对象级 RSSM 还需要对象身份、birth/death、时间/运动对应以及 prior/posterior 明确语义；本次不假定这些已存在，
不假定 TJ4D 有可靠 ego pose/timestamp，也不把跨帧 feature 采样直接命名为对象 RSSM。

因此当前决策是：**先验证一个有足够效应量的实例几何观测器，不将“完整 RSSM 新方法已完成”与之混为一谈。**
若用户要求一步到位的新 RSSM 论文方法，需要在实施前另做贡献边界审计，而不是盲目叠对象记忆。

## 7. 仓库落点与非目标

- `mmdet3d/models/detectors/R4Det.py:860–890,1116–1135`：当前帧 image FPN、原始 points 与增强后投影矩阵已有入口；
  现有返回值未完整暴露 reader 所需全部标定/点输入，需显式接口，不依赖易失 forward cache。
- `mmdet3d/models/detectors/R4Det.py:1827–1935`：训练/推理接点；双头保留非目标类的合并模式可参考，但不打开旧失败 Ped CenterHead。
- `mmdet3d/models/sparsebev/sparsebev_transformer_rc.py:395–457`：已有框/偏移驱动采样代码，包含时间/速度假设，不能无审计直接移植。
- `mmdet3d/core/bbox/coders/delta_xyzwhlr_bbox_coder.py:79–89`：中心/底面 z 转换契约。
- 不恢复旧 2D RPN/IGDR 充当新 3D query，不叠加 KL/prior 改动，不引入新 ego-motion/跨帧对象关联，不直接替换全检测器。
- TODO 方向 2 与 4 的交集被本设计收敛为一个候选；**尚未完成其中任何完整实现/正式训练**。

## 8. 一手文献入口

- [P1] Sparse4D, arXiv:2211.10581: https://arxiv.org/abs/2211.10581
  ; Sparse4D v2, arXiv:2305.14018: https://arxiv.org/abs/2305.14018
  ; official implementation: https://github.com/HorizonRobotics/Sparse4D
- [P2] TransFusion (CVPR 2022): https://openaccess.thecvf.com/content/CVPR2022/html/Bai_TransFusion_Robust_LiDAR-Camera_Fusion_for_3D_Object_Detection_With_Transformers_CVPR_2022_paper.html
- [P3] CRAFT (AAAI 2023): https://ojs.aaai.org/index.php/AAAI/article/download/25198/24970
- [P4] RCM-Fusion (ICRA 2024), arXiv:2307.10249: https://arxiv.org/abs/2307.10249
- [P5] SparseBEV (ICCV 2023), arXiv:2308.09244: https://arxiv.org/abs/2308.09244
- [P6] RaCFormer (CVPR 2025): https://openaccess.thecvf.com/content/CVPR2025/papers/Chu_RaCFormer_Towards_High-Quality_3D_Object_Detection_via_Query-based_Radar-Camera_Fusion_CVPR_2025_paper.pdf
- [P7] SpaRC (2024 preprint, revised 2025), arXiv:2411.19860: https://arxiv.org/abs/2411.19860
- [P8] CVFusion (ICCV 2025): https://openaccess.thecvf.com/content/ICCV2025/papers/Zhong_CVFusion_Cross-View_Fusion_of_4D_Radar_and_Camera_for_3D_ICCV_2025_paper.pdf
  ; searchable manuscript: https://arxiv.org/html/2507.04587v1
- [P9] Sparse4D-Radar (2026-07 preprint), arXiv:2607.04098: https://arxiv.org/abs/2607.04098
- [P10] SGDet3D++ (2026-09 preprint), arXiv:2609.27671: https://arxiv.org/abs/2609.27671
- [P11] nuScenes official detection evaluation: https://github.com/nutonomy/nuscenes-devkit/blob/master/python-sdk/nuscenes/eval/detection/README.md

## 9. 本次记录的三口径

**无新训练/val，均不适用，不能填预测 AP。**

仅重列静态参考的历史口径，来自训练记录 §110.0，不当作本方案结果：

| 历史参考 | 区间均值（ep12–16，n=5） | 全轮峰值（全部 val） | best saved（checkpoint 可用性） |
|---|---:|---|---|
| arm A，BPTT1+GP-MSF seed0 | 41.2327 | 42.1124 @ep16 | 42.1124 @ep16 |
| clean baseline seed0 | 39.2809 | 40.3853 @ep14 | 40.3853 @ep14 |

OCGR 截断窗口/完整曲线仍见训练记录 §113，不与以上完整窗口混排。
