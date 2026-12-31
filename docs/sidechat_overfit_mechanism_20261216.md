# 旁支会话记录：过拟合机制调查（2026-12-16）

**性质**：Side chat `439fe560-3bf9-4382-8703-e628b160eec2`（父会话 `8ecc0150-644f-4f1c-8717-0a881867f598` "AP突破与过拟合排查"）的历史归档。

**边界声明**：本会话全程**只读调查**，除本文件外未改动任何文件、未启动任何 GPU 任务、未做 git 写操作。父会话的进度/指令不在本会话生效。
**完整度说明**：压缩前的问答为**凝练重建**（问题逐字保留，回答取实质要点）；压缩后的问答为**原文**。

主判据口径见 `AGENTS.md`：Peak-3 Mean 唯一排名、Best Val 论文数、gate 一律 bs=1、探针只诊断不裁决。

---

## 一、结论速览（本会话确立的）

1. **EMA 臂机制成立但不是天花板工具**：它是方差压缩；Peak-3 是奖励方差的 max 统计量，结构上 EMA 帮不了。段内 Peak-3 仅 +0.016（平）。
2. **depthfreeze 臂判负方向明确**：depth_net 不是"记忆基质"，而是**图像→BEV 的稀疏类共适应桥**（冻结后稀疏类最先崩、负向随训练扩大）。
3. **冻结拓扑：预训练与正式训练一致，没有"解冻"过任何东西**。图像主干+neck 两边都冻；唯一 fresh-init = RSSM / future_write / sgcb（替换官方 ConvGRU temporal_fusion）。
4. **"RCFusion 是 fresh-init" 是错的**：`R4Det.py:596 self.cross_attention = FUSION_LAYERS.build(RCFusion)` ⇒ 配置键 `RCFusion` 落为属性 `cross_attention`，ckpt 里有 `cross_attention.att_img/att_radar/reduce_mixBEV.*` ⇒ **RCFusion 是 warm-start**。
5. **freeze-X 范式退役**：核心通路模块 destroy/revert 会崩到地板（floor effect），无法读数；记忆与能力同位。
6. **§325 激活分歧探针的结论被本会话削弱**：它能排除"Tier-1 有强均值位移签名"，但**不能定位载体**，也**不推翻 §315**。
7. **"定位载体"与"改善泛化"是两件事**：数据侧 + 外科正则系统级起效，不需要先找到单一载体；归因的正解是消融阶梯（训练），不是再加探针。

---

## 二、逐轮问答记录

### 1. EMA / depthfreeze 效果不显著，机制查得到吗？

**Q**：ema臂和depthfreeze臂都在跑，但是怎么感觉效果不是很显著，怎么回事，你能查到具体的机制情况吗

**A**：查到了，两者机制不同。

- **EMA = 方差压缩，不是抬上限**。逐 epoch 对照 trunk：ep11 45.8907（trunk 43.3635，**+2.53**）、ep12 45.9861（43.4594，**+2.53**）、ep13 45.6914（46.7306，**−1.04**）。trunk 下探时 EMA 抬地板，trunk 尖峰时 EMA 削天花板。std 1.90 → 0.15（≈12×）。
  **段内 Peak-3：EMA 45.857 vs trunk 45.8414 = +0.016，平**。根因是统计口径：`Peak-3 = 全部 val epoch 的 top-3 均值` 是 max 型统计量，**奖励方差**；EMA 恰恰削方差 ⇒ **结构上不可能改善 Peak-3**（抬地板、砍天花板）。BN-fix 有效（无 W2/W3 式崩盘）。
- **depthfreeze 负向且扩大**：ep1–5 = 24.4499 / 28.9278 / 36.9086 / 37.9497 / 38.6479；对照 fwv1 同期 Δ = **−0.79 / −1.42 / −3.44**。ep5 逐类 Δ：Car +0.51、Cyclist **−3.04**、Pedestrian **−5.32**、Truck **−8.38**。增量停滞（ep4→5 +0.70 vs fwv1 +2.73）。
  ⇒ depth_net 承载的是**稀疏类的图像→BEV 补全能力**，是共适应桥不是记忆基质；§317 V4 的"阳性"是**冻结假阳性**。

### 2. "头+pillar 背景记忆"这个病灶判定是怎么来的？先查冻结拓扑

**Q**：病灶是头+pillar 的背景记忆 + 小数据少样本类泛化，这是怎么得到的，你先去看看预训练训练了什么冻结了什么，正式训练又冻结了什么，训练了什么，解冻了什么，对比以后再看

**A**：

- **预训练 stage**（`TJ4D-R4Det_pretrain_2x4_12e.py`）：`assert use_box3d_supervision == False`、`freeze_images=False`（主干可训）、`freeze_depths=False`、`loss_depth_prob=1.0`、`loss_bev_seg=1.0`、`loss_range_seg=0.1`。
- **正式/detect stage**（`..._official_9418d1.py`）：`assert use_box3d_supervision == True`、`freeze_images=True`（注释：`for baseline(BEVFusion) True, ... dark img may need re-train`）、`freeze_depths=False`、`freeze_radars=False`、aux 降到 0.1、`use_radar_depth=True`、`RCFusion=dict(type='Cross_Modal_Fusion')`、`proposal_layer=dict(type='FRPN')`。
- **冻结实现**：`R4Det.py:657 if self.freeze_images: self.freeze_img_model()`；`:888-898` 把 img_backbone/img_neck 参数 `requires_grad=False`；`:900-916 freeze_pts_model` 覆盖 voxel/middle/backbone/neck/pts_bbox_head。
- **对比结论**：两阶段冻结拓扑**相同**，主线**没有任何"解冻"动作**；image backbone 全程冻结（BEVFusion 惯例）。
- **fresh-init 模块**：`pretrained_tj4d.pth` 键前缀里**没有** `future_write`、没有 `sgcb`、没有 `RCFusion.*`；`temporal_fusion` 子键是 offset_mask_generator/deform_conv/conv_z/conv_r/conv_h/output_layer ⇒ 官方是 **ConvGRU**。⇒ 从零初始化 = **RSSM + future_write + sgcb**（它们替换官方 ConvGRU 的时序位），其余全 warm-start。
- **诚实修正**：所以"病灶是头+pillar 背景记忆"不是探针定位的结果，而是 §315（融合 BEV 背景格的 swap/zero 干预）+ 先验推演；§317 的 head/pillar revert 崩到 ~7 AP，属地板效应，**不构成载体证据**（记录里 line 41999 已自我降级为假设）。

### 3. 是否该照官方做两段训练？两段的意义是什么？

**Q**：那是否是我们应该按照它这样两段训练，这两段的意义是什么呢

**A**：意义 = **小数据下"先稠密再稀疏"**。

- Stage 1：稠密几何自监督（每像素深度 / 每格 BEV 语义）——**监督稠密**，小数据也能学出好表征且不易过拟合；主干此时可训。
- Stage 2：稀疏 3D 框监督（每目标几个监督点，背景全是负样本）——此时**冻结表征**，aux 降权当正则。
- 道理：小数据 + 稀疏框损失训不出表征（只会背答案）；稠密几何损失能。
- **项目的真实缺口**：图像/几何侧通过冻结 ckpt 已经继承了 stage-1 成果，但**从未对自己的时序模块（RSSM）施加同构的 stage-1 逻辑**。这才是两段论对本项目的含义，不是"重跑一遍官方两段"。

### 4. 仍用 pretrained_tj4d.pth 但先训 RSSM：怎么监督？会不会过拟合？

**Q**：你的意思是还是直接用 pretrained_tj4d.pth，但是先训rssm，那应该怎么监督呢，会不会过拟合或者别的问题

**A**：

- **当前监督的结构性问题**：`R4Det.py:1525 rssm_recon_loss = F.mse_loss(rssm_recon, bev_feats_cache)` ⇒ 重建目标是**被学出来的 BEV 特征**，是 proxy 不是地面真值。解码器 `h+z→feat`，输出残差 `output = output_proj(z_t) + feat`（`rssm_fusion.py:257`）；KL = 后验 q(z|h,feat) vs 先验 p(z|h)（`:514`）。
  ⇒ **与 depthfreeze 同陷阱**：在一个会漂移、且已被训练集调教过的特征上自我对齐。§319 已实证这个后果——**内容是真的（residual 大）但不转 AP**。
- **建议的落地目标**（若要两段式 RSSM）：
  1. **接地稠密目标** = 预测下一帧**原始雷达点云/占据**（新增小头，非自监督于 BEV 特征）；
  2. **fw existence** 作为检测对齐项（`me_rssm/future_write.py`：E1 短边 t−1→t w=2.0，E2 长边 t−2→t w=1.0，h=2，2 帧匹配，逐类负样本平衡是**逐元素 `class_element_weights`**）；
  3. recon/KL **降为正则**，检测器冻结。
- **过拟合**：结构上比检测更不易（逐格稠密目标、检测器冻结、KL `free_nats` 瓶颈、标签来自输入）。残留风险 = **时序记忆训练序列动态**（§321 val clip41 ↔ train block42 场景重放会放大）。
- **更大风险（诚实排序）**：proxy gap（已见）、Stage-B 表征 staleness、**不解决头背景记忆**、RSSM 可能根本不转 AP。

### 5. 说人话

**Q**：说人话，我没懂逻辑

**A**（此后改用通俗表述）：官方先把"眼睛"练好再冻住，然后专心上考场。我们的问题是：新来的"记忆模块"（RSSM）没有单独练过，一上来就跟着大家一起考试，而且它的练习答案是从别人的答案卷上抄的（不是原始题目）。它自我感觉良好（特征变化很大），但考试分数不涨。

### 6. A1+A4 能证明是检测头的问题吗？A4 做了什么？

**Q**：A1+A4的结果能说明是检测头的问题吗，A4做了什么

**A**：

- **不能单独定"头"**。`docs/aug_prereg_20261212.md` **R2** 把 A1（头侧）与 A4（数据侧）**合并成一个臂**（"核心抗过拟合包"）。⇒ 结果**为正混杂**（说不清功劳归谁）；为负则两者一起否。要干净归因需 **A1-only 臂**或 R2 预登记的**消融阶梯（BG-Drop → GT-DB → CBGS → 丢点）**。
- **A1 BG-Drop** = 训练时以 p=0.5 把喂给检测头**主通道**的 BEV 特征中 GT 框（膨胀 1.0 m）以外的格子置零；只扰动主通道，SGCB 旁路不碰；推理/验证不扰动。打的是 §315 测出的背景记忆。
- **A4 = 标准数据增广包**：`ObjectSample`（GT 库粘贴）+ `ObjectNoise`（±0.25 m / ±9°）+ `RandomDropPoints(0.2)` + `RandomJitterPoints(0.05 / ±0.15)` + **CBGS 等长重采样**（每 epoch 仍 5706 iter，lr 日程不变）。
- **当前基座与门（R4）**：dkpdet 基座，GPU7；中段止损 ep8–10 均值 vs **43.2961**（≤41.30 停机）；终判 Peak-3 vs **45.0699 ±2.0**，bs=1；R4 桥接已确认新树口径系统性偏高约 **+0.2** ⇒ 终判改**同口径配对**。
- **预注册的已知隐患**：A4 的 GT 库 **Ped 58.6% / Cyc 40.3% / Car 27.5% / Truck 14.0% 是零点目标**；且粘贴目标**只在雷达点云出现、图像里没有对应物体**（跨模态矛盾，已记录不另设门，由读数裁决）。

### 7. 探针能决定吗？→ A1+A4 训完用探针看 A1 是否生效？

**Q**：探针也没法决定吗 …… 我的意思是A1+A4训完以后能不能用探针看看A1是否起作用了

**A**：**能诊断、不能裁决**（AGENTS.md 第4条）。
训后可复用 §315 的 swap/zero 背景探针跑 A1+A4 ckpt vs trunk。**预期签名**：§315 那个 **+2.74 oracle 收益缩向 0**（因为训练期已经反复删过背景捷径，头不再依赖它）+ train AP 下降。
**但它只证机制到位；A1 到底有没有涨 val AP，仍以 bs=1 训练曲线的 Peak-3 为准。**

### 8. 满 bptt 臂能和 fw 共存吗？（用户假设：fw 长边/短边破坏按时间 rollout）

**Q**：想到一个问题，满bptt臂能和fw一起吗，会不会互相有影响，因为理论上是按时间rollout，但是fw的长边和短边破坏了这种关系

**A**：**你的直觉是对的，代码和实验都证实。**

- **代码硬互斥**：`R4Det.py:2181-2185` 断言 *"future_write requires rssm_bptt_steps=0 unless the fusion declares accepts_future_write_bptt"*（且 fw 不支持 CBM 头）。
- **为什么冲突**：fw 的 **E2 长边（t−2→t）是一条跳过中间步的梯度捷径边**，与 bptt 顺序链不一致；且 E2 的**逐元素 `class_element_weights` 必须在 `_FutureStateCheckpoint.backward` 里逐位重算**（`rssm_fusion.py:123`），重算口径稍有出入就出错——这正是 §319 M2 台账事件的根因（后证实为**冻结 h2 期重算公式缺 `class_element_weights` 的工具版本差，非臂异常**；梯度等值在 fp32 容差内，max 7.1e−4 / median ~6e−5，读数可用）。
- **已经做过了**：**`fwbptt2` 就是 fw+bptt2**（为此专门写"活图写分支"+ folded-frame no_grad）。且 seq_len=3 时 **bptt2 已经就是"可见历史上的满梯度"**——"满 bptt"在本模型里没有更多可挖的梯度深度。
- **裁决**：§316.4 = **梯度真的流了，AP 依然平** ⇒ 死轴。

### 9. 那应该怎么办，正常满 bptt 不管 fw 了吗？

**Q**：那应该怎么办，就正常满bptt然后不管fw了吗

**A**：**不建议为此砍 fw。**
`future_write_v1_18e_20261129` 已验证正向（ep8–10 均值 **44.8190**、Peak-3 **46.6240**@ep15/14/16、Best **46.9088**@ep15）；无 fw 的 dkpdet = **45.07**。
⇒ 砍 fw 换"干净满 bptt"= 用一个**已定平的轴**去换 **−0.87 量级的已知损失**。这条不划算。

### 10. 关键在泛化，但无法确定哪些模块/机制导致（训练阶段？增广不足？都有可能）

**Q**：但是现在实际的关键是泛化，而且我们无法确定是哪些模块和机制导致了泛化问题，也有可能是之前说的训练阶段问题，rssm训练比其他滞后了很多，也有可能是增广手段不足，都有可能

**A**：**排序现有假设（按与证据的契合度）**

1. **A4 数据侧 / 少样本类泛化**——**最契合**。§316.4 三轴（监督形状 / 梯度深度 / recipe）全平 = **判别性证据指向数据侧墙**，不是某个模块坏了；§313.3 少样本类按场景整体失效；§315 背景净负；现行 recipe 此前无目标级增广。
2. **A1 BG-Drop**——契合（§315 +2.74 是迄今**最大单项确认效应**，且它是正则非架构改动）。
3. **RSSM 滞后（模型侧）**——**与模式相悖**：§316.4 已经三次显示"机制变了、AP 没动"，模型侧继续改的期望值低。
4. **bptt**——已排除（§316.4）。
- 补一句平衡：`§253.8` fw 头 ep18 远未饱和（logit_std 1.12→2.42 仍在升）⇒ **滞后是真的**，但 §319 说它的内容不转化。
- **结论**：在"无法定位"的现状下应选**与失败模式对齐的干预**，而不是在死轴上做两阶段。

### 11. 还有必要像冻结 depth_net 那样，再冻结别的预训练模块吗？

**Q**：你说得对，再叠加一个问题，之前做的每个模块的过拟合可能性，还有必要再像冻结depthnet这样尝试冻结别的模块吗

**A**：**这个范式应退役。** 冻结 X 同时犯两个错：

1. **定位早已试过且是只读的**：§317 矩阵 + 逐模块 train-vs-val 激活分歧（当时提议、现已实施 = §325）。
2. **致命混淆：载体 ≠ 收益**（depthfreeze 就是实证）。冻结能证明"这模块存着训练集特异内容"，同时**把它对稀疏类的真实贡献一起杀掉**。它是**钝刀**——区分不了"有用的适配"和"有害的记忆"。

**更硬的理由——模块分两类，冻结对两类都失效**：

| 类型 | 例子 | 冻结后果 |
|---|---|---|
| **辅助支路**（冻结后 val 存活） | depth_net、rangeview 支路 | 能读数，但**恰恰不是载体**（§315 指认的是核心通路） |
| **核心通路** | 头、pillar/SECOND、RCFusion | revert 崩到 ~7（地板效应）⇒ **读不出任何东西** |

⇒ **记忆与能力同位**：头/pillar/RCFusion 既是产出/读出记忆的地方、又是检测能力的地方。**在它们身上"冻结"= 直接砍能力 = 重演 depth_net。** 这是结构性的，不是工程没做到位。

**A1 BG-Drop 才是这个意图的外科版**：不去冻住整个产出者，而是**精准删掉承载记忆的那部分输入内容**（融合 BEV 的背景格），**保留前景能力**。所以"我想治头背景记忆"的正确工具是 **A1（训练中做内容 dropout）**，不是"再冻一个模块"。

### 12. 那 LACA 的 attention 和 RCFusion 呢？（→ 用户纠错）

**Q**：那laca的attention和RCFusion那个模块呢 → **不对啊，R4det官方的是RCFusion还是PaintBEVFusion / cross_attention**

**A（含被纠错过程）**：

- 我原说"RCFusion 是 fresh-init"，依据是把 ckpt 键按 `RCFusion` 前缀分组 ⇒ 计数 0。**这是错的。**
- 正确事实：`R4Det.py:596 self.cross_attention = FUSION_LAYERS.build(RCFusion)` —— 配置键 `RCFusion` 在代码里落成属性 `cross_attention`。ckpt 里 `cross_attention` 子键 = `att_img.0.weight`、`att_radar.0.weight`、`reduce_mixBEV.conv.weight/.bn.weight/.bn.bias`，与 `mmdet3d/models/necks/BEVCross_modal_attention.py` 的 `Cross_Modal_Fusion(kernel_size=3, img_channels=256, rad_channels=384, out_channels=256)` **逐一对上** ⇒ **RCFusion = warm-start**。
- 官方**同时**有 `cross_attention`(=RCFusion) 与 `PaintBEVFusion` + `adaptive_collapse_conv`（painting 通路，`:599` 注释"bev latter means after RCFusion (use paint BEV fusion or backward projection)"）。
- ⇒ **fresh-init 只限 RSSM / fw / sgcb**，这条被钉实。
- **LACA attention**：`backward_projection` 97 键在 ckpt 里 ⇒ attention 层 warm-start；LACA **唯一**探针确认的事实是 V3 **嵌入表被清空**（干净排除）。

### 13. 能不能冻结预训练模块，用不改参数的方式微调？

**Q**：有没有办法在正式训练时能冻结预训练的一些模块，然后用某种方法微调，而不是直接改参数

**A**：**能，这正解掉上面那个死结——PEFT/LoRA。**

| | freeze-X | **LoRA** |
|---|---|---|
| 效果 | 只能**丢**预训练知识 | **保 + 限** |
| 机制 | 砍掉适配 | 把适配**压进低秩小空间** |
| 混淆 | 记忆与能力**一起砍**（无法解读） | **单一控制旋钮 = 容量**（容量↔泛化是干净一条轴） |
| 能否定位 | 只证"这里存东西" | **挂在哪涨 / 挂在哪不涨 = 干净单变量归因** |

原理：W 冻结不动，另加 `ΔW = B·A`（B 零初始化 ⇒ **起点输出与原 ckpt 逐位相同**，不毁 warm-start），只训 B·A。

- **它仍是模型侧改动 ⇒ 可能同样平**；是**正则（压容量）非天花板破手**，上限受 §315 的 +2.74（且那是不可部署 oracle）。
- **引入 rank 旋钮 = 超参**；按规则4机制未验证前不做超参搜索 ⇒ **rank 先固定（r≈8）**，一次一变量。
- 真做的话，目标应指向 §315 认定的"产出→读出融合 BEV"链：**pillar/SECOND → RCFusion → head**。
- **附带价值**：LoRA 是**唯一能便宜地解冻冻结主干**的方式（官方自己留了口子 `dark img may need re-train`）——小数据下主干若真需要适配，这是最低代价路径。
- 工程现实：本项目是自定义 mmdet3d（conv、DFA3D attention、voxel/pillar），需**自写注入**，非即插即用。

### 14. pretrained_tj4d.pth 真的能用吗？配置不是大相径庭了？

**Q**：pretrained_tj4d.pth真的能被我们用吗，配置不是大相径庭了吗

**A（本会话查到的部分 + 未完成项）**：

- ckpt meta：`exp_name = TJ4D-SGDet3D_det3d_2x4_12e.py`、`CLASSES=['Pedestrian','Cyclist','Car','Truck']`、seed 0、mmdet 2.28.2、8×A800。SHA256 `5e158ff5…54a09b`，大小 1,091,397,096 B。
- 键前缀计数（tensor 数）：`rangeview_foreground 452`、`img_backbone 318`、`depth_net 213`、`backward_projection 97`、`pts_backbone 96`、`img_neck 48`、`temporal_fusion 27`、`PaintBEVFusion 26`、`img_roi_head 20`、`roi_head 20`、`pts_voxel_encoder 18`、`pts_neck 18`、`pts_bbox_head 14`、`adaptive_collapse_conv 14`、`proposal_layer_former 10`、`proposal_layer_latter 10`、`cross_attention 8`、`img_rpn_head 6`、`rpn_head 6`。
- **尚未完成**：抓 mmdet 实际 `load_checkpoint` 报告的 missing/unexpected keys（需从训练日志取），做 ckpt-vs-ckpt 键差，才能定量回答"多少参数真被用上"。
- **定性判断**：项目模型是官方的**超集**（加 RSSM/fw/sgcb 且替换 ConvGRU temporal_fusion），主干/neck/BEV/painting/RCFusion/头全部对齐 ⇒ 大方向可用；分歧集中在时序位与辅助头。

### 15. 综合已查与遗漏：哪些嫌疑大，不要漏掉每一个模块

**Q**：那综合已经查过的和遗漏的，哪些嫌疑大，不要漏掉每一个模块

**A**：给出 ~20 行全模块表（warm/fresh/frozen × 探针状态 × 嫌疑层级）：

- **Tier 1**：pts_bbox_head、RCFusion(cross_attention)、pillar+SECOND+pts_neck
- **Tier 2**：depth_net、LACA attention、PaintBEVFusion+adaptive_collapse_conv、proposal_layer、RSSM
- **Tier 3**：future_write、sgcb、rangeview_foreground、2D 头、img_view_transformer/LSS
- **非嫌疑**：img_backbone、img_neck（全程冻结 ⇒ **结构上不可能携带训练集记忆**）

**当时的诚实结论（重要）**：**只有 4 条是探针确认的事实**——① V3 LACA 嵌入表被清空（排除）；② V4 depth_net 携带但不可冻结；③ §319 RSSM 内容真实但不转 AP；④ 冻结模块不可能携带。**其余全部（包括整个 Tier-1）是基于先验的推断、未确认**，因为 §317 毁灭性 revert 把它们砸到地板，而 RCFusion / LACA-attention **从未被有效测过**。
**我当时明确承认的一处先验错误**：我把 `rangeview_foreground` 判为"嫌疑低（大≠嫌疑）"——后续 §325 探针显示它分歧最高，先验被推翻。

---

## 三、§325 激活分歧探针：本会话验收结果

**归档位置**：`docs/evidence/act_div_probe_20261216/`（`divergence_ranking.json` / 脚本 / `README.keylines.txt`），commit `00980a8`。

### 3.1 验收：方法与数字合格 ✓

- 度量定义核对无误：`d_c = |mean_train_c − mean_val_c| / sqrt(0.5(var_t+var_v)+1e-6)`，`D = mean_c d_c`。
- JSON 19 个模块与记录表逐项一致；ckpt 身份 = trunk ep13（sha `d2547065…`）。
- 验证链做实：Stats 单测（2/3/4/5D）→ 8 帧集成 smoke → 四卡正式（400 帧/片 × 2 片）；修掉 3 个 bug（5D 通道维、None 统计、count 公式）。
- hook 计数自洽：backbone/fusion/rangeview/depth ≈ 2386（逐帧 ×3），head/proposal = 800/800（末帧一次）；`only_in_one_split=[]`；死 hook = 3 个 loss 头（eval 永不调，预期）。
- 双侧同一 eval 管线、`model.eval()` BN 冻结、RSSM 逐样本 reset、rng(0) 固定子集。

### 3.2 一处事实错误（需更正记录）

§325 判读#2 称 rangeview_foreground "**不在 3D 检测读出路径**" —— **错**。

- trunk 自身日志 line 66：**`use_sa_radarnet = True`**（SRP 开；`..._official_9418d1.py:35` 同款，未被基座链覆盖）。
- 代码 `R4Det.py:1317-1361`：`rangeview_logit = self.rangeview_foreground(context.squeeze(1))` → `.sigmoid()` → focus 重加权 → **逐样本 minmax** → `voxelpainting_depth_aware` → `topk(200)` → `paint_bev` → `adaptive_collapse_conv` → `self.PaintBEVFusion(cat([paint_bev, pts_bev_feats]))` → 融合 BEV → 检测。
- 它**同时**是 aux（`use_msk2d_supervision`，`:2615` mask loss）**又是前向通路**（SRP 输入契约，故逐帧执行）。
- 探针里它逐帧 2386 次，正是 SRP 行为的旁证。

### 3.3 被低估的混杂：这更像"内容差被归一化掉"，不是记忆载体

1. **D 只测均值位移，且最大值 0.24 按 Cohen's d 只是"小"效应量。** 它对方差 / 协方差 / 空间图案记忆**全盲**。⇒ "Tier-1 的 D ≤ 0.004" ≠ "Tier-1 干净"。**§315 是空间内容干预（zero 背景格 → val +2.74，11/11 段≥0），与"逐通道均值"是两把不同的尺子——§325 没有推翻 §315，只是没在这个投影上 corroborate 它。** 空间记忆完全可以逐通道均值≈0。
2. **头号模块恰恰是内容编码器。** rangeview_foreground ≈ 前景密度；train/val 是不同 clip，前景密度本来就不同。"**上游 D 高（0.24）+ 下游 PaintBEVFusion 0.0018 / cross_attention 0.0036 / head 0.00026 低**" 正是架构里 **逐样本 minmax + sigmoid + topk 把密度差抹平**的预期签名 ⇒ 更像内容差被归一化，而非记忆在前景预测器里。
   （proposal_layer_latter act_scale 17.97 / D 0.068 同理：绝对位移不小，但相对其巨大方差很小。）
3. **单 epoch 快照（ep13），无 ep1→ep13 轨迹** ⇒ 分不清"一直编码场景内容"与"随训练逐步记忆"。

### 3.4 它真正证明了什么（收窄）

> 在 trunk ep13，**没有任何模块表现出大的 train/val 逐通道均值分离**；存在的那点弱梯度集中在前景/proposal/depth 上游，到融合 BEV/head 被洗平。

⇒ **排除了"Tier-1 有强均值位移记忆签名"**；但**未定位载体、未推翻 §315、也未支持"把 LoRA 挂到 rangeview_foreground"**。把 headline 读成"记忆载体改判到前景通路"属过度解读。

### 3.5 完整读数（D_mean / act_scale）

| # | 模块 | D_mean | act_scale | calls |
|---|---|---|---|---|
| 1 | rangeview_foreground | 0.24156 | 6.568 | 2386/2388 |
| 2 | proposal_layer_latter | 0.06778 | 17.972 | 800/800 |
| 3 | proposal_layer_former | 0.03663 | 8.491 | 800/800 |
| 4 | depth_net | 0.01185 | 0.031 | 2386/2388 |
| 5 | head.conv_dir_cls | 0.00850 (max 0.01813) | 0.045 | 800/800 |
| 6 | head.conv_reg | 0.00548 (max 0.01520) | 0.00143 | 800/800 |
| 7 | head.sgcb_refiner | 0.00535 (max 0.01537) | 0.00144 | 800/800 |
| 8 | pts_voxel_encoder | 0.00386 | 0.00507 | 2386/2388 |
| 9 | cross_attention (RCFusion) | 0.00356 | 0.00045 | 2386/2388 |
| 10 | temporal_fusion (RSSM) | 0.00282 | 0.00621 | 2386/2388 |
| 11 | img_neck | 0.00185 | 0.00048 | 2386/2388 |
| 12 | PaintBEVFusion | 0.00179 | 0.00101 | 2386/2388 |
| 13 | pts_backbone | 0.00133 | 0.00365 | 2386/2388 |
| 14 | img_backbone | 0.00109 (max 0.02038) | 0.00380 | 2386/2388 |
| 15 | pts_middle_encoder | 0.00072 | 1.5e−5 | 2386/2388 |
| 16 | pts_neck | 0.00039 | 7.1e−5 | 2386/2388 |
| 17 | img_view_transformer | 0.00037 | 1.3e−5 | 2386/2388 |
| 18 | head.conv_cls / pts_bbox_head | 0.00026 | 0.30548 | 800/800 |

---

## 四、"探针能否定过拟合位置 / 改哪能改善"——本会话的最终立场

**Q**：你的意思是在这些探针上无法确定过拟合问题到底出在哪，也无法确定改哪里能改善过拟合是吗

**A**：**一半对，一半不对，且"不对"那一半更重要。**

- **对**：这些探针给不了"过拟合就藏在模块 X"的干净定罪，也给不了"改 Y 一定涨 AP"的保证。但这是**职权所定**（规则4：涨不涨必须同协议训练裁决），不是失职。
- **不对**：并非全盲——
  1. **已有一处干预确认**：§315 融合 BEV **背景格**存训练特异、对 val **净负**的记忆（zero → +2.74，11/11 段≥0）。**A1 BG-Drop 正是冲它去的，已在跑。** ⇒ "改哪里"至少有一个证据-backed 答案。
  2. **探针真正干成的活是排除死路**：EMA 抬不了 Peak-3、满 bptt 轴平、RSSM 内容真但不转 AP、freeze-X 范式失效、§325 排除"Tier-1 强均值位移签名"——搜索空间已被砍掉大半。
- **关键重构：别再追"单一载体"。** 证据一致指向**过拟合是分布式的、小数据系统级问题**（§316.4 三轴平 + §319 + §325）。因此：
  - **改善泛化不需要先定位载体**——数据增广（A4）与外科正则（A1）系统级起效；
  - **定位载体只为论文的机制归因**，其正解是**消融阶梯**（整包成立后逐件撤，属 matched training），不是再加探针。
- **诚实风险**：A1+A4 **也可能平**（像模型侧那些轴一样）。若数据侧也平，则 ~46 天花板可能是更硬的**数据/信息上限**，需重新审视目标而非继续换模块。

**当前最该等的是读数，不是新探针**：
- A1+A4（GPU7）中段 ep8–10 vs 43.2961（~12-17 午），终判同口径配对 vs 45.0699 ±2.0；
- head-temporal B → B′（幅值匹配噪声对照）→ `verdict_summary.json`。

---

## 五、本会话提出但**未获批执行**的事项（留待父会话/用户裁决）

1. **§325 判读#2 事实更正**（rangeview_foreground 经 SRP **在** 3D 路径内）——需用户点头才动 `docs/training_runs_full.md`。
2. **§325 两个混杂的补强探针（若要继续用它）**：
   - **epoch 轨迹对照（最高性价比）**：同脚本、同批 val 场景，跑 **ep1/ep3 与 ep13 两个 ckpt**，看 D(train,val) 是否随训练增长——**载体随训练增长、内容编码器自 ep1 稳定**。一次解掉"内容混杂"与"单 epoch"两个 limitation（~4 min/卡 × 2）。
   - **超出均值**：加逐通道**方差**分歧 + 融合 BEV **逐格** train/val 差（§315 那把空间尺子），可能把 §325 与 §315 对上。
3. **A1 机制 checkpoint 探针**（训后）：在 A1+A4 ckpt vs trunk 上复跑 §315 swap/zero，验 oracle +2.74 是否缩向 0。
4. **最小 LoRA 注入 + CPU smoke**：验 ①前后向可跑 ②可训参数确实很小 ③**init 时输出与原 ckpt 逐位相同**（零初始化 adapter）。
5. **单变量 LoRA 机制臂设计**：固定 rank（r≈8），目标按 §315 链（pillar/SECOND → RCFusion → head）而非 §325 的前景通路；"压记忆"与"解冻主干"分两臂，不并入。
6. **补完 pretrained_tj4d.pth 可用性定答**：抓训练日志里 mmdet `load_checkpoint` 的 missing/unexpected keys + ckpt-vs-ckpt 键差。

---

## 六、引用的关键代码/配置坐标

- `mmdet3d/models/detectors/R4Det.py`：`:426-429` 冻结默认值 / `:512-515` 赋值 / `:596` **RCFusion→cross_attention** / `:599` bev-latter 注释 / `:657-658` 冻结调用 / `:888-916` freeze_img_model / freeze_pts_model / `:1317-1361` **SRP 消费 rangeview logit → PaintBEVFusion** / `:1479-1485` history_recon / `:1525` **recon 目标 = bev_feats_cache** / `:2181-2185` **fw × bptt 断言**
- `mmdet3d/models/fusion_layers/rssm_fusion.py`：`:123 _FutureStateCheckpoint` / `:257 output = proj(z_t)+feat` / `:392` 解码器注释 / `:514` KL / `:684-688 detach_state`
- `mmdet3d/models/necks/BEVCross_modal_attention.py`：`Cross_Modal_Fusion(kernel_size=3, img_channels=256, rad_channels=384, out_channels=256)`
- `me_rssm/future_write.py`：E1 t−1→t w=2.0 / E2 t−2→t w=1.0（h=2）、逐元素 `class_element_weights`
- `configs/r4det/TJ4D-R4Det_pretrain_2x4_12e.py`（stage1）/ `..._official_9418d1.py`（stage2，`:35 use_sa_radarnet=True`、`:36 use_radar_depth=True`、`:258 RCFusion`、`:264 FRPN`、`:281 BackwardProjection`）
- `configs/r4det/...decodedkp_a1a4_18e.py`（A1+A4 dkpdet 基座版）/ `docs/aug_prereg_20261212.md` R1–R4 + R4 桥接
- `docs/training_runs_full.md`：§317 补遗修正（L41999）/ §316.4 fwbptt2 收官 / §319 / §320 A1+A4 发射 / §324 EMA-BNfix 混合区收官 / §325 激活分歧探针
