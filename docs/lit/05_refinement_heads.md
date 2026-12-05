# 05 精修头族——逐篇深度卡片（2 篇）

> 用途：新对话把本文件加载进上下文即可获得精修头（iterative refinement / query denoising）方向的设计与代码储备。
> 覆盖：Deformable DETR、DINO（2D COCO 口径,但二者是所有 3D 稀疏检测器迭代精修与 DN 训练的直接祖先：DETR3D/Sparse4D/StreamPETR/PETR 系全部继承其机制）。
> 传播路线 7 篇见 `01_instance_query_propagation.md`；方向内四问比较见 `91_COMPARISON_instance_refinement.md`。
> 2026-11-26 补充：AP 排序/质量与 BASQ 选型见 `11_ranking_ap_quality.md`、`96_COMPARISON_ranking_longtail.md`；旧卡核验状态仍逐卡优先。
> 核验声明：所有数字由本次（2026-11-10）从 arXiv 官方 HTML 版逐表抄录并注明表号；代码行号均为本次实测。

---

### Deformable DETR（ICLR 2021, oral）— arXiv 2010.04159 (v4)
**一句话定位**：把 DETR 的全局注意力换成"每个 query 只在参考点附近采 K 个稀疏点"的（多尺度）deformable attention,收敛快 10 倍、可处理高分辨率多尺度特征;附带迭代 box 精修（+1.6 AP）与两阶段 query 选择（再 +0.8 AP）,是后续一切 3D 稀疏检测器（DETR3D/Sparse4D/StreamPETR/DINO）的注意力与精修机制母体。

**研究问题**：DETR 两大缺陷：① 收敛慢——注意力权重初始近均匀（A_mqk≈1/N_k）,需要 500 epoch 才能聚焦;② 无法处理高分辨率特征图——encoder self-attention 对像素数平方复杂度。与 Faster R-CNN+FPN（当时经典基线）与 DETR/DETR-DC5 对比。

**方法（机制细节）**：
- Deformable Attention（式 2）：DeformAttn(z_q, p_q, x) = Σ_m W_m[Σ_k A_mqk·W'_m·x(p_q + Δp_mqk)]。每个注意力头只在参考点 p_q 附近采 K 个点（K≪HW）;采样 offset Δp 与注意力权重 A 都由 query 特征经线性投影得到（投影输出 3MK 通道:前 2MK 是 offset、后 MK 过 softmax 得 A）;分数坐标双线性插值。复杂度 O(N_q·K·C²),与特征图大小解耦。
- Multi-scale 版（式 3）：L 个尺度 × K 个采样点,LK 个点权重归一 Σ_l Σ_k A=1;encoder 输入 C3-C6 四级特征（无 FPN,尺度间信息交换由 MS attention 自身完成,加 FPN 无增益——Table 2 验证）;每个尺度加可学习的 scale-level embedding。
- Decoder：cross-attention 换成 MSDeformAttn,self-attention 保留原样;query 的参考点 p̂_q 由 query embedding 线性投影 + sigmoid 预测;**检测头预测相对参考点的偏移**（Appendix A.3:b̂ = σ(b + σ^{-1}(p̂))）,让 decoder 注意力与最终 box 强相关、加速收敛。
- **迭代 box 精修**（Appendix A.4,式 2）：第 d 层 box b̂^d_q = σ(Δb^d + σ^{-1}(b̂^{d-1})),Δb 由每层独立预测头输出;初始 box 中心 = 参考点,w=h=0.1（对初始宽高选择鲁棒:0.05/0.1/0.2/0.5 性能相近）;**梯度只回传 Δb^d,在 σ^{-1}(b̂^{d-1}) 处阻断**（沿 optical flow 迭代精修的稳定技巧）——这是后来 StreamPETR/Sparse4D 每帧 detach、DINO "look forward once" 的直接来源。
- 两阶段变体：encoder-only 前段让每个像素当 query 直接回归 box,取 top 高分 box 作 region proposal 喂给 decoder（无 NMS）;decoder 的 content/positional query 都由被选 encoder 特征生成。
- 两阶段的动机与代价（§4.2）：原始 DETR 的 query 与图像无关;两阶段让 proposal 提供空间先验,但每像素当 query 会使 decoder self-attention 平方级爆炸——故前段去掉 decoder;proposal 不经 NMS 直接进第二阶段（保留端到端）。
- 实现默认：M=8 头、K=4 采样点、300 query（DETR 100）、focal loss(权重 2) 分类;采样 offset/reference point 预测层的 lr ×0.1。

**实验设置**：COCO 2017。ImageNet 预训练 ResNet-50（消融）;50 epoch、lr 2e-4 于 40ep ×0.1、Adam β=(0.9,0.999)、wd 1e-4、batch 16(标准 DETR 套路)。多尺度训练/测试。指标 COCO AP/AP_S/AP_M/AP_L。V100 测速。

**主要结论（数字+表号）**：
- Table 1（val）：Deformable DETR 50ep 43.8 AP（DETR 500ep 42.0、DETR-DC5 500ep 43.3）——**10 倍少的 epoch 更高 AP**;AP_S 26.4 vs DETR 20.5;训练 325 GPU·h vs DETR 2000;19 FPS vs DETR-DC5 12。
- Table 1（变体累计）：+迭代精修 45.4（**+1.6**）;++两阶段 46.2（再 +0.8）。
- Table 2（注意力消融）：单尺度 K=1 39.7 → 多尺度输入 K=1 41.4 → K=4 42.3 → +MS attention 43.8;K=1 单尺度退化为 deformable conv 显著更低。
- Table 3（test-dev）：R50 46.9;R101 48.7;X101+DCN 50.1;+TTA 52.3。

**消融要点**：注意力设计的四因子拆分干净（Table 2:尺度输入/采样点数/跨尺度交互/FPN 无用）;迭代精修与两阶段的独立贡献在 Table 1 分行给出。没证明的:迭代精修与两阶段的交互效应;K>4 的收益;梯度阻断 vs 不阻断的直接对照（只有最终数,无两臂消融）。

**假设与局限**：
- 自述：仍是"slightly slower than traditional convolution"（deformable conv 同 FLOPs 快 3× 的结论对高效注意力变体同样成立,§2 讨论）；TTA 后 AP_S 34.4 与小目标仍是难点。
- 隐含假设：参考点由 query 预测（无外部先验）;CNN 主干特征层级适合 4 级采样;batch 16 的 BN 冻结策略（FrozenBatchNorm）;2D 单图——无时序概念。

**代码**：https://github.com/fundamentalvision/Deformable-DETR （ICLR21 官方,Apache-2.0）。本轮未逐行读其代码（机制以论文 + DINO 仓库继承实现交叉验证）;DINO 仓库 `models/dino/deformable_transformer.py` L731-755 保留了同款迭代精修逻辑（实测）。

**对 R4Det 的可用点与警告**：
- 可直接借用：① 迭代精修三件套——"预测相对参考点的残差 + 每层独立头 + 梯度在 σ^{-1}(前一 box) 处阻断"——**与 SGCB 逐 anchor 精修读出同族,是文献中该模式的原型出处**（B 报告 P7 的源头）,SGCB 写论文时消融设计应对照其 Table 1 的分行方式;② K=4/M=8 是稀疏采样的默认量,SGCB 的 keypoint 采样点数可直接引用该默认依据;③ 两阶段 query 选择 = 用 encoder 高分位置初始化 decoder query——R4Det dense 头输出的候选初始化 SGCB 属同型,文献 +0.8 AP 支持。
- 警告：① 它是 2D 单帧、无时序、无速度分量——所有数字不能与 3D 指标混排;② 梯度阻断技巧的价值在 2D 未做两臂消融,迁移到 SGCB 时若要声明"阻断必要性",需要自己补对照（DINO 的 LFT 是部分反证,见下篇）;③ offset lr ×0.1 这类细节对收敛敏感,复现 SGCB 变体时保留。

**核验状态**：Table 1-3 全部本次抄自 HTML 原表;Appendix A.3/A.4 精修公式与梯度阻断原文逐句核对。与 B 报告一致：43.8→45.4 (+1.6)、梯度阻断位置描述。无出入项。

---

### DINO（ICLR 2023）— arXiv 2203.03605 (v4)
**一句话定位**：DETR 系的收敛与性能集大成者：对比去噪 CDN（正负噪声环同时监督,教会模型拒绝"离 GT 不近不远的 anchor"）、mixed query selection（只从 encoder 特征初始化位置 query、content query 保持可学习）、look forward twice（让后层 box 残差参与修正前层参数梯度）三件套,R50 12ep 49.4 AP,预训练后 COCO test-dev 63.3 AP 首次让端到端检测器登顶。

**研究问题**：DN-DETR 稳定了二分匹配但不会输出"no object"——多个近 GT anchor 都可能被选中,造成重复预测（Fig 8:DN 模型一个男孩 3 个重复框）;DETR 系从未扩展到大数据大模型规模（均 <50 AP）。基座 = DAB-DETR(4D anchor query) + DN-DETR(DN 训练) + Deformable DETR(deformable attention/query selection/迭代精修)。

**方法（机制细节）**：
- **Contrastive DeNoising（CDN）**：噪声两档 λ1<λ2（默认 1.0/2.0,换算到 |Δx|<λw/2 语义）;每 GT 生成一对 query——噪声 <λ1 的正例（要求重建 GT）与 λ1-λ2 之间的负例（要求输出 no object）。每图 n 个 GT → 每组 2n 个 query,多组并行;组间注意力 mask 隔离。重建损失 L1+GIoU,分类 focal（负例同样是 focal 监督背景）。目的:教模型在"内环"内收敛到 GT、在"内外环之间"拒绝——修复重复预测与"选了离 GT 较远 anchor"两个失败模式。
- **Mixed Query Selection**：从 encoder 最后一层特征选 top-K（K=900）作为 decoder 位置 query 的初始化（anchor box 来自其预测 box）;**content query 不用这些特征、保持可学习**——与 Deformable DETR 两阶段（positional+content 都用所选特征）的区别。理由:所选特征未经 decoder 精修,可能含多目标或只含局部,当 content 会误导（Fig 5 对比图）。
- **Look Forward Twice（LFT）**：Deformable 的迭代精修梯度阻断（论文称 "look forward once"）让第 i 层参数只被第 i 层 box 损失更新;LFT 改为 b_i = Detach(b_i'),b_i^(pred) = Update(b_{i-1}', Δb_i)（式 2）——**第 i 层的预测 box 用"未 detach 的前层 box"+本层残差**,使层 i 的参数同时受层 i 与层 i+1 损失梯度,后层的更准 box 信息反过来修正前层。
- Dynamic DN groups：DN query 总数固定（不再随 batch 内最大 GT 数 padding）,按图内 GT 数动态分配组数,省显存。
- CDN 与 DN 的实现差别（代码级,dn_components.py）：`prepare_for_cdn`（L20）中 label 噪声按 0.5×ratio 概率翻转类别（L63-65）,box 噪声按每维归一化 diff×box_noise_scale 加注（L75-89）——正负例由 λ1/λ2 双阈值划分,同一 GT 的两个加噪副本分别落内环/内外环之间。
- 默认超参（Appendix D + Table 8）：6+6 层、hidden 256、900 query（300×3 pattern）、enc/dec 各 4 采样点、λ1=1.0/λ2=2.0、100 CDN 组（100 正 + 100 负）、lr 1e-4（backbone 1e-5）、AdamW wd 1e-4、batch 16（A100）、损失系数 cls 1.0/L1 5.0/GIoU 2.0、共享预测头（省 1M 参数还涨点）。

**实验设置**：COCO 2017。R50（ImageNet-1k）12/24/36 epoch;SwinL（IN-22K）先 Objects365 预训练 26ep（64 A100）再 COCO 微调 18ep（16 A100,1.5× 分辨率,checkpointing+混合精度）。指标 COCO AP 及分尺度。

**主要结论（数字+表号）**：
- Table 1（12ep,R50）：DINO-4scale 49.0（vs DN-Deformable-DETR 43.4,**+5.6**）;DINO-5scale 49.4（**+6.0**）;AP_S 32.3（**+7.5**）;24 FPS（A100）。
- Table 2（24/36ep）：24ep DINO-4scale 50.4（vs DN-Deformable-DETR 48.6,**+1.8**）、5scale 51.3（**+2.7**）;36ep 50.9/51.2（+2.3/+2.6）。
- Table 3（SOTA）：DINO-SwinL 218M 参数,val2017 63.1（无 TTA）/63.2（TTA）,test-dev 63.2/63.3——参数量为 SwinV2-G 的 1/15、检测预训练数据 Florence 的 1/5。
- Table 5（训练效率,appendix,R50,8×A100）：DINO ~55 min/ep、16 GB/GPU、batch 2/GPU、12ep 达 47.9 AP;对照 Deformable DETR(无两阶段/精修版) ~55 min/ep、16 GB、50ep 45.4 AP;DETR ~16 min/ep、26 GB、300ep 41.2;Faster R-CNN ~60 min/ep、13 GB、108ep 42.0。

**消融要点**（Table 4,12ep 累计）：
- Optimized DN-DETR 44.9 → +pure query selection 46.5（+1.6）→ +mixed query selection 47.0（+0.5,AP_S 29.6→31.1）→ +LFT 47.4（+0.4）→ +CDN 47.9（+0.5,合计 49.0 口径差异为 4/5 scale）。
- Table 7（**DN query 数量**,R50/12ep）：No DN 45.1 → 10 DN 46.0 → 50 DN 46.7 → 100 DN 47.4 → 200 DN 47.4 → 1000 DN 47.6 → **100 CDN（100 正+100 负）47.9**——≤100 区间显著增益,≥100 后增益消失（1000 DN 反而低于 100 CDN）。B 报告"DN query ≤100 显著增益后饱和"与本次读数一致且更精确:饱和后 CDN 的对比性结构仍优于同量 DN。
- Fig 4(c)：CDN vs DN 在小物体 +1.3 AP（12ep R50）;ATD(k) 指标显示 CDN 选出的 anchor 距 GT 更近（小物体尤甚）。
- Table 6（层数）：decoder 6→2 层只掉 3.0 AP（Dynamic DETR 掉 13.8）——mixed query selection 使 query 不深度依赖逐层精修。
- 没证明的：λ1/λ2 的扫参（只有默认值）;CDN 组数 100 的敏感性;LFT 与迭代精修的"阻断 vs 半阻断 vs 全通"三臂对照;3D/时序扩展。

**假设与局限**：
- 自述：无专门 limitation 节;结论只强调性能与效率。SOTA 结果依赖 O365 预训练（1.7M 图）。
- 隐含假设：GT 可用于构造 CDN 对（仅训练期）;COCO 类别与框分布;900 query 的容量-显存平衡（860 GFLOPS@5scale,Table 1——5 尺度版本计算量翻倍,4 尺度是效率甜点）;共享预测头在小模型上更优（大模型未验证）。

**代码**：https://github.com/IDEA-Research/DINO （2863★,Apache-2.0,pushed 2024-07;原 IDEACVR/DINO）。本次实读：`models/dino/deformable_transformer.py`（L731-738 迭代精修:delta_unsig + inverse_sigmoid(reference) 再 sigmoid;L748-752 `reference_points = new_reference_points.detach()` 除非 rm_detach 含 'dec';L753-755 `use_detached_boxes_dec_out=False` 时把未 detach 的 new_reference_points 存入 ref_points——**LFT 的实现载体**）;`models/dino/dn_components.py`（L20 `prepare_for_cdn`:label noise 按 0.5×ratio 概率翻转类别、L75-89 box 噪声按 diff×box_noise_scale 加注）。

**对 R4Det 的可用点与警告**：
- 可直接借用：① **LFT 是"梯度阻断"与"跨层梯度"之间的第三条路**——对 R4Det 三次实验的死梯度困境最有参考价值:不必全通 BPTT（MUTR3D 的重负担路线）也不必全断（StreamPETR 式）,可以让梯度只沿"box 残差链"流一层而特征链照常 detach,文献增益 +0.4 AP 且实现只改 detach 位置;② CDN 的"内外环正负样本"与 Sparse4Dv3 的"组内二分匹配"是 DN 移植到候选精修的两个互斥配方——R4Det 若给 CBM 候选加去噪辅助,先按 Sparse4Dv3 的匹配式（它明确指出 DINO 式分配有歧义风险）;③ Table 7 的 DN 数量饱和曲线（45.1→47.9→47.6）提示任何 DN 类辅助监督的预算收益边际递减,100 组量级后别再堆;④ mixed query selection 的"位置用 encoder 特征、内容保持可学习"可直接迁移为"SGCB 候选几何用 dense 头预测、语义特征保持独立可学习"。
- 警告：① 全部结论在 2D COCO+静态单图——CDN 的负样本环假设"远噪声≠目标",3D 的 anchor 参数空间含 yaw/速度,噪声环的几何语义要重新设计,不能照搬 λ 数值;② DINO 的 +6.0 AP 里有相当部分来自"optimized baseline + 工程技巧"（论文自述 Row2 optimized DN-DETR 已 +1.5）——引用其组件增益时要用 Table 4 的累计增量,不要用 abstract 的 +6.0 当组件贡献;③ ATD 这类"anchor-GT 距离"机制指标值得抄进 R4Det 的候选质量探针。

**核验状态**：Table 1-7 全部本次抄自 HTML 原表（含 appendix Table 5-8）;代码行号实测（deformable_transformer.py 1068 行版本,dn_components.py）。与 B 报告一致："DN query ≤100 显著增益后饱和"（Table 7 数字补全:45.1/46.0/46.7/47.4/47.4/47.6/47.9）。出入：B 报告未给表号与具体数值——本轮补全;B 报告称"迭代 box 精修 +1.6"归入 Deformable DETR 条目正确,但未指出 DINO 论文把该技巧命名为 "look forward once" 并以 LFT 改进之（+0.4）,这一机制谱系对 R4Det 的梯度设计是关键增量。
