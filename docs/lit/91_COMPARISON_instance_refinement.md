# 91 方向内比较：实例/query 传播 × 精修头族——四问

> 覆盖 9 篇：StreamPETR (2303.11926)、Sparse4D v2 (2305.14018)、Sparse4D v3 (2311.11722)、DORT (2303.16628)、MOTR (2105.03247)、MUTR3D (2205.00613)、MOTRv2 (2211.09791)、Deformable DETR (2010.04159)、DINO (2203.03605)。
> 所有引用数字均已在各篇卡片中逐表核验（见 01/05 文件的"核验状态"），此处只给表号索引，不重复展开。

---

## 一、这 9 篇有没有共同忽略的问题？

以下四点是 9 篇论文的实验、消融与讨论**全部未触及**的（逐篇核过消融表与 limitation 节）：

**1. 传播状态本身没有不确定度，也没有校准。**
9 篇里承载跨帧信息的状态全部是确定性向量：StreamPETR 的 (Qc,Qp,v,Δt,E) 五元组（Table 6 消融的只有"哪些条件进 MLN"）、Sparse4D 的 anchor+feature+embedding 三元组（式 1，feature 原样携带）、MOTR/MOTRv2 的 track query hidden state、DORT 的 box+速度。唯一两处"不确定度"痕迹都不构成 belief：DORT 的 Laplacian σ_b 只是残差损失的逐属性自适应权重（式 15），不跨帧传播、无校准实验；Sparse4Dv3 的 QE（centerness/yawness）是当帧排名分数（Table 5），不是状态属性。**没有任何一篇维护"每个实例带不确定性的先验→被观测修正→后验"的状态结构**，也没有任何一篇报告传播状态的概率校准（reliability diagram/ECE 类）。这是 R4Det 概率 belief 主张的直接空白区——但注意：空白也意味着没有现成的"概率状态消融范式"可抄（B 报告 §4.3 的判断在逐篇深读后维持且更具体）。

**2. 记忆写入与淘汰策略一律依赖分类分数，且与"分数不是质量"的证据并存而不相容。**
传播侧的写入规则：StreamPETR top-K by cls score（代码 L360）、Sparse4Dv2 confidence decay 0.6 + max（instance_bank.py L189-191）、MOTRv2 置信度 >0.5 传播、MUTR3D τ_old=0.35 连续 5 帧。而精修侧 DINO 明确证明 cls 分数不能反映 box 质量（Fig 6b,c：centerness 修复高阈值/低召回区的平移误差）、Sparse4Dv3 用 centerness 重排名后 mATE -2.8（Table 5）。**两个子领域各自发现了同一问题（分数≠质量）却都没有把修复反馈到记忆写入端**——没有任何一篇做过"用质量校准后的分数做 top-K 写入"的消融。

**3. ego-pose 误差与速度监督的循环性无人处理。**
全部传播机制直接消费精确 ego-pose（StreamPETR 式 8-9、Sparse4Dv2 式 2、MUTR3D 式 7、DORT 式 12-14），全部 velocity 来自 GT 监督回归（MUTR3D FFN、Sparse4D anchor 速度、DORT 预测运动）。没有一篇做 ego-pose 噪声注入实验或 velocity 误差对 AP 的敏感性分析。radar 场景（R4Det）里 Doppler 提供独立速度观测，恰好改变这个假设的成立条件——这是文献结论向 radar-camera 迁移时最大的未验证假设。

**4. 长时遮挡/重现目标无定量评估。**
StreamPETR 记忆 N=4 帧（2Hz 下约 2 秒）FIFO（§4.2），超过即物理丢失;MUTR3D 连续 5 帧低分删除（§3.4）;MOTR 连续 M 帧低于 τ_ex 删除（§3.5）。三篇都没报遮挡时长分层 AP——遮挡重现只在 MOTR Fig 5 有定性图。唯一分箱评估的先例在 radar-camera 侧（SGDet3D++ 遮挡分箱,B 报告 3.3-5），不在本轮 9 篇内。

---

## 二、现有方法在哪些条件下容易失效？

逐条给出处论文+表号（全部本次亲验）：

1. **静态假设 warp + 动目标**：DORT Table 7——assumed static 35.0 mAP vs GT motion 39.3（差 4.3 mAP 是运动建模的天花板）、vs 预测运动 37.9;DORT Fig 2：nuScenes 51% 目标跨帧在动,深度偏差随速度线性增大（式 14）。同型证据：BEVDet4D 无对齐拼接 NDS -1.6（B 报告,非本轮 9 篇）。
2. **显式运动补偿在训练早期**：StreamPETR Table 6 第 2 行——显式 MC 0.380 mAP/0.481 NDS,baseline 0.378/0.483,NDS 反降;论文归因"早期训练误差传播"。**隐式条件化（MLN）0.398/0.501**。含义：camera-only 场景显式 warp 的误差来源是速度回归不准,有独立速度观测（Doppler）时不必然成立,但要举证。
3. **检测-关联任务冲突（共享 decoder）**：MOTR 自述 Limitations① + Table 3——MOT17 MOTA 73.4 vs TransTrack 74.5/ByteTrack 80.3;DanceTrack DetA 73.5 低于 OC-SORT 80.3。MOTRv2 Table 5/6 证明外部检测先验能修：+YOLOX 后 BDD mMOTA 35.5→43.6（Table 2）。
4. **小数据/跨域伪数据**：MOTRv2 Table 3——MOT17（215 秒）上 62.0 HOTA 仍低于 ByteTrack 63.1;Table 6——CrowdHuman 伪视频单独加入使 AssA 49.5→43.9（-5.6,域差伤关联）。
5. **DN 噪声尺度与跟踪目标的冲突**：MOTRv2 Table 9——DN-DETR 默认 λ=0.4 使 AssA 53.2→51.5,改 0.1/0.05 才正收益;Sparse4Dv3 则彻底弃用近/远定标签、改组内二分匹配（§3.1,明确指出 DINO 式分配有歧义风险）。**检测式辅助任务的噪声设计会直接伤害传播式关联。**
6. **一对一匹配无去噪**：DINO Table 7——No DN 45.1 vs 100 CDN 47.9（-2.8）;重复预测实例见 Fig 8。Deformable DETR 单尺度 K=1 退化 39.7 vs 全配 43.8（Table 2）——采样稀疏度不足即失效。
7. **无专职新生通道**：Sparse4Dv2 Table 3 Exp2 vs Exp3——去掉 Single-Frame Layer -3.5 mAP/-2.0 NDS;MOTR 无 track query 时 IDS 33198（Table 6a 第 1 行）。
8. **记忆容量与速度的边界条件**：StreamPETR Table 7——记忆 2 帧后饱和（0.401→0.402）;Table 1——512×1408 下 6.4 FPS,而 Sparse4Dv2 同分辨率 8.4 FPS（Sparse4Dv2 Table 4）:全局注意力头在高分辨率下的成本劣势。反向：低分辨率 Sparse4Dv2 20.3 vs StreamPETR 26.7——稀疏采样头在小图上的固定开销劣势。
9. **远距小目标**：StreamPETR §5.5 自述远距 FP/重复;DINO Table 1 AP_S 32.3 虽大幅提升仍是全部指标最低——稀疏 query 方法的小目标问题被缓解未解决。
10. **长训练链的梯度/效率**：MOTR Limitations②——帧级传播限制训练效率、并行解码（VisTR 式）在复杂场景失败;MUTR3D 跨帧梯度全通（§4.6）+72ep 才收敛,与 StreamPETR 前 6 帧 detach（附录 A.2）形成两条未对照的极端。

---

## 三、不同技术路线之间可互相借鉴什么？

三条路线的定义：**query 传播**（StreamPETR/Sparse4Dv2/v3/MUTR3D——query 向量携带时序）、**轨迹传播**（MOTR/MOTRv2/DORT——query 或 box 显式绑定轨迹身份与运动）、**精修链**（Deformable DETR/DINO——层间迭代残差 + 去噪辅助）。

**1. 精修链 → 传播：梯度拓扑的三个档位。**
Deformable DETR 确立"梯度在 σ^{-1}(前一 box) 处阻断"（Appendix A.4）;DINO 的 look forward twice 证明**部分打通**（只让 box 残差链传一层梯度、特征链仍 detach,式 2）再 +0.4 AP（Table 4 Row5）;MUTR3D 全通跨帧梯度（§4.6）无对照地付出 72ep。对 R4Det 的直接含义：CBM/RSSM 的跨帧梯度不必二选一（全断/全通），存在文献验证过的中间档（detached-feature + undetached-box-chain），实现上只是改 detach 位置（DINO 代码 deformable_transformer.py L748-755 的 rm_detach/use_detached_boxes_dec_out 开关就是这两个档位的实现载体）。

**2. 精修链 → 传播：去噪辅助任务的正负样本设计。**
DINO CDN 的内外噪声环（λ1=1.0/λ2=2.0,Table 8）教模型"拒绝不近不远的 anchor";Sparse4Dv3 发现 3D+时序下该设计有歧义,改组内二分匹配（§3.1）并把噪声实例也按时序投影（时序 DN,+0.4 mAP,Table 5）。三者共同点：**去噪组之间、去噪与正常 query 之间全部用注意力 mask 隔离**。R4Det 若给 CBM 候选加 DN,可直接继承"mask 隔离 + 组内匹配"配方;预算上限参考 DINO Table 7（100 组后饱和）。

**3. 传播 → 精修：状态结构化。**
MOTRv2 Table 7：传播完整 4D box 比只传中心点 +2.6 HOTA/+3.9 AssA——几何状态要全维携带。Sparse4Dv2 式 2 的 11 维 anchor（含 sin/cos yaw 与速度）是 3D 版的现成参数化。SGCB 候选若只带 keypoint 特征,升级方向明确。

**4. 轨迹传播 → 一切：外部检测先验作为初始化与对齐。**
MOTRv2 用 YOLOX proposal 做锚（Table 6:+YOLOX 57.1→60.7 HOTA 无需联训）;Track Query Alignment 用当帧高置信检测修正传播几何（Table 10:anchor 对齐 +8.4 MOTA）;Sparse4Dv3 干脆不做——其结论是"冗余实例 + top-k 生命周期已够,无需对齐"（Algorithm 1）。两个流派在"要不要用当帧观测修正历史"上分歧未决,但都同意：**当帧观测必须有一条不经历史的初始化路径**（MOTRv2 的 10 个可学习兜底 anchor;Sparse4Dv2 的单帧层,去掉 -3.5 mAP）。

**5. 轨迹传播 → 传播：oracle 上界消融。**
DORT Table 7 的 GT-motion 行（+4.3 mAP）是全组唯一一个"运动信息价值上界"实验。任何传播类设计在加运动信号前先跑 oracle 臂,把"信息价值"与"估计质量损失"分开——DORT 是模板。

**6. 精修链 → 轨迹传播：质量重排名。**
Sparse4Dv3 的 QE（centerness×cls）同时改进检测（mATE -2.8）与跟踪（AMOTA +2.4:0.466→0.490,Table 5 末两行）——排名质量同时是检测和关联的上游。这提示 R4Det 的候选质量头是双重杠杆。

**7. 互不借鉴的空白带（没人搭桥的组合）：**
- MLN 式条件化（StreamPETR）从未与显式速度 warp 在同一框架对照（Table 6 只有 camera 速度,无 Doppler 版本）。
- DN 去噪从未与记忆队列写入耦合（去噪实例不进 memory）。
- 外部检测先验（MOTRv2）从未在 3D query 传播上验证（Sparse4Dv3 跟踪不做对齐,MUTR3D 无先验）。
- 不确定度输出（DORT σ_b / QE）从未进入传播状态。

---

## 四、哪些问题目前还缺少充分验证？

1. **概率/不确定度状态的传播**（0 篇有）：只有 DORT σ_b（单步、无校准、无传播）和 Sparse4Dv3 QE（当帧排名）两个单点。无跨数据集、无校准实验、无"概率状态 vs 确定性状态同预算对照"。R4Det 的 belief 机制须自建全部验证协议（B 报告 §4.3/§5.2 判断经逐篇复核后维持）。
2. **记忆容量的跨数据集外推**：StreamPETR Table 7 的"2 帧饱和"只在 nuScenes 2Hz;Waymo 只有 τ=5 vs τ=1 的测试期消融（Table 4）,无 N 扫描;KITTI（更高帧率、更少相机、更稀疏目标）上完全无证据。
3. **confidence_decay 与记忆阈值的超参敏感性**：Sparse4Dv2 decay=0.6（代码 L35）无消融;MUTR3D τ_new/τ_old/T 只给经验值（§3.4 "after several trials"）;MOTR 的阈值不敏感结论（Table 6e）只在 MOT17 2D 场景。
4. **MLN 组件的架构泛化**：StreamPETR Table 6 的 MLN 消融仅在 PETR 基座;Table 10 的 DETR3D 移植只报总增益（+4.9 mAP）,无 MLN 单独拆分。MLN vs 显式 warp 的结论是否依赖全局注意力结构未验证。
5. **3D 时序 DN 的充分性**：Sparse4Dv3 Table 5 是唯一证据源（单数据集、M=5/M'=3/噪声幅度均无扫参）;DN 在 3D anchor 空间（含 yaw/速度分量）的噪声设计只有一家做法。
6. **梯度拓扑对 3D 时序检测的对照**：MUTR3D 全通（72ep）、StreamPETR/Sparse4D 逐帧断、DINO 半通（+0.4 AP）——三种做法分布在 4 篇论文里,**没有任何一篇做过同框架的梯度拓扑消融**。这是 R4Det 可自建且文献有直接组件（DINO rm_detach 机制）的验证点。
7. **速度分量的来源消融**：全部 9 篇 velocity 都只有 GT 监督回归一臂。Doppler 独立观测（R4Det 场景）作为速度来源的增益/风险在 camera 文献中无从考证——迁移时必须按"新假设"处理而非引用现成结论。
8. **外部先验初始化在 3D 的有效性**：MOTRv2 的 +YOLOX 全部是 2D;3D 侧只有 DETR3D 式 query selection（Deformable Table 1 +0.8）——"dense 头 proposal 初始化稀疏时序 query"在 3D 时序场景无先例。
9. **跨帧梯度流动的训练稳定性**：MUTR3D 声称梯度全通可行但无损失曲线/消融;MOTR 承认帧级传播限制训练效率（Limitations②）——"传播链梯度怎么处理"在 2D/3D 都只有立场没有对照。
10. **遮挡/重现的定量协议**：9 篇均无遮挡时长分箱 AP（对比：radar-camera 侧 SGDet3D++ 已有投影遮挡分箱先例）。弱观测分层评估在本方向 9 篇中完全缺位——R4Det 的分层协议（B 报告 3.3-5）在这个文献组合里反而是超出文献的验收标准。

---

## 附：与 B 报告（docs/agent_reports_20261109/B_external_survey.md）的出入清单

| # | 事项 | B 报告记载 | 本次核验 | 影响 |
|---|---|---|---|---|
| 1 | MUTR3D 代码 | "无官方" | 存在官方 repo a1600012888/MUTR3D（207★,MIT,pushed 2022-11） | 可复核实现 |
| 2 | MOTRv2 代码 | megvii-research/MOTR | 官方为 megvii-research/MOTRv2（488★,NOASSERTION license） | 引用指针修正 |
| 3 | MUTR3D venue | CVPRW22 | 论文 HTML 未标 venue;常引口径 CVPRW 2023;arXiv v1 2022-05 | 两者均未独立核实,如实标注 |
| 4 | DORT venue | CoRL23 | 论文 HTML 未标 venue,未独立核实;repo 指针正确（SmartBot-PJLab/DORT 重定向至 InternRobotics/DORT） | 如实标注 |
| 5 | MOTR license | 未注明 | LICENSE 文件为 MIT | 补充 |
| 6 | Sparse4Dv2 detach/decay 行号 | instance_bank.py:182-184 / 182-190 | detach L182-184 ✓;decay-max 实际 L189-191;decay=0.6 在 L35 | ≤2 行微差,以本次为准 |
| 7 | StreamPETR detach 行号 | streampetr_head.py:363（另处写 L362-365） | rec_memory detach 恰在 L363;topk L360;FIFO L367 | 一致 |
| 8 | Sparse4Dv3 QE 增益 | "+0.8 mAP" | 论文正文写 0.8,Table 5 实算 0.469-0.462=+0.7;另补:centerness 单用恶化 mAOE 0.454→0.517（B 报告未提） | 引用时写 +0.7~0.8 |
| 9 | DINO DN 饱和 | "≤100 显著增益后饱和"（无表号无数值） | Table 7 全曲线:45.1(no DN)→46.0(10)→46.7(50)→47.4(100)→47.4(200)→47.6(1000)→47.9(100 CDN) | 数值补全 |
| 10 | 未覆盖细节 | — | MUTR3D"梯度跨帧全通"（§4.6）、MOTRv2 官方 repo、DINO LFT 命名谱系（look forward once→twice）、DORT Table 8/9（补充材料消融） | 本轮新增,对 R4Det 梯度设计有直接价值 |

## 附：核验覆盖率统计

- 9 篇论文 HTML 全部从 arxiv.org 官方 HTML 版下载并逐节阅读（含 4 篇的 appendix/supplementary）。
- 写入三份文件的**表格数字约 150 个，全部本次亲验**（逐表抄录，标注表号）；无一个数字仅转抄自 B 报告。
- arXiv ID：9/9 经 arXiv API 双核实（含版本号：2303.11926v2 / 2305.14018v2 / 2311.11722v1 / 2303.16628v2 / 2105.03247v4 / 2205.00613v1 / 2211.09791v2 / 2010.04159v4 / 2203.03605v4）。
- 代码：实读 4 份文件（StreamPETR streampetr_head.py 1038 行、Sparse4D instance_bank.py 199 行、MOTR models/motr.py 718 行、DINO deformable_transformer.py 1068 行 + dn_components.py）；DORT/Sparse4Dv3/MUTR3D/Deformable DETR 官方代码未读（仓库无可运行代码或时间盒限制），卡片中如实标注"未读"。
- 未能核验项：DORT 与 MUTR3D 的正式 venue（论文 HTML 无标注）；MOTRv2 license 具体条款（GitHub 识别为 NOASSERTION，README 无说明）；Sparse4Dv3 官方代码（未放出）。
