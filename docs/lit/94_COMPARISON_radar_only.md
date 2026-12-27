# 94 · radar-only 谱系比较段（四问 + 迁移边界）

配套文件：`docs/lit/07_radar_only.md`（逐篇卡片，所有数字的出处/表号在那里）。本文件只做横向比较，引用格式：<简称>(表号)。所有数字均已核验（07 文件"核验状态"列），二手/未核验项单独标注。
对照背景：B 报告 = `docs/agent_reports_20261109/B_external_survey.md`（radar-camera 时序主线）。

---

## 问题 1：radar-only 方法有没有共同忽略的问题？

**(a) Doppler 几乎被系统性浪费——最一致的整体性盲区。** 逐篇对账：
- K-Radar 官方基线 RTNH/RTN 在预处理里**直接把 Doppler 维取均值丢弃**（07 卡 3，§3.4）；RadarFormer 弃 Doppler（CRUW RA-only）；RODNet 两版全流程无 Doppler FFT；TRL 用的 RADIATE 硬件根本没有 Doppler；TransRAD 把 Doppler 维最近邻插值当 z 回归通道（信息膨胀无新信息）；RECORD 吃 RD 但只做检测不回归速度；SMURF 把 Doppler 放进 KDE 核但定位为辅助特征（Table I 显示 pillar-only 48.04 → 加 KDE +2.93，Doppler 的独立贡献未拆出）。
- **没有任何一篇对"动态目标 Doppler 模糊/速度折叠"做机制级处理**；综述 2306.04242 把 Doppler 当优势叙述（§V-A ego 速度/运动补偿），全篇无 Doppler ambiguity 讨论（07 卡 10）。
- 对照 B 报告 P4-4：Doppler 的价值兑现位置其实在 radar-camera 的"监督/门控"里（Horizon3D 双路速度补偿 BEV 路 +1.4 mAP、4DR360 Doppler 修正 +0.51、SGDet3D++ DVC）——radar-only 文献里同样的 Doppler 没有被这样用。结论：**"Doppler 在候选级证据准入中的角色"在 radar-only 与 radar-camera 两条文献线里都没被做透，radar-only 侧尤其空白**。

**(b) 高度轴被一次性收费、从不持续建模。** K-Radar Table 3 证明高度值 +7.32 AP3D / +7.72 APBEV（RTNH 47.44 vs RTN 40.12）——但它只是一次"有无"对照；此后没有任何 radar-only 工作对高度不确定性建模（无概率 z、无高度分箱消融）。heatmap 系（RODNet/RadarFormer/TransRAD 的 RA 平面）干脆整体放弃高度；pillar 系（SMURF/RadarNeXt）把 z 压进特征但不显式处理俯仰不确定性。R4Det 的 c3_height_binning 线在 radar-only 文献里没有先例占位——既是风险（无范式可抄）也是空白。

**(c) 多径/ghost 目标只有现象描述、没有机制解法。** TRL 自述"ghost objects：框内一团反射被视作虚影"（07 卡 6）；综述指出"大量点分布在地面以下"（IV-A2）；RECORD 建议只用单视角回避 RAD 立方的旁瓣（07 卡 5）；K-Radar 仓库把旁瓣问题推给"两阶段预处理 + 旁瓣指示"（readme，信号级）。所有解法停在信号预处理或数据清洗，**没有一篇在候选/belief 级处理多径回波的"证据重复计数"问题**——这正是 CBM 概率记忆天然覆盖而确定性门控难覆盖的场景（同源回波在 belief 级应共享证据而非叠加）。

**(d) 静止/动态目标不分证据源。** RadarNeXt 自认静止目标弱（future work）；RECORD 在 10Hz 低帧率下循环层学不动动态（CARRADA）；TRL 靠两帧注意力隐式吸收运动。没有任何工作对静止/动态目标分别设计证据准入或记忆策略。

## 问题 2：在哪些条件下容易失效（注明出处）？

1. **雨夹雪/大雪是 radar 的优势区而非风险区**：K-Radar Table 4——PointPillars-LiDAR APBEV 在 sleet 23.1 / heavy snow 30.8（vs normal 56.6），掉 33.5/25.8 点；RTNH 60.3/56.6，不掉反稳。**风险方向相反：rain 才是 radar 自己掉点最多的天气**（RTNH AP3D 49.9→42.0，-7.9）——"radar 全天气无敌"是过度声明，论文明说"不主张 4D Radar 总是优于 LiDAR"（§4.3）。
2. **远距离 + 低角分辨率**：TRL"远目标回波淹没在静态杂波"（07 卡 6 局限）；综述"角分辨率远劣于 LiDAR"（IV-A2）；量化上限：VoD radar-only 最高 47.0 vs 64 线 LiDAR 62.1 mAP（综述 Table II/IV-A1）。
3. **近距离目标合并与大目标分裂**（RODNet WACV §6.4）：RAMap 上两行人图案交叉合并为单检出、大巴/火车分裂为多检出。
4. **类间混淆与类不平衡**：TRL 干脆不区分类别（RADIATE）；TransRAD 上 plain transformer 在类不平衡下难收敛（T-RODNet 22.57 / RadarFormer 38.09 AP0.3，Table I）；TransRAD 需要逆频率类权重 + LA-NMS 才稳。
5. **低帧率 + 状态记忆**：RECORD 在 CARRADA 10Hz 下 MV online 变体训不动（07 卡 5 局限）——循环状态的收益对帧率敏感，这与 B 报告 P2"状态携带依赖短 Δt 隐式对齐"一致。
6. **背景密度欺骗密度机制**：SMURF 自述 KDE 对树冠等背景密点无效（07 卡 7）；KDE-only 崩至 26.97/12.27（Table I）。
7. **复现性**：RadarFormer 实测 RODNet 官方模型在其划分上 77.40→72.32（Table 1 RODNet* 行）——radar-only 数字横向可比性差，是所有"对比失效"的元风险。

## 问题 3：各路线可互相借鉴什么？

按 07 文件的四条路线对账：

| 路线 | 代表（关键数字） | 可输出的机制件 |
|---|---|---|
| heatmap CNN（range-image 系） | RODNet 83.76 AP（WACV T1）；RadarFormer 77.18 AP @1/10 参数（T1）；TransRAD 61.90 AP0.3（T1） | OLS/L-NMS 距离缩放容忍（s·κ）；多核时序 inception；Manhattan 衰减注意力先验（MaSA）；Doppler-as-z-channel；LA-NMS 跨类抑制 |
| 候选级跨帧注意力 | TRL +5.31/+5.21/+3.72（mAP@0.3/0.5/0.7，T1 消融），K=8 | top-K 候选预算 + masked cross-frame attention；positional encoding 只进 q/k 不进 v |
| 循环状态 | RECORD online 73.5 AP vs no-lstm-single 59.5（T1，+10.3）；ConvGRU 69.7≈bottleneck LSTM 69.8（TII）；skip concat 69.8 vs add 64.4（TIII，+5.4） | bottleneck LSTM 效率形态；隐状态经 skip concat 回注解码器；buffer/online 双训练制度（12 帧 reset vs 32 帧不重置） |
| 点云/pillar + 密度/体素 | SMURF 50.97 mAP3D VoD（TII），KDE +2.93（TI）；K-Radar RTNH 高度 +7.32（T3）；RadarNeXt DCNv3 单点④ 50.48 vs 多点①②④ 46.96（TIII） | KDE 密度辅助通道（必须挂 pillar）；top-10% 功率稀疏化；Rep-DWC 重参数化；DCNv3 单点注入 |

三个最有迁移价值的"跨路线"组合洞察：
1. **TRL 的候选注意力与 RECORD 的循环状态从未被同时使用**——文献里"实例级时序"（TRL/StreamPETR 系）与"循环状态"（RECORD）是两个互不引用的社区；R4Det 的 SGCB（候选级）+ CBM（候选级记忆）恰好落在两者交集，交集处无文献正例也无反例（与 B 报告 §5.2-1 的空白判断一致并延伸到 radar-only）。
2. **辅助证据必须挂在结构化载体上**——radar-only 自己的负例链：SMURF KDE-only 26.97 崩（TI）↔ RadarNeXt 多点 DCNv3 46.96 劣化（TIII）↔ RECORD skip add 64.4（TIII），与 B 报告 3.2 负增益清单（CRT-Fusion camera-only 负增益、Sparse4D-Radar AMG -0.31）同构。可提炼成一条可写进论文的设计律：**辅助机制（密度/对齐/门控）只有单点注入 + 结构化宿主时才为正**。
3. **门控类型不重要、状态回注方式重要**——RECORD Table II/III：ConvGRU 69.7 ≈ bottleneck LSTM 69.8（差 0.1）而 concat/add 差 5.4。对 R4Det 直接含义：不要再花预算在 RSSM 门控变体上；SGCB 读出路径的 concat/add 选择优先级更高。

## 问题 4：哪些问题缺少充分验证？

1. **无同容量记忆对照**：B 报告 3.3-4 已把"同容量对照"（SGDet3D++ 600-slot）列为 2026 radar-camera 的标准动作；radar-only 全分支**没有一篇**做过"固定状态容量、开关机制"的对照——RECORD 的 online vs buffer（T1：72.8→73.5）改的是训练制度不是容量，不构成同容量对照。CBM 的概率记忆主张在这个证据环境下无现成范式可抄，需自建（与 reset 文档 §6 预注册一致）。
2. **无梯度处理讨论**：RECORD 未讨论 BPTT 截断（只有 buffer 12 帧重置）；radar-camera 侧的"每帧 detach"共识（B 报告 P2 三处代码证据）在 radar-only 文献里没有对应物——循环状态如何训练这个最基础的工程决策在 radar-only 里是无据可依的。
3. **Doppler ambiguity / 多径零机制级验证**（问题 1a/1c）：全部停在现象描述。
4. **天气分层的口径太松**：K-Radar 是唯一分天气的 radar-only 评测，但单类（sedan）、11 epochs、IoU>0.3（Table 3/4 口径）——"radar 全天气"结论的证据强度被口径削弱；无任何 radar-only 工作报 KITTI 式 moderate 口径。
5. **无不确定性/校准评估**：全分支没有一篇报校准（ECE/NLL）或概率输出质量；RadarNeXt 的"reliable"明指精度鲁棒而非校准（07 卡 8）。概率状态机制的主张因此完全没有文献对照物——空白真实但意味着验收标准也要自建。
6. **跨数据集零验证**：除综述提及 K-Radar 预训练讨论（Appendix G，未深读），无 radar-only 工作做跨数据集泛化；叠加 RadarFormer 的复现性证据（问题 2-7），radar-only 的"方法增益"普遍缺独立的第二次测量。

## radar-only 机制对 radar-camera 融合项目的迁移边界（与 B 报告 §1/P5 对表）

先给判据：一个 radar-only 机制"依赖无相机假设"的程度，取决于它补偿的是什么。radar-only 的三大补偿对象：观测稀疏（密度机制）、无语义（信号级重建语义）、无速度/无对齐（时序机制）。相机在场时三者分别被 BEV 特征、语义流、Doppler+图像运动补掉，但**补偿的载体不同**，迁移边界逐条：

1. **信号级密度/功率机制：可迁移（与相机无关）。** K-Radar top-10% 功率稀疏化 + 两阶段预处理 + 旁瓣指示（07 卡 3）、SMURF KDE 挂 pillar（+2.93，TI）、RODNet OLS/L-NMS（07 卡 1）都是"雷达物理 → 证据质量"的机制，相机不提供替代物。B 报告 P5 的 SGDet3D++ AGR（box 门把目标回波纯度 29.95%→58.87%）正是这条线在融合栈的成功实例。**这是 radar-only 对 R4Det 最安全的迁移区。**
2. **循环状态补偿观测稀疏：迁移有条件，且载体必须换。** RECORD 的收益（+10.3 AP over no-lstm-single）建立在"单张 RA 图信息量极小"上；B 报告 §1.1-4 已证 dense 循环在 camera-only 上负增益（CRT-Fusion NDS 47.4→46.9）。雷达支路在融合栈中的观测仍稀疏，因此**候选级/稀疏载体的状态携带**（而非 RECORD 的全空间卷积隐状态）才是可迁移形态——这正是 CBM 的设计位置，文献空白（问题 4-1）依然成立。附加警告：RECORD 的 skip concat 结论（+5.4）是 RA 图口径，换载体后需重验。
3. **时序机制的速度前提：radar-only 经验对"速度低置信 fallback"有用。** TRL 证明无 Doppler 时候选级 attention 可以隐式对齐（+5.31，T1）；B 报告 P4 谱系显示有 Doppler 时显式 warp 更优（Horizon3D +1.4）。合成结论：**对齐算子应按速度证据置信度切换**——高置信走 Doppler warp（P4-4），低置信走 TRL 式隐式 attention。这是 radar-only 文献独有的、融合文献没有系统化的经验。
4. **语义从信号重建：不可迁移。** TransRAD 的 RAD 立方路线（256³ 输入、Doppler-as-z）价值在"无相机时从信号重建语义"；融合栈中相机直接给语义，此路线只剩 MaSA 衰减先验与 LA-NMS 可搬（07 卡 9）。
5. **被融合文献证伪/归零的 radar-only 直觉（对表 B 报告）**：
   - "多帧直接堆 = 免费"：RODNet 3D 卷积堆帧在 RA 图上成立，但 camera 侧 BEVDet4D 无对齐拼接是负增益（NDS -1.6，B 报告 3.2）；融合栈中 radar 分支的多帧堆叠同样必须过运动对齐。
   - "radar-only 能打平 radar-camera"：SMURF 50.97 vs RCFusion 49.65（SMURF TIV）只在 VoD 成立、TJ4D 反输 0.86——不能当作"相机无用"的证据，只能当作"该融合实现弱"的证据。
   - "密度场独立可用"：KDE-only 26.97（SMURF TI）↔ B 报告 P5"AMG 无干净几何前提 -0.31"——两模态同律。
   - "效率即收益"：RadarNeXt 的 67-84 FPS 在融合栈无意义（瓶颈在相机编码器）。
6. **R4Det 的差异化位置（radar-only 视角补强）**：radar-only 分支确认——(a) 候选级记忆 × 循环状态的交集无文献（问题 3-1）；(b) 多径/ghost 的 belief 级处理无文献（问题 1c）；(c) 概率/校准输出无文献（问题 4-5）。三者与 B 报告 §5.2 的空白判断互相独立地指向同一结论：**CBM 的"候选级概率 belief 记忆 + radar 证据准入"在两条文献线上都无占位者，但必须以 radar-only 分支缺失的三种验收形态（同容量对照、机制统计量、分层评估）自证**。

---

## 本文件核验声明

全部数字出自 07 文件对应卡片的核验来源（arXiv HTML 表格逐行抄录 / v4 PDF 逐页抽取 / 官方仓库实读）；二手数字仅"综述 Table II 的 RadarMFNet 42.61"一处，已标注。与 B 报告无数字冲突（B 报告未覆盖 radar-only 分支）；任务书与文献的出入（4 个 ID、KVAN、RRE/RRF、PF-RadarNet）全部记录在 07 文件"选篇说明"。
