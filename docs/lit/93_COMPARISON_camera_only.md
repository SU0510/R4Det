# 93 比较段 — camera-only 时序 3D 检测：四问 + 对 radar-camera 项目的迁移边界

- 依据：`docs/lit/06_camera_only_temporal.md` 的 10 篇卡片（BEVDet4D / BEVFormer / BEVFormer v2 / DfM / BEVStereo / SOLOFusion / PETRv2 / StreamPETR / SparseBEV / TiG-BEV），所有数字均于本轮从原论文 PDF 逐表核验（表号随文标注）；radar-camera 侧对照数据（CRT-Fusion / Horizon3D / 4DR360 / OnlineBEV 等）来自 B 报告（`docs/agent_reports_20261109/B_external_survey.md`）的核验记录，本文件引用时显式标注"B 报告"，未在本轮亲验。
- 用途：为 R4Det（radar-camera + RSSM/SGCB/CBM）论证 radar 通道的差异化空间时，提供"纯视觉时序到底做到了什么、哪里失效"的证据基础。

---

## 一问：camera-only 时序方法有没有共同忽略的问题？

**1. 动目标与静态场景的处理严重不对称，且无人把"运动不确定性"引入对齐决策。**
整条谱系的时序增益物理来源是 ego-motion（静态场景结构的多视点观测）：SOLOFusion 的理论框架（localization potential 随 ego 平移增大，§4）只覆盖静态结构；其 16 帧长时序增益在动目标上只有 mAVE 间接受益（Table 4：mAP 0.307→0.377 的同时 mAVE 1.148→0.307，作者归因"observing dynamic objects for longer"）。失效面证据链：BEVStereo Table 3 显示朴素 MVS 在动目标上的 recall 比单帧还差（27.67 vs 28.32 @TH=0.5）；DfM §3.3 从几何上论证动目标破坏匹配（Fig.5 权重图实证）；StreamPETR Fig.5 承认动目标 mAP 在时序建模后仍大幅落后静态。而对动目标的运动补偿，全谱系只有三种处理：隐式 attention offset（BEVFormer Table 8 #3→#4 +0.4 NDS）、坐标级显式变换（PETRv2 Table 5 CA +2.1 NDS、mAVE 0.605→0.429）、query 速度外推（SparseBEV Table 5 ego+目标对齐 55.6 vs 仅 ego 54.2）——**全部是速度的点估计 + 固定规则，没有一篇把"速度估计的可信度"作为对齐是否采信的输入**。这与本项目 CBM 的概率 belief 主张直接相邻（见 93 文件第五节）。

**2. 记忆准入偏差无人量化。**StreamPETR 按分类分数 top-256 准入记忆（代码 `streampetr_head.py` L360），意味着低分目标（远处小物体、弱观测目标）系统性进不了记忆——与其自报的"30m 外大量 FP"失败案例（Fig.6）互为因果，但论文没有评估"被记忆排除的目标"的误差分布。整条谱系没有一篇给出"记忆准入策略 × 弱观测分层"的交叉消融。B 报告 radar-camera 侧唯一的同类证据是 Horizon3D 的 FPS vs top-K vs random 采样对照（21.3/21.1/20.7 mAP，Table 7，B 报告引用），同样未做弱观测分层。

**3. ego-pose 被当作免费且精确的输入。**除 DfM 的 pose-free 变体（Table 5：Euler→四元数→重投影自监督，3D AP 20.16→26.65）外，全部方法直接用数据集位姿做对齐；SparseBEV 用消融暴露了这个依赖的量级——去掉 ego 对齐 **-10 NDS**（Table 5：44.4→54.2），并把"实际 IMU 位姿不可靠"列为第一局限。SOLOFusion 用 16 帧（8s）历史做长时序对齐，位姿误差会随窗口累积，论文未量化该敏感性。换位思考：这些方法声称的"时序增益"全部以"位姿误差为零"为前提，没有任何一篇报告增益对位姿噪声的衰减曲线。

**4. 跨帧梯度截断是全领域默认，但从未被消融。**camera-only 的成功实现全部切断跨帧梯度：StreamPETR 记忆五元组 detach（代码 L362-365）、BEVFormer 训练前 3 帧递归生成 BEV"requires no gradients"（§3.6）、SparseBEV 速度 detach 后用于 warp（代码 `sparsebev_transformer.py` L289）。没有一篇论文验证"让梯度穿过历史"是否有害——这个对 RSSM 训练协议至关重要的问题（本项目三次实验的死梯度处境）在 camera-only 谱系里是"未经辩论的共识"而非"被验证的设计"。

**5. 评估几乎全部依赖整体 NDS/mAP。**时序组件的收益分解（动/静、可见性、天气、传感器故障）只有零散三处：BEVFormer Fig.3 可见性分箱、BEVStereo Table 3/5 动静与静止自车分箱、PETRv2 Table 6/7 故障注入。没有任何一篇提供统一的分层协议，跨论文比较基本不可行（各篇消融基线强度还不同，TiG-BEV Table 2 显示弱基线下增益放大 3 倍）。

---

## 二问：camera-only 时序在哪些条件下容易失效（附出处）？

| 条件 | 证据（数字 + 表号） | 出处 |
|---|---|---|
| **静止自车**（>10% 帧） | 朴素 MVS 在静止自车帧上比单帧差：31.55/43.21 vs BEVDepth 32.73/44.14（mAP/NDS） | BEVStereo Table 5 |
| **动目标**（~25% 物体） | 朴素 MVS 动目标 recall 27.67 < 单帧 28.32（TH=0.5）；时序立体仍只 29.79 | BEVStereo Table 3 |
| **弱纹理/低结构区** | 立体匹配权重自动降低；前景深度误差中位数 mono 5.86m / stereo 3.33m / hybrid 2.60m | DfM §3.3 + Fig.5/6 |
| **短基线 + 近光心** | 时序基线由 ΔD 与离光心距离共同决定，近处物体匹配差；用第 3 前帧（更长基线）3D Easy 24.09→25.19 后饱和 | DfM §3.2 + Table 4 |
| **时间戳延迟** | 相机延迟 1T(≈0.083s) mAP -3.19；3T -9.17（36.89→30.91） | PETRv2 Table 7 |
| **外参旋转噪声** | R_max=8° 时 mAP -4.12/NDS -2.85；FPE 缓解至 -3.42/-2.85 量级；**时序本身不带来鲁棒性增益**（作者原话） | PETRv2 Table 6 |
| **相机丢失** | 丢后相机 -13.19 mAP（FOV 120° 无冗余）；丢前相机 -5.05 | PETRv2 Fig.6 |
| **ego 位姿不可靠** | 去掉 ego 对齐 -10 NDS（44.4→54.2）；作者列为一号局限 | SparseBEV Table 5 |
| **长时序窗口饱和/回退** | dense recurrent 4 帧饱和（NDS 0.517 不再涨，BEVFormer Table 7）；cost volume 41 帧回落（0.477→0.367 mAP，可见区域重叠消失，SOLOFusion Table 4）；DfM 3 帧前帧饱和（Table 4） | BEVFormer/SOLOFusion/DfM |
| **运动模糊 / 低光** | camera-only 本轮 10 篇均未直接量化（BEVStereo 仅报整体深度指标）；B 报告记录 OnlineBEV（2507.08644）motion blur 下 SOLOFusion -10.5 mAP、OnlineBEV 自身 -4.8 mAP（B 报告核验，本轮未亲验） | 06 文件已标注；B 报告 §1.1 |

**正向补偿条件（对称面）**：时序对遮挡目标增益最大——BEVFormer 按可见性分箱，0-40% 可见性子集的 recall 增益最大（Fig.3）；SOLOFusion 长时序使 mAVE -73%（1.148→0.307，Table 4）。即"camera 时序的适用域 = 静态场景 + 遮挡复活 + 速度平滑"，其失效域 = 动目标几何 + 传感器链路故障 + 位姿误差。这个边界正是 radar 通道的差异化叙事应立账的位置。

---

## 三问：各路线（dense BEV 对齐 / cost volume / query 传播 / 立体匹配）可互相借鉴什么？

**1. dense BEV 对齐 ← query 传播。**BEVDet4D/BEVFormer 的载体是整幅 BEV 特征，只能 ego 对齐、动目标靠 attention 隐式学（BEVFormer Table 8：offset 来源从"仅 query"改为"query+历史特征"才 +0.4 NDS）；StreamPETR 的五元组记忆（结构化中心+速度+位姿+时间戳，Algorithm 1）证明"把对齐责任限制在结构化通道"更省且更准（Table 8：query 记忆 0.395/0.496 @27.1FPS vs 透视记忆 0.361/0.459 @18.9FPS）。dense 路线可直接吸收：(a) MLN 式运动条件化（Table 6：隐式 ego 编码 +2.0 mAP，显式 MC 无效）；(b) 对齐作用于 reference point/坐标而非特征（PETRv2 CA、Sparse4D anchor 投影同构）。

**2. cost volume（SOLOFusion）← 立体匹配（BEVStereo/DfM）。**SOLOFusion 的短时序模块与 BEVStereo 是同一问题的两种解：前者 Gaussian-Spaced Top-k（单目先验引导 + 邻域降权探索，Table 5：0.670 vs 均匀 7 假设无增益 0.727），后者 (μ,σ) 参数演化（Table 7：迭代 3 次 43.9→45.3 NDS）。可交换处：BEVStereo 的失效场景（静止自车）恰好是 SOLOFusion 长历史的强项（长历史靠 ego 多视点而非帧间匹配，静止自车下 BEV 仍有视差假设不成立但特征无匹配破坏）——两流组合正是 SOLOFusion Table 6 的结论（短时序 -5.2% mATE + 长时序 -7.2% mATE ≈ 互补 -12%）。DfM 的"单目补偿路径"（Table 3：Mono+Stereo 26.61 vs 单路 20.06/21.47）是 cost volume 路线的普适约束：**立体必须配先验路径**。

**3. query 传播 ← cost volume。**StreamPETR 记忆只存前景 query，场景级上下文不入记忆；SOLOFusion 的低分辨率 BEV 长记忆是天然的场景级互补。但注意反例：StreamPETR Table 8 中"透视+query 双记忆"无增益（0.402/0.503 vs 0.402/0.505）——双载体不是免费午餐，BEVFormer v2 的双头增益（Table 2：P&B 0.451 vs BEV Only 0.426）来自监督信号差异而非载体叠加。借鉴结论：双路互补的成立条件是"两路监督/信息源不同"，不是"两个都加"。

**4. 立体匹配 ← dense 对齐（对齐先于一切）。**BEVDet4D Table 3(A) 的无对齐负增益（mAVE 0.909→1.544）与 SOLOFusion Table 4 第 1 帧的"mAVE 1.148→0.456 但 mAP 几乎不动"共同说明：**对齐质量决定时序收益的上限**。DfM 把这个思想推到极致——先用理论确定"什么时候匹配根本不可行"，再决定机制（其 §3 失效条件表是全谱系唯一的设计前评估）。

**5. 跨路线通用件（可直接进 CBM 协议）**：(a) 时间间隔增广（BEVDet4D Table 3 G 行 +1.2 mAVE / 随机抽帧 BEVFormer Table 8 +0.4 NDS）；(b) 失效条件可视化作机制探针（DfM Fig.5 融合权重图、SparseBEV Fig.4 τ 分布）；(c) 分层评估拼图（BEVFormer 可见性 + BEVStereo 动静/静止自车 + PETRv2 传感器故障）——三者拼起来就是 radar-camera 分层评估协议的 camera 侧母版。

**对 R4Det 的落点**：CBM = query 传播路线的"概率化 + 候选级证据准入"升级，设计上应同时满足：五元组结构化状态（StreamPETR）、对齐作用于结构化通道（PETRv2/Sparse4D）、窗口-增益曲线标定（SOLOFusion Table 4）、失效条件分层评估（BEVStereo/PETRv2）。

---

## 四问：哪些问题缺少充分验证？

1. **记忆准入策略的因果贡献**：全谱系无"准入策略 × 弱观测分层"消融（top-K 分数 vs 空间均匀 vs 校准置信度）。camera-only 侧连单点对照都没有；radar-camera 侧仅 Horizon3D 的 FPS/top-K/random 三点对照（B 报告引用）。CBM 若主张"概率准入优于分数 top-K"，没有现成文献范式可抄，必须自建同容量对照协议（与 B 报告 §4.3"概率包必要性阶梯需自建"的结论一致）。
2. **时序增益的模态归因**：没有任何 camera-only 论文做"同等算力下时序组件 vs 传感器通道"的对照。radar-camera 项目的核心问题——"加了 radar 之后时序组件还值几个点"——文献完全空白，只能靠本项目自答。
3. **训练-测试流不一致的系统性**：StreamPETR Table 5（W/V 双口径）是唯一证据（8 帧训练后流式测试反超滑窗：40.2 vs 39.6 mAP）；间隔增广（BEVDet4D [3T,27T]）与流式部署的交互无人验证。
4. **概率/不确定性进入记忆决策**：全谱系的置信度只用于（a）检测输出校准（PETR 系 focal loss）、（b）BEVStereo σ 的搜索范围调整（无监督校准评估）。没有一篇输出校准的概率并把它作为记忆写入/替换的依据（B 报告 §5.2 已确认 radar-camera 侧同样空白）。"概率状态"在两个谱系都没有文献正例或反例——是真空白。
5. **长窗口内的动态目标状态演化**：SOLOFusion 16 帧（8s）对静态结构有效，但动目标在 8s 内的状态变化（换道、停靠、被遮挡后重现）没有任何分层评估（Table 4 只有整体指标）——恰好是 radar Doppler 可直接观测的量。
6. **传感器故障下的记忆污染与恢复**：PETRv2 的故障注入（延迟/丢相机）只测单帧行为，故障期间记忆队列被污染、故障恢复后记忆如何退化，无人研究。对实车 radar-camera 系统（传感器间歇失效常态化）这是必答题。
7. **位姿噪声敏感度**：SparseBEV 只做了 on/off 消融（-10 NDS），无人给出增益-位姿噪声曲线；SOLOFusion 的 16 帧长历史对位姿误差累积的敏感性未量化。

---

## 五（附加）：camera-only 的结论对 radar-camera 项目的迁移边界

**总原则：camera-only 谱系的结论分三类——机制形式可平移、量级数字不可平移、若干核心结论在 radar 通道反号。**

**1. "显式运动补偿无效"在 radar 通道反号。**camera-only 的共识是显式 warp 学不好：StreamPETR 显式 MC 无增益且 mAVE 变差（Table 6：0.380/0.481/0.379 vs 基线 0.378/0.483/0.354），PETRv2/BEVFormer 全部走隐式路线。原因：camera 速度是回归出来的点估计，早期误差传播。radar 有 Doppler 直接测径向速度，B 报告核验的 radar-camera 论文里显式速度 warp 全部正增益（CRT-Fusion 稀疏 cell warp、Horizon3D BEV 路 +1.4 mAP、4DR360 Doppler 修正 +0.51 mAP，均见 B 报告）。**项目含义：camera 通道保持隐式条件化（MLN 式），radar 通道允许显式 Doppler warp；两者不要共用同一套对齐机制。**

**2. "mAVE 依赖时序"对 radar 通道价值有限。**camera-only 的 mAVE 从 0.9~1.4 降到 0.25~0.35 全靠时序（BEVDet4D Table 3 C 行 0.909→0.479；SOLOFusion Table 4；StreamPETR Table 7）。radar 的径向速度是直接测量，不需要这套技巧；radar 侧的真问题是把径向分量解成完整 2D 速度（B 报告：Sparse4D-Radar VCS 速度一致性采样）。**迁移时不要把 camera mAVE 优化技巧当作 radar 系统的收益来源。**

**3. SOLOFusion 的"长时序 = ego 多视点立体"理论对 radar 通道不适用。**该理论的全部价值建立在"深度不可直接观测、需多视点三角化"上（§4）；radar 单帧直接测距，无深度病态。radar 通道的长时序价值在别处：遮挡目标状态保持、低速/静止场景的多帧积累、径向速度的时间平滑。**为 radar 定义"可观测性"指标时不能照抄 localization potential**（后者是图像梯度量），应换成径向可观测性/点迹连续性量。

**4. "深度是 camera 检测的瓶颈"不等于"radar 能直接替代深度通道"。**DfM 量化了 camera 深度差距（mono-video 20.22 vs 双目 64.7 AP moderate，§6.1）；radar 直接测距看似补这个短板，但 radar 无高度分辨率、回波稀疏多径（项目语境），垂直定位与高度相关量（mAOE/mATE 的高度分量）仍必须由 camera 承担。BEVDet4D 式 2D BEV 平面对齐对 radar 反而是"正确的对齐维度"（高度本就不在 radar 观测里）。**camera 时序谱系的"深度监督/立体匹配"整套机制不能平移到 radar，但其机制形式（相对化监督 DfM inner-depth、候选自适应范围 BEVStereo σ、先验引导采样 SOLOFusion Top-k）可以。**

**5. 记忆容量的数字不可平移，但"载体决定容量曲线"的规律可以。**camera-only 内部：query 传播 2 帧饱和（StreamPETR Table 7）、dense recurrent 4 帧饱和（BEVFormer Table 7）、cost volume 16 帧才饱和且 41 帧回退（SOLOFusion Table 4）——同一模态内三种载体给出三条容量曲线。迁移到 radar-camera：容量曲线必须按 R4Det 自己的载体重测，不能引用任何 camera-only 数字设定 CBM 记忆深度；唯一可平移的是"必须画这条曲线 + 找到回退点"这个方法论。

**6. 鲁棒性叙事反转为 radar 的立账点。**camera-only 时序的全部增益都在"相机可用"条件下成立；其失效域（PETRv2 延迟 -3.19 mAP/丢后相机 -13.19 mAP、外参噪声 -4.12 mAP；B 报告：motion blur 下 SOLOFusion -10.5 mAP）恰是 radar 的可用域（无曝光、全天候、不依赖外参投影链路）。**radar 通道的增量主张应在 camera 失效分层上立账**（夜间/雨雾/逆光/相机故障），并把 PETRv2 的故障注入协议（Table 6/7）扩展为"故障期间记忆行为"的评估模板（93 文件四问第 6 条的空白）。

**7. 对 RSSM/CBM 具体主张的三个校准**：
- (a) camera-only 全领域"前向状态携带 + 梯度截断"（StreamPETR detach、BEVFormer 无梯度递归、SparseBEV 速度 detach）意味着 RSSM 若跨帧回传梯度，是在做全谱系都没做的事——要么明确限定窗口并消融，要么按共识截断（与 B 报告 §4.1 一致）。
- (b) "概率 belief 进记忆决策"在 camera-only 与 radar-camera 两个谱系均无正例反例（93 文件四问第 4 条）——CBM 的对照不是文献方法，而是自己构造的确定性阶梯（分数 top-K、硬阈值替换、DVC 式保守替换，B 报告 §2-P6）。
- (c) camera-only 的动目标短板（BEVStereo Table 3、StreamPETR Fig.5）+ 速度不确定性未建模（93 文件一问第 1 条）是 CBM 概率机制的预期差异化空间——但必须先在同容量确定性对照上赢，才轮到概率主张（B 报告 §5.3 的证据契约）。

---

## 本轮边界声明

- 本文所有 camera-only 数字出自 06 文件卡片（本轮 PDF 亲验）；radar-camera 侧数字仅 B 报告引用处出现（显式标注，本轮未亲验）。
- 低光/运动模糊条件在 camera-only 本轮 10 篇中均未直接量化，相关证据依赖 B 报告的 OnlineBEV 记录，已标注"本轮未亲验"。
- 待扩展论文（MambaDETR 2411.13628 等）见 06 文件尾部清单。
