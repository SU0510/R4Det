# 几何修复一个月作战计划（2026-10-26 → 2026-11-25）

> 目的：把 2026-10-25 的诊断证据变成一个月可独立执行的实验序列。
> 预算假设：三卡（GPU5/6/7）每天一个 24e 正式 run（~14–15h）≈ 30 个；
> 单卡（GPU4，仅空闲时）每天可并行一个 12e screen（GA=6 保持等效 batch 12）。
> 本文档自足：每个条目都有假设、实现位置、门、预期、验证命令。

---

## 0. 弹药库：已确立的事实（所有决策的依据）

### 0.1 Oracle 上限（官方评估器实测，N3 BPTT0 ep18 = 41.3955 起）

| 干预 | ΔOverall | 分解 |
|---|---:|---|
| 近失带（IoU 0.25–0.5）全修 | **+4.14** | Car +8.79、Truck +7.79、Ped/Cyc ≈0（它们 @0.25 已计分） |
| miss 带（<0.25，有 pred）全修 | **+2.21** | Ped +3.72、Cyc +2.97、Car +1.97、Truck +0.19 |
| 合计 | **+5.92**（→47.31） | Car 53.8→62.7、Truck 32.5→40.5、Ped 29.1→32.8、Cyc 50.3→53.3 |
| 分量：BEV 中心 | +2.03 | Car +5.96、Truck +2.16 |
| 分量：高度 y | +1.53 | Car +5.56、Truck +0.56 |
| 分量：尺寸 | +1.41 | Car +3.09、Truck +2.81 |
| 分量：深度 z | +1.33 | Car +3.91、Truck +1.40 |
| 分量：朝向 | +0.31 | 全类 ~0（朝向不是瓶颈） |

### 0.2 逐类误差签名（统一约定后的近失带逐对统计）

- **Car**：BEV 中心误差中位 0.58 m、深度 0.47 m、高度 0.21 m；尺寸误差仅 8%、yaw 6.4°。
- **Truck**：中心 1.81 m + 尺寸误差 30%（双约束）；yaw 5.3°。
- **Ped**：位置极准（0.12 m）但尺寸差 25%；miss 带 450 个（moderate）是主要池。
- **Cyc**：高度误差 0.30 m 是最大分量（height-fix 救 69%）；尺寸 8.6%。
- 近失带框的**分数普遍低**（Car near 中位 0.183 vs TP 0.892）→ 几何修好后排序可能成为下一个约束。
- Ped 3D@0.5 ≈ 0.2、BEV@0.5 = 1.1（全历史如此）→ Ped 严格口径结构性死亡，不值得专攻。

### 0.3 关键代码事实

- **assigner pos_iou_thr=0.35、min_pos_iou=0.2**（motion_align_rssm_det3d_N4 配置 §267–297）——正样本定义本身允许近失级锚框，B 簇的直接靶子。
- `code_weights = [2.0, 2.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0]`（8 码；先确认 bbox_coder 顺序再改）。
- 头回归：SmoothL1（encoded 空间，w=2.0，diff_rad_by_sin=True）+ `loss_bbox3d` 槽位（decoded 空间、预测带梯度、目标 detach）——Arm1 已占用。
- LSS lifting 后高度维取均值（docs 方向 3 记载，`R4Det.py` 搜索 `mean` 于 view transformer 输出处）→ C3 结构靶点。
- `conv_iou` 分支已存在（per-anchor sigmoid，现状是 xy-centerness 语义、不进推理分数）。
- 可微 IoU 核：`mmdet3d/models/losses/rotated_iou_loss_lidar.py`（**必须 yaw 取反**，未修正时与评估器几何差 max 0.69——dense-head G 栽过）。
- 深度网络雷达开关：`grep -rn use_radar_depth mmdet3d/`（GeometryDepth 系）。

### 0.4 已证伪/低杠杆（不要再花 GPU）

BPTT1、seq_len 扫描（N2/N3/N4 全试过）、SWA/权重平均、冻结权重上的 readout α/β 缩放、
Q-only 排序头（修复后 producer 上只剩 +0.45）、prior 预测监督（臂 P）、BalancedPredictive
RSSM v1/v2、MCI 全家、box-query v1 冻结 reader、Truck 尺寸-only 修复（冻结源上）、
dense-head G（锚框变更主导）、朝向专项（oracle +0.31）。
**教训汇总**：排序类改动 ≤+0.5；冻结权重上的改动一律无效；任何"换新起点重训"才有戏。

### 0.5 测量纪律（每天都要用）

- 双口径：ep12–16 与 ep12–18 均值 + 全轮峰值 + best saved，四个数永远一起报。
- 同 seed 配对 |Δ|≥1.0 且双口径同号才可判；逐类 ≥2 AP；跨 seed ≥1.35。
- 评估零噪声（±0.005 内复现），所有逐轮波动是训练动态。
- **离线探针铁律**：`use_old_version()` 必须在任何 mmdet3d import 之前（否则评估器静默降级
  −2.4 AP 且框标签约定改变——2026-10-25 两次踩中）。
- 单卡/三卡严禁混比；单卡 12e screen 用 GA=6 保持等效 batch 12，只作机制门/自比。

### 0.6 标准探针命令（机制验收标配）

```bash
# 1) 全量预测导出（2040 帧，GPU4/空闲卡，~7 min）
bash 仿照 /data/lurui/work_dirs/n3_prefix_bptt0_postfix_eval_ep12_14_16_20_24_20261023/run_eval.sh
    （test_vod.py --eval bbox --out xxx.pkl，PYTHONPATH 指向源码快照）
# 2) 近失带审计（机制验收：near-band 对数变化）
PYTHONPATH=<snapshot> OMP_NUM_THREADS=8 python tools/nearmiss_geometry_audit.py --pred <pkl> --tag <run>
# 3) 分量 oracle（AP 上限复算）
PYTHONPATH=<snapshot> python tools/nearmiss_component_oracle.py --pred <pkl> --config <cfg> --out <pkl>
```

---

## 1. 想法总库（35 项，按簇组织）

> 每项格式：**编号 名称**（成本：F=三卡24e ｜ S=单卡12e screen ｜ Z=零训练）
> 假设 → 实现要点 → 预期（oracle 依据）→ 门。

### A 簇：损失面（直接打 +4.14 近失带池）

- **A1 加性 IoU 损失**（F，**已在跑**，2026-10-26 07:30Z 出结果）。w=1.0，
  `RotatedIoU3DLossLidar`。门见 `docs/nearmiss_geometry_arm1_prereg_20261025.md`。
- **A2 IoU 权重 2.0**（F）。若 A1 方向对但幅度小（near-band 缩了 20–40%、AP +0.5~1），
  IoU 项可能被 SmoothL1 稀释。改 `loss_weight=1.0→2.0`。预期：A1 效果×1.5。
- **A3 替换式：SmoothL1 w=2.0→0.5 + IoU 1.0**（S→F）。encoded 空间信号弱化风险大，
  先 12e screen 看 ep12 是否 ≥ 基线−1.5，过了再上三卡。上限更高（梯度全给 IoU）。
- **A4 GIoU 变体**（S→F）。当前核零重叠对零梯度；assigner 0.35 门槛会造出零重叠正样本。
  在 wrapper 里加最小外接盒惩罚项（torch 可微，~20 行）。预期：主要帮助 miss 带边缘。
- **A5 BEV-IoU + 高度分离**（S→F）。3D 核把高度耦合进 IoU，梯度可能互相拖累；
  改为 BEV rotated IoU + 独立 smooth 项 max(0,|Δy|−τ)。oracle: BEV 中心+高度合计 +3.5。
- **A6 类别条件 IoU**（S→F）。Ped/Cyc 的口径是 @0.25，逼它们到 0.5 浪费容量还可能伤
  保护类。实现：per-class loss mask（Car/Truck 1.0，Ped/Cyc 0.2）或目标 IoU 变换
  （对 Ped/Cyc 用 1−(IoU/0.5 clipped)）。A1 若保护类掉 >1 即启用。
- **A7 focal-IoU：权重 (1−IoU)^γ**（S→F）。γ=2。把梯度集中到近失带（0.25–0.5 的框
  权重是 0.9 的框的 ~6 倍）。与 A1 同实现路径，改一行权重计算。
- **A8 code_weight 定向**（F，config-only，最便宜的正交臂）。当前 [2,2,1,1,1,1,1,1]。
  依据 oracle 分量把 z（深度）和 h 提到 2.0：[2,2,2,1,1,2,1,1]（先确认码序）。
  预期：吃下 depth(+1.33)+height(+1.53) 的一部分。与 A1 正交可后续组合。
- **A9 关闭 diff_rad_by_sin**（S）。yaw 交给 IoU 项后 sin 差分可能与 IoU 的 yaw 梯度
  冲突。微调项，屏幕级验证。
- **A10 DIoU（中心距惩罚）**（S）。IoU wrapper 加归一化中心距离项（BEV 对角线归一）。
  与 A4 二选一做，预期近似。
- **A11 Car-only rotated-3D IoU**（F，2026-10-29→30 已结算，NOT RETAINED）。只给 Car 正样本
  保留 IoU 回归梯度（`class_weights=[0,0,1,0]`）；Car strict 双窗口 `+3.1783/+3.6519`，
  但 Overall `+0.7842/+0.4485`，Ped/Cyc 保护门与 near-miss `≥20%` 机制门均 FAIL。
  证据 `docs/evidence/n3_arm11_caronly_iou_seed0_stop_ep20_20261030.json`，记录 §175。

### B 簇：标签分配（为什么锚框被分成正样本却学不紧）

- **B1 提高 pos_iou_thr 0.35→0.55/0.65**（F，config-only）。现状允许近失级锚框当正样本，
  回归头在"天生放不准"的锚上浪费容量。风险：正样本变少、召回降——保护门必须盯 Ped/Cyc。
  预期：中等；与 A 簇强互补（分配更严 + IoU 损失更准可能相乘）。
- **B2 min_pos_iou 0.2→0.3 + 降 neg_iou**（S→F）。B1 的温和版。
- **B3 回归 OHEM**（S）。只对 IoU 最低的 30% 正样本算 loss_bbox3d（hard example mining，
  focal 的样本级版本）。
- **B4 每类独立 assigner 参数**（F）。assigner 已是 per-class 列表（配置里 6 组），
  Ped/Cyc 用更松阈值保召回、Car/Truck 用紧阈值——直接实现"保护类+主攻类"分离。

### C 簇：深度/高度表示（Car 深度 0.47m、Cyc 高度 0.30m 的根子）

- **C1 前景深度损失加权 ×2–3**（F，config-only）。FG-FULL 已有前景相对深度监督，
  加权即可。预期吃下 depth 分量一部分（Car +3.91 上限）。
- **C2 打开 use_radar_depth**（S→F）。雷达给车辆类米制深度。查 `grep -rn use_radar_depth
  mmdet3d/` 找开关，单独成臂。预期：Truck 深度 1.72m 误差的直接解药之一。
- **C3 高度保维：均值→分箱**（S→F，**本计划最有想象力的结构项**）。lifting 后高度取均值
  丢弃了垂直结构；改成 2–4 个高度 bin 分通道保留（改动一处 pooling + 通道数适配）。
  预期吃 height 分量（+1.53）并改善 Cyc（0.30m 高度误差）。风险：显存/速度 +10–20%。
- **C4 高度加权平均（learnable per-channel gate）**（S）。C3 的温和版：mean 改成
  可学习 softmax 权重的加权平均。改动最小。
- **C5 z 回归独立头/锚 z 加密**（S）。z 是 8 码之一；单独小头或 per-class z anchor
  偏移加密（Car z 误差不大但 height 大，优先级低，垫底用）。

### D 簇：尺寸先验（Truck 30%、Ped 25%）

- **D1 Truck 尺寸分布回归**（S→F）。Truck 尺寸方差巨大（GT 少学不动均值）；对 w/l/h 各
  预测 (μ,σ) 用 NLL 监督，推理取 μ。预期吃 Truck size 分量（+2.81 上限）。
- **D2 类内尺寸 embedding**（S→F）。回归头输入加 class-embedding 与 BEV 特征互作用
  （让"这辆是大卡车"可表达）。比 D1 通用。
- **D3 尺寸后验收缩（test-time，先 Z 后 S）**。推理时把预测尺寸向**训练集**类内中位数
  收缩 λ（λ 在 train-split 上扫）。先用 Z 簇脚本在现有 pickle 上离线扫 λ——零成本预判
  值不值得训练版。注意：不得用 val 调 λ（泄漏），val 只做最终报告。
- **D4 GT 噪声注入课程**（S→F，想象力项）。训练时对 GT 框加受控噪声（模拟近失带分布）
  再让 IoU 损学习"收紧"——直接把测试时遇到的误差分布搬进训练。实现：target 解码后加
  噪声再算 IoU（保持 SmoothL1 用干净目标）。风险：与收敛冲突，先 12e screen。

### E 簇：分数/排序（几何修好后的第二阶段，near 带分数低 0.18 vs 0.89）

- **E1 IoU 分支转为推理分数**（S→F）。`conv_iou` 已存在但现在是 centerness 且不进分数；
  改成真 IoU 监督（A1 的损失顺便提供）+ 推理分数 sqrt(cls×iou_pred)。与 Q-only 的区别：
  联合训练而非事后拟合。预期：几何修好后排序收益放大（Q 在烂几何上都有 +0.45）。
- **E2 per-class NMS/topK/分数阈值清扫**（Z）。在现有 pickle 上全离线扫（NMS iou_thr
  0.01–0.5、pre-topK、per-class 阈值）→ 直接得出免费 AP，再挑最优组合做一次确认评估。
  免费午餐，Day 1 就做。
- **E3 双旋转锚框 WBF/box-voting**（Z→S）。两个 rotation anchor (0/90°) 的重复检测做
  加权框融合而非纯 NMS 压制。离线可验证全部收益后再决定要不要训练版。
- **E4 软 NMS / 分数温度**（Z）。同一批 pickle 上扫，免费。
- **E5 修好几何后的 Q 头重训**（S→F）。A1 过门后在新 producer 上复跑 Q-only screen：
  检验"几何+排序"叠加性（预期 +0.5~1，若 ≥+1 则进正式方法栈）。

### F 簇：miss 带召回（Ped +3.72 / Cyc +2.97 / Car +1.97 的池）

- **F1 Ped/Cyc 帧过采样 ×2**（F，config-only，最便宜的召回臂）。训练采样器对含稀有类的
  帧重复采样。风险：过拟合稀有类 → 盯保护类 val。
- **F2 锚框密度加密（y 方向 half-step）**（S→F）。只给 Ped/Cyc 的锚框 y 步长减半
  （slots 翻倍只在小类上）。锚框变更曾是 G 的死因——但那是冻结头；这里重训 24e，
  且只加密不移动。
- **F3 低分阈值+大 topK（推理侧）**（Z）。Ped/Cyc 的 score_thr 降到底、topK 扩大，
  离线扫。AP 直接量化 precision 代价。
- **F4 TTA：多尺度/翻转**（Z→S）。现有 checkpoint 上离线试，只对 Ped/Cyc 类做 TTA
  合并。免费预判，有收益再考虑训练期多尺度。
- **F5 copy-paste 稀有类增广**（S→F，工程量中等）。BEV/点云级把 Ped/Cyc 实例粘贴到
  其它帧（保持雷达-图像一致性难，先做点云/BEV 域版本）。

### G 簇：RSSM 逐目标注入（论文机制创新的主战场）

> 现状：时序通路 85.6% 是全局公共图、k=2 饱和、prior 无预测力。oracle 的 BEV 中心
> (+2.03) 正是"运动信息该帮的地方"。把时序信息从"加在整个 BEV 图上"改成"逐目标
> 注入回归"，是机制故事与 AP 的合流点。

- **G1 逐锚框时序采样注入**（F，**论文主方法候选**）。对每个正样本锚框位置，用
  grid_sample 从 RSSM 的 h_t/z_t BEV 状态图上取特征，与锚框特征 concat 后进回归头
  （新增 ~0.2M 参数的小融合层）。消融自然：±时序采样、±RSSM（换零图）、±随机图。
  机制验收：近失带 BEV 中心分量专降 + §104.37 电池（α 平台检验）。
- **G2 速度辅助头 + 运动补偿精修**（S→F）。头加 2 维输出（vx,vy），GT 用序列相邻帧
  同目标位移（TJ4D 有时序 GT，loader 已有序列结构）；推理时对框中心做 −v·Δt 补偿
  或把 v 作为回归输入。监督信号免费且强——这是"时序信息有用"最硬的可检验形式。
- **G3 门控逐位置注入替换全局残差**（S→F）。§104.38 Case B 的正面解：残差改为
  `feat + g(h,z)·r`，g 为 1×1 conv 门控（逐位置）。机制门：α 扫描出现平台 +
  specific_frac 从 0.144 上升。
- **G4 跨帧框一致性损失**（S）。同一样本 3 帧里同 GT 的预测框应满足恒速平滑：
  loss = |box_{t+1} − box_t − v_gt·Δt|。轻量、与 G1/G2 正交。
- **G5 时序特征给尺寸头**（S）。D2 的进阶：尺寸 embedding 里加入 h_t 采样特征
  （"这辆车在动 → 更可能是某个尺寸族"）。想象力项，排在 G1/G2 后。

### H 簇：训练协议（让一切更稳）

- **H1 EMAHook**（F）。A 线证明逐轮 ±1–2 波动全在权重里；SWA 失败因为事后平均跨了
  类平衡再分配，训练内 EMA（momentum 0.999）是正统解。协议变更，需与配对基线同跑。
  预期：不涨 AP 但窗口均值更稳（等效降噪 ~30%），让所有其它臂的判读更容易。
- **H2 30e 长训**（F）。胜出配置的收敛余量检查（cosine 相位后移）。
- **H3 回归分支低 LR ×0.1**（S）。IoU 损失下回归头不稳定的保险丝。
- **H4 seed 扩张**（F×3，必做）。胜出配置 seed1/seed2（加上已有 seed0 凑三 seed），
  论文主表的 mean±std。

### I 簇：组合与收敛（第 4 周）

- **I1 组合臂：A 胜者 + A8 code_weight**（F）。两个 config-only 正交项合并的净效应检查。
- **I2 组合臂：A 胜者 + C2/C3**（F）。损失×表示。
- **I3 组合臂：+ G1**（F）。损失×表示×时序 = 论文完整方法。
- **I4 最终三 seed + 完整消融表**（F×3）。表从已跑的臂里自然组装，不重跑。

### J 簇：零训练（穿插在所有 GPU 空隙里做，Day 1 全部跑完）

- J1 = E2 NMS 清扫；J2 = E3 WBF；J3 = D3 尺寸收缩离线扫；J4 = F3 阈值扫描；
  J5 = F4 TTA；J6 = E4 软 NMS；J7 = 每个 checkpoint 的近失带审计（机制追踪）。

**合计：F 级 26 个 + S 级可选 12 个 + Z 级 7 个 ≈ 30+ 次三卡训练的量。**

---

## 2. 周排程与决策树

### 第 1 周（10/26–11/01）：损失面清理 + 免费午餐

| 天 | 三卡（GPU5/6/7） | 单卡/空闲（GPU4 或 CPU） |
|---|---|---|
| 10/26 | **A1 裁决日**（结果出来，机制审计） | J1–J6 全部（用 ep18 pickle，零成本） |
| 10/27 | 按 A1 分支（见下） | A7 或 A4 的 12e screen |
| 10/28 | A8 code_weight（config-only，稳） | J7 + E 簇结果整理 |
| 10/29 | B1 assigner 0.55 | B3 screen |
| 10/30 | B1 分支：好→B4；坏→A2 | C2 screen（radar depth） |
| 10/31 | A1+胜者组合 I1 或 A2 | — |
| 11/01 | 补：N3 基线 seed1（**无论如何都要跑**，配对刚需） | — |

**2026-10-29 实际状态（覆盖表内原定日程）**：C3 24e 已结算并完成 ep16 高度机制审计；
A6a ep14 机制审计与 CPU 逐 GT 判别也已完成。seed1/seed2 均已跑满 24e，seed2 的
ep12–16 Overall 为 `36.9616`，三 seed 主端点均值为 `37.8594 ± 0.8128`（sample std）；
完整三 seed 表和证据已回填（`docs/evidence/n3_three_seed_baseline_20261029.json`，
训练记录 §174；ep12–16 `37.8594 ± 0.8128`、ep12–18 `37.7789 ± 1.3518`）。
完整 detector Q integration matched 24e 在 ep21 主动截断：
ep12–16 `38.1499`，对 seed0 `−0.3954`、对三 seed 均值 `+0.2905`；同 checkpoint
Q-on−off 在 ep18/ep20 为 `+0.4773/+0.2927`，但 Q-off 权重仍落后 seed0，判 **NOT RETAINED**。
三 seed 测量基线现已满足，“先补 seed”闸门结束；几何线另写的 **A11 Car-only rotated-3D IoU**
已完成并判负。A11 于 `2026-10-29T15:03:22Z` 启动，ep20 受控停止：ep12–16 Overall
`38.5453→39.3295`（`+0.7842`），ep12–18 `39.2083→39.6568`（`+0.4485`）；Car strict
`+3.1783/+3.6519` 过门，但 Ped/Cyc 保护门与 Car near `≥20%` 机制门均 FAIL。ep14 replay
Overall `+2.8542`、Car `+7.4098` 只说明单点机制生效，不能替代固定窗口。A 簇停止继续加
IoU-loss 变体；只允许另行预注册结构隔离，或转 B1/C1。证据
`docs/evidence/n3_arm11_caronly_iou_seed0_stop_ep20_20261030.json`、记录 §175。
Doppler 6e gate 已完成：ep4–6 Overall `+1.2784` vs seed0（三 seed 上下文 `+1.5509`），
BEV `+1.1900`、2D `+0.4617`；但 ep5/ep6 连续低于 baseline，峰值低 `0.9201`，
Cyc loose `−6.5566`。action 六轮全程有效，裁决 **POSITIVE_SIGNAL_BUT_UNSTABLE /
NOT_RETAINED**。ep6→24e matched continuation 随后于 ep18 FAIL STOP：ep12–16 Overall
`−1.3923`、ep12–18 `−2.0756`，Cyc loose `−5.6568/−6.0669`，且 BEV/2D 同幅恶化；
峰值 `40.7693@ep9` 低于 baseline `42.1409@ep9`。该线冻结关闭，不扩 seed、不接组合。
证据 `docs/evidence/doppler_action_resume24e_ep18_fail_20261030.json`、记录 §176–§178。
下一步暂停共享主干模块搜索，先跨三个 frozen producer 复验唯一双 seed 稳定的 Q-only 读出。
表中的 10/28 A8、10/29 B1 不顺延自动启动。

**A1 裁决分支树（10/26 早）**：

- **大过门（Overall 双口径 ≥+1，Car 或 Truck ≥+2，near-band 缩 ≥30%）**
  → 主线走"叠加+巩固"：27 日 seed1 并行推进 C 簇；G1 提前到第 2 周。
- **小过门（+0.5~1）** → 看 near-band 缩了多少：缩得多但 AP 没跟上 = 分数瓶颈
  → E1/E5 提前；缩得少 = 损失太弱 → A2(w=2.0)、A7(focal) 二选一（看 loss_bbox3d
  末期值：>0.4 选 A2，<0.3 选 A7）。
- **平（±0.5）** → near-band 没缩 = 表示/分配瓶颈 → B1 提前到 27 日，A 簇降级为
  辅助；near-band 缩了 = 纯排序问题 → E 簇提前。
- **负（<−1）** → 先查保护类：Ped/Cyc 掉 >1 → 29 日改 A6；训练不稳（grad 尖峰）→ H3；
  都不是 → 用 J7 的逐 epoch near-band 曲线定位哪一段学坏了，怀疑约定（重跑 0.4 节
  验证脚本）。
- **类分裂（Car↑Truck↓）** → D 簇提前；**Truck↑Car↓** → C1/C2 提前。

### 第 2 周（11/02–11/08）：表示结构

C3 高度分箱（screen 周一、formal 周二）→ C2 radar depth（周三）→ D1 Truck 尺寸分布
（周四）→ C3 胜者与 A 胜者组合（周五）→ D2（周六）→ E1 IoU-as-score（周日）。
单卡线：D4 噪声课程 screen、B2/B3 screen、G3 screen。

### 第 3 周（11/09–11/15）：RSSM 逐目标注入（论文周）

G1 逐锚框时序采样（周一 screen 若需要、周二 formal）→ G2 速度头（周三）→
G1 机制电池（周四：α 平台、specific_frac、近失带 BEV 分量、±随机图消融）→
G4 一致性（周五）→ 胜者组合进 I3（周六、周日）。
**G1 三条判死刑线**：随机图替换不掉点 = 时序内容无效；零图替换不掉点 = 采样通路没接上；
AP 掉 >1 = 注入破坏了 readout 契约（回退 G3 门控版）。

### 第 4 周（11/16–11/25）：巩固与论文数字

F 簇召回（16–18 日：F1 采样、F2 锚密度）→ H1 EMA（19 日）→ H2 30e（20 日）→
I4 三 seed 终局（21–23 日）→ 消融表组装 + 近失带机制图重绘（24–25 日）。
缓冲：任何一周的失败分支顺延占用这里的空位。

### 全程止损规则

- ep12 前只崩才停；ep12–18 亏 >2.0 可停；每个 F 级 run 完成后 24h 内出机制审计
  （J7），没有机制审计的 run 不允许进组合臂。
- 每周五晚上：把当周所有 run 补进 `docs/training_runs_full.md`（口径四件套 + 机制审计），
  不攒账。

---

## 3. 预期收益路线图（诚实版）

- 保守：A 簇吃到 +1.5，E/Z 免费项 +0.5，C/D +1 → **~44.5**（vs 41.4 基线）。
- 中性：A/B 组合 +2.5，C3/C2 +1.5，E1 +0.5，G1 +1 → **~46.5**。
- 乐观（逼近 oracle）：+4~5 → **45.5–46.5**（oracle 全兑现是 47.3，但 oracle 假设
  分数不动，真实上限略高）。
- 论文叙事：诊断章（近失带分解+oracle）→ 方法章（IoU 损失 + 高度保维 + RSSM 逐目标
  注入）→ 消融章（每个成分单独贡献 + 机制电池）→ 全部数字本计划的 run 自然产出。

## 4. 每日操作 SOP

1. 早上收前一日 run：三口径四件套 + 81 项有限性 + receipt 检查（沿用 b_line 的
   chain_supervisor.sh 校验逻辑）。
2. 机制审计（J7）→ 更新本计划的分支状态标记。
3. 启动当日三卡臂（预登记模板：复制 `docs/nearmiss_geometry_arm1_prereg_20261025.md`
   改四个门 + 唯一变量）。
4. 空闲卡跑当日 screen / Z 簇。
5. 晚上把当日结论一行写进本文档 §5 的台账。

## 5. 台账（每天追加一行）

| 日期 | 臂 | 结果（四件套） | 机制审计 | 分支决定 |
|---|---|---|---|---|
| 10/25 | A1 启动 | 训练中 | — | — |
| 10/26 03:00Z | A1 **中途读数**（ep1–17 有 val，正式裁决待 ep24） | ep12–16 配对 Δ：Overall **+0.70**（未过 +1.0 门）；Car@0.5 **+5.18**、Truck@0.5 **+2.35**（均过 +2 门）；Ped@0.25 +1.05；**Cyc@0.25 −5.79（破保护门）**。ep12–17：Overall +0.24，Cyc −6.60 | 未做（等 checkpoint 与 GPU 空闲）；Cyc 分档已看出：**strict −0.36 / loose −5.79**，即掉的是 0.25–0.5 带，不是高分框；Car 各档普涨 | 触发"保护类掉 >1"→ **A6（类别条件 IoU 权重）优先于 A2**；ep12–18 双口径仍待补 |
| 10/26 04:00Z | A1 **裁决（双口径已定档）** | ep12–16 **+0.70**、ep12–18 **−0.08** ⇒ 异号、均未过 +1.0 ⇒ **不过门**。逐类（n=7）：Car **+5.30**、Truck +1.43、Ped +0.06、Cyc **−7.11**；ep12–19 八轮 Car 全正、Cyc 全负 | 待做（ep16 臂 vs ep16 基线近失带） | **A6a 启动准备完成**（代码+config+prereg+CPU 单测），Arm1 收尾即起跑。A6a 的 class_weights=[1,0,1,1]（Cyc=0 而非 0.2，为归因干净；见 arm6 prereg） |

| 10/26 15:36Z | A6a **裁决（自动）** | ep12-16 **-0.4349**、ep12-18 待定；逐类 ep12–16：Car +3.11、Pedestrian +2.06、Cyclist -5.32、Truck -1.59 | 待做（best saved 近失带审计） | **H3** |
| 10/27 → 10/28 | C3 24e **最终结算** | ep12–16 `37.8070`（Δ **−0.7383**，n=5）；ep12–18 `37.8018`（Δ **−1.4065**，n=7）；峰值 `40.3073@ep6`；best saved `40.3073@ep6`。Truck strict `+4.2007`，Cyc loose `−8.1901` | ep16 同轮审计：Cyc `|Δh| 0.28→0.20 m`、Car `0.20→0.16 m`，高度信息被取用；Cyc near `558→376`、miss `422→682`、TP `1014→936` | **NOT RETAINED**；负 AP 归因于 BEV/深度/候选几何整体恶化，不是高度无效 |
| 10/28 | A6a ep14 best-saved **机制审计** | 训练 val Overall `37.8114→40.4048`；replay `37.8231→40.4296`；Cyc loose replay `48.1478→45.4479` | Car near `567→527`（仅 −7.1%，`≥20%` 门 **FAIL**）；Cyc near `679→491`、TP `804→1006`；lost TP 中 `geoOnly 80/103`，top-k k=5 ΔTP `+148`，每帧 `n>0.1` `11.32→8.47` | 候选可达性改善但输出候选更少/分数更低；不启动 `cyc_bbox_branch` 或 hinge |
| 10/28 | seed1 **校准结算** | ep12–16 Overall `38.5453→38.0713`（Δ **−0.4741**）；Cyc loose `47.4391→44.8310`（Δ **−2.6080**）；峰值 `42.1409@ep9→40.0658@ep9`；best saved `41.3900@ep18→39.5026@ep8` | 不适用（seed 样本，不是机制臂） | 两项均低于预注册 `1.0/4.0` ⇒ **不触发 A 簇降级**；seed1 不替换/不平均 seed0。启动 seed2 补齐三 seed |
| 10/28 | baseline **seed2 启动** | `2026-10-28T02:50:43Z`，24e DDP3 GPU5/6/7，三 rank 健康起跑 | 不适用 | 唯一变量 `seed 2`；预注册 `docs/n3_seed2_replicate_prereg_20261028.md`；结算前不开新结构臂 |
| 10/29 | **A11 Car-only IoU 启动** | `2026-10-29T15:03:22Z`；24e DDP3 GPU5/6/7、seed0；前 200 iter 健康门 PASS（`loss_bbox3d` 非零有限，grad norm 12.58–25.14），ep1 val `18.7092` PASS | 待 ep14/ep16 同轮审计 | 唯一变量 `class_weights=[0,0,1,0]`；等 ep12–16/ep12–18 双窗口 + Car near-miss/TP 机制门 |
| 10/30 | **A11 裁决（ep20 受控停止）** | ep12–16 `38.5453→39.3295`（`+0.7842`）；ep12–18 `39.2083→39.6568`（`+0.4485`）；Car strict `+3.1783/+3.6519`，Truck `+1.5605/+0.6737`，Ped `−0.1367/−1.1194`，Cyc `−1.4652/−1.4121`；峰值 `41.1908@ep17`，best saved `40.6368@ep14` | ep14 同源 replay Overall `+2.8542`、Car `+7.4098`；Car TP `1951→2080`、near `503→461`（`−8.35%`）、miss `528→441` | **AP FAIL + 机制 FAIL → NOT RETAINED**；不扩 seed，A 簇停止加 loss，只允许结构隔离或转 B1/C1 |
| 10/30 | **Doppler action 6e gate 启动** | `03:52:04Z`，DDP3 GPU5/6/7、seed0；24e cosine/ckpt1 不变，ep6 自动停；首 iter Doppler available `1.0`、action mean/max `0.0009/0.1258`、loss `5.2236`、grad `11.7239` | 待 ep1–6 Doppler stats/KL 诊断 | 主读数 ep4–6 n=3；不扩 24e，不包装成正式结果 |
| 10/30 | **Doppler 6e 裁决** | ep4–6 `36.7421→38.0206`（`+1.2784`）；三 seed 上下文 `+1.5509`；BEV `+1.1900`、2D `+0.4617`；Car `+1.9039`、Truck `+4.2883`、Ped `+5.4783`、Cyc `−6.5566`；峰值 `39.3100@ep5`，best saved 同点 | action available 六轮 1.0、mean `0.0102–0.0118`、max `2.25–3.44`；无未受控 NaN/OOM | **POSITIVE_SIGNAL_BUT_UNSTABLE / NOT_RETAINED**；ep5/6 低于 baseline；不扩 seed，冻结 24e matched confirmatory protocol |
| 10/30 | **Doppler ep6→24e confirmation 启动** | `08:36:29Z`，从 `epoch_6.pth`（SHA256 `af8d2940…9f8f`）恢复；日志确认 `resumed epoch 6, iter 11412`，`Epoch [7][50/1902]` 已运行；DDP3 GPU5/6/7、seed0、inherited 24e cosine | ep18 时按冻结协议跑 Overall ep12–16/ep12–18 与 Cyc loose 保护门 | 预注册 `docs/doppler_action_resume_24e_prereg_20261030.md`；watchdog 每 10 分钟；未出结果前不扩 seed |
| 10/30 | **Doppler ep18 FAIL STOP** | ep12–16 Overall `37.1530` vs `38.5453`（`−1.3923`）；ep12–18 `37.1328` vs `39.2083`（`−2.0756`）；Cyc loose `−5.6568/−6.0669`，Cyc BEV/2D 同幅负；峰值 `40.7693@ep9 < 42.1409@ep9`；81 项 `30/51`、`27/54` 正负 | action available=1、非零且数值健康；action mean `0.0114@ep6→0.0191@ep18`，与 Overall/Cyc Δ 描述性相关 `−0.56/−0.66` | **NOT RETAINED**；不扩 seed、不续 ep24。共享主干模块搜索暂停，下一项先跨三个 frozen producer 复验 Q-only 读出 |
| 10/31 | **Q-only ep24 三 producer 复验** | Overall 3D Δ `+0.5933/+0.4698/+0.9258`，均值 `+0.6630`；BEV 均值 `+0.5734`；Truck strict `+2.3912`，Car `+0.4804`（seed1 `−0.4564`）；Ped `+0.0080`、Cyc strict `−0.0412` | 三个 Q checkpoint 的 1,125 个共同非 Q tensor 全部 bit-identical；81 项按 seed 均值 `35正/46负`，Car loose/2D 有回退 | **GO**（预注册三条 Overall 全正、均值 `≥+0.20`、保护门 PASS）；不称全指标胜利。下一项预注册 detached RSSM-latent candidate-quality 读出，以 `+0.6630` 为控制 |

（后续每日继续按统一四件套续写；完整明细见 `docs/training_runs_full.md` §173、§175–§179。）
