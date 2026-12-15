# PROTOCOL：存在性分诊探针（existence triage probe，2026-11-27）

**预注册性质**：本文件在任何 AUC 计算之前写定。目标定义、子集口径、特征组、
过门线与决策规则以本文件为准；先算后补无效。

> **2026-11-27 有效性修正**：只读/冻结探针只能诊断且须先验证有效；原“任何当前帧
> 可导出目标都零梯度”的信息论推论不成立，原“都不过则整体关闭”规则作废。训练目标、
> 模块收益或 AP 因果归因必须同协议匹配训练。

## 0. 背景与动机

§235.1（radar occupancy 被 score 吸收）→ §236（frozen h/z 读出不过 geom control）
→ §238.6（existence 目标被 f_cur 平凡吸收，loss_existence ep2 起塌缩至 ~3e-5，终态
−0.52 噪声级 FAIL）只支持“本 existence bundle 未产生持续 RSSM 梯度或 AP 收益”，
不能外推为任何当前帧可导出目标都零梯度。本探针只检验冻结状态中是否已有可读信号。

本探针把该推论变成实测：用冻结探针检验两个"f_cur 推不出"的候选目标
（A：persistence-existence；B：anticipation），据结果决定存在性线下一步
（A 上 18e / B 上 18e / 对应冻结读出目标关闭；训练路线不得据此整体关闭）。

## 1. 数据源与 checkpoint

- checkpoint：`/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth`
  （v1 LACA+SGCB ep16，与 §215/§232/§234/§236/probe5 dump 同源权重）。
- config：`configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py`
  （源快照 `/data/lurui/source/r4det_laca_sgcb_20261105`，PYTHONPATH 指向快照）。
- 前向：完整 val 集（`TJ4D_infos_val.pkl`，2040 帧），val dataloader 顺序
  （shuffle=False，序列顺序与正常 val / RSSM 状态递传一致）；bs=1、
  `torch.no_grad()`、eval 模式、GPU4（`CUDA_VISIBLE_DEVICES=4`，索引非 UUID）。
- 抽取的每帧张量（forward hook，语义与 §238 臂消费一致）：
  - `h_cur/z_cur` = `fusion_out[3]/[4]`（fusion 返回的当前 posterior `h_t/z_t`，
    即 §238 臂 `use_current_hz=True` 消费的键；BPTT0 语义，历史 no_grad、状态逐帧
    递传，与正常 val 前向一致）。布局 fusion 原生 [C, x, y]（H=216=x, W=248=y）。
  - `f_cur` = head forward_pre_hook 的 `args[0][0]`（head 输入 BEV 特征，布局
    [C, y, x]，(1,256,248,216)，与 §236 相同）。
  - GT：`data['gt_bboxes_3d'].data[0][0][-1]`（LiDAR 坐标 7-DOF）+ `gt_labels_3d`；
    prev/next 帧 GT 由 `dataset.get_ann_info(i±1)` 提供（只读）。
  - radar 点数：probe5/§236 口径（`radar_counts`：GT BEV 框内、z 向 ±h/2+0.3 m）。
- 采样：GT 中心 bilinear `grid_sample`（align_corners=False，border padding），
  h/z 用 order='xy'、f_cur 用 order='yx'，逐字复用 §236 `sample_map` 约定。
- **只存 GT 位置行**，不存全 BEV 图。每帧行角色：
  - `cur`：帧 i GT 中心（参照/radar 口径行）；
  - `prev`：帧 i−1 GT 中心（当且仅当 `image_idx_i − image_idx_{i−1} == 1`，与数据集
    序列连续性判定一致）——A 臂候选；
  - `next`：帧 i+1 GT 中心（同上连续性要求）——B 臂正例候选；
  - `bneg`：B 臂负例采样点（采样规则见 §3）。

## 2. A 标签（persistence-existence）

- 候选：帧 i−1 的全部 GT（4 类），在帧 i 上评测（特征取帧 i 图在候选中心的采样；
  候选集与特征帧解耦，正负例采样位置一致，无位置泄漏）。
- 跨帧"同实例"匹配：**同类一贪心最近邻，BEV 中心距离 ≤ 2.0 m，一对一**
  （TJ4D 10 Hz，2 m/帧 ≈ 20 m/s；数据集 infos 无 ego pose / 实例 ID，lidar 帧位移
  是唯一可用运动量，ego 运动混入是已知边界，见 §7）。
- 正例 = 帧匹配成功（目标仍在）；负例 = 未匹配（目标消失）。
- **评测子集：radar=0 的持续目标候选**——帧 i 的 radar 点在候选（帧 i−1）GT 框内
  计数 = 0（"当前观测差"判定，§215/§226/probe5 同口径）。
- persistence 基线：「t−1 有 GT 的位置 t 大概率还有」先验，**基线值 = 子集正例率**
  （预注册原文：正例率即基线；常量预测器 AUC 恒为 0.5，一并报告作参照）。

## 3. B 标签（anticipation）

- 候选与正例：帧 i+1 的 GT 中心（特征取帧 i 图在该未来位置的采样），且该 GT 与帧 i
  某同类 GT 按 §2 同规则匹配成功、**lidar 帧中心位移 > 1.0 m**（运动目标；静态目标
  的未来位置=当前位置，f_cur 可平凡抄近路，故排除）。
- 负例（`bneg`）：每帧与运动正例 1:1 采样。采样规则（确定性，seed=20261127）：
  取某运动正例的极径 r，负例极径 = r + U(−1.5, +1.5) m（截到点云范围内）、极角 =
  正例极角 + U(π/4, 3π/4)×随机符号；拒绝条件：与帧 i 或帧 i+1 **任一类** GT 中心
  距离 < 3.0 m（保证"现在空、未来也空"，正例是"现在（近乎）空、未来有"）；≤20 次
  重试，失败则放弃该负例。同一正例被多帧引用时独立采样。
- 匹配位移上限即匹配阈 2.0 m，故运动正例位移 ∈ (1.0, 2.0] m；>2 m/帧的快目标既不
  入正例也不入负例（已知截断，§7）。

## 4. 特征组与探针

四组全做（镜像 §236 结构），每组特征末尾拼接 4 维 class one-hot（所有组一致，
不影响组间差分；类内细分另报）：

1. `f_cur`：256 维 head 输入特征；
2. `hz`：h_cur+z_cur 各 256 维拼接（512 维）；
3. `hz+f_cur`：768 维；
4. 基线：A 臂 = persistence 正例率（常量预测器 AUC=0.5 参照）；B 臂 = 常量
   （AUC=0.5）。另报非门控参照：`geometry`（归一化 x, y, 极径 3 维，同 CV）。

- 读出：logistic regression（StandardScaler + `LogisticRegression(C=0.05, lbfgs,
  max_iter=2000)`，§236 惯例），**GroupKFold(5)，groups = 特征帧索引 i**
  （同一帧的候选不同时跨 train/test；相邻帧共享目标由 block 语义近似覆盖）。
- OOF AUC（pooled 4 类）为主判数字；逐类 OOF AUC、正/负样本量一并报告。
- 参考读出（非门控）：`HistGradientBoostingClassifier(200 iter, 15 leaves)` 同切分；
  以及 C=1.0 线性敏感性（门仍按 C=0.05 主判执行）。

## 5. 过门线（预注册，先于任何计算）

- **A 臂 PASS**：radar=0 持续子集上，`AUC(hz+f_cur) − persistence 正例率 ≥ +0.05`
  **且** `AUC(hz+f_cur) − AUC(f_cur-only) ≥ +0.03`。
- **B 臂 PASS**：运动目标子集上，`AUC(hz+f_cur) − AUC(f_cur-only) ≥ +0.03`
  **且** `AUC(hz-only) ≥ 0.60`。
- 决策：仅 A 过 → 改法 A 进预注册准备 18e；仅 B 过 → 改法 B；都过 → 取
  `AUC(hz+f_cur) − AUC(f_cur-only)` 增量更大者，差 < 0.02 取 B（B 无持续性捷径）；
  都不过 → **仅关闭对应冻结读出目标；A 类端到端路线待匹配训练，不得整体关闭**。
- 线性探针为主判，HGB 仅参考；数字保留 4 位小数。

## 6. 执行与样本量守则

- 单帧 build 冒烟先做（1 帧前向：h/z 形状 (1,256,216,248)、f_cur (1,256,248,216)、
  radar 计数有限、GT 行非空），通过再放全量。
- 完整 2040 帧预估 15–40 min；若 GPU4 实测吞吐 < 2 帧/秒，改用**连续块交替子采样**
  （保留块内相邻帧对，总帧数 ≥ 1020）并在报告写明；样本量不足以算 AUC 时降级到
  480 帧（probe5 先例规模）并写明。
- GPU4 前向失败两次即停，留好可跑状态改等 GPU5（existence 训练 PID 391722 预计
  ~3 h 内退出）；不在 GPU4 反复重试。
- 时间汇报一律 UTC+8（服务器为 UTC）。

## 7. 已知边界（预注册即声明）

1. infos 无 ego pose / 实例 ID / 速度：跨帧匹配与"运动"判定用 lidar 帧位移，
   ego 运动混入（静态目标位移 ≈ ego 速度×0.1 s）。A/B 两臂的门都是**同候选集上的
   特征组差分**（hz+f_cur − f_cur-only），对位移口径的总体偏移不敏感。
2. 匹配阈 2.0 m 截断 >20 m/s 目标；bneg 负例为构造性"空地"，非自然负例。
3. 候选仅为 GT 位置行（非全 BEV 扫描）；AUC 是 GT 邻域可分性，不是部署 AP。
4. BPTT0 语义下 h_cur/z_cur 仍由当前帧编码器塑形；本探针只回答"冻结权重上
   f_cur 之外的信息是否存在"，不回答"端到端训练后是否可用"（后者是 §238 臂问题）。

## 8. 脚本与交付物清单

- `tools/probe_triage_dump_20261127.py`（源快照 + workspace 副本）：GPU4 前向抽取，
  输出 `dump.npz`（每帧 rows: role/gt_index/center/box/radar + h/z/f fp16）。
- `tools/probe_triage_labels_20261127.py`：CPU 标签构造（val infos 跨帧贪心匹配、
  A/B 子集与标签、bneg 校验），输出 `labels_cache.npz`；与抽取解耦、可先行运行。
- `probe_readout_20261127.py`（本目录）：join dump+labels → 四组特征 × A/B 臂 →
  OOF AUC → 门判定 → `result.json` + `report.md`。
- 文档：`docs/training_runs_full.md` 新节（编号顺延现有最大节号）+ `docs/todo.md`。
- 数据流契约：仅新增脚本与上述文档；不改模型代码、不改 config、不动任何训练。

## 9. 附录：执行期修正（2026-11-27，首跑揭盲后回写；预注册门不变）

1. **bneg 类别 one-hot 泄漏修正**：首版实现中 bneg 行 `cls=-1` → one-hot 全零，
   B 臂正/负例可被 one-hot 单独完美区分（geom AUC=1.0），B 臂全组特征全部饱和、
   差分无意义。修正为 **bneg 行继承其源运动正例的类别**（类条件负例，即 §3 设计本意）。
   预注册门与决策规则不变，按修正后实现执行。
2. **B 臂敏感性（非门控）**：原 bneg 采样在空间上可被几何近乎分离（geom AUC 0.99），
   任务饱和、差分无参考力。补一组**分布匹配负例**（`bneg2_build_20261127.py` +
   dump `--extra-neg`，role=4）：每个运动正例配对**异帧对同类运动正例的未来位置**作
   负例（与特征帧对的 GT 距离 ≥3 m），正/负例位置分布完全一致，几何无法分离，
   只有时间证据可分。该敏感性结果**不改变预注册判定**；若敏感性差分 ≥+0.03 且
   hz-only ≥0.60，则报告标注「B 臂关闭不稳健，需重新预注册后才能关闭」。
3. **帧数**：GPU 实测吞吐 1.33–1.99 fps（<2），按 §6 预注册规则改用
   `blocks1020`（0–509 与 1020–1529 两个连续块，1020 帧，块内相邻帧对保留）。
