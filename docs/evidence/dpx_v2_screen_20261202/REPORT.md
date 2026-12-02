# DPx v2 screen 执行报告（2026-12-02，子代理接续执行）

预登记：`docs/evidence/r2_dpx_v2_prereg_20261202.json`（FROZEN，设计字段未改，
仅追加 execution_log）。上游：r1 screen FAIL（§262）+ 单臂消融（§263：Head-G
+0.31 / Head-Q sqrt 重打分 −0.43）。

## 判定：主门 FAIL（冠军 val 配对 Δ = −1.2513，门 +1.0）

冠军 = **v2_L2_pair**（σ*=L2 抖动 + 纯 pairwise 目标 + sqrt(s·q)，K=32）。
val 2040 帧同管线配对：actual **43.7816** → dpx **42.5303**，Δ **−1.2513**。
逐类（3D moderate strict）：Ped +0.10、Cyc **+1.20**、Car **−1.84**、
Truck **−2.90** —— 四类降幅子门（≤0.5）同时 FAIL。
（`val_champion_v2_L2_pair/summary.json`；val 全程仅此一次接触。）

## 1. 执行链与门

- 抖动 dump（GPU7 unit，前任已启动）：5706/5706 complete，L1–L4 各 3.4G，
  首帧 fuse gate 过（orig 0.0802 → 单调降）。
- 健康自检（任务书③）：逐帧 max-iou median（0.9005 同口径）
  **L1 0.8572 → L2 0.7926 → L3 0.6954 → L4 0.5948**，全部 < 0.9005 且严格
  单调下降 —— PASS，未触发停止。
- W1 定标（冻结规则，val 只读分布统计=裁决①范围）：σ* = **L2**
  (σ_t=0.30, σ_s=0.10, σ_θ=0.05)，W1_to_val 0.0032 vs 原框 0.0078
  （比值 0.407：明显改善但未达 0.25 参考线；按预登记 kill 判据
  "best W1 >= orig W1 才判死"未触发）。`jitter_calibration.json`。
- 规则 8 smoke：15/15 PASS（pairwise 方向/权重/margin/类过滤/K/上限/确定性、
  抖动 iou_s 一致性 64 帧 max|Δ|=0、drop_occ 端到端、qrenms 确定性、
  32 帧 CLI 机械 smoke）。全部 CPU，未碰任何 GPU。

## 2. holdout 漏斗（571 帧，actual 臂恒 73.2901，配对 ΔAP 主判据）

| 臂 | σ 档 | 目标 | AUC(ep10) | ΔAP | 逐类 P/C/Car/T |
|---|---|---|---|---|---|
| v2_sig0_B1（锚） | σ0 | B1 | 0.9620 | −0.5846 | +0.5/−1.5/+0.7/−0.2 |
| v2_sig0_B1pair | σ0 | B1+pair | 0.9242 | −0.8921 | +0.4/−0.7/+0.2/−0.6 |
| v2_sig0_pair | σ0 | pair | 0.9063 | −0.9182 | −0.5/−0.7/−0.6/−0.5 |
| v2_L1_B1pair | 0.5σ* | B1+pair | 0.9258 | −1.1947 | |
| v2_L1_pair | 0.5σ* | pair | 0.9067 | −0.6707 | |
| **v2_L2_pair（冠军）** | σ* | pair | 0.8976 | **−0.5743** | −2.0/−0.5/+0.3/−0.1 |
| v2_L2_B1pair | σ* | B1+pair | 0.9200 | −1.4436 | −1.7/−1.5/−0.3/−0.6 |
| v2_L2_B1pair_k64 | σ* | B1+pair K64 | 0.9226 | −1.6652 | |
| v2_L2_B1 | σ* | B1 | 0.9538 | −1.1483 | +1.6/−4.0/+0.2/+0.9 |
| v2_L3_B1pair | ≈1.5σ* | B1+pair | 0.9148 | −2.0333 | −0.1/−8.8/−1.9/−0.6 |
| v2_L3_pair | ≈1.5σ* | pair | 0.8962 | −1.0377 | |
| v2_L2_B1pair_qrenms（arm_b） | σ* | B1+pair | — | **−6.1126** | −4.6/−5.8/−6.2/−0.9 |
| v2_L2_B1pair_类门控（arm_a） | σ* | B1+pair | — | 0.0000（退化） | 门控集合=∅ |

- 原始 holdout（候选 IoU 0.9，train 同分布）上 **13 条读数全负**；
  最佳 = v2_L2_pair −0.5743（与锚 −0.5846 在噪声内打平）。
- **arm_a 类门控**：按冻结规则用 L2_B1pair 的 holdout 逐类 ΔAP 选类，
  四类全负 → 门控集合 ∅，退化为 identity（Δ=0 恒等；纪律正确地否决了融合）。
- **arm_b q-reNMS**：−6.11，重打分+二次 NMS 摧毁幸存集结构，arm_b 死。
- 融合形式胜者 = sqrt(s·q)（arm_a 无类可选、arm_b 崩溃）。

## 3. 部署形态代理（jittered-L2 holdout，非选型判据，诊断用）

571 holdout 帧取 L2 抖动缓存（框/特征按 σ* 抖动，GT 不变），actual 臂 =
抖动框 + 原分数（IoU 分布 ≈ 部署 0.78 档）：

| 头 | ΔAP | 逐类 P/C/Car/T |
|---|---|---|
| v2_sig0_B1（无抖动锚） | +1.95 | +0.8/+1.0/+1.5/−0.8 |
| v2_sig0_pair（无抖动 pairwise） | +1.65 | +0.8/+0.0/+0.3/+0.1 |
| v2_L2_B1pair | +5.95 | +1.6/+5.2/+8.3/+1.4 |
| **v2_L2_pair（冠军）** | **+6.24** | +1.0/+3.7/+7.8/+3.5 |

## 4. 消融归因（三个修法各贡献了什么）

1. **候选抖动（分布对齐）是主导修法**（部署形态代理上的 2×2）：
   σ0→σ* 抖动使 pair 目标 +1.65→+6.24（**+4.59**）、使 B1+pair 目标
   +1.95→+5.95（**+4.00**）；σ0 下 pair vs B1 目标差 −0.30（pairwise 单独
   无增益）。抖动贡献 ≈+4.0~4.6，远大于目标形式贡献。
2. **pairwise 目标本身贡献 ≈0（无抖动时为负向）**：σ0 pair +1.65 vs σ0 B1
   +1.95（代理）；原始 holdout 上 pairwise 臂一致好于 B1 臂但全为负。
   pairwise 只有在分布对齐后才兑现（代理 +6.24），且 K=64 比 K=32 差
   （−1.67 vs −1.44）。
3. **融合形式：sqrt 存活，q-reNMS 死刑，类门控空选**。真实 val 上 sqrt
   重打分仍是净损耗（−1.25），损耗集中于 Truck −2.90 / Car −1.84。
4. **代理不能替代真实部署分布**：jittered-L2 代理 +6.24 → 真实 val −1.25。
   抖动候选（原框+噪声、原分数语义）与真实低 IoU 候选（不同假设、不同
   分数语义）不是同一分布 —— 代理高估了收益，这是本次 screen 最核心的
   机制级教训：**部署分布错位不能靠"抖动合成"完全模拟，q 的重打分在真实
   候选分数结构上仍注入训练分布方差**。
5. **吃下 oracle 比例**：排序 oracle +8.93，val 配对读数 −1.25 —— 未吃下，
   且为负。四类中仅 Cyc(+1.20)/Ped(+0.10) 转 正，Car/Truck 反向。

## 5. 熔断/异常记录

1. `eval_dpx_offline_20261201.py` 预存 bug：`renms=arm_mode == 'qrenms'`
   NameError（r1 未触发 qrenms 故未暴露），rule-8 smoke 抓到，已修。
2. eval driver 初版用相对路径 + grep 吞错 → 3 次 eval 空跑（无产物），
   改绝对路径 + pipefail 后重跑，无数据污染（未写任何 summary）。
3. 定标脚本两处口径 bug 自查自修：(a) 0.9005 是逐帧 max-iou 中位数，不能
   逐框池化统计；(b) shard_summary.json 在 out-dir 根而非各档目录。
4. 冠军选择说明：冻结漏斗判据（原始 holdout ΔAP）与部署代理读数在冠军上
   一致（v2_L2_pair 两个读数都最优），无选择分歧；gated∅ 臂 Δ=0 若按原始
   holdout 字面排名会"胜出"，但它是恒等臂（无 DPx 内容），按设计意图不进
   主门（进主门等于浪费唯一 val 次数测试空臂）。
5. 执行口径偏差（设计字段未动，均为 supply 决定）：
   (a) 1.5σ*=0.45 无 dump 档，映射到最近档 L3=0.60；
   (b) 任务书②要求的 σ0 B1pair/pair 两条消融补臂（矩阵外 +2）；
   (c) 抖动臂 holdout 选型在原始 holdout 上做（设计字面），另记 jittered-L2
   代理读数（不改判据）；
   (d) 全臂 seed=5（对齐 r1 冠军 lineage，单变量可比）。
6. 资源：全程 CPU（CUDA_VISIBLE_DEVICES 空），训练/eval 均单进程 OMP≤8，
   并行峰值为 3 个训练进程 = 24 线程（128 核预算内）；未触碰任何 GPU 与
   抖动 dump unit。

## 6. 结论

v2 三断点修法中，**分布对齐（抖动）+ pairwise 目标在分布匹配的候选上有效
（代理 +6.24），但部署融合形态 sqrt(s·q) 在真实 val 上仍是净损耗（−1.25）**
——比 r1 screen 冠军的 −0.085 更差。被证伪的不是"抖动/pairwise 无效"，而是
"q 重打分作为部署融合"这一形态本身：它在真实候选的分数结构上反复引入
Truck/Car 级别的系统性损耗（r1 qonly −0.43 → v2 −1.25，方向一致）。
可部署的正组件仍然是 Head-G refine（r1 gonly +0.31/§263）。
下一步（供主线程决策，未执行）：(a) 若继续 DPx，正确形态是"Head-G refine +
q 仅作辅助信息（如排序约束/选择性抑制）而非逐框乘性重打分"；(b) 任何代理
式部署模拟必须先验证其对真实 val 的迁移有效性（本次已证伪 jitter 代理）；
(c) DPx dump 与 anatomy capture 的 lineage 差异（43.78 vs 42.55）仍未查。

—— 产物：`funnel.json`（13 臂全量+代理+val）、`jitter_calibration.json`、
`configs_stage*.json`、`heads/curve_*.json`、`eval/**/summary.json`、
`logs/train_stage*.log`；工具：`tools/smoke_dpx_v2_20261202.py`、
`tools/calibrate_dpx_jitter_20261202.py`、`tools/run_holdout_ap_20261202.sh`、
`tools/collect_dpx_v2_funnel_20261202.py`（+ 对
`tools/train_dpx_screen_20261201.py` 的 pairwise/drop_occ/pair_k 补齐与
`tools/eval_dpx_offline_20261201.py` 的 drop_occ/qrenms 修复，主仓待 commit）。
