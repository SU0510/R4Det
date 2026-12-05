# DVC（确定性候选记忆）预登记草案 v1

> 状态：**DRAFT——实现与冒烟可先行，18e 发射前待用户批准 §5 数值门**。
> 起草日期：2026-11-20。GPU6 单卡 18e，seed0。
> 基座：official_parity_N3 mask_v2 链 + §225 单卡协议（对照 = gpu1base
> **43.6526**，ep12-16 n=5；峰值 44.2228@ep17；ep8 = 42.6088）。

## 0. 一句话

在 dense BEV 网格上维护**逐 cell 的历史融合特征记忆**（含径向速度与年龄），
用 SGDet3D++ DVC 式**矛盾门控替换**（仅当当前径向速度与历史矛盾才替换，
否则保守保留 + ego 整数格补偿），经**读出端条件化**注入 anchor 类分——
补齐记忆消融阶梯缺失的「确定性记忆」格：{无记忆 ✓ → **DVC（本臂）** →
概率记忆 = CBM 已判负}。

## 1. 立项证据（全部已入档）

| # | 证据 | 数字 | 出处 |
|---|---|---|---|
| E1 | 文献锚：同容量确定性记忆对照 | SGDet3D++ DVC **+2.75 mAP**（600-slot，保留率 96.11%、矛盾召回 75.90%） | lit 92-三问 |
| E2 | 阶梯缺口：确定性记忆格空白 | {无记忆=基线，概率记忆=CBM −0.21 判负，确定性=未测}；CBM 负结果缺确定性下界归因 | §213.4/§223 |
| E3 | 2026 审稿标准 | 同容量确定性对照已是记忆类论文标配 | lit 92-四问5 |
| E4 | ego 补偿的必要性 | cell 持久率 47.6%→**79.7%**（整数格移位够用） | §226.4 |
| E5 | 受益人群（诚实口径） | radar=0 漏检 GT 中 24.6% 前 3 帧有回波（全量）；**记忆存融合特征 ⇒ 人群扩展到「历史相机/融合证据强但当前类分低」的漏检**（probe5：漏检 78-100% 死在类分层） | §226.3/§215.3 |
| E6 | 注入点纪律 | 读出端是本地唯一兑现位置（writeback +0.53；Q-only +0.45×2）；trunk/门控注入六连败 | §222.4/§68.9 |
| E7 | 失败签名止损 | DC 家族 Car/Truck↑Ped/Cyc↓ 五次复现 → Ped/Cyc −0.50 保护门 | §68.9/§213.4 |

**与近亲的区别**（防审稿混淆）：StreamPETR/MOTR 记忆 = 稀疏 query 携带；
CBM = 学习式 anchor 嵌入记忆（判负）；EID = 物理量身份场（另一会话在跑）；
**DVC = dense 网格上的确定性历史特征 + 矛盾门控硬替换**——保留/替换决策
完全规则化（无学习参数在门上），这正是「确定性下界」的语义。

## 2. 设计（单变量 = DVC 开关）

### 2.1 记忆状态（DVCField，无学习参数）

```
F_hist (B,256,H,W)  每 cell 上次有证据时的融合 BEV 特征（detach）
v_hist  (B,1,H,W)   该时刻的静态残差径向速度
age     (B,1,H,W)   距上次写入的帧数
valid   (B,1,H,W)   记忆有效性
```

每帧更新（顺序冻结）：
1. **ego 整数格移位**（pose-free ego 解算，EID 已验证 0.1-0.2%）；
2. 画布测量 cell：`contradiction = |v_res_cur − v_hist| > τ_v`（τ_v=1.0 m/s）；
   `refresh = measured ∧ (¬valid ∨ contradiction ∨ age > max_age)`（max_age=5，
   SGDet3D++ τ=5 先例）；
3. 替换：`F_hist/v_hist/age←当前值`（detach），`valid←1`；
   未测量 cell 保守保留，`age←age+1`（age>max_age ⇒ valid←0，软死亡）；
4. 统计：retention（保留 cell 占测量 cell 比，SGDet3D++ 96.11% 为参考值）、
   contradiction_rate、coverage——**只记录不设门**。

### 2.2 读出注入（DVCReadout，唯一学习组件 ~6.9k 参数（f_proj 4.1k + w1 1.7k + w2 1.0k））

```
Δ = w2·relu(w1[F_proj(F_hist.detach()), cons(3), cls_logits.detach()])
    # F_proj: 256→16；w1: 19→32 非零 std=1e-3；w2: 32→32 零初始化
cls' = cls + s0·tanh(Δ)            s0 = 0.1
```

语义：历史证据重承认（历史特征强 + 当前分数低 ⇒ 抬；矛盾 ⇒ 压），
由 focal loss 端到端学方向。identity 起步 = 残差精确 0（w2 零初始化），
解锁链 = EID 同款（w1 非零保 w2 首 backward 有梯度，两步全解锁——
`test_eid_invariants::test_eid_2` 已验证该结构）。

### 2.3 依赖：Motion scatter

矛盾门需要径向速度 ⇒ config 换用 `RadarPillarFeatureNetMotion` +
`PointPillarsScatterMotion`（**零新增参数，pretrained checkpoint 键不变**，
§170 已验证可用性；velocity_bev 画布经 ModalityContext 总线发布）。
ego 解算用画布 + EID 同款闭式解（不依赖 lookup 表）。

## 3. 判定门（GPU6 单卡 18e，seed0，判定门与 EID 同构）

- **中期门 ep8**：Overall ≤ **41.6088**（基线−1.0）→ SIGTERM（watchdog 自含）。
- **主门 ep12-16 窗口均值 vs 43.6526**：≥ **43.9526**（+0.30）强正；
  0 ~ +0.30 弱正（保留组件）；**< 43.6526 FAIL 关线**。
- **保护门**：Ped/Cyc 任一 ep12-16 配对跌幅 > **0.50** → 违反（即使主门过）。
- **机制门（无论主门结果都跑，probe5/8 harness 复用）**：
  M1 retention/contradiction 统计曲线（健康形态：retention 高位平稳）；
  M2 FP 验尸复跑（thr0.3，static-major 与总分 FP 绝对数变化）；
  M3 >40m 逐类 recall（漏检人群的直接检验）；
  M4 cls 分数 ECE（校准报告，文献空白）。
- **同容量声明**：记忆容量 = 全网格（dense），对照 = 无记忆基线——容量
  维度由「F_hist 只存 detach 特征、无额外检测路径」保证（不存在容量放大）。

## 4. 协议

单卡 bs2×GA6=12、workers 4（=§225 矩阵协议逐字）、18e cosine、seed0、
deterministic、anomaly off；快照 = r4det_e271dbe_writeback_20261113
（EID 钩子共存但 opt-in 中性，base config 无 dvc/eid 键 ⇒ 两钩子全 off）；
watchdog systemd 自含（§217/220 教训）；双口径 + 逐 epoch + 逐类 + 机制探针。

## 5. 待用户批准的冻结数值

| 项 | 建议值 |
|---|---|
| τ_v / max_age / s0 | 1.0 m/s / 5 / 0.1 |
| ep8 中期线 | 41.6088（基线−1.0） |
| 主门 | +0.30 强正 / <0 关线 |
| Ped/Cyc 保护线 | −0.50 |
| 发射顺序 | 实现+CPU 测试 → 200-iter 冒烟（GPU6）→ 18e |

## 6. 明确不做（预注册排除）

- 不扫 τ_v/max_age/s0 网格（G2 阶梯仅 τ_v 两点敏感性，主门过后才跑）；
- 不做候选级（anchor 粒度）记忆——dense cell 级是本臂边界，候选级留给
  EID/G2 后的独立臂；
- 不加学习式门/不注入 trunk/fusion 内部（六连败位置）；
- 不与 EID 混跑或合并叙事（两条线独立预登记、独立归因）；
- G1 失败即关线，不做 warm-start 抢救（§212-ws 教训）。
