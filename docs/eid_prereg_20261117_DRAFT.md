# EID（Echo-Identity Disentanglement，回波身份解耦）预登记草案 v1

> 状态：**DRAFT——等待用户批准 §5 数值门后才允许实现与训练**。
> 起草日期：2026-11-17。证据基线：probe8（§226 全量）+ probe5（§215）+
> FP 验尸（§226.8）+ writeback-concat 收口（§222.4）。
> 基座：`writeback_concat_3card_seed0_20261113`（ep12-16 = **44.7836**，
> 全轮峰值 **46.3681 @ ep13**；快照 `/data/lurui/source/r4det_e271dbe_writeback_20261113`）。

## 0. 一句话

用 Doppler 静态残差把雷达回波切成 {静态结构 / 动态目标 / 无回波} 三种**身份**，
(1) 以免学习、ego 补偿的方式累积成身份场；(2) 作为辅助监督给 RSSM 的 z 一个
可证明可解的接地任务（证伪实验）；(3) 以零初始化对比残差注入 anchor 类分
logits——同时攻击两个实测瓶颈：高分 FP 30% 坐在静态支撑上、漏检死在
"无雷达证据但类分不知道切换相机主导"的分数层。

## 1. 动机与全部立项证据（均已入档，无未测声称）

| # | 证据 | 数字 | 出处 |
|---|---|---|---|
| E1 | 静态结构 ego 补偿后高度持久 | cell 持久率 47.6%→**79.7%**（1.10M cells） | §226.4 全量 |
| E2 | 动静信号近完美可分 | 背景静态残差 >1m/s 仅 **0.8%**；类内 Cyc 94%/Car 53%/Truck 45%/Ped 29% | §226.5 |
| E3 | 高分 FP 有真实静态靶区 | thr0.3 下 FP 1,391，**29.6% static-major**（Car 39%、Truck 46%） | §226.8 |
| E4 | 漏检的雷达缺失是持续属性 | radar=0 GT 75.4% 前 3 帧持续无回波（301/1225 union 恢复 24.6%） | §226.3 全量 |
| E5 | 漏检死在类分层而非 NMS | 四类 (3) 桶 = 0；87 GT 几何就位只差分数 | §215.3/215.5 |
| E6 | 读出端注入是本地唯一兑现位置 | writeback-concat **+0.53**（三卡 18e）；Q-only +0.45×2 seed | §222.4/§154-155 |
| E7 | 反面纪律 | DC-RSSM 家族签名（Car/Truck↑Ped/Cyc↓）五次复现；CBM 记忆侧判负 | §68.9h-j/§213.4/§221 |

**文献占位**：66 篇库内 Doppler 仅用于运动补偿/速度回归（94 卡）；无一篇把
回波身份作为打分输入（L1 空白的物理子集）；4DR360 Table 7/8 的
"naive→ego→state→+Doppler" 阶梯为消融模板（ego 补偿单独为负 −0.33 是
λ/补偿设计的直接警告）。

## 2. 设计（三组件，一道模块）

### 2.1 组件 A'：身份场（零参数）

```
输入：velocity_bev 画布（radar_motion_chain 现成，7ch）+ ego lookup（§192 现成）
身份判定（逐 cell，冻结常数）：
  static: 有点 ∧ |v_res| < 1 m/s      # v_res = v₃ + (ego_vx·x+ego_vy·y)/r
  dyn:    有点 ∧ |v_res| ≥ 1 m/s
  empty:  无点
累积（整数格 ego 移位，probe8 验证够用）：
  S_t = λ·shift(S_{t-1}) + 1[static]        λ = 0.8（由 79.7% 持久率反推，冻结）
  D_t = 1[dyn] ⊙ |v_res|                    # 当帧，不累积
  C_t = log1p(累积占据)/log(2)              # 覆盖通道（empty 语义）
发布：ModalityContext.set('eid_field', cat[S_t, D_t, C_t].detach())
```

### 2.2 组件 B：潜在身份接地（证伪实验，独立门）

z_t 接零初始化辅助头 `aux: conv1x1(z_ch→3)`，`L_ident = CE(aux(z_t), 身份图)`，
权重 `w_ident = 0.1`。**目的不是 AP，是回答"z 能否编码一个输入端 99% 可分的
属性"——30 代 z 读出全败后没人测过这个下界。**

### 2.3 组件 C：对比类分读出（AP 主战场）

```
Δ = W₂·ReLU(W₁[E_proj(cat[S,D,C]), cls_logits.detach()])
cls' = cls + tanh(Δ)·s₀        s₀ = 0.1（冻结），W₁/W₂ 零初始化
```
注入点：`pts_bbox_head` cls logits（沿 rssm_quality_proj 钩子先例）。
参数预算：W₁ [3+32→32]、W₂ [32→32]、E_proj [3→3]、aux [z_ch→3] ≈ **<2.5k 参数**。

### 2.4 死锁纪律（§213.3 教训强制）

W₁ 输入非零（E 场非零）→ 无互锁；仍按 T12 套件加"首 backward 梯度非零 +
离开零"测试；identity 起步 = 基线逐位相同（CPU 不变式测试）。

## 3. 判定门（三道独立，互不拖累归因）

### G0：L0 kill-test（先行，只读，~2h GPU）
- 冻结 writeback ep14 ckpt，取 val z_t，线性探针 → 身份图三通道 AUC。
- **通过线：≥2/3 通道 AUC ≥ 0.70** → B 组件有地基，进 G1 全量。
- **挂线：≥2/3 通道 AUC ≤ 0.55** → "z 不编码回波身份"作为机制负结果归档，
  **G1 照跑但 B 组件移除**（EID 退化为 身份场+读出，证据仍 ≥ 方向 A）。
- 中间带（0.55-0.70）：B 保留但论文叙事降级为诊断。

### G1：18e 主臂（三卡，writeback 基座，唯一变量 = EID 全开）
- **主门（AP）**：ep12-16 窗口均值 vs **44.7836**：
  ≥ **+0.30** 强正（议 seed1）；0 ~ +0.30 弱正（保留组件、并读消融）；
  **< 0 FAIL**（线关闭，归档机制归因）。
- **中期门 ep8**：Overall ≤ 基线同窗 −1.0 → SIGTERM（watchdog 自含，§220 教训）。
- **保护门（DC 签名止损）**：Ped/Cyc 任一 ep12-16 配对跌幅 > **0.50** → 违反，
  即使 Overall 过门也判"组件不可入主线"。
- **机制门（G1 无论 AP 结果都跑）**：
  M1 FP 验尸复跑（同 §226.8 harness）：thr0.3 static-major FP 绝对数下降 ≥ **15%**；
  M2 probe5 harness >40m 逐类 recall：Car/Truck 任一提升 ≥ +2 GT；
  M3 cls 分数 ECE（11 bin）前后对比（文献空白 #7，只记录不断门）；
  M4 aux 身份头 acc（B 在时）。

### G2：消融阶梯（仅 G1 ≥ 0 时启动，每臂 18e）
```
arm1 场 off（=writeback 复现带内）
arm2 场 on、cov off        # 隔离"压制 FP"半边
arm3 场 on、读出 off       # 隔离纯场（诊断是否有非读出泄漏）
arm4 λ∈{0.6, 1.0}         # 累积强度敏感性（4DR360 τ 无扫描的教训）
```
同容量对照：arm5 时间 shuffle（E 场通道按帧随机置换——身份信号的时间结构
打乱、边际分布保持）。

## 4. 协议与口径

- 三卡 DDP bs2×GA2（=writeback 基座逐字），18e cosine，seed0，
  `--deterministic`，anomaly off，watchdog systemd 单元（§217 教训）。
- 记录：双口径（ep12-16 区间均值 + 全轮峰值@epoch + best saved）、逐 epoch、
  逐类拆解、全部机制探针产物。
- 已知声明：单 seed；S/D/C 场不随训练期 BDA 增广对齐（与 h/z 同困境，接受并记录）；
  EID 场在 val 序列边界重置（首个 val 序列帧 S=0，统计时排除前 3 帧 burn-in）。

## 5. 待用户批准的冻结数值

| 项 | 建议值 |
|---|---|
| λ / s₀ / w_ident | 0.8 / 0.1 / 0.1 |
| G0 AUC 线 | 0.70 过 / 0.55 挂 |
| AP 门 | +0.30 强正 / <0 关线 |
| Ped/Cyc 保护线 | −0.50 |
| M1 FP 压制线 | ≥15% |
| 启动顺序 | G0（首个空卡）→ 200-iter 冒烟 → G1 18e |

## 6. 明确不做（预注册排除）

- 不扫 λ/s₀/w_ident 超参网格（G2 的 λ 两点除外）；
- 不做 ego 亚像素/可学习 warp（4DR360：ego 单独为负；probe8 整数格已够）；
- 不复活 CBM 式学习记忆；不把 E 场注入 RSSM 内部门控（DC 家族已证伪位置）；
- 不在 EID 内加任何生成式组件；
- DVC 克隆对象记忆为独立候选，另行预登记，不与本模块混跑。
