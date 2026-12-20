# 预测线一个月作战计划 v2（2026-10-25 → 2026-11-25，逐 run 版）

> v2 说明：应"20 h 一轮训练"的吞吐现实，本文把整月拆成**逐 run 执行序列**：每个 run 一张卡
> （变量、时长、门、推进规则），配 slot 账本与每日节奏。分支逻辑（v1 的 PASS/PARTIAL/FAIL
> 决策树）保留并细化。配套：预注册 `docs/drop_pred_screen_prereg_20261025.md`（§预注册）、
> 运行记录 §160、机制基线 §107。
> 纪律：每 run 先 mini 预注册（可用 §13 模板）；单变量 diff；机制判决只认 §107 探针；
> 单卡 AP 不与三卡横比；probe 缺失判 UNRESOLVED。
> **配套想法库：`docs/prediction_line_idea_bank_20261025.md`（≈45 个方向，带证伪条件）；
> B/C 序列的补充弹药与全部零训练分析从那里取。**

---

## 1. 资源账本（先算清楚能跑多少）

| 资源 | 吞吐 | 本月容量 | 归属 |
|---|---|---|---|
| GPU4 单卡 | 12e screen ≈ 20–24 h + 探针窗口 1–2 h | **≈ 26–28 个 screen slot** | 预测线专用（screen/探针/工具） |
| GPU5/6/7 三卡 | **12e 臂 ≈ 7–10 h（一天 2 臂）；24e 臂 ≈ 14–19 h** | **≈ 30 臂/月**（详见 §6.5；与 GPU4 完全并行） | 与 Q 线/其他会话分块串行 |
| CPU/只读 | 归因、曲线、文档 | 不限 | 每天 |

**每日节奏（固定）**：上午查上一 run 完成 receipt → 探针窗口（ep4/8/12 三点，约 30 min）
→ 按推进规则从本文选下一张 run 卡 → mini 预注册 → 当天发射。**判决当天出，不排队等待。**

**slot 纪律**：GPU4 任意时刻只挂一个训练；探针只在训练间隙跑（训练时 GPU4 已占
20 GB，并跑探针有 OOM 风险——GPU 5/6/7 经验）；三卡块启动前过 todo.md 硬门。

---

## 2. 推进规则总纲（所有 run 共用）

- **G-probe(run)**：ep8 探针主判（prior cal_r2 > persistence + 0.02 且 win > 0.55、
  two_step 不反转）→ PASS / PARTIAL（gap 缩小 ≥50% 或 win ≥0.5）/ FAIL。
- **健康门**：`stat_obs_drop_frac` 落在配置 p±0.05；`clamped_ratio` 落在该配置目标带；
  loss/grad_norm 无发散；81 项 AP 有限。
- **晋级三卡 matched 的条件（全部满足）**：12e seed0 G-probe=PASS + seed1 复现同判 +
  健康门干净 + 消融后仍 PASS（最小载体）。
- **多候选排序**：先比 ep8 探针 margin（prior−persistence 的 cal_r2 差），再比组件数少。
- **修改梯子规则**：PARTIAL 后每次只动一格、从"当前最好配置"出发 diff、每周 ≤2 格、
  禁网格。
- **止损 D2（2026-11-08）**：无任何载体 PASS/PARTIAL⁺ → 冻结为分析章模式（§10）。

---

## 3. 第 0 周（10/25–10/26，等待期）：零成本任务 Z 系列

不等判决、全部只读或轻实现，占 CPU/少量 GPU 空隙：

| ID | 任务 | 产出 | 影响的分支 |
|---|---|---|---|
| Z-1 | **补跑 §136 MCI-Pred G2 探针**（`epoch_8/16.pth` 在盘，config 换 `..._mci_pred.py`，命令模板见 §预注册；注意探针对 `posterior_struct='innovation'` 的 mu_q 重组已支持） | MCI-Pred 机制门 OPEN/CLOSED | 若 PASS：MC 线复活为已验证第二载体，直接改写 §7 FAIL 分支 |
| Z-2 | 探针加 h=3 轴（`--horizons` 或等价小改 + 单测），在 mainline seed0/seed1 ep16 上跑 | persistence/prior 参照表 h=1/2/3 + crossover horizon | 所有分支共用基线；W4 论文图 |
| Z-3 | 写 `tools/eval_frame_drop.py`（eval 时 k∈{0,1,2} 丢当前/历史帧走 prior，输出 AP 保持率）+ 单测；先跑三个在盘 ckpt：mainline `fgfull_N4_no2d_igdr_2x4_24e_seed0/seed1`、§116 `balanced_pred ep8`、§136 `mci_pred ep16` | C1 参照曲线 + "prior 路径现有可用度"底数 | FAIL 归因第 2 项；若 balanced_pred/mci_pred 的 k=1 AP 明显高于 mainline，说明 prior 路径已有残余可用性，利好所有分支 |
| Z-4 | 跟踪 N4 B1/B2 裁决（2026-10-24 预注册） | 三卡 matched 的基线臂选择 + 源码基点 | §8 MP 块 |
| Z-5 | 汇总 DP-0 训练中 stats 轨迹（clamped_ratio/drop_frac/pred_loss/std 逐 epoch 曲线） | 归因输入 | T-A/T-D/T-E 签名判定 |

---

## 4. DP-0 判决后的三大序列（W1–W2，GPU4 逐 run）

### 4.1 序列 A：DP-0 = PASS → 拆消融 + seed1（共 4 slot）

判据：§2 G-probe。消融全部**纯 config 键改动，零代码**（类已参数化）。

| 序 | run ID | 相对 DP-0 的唯一变量 | 回答 | 预判 | 推进规则 |
|---|---|---|---|---|---|
| A-1 | AB-2 | `pred_weight=0`（保留 drop + 平衡 KL） | innovation 是否必要 | 大概率仍 PASS（压力是主因）→ 载体可减负 | PASS → AB-2 成为"最简候选"；FAIL → innovation 必要，保留 |
| A-2 | AB-3 | `beta_dyn=1.0, beta_rep=1.0`（保留 drop + innovation；双 1.0 的 sg 分解 ≡ 单支全梯度 KL，floor 0.5 不变） | 平衡是否必要 | 不确定，最有信息量的一臂 | PASS → 平衡可去；FAIL → 平衡必要（dyn-only 教 prior 是关键） |
| A-3 | AB-1 | `obs_drop_prob=0`（保留平衡 + innovation，即"无压力对照组"） | **drop 是否必要（论文主张的核心）** | FAIL（复现 §116/§136 无压力死法）→ 写进 ablation 表作必要性证据 | FAIL 即预期，直接进表；若意外 PASS → 全线重新评估（压力非必要，机制故事改写，立即停下重审 §107 结论边界） |
| A-4 | DP-0s1 | 无（seed 0→1） | 复现 | PASS | PASS → 晋级 W3 三卡；FAIL → 查 seed 敏感，补 seed2 仲裁 |

执行顺序理由：AB-2/AB-3 决定载体形态（决策价值最高），AB-1 是论文消融表的必要性证据
（预期已知），seed1 是晋级门票。**每日一 slot，10/27–10/30 四天完成。**

### 4.2 序列 B：DP-0 = PARTIAL → 修改梯子（每格 1 slot，从最好配置出发）

先跑 §5 签名表选格。**当前已知 T-A 处于激活状态**（ep1 clamped_ratio 已到 0.87，
floor 0.5 正在被压回），所以 B 序列第一格几乎确定是 LD-1。

| 序 | run ID | 唯一变量 | 触发签名 | 新目标带 | 推进规则 |
|---|---|---|---|---|---|
| B-1 | LD-1 | `free_nats 0.5→0.25` | T-A：clamped_ratio 持续 >80% | clamped 20–60% | G-probe PASS → 转 §4.1 补消融；PARTIAL 且签名仍在 → B-2；签名消失但 gap 剩最后一截 → B-4/B-6 |
| B-2 | LD-2 | `obs_drop_prob 0.25→0.40` | T-B：通道健康但 gap 不动 | drop_frac 0.35–0.45 | 同上 |
| B-3 | LD-3 | drop 课程化（p 0→0.25 over ep0–2，需小代码或 hook） | T-C：ep1–2 震荡/尖峰 | 健康门 | 同上 |
| B-4 | LD-4 | `pred_weight 1→3` | T-D：pred_loss 早平台且 KL 健康 | pred_loss 下降段 | 引用 §135 反例对比记录（那是无压力下的 3.0） |
| B-5 | LD-5 | `beta_rep 0.1→0.3` | T-E：post_std→prior_std、mu_diff_sq→0 | std 分离恢复 | |
| B-6 | LD-6 | `seq_len 4→8`（先 100-iter 资源冒烟；若 bs2 OOM → bs1×GA4，时长 ×2 记 2 slot；或降级 seq_len 6） | T-F：全签名健康仍差最后一截 | — | 最后一张牌，走完未过 → 转 §4.3 |

**B 序列预算硬上限：W1–W2 共 ≤4 格**（10/27–11/03），到 D2 未 PASS/PARTIAL⁺ → 止损。

### 4.3 序列 C：DP-0 = FAIL → 归因 + 架构分支

| 序 | 任务 | 内容 | 推进规则 |
|---|---|---|---|
| C-0 | AT-0 归因日（无训练） | §5 四项清单：通道轨迹（Z-5）、C1 帧丢弃在 DP-0 ckpt 上、pred_loss/std、与 §116/§136 死法比对 | 定层：通道死/压力未传导/容量不足 |
| C-1 | MC-1：MCI 残差载体 + drop | 把 obs-drop 逻辑移植进 `MeasurementConditionedInnovationRSSMFusion` 子类（`mu_q=mu_p+Δ` 结构 + drop；~1 天代码 + 单测 + 100-iter 冒烟 + 12e）。若 Z-1 显示 MCI-Pred 探针 PASS，此 run 直接以"第二载体复刻"身份优先级最高 | PASS → MC 线成为主载体，补 seed1；FAIL → C-2 |
| C-2 | X-1：离散隐变量（官方 V2/V3 categorical + unimix） | 2–3 天实现（encoder/prior/posterior/KL 全换）+ 单测 + 12e | 仅当 D2 前还有 ≥3 slot；否则记为 stretch，W3 视预算启动 |
| C-3 | X-2：长窗口满 BPTT（§104.33 框架） | 450-iter 资源冒烟 → 12e；最贵 | 本月最后一张牌，通常只在 W3–W4 以"论文需要完整 Dreamer 式主张"时启动 |
| C-4 | F-E：干净 FAIL → 负结果章 | §10 | 与 C-1..C-3 并行准备文字 |

---

## 5. 诊断签名表（B 序列选格用；每 run 结束后更新）

| 签名 | 判据（ep1–12 stats 轨迹） | 行动格 |
|---|---|---|
| T-A 通道再闭合 | clamped_ratio > 80% 持续 ≥4 个 epoch | LD-1 |
| T-B 压力不足 | clamped 30–70% 且 ep4→ep8 探针 gap 变化 <0.02 | LD-2 |
| T-C 早期不稳 | ep1–2 grad_norm 连续 >100 或 loss 尖峰 ≥3 次/epoch | LD-3 |
| T-D 预测信号弱 | pred_loss ep3 后平台且 >0.01 量级、KL 健康 | LD-4 |
| T-E 后验坍缩 | mu_diff_sq 单调 →<0.01 且 post_std/prior_std 比 →1 | LD-5 |
| T-F 视界天花板 | 全签名健康、h=1 gap 差 <0.05 但 h=2 差距大 | LD-6 |

---

## 6. W3（11/09–11/15）：三卡 matched + 消费者

前置：D2 通过（有载体晋级）；Z-4 已定基线臂（N3 vs N4 按 B1/B2 裁决）。

| 块 | 内容 | 时长 | 门 |
|---|---|---|---|
| MP-1 | 胜出载体 24e 三卡 seed0 **双臂**：治疗臂（最小载体）+ 基线臂（同源码快照、同 seed、标准融合——因 `me_rssm/` 运行时代码引入，源码基点已变，基线须同快照重跑，不得借用旧数） | 2×≈16 h | 预注册：双口径 ep12–16/ep12–18 窗口均值 + 全轮峰值 + 探针 + C1(k=0/1/2)；**AP 回退门**：同 seed |Δ|≥1.0 且双口径同号 → 载体只进分析章（D2b） |
| MP-1p | 探针三点 + C1 全套 + C2 分歧相关性 + h=3（治疗臂 ckpt） | 半天 | 论文主图数据 |
| S-2 | （GPU4 并行）胜出载体 12e seed2（三 seed 稳健性，若 seed1 已过） | 1 slot | seed 方差记录 |

若 D2 未过：本块替换为 C-2/C-3 架构牌（GPU4）+ 负结果章写作；三卡块让给 Q 线。

---

## 6.5 三卡并行计划（GPU5/6/7 独立于 GPU4 跑，≈30 臂/月）

> 吞吐依据：3-rank 24e ≈ 14–19 h ⇒ **12e 臂 ≈ 7–10 h（一天 2 臂）**，24e 臂一天 1 臂多。
> 与 GPU4 单卡 screen 完全并行；唯一排程约束 = 与 Q 线/其他会话分块。
> **协议要点**：12e 臂走"共享对照"设计——同一源码快照、同 seed0 的 12e 标准基线臂
> 跑一次（G0），所有 12e 治疗臂与它比 Δ（同协议同 seed 配对，内部有效）；
> **12e 臂的 Δ 不与 24e 主线历史数混表**，只做方向筛选。24e 臂才是正式口径。

### 3A 阶段（W1 末–W2，12e 配对筛选，16 臂 ≈ 8 天×2 臂）

| ID | 臂 | 来源/动机 |
|---|---|---|
| G0 | 12e 标准基线（seed0，同快照） | 共享对照，只跑一次 |
| G1 | drop 载体 12e | DP-0 ≥PARTIAL 即启动 |
| G2 | drop + T-1 对齐残差 | 银行 T-1 |
| G3 | drop + X-1 prior lr 3× | 银行 X-1 |
| G4 | S-3 预测门控 | 银行 S-3 |
| G5 | T-2 下帧 mask 预测 | 银行 T-2 |
| G6 | P-1 连续段丢弃 | 银行 P-1 |
| G7 | D-1 stride 1/2 混采 | 银行 D-1 |
| G8 | S-1 冻结蒸馏 phase-2 | 银行 S-1 |
| G9 | **BPTT2**（资源冒烟先行） | 从未测过的深度轴；§104.32 Dreamer 差距 |
| G10 | **D-4 Doppler 伪 ego 动作**（action_dim=1） | 银行新想法：velocity 通路已在代码里 |
| G11 | align_deform_groups=2 | 运动模型容量轴（与预测正交） |
| G12 | align_kernel=5 | 同上 |
| G13 | free_nats=0.25 | KL 健康度的 AP 读数（消融表素材） |
| G14 | S-6 去解码器 | 容量再分配 |
| G15 | hidden_dim 192（若 B1 判 N4 胜则 128→192） | 容量轴 |

### 3B 阶段（W3，24e 正式，8 臂）

F1/F2 最强机制载体 matched pair（治疗+同快照基线 seed0）；F3 次强载体；F4 载体 seed1；
F5 载体×Q 组合；F6 Q 单独（若 Q 线未跑）；F7 基线 seed2（论文误差棒）；F8 缓冲。

### 3C 阶段（W4，6–8 臂）

stacking 增量臂 ×2（+组件逐个叠）；30e 长训臂 ×1（预测收益的时间轴）；24e 决胜
pair ×2（W3 赢家 seed1）；补 seed ×1–2。
**eval-only 全因子（不算臂、零训练）**：每个下线 ckpt 顺手跑 λ-blend
（z=λ·mu_q+(1−λ)·mu_p，λ∈{0,0.25,0.5,1}）× BN-recalib × SWA 的扫描——免费实验。

### 三卡纪律

1. 每臂同硬门（runtime 入口 anomaly off + numba eval + receipt + 源码快照记录）；
2. 12e 臂 Δ≥1.0 才值得 24e 复核；24e 臂才进论文口径（ep12–16/12–18 双窗口+峰值）；
3. 单个 12e 治疗臂与 G0 的比较 = 同 seed 配对，|Δ|≥1.0 才写方向（A 线保护规则）；
4. 与 Q 线分块串行，块内预测线臂连排；三卡 watchdog/接力照 §66 模式。

## 7. W4（11/16–11/25）：集成、鲁棒性与缓冲

| 优先级 | 内容 | 说明 |
|---|---|---|
| 1 | COMBO-1：胜出载体 + Q 集成 24e 三卡 matched（双臂） | 仅当 Q 线自身 24e matched 已稳；"最终方法"候选；正交性（fusion 侧 vs head 侧）是论文组合叙事 |
| 2 | 鲁棒性扩展：C1 在 MP-1/COMBO-1 全部 ckpt 上 k=0/1/2/3；连丢 2 帧 rollout 探针 | 论文鲁棒性章 |
| 3 | 补强：seed1 三卡臂（若 MP-1 通过且 slot 富余）；h=3 crossover 图定稿 | |
| 4 | 缓冲：**预留 ≥3 个 GPU4 slot + 1 个三卡块**给 UNRESOLVED 重跑、崩溃恢复、临门一脚的单项修改 | 不得被新想法侵占 |
| 5 | 论文装配：组件必要性表（AB 块）、探针曲线族、C1 保持率、负结果归因（若适用） | 每张图配 evidence 路径 |

---

## 8. Slot 账本（执行时逐行更新状态）

| 日期 | 资源 | run ID | 状态 | G-probe | 判决/去向 |
|---|---|---|---|---|---|
| 10/25–26 | GPU4 | DP-0（12e bundle） | 运行中 | 待 | D1 |
| 10/25 | CPU/GPU 空隙 | Z-1…Z-5 | 待 | — | — |
| 10/27 | GPU4 | （按 D1 填：AB-2 或 LD-1 或 AT-0+MC-1 准备） | | | |
| 10/28–30 | GPU4 | 序列 A/B/C 续 | | | |
| … | | | | | |
| 11/08 | — | **D2 止损闸** | | | |
| 11/09–15 | GPU567 | MP-1 双臂 + MP-1p | | | |
| 11/16–25 | GPU4/567 | COMBO-1 / 缓冲 / 定稿 | | | |

---

## 8.5 主队列与快杀模式（不知道跑啥时的默认答案）

**快杀模式**：Tier-2/3 想法与梯子格允许 8e（≈14 h，ep4/8 两点探针判 kill），
只有载体候选与消融臂用全 12e。有效决策容量 ≈ 28×12e-slot + 额外 ~6 个 8e-slot。

**主队列 M1–M26（信息价值排序；每日取队头，除非前一天判决触发自动插入）**：

| # | run | 模式 | # | run | 模式 |
|---|---|---|---|---|---|
| M1 | LD-1 free_nats 0.25（T-A 已激活） | 12e | M14 | X-2 det-grad 隔离 | 8e |
| M2 | AB-2 drop+balance（最简载体候选） | 12e | M15 | T-6 overshoot | 8e |
| M3 | S-1 冻结-蒸馏 | 6e 续训 | M16 | P-4 反课程 | 8e |
| M4 | X-1a prior 组 lr 3× | 12e | M17 | P-5 软丢弃 | 8e |
| M5 | T-1 对齐残差目标 | 12e | M18 | S-6 去解码器 | 8e |
| M6 | P-1 连续段丢弃 | 12e | M19 | T-7 Doppler 加权（需 A-2✓） | 8e |
| M7 | D-1 stride 1/2 混采 | 12e | M20 | S-4 双时间尺度 | 12e |
| M8 | S-3 预测门控 | 12e | M21 | AB-3 平衡关（消融表） | 12e |
| M9 | T-2 下帧 mask 预测 | 12e | M22 | AB-1 drop 关（必要性证据） | 12e |
| M10 | X-1b prior 组 lr 0.3× | 8e | M23 | T-8 NLL（需 A-3✓） | 8e |
| M11 | T-4 CPC 对比 | 8e | M24 | P-2 空间 patch 丢 | 8e |
| M12 | T-3 未来框辅助 | 12e | M25 | X-3 延迟预测损失 | 8e |
| M13 | S-7 EMA 靶后验 | 8e | M26 | D-2 乱序负控 | 4e |

**自动插入规则（优先于队头）**：机制 PASS → 次日插 seed1；PARTIAL → 插对应签名
梯子格；FAIL→MC-1（若在 C 序列）；AP 异常震荡 → 插 LD-3。
**队列消费纪律**：同一周最多 2 个 8e 快杀；每杀一条记 idea bank §13；M21/M22 是
论文消融表刚需，W2 前必须消费掉。

## 9. 禁止事项（背书：记录编号）

1. 仅辅助预测监督（§107.8 判负）；2. 无压力下拉长 BPTT（§151）；3. 恢复 KL warmup
（§107.9）；4. 超参网格（梯子逐格）；5. 单卡 12e AP 进横向表（§116/§135）；
6. 训练损失代替探针下机制结论（§135）；7. FAIL 当场改参续跑（先 AT-0 归因）；
8. 基线臂跨源码基点借数（MP-1 双臂同快照）。

---

## 10. 止损后的产出模式（F-E，与判决并行准备）

冻结为分析章仍有的交付：探针框架 + h=1/2/3 参照表（Z-2）、组件必要性/负结果归因表
（AB 块或 AT-0）、帧丢弃鲁棒性底数（Z-3/C1）、"检测融合 RSSM 的 prior 为何不是
world model"三层归因叙事（§116/§136/本线）。**GPU 全让 Q 线。**

---

## 11. mini 预注册模板（每 run 发射前填，≤30 行）

```
run: <ID>；日期；GPU
唯一变量: <相对 <参照 run> 的单键/单组件 diff>
config sha256 / 代码 sha256（若动代码）
判据: G-probe ep8（+健康门目标带）
预判: <PASS/FAIL 及理由>
推进: PASS→<下一张卡>；PARTIAL(签名 X)→<格>；FAIL→<卡>
禁改: 本 run 期间不动的键
```

## 12. 闸门裁决日志（当天填写）

| 闸门 | 日期 | 裁决 | 依据 | 记录 |
|---|---|---|---|---|
| D1（DP-0 判决） | 2026-10-26（ep8 主判点；ep12 待补） | **FAIL（冻结参考口径）** | next_frame frame2：prior cal_r2 0.4917→0.8424，但 rival 0.5553→0.9527，gap_cal −0.0636→−0.1103（扩大）、win 0.439→0.337、RMSE 比 1.03→2.13；epoch 匹配对照（N4 ep8 gap −0.2049）下 gap 收窄 46%，但同表 win/RMSE 比同时变差，且 target 方差膨胀 4.8× ⇒ 收窄来自分母，不来自预测质量 | `training_runs_full.md` §160.6–160.9；`evidence/drop_pred_prior_prediction_ep{4,8}.json`、`n4_baseline_control_prior_prediction_ep8_20261026.json`、`n3_matched_control_prior_prediction_ep8_20261026.json` |
| D2（止损） | 11/08 | | | |
| D2b（MP-1 AP 门） | 11/20 | | | |
| D3（方法集成） | 11/20 | | | |

**D1 后续卡（已改序，2026-10-26）**：原定 DP-1 = free_nats 0.5→0.25 单项，但 ep8 归因
显示根因是**压力落点错误**（`output = feat + proj(z)`，drop 只换掉修正项，观测仍在）而不是
free-bits 封死通道，故先发 **MO-1 = missing-obs**（dropped 样本残差底座换成上一帧 detach
特征，其余与 DP-0 完全一致，预注册 `docs/missing_obs_prereg_20261026.md`，已排队等 GPU4）。
free_nats 0.25 降为 MO-1 之后的单项卡：只有在 MO-1 的 `stat_blackout_frac` 落带内（黑屏
机制确认生效）时才动 floor。偏离原梯子的理由与证据已冻结在 MO-1 预注册"与冻结梯子的偏离"
一节。MO-1 主读数改成尺度不变量（RMSE 比 + 逐元素 win）+ 振幅护栏。

---

## 附：与 v1 分支树的对应

v1 §3 PASS 分支 = 本文 §4.1；v1 §4 PARTIAL 梯子 = §4.2+§5；v1 §5 FAIL 架构 = §4.3；
v1 §7 消费者 = Z-3/MP-1p/W4-2；v1 §8 并行任务 = §3 Z 系列。冲突时以预注册为准。
