# R4Det 全证据瓶颈审计与一个月改进总计划（2026-10-25 → 2026-11-25）

> **定位**：本文是跨全部研究线的**瓶颈总账 + 一个月作战地图**。写法：先逐条核对
> 全部既有证据（§1 证据底账），再给出当前唯一有效的参照系（§2），然后对每一个
> 可能的瓶颈写一张完整分支树卡片（§4），最后合成月度排程与决策闸门（§5–§6）。
> **优先级关系**：任何具体实验的预注册（`docs/*_prereg_*.md`）> 预测线专计划
> （`docs/prediction_line_plan_20261025.md`）> 本文档。本文与它们冲突时，以预注册为准。
> **口径纪律**：本文所有 AP 引用均标注来源 §；区间均值 = fixed window ep12–16 五轮等权
> （不完整时写明跨度与 n）；全轮峰值 = 值@ep；best saved 只用于 checkpoint 可用性。

---

## 0. 一页结论（先看这里）

**当前主线（唯一合法对照臂）**：corrected-dataflow 最终源码（`b403963`）下的
**N3/BPTT0 matched 24e seed0：ep12–16 = 38.5453 / 全轮峰值 42.1409 @ep9 / best saved 41.3900 @ep18**
（§151/§150）。legacy 时代的 43.1449 / 40.44 三 seed 均值是**旧数据流**上的数字，
**禁止**与 corrected 家族混表（§152.5、§157）。

**按证据强度 × 成本排序的五个真实提升杠杆**（全部有复现或机制证据，详见 §4 卡片）：

| 排序 | 杠杆 | 已有证据 | 状态 | 预期量级（诚实） |
|---|---|---|---|---|
| 1 | **Q 集成进完整训练**（BN-04） | 两 seed +0.4535 复现、4e 稳定、集成 preflight PASS（§154–156/§158） | 待 3 卡 24e | +0.3~+0.5（Truck 主、Car 2D/BEV 有回退） |
| 2 | **互补读出组合移植**（BN-15） | 两 reader seed +1.114/+1.169（legacy 冻结 source，§123） | 待独立确认+移植 | +0.5~+1.0（若移植成立） |
| 3 | **readout 契约重设计 arm R**（BN-01） | Case B 机制证据链最硬（§104.37–39）；设计已冻结未跑 | 待 12e screen | 机制解锁型：不保证 AP，但解锁降维/长窗口/z 监督 |
| 4 | **Car z/高度定向监督**（BN-03） | 近失配 70.3% BEV 已过线、z 单臂 oracle 62.9%（§110.3） | 从未按此靶点做过 | 单独 +0.3~+1.0（Car strict 25% 权重） |
| 5 | **Drop-Pred 机制线**（BN-02） | §107 探针框架 + 三连败归因完整；正在跑（§160） | 12e 运行中 | 论文主线价值 > AP 价值 |

**测量红线**（§111，约束一切结论）：本仓库 ep12–16 窗口的纯 seed 效应可达 **+2.2**，
当前当期可分辨量级 = Overall ≥ +1.5（逐 epoch 同 seed 配对）/ ≥ +2.2（窗口口径）。
**除杠杆 2（+1.1，接近但未过线）外，上述每个单项杠杆都低于单臂可分辨门槛**——
因此一个月的正确策略是：**配对 seed 设计 + 杠杆组合叠加**，而不是单项放大。

**弹药库**：§12 给出 **72 张实验卡（EXP-01~72，合计约 70 次训练 + 5 个零训练探针）**，
§13 是组合收官矩阵，§14 是 30 天双轨槽位表（**GPU4×30 槽 + 三卡×30 槽**，含候补池与
选卡规则），§15 是自助判读手册（签名→归因→下一张卡），§16 是单卡预注册模板，
§17 是月后备选池。每天开工顺序：查 §14 当日槽 → 拉 §12 对应卡 → 用 §16 写 mini 预注册 →
跑 → 用 §15 判读 → 回填 §11。

**三个正在跑 / 将出结果的裁决**（写文时快照，见 E24–E26）：
1. GPU4 Drop-Pred 12e（§160）：ep1 内 `stat_clamped_ratio` 已从 0.47 漂到 **0.91**（T-A 签名苗头）；
2. GPU5/6/7 B1（N4 基线裁决）：ep12–16 暂态 **37.48** vs N3 38.5453，趋向"维持 N3 / 悬置"分支；
3. 未入账的 SWA pilot：**朴素权重平均为负**（SWA(ep14,18) 40.9758、SWA(ep12–24) 40.4245 vs
   control 41.3955）——checkpoint 策略只剩 EMA / BN-recal 两条分支（BN-13）。

---

## 1. 证据底账（逐条核对，E01–E30）

> 核对方式：全部数字直接取自 `docs/training_runs_full.md` 对应 §节原文；带 ⚡ 的三条
> （E24–E26）是本轮直接从 `/data/lurui/work_dirs/` 运行日志重新抽取的活体读数，
> 其中 E24 此前**没有任何文档记录**，需按 §9 补记。可信度列：A = 有 bit-exact/复现
> 门控或双代码路径交叉验证；B = 单次运行但门控齐全；C = 单次/进行中/未闭环。

### 1.1 反事实与机制电池（冻结 checkpoint 推理期干预）

| 编号 | 结论（关键数字） | 来源 | 可信度 | 关联瓶颈 |
|---|---|---|---|---|
| E01 | 历史被真实使用：shuffle_history −7.18、reverse −3.70、prior_only −9.24、shuffle_z −13.71、current_only −17.83、zero_history −20.46、direct_only −39.30、zero_z −39.53（reference 42.2445，全 val 2040 帧/臂；identity bit-exact、state_sha 16 臂不变） | §104.37.3 | A | BN-01/09/10 |
| E02 | 残差量级失控：residual/raw = **7.91×**（median 8.085）；残差能量 **85.6% 为样本无关公共图**（specific 14.4%，但特异 RMS≈0.41 仍是 raw RMS 0.164 的 2.5×）；h_t/z_t 同构（80%/20%） | §104.37.4–5、§104.38.6 | A | BN-01 |
| E03 | Case B（head 依赖残差绝对幅度）：α 扫描 0→2.9495 / 0.5→34.3706 / 0.75→42.0423 / **0.9→42.7266(+0.48)** / 1.25→37.3926 / 2.0→16.1439 / 4.0→0.7300；可用带宽仅 [0.75, 1.1]，无平台 | §104.38.4、§104.39 | A | BN-01 |
| E04 | 公共图不可扣：β=0.25 −0.31 / 0.5 −4.55 / 1.0 → 2.7368（比残差清零 2.9495 还差）；随机置换图 0.0784；mapA/B 交叉极差 0.040 ⇒ 公共图是真实载体不是偏置 | §104.38.5 | A | BN-01 |
| E05 | 历史深度 k=2 饱和：k=0 24.41 → k=1 40.10（+15.68）→ k=2 42.27（+2.17）→ k=3 42.24（−0.02）；丢最近帧 −2.09 ≈ 只留 1 帧 −2.15 ⇒ 起作用的是最近一帧 | §104.37.7 | A | BN-09 |
| E06 | KL 通道死：ep12–16 **99.81% 元素零 KL 梯度**（clamped_ratio 0.9981）；prior 头 ep1–2 后基本冻结；recon 只占总 loss ≈0.18%；训练真采样 σ_q≈0.115–0.122（z RMS 的 27–34%），部署取 μ_q 确定性 | §105 | A | BN-02/10/11 |
| E07 | prior 不是预测器：h=1 prior cal_r2 **0.4917 < persistence 0.5553**（win 0.439）；h=2 0.2529 < 0.3106（win 0.454）；same_frame 0.9028 是共享 h_t 假象；最强格 arm A（GP-MSF+BPTT1）复测 0.5134 < 0.5925，gap 反扩到 −0.0792 | §107.2/107.8 | A | BN-02 |
| E08 | 预测监督三连败：BalancedPredictive v1 ep12 gap −0.0353/win 0.423（prior 0.49→0.74 但 persistence 同步变强）；v2（pred_weight=3+KL 恒满）更差（峰值 40.1773@ep9）；MCI-Pred 窗口 40.4694/峰值 42.0882@ep15 但 G2 探针缺失 UNRESOLVED；arm P 判负归档 | §107.9、§116、§135、§136 | B | BN-02 |
| E21 | GP-MSF 选择机制不学：‖proj‖ ×3.4 而输出效应恒 ~3% rel-L2 且略降；no_r2c 只值 0.0059（20%）vs no_i2r 0.0294（98%）；雷达证据仅覆盖 0.99% BEV 格 / 7.2% 行；层级 softmax 近均匀；BPTT0/BPTT1 的融合权重逐轮差异 <0.75% | §110.4–110.5 | B | BN-12 |
| E24 ⚡ | **SWA pilot（未入账）**：control ep18 41.3955（≈producer 41.3900 ✓）；SWA(ep14+ep18) **40.9758（−0.42）**；SWA(ep12..24 偶数) **40.4245（−0.97）**；control 的 BN-recal 评估中断未出数。产物在 `swa_pilot_n3_bptt0_postfix_20261024/`，工具未提交 | 本轮日志抽取 | C | BN-13 |

### 1.2 训练级消融（matched / 多 seed）

| 编号 | 结论（关键数字） | 来源 | 可信度 | 关联瓶颈 |
|---|---|---|---|---|
| E09 | 随机件必要性未定：KL0 三 seed 配对均值 −1.05（seed2 单点 −4.03）；Deterministic / FixedNoise / Posterior-only 均低于 KL0；**同容量三臂对照（RSSM × posterior+noise × deterministic）从未跑** | §22–§25、§105-② | B | BN-10 |
| E10 | recon 贡献未证：数值上可忽略（0.18%），但 recon-off 全 val AP 单变量消融从未做；§50 低维未来目标两次直接负结果（−6.5/−6.9） | §105-①、§50 | B | BN-11 |
| E11 | BPTT1 无益且有前科：最终源码 N3 上 BPTT1−BPTT0 = **−0.3191**（峰值 39.4481@ep6 vs 42.1409@ep9；Truck +5.05 / Cyc loose −4.10 / Car −0.63 / Ped loose −1.60）；N2 BPTT1 −1.6328；legacy 时代 BPTT1 只是静默默认值（90 个 run 里 76 个没写过这个 key） | §151、§153、§104.29 | A | BN-08 |
| E12 | commit 链审计：`459f3f2` 单独 −2.3463，`a502959`（validity 透传）恢复 +2.3953，完整修复包 window-neutral（+0.0490）/ 峰值 −2.0759 ⇒ 修复不是免费午餐，峰值搬家 | §157 | B | BN-07/参照系 |
| E13 | 数据流修复包 +2.5345（Truck +3.34、Cyc loose +7.01、Car +0.01、Ped loose −0.22）；最终代码回放 pre checkpoint 仅 +0.0300 ⇒ 不是评估口径造成的 | §150 | A | 参照系 |
| E14 | Q 线（per-class rotated-3D-IoU quality 重排）：corrected producer 上 seed0 **+0.4549**、seed1 **+0.4520**（两 seed 均值 +0.4535，逐类方向完全一致）；4e 固定 endpoint +0.4275 且 ep3/4 持续；Truck +1.42~1.47 / Car +0.60~0.67；**代价**：Car BEV −0.38~−0.52、Car 2D −0.14~−0.35、51/81 项为负；完整集成 100-iter preflight 全 PASS（训练/梯度/Q-off 逐位等价/Q-on 部署） | §154–§156、§158 | A | BN-04 |
| E15 | 互补读出（冻结 legacy source，Car 几何 + Truck 质量固定 reader）：组合 43.26812（+1.13932）、全记录峰值 43.3995；双新 reader seed 复核 +1.11410 / +1.16926（峰值 43.5257/43.4918）；过 +0.8 保留门、未过 +2 门；**同 source 已查看 val，非独立确认** | §122、§123 | B | BN-15 |
| E19 | 评测分辨力：窗口 seed sd 1.35、3v3 非配对 ±3.05；纯 seed 效应最高 **+2.218（窗口）/ +1.531（逐 epoch，20/21 为正）**；窗口 n_eff≈1.3（不是 5）；挪窗口可把同一臂 Car 效应从 +0.06 翻到 +4.85；GP-MSF 两臂（+0.17/+0.79）均低于当期可分辨量级；§111.8 修正：门槛是"当期可分辨量级"，每轮须在同配方同期 seed 上重估 | §111 | A | BN-06 |
| E30 | 早期 N 帧消融（legacy 18e，协议最差时代）：N2→3 +0.50、N3→4 −0.22；hdim128 需 N4 解锁（N3 下 −1.40）；N=2 GRU baseline 34.50 ≥ 所有 RSSM 变体（33.54–34.27）；velocity 分支注入（action_dim=0）与 deformable align 消融**至今未做** | §8 | C | BN-07/16 |

### 1.3 误差结构（GT 级归因，只读）

| 编号 | 结论（关键数字） | 来源 | 可信度 | 关联瓶颈 |
|---|---|---|---|---|
| E16 | Car 3D 税 = 垂直几何：三 seed 基线 Car 税（BEV−3D）均值 **15.88**；strict 近失配 710 个中 **70.3% 的 BEV 已过 0.5 线**（失败不在平面位置）；oracle 单臂修复：z 62.9% / h 26.9% / size 15.6% / 除 xy 全修 93.4%；far（IoU<0.25）是另一回事（中位 |x|=1.46m，召回/定位问题） | §110.2–110.3 | B | BN-03 |
| E17 | Truck 税 = 尺寸：近失配 \|A\| 中位 **2.02 m**；size+h oracle 67.0%、h-only 59.7%；尺寸-only 可学习修复 16e 机制门 FAIL（median size-IoU gain 0.000486，门 >0.05）；class-aware 切换 oracle 仅 +0.0526，782 个 non-TP 中 531 个第一瓶颈是 raw 几何 <0.5 | §110.3、§134、§137 | B | BN-04 |
| E18 | Ped/Cyc 税在匹配/分类不在几何（税仅 2.93/1.91）：Ped 416 个 unmatched GT 的最佳伙伴是 Cyclist 框（159 个）；Ped strict 全模型都坏（0.10–0.31）但 Overall 用 loose（26.95）；雷达支持稀薄：Ped 407/999 GT 零雷达点、226 个仅 1–2 点 | §110.3、§112.2 | B | BN-05 |

### 1.4 协议 / 评估 / 效率

| 编号 | 结论（关键数字） | 来源 | 可信度 | 关联瓶颈 |
|---|---|---|---|---|
| E20 | 评估链端到端无损：GT 灌入达 102.5 理论上限（Layer A 81/81）；完整导出链 3D/BEV=101.25（短缺=495 个合法过滤，归因封闭）；**2D=89.57 是 3D 投影口径的固有天花板**，横向比 2D 须注明 | §159 | A | BN-17 |
| E23 | 吞吐：1.683 s/iter（前向占 76%）；epoch 64.9 min（train 53.4 + val/eval 11.5，其中 IoU/AP 后处理 8.2 min 纯 CPU）；anomaly off 2.58×（数值不变）；numba-jit eval 29.1×（81/81 逐位同）；workers 2→4 省 ~51 ms/sample；burn-in 跳 decoder/proj/KL 零风险 2.4%；7 帧 clip 复用观测前向上限 2.29×（未做）；bs4 崩塌前科（ep5 7.41）禁用 | §104.25–§104.26、§104.15 | A | BN-14 |
| E26 ⚡ | B1（N4 BPTT0 postfix）进行时：ep1–19 完整，**ep12–16 暂态 37.4849**（n=5）vs N3 38.5453 ⇒ Δ 暂 −1.06；ep20 在训；预登记门：双口径 Δ≥+0.8 采纳 N4 / (−0.5,+0.5) 维持 N3 / 其它悬置等 seed1 | 本轮日志抽取、§预注册 20261024 | C | BN-07 |
| E27 | head 无归一化：`shared_stem=False`、conv_cls/conv_reg 为无 norm 1×1 ⇒ logits 对 α 严格仿射，这是 Case B 的代码级根因 | §104.39 | A | BN-01 |
| E28 | 单卡/三卡口径不可比（BN/有效 batch）；单卡 12e 只做机制门与自比 | §116/§135 | A | 全局 |
| E29 | 与 DreamerV3 非同类：空间状态 2680× 于 Dreamer；free_nats 逐元素 vs 求和后 floor，语义不同；可借用训练语义，不可借用结构正当性 | §104.35 | A | BN-02/10 |

### 1.5 进行时（写文快照 2026-10-25 晚）

| 编号 | 状态 | 来源 | 关联 |
|---|---|---|---|
| E25 ⚡ | Drop-Pred 12e（GPU4，§160）：冒烟 clamped_ratio 0.498（落带）；**ep1 iter50 0.466 → iter1450 0.91**，已漂出预注册 30–70% 激活带 = T-A 签名苗头（kl_raw 0.34 < floor 0.5 ⇒ posterior 向 prior 收敛、蒸馏通道重新闭合）；obs_drop_frac 0.24 健康；pred_loss 0.0079 在学；loss/grad 正常 | 本轮日志抽取 | BN-02 |
| E26 ⚡ | B1 见上；B2（N4 BPTT1）将在 B1 完成后自动接力（§预注册 20261024 链） | 同上 | BN-07/08 |

---

## 2. 参照系与口径红线（所有计划共用）

**唯一合法主线对照臂**（corrected dataflow、final source `b403963`、DDP3、bs2×GA2、seed0、24e）：

| 臂 | ep12–16 | 全轮峰值 | best saved | 出处 |
|---|---:|---:|---:|---|
| **N3 BPTT0（主线基线）** | **38.5453** | **42.1409 @ep9** | 41.3900 @ep18 | §151 |
| N3 BPTT1 | 38.2262 | 39.4481 @ep6 | 39.4481 @ep6 | §151 |
| N3 BPTT1 @459f3f2（仅归因用） | 35.8309 | 39.3619 | — | §157 |
| N2 BPTT1 | 36.5934 | 40.0807 @ep6 | 40.0807 @ep6 | §153 |
| Q-on endpoint（同 producer 诊断性，非独立训练） | — | — | 41.8449（+0.45） | §154–156 |

**不可比警告**：
1. legacy 家族（no2d_igdr 三 seed 39.28/41.92/40.12、峰值 43.1449@ep15；GP-MSF BPTT0 40.61；
   arm A 41.23/峰值 42.11；box-query 组合 43.2–43.5）全部是**旧数据流**数字，只可与同代内部比。
2. 单卡 12e 家族（BalancedPred v1 峰值 42.93 等）自成一体（E28）。
3. 2D 指标有投影口径天花板（E20/BN-17），任何 2D 结论必须注明。
4. 判定门：效应量 vs **当期** seed 零假设（E19），配对 d_i 报告；每轮实验在同配方同期 seed 上重估门槛。

---

## 3. 瓶颈全景（17 张卡，4 层）

```
L0 测量与协议     BN-06 分辨力/判定协议（横切一切）  BN-17 2D 口径天花板（记录）
L1 检测头/读出    BN-01 readout 残差契约   BN-03 Car 垂直几何   BN-04 Truck+Q
                  BN-05 Ped/Cyc 分类       BN-15 互补读出       BN-13 checkpoint 策略
L2 RSSM 时序机制  BN-02 prior/KL（预测线） BN-07 N3/N4 裁决     BN-08 BPTT 信用分配
                  BN-09 历史深度/长窗口    BN-10 随机件三臂     BN-11 recon 消融
                  BN-12 GP-MSF 选择机制   BN-16 velocity/align_z 未试点
L3 工程使能       BN-14 吞吐与评测效率（多 seed 的 enabler）
```

优先级（本月执行序）：**BN-02（在跑）> BN-04 > BN-07（在跑）> BN-15 > BN-06（贯穿）
> BN-01 > BN-03 > BN-13 > BN-14 > BN-10/11（视 GPU 余量）> BN-05 > BN-08/09/12/16（后置/条件触发）**。

---

## 4. 瓶颈卡（每张含完整分支树）

### BN-01 readout 残差契约（Case B）——机制证据最硬的结构瓶颈

**证据链**：E02（7.91× 残差 + 85.6% 公共图）、E03（α 无平台、带宽 [0.75,1.1]、峰值 α≈0.9）、
E04（公共图不可扣、β=1 比清零还差）、E27（head 无 norm ⇒ logits 仿射）、
E01（direct_only/zero_z ≈3 AP ⇒ 残差即主表征）。
**判断**：head 的输入契约是 `raw + 7.9×残差`，不是"raw 上做时序精修"。它单独可能不直接
掉/涨 AP（当前契约运行点近最优），但它**绑架量级**，使 h/z 降维、seq_len 拉长、z 内容改进
都无法以干净方式进入 head（§104.38.9 判定：先 readout 后降维）。
**提升空间**：机制解锁型 + α≈0.9 处 +0.48 说明 head 对残差强度的响应未被校准到最优。

**改进计划（分支树）**：
- **R-0（零 GPU，半天）**：冻结 ckpt 上复算 §104.37/38 电池的**corrected producer 版**
  （现有全部证据在 legacy seed1 ep16 上）——同一探针对 N3 BPTT0 ep18 跑 reference/
  identity/α∈{0.75,0.9,1.0,1.25}/β=1 十臂 ≈2 h GPU4。若 corrected 家族残差比显著
  <7.9× 或 α 曲线出现平台 ⇒ Case B 已被数据流修复部分缓解，R-1 降级；若同型 ⇒ R-1 保持 P0。
- **R-1 arm R（RMS 去耦合残差读出，设计已冻结于 todo.md「臂 R」）**：
  `output = feat + res_scale·(r/rms(r))`（逐样本全图 RMS）；`output_proj` 保持 Xavier
  不零初始化；res_scale 可学习、初值 ≈0.05（初始 residual/raw≈0.3）。
  单卡 12e screen（GPU4，1 天）→ 机制门（冻结 ckpt 重跑 α/β 电池）：
  ① α∈[0.5,1.0] 出现平台（核心门）；② β=1 不再崩到 direct 以下；③ ‖residual‖/‖raw‖≈res_scale
  有界、specific_frac 从 0.144 上升；④ 12e 同轮自比 ≥ 单卡基线 −0.5。
  - 分支 R-1a（机制门过 & AP 持平以上）⇒ 3 卡 24e matched（W3/W4 视排程）+ 解锁 BN-09（seq_len 8）与降维阶梯。
  - 分支 R-1b（机制门过 & AP 掉 >1）⇒ 负结果归档：读出契约不是 AP 瓶颈的证据本身可写
    Analysis 章；res_scale 被训练推回大量级 =「head 确需强时序项」的定量证据。
  - 分支 R-1c（机制门不过）⇒ 检查 res_scale 轨迹与 RMS 退化（除以自身 RMS 在 r→0 时的
    数值稳定性）；只许一次修复重跑，不许扫权重。
- **R-2（R-1 之后的阶梯，各单变量 24e）**：① head 加 norm（conv_cls/conv_reg 前 GN）——
  直接消除 E27 的仿射性；② h/z 通道 256→128→64；③ 空间 248×216→124×108（最高风险，最后）。
- **止损**：R-1c 后本卡冻结，降维/长窗口无限期后置；不回到推理期缩放（E03 已证无工作点）。

**耦合**：BN-09（长窗口）、BN-03（z 监督想进 head 也受此契约影响）、BN-10（三臂对照的读出公平性）。
**排程**：R-0 在 W1–W2 GPU4 空隙插入；R-1 在 GPU4 W2（与预测线分支错峰）或 W3。

---

### BN-02 prior 死亡 / KL 通道——预测线（已有专计划，此处只挂链）

**证据链**：E06（99.81% 零梯度）、E07（prior 输给 persistence，最强格也不例外）、E08（三次
监督尝试未穿门）、E25（drop-pred 运行中，clamped_ratio 已漂到 0.91 = T-A 苗头）。
**判断与计划**：**全部分支树已在 `docs/prediction_line_plan_20261025.md` 冻结**
（PASS→拆消融 A1/A2/A3+seed1；PARTIAL→T-A~T-F 六格修改梯子；FAIL→F-B/F-C/F-D/F-E
架构分支与止损；D1=10/27、D2=11/08 止损、D2b、D3=11/20 集成决策）。本文不重复，只补三条：
1. **E25 的 T-A 苗头已是最高概率分支**：预注册已冻结「若 FAIL 且 clamped_ratio>80%，
   下一次只许动 free_nats 0.5→0.25 单项」——W1 出判决后大概率直接走这一格，提前把
   mini 预注册写好。
2. M1（MCI-Pred ep8/ep16 G2 探针补账，2×1 min）仍是免费彩票，W1 必做。
3. 消费者 C1（`tools/eval_frame_drop.py`）/C2（分歧不确定性，接 nearmiss 工具链）任何
   判决下都做——这是预测线最稳的论文图。

---

### BN-03 Car 垂直几何（z/高度/尺寸）3D 税——从未按靶点打过

**证据链**：E16（Car 税 15.88 = Overall 上限可回收 7.40 的 84% 来自 Car+Truck；70.3% 近失配
BEV 已过线；z 单臂 oracle 62.9%、除 xy 全修 93.4%）、E15（读出组合里 Car 几何 reader 是
有效分量之一）。
**判断**：Car strict 3D 是 Overall 的 25% 权重，且误差集中在 z/h，而**所有历史失败尝试
（§26–§39 Ped 系、§134 Truck 尺寸-only、§137 class-aware）都不是这个靶点**；Q 只重排不修框。
这是"有 oracle headroom（单臂 62.9% × 710 近失配）但从未被单变量打过"的最大空白。

**改进计划（分支树）**：
- **Z-0（零 GPU，1 天）**：用 corrected producer（N3 BPTT0 ep18）的 dump 复算 E16 同款
  近失配分解（工具 `analyze_iou_geometry.py` v2.1 在盘）——确认修复包后 z 仍是主症
  （E16 是 legacy 基线 s0 ep14 的读数）。若主症变了（比如变 size）⇒ 改打对应属性。
- **Z-1（GPU4 12e screen，1 天）辅助 z/h 回归头**：head 侧加 per-anchor 的 z（与 h）
  辅助回归分支，target = GT z/h，损失只加在正 anchor 上；与 Q 分支同框架（`conv_iou`
  旁边加 `conv_zh`），**单变量**。判据：冻结主干预参、val 上 Car strict 近失配子集的
  z 中位误差下降 ≥20% 且 Car 3D strict ≥ −0.2。
  - 分支 Z-1a（z 误差降 & AP 不掉）⇒ 与 Q 联合（BN-04）进 3 卡 24e 集成臂。
  - 分支 Z-1b（z 误差降 & Car AP 反掉）⇒ z 预测质量与 cls/box 耦合受损，降权 λ 单格重试
    （只一次）；仍失败 ⇒ 负结果归档，转 Z-2。
  - 分支 Z-1c（z 误差不降）⇒ 表征里没有可用 z 信息 ⇒ 转 Z-2（观测侧）。
- **Z-2（观测侧分支）**：高度信息在 lifting 时被均值化（`R4Det.py:829–830` 取高度均值，
  方向 3 遗留）——接 todo 方向 3 的最小版：多高度假设（2–3 层）只加在 LSS lift，
  对照单变量。成本高（改观测管线），仅 Z-1c 后启动。
- **Z-3（组合分支）**：Z-1a + Q + 互补读出（BN-15）三者都过各自门后的合并 24e——
  这是"Car 税"的完整攻击面。
- **止损**：Z-1 两格内无 z 误差改善即冻结本卡，把 Car 税写入 Analysis 章（oracle 分解
  本身是论文素材）。

**排程**：Z-0 W1–W2；Z-1 W2–W3 GPU4（与预测线梯子错峰，或预测线 D2 止损后顶上）。

---

### BN-04 Truck 排序与尺寸 + Q 集成——当前最实的 AP 主线

**证据链**：E14（Q 两 seed +0.45 复现、Truck +1.4~1.5、集成 preflight PASS）、
E17（Truck raw 几何仍是 531/782 non-TP 的第一瓶颈、尺寸修复已 FAIL 两次）、
E13（数据流修复后 Truck +3.34——Truck 对数据流最敏感）。
**判断**：Q 是唯一双 seed 复现的正杠杆；集成 24e 是本月 3 卡上最确定的一枪。Q 治排序
不治 raw 几何——Truck 尺寸回归的raw修复已两败（§134/§137），短期不再打 raw，靠 Q 吃排序
红利 + BN-03 的 z/h（Truck h-only oracle 59.7% 也很大）顺带覆盖。

**改进计划（分支树）**：
- **Q-1（3 卡 24e 集成 matched，W2）**：配置 = §151 BPTT0 + Q 键（`quality_head_only=False`、
  per-class IoU target、部署 `sqrt(p_cls·p_q)`）。对照臂直接复用 §151 BPTT0（同 config 家族
  同 seed）——**预注册时写明 Q-off 对照是否需要重跑**（源码含 Q 代码但禁用时 preflight 已证
  Q-off 逐位等价 ⇒ 理论可复用，但 24e 级别须以 100-iter preflight 的等价性为据，建议对照
  重跑以堵审稿嘴，除非 GPU 紧张）。判据（预登记）：窗口均值 + 配对逐 epoch，Car 2D/BEV
  回退如实报告；主门 Overall Δ ≥ 0（集成不丢 Q 的收益）且 Truck Δ ≥ +0.5。
  - 分支 Q-1a（过门）⇒ W3/W4 补 seed1（三卡）；同时与预测线载体组合预注册（D3 输入）。
  - 分支 Q-1b（收益消失 / 回退超门）⇒ 归因：联训下 Q 目标与 cls/box 梯度互扰——冻结
    producer 两阶段部署（先训完再 Q-only 2e，即 §154 协议产品化）作为 fallback 发布路径；
    联训只留分析章。
- **Q-2（部署侧免训练小杠杆，GPU4 半天×N）**：Q-on 后再做 pre-topK 预算 × Car/Truck
  分离 NMS 参数微调？——**禁止**：§129–133 已证候选预算/legacy quality 重排不兑现 AP，
  该方向关闭。Q-2 只保留一条：`sqrt(p·q)` 的融合指数 γ∈{0.5,1} 两点对照（若 preflight
  未覆盖），一次性、预注册。
- **止损**：Q-1b 后 Q 线收口为"两阶段部署 + 分析章"，不再投入联训变体。

**排程**：Q-1 W2 三卡（B2 结束后立即）；种子与组合 W3–W4。

---

### BN-05 Ped/Cyc 分类混淆与相机侧小目标

**证据链**：E18（Ped↔Cyc 混淆 159 个、Ped 407/999 零雷达点、税在分类不在几何）、
E30（Ped strict 全模型都坏）。历史失败：§29–§39 Ped 专项全家桶、§44 Cyc 分类分支近似踩线未过。
**判断**：Ped loose 26.95 / Cyc loose 47.44 是 Overall 的两个 25% 权重；Ped 是相机侧问题
（雷达盲），改进路径与 Car/Truck 完全不同。优先级中等——因为历史在此类目消耗巨大且全败，
需要新证据再动手。

**改进计划（分支树）**：
- **P-0（零 GPU，W1）**：在 corrected producer dump 上复算 E18 的混淆矩阵与雷达支持分层
  （`analyze_arm_pair.py` + §112 分层已冻结）。产出：Ped/Cyc 混淆是否仍是 corrected 家族
  主症；Ped far/近失配比例。
- **P-1（条件触发）混淆定向分类残差**：A/A2 的 logits residual 家族（§71–75）当年机制门
  未全过——**不复活**。新路径只在 P-0 显示混淆仍 ≥100 例时启动：类条件温度/边际校准
  （零训练：val 校准集上 per-class score 温度，train/val 切分须防泄漏——**先写清数据切分
  再做**，这是当年 §122 的教训）。
- **P-2（相机侧，高成本后置）**：Ped 零雷达点 40% ⇒ 提高图像分支对小目标分辨率
  （输入分辨率/多尺度 head）属大改，仅在 BN-01 R-1a 成立后随 head 重设计一起评估。
- **止损**：P-0 若显示混淆 <50 例或已不是主症 ⇒ 本卡冻结，Ped 税写 Analysis。

---

### BN-06 测量分辨力与判定协议——一切结论的天花板

**证据链**：E19 全表。
**判断**：这不是模型瓶颈，是**认知瓶颈**：效应 < +1.5/+2.2 的任何单臂结论在本仓库都
不可分辨。它决定了本月所有计划必须用：同 seed 配对 d_i、G2 机制门先于 AP、组合杠杆。

**改进计划（贯穿月）**：
- **M-A（W1 起，纪律）**：所有新 run 预注册必须写三件事：① 同 seed 对照臂是谁；
  ② 报配对差 d_i 分布（不只两侧窗口均值）；③ 当期 seed 零假设重估计划（同配方同期
  ≥2 seed 时）。§111.7 的 G1–G4 阶梯作为强制模板。
- **M-B（W1–W2，零 GPU）**：把 `analyze_eval_power.py` 接到 corrected 家族——N3/N4 B1
  （seed0）+ Q 集成（seed0/1）+ B2 完成后，用同族多臂重估"当期可分辨量级"（B1/B2 是
  同配方不同 seq_len，可当近似零假设参考；严格做法仍需同配方双 seed）。
- **M-C（W3–W4）**：胜出组合补 seed1 的预算在月排程里**预留且不可挪用**（这是把
  "掷骰子"变"有门禁"的唯一硬保证）。
- **产出**：论文 Analysis 章的"评测分辨力自审"小节本身是加分项（E19 已是现成素材）。

---

### BN-07 N3/N4 基线裁决——本周自动出结果，三分支预案

**证据链**：E26（B1 暂态 −1.06）、E30（legacy 时代 N4 需 hdim128、N3→4 ≈ 0）、
E12（459f3f2 事件说明旧 N4 家族数字不可迁移）。
**预案（B1/B2 完成后按 §预注册 20261024 判）**：
- **分支 7a（Δ∈(−0.5,+0.5) 维持 N3）**：主线留在 N3；N4 家族只写 legacy 对照章；
  省 15–25% 训练时长的红利记入 BN-14。
- **分支 7b（其它/悬置）**：**不补 seed1**（当前证据下 N4 无先验优势，补 seed 纯烧卡）；
  记录悬置，主线留 N3；若未来 BN-09 长窗口立项，seq_len 的容量问题届时一并裁决。
- **分支 7c（意外 Δ≥+0.8 双口径）**：采纳 N4 为新基线，后续所有 matched 在 N4 上做，
  并立即排 N4 seed1。
- BPTT 复刻臂（B2）无论结果只记录方向，不再追加（E11 已三重负证据）。

---

### BN-08 BPTT / 时序信用分配——负结果链完整，只留一个条件触发口

**证据链**：E11（最终源码 −0.32、N2 −1.63、静默默认前科）、E22（BPTT3/真流式/4 帧全监督
阶梯从未立项）、§104.32.1（BPTT0 下递归边零梯度 ⇒ h_t≈g(当前观测) 的最省力解）。
**计划**：本月**不立项**（预测线计划禁止事项 #2 同源）。唯一重开条件：BN-02 的 F-D 分支
（带压力的长窗口满 BPTT，§104.33 预登记框架）被触发时一并做；或 BN-01 R-1a 成功后
"readout 修复 × BPTT"作为交互消融（论文 Ablation 需要 BPTT 行，直接引用 §151 即可，
不重跑）。

---

### BN-09 历史深度 / 长窗口（seq_len 8）——前置条件明确

**证据链**：E05（k=2 饱和、k=2→3 ≈ 0）、§104.36.4（成本模型：+50–80% 时长、显存增幅小）、
§104.38.9（长窗口排在 readout 之后）。
**计划**：触发条件 = BN-01 R-1a（readout 过机制门）**且**（BN-02 预测线出现"4 帧上下文内
persistence 太强"的 T-F/F-D 信号）。执行：seq_len 4→8 单变量 24e，100–200 iter 资源冒烟
先行；判据预注册窗口均值 + k-深度探针复测（看饱和点是否从 k=2 后移）。本月大概率不启动
——写在此处是为了防止"闲了就想拉长窗口"（E05 已证当前契约下边际 ≈0）。

---

### BN-10 随机件必要性三臂——论文 Method 的地基消融，一直欠着

**证据链**：E09（KL0 −1.05 三 seed，但 Deterministic 等替代品更差 ⇒ 随机件可能有用但
从未同容量对照）、E06（σ_q 是 z RMS 的 27–34%）、E29。
**计划**：{完整 RSSM} × {posterior+noise} × {deterministic} 三臂 matched 24e（3 卡 ×3 槽，
W3 或 W4 视预测线/排程余量；若 GPU 紧张，降级为 12e 三卡 screen + 胜者 24e）。
判据：窗口均值 + 配对；这是论文"为什么用 RSSM 而不是 GRU"的必答行（E30 显示 N=2 GRU
当年还略胜）。**若三臂无差 ⇒ RSSM 叙事收缩为"时序特征平滑器"+ 预测线机制章**，这本身
是重要论文决策，值得 3 槽预算。

---

### BN-11 recon-off 消融——最便宜的决定性实验之一

**证据链**：E10（recon 0.18% 从未消融；它是 z 的观测锚假说未证）。
**计划**：GPU4 单卡 12e recon-off（单变量，机制门：z 特异能量 specific_frac、
shuffle_z AP 敏感度对比主线同点）→ 若单卡内 z 塌缩（specific_frac 骤降）⇒ recon 是锚，
论文保留并写明；若无差 ⇒ 候选裁支（简化部署）。W2–W3 GPU4 空隙插入，1 天。

---

### BN-12 GP-MSF 选择机制——效应低于分辨力，只留读出侧遗产

**证据链**：E21（范数长 3.4× 输出不动、门控停初值、雷达证据 0.99% 格）、E19（+0.17/+0.79
未过线）。
**计划**：本月不追加训练。保留动作：① G3 反事实电池（CPU 工具已就绪，GPU 侧待排空，
§112 预登记还在）在 corrected producer 上跑一次 no_branch/no_r2c/no_i2r——
若 no_branch ≈ 0 ⇒ 论文把 GP-MSF 归入负结果/分析章，主线回 ConcatConv；若 no_branch
明显负 ⇒ 保留为"融合存在性"证据但效应写为 < 分辨力。② 教训入库：新融合模块必须过
G2（门控在学）才准 24e——这条已并入 BN-06 的 M-A 纪律。

---

### BN-13 checkpoint 策略——SWA 已负，只剩 EMA / BN-recal 两分支

**证据链**：E24（SWA 朴素平均 −0.42/−0.97，且窗口越宽越差——与 §157"峰值搬家"一致：
corrected 家族不同 epoch 的权重已不同相）、E12（峰值 42.14@ep9 无落盘权重——
checkpoint interval=2 漏峰是结构性的）。
**计划**：
- **C-1（收尾 E24，GPU4 半天）**：把 BN-recal（对 control ep18 重校 BN running stats）
  中断的评估跑完；SWA×BN-recal 组合也跑一次（SWA 权重 + 重校统计是标准组合，
  E24 只测了裸 SWA）。若 SWA+recal 仍 < control ⇒ 本线关闭，结论"corrected 家族
  checkpoint 不可平均"写入记录（需按 §9 补账）。
- **C-2（EMA，W2–W3）**：若 Q-1a 集成臂开跑，给该 run 挂 EMA hook（decay 0.999，
  预注册）——训练内 EMA 与事后 SWA 不同相问题部分免疫，且零额外 GPU 槽。
- **C-3（规则修补，零成本）**：未来正式 run `checkpoint_config.interval=1`（drop-pred
  已是）或 eval interval 对齐；峰值无权重的问题在论文报口径里已有"全轮峰值"兜底，
  只需保证 best saved 不离峰值 epoch 太远。

---

### BN-14 吞吐与评测效率——多 seed 策略的 enabler

**证据链**：E23 全表（已落袋：anomaly off 2.58×、jit eval 29.1×；未落袋：workers 2→4、
burn-in 跳 2.4%、val interval 1→2、7 帧 clip 复用 2.29× 上限、backbone 同样本合并 3–8%）。
**计划**（只做不动语义的，全部先 A/B 等价验证）：
- **T-1（W1，零风险）**：`workers_per_gpu 2→4`（51 ms/sample）+ `evaluation.interval 1→2`
  与 ckpt interval 对齐——在下一个全新 run（Q-1）启用并在预注册写明代际；旧 run 曲线
  不回溯拼接。
- **T-2（W2）**：burn-in 帧跳 decoder/output_proj/KL（2.4%，验收：`detach_state=False`
  路径必须不生效，先单测后入 run）。
- **T-3（W3+，视余量）**：同样本内 4→1 backbone 合并（3–8%，需逐帧 img/bda 逐位等价
  验收，风险中）；7 帧 clip 复用属协议变更，本月不做。
- **收益口径**：以上合计 ≈8–12% 时长 ⇒ 24e 从 ~15h → ~13h，三卡月槽位 +1~2 个。

---

### BN-15 互补读出独立确认与移植——第二强 AP 杠杆的临门一脚

**证据链**：E15（+1.114/+1.169 两 reader seed，过 +0.8 未过 +2；同 source 已查看 val）。
**判断**：这是 legacy source 上**无需重训**的 +1.1，但三点未闭环：非独立 source、未见数据
（test 未碰）、corrected producer 上未验证。
**计划（分支树）**：
- **L-0（W1–W2，GPU4 1 天）**：把固定组合 reader 原样搬到 corrected producer
  （N3 BPTT0 ep18）做 off/on 对照（协议同 §154：冻结、2040 帧、81 项）。
  - 分支 L-0a（Δ ≥ +0.5）⇒ 与 Q 叠加测试（Q-on + reader-on 同 checkpoint，读出组合与
    分数重排是否正交——**这是组合杠杆成立与否的关键实验**，1 天）。正交 ⇒ W3/W4 进
    3 卡集成臂（Q+reader 联合或两阶段）；不正交（收益重叠 >50%）⇒ 择优单项。
  - 分支 L-0b（Δ ∈ (0,+0.5)）⇒ 移植衰减，按比例缩预期，只并入两阶段部署。
  - 分支 L-0c（Δ ≤ 0）⇒ legacy 专属现象（可能依赖旧数据流的框分布），归档关闭，
    E15 只写 legacy 分析章。
- **L-1（W3，条件）**：若 L-0a 成立——独立 source 复核（用 B1/N4 或 Q 集成臂的 producer
  重做一次 reader off/on），消除"同 source 查看过 val"的泄漏嫌疑；论文引用必须等这一步。
- **止损**：L-0c 即关；L-1 不成立则降级为"val 内重排工具"不入主表。

---

### BN-16 velocity/Doppler 注入与 align_z 疑点——两个从未打过的便宜试点

**证据链**：E30（action_dim=0 从未变过；velocity 注入在 §8 就是待办）、§107.4
（align_z 对 mu_q 的逐通道 cal_r2 仅 0.099 的疑点，口径警告：未做通道混合不变检验）。
**计划**：
- **V-1（W2 GPU4 半天）**：align_z 通道混合不变检验（reduced-rank regression / CCA，
  纯只读探针）——若对齐确实在毁信息 ⇒ 对齐分支是隐藏瓶颈，BN-01 R-1 一并考虑绕开；
  若是口径假象 ⇒ 关闭疑点。这是 §107 遗留的最后一块拼图。
- **V-2（条件触发）**：velocity/Doppler 作为 RSSM action 输入（ego-correct 后，§77），
  仅当 BN-02 F-B（MCI+drop）分支启动时顺带做（MCI 结构天然带 innov 通道），不单独立项。

---

### BN-17 2D 指标口径天花板（记录性，不投改进）

**证据链**：E20（2D=89.57 天花板，3D 角点投影 vs 标注框的包络差）。
**处置**：所有对外 2D 数字加脚注；论文主指标维持 3D moderate 不动摇；不投任何改进预算。

---

## 5. 一个月总排程（2026-10-25 → 11-25）与 GPU 预算

> 本节是**周粒度骨架**；逐槽执行以 §14 的 30+30 槽位表为准（三卡轨在 §14 已扩为 30 槽，
> 本表三卡列只列当周必保项，不冲突）。

**资源**：GPU4（单卡：screen/探针/工具，12e ≈1 天/个）；GPU5/6/7（三卡：正式 matched，
24e ≈13–15h/个 with T-1 提速）。Q 线与预测线串行仲裁按各自预注册。

| 周 | GPU4（单卡） | GPU5/6/7（三卡） | 闸门 |
|---|---|---|---|
| **W1** 10/25–11/01 | Drop-Pred 12e 完成（~10/26）→ 三点探针 + **D1 判决**；M1 MCI-Pred 探针补账；M2 h=3 探针扩轴；M3 `eval_frame_drop.py`；**R-0 readout 电池（corrected producer）**；Z-0/P-0 近失配复算；C-1 BN-recal 收尾 | B1 完成（~10/26）→ B2 接力（~10/27–28）→ **BN-07 三分支裁决**；空闲后排 **Q-1 集成 24e**（预注册先行，含 T-1 提速键） | D1（10/27）预测线分支选择；B1/B2 裁决 |
| **W2** 11/02–11/08 | 预测线分支执行（拆消融 A1–A3 / T 梯子≤2 格 / F-B）×错峰；**Z-1 z/h 辅助 screen 12e**；**L-0 reader 移植 off/on**；V-1 CCA 探针；BN-11 recon-off 12e（视空隙）；T-2 burn-in 跳过落地 | **Q-1 完成 + 判读**（对照 §151 BPTT0 配对）；空闲槽：BN-10 三臂之一或 Q seed1 前置 | **D2（11/08）预测线止损**；Q-1 判读 |
| **W3** 11/09–11/15 | 预测线载体 seed1 / h=3+rollout 探针扩展；Z-1 分支跟进；L-0a 正交性测试（Q+reader 叠加）；C1/C2 消费者量化 | 预测线 24e matched（D2 过闸时）**或** BN-10 三臂 ×2 / Q seed1（D2 止损时）；R-1 arm-R 12e 若 GPU4 排满可占此槽 | D2b matched 回退判读；R-1 机制门 |
| **W4** 11/16–11/22 | 论文图表（探针曲线/C1 保持率/h=3 衰减/近失配分解）；contingency 1 天 | 胜出组合（Q+reader±Z）**seed1 24e**（M-C 预算，不可挪用）；与 Q/预测线组合的预注册 | **D3（11/20）方法集成决策** |
| **W5** 11/23–11/25 | 补漏、文档收口、负结果归档 | buffer | 月度复盘 |

**冲突规则**：三卡槽位优先级 = 预注册已冻结的（B2 → Q-1）> 预测线 matched（D2 过闸）
> BN-10 三臂 > seed 补证；GPU4 上预测线分支优先，BN-03/11/15 卡片插空隙；
所有新 run 先过 todo.md 顶部硬门（runtime 入口 + numba eval + 源码基点）。

**月度量化目标（诚实版）**：
- 主线 AP：corrected 基线 38.5453（窗口）→ **目标 ≥39.5–40.5**（Q +0.4、reader +0.3~0.8
  的组合，配对判读），峰值 42.14 → **目标 ≥43**（含 checkpoint 策略改进）；
- 机制：drop-pred 三点探针出判决（PASS/PARTIAL/FAIL 任一都是论文可写内容）；
- 论文资产：Q 方法章（双 seed）+ 读出契约分析章（E01–E04 + R-0/R-1）+ 预测线（机制章或
  负结果归因章）+ 分辨力自审（E19）——四条腿在 11 月底前凑齐初稿素材。

---

## 6. 总决策树（一张图）

```
10/26-27  Drop-Pred 判决(D1)                 B1/B2 完成(BN-07)
   ├─ PASS → 拆消融+seed1 → W3 三卡 matched      ├─ 7a/7b: 主线留 N3
   ├─ PARTIAL → T-A(大概率,free_nats 0.25)       └─ 7c: N4 成基线(意外)
   │            → T-B…T-F 梯子 ≤2 格/周
   └─ FAIL → 归因 → F-B(MCI+drop) → F-C/F-D → F-E 负结果章
                                                  │
W2  Q-1 集成 24e 判读 ←───── B2 释放的三卡槽      │
   ├─ Q-1a 过门 → W4 seed1 + 组合                 │
   └─ Q-1b 失败 → 两阶段部署 fallback             │
                                                  │
W2  L-0 reader 移植                              │
   ├─ L-0a ≥+0.5 → 正交性测试 → W3/W4 组合臂      │
   └─ L-0c ≤0 → 归档(legacy 专属)                 │
                                                  │
W2/W3  R-0/R-1 readout                           │
   ├─ R-1a 机制门过 → 解锁 BN-09/降维阶梯(下月)    │
   └─ R-1b/c → Analysis 章                        │
                                                  │
11/08  D2 预测线止损(无 PASS/PARTIAL⁺ → 分析章模式, GPU 让给 Q/组合/三臂)
11/20  D3 方法集成决策: 主方法 = Q(±reader±Z) × 机制章(dop-pred 或负结果)
```

---

## 7. 论文出口映射（每个瓶颈都有落点，不白跑）

| 瓶颈 | Method | Ablation | Analysis |
|---|---|---|---|
| BN-04 Q | per-class 3D-IoU quality 重排（双 seed） | Q-off/on 81 项、Car 2D 代价如实报 | 分数-几何相关性 |
| BN-15 reader | （若 L-0a/正交成立）组合读出 | 与 Q 的正交性表 | — |
| BN-01 readout | （若 R-1a）RMS 去耦合读出 | α/β 平台曲线 | E01–E04 反事实电池（已是最强分析素材） |
| BN-02 预测线 | （若 PASS）压力机制 | A1–A3 组件表 | §107 探针框架 + C1 帧丢弃鲁棒性 + h=3 crossover |
| BN-02 FAIL | — | — | 三层归因（通道/压力/容量）+ 三代载体死法对比（完整负结果章） |
| BN-03 Car z | （若 Z-1a）z/h 辅助监督 | off/on 近失配子集误差 | E16 oracle 分解图 |
| BN-10 三臂 | RSSM 必要性行 | 三臂窗口表 | σ_q 能量占比 |
| BN-06 | — | — | 分辨力自审（E19） |
| BN-12 GP-MSF | — | — | G2 门不学的教训 + 效应 < 分辨力的正确表述 |
| BN-13 | — | — | SWA 负结果一句带过 |

---

## 8. 禁止事项（继承 + 本月新增，均有证据背书）

1. 不做 arm-P 式仅辅助预测监督（§107.8 判负）；不做超参网格；梯子一格一格走。
2. 不在无压力前提下单独拉长 BPTT / seq_len（§151 −0.32、E05 k=2 饱和）。
3. 不恢复 KL warmup（§107.9 相位诊断）；平衡 + 恒满是预测线前提。
4. 单卡 12e AP 不进任何横向对比表（E28）；不用训练损失代替探针下机制结论（§135）。
5. 不做推理期残差缩放/公共图扣除交付（E03/E04 无工作点）。
6. 不重开：候选预算/legacy quality 重排（§129–133）、Truck 尺寸-only（§134）、
   class-aware 切换（§137）、Ped 旧专项全家桶（§29–39）、A/A2 logits residual（§71–75）。
7. **新增**：不加 SWA/朴素权重平均入部署（E24 负）；SWA 入账前不得引用。
8. **新增**：任何 < +1.5（配对口径）的单臂收益不得单独写"有效"，必须以组合或
   配对 d_i 形式报告（E19）。
9. legacy 与 corrected 家族数字永不混表（§152.5/§157）；2D 数字必须带口径脚注（E20）。

---

## 9. 待补记 / 待清理清单（写文时状态）

1. **SWA pilot 未入账（E24）**：`swa_pilot_n3_bptt0_postfix_20261024` 的 control/SWA×2
   评估与 BN-recal 中断件，以及未提交的 `tools/swa_average_checkpoints.py`、
   `tools/bn_recalibrate_checkpoint.py`、`tools/nearmiss_*.py`——需按 AGENTS 规范补写进
   `training_runs_full.md`（C-1 收尾后一并入账）。
2. **B1/B2 完成后**：按 §预注册 20261024 双口径裁决写入 training_runs_full 并在
   `docs/n4_postfix_baseline_prereg_20261024.md` 记录分支选择（7a/7b/7c）。
3. **Drop-Pred 完成后**：三点探针 JSON + 判决回填 §160 + prediction_line_plan §12 闸门日志。
4. **本文档引用的在跑数字（E24–E26）均为 2026-10-25 晚快照**，最终以落盘记录为准。
5. git 工作区：drop-pred 相关未跟踪文件是 §160 预注册冻结的源码基点（commit `5921701`
   + worktree），按该预注册保持现状，勿混入无关提交。

## 10. 维护约定

- 每张 BN 卡被执行后，在卡片末尾追加一行结果（日期/判决/指向 §记录号）；
- D1/D2/D2b/D3 与 Q-1/R-1/L-0/Z-1 的裁决当天写入 §11 裁决日志；
- 与预注册冲突时以预注册为准；本文允许随证据更新，但禁止事后改写已冻结判据。
- 每周日晚把当周实际执行与本表 diff 一次，漂移 >2 项时重排下周。

## 11. 裁决日志（空，待填）

| 闸门/卡片 | 日期 | 裁决 | 依据 | 记录 |
|---|---|---|---|---|
| D1 drop-pred | | | | |
| B1/B2 (BN-07) | | | | |
| Q-1 (BN-04) | | | | |
| L-0 (BN-15) | | | | |
| R-0/R-1 (BN-01) | | | | |
| Z-1 (BN-03) | | | | |
| D2 预测线止损 | | | | |
| D3 集成决策 | | | | |

---

# 12. 实验弹药库（EXP-01 ~ EXP-72）

> **总量**：**72 张实验卡，合计约 70 次训练 + 5 个零训练探针（EXP-06/26/35/67/69）**——
> 双轨 60 槽全填满仍有富余。写文时已冻结/在跑的（B1/B2、drop-pred、Q preflight）不占新编号。
> §12.1–12.7 为战略/screen 层（EXP-01~40）；§12.8 为三卡 matched 层扩展与地基件（EXP-41~72）。
> **三卡容量算术**：24e ≈ 13–15 h（T-1 提速后）夜间接力 ≈1.3 槽/天 ⇒ 30 天 ≥30 槽；
> 急需判决的对照可用**三卡 12e 快筛档**（≈7 h；ep6–8 门控是项目既有惯例 §56/§80/§84），
> 单日可排 2 槽。
> **每张卡字段**：假设｜依据（E##/§）｜唯一变量（尽量到 config 键级）｜协议｜预登记门｜
> 三分支（过 / 半过 / 败）｜论文落点｜成本｜优先级（P0 必做 / P1 重要 / P2 候补池）。
> **两级协议口径**（项目既有约定，勿混）：
> - **screen 级**（GPU4 单卡 12e，N4 单卡家族）：只做机制门 + 单卡自比（同协议单卡基线），
>   **AP 永不与三卡横比**（E28）；Q 类 head-only screen 更短（2e/4e，数小时）。
> - **matched 级**（GPU5/6/7 三卡 24e，N3 家族，bs2×GA2×DDP3）：性能结论只出自这一级，
>   配对 §151 BPTT0（38.5453 / 42.1409@ep9）。
> **硬门（每个 run 都要）**：runtime 入口 anomaly off（receipt 确认）+ numba-jit eval
> （sha `af4079a3…`）+ 源码基点/唯一变量写入预注册（§16 模板）。

## 12.0 目录总表

| 编号 | 名称 | 级别 | 成本 | 优先级 | 依赖/触发 |
|---|---|---|---|---|---|
| EXP-01 | Q 完整集成 24e | 三卡 | 1 槽 | **P0** | B2 完成 |
| EXP-02 | Q 集成 seed1 | 三卡 | 1 槽 | P0 | EXP-01 过门 |
| EXP-03 | Q 类别扩展（含 Ped/Cyc） | GPU4 2e | 6 h | P1 | EXP-01 判读后 |
| EXP-04 | Q 目标形式 L1→BCE | GPU4 2e | 6 h | P2 | 候补 |
| EXP-05 | Q 融合指数 γ（γ=1 / γ=2 两点） | GPU4 2e×2 | 12 h | P2 | 候补 |
| EXP-06 | R-0 readout 电池 @corrected producer | GPU4 只读 | 0.5 天 | **P0** | 无 |
| EXP-07 | arm R：RMS 去耦合读出 | GPU4 12e | 1 天 | **P0** | EXP-06 参考 |
| EXP-08 | 门控读出 `feat+σ(g)·temporal` | GPU4 12e | 1 天 | P1 | EXP-07 后 |
| EXP-09 | LN(z) 残差变体 | GPU4 12e | 1 天 | P2 | EXP-07 后 |
| EXP-10 | head GN 归一化 | GPU4 12e | 1 天 | P1 | 与 EXP-07 二选一先后 |
| EXP-11 | 预测线 T-A：free_nats 0.25 | GPU4 12e | 1 天 | **P0** | D1=PARTIAL/FAIL 且 T-A 签名 |
| EXP-12 | 预测线 T-B：drop 0.4 | GPU4 12e | 1 天 | P1 | T-B 签名 |
| EXP-13 | 预测线 T-C：drop 课程化 | GPU4 12e | 1 天 | P1 | T-C 签名 |
| EXP-14 | 预测线 T-D：pred_weight 3 | GPU4 12e | 1 天 | P2 | T-D 签名（须引 §135 反例） |
| EXP-15 | 预测线 T-E：beta_rep 0.3 | GPU4 12e | 1 天 | P2 | T-E 签名 |
| EXP-16 | 预测线 T-F / F-D：seq_len 8+drop | GPU4 12e+冒烟 | 1.5 天 | P1 | T-F 签名或 F-D 启动 |
| EXP-17 | F-B：MCI 残差载体 + drop | GPU4 12e | 1 天 | P1 | D1=FAIL |
| EXP-18 | F-C：categorical 32×32 latent | 实现 2–3 天 + 12e | 3–4 天 | P2 | F-B 也败 |
| EXP-19 | PASS 后拆消融 A1/A2/A3 + seed1 | GPU4 12e×4 | 4 天 | P0(条件) | D1=PASS |
| EXP-20 | Z-1：z/h 辅助回归 screen | GPU4 12e | 1 天 | **P0** | Z-0 确认主症 |
| EXP-21 | z-only 变体 | GPU4 12e | 1 天 | P1 | EXP-20 分支 |
| EXP-22 | 多 z 锚点（每 (x,y) 双 z） | GPU4 12e | 1 天+实现 | P2 | EXP-20/21 z 信息够用 |
| EXP-23 | 可微 3D-IoU 回归损失（positives） | GPU4 12e | 1 天+实现 | P1 | EXP-20 后 |
| EXP-24 | Truck h-only 辅助 | GPU4 12e | 1 天 | P2 | 候补 |
| EXP-25 | Ped/Cyc 混淆对 margin 损失 | GPU4 12e | 1 天+实现 | P1 | P-0 确认混淆仍 ≥100 |
| EXP-26 | 类条件温度校准 | 零训练 | 0.5 天 | P1 | P-0 后 |
| EXP-27 | Ped 距离条件 anchor 密度 | GPU4 12e | 1 天+实现 | P2 | 候补 |
| EXP-28 | 随机件三臂 ×3 | 三卡×3 | 3 槽 | P0(论文) | 三卡有窗 |
| EXP-29 | recon-off | GPU4 12e | 1 天 | P1 | 无 |
| EXP-30 | corrected 家族 KL0 复测 | 三卡 24e | 1 槽 | P1 | 论文需要时 |
| EXP-31 | corrected 家族 N3 GRU 对照 | 三卡 24e | 1 槽 | P1 | 论文需要时 |
| EXP-32 | per-cell free-bits 主线移植（无 drop） | GPU4 12e | 1 天 | P2 | EXP-19 证明平衡单独有效 |
| EXP-33 | 30e 延长日程（相位对症） | 三卡 | 2 槽 | P1 | 三卡有窗 |
| EXP-34 | lr 1e-4（相位容差） | 三卡 | 1 槽 | P2 | EXP-33 后 |
| EXP-35 | 预测级 ensemble（ep14/16/18 dump 合并 NMS） | 零训练 | 1 天工具 | P1 | 无 |
| EXP-36 | EMA hook 挂 EXP-01 | 0 新槽 | 0 | P1 | 随 EXP-01 |
| EXP-37 | 帧间隔 stride-2 窗口（时间跨度×2 同算力） | GPU4 12e | 1 天+实现 | **P1(创新)** | 无 |
| EXP-38 | 4 帧全监督（窗口内每帧出损失） | GPU4 12e | 1 天+实现 | **P1(创新)** | 无 |
| EXP-39 | velocity/Doppler action 注入 | GPU4 12e | 1 天+实现 | P2 | F-B 启动时顺带 |
| EXP-40 | GP-MSF vs ConcatConv corrected 复测 | 三卡 24e | 1 槽 | P2 | 三卡有富余 |
| EXP-41 | **baseline seed1（+EMA 双报，M-C 地基）** | 三卡 24e | 1 槽 | **P0** | B2 完成 |
| EXP-42 | baseline seed2（三 seed 收口→门槛重估） | 三卡 24e | 1 槽 | P1 | EXP-41 后 |
| EXP-43 | EMA 判读规约（双报，0 新槽） | — | 0 | P1 | 随 EXP-41/01 |
| EXP-44 | R-1 三卡 matched | 三卡 24e | 1 槽 | P0(条件) | EXP-07 双过 |
| EXP-45 | head-GN 三卡 matched | 三卡 24e | 1 槽 | P1(条件) | EXP-10 过 |
| EXP-46 | stride-2 matched | 三卡 24e | 1 槽 | P1(条件) | EXP-37 正 |
| EXP-47 | 4 帧全监督 matched | 三卡 24e | 1 槽 | P1(条件) | EXP-38 正 |
| EXP-48 | Z+Q 组合臂 | 三卡 24e | 1 槽 | P0(条件) | EXP-20 过门 |
| EXP-49 | 预测线载体 matched | 三卡 24e | 1 槽 | P0(条件) | D2 过闸 |
| EXP-50 | 载体+Q 组合 | 三卡 24e | 1 槽 | P2(条件) | D3=组合 |
| EXP-51 | hidden_dim 128→64（legacy 规律复测） | 三卡 24e | 1 槽 | **P1** | 无 |
| EXP-52 | BPTT2（BPTT 行第三点） | 三卡 24e | 1 槽 | P2 | 三卡富余 |
| EXP-53 | GA 2→4 + lr×1.4（BN 批组成不变） | 三卡 24e | 1 槽 | P1 | 无 |
| EXP-54 | weight decay 0.05 单点 | 三卡 24e | 1 槽 | P2 | EXP-69 gap 大 |
| EXP-55 | 两阶段头训（ep12 冻结主干） | 三卡 24e | 1 槽 | P1(创新) | 无 |
| EXP-56 | SGDR 快照（喂 EXP-35） | 三卡 24e | 1 槽 | P2(创新) | 无 |
| EXP-57 | radar 点丢弃训练 p=0.2 | 三卡 24e | 1 槽 | P1 | 无 |
| EXP-58 | 相机历史帧丢弃 p=0.25 | 三卡 24e | 1 槽 | P2 | 无 |
| EXP-59 | 非对称模态窗口（相机 2 帧/雷达 4 帧） | 三卡 24e | 1 槽+实现 | P2(创新) | 无 |
| EXP-60 | BEV 融合通道 dropout p=0.1 | 三卡 24e | 1 槽 | P2 | 无 |
| EXP-61 | cls:reg 1:1→1:2 | 三卡 24e | 1 槽 | P2 | 无 |
| EXP-62 | dir/yaw 分支权重 ×2 | 三卡 24e | 1 槽 | P2 | 无 |
| EXP-63 | 质量加权 cls（soft quality） | 三卡 24e | 1 槽 | P2(创新) | 无 |
| EXP-64 | 正样本分配阈值 0.6→0.5/ATSS | 三卡 24e | 1 槽 | P2(谨慎) | 无 |
| EXP-65 | 36e 延长 | 三卡 | 2 槽 | P2(条件) | EXP-33 末段仍升 |
| EXP-66 | 载体 × stride-2 交叉臂 | 三卡 24e | 1 槽 | P2(条件) | EXP-46×EXP-49 双正 |
| EXP-67 | z 通道组 knockout 探针 | GPU4 只读 | 0.5 天 | P1 | 无 |
| EXP-68 | h 状态跨 iteration 携带（无梯度） | 三卡 24e | 1 槽+实现 | P2(高风险) | 冒烟门 |
| EXP-69 | train/val 过拟合 gap 探针 | GPU4 只读 | 0.5 天 | P2 | 无 |
| EXP-70 | Truck×3 anchor corrected 复测 | 三卡 24e | 1 槽 | P2 | 无 |
| EXP-71 | track-NMS 跨帧分数传播（部署侧） | 零训练 | 1 天工具 | P1(创新) | 无 |
| EXP-72 | 帧间分数一致性正则 | 三卡 24e | 1 槽 | P2 | EXP-71 有效 |

> 注：① EXP-28 三臂的 RSSM 臂**复用 §151 基线**，实际只占 2 槽（28a posterior+noise /
> 28b deterministic）；② 上表编号与 §12.8 正文一致，**12.8 正文是判据与分支树的权威来源**。

## 12.1 Q 线扩展（EXP-01~05）

**EXP-01 ｜ Q 完整集成 24e matched（P0，三卡）**
- 假设：Q 分支与全模型联训保留 +0.45 排序收益（preflight 已证接线/梯度/Q-off 逐位等价，§158）。
- 唯一变量：§151 BPTT0 config + Q 键（`iou_per_class=True`、exact same-class decoded
  rotated 3D IoU 目标、部署 `sqrt(p_cls·p_q)` 仅 Car/Truck）；**其余零改动**。
- 门（预登记）：主门 = Overall ep12–16 对 §151 BPTT0 配对 Δ ≥ 0 且 Truck Δ ≥ +0.5；
  护栏 = Car 2D 跌幅 ≤ 1.0、Ped/Cyc strict ≤ 0.5；逐 epoch 配对 d_i 全列。
- 分支：过→EXP-02 seed1 + 进组合矩阵（§13）；不过→两阶段部署 fallback（先训完 24e 再
  Q-only 2e，产品化 §154 协议）；Truck 涨 Car 崩→γ 检查（EXP-05 提前）。
- 落点：Method 主表 + Ablation Q-off/on 81 项。附带：EXP-36 EMA（decay 0.999，
  预注册写明，best-EMA 与 best-raw 双报）。

**EXP-02 ｜ Q 集成 seed1（P0，三卡）**：EXP-01 过门后原样 `--seed 1`；判据两 seed 方向一致。
论文"双 seed"最低线（M-C 预算不可挪用）。

**EXP-03 ｜ Q 类别扩展（P1，GPU4 2e，~6 h）**：把 score 融合类列表从 {Car,Truck} 扩到
四类（Ped/Cyc 也 `sqrt(p·q)`），在 **EXP-01 producer 或 §151 ep18** 上 Q-only 2e。
假设：E18 说 Ped/Cyc 损失在匹配/分类——质量重排或许提升匹配质量。护栏必须比 EXP-01 更严：
Ped/Cyc 3D loose 跌幅 ≤0.5 否则立即判负（这两类是被保护对象）。P0 变 P1 的原因：
Q 对 Ped strict 的历史影响 ≈0（E14），先验收益低。

**EXP-04 ｜ Q 目标形式（P2）**：IoU 回归目标 L1→BCE（概率式质量），Q-only 2e。单变量；
判据同 §154 门。**EXP-05 ｜ 融合指数 γ**：`sqrt(p·q)`（γ=0.5，现状）vs `p·q`（γ=1）vs
`p·q²`（γ=2）三点，各 Q-only 2e（注意：这是**部署读数**不是训练变量，Q checkpoint 复用、
只重评，半天完成）；预期 γ↑ 加重几何质量权重，Car 2D 回退可能加剧——把这组当
"γ 敏感度曲线"写进 Analysis，不当调参。

## 12.2 读出契约（EXP-06~10）

**EXP-06 ｜ R-0 电池（P0，只读 0.5 天）**：§104.37/38 同款探针
（reference/identity/α∈{0,0.25,0.5,0.75,0.9,1.0,1.25}/β=1/随机图）跑在
**N3 BPTT0 ep18（corrected）** 上。判读：residual/raw 是否仍 ~7.9×、α 是否仍无平台。
- 分支：同型 ⇒ Case B 在 corrected 家族成立，EXP-07 保持 P0；已缓解（比如比值 <3× 或
  α∈[0.5,1.0] 出平台）⇒ EXP-07 降 P2，BN-09/降维提前解禁。**这个 0.5 天实验可能改写
  整个 L1 层的优先级，务必先做。**

**EXP-07 ｜ arm R：RMS 去耦合读出（P0，GPU4 12e）**
- 假设：`output = feat + res_scale·(r/rms(r))`（逐样本全图 RMS）解除幅度绑架；z 空间
  模式 step1 起全强度进 head，幅度钉在 res_scale（E02/E03；todo「臂 R」设计已冻结）。
- 唯一变量：`temporal_fusion.type=RMSDecoupledRSSMFusion`（新派生类，仅改 forward 末两行）
  + `res_scale` 可学习标量 init 0.05。**output_proj 保持 Xavier 非零初始化**（零初始化
  冷启动有案底，§104.24 塌缩臂）。
- 门：机制门（冻结 ckpt 复跑 α/β 电池）= α∈[0.5,1.0] 平台 |Δ|<0.5 **且** β=1 不低于
  direct baseline；AP 门 = 单卡 12e 自比 ≥ −0.5。
- 分支：双过→三卡 24e（§13 组合）+ 解锁 BN-09；机制过 AP 崩→res_scale 训练轨迹是
  「head 需要强时序项」的定量证据，Analysis 章；机制不过→查 r→0 时 RMS 数值稳定
  （eps/最小裁剪），只许一次修复。

**EXP-08 ｜ 门控读出（P1）**：`output = current_proj(feat) + sigmoid(gate([feat,z]))·temporal`，
§104.38.9 原方案。比 EXP-07 多一个空间门控自由度；若 EXP-07 的 res_scale 被推大，
此卡回答"门控能否替代幅度"。**EXP-09 ｜ LN(z) 残差（P2）**：`output_proj(LayerNorm(z_t))`，
通道归一化版本，EXP-07/08 都败时最后一试。**EXP-10 ｜ head GN（P1）**：
conv_cls/conv_reg 前 GroupNorm——直接消除 E27 的"logits 对 α 严格仿射"，不动 RSSM 只动
head；与 EXP-07 正交，机制门 = 同款 α 电池。**注意**：EXP-07/08/09/10 是同族单变量阶梯，
按 07→10→08→09 顺序，每周最多 2 格（防变相网格）。

## 12.3 预测线（EXP-11~19；判据细节以 prediction_line_plan §3–§6 为准）

**EXP-11 T-A ｜ free_nats 0.5→0.25（P0）**：E25 显示 clamped_ratio 已漂到 0.91——
posterior 向 prior 收敛使 raw KL 落回 floor 下、蒸馏通道再闭合；降 floor 重开通道。
唯一变量 `free_nats`；目标 clamped 带改 20–60%。**这是当前最高概率的下一张卡，D1 出判
当晚就该能启动——现在就把 mini 预注册写好。**
**EXP-12 T-B**：drop 0.25→0.4（压力不足签名）。**EXP-13 T-C**：drop 课程化 ep0–2 线性
0→0.25（早期 prior 弱、dropped 帧梯度噪声大签名）。**EXP-14 T-D**：pred_weight 1→3
（须引用 §135 反例：无压力时捆绑恒满 KL 更差；此处有 drop 压力，重试有据）。
**EXP-15 T-E**：beta_rep 0.1→0.3（posterior 坍缩签名：post_std→prior_std、mu_diff→0）。
**EXP-16 T-F/F-D**：seq_len 4→8 + drop（先 100–200 iter 资源冒烟：显存/时长门）；
"4 帧内 persistence 太强、h=1 无信息增益空间"的最后一格。
**EXP-17 F-B**：MCI 残差载体（`mu_q = mu_p + Δ`，`me_rssm/mci_rssm.py`）+ obs-drop 移植
（当年 MCI 机制门 3/4，缺的正是压力）；若 M1 探针（§8 并行任务）让 MCI-Pred 复活，
此卡直接升级为已验证候选。**EXP-18 F-C**：categorical 32×32 + unimix（DreamerV2/V3
官方载体；改动大：encoder/prior/posterior/KL 全换，先 2–3 天实现 + 单测，再 12e）。
**EXP-19（条件 P0）**：D1=PASS 后的拆消融 A1（bundle−drop）/A2（−innovation）/A3（−平衡
KL）+ bundle seed1，四张 12e；产出论文"必要组件表"，选**最简载体**进三卡 matched。

## 12.4 Car/Truck 几何（EXP-20~24）

**EXP-20 ｜ z/h 辅助回归（P0，GPU4 12e）**
- 假设：E16——Car strict 近失配 70.3% BEV 已过线、z 单臂 oracle 62.9%、除 xy 全修 93.4%；
  主干已含信息但 head 没被教去读。给 head 加 per-anchor z/h 辅助回归（正 anchor 上
  L1，权重 λ=0.5 预登记），分支结构与 Q 的 conv_iou 并列（`conv_zh`）。
- 门：近失配子集 z 中位误差降 ≥20%（探针复算 Z-0 同款分解）**且** Car 3D strict ≥ −0.2。
- 分支：双过→进组合矩阵（§13）；z 降 AP 反掉→λ 降半重试一次；z 不降→表征缺 z 信息，
  转 EXP-22（锚点侧）/EXP-37（时序侧）或观测侧（方向 3，月后）。

**EXP-21 ｜ z-only（P1）**：EXP-20 的 h 分量去掉，解耦 z 与 h 的归因（E16：z 62.9% vs
h 26.9%，主次分明）。**EXP-22 ｜ 多 z 锚点（P2）**：每 (x,y) 放双 z 锚（如 ±0.4 m）+
解码后 NMS 合并（先例：§11 Truck×3 anchor）；锚点侧解 z 比 head 侧更"硬"，EXP-20/21
证明信息够但读不出时才上。**EXP-23 ｜ 可微 3D-IoU 损失（P1）**：positives 上加
aligned_iou3d 的可微损失（一阶近似或 rot IoU 前向 + 直通梯度），把"最终度量"直接喂给
回归——与 Q（重排）互补、治 raw 几何；实现半天 + 12e。**EXP-24 ｜ Truck h-only（P2）**：
E17 h-only oracle 59.7%，Truck 尺寸 raw 修复两败后 h 是未试过的单独靶点。

## 12.5 Ped/Cyc（EXP-25~27）

**EXP-25 ｜ 混淆对 margin 损失（P1）**：P-0 复算后若 Ped↔Cyc 混淆仍 ≥100 例：挖掘
"Ped GT 的最佳匹配框是 Cyc"的样本对，加类间 margin 损失（cls logit 差 ≥ m，m=1.0 预登记）。
注意历史教训：§44 Cyc 分类分支近似踩线未过、§59 类 heatmap 已败——本卡差异在
**样本对挖掘**（只打混淆对，不改全局类平衡）。门：混淆对数量降 ≥30% 且 Ped loose
≥ −0.3 且 Cyc loose ≥ −0.3。**EXP-26 ｜ 类温度校准（P1，零训练 0.5 天）**：val 内
train/val 切分（禁泄漏，§122 教训）上 per-class 温度，重评 81 项；正→写 Analysis，
负→关闭。**EXP-27 ｜ Ped 距离条件 anchor（P2）**：远处（>35 m）Ped 加小 anchor 尺阶；
E18 Ped 税不在几何 ⇒ 先验低，候补池。

## 12.6 RSSM 结构消融（EXP-28~32；论文 Method 的地基行）

**EXP-28 ｜ 随机件三臂 ×3（P0-论文，三卡 3 槽）**：{完整 RSSM} × {posterior+noise}
× {deterministic} 同容量 matched 24e，seed0。判据：窗口 + 配对 + `shuffle_z` 探针
（三臂各跑一次，看随机通道是否被 head 使用）。这是论文"为什么 RSSM 不是 GRU"的
必答行（E09/E30 都指着它）。三卡紧 ⇒ 降级三臂各 12e 三卡 screen。
**EXP-29 ｜ recon-off（P1，GPU4 12e）**：E10 唯一没做的决定性消融；机制门 = z 的
specific_frac 与 shuffle_z AP 敏感度对比主线同点（塌没塌），单卡自比 ≥ −0.5。
**EXP-30 ｜ corrected KL0（P1，三卡）**：§25 的 KL0=−1.05 是 legacy 数字；corrected 家族
复测一次（kl weight → 0 单变量）。论文 Table 需要"KL 行"。
**EXP-31 ｜ corrected N3 GRU（P1，三卡）**：legacy 时代 N=2 GRU 34.50 ≥ 全部 RSSM 变体
（E30）；corrected 家族必须重答"RSSM vs GRU"。config：temporal_fusion 换 GRU 型
（历史 baseline_temporal 实现存在，先核验接口）。
**EXP-32 ｜ per-cell free-bits 主线移植（P2）**：若 EXP-19 的 A3 证明平衡 KL 单独有效，
把该组件（无 drop）移植回主线 12e；否则关闭。

## 12.7 日程 / 优化 / 时序创新（EXP-33~40）

**EXP-33 ｜ 30e 延长（P1，三卡 2 槽）**：§111.5 证明窗口测的是"相位×方法"混合物，
corrected 家族峰值 ep9 而窗口 ep12–16 一路阴跌（§150 曲线）——假设是欠收敛/日程错配；
24e→30e（cosine 拉长），预登记双窗口 ep12–16 + ep20–28。**EXP-34 ｜ lr 1e-4（P2）**：
EXP-33 无效时的相位容差单点。**EXP-35 ｜ 预测级 ensemble（P1，零训练 1 天）**：
E24 已杀权重平均，但**预测级**未试——ep14/16/18 三 dump 的 boxes/scores 合并 +
联合 NMS 重评（工具半天可写）；正收益 ⇒ 零成本部署杠杆，负 ⇒ 与 E24 一起写
"corrected 家族不可融合"分析。**EXP-36 ｜ EMA**：随 EXP-01 挂 hook，0 新槽。
**EXP-37 ｜ stride-2 窗口（P1-创新，GPU4 12e + 实现半天）**：E05 的饱和是"相邻帧冗余"
的镜像证据——窗口 4 帧、采样间隔 2 ⇒ 时间跨度 ×2、算力不变。TJ4D 无 timestamp，
一视界=一采集间隔（§107.1），间隔 2 = h=2 视界的历史。这同时服务 AP（更长时域上下文）
与预测线（persistence 在更长间隔下变弱，prior 有信息增益空间——§107 的 two_step
persistence 0.31 明显弱于 next_frame 0.56 就是证据）。实现：dataset 窗口索引
stride 参数 + 历史有效性检查适配；先 IndexSubset 冒烟。
**EXP-38 ｜ 4 帧全监督（P1-创新，GPU4 12e + 实现半天）**：§104.32③——窗口内每帧都出
检测损失（GT 已在管线），等于免费 ×4 的时序监督密度、还给历史帧 h/z 直接任务压力
（与 drop-pred 的"压力"哲学同源、方向相反：drop 是断观测、这是加监督）。改动在
loss 组装处循环 4 帧；显存/时长门先冒烟（反传图变大）。
**EXP-39 ｜ velocity/Doppler 注入（P2）**：§8 遗留至今未试——RSSM action 通道注入
ego-corrected Doppler 统计（`radar_motion_chain.py` 已有旁路；§77 速度需 ego-correct）；
条件：F-B 启动时顺带，不单独立项。**EXP-40 ｜ GP-MSF vs Concat corrected 复测（P2，三卡）**：
融合变量在 corrected 家族**从未测过**（全部 GP-MSF 数字是 legacy，E21/E19）；三卡有
富余时补一格，给论文"融合行"一个 corrected 数字；预期效应 < 分辨力，写法按 E19 口径。

## 12.8 三卡 matched 层扩展与新探针（EXP-41 ~ EXP-72）

> 本节是把三卡轨从 16 槽扩到 30 槽的弹药。**容量算术**：24e ≈ 13–15 h（T-1 提速后）
> ⇒ 夜间接力日均 1.3 槽；三卡 12e 快筛 ≈ 7 h ⇒ 单日 2 槽（ep6–8 门控是项目既有惯例，
> §56/§80/§84）。**纪律护栏**：本节含若干"单点超参"卡（GA/lr、wd、loss 权重）——每张
> 都必须单独预注册并写机制理由，每周同类 ≤1 张，违反即等同被禁的网格搜索。

### 12.8.1 基线与 seed 地基（M-C 骨架，优先级最高的新增）

**EXP-41 ｜ N3 BPTT0 baseline seed1（P0-地基，三卡 24e）**
- 假设/必要性：corrected 家族**只有 seed0**；§111 的配对 d_i 分析、Q/载体/组合的一切
  配对结论都缺同配方对照 seed。这是全月最重要的一张"不性感"卡。
- 唯一变量：`--seed 1`；其余与 §151 逐字节同。**顺带挂 EMA hook（=EXP-43 合并，0 增量）**，
  best-EMA / best-raw 双报。
- 门：与 seed0 的逐 epoch 配对分布 → 更新当期可分辨门槛（E19 口径要求"每轮重估"）。
**EXP-42 ｜ baseline seed2（P1-地基）**：三 seed 齐后，所有本月结论的门槛重估才有依据。
**EXP-43 ｜ EMA-on-baseline（P1）**：默认并入 EXP-41 挂 hook；若想单独归因 EMA，
  用同 run 的双 checkpoint 序列判读即可，不占新槽。

### 12.8.2 screen→matched 升位卡（各条件触发）

**EXP-44 ｜ R-1 三卡 24e（P0 条件）**：EXP-07 机制门+AP 门双过后；判据 = 配对 §151，
机制电池随行（α 平台复查）。**EXP-45 ｜ head-GN 24e（P1 条件）**：EXP-10 screen 过后。
**EXP-46 ｜ stride-2 matched（P1 条件）**：EXP-37 单卡显著正后。**EXP-47 ｜ 4 帧全监督
matched（P1 条件）**：EXP-38 screen 正后（显存/时长门在 screen 已过）。**EXP-48 ｜
Z+Q 组合臂（P0 条件）**：EXP-20 过门后——z/h 辅助与 Q 同为 head 扩展，天然一臂联训，
唯一变量 = 两个分支同时开（各自 screen 已过，组合是第三格）。**EXP-49 ｜ 预测线载体
matched（P0 条件）**：D2 过闸后（原 §5 W3 槽，此编号化）。**EXP-50 ｜ 载体+Q 组合（P2
条件）**：D3 集成决策为"组合"时；压力训练与 Q 的正交性未证，必须独立臂验证。
**EXP-66 ｜ 载体 × stride-2 交叉臂（P2 条件，预测线的最强组合假设）**：EXP-46（stride-2
matched）与 EXP-49（载体 matched）双正时才启动——预测线 T-F 逻辑的合体版：stride-2 把
persistence 削弱（§107：h=2 persistence 0.31 ≪ h=1 0.56），drop 压力把 prior 变成必经
路径，两者叠加是"让 prior 第一次有信息增益空间"的最激进载体；单变量 = 在胜出载体的
stride-2 配置上跑同一 24e。

### 12.8.3 corrected 家族的结构复测（legacy 规律迁移性检查）

**EXP-51 ｜ hidden_dim 128→64（P1，被忽视的高价值复测）**：legacy §8 的硬规律是
"N3 配 hdim64、N4 配 hdim128"（N3 下 hdim128 差 1.2–1.4），而 **corrected 基线恰是
N3+hdim128**（§151 配方）——这条 legacy 规律从未在新代码验证；若迁移成立，主线基线
本身还有 ~1 点空间。单变量 `hidden_dim`，24e。
**EXP-52 ｜ BPTT2（P2）**：`rssm_bptt_steps=2`——BPTT 行现在只有 0/1（E11），2 是
未测点，论文 BPTT 曲线的第三点；预期负（趋势外推），但消融表需要。
**EXP-30 已有（KL0 corrected）**；**EXP-31 已有（GRU corrected）**；**EXP-40 已有
（GP-MSF corrected）**——三者与 EXP-51/52 合起来就是论文"结构消融五连表"。

### 12.8.4 优化器 / 日程（单点，分散排）

**EXP-53 ｜ GA 2→4 + lr×1.4（P1）**：有效 batch 12→24；**BN 批组成不变**（每步仍 bs2，
避开 §104.15 的 bs4 崩塌模式）；假设梯度噪声是窗口曲线抖动（§150 逐 epoch 振幅 ±3）
的来源之一。两键联动须在预注册声明为"一个变量对"。
**EXP-54 ｜ weight decay 0.01→0.05（P2）**：正则单点；先跑 EXP-69 过拟合 gap 探针，
gap 大才启动。**EXP-55 ｜ 两阶段头训（P1-创新）**：ep12 冻结 backbone/neck/fusion，
ep12–24 只训 head（lr 2e-5 余弦）——对症 §111.5"窗口=相位×方法混合物"与 head 契约
漂移；dense-head 管线基建现成（§138–147）。**EXP-56 ｜ SGDR 快照（P2-创新）**：
cosine restart ×2 产生 2–3 个收敛点 → 直接喂 EXP-35 预测级 ensemble（E24 杀的是
权重平均，不同相 snapshot 靠预测融合不受此限）。**EXP-65 ｜ 36e（P2 条件）**：
EXP-33（30e）末段仍升时才启动。

### 12.8.5 输入鲁棒性 / 模态结构（创新密度最高的一组）

**EXP-57 ｜ radar 点丢弃训练 p=0.2（P1）**：输入级 drop（C1 观测有效性 §80 的训练版），
与 drop-pred（latent 级）正交；假设：逼模型不依赖单点雷达证据 → 低雷达支持 strata
（§112.2：Ped 407/999 零点、Car 694 零点）的 far 检测改善。
**EXP-58 ｜ 相机历史帧丢弃 p=0.25（P2）**：跨模态 drop——只丢历史相机帧（保留雷达/
当前帧）；E01 的 current_only −17.8 说明观测通路是命门，但**模态间冗余从未测**。
**EXP-59 ｜ 非对称模态窗口（P2-创新）**：相机只取窗内帧 1/3、雷达 4 帧全取——
"相机历史是否冗余"的模态版 E05；附带观测前向省 ~40%（相机前向是大头，E23）。
**EXP-60 ｜ BEV 融合特征通道 dropout p=0.1（P2）**：SpatialDropout 式通道丢弃，
针对 E02"残差 85.6% 公共模"的正则化假说：迫使特异通道多样化、压缩公共图占比；
机制读数 = specific_frac 变化 + common_frac 复测。
**EXP-68 ｜ h 状态跨 iteration 携带（P2-创新，高风险）**：`R4Det.py:1334` 每次 forward
`reset_state()` ⇒ h 永远只预热 4 帧（§104.36.1）；无梯度携带（部署=训练语义一致地改）
是 §104.32 方案 B 的最小安全子集。**改时序语义，必须 100-iter 冒烟 + 预注册 + val
一致性检查**（val 每样本 reset 的行为要不要同步改，写清两种口径）。

### 12.8.6 损失 / 分配（单点，全部 P2 谨慎）

**EXP-61 ｜ cls:reg 权重 1:1→1:2**：E16 回归误差主导的对症单点。
**EXP-62 ｜ dir/yaw 分支权重 ×2**：近失配 |yaw| 中位 4.8°/5.3°（E16/17）；yaw 单臂
oracle 小但非零（Car 12.2%/Truck 27.3%）。
**EXP-63 ｜ 质量加权 cls 损失（创新）**：正样本 cls 权重 × max-IoU（soft quality）——
与 Q 互补（训练侧重塑置信度 vs 部署侧重排），若成立则 Q-on 的收益部分内化。
**EXP-64 ｜ 正样本分配 IoU 阈值 0.6→0.5（或 ATSS）**：训练期分配（≠ 被禁的推理期
尺寸先验 §33/34）；单点 + 近失配子集误差探针判读。
**EXP-70 ｜ Truck×3 anchor corrected 复测（P2）**：§11/12 legacy 结构，corrected 从未
复测；§151 显示 Truck 对结构改动最敏感（+5.05），值得一格。

### 12.8.7 部署侧零训练杠杆（想象力的最后一层）

**EXP-71 ｜ track-NMS 跨帧分数传播（P1-创新，零训练 1 天工具）**：当前解码/NMS 是
**逐帧独立**的，而 TJ4D val 本身是连续序列、模型内部又在逐帧对齐用历史（E01）——
部署侧做 causal 跨帧关联：邻帧（t−1）同类高置信 box 对当前帧低置信候选做分数投票
（box 匹配用低阈值 IoU + 中心距），只动 `tools/` 评测链。预期 +0.3~+1 集中在低置信
尾部；风险：ego 运动位移 → 匹配阈值保守起步。**与 EXP-35 预测 ensemble 是同族
"多帧信息合并"的两个端点（同帧多模型 vs 同序列多帧）。**
**EXP-72 ｜ 帧间分数一致性正则（P2，EXP-71 的训练版）**：窗口内相邻帧同类近距 box 的
cls logit 平滑损失；若 EXP-71 有效，此卡把该信号内化进模型（且不依赖部署侧序列可用）。

### 12.8.8 零训练诊断探针（GPU4 候补池新增）

**EXP-67 ｜ z 通道组 knockout 探针（P1，0.5 天）**：冻结 ckpt 上把 z 的 256 通道
k-means 聚 8 组，逐组置零看 81 项 AP——找出"Car 通道/Truck 通道"是否存在、
公共图挂在哪几组；直接喂 EXP-07/10 的 readout 设计与论文 Analysis 图。
**EXP-69 ｜ train/val 过拟合 gap 探针（P2，0.5 天工具）**：train 子集 500 帧跑 eval
对比 val——gap 定量决定 EXP-54/60（正则族）是否值得跑。

---

# 13. 组合收官矩阵（W3–W4）

单卡 screen 全部只回答"该组件有没有单独信号"；性能结论只出自三卡组合臂：

```
组件池（各自过门后才可入池）：
  Q（EXP-01 过门）  reader（L-0a ≥+0.5 且正交）  Z（EXP-20 过门）
  R（EXP-07 双过）  carrier（预测线 D2b 过闸）  stride-2（EXP-37 单卡显著正）

组合臂 A（默认）：Q + reader（两阶段：Q 集成 producer → reader off/on）
组合臂 B：Q + Z（联训一个 head 扩展，实现近零增量）
组合臂 C：Q + carrier（若预测线 PASS：压力训练与 Q 正交性未证——预注册组合臂验证）
组合臂 D（激进）：R + Q（readout 重训后 Q 迁移——R 改变 head 输入分布，Q checkpoint 不可直接搬，须重训）

收官规则：
  1. 每个组合臂 = 1 槽三卡 24e + 判读；胜出臂补 seed1（M-C 预算）。
  2. 组合判读只认配对 d_i（vs 同 seed 基线），效应按 §111 当期门槛重估。
  3. 任何组合臂回退 > 噪声带 ⇒ 拆回最优单件，宁少勿乱。
```

---

# 14. 30 天双轨槽位表（默认轨 + 候补池）

> 用法：每天看当日槽；若前置闸门没开（如 D1 还没判），从**候补池**按序顶替。
> GPU4 一槽 ≈ 一个 12e（约 22–26 h，跨日界正常）；Q 类 2e screen ≈ 6 h（可同日多个）。
> 三卡一槽 ≈ 一个 24e（13–15 h，T-1 提速后）。

**GPU4 单卡轨（30 槽）**

| 槽 | 日期 | 默认卡 | 备注 |
|---|---|---|---|
| 1 | 10/26 | drop-pred 完成 + ep4/8/12 探针 | 不新开 |
| 2 | 10/27 | **D1 判决** + M1 MCI-Pred 探针 + M2 h=3 | 零训练日 |
| 3 | 10/28 | **EXP-06 R-0 电池**（半天）+ Z-0/P-0 近失配复算（半天） | 半天可并 EXP-26 |
| 4 | 10/29 | **EXP-11 T-A**（D1 判后最大概率卡）夜间起 | 若 D1=PASS 改 EXP-19 A1 |
| 5 | 10/30 | EXP-11 训练中；**EXP-07 arm R** 冒烟 + 起跑排队 | 两卡错峰注意 RAM（§107.9 教训：workers=1） |
| 6 | 10/31 | EXP-07 训练 | |
| 7 | 11/01 | EXP-07 探针 + α/β 机制电池；**EXP-20 Z-1** 起跑 | |
| 8 | 11/02 | EXP-20 训练；EXP-11 判决 | |
| 9 | 11/03 | D1 分支第二格（EXP-12/13 按签名）或 **EXP-29 recon-off** | |
| 10 | 11/04 | EXP-20 判决 + EXP-21/23 排队 | |
| 11 | 11/05 | **EXP-35 预测级 ensemble**（工具+重评，零训练） | |
| 12 | 11/06 | EXP-29 或候补 EXP-10 head GN | |
| 13 | 11/07 | 当周判决汇总 + 补探针（§135 教训防 UNRESOLVED） | |
| 14 | 11/08 | **D2 止损日**；**L-0 reader 移植 off/on**（1 天） | D2 过闸则改 EXP-19 A2 |
| 15 | 11/09 | L-0a 成立 ⇒ Q+reader 正交测试；**EXP-37 stride-2** 实现+起跑 | |
| 16 | 11/10 | EXP-37 训练 | |
| 17 | 11/11 | EXP-37 判决；**EXP-38 4 帧全监督** 实现+冒烟+起跑 | |
| 18 | 11/12 | EXP-38 训练 | |
| 19 | 11/13 | EXP-38 判决；预测线第三格或候补 | |
| 20 | 11/14 | **EXP-17 F-B MCI+drop**（FAIL 路线）或 carrier seed1（PASS 路线） | |
| 21 | 11/15 | EXP-17/seed1 训练 | |
| 22 | 11/16 | EXP-23 IoU 损失（若 EXP-20 过）或 **EXP-24 Truck h-only** | |
| 23 | 11/17 | **EXP-25 Ped/Cyc margin**（P-0 过门后） | |
| 24 | 11/18 | EXP-25 训练 / 判决 | |
| 25 | 11/19 | **EXP-03 Q 类别扩展** + **EXP-04 Q BCE**（各 2e，同日） | |
| 26 | 11/20 | **EXP-05 γ 三点重评**（复用 ckpt，半天）；论文图表日 | D3 |
| 27 | 11/21 | EXP-08 门控读出 或 EXP-22 多 z 锚（看第 7/22 槽判决） | |
| 28 | 11/22 | 补跑日：本周任何 UNRESOLVED 探针补齐 | |
| 29 | 11/23 | 候补池清尾（EXP-09/14/15/24/27/32 未用者按序） | |
| 30 | 11/24 | **月度总判决**：§11 全表回填、冻结结论、写月报 | |

**三卡轨（30 槽；24e≈13–15h 夜间接力 ≈1.3 槽/天，紧排可达 35+ 槽）**

| 槽 | 日期 | 默认卡 | 备注 |
|---|---|---|---|
| 1 | 10/26–27 | B1 收尾 | 在跑 |
| 2 | 10/27–28 | B2（自动接力） | 在跑链 |
| 3 | 10/29 | **BN-07 裁决**（0 成本）→ **EXP-01 Q 集成** 起跑 | 预注册先行 + T-1 提速键 + EMA hook |
| 4 | 10/30–31 | EXP-01 判读（配对 §151）→ **EXP-41 baseline seed1** 起跑 | M-C 地基，全月最重要新增 |
| 5 | 11/01 | **EXP-02 Q seed1** | 与 EXP-41 组成 Q 配对对 |
| 6 | 11/02 | **EXP-28a posterior+noise** | RSSM 臂复用 §151，省 1 槽 |
| 7 | 11/03 | **EXP-28b deterministic** | 三臂齐 → 论文地基行 |
| 8 | 11/04 | **EXP-51 hdim 128→64** | legacy"N3 配 hdim64"规律复测 |
| 9 | 11/05 | **EXP-31 GRU corrected** | "为什么 RSSM"必答行 |
| 10 | 11/06 | **EXP-30 KL0 corrected** | 论文 KL 行 |
| 11 | 11/07 | **EXP-49 载体 matched**（D2 过闸）/ **EXP-44 R-1**（EXP-07 双过）/ **EXP-53 GA**（默认兜底） | 三选一按当时闸门 |
| 12 | 11/08 | **EXP-48 Z+Q 组合臂**（EXP-20 过门）/ **EXP-45 head-GN** | 二选一 |
| 13 | 11/09 | **EXP-33 30e** 段 1 | 占 2 槽 |
| 14 | 11/10 | EXP-33 段 2 | |
| 15 | 11/11 | **EXP-42 baseline seed2** | 三 seed 齐 ⇒ 当期门槛重估（E19 要求） |
| 16 | 11/12 | **EXP-46 stride-2 matched**（EXP-37 正） | 不正则换候补池 A |
| 17 | 11/13 | **EXP-47 4 帧全监督 matched**（EXP-38 正） | 同上 |
| 18 | 11/14 | **EXP-55 两阶段头训** | 相位对症创新 |
| 19 | 11/15 | **EXP-57 radar 点丢弃** | 输入级鲁棒 |
| 20 | 11/16 | **组合胜者 seed1**（组合臂卡原样 + `--seed 1`） | M-C 不可挪用 |
| 21 | 11/17 | **EXP-40 GP-MSF vs Concat corrected** | 论文融合行 |
| 22 | 11/18 | **EXP-52 BPTT2** | BPTT 行第三点 |
| 23 | 11/19 | **EXP-71 track-NMS dump 采集+判读**（0.5 天）→ **EXP-59 非对称模态窗口** 起跑 | 部署侧创新 |
| 24 | 11/20 | **EXP-50 载体+Q**（D3=组合）/ **EXP-56 SGDR 快照** | 二选一；D3 当日决 |
| 25 | 11/21 | **胜者组合 seed2**（组合臂卡 + `--seed 2`） | 三 seed 收口 |
| 26 | 11/22 | 候补 A：EXP-58 相机历史丢弃 → EXP-60 BEV 通道 dropout | 单点超参每周 ≤2 张 |
| 27 | 11/23 | 候补 B：EXP-63 质量加权 cls → EXP-61 cls:reg | 同上 |
| 28 | 11/24 | 候补 C：EXP-62 dir/yaw → EXP-64 分配阈值 → EXP-70 Truck×3 anchor | 同上 |
| 29 | 11/24–25 | buffer：UNRESOLVED 探针补齐；**EXP-65 36e**（30e 末段仍升时占此槽+顺延） | |
| 30 | 11/25 | **月度收官**：§11 全表回填、组合最优 ckpt 三口径定稿、月报、SWA pilot 补账确认 | |

**三卡候补池（条件卡未触发时按序取）**：EXP-53 GA → EXP-45 head-GN → EXP-56 SGDR →
EXP-58 相机丢弃 → EXP-60 BEV dropout → EXP-61/62/63/64 单点区 → EXP-68 h 携带（须先过
冒烟门）→ EXP-70 Truck×3 anchor → EXP-66 交叉臂（若双正）→ EXP-34 lr 1e-4。
**三卡 12e 快筛档用法**：需要赶判决的对照（如 28a/28b、hdim64 初筛）可降为 12e 三卡
（≈7h），ep6–8 先看方向，过线再补满 24e——预注册必须写明降档与判读规则。

**候补池（GPU4 空槽按序取）**：EXP-67 通道组 knockout → EXP-69 过拟合 gap → EXP-10 →
EXP-29 → EXP-24 → EXP-32 → EXP-14 → EXP-15 → EXP-09 → EXP-27 → EXP-39（零训练探针与
实现半天的卡优先于纯训练卡）。
**超载规则**：宁可砍 P2 卡，不可砍 M-C 的 seed 槽与 §8 的 M1/M2/M3；每周日晚对表 diff 一次。

---

# 15. 自助判读手册（签名 → 归因 → 下一张卡）

> 无人可问时的"急诊指南"。先对签名，再拉卡；每次判读写进该卡的结果行。

| 签名（训练 stats / 探针 / AP 曲线） | 归因 | 下一步 |
|---|---|---|
| `clamped_ratio` > 80% 持续 | KL 蒸馏通道闭合（E06/E25） | 预测线：EXP-11；主线：EXP-32 组件 |
| `post_std → prior_std`、`mu_diff_sq→0` | posterior 被 prior 吸收 | EXP-15（β_rep 0.3） |
| ep1–2 loss 尖峰 / grad_norm 连续 >100 | 早期 prior 弱、drop 噪声大 | EXP-13（课程化 drop） |
| `pred_loss` 早平台且 KL 健康 | innovation 信号被淹没 | EXP-14（引 §135 反例） |
| 单卡 AP 前几轮崩但机制探针正常 | 口径（E28），不是退化 | 只看机制门；三卡见真章 |
| 同 epoch 单类 +N 另一类 −N（类别跷跷板） | 类别方差再分配（§104.24.5/6 镜像） | 看窗口均值与配对 d_i，勿追单点 |
| 窗口 ep12–16 阴跌而早期峰值高 | 相位/日程错配（E19 §111.5、§150） | EXP-33（30e）→ EXP-34（lr） |
| 机制探针 PASS 但 matched AP 回退 >1 | 机制与 AP 解耦（arm P 前车之鉴 §107.8） | 组件只进 Analysis；查 §111 当期门槛 |
| Q/reader 类组合中 Car 2D 连跌 | 分数重排的几何非均匀性（E14 固有） | 报护栏数字；EXP-05 γ 敏感度曲线 |
| 探针没跑就想要结论 | §135 型 UNRESOLVED | 补探针，禁以训练损失代判 |
| 三卡 run 与单卡 screen 方向相反 | 两级口径不同（E28） | 信三卡；单卡只保留机制判决 |
| 新 head 支路 loss 降但 AP 全线 −N | 支路与主任务抢容量/梯度 | λ 减半重试一次，再败归档负结果 |
| val 曲线在窗口外突然新高 | post-hoc 诱惑（§110.2 教训） | 只记入"全轮峰值"，不改变预登记判据 |
| drop-pred 探针 prior 涨、rival 也涨 | 整体可预测性提升、相对优势未变（§107.8 模式） | 看 cal_gap 与 win，不看绝对值 |

**通用三问（任何判决前）**：① 判据是看结果前冻结的吗？② 对照臂是同 seed 配对吗？
③ 这个效应量过没过当期可分辨门槛（E19）？

---

# 16. 单卡 mini 预注册模板（复制即用）

```markdown
# EXP-xx 预注册（日期，GPU）
## 假设（机制级一句话）
## 依据（E## / §）
## 唯一变量（config 键 = 旧值 → 新值；其余零改动声明）
## 源码基点（commit SHA + 新增文件 SHA256）
## 协议（GPU / epochs / seed / batch / 硬门：runtime 入口 + jit eval sha）
## 预登记门（看结果前冻结）：
  - 机制门（探针名 + 数字阈值 + 探针点）
  - AP 门（对照臂是谁、配对方式、护栏类）
## 三分支预案（过 / 半过 / 败 各自下一张卡编号）
## 止损（几次修改机会、禁扫参声明）
```

---

# 17. 月后备选池（本月不启动，下月再评估）

1. **对象中心 RSSM**（todo 方向 5）：对象级 (h_i, z_i) + 跨帧身份——依赖方向 2/4 观测器复活。
2. **高度体积 lifting**（todo 方向 3）：多高度假设完整版（EXP-21/22 失败后的观测侧路线）。
3. **7 帧 clip 观测复用**（E23，2.29× 观测段上限）：协议变更，等 BN-14 收益不足以支撑多 seed 时再评。
4. **自蒸馏**：ep18 teacher → fresh student（`train_distill` 基建已存在，§83）。
5. **雷达支持条件化融合**（C1 遗产，§80/§87）：分层证据已在 §112.2 冻结。
6. **双向一致性 latent**（forward rollout + backward 重建）。
7. **DreamerV3 式 KL/lr 协调完整移植**（MCI-Pred §136 只做了一半）。

