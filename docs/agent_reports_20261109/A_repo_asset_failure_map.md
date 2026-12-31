# 报告 A：R4Det 仓库「资产-失败-约束」图谱（2026-11-09）

> 撰写：研究分析代理（只读任务）。证据范围：`docs/training_runs_full.md` 全量（§0–§212，35,560 行逐段读完）、`docs/todo.md` 全量、`IDEA.md` 全量、`docs/rssm_paper_research_reset_20261104.md`、`docs/sgcb_readout_topconf_plan_20261105.md`、`docs/prediction_line_idea_bank_20261025.md`、`docs/bottleneck_audit_and_month_plan_20261025.md`、`docs/rssm_bottlenecks_and_related_work_20261104.md`、全部 64 份 `docs/*prereg*.md`（三份现行 predictor 线 prereg 全文精读 + 其余 61 份逐份标题/门扫描）、代码 `r4det_laca_sgcb_20261105` 快照的 `rssm_fusion.py`（2783 行，全部 fusion 类）、`sgcb/sgcb_head.py`（541 行）、`R4Det.py` 接线点。未跑任何 GPU 任务、未改任何现有文件、未 commit。
>
> 本文目的：为「把项目发展成顶会论文 + 给 predictor 线一步到位替代方案」提供**内部证据底账**。只陈列证据与风险，不做方向裁决。

---

## 0. 一页速览

1. **predictor（下一帧预测）线已 5 次判负 / 2 次悬置**，每次各钉死一个病根：目标形式（绝对图→§180）、因果泄漏（同帧目标→inline §209）、KL 配方（BalanceV1 §208 −1.66）、梯度活性（BPTT0 死梯度 §208.8→bufpred 修复）、递归通路（B-b OOM §212，未启动）。第六次尝试 **CanvasDynamics** 已于 2026-11-09 预注册冻结（`docs/canvas_dynamics_prereg_20261109.md`，尚未启动，`training_runs_full.md` 尚无对应节）。
2. **当前最接近论文的正资产**是读出侧：SGCB 单卡 +2.1417（ep12–16 窗口均值，§207.5）与同 checkpoint on/off 配对 +3.0724（§209.2）；Q-only 三 producer +0.6630（§179）；官方 parity 18e 基线 44.2573（§208.1）。dense 时序机制侧的全部结构收益仍为 UNRESOLVED 或判负。
3. **必须先答的论文必答行**全部未答：DL-0 同结构 deterministic 对照（DRAFT/NOT LAUNCHED）、RSSM−GRU（−0.1298 UNRESOLVED §194）、采样/KL/prior 拆分（§105-② 从未跑）、scene-disjoint 确认集与第二数据集（reset §3/§8，均无）。
4. **硬约束**：显存余量 <1 GB 的三卡形态（bufpred 22.5 GB / B-b 两次 OOM）；单 seed 噪声地板（窗口 Overall sd 0.81–1.35，n_eff≈1.3–1.5，可分辨量级 ≥+2.0）；Cyc loose 跨 seed std 3.85–4.15；checkpoint interval=2 结构性漏峰。

---

## 1. 失败总账（predictor / 时序线逐笔归因）

### 1.1 主判据说明

predictor 线的统一机制判据是 §107 冻结探针（见 §3.3）：`next_frame/frame2` 轴上 prior 的校准 specific-R²（cal_r2）是否超过 persistence（`posterior_now(t)`）且逐元素 win >0.5。**截至 2026-11-09，所有已跑 checkpoint 的该读数全部为 `PRIOR_BELOW_PERSISTENCE`**（同一探针、同一口径、跨 9 个臂复现，见 §3.3 三次正式 verdict + 6 次延伸）。

### 1.2 逐笔失败台账

| # | 实验（记录节） | 载体/配方 | 梯度 | 因果 | 目标 | 探针判决 | AP 效应 | 一句话归因 |
|---|---|---|---|---|---|---|---|---|
| 1 | 臂 P go/no-go（§107.8） | 主线+GP-MSF+BPTT1 ep18，只加辅助预测监督提案 | （未实现，闸门即探针） | — | e_{t+1} | FAIL（prior 0.5134 < rival 0.5925，win 0.437） | — | prior 无梯度来源（free-bits 钳死 99.8%）且无预测目标；给死 prior 贴监督救不活 |
| 2 | BalancedPred v1 12e（§116） | N4/BPTT1 单卡，balancing+per-cell+predictor 三件套 | 活（BPTT1） | 同帧目标（泄漏未修） | e_{t+1} | ep8 gap −0.0407/win 0.3916；ep12 缺失判 UNRESOLVED | 峰 42.93@ep8（单卡自比，无同协议对照；§208.4 判定「稳定提升」属过度解读） | 三件套捆绑，无法归因单项；探针从未穿门 |
| 3 | BalancedPred v2（§135） | 同上，pred_weight=3+KL 恒满 | 活 | 同帧 | e_{t+1} | ep8 判 PRIOR_BELOW_PERSISTENCE，ep12 缺失 | 峰 40.1773@ep9，比 v1 差 −2.75 | 加压无压力前提，更差 |
| 4 | MCI-Pred 24e（§136） | MCI 载体+预测支路，三卡 | 活 | 同帧 | e_{t+1} | **探针从未跑，UNRESOLVED** | 窗口 40.4694（+1.09 vs MCI-v2），峰 42.0882@ep15 | AP 疑似正但无机制证据，按口径不得写 PASS |
| 5 | DP-0（§160） | N4/BPTT1 12e 单卡，drop p=0.25+balancing+innovation pred | 活 | 同帧 innovation | e_{t+1}−e_t | **FAIL 三点**（gap_spec −0.2303→−0.0921，win 0.312→0.345，两点均劣于冻结参考） | 单卡不横比；峰 40.2014@ep8 | drop 只换掉修正项，`feat` 残差底座仍在——模型把修正项做小即可过关；free-bits 仍压 92% 元素 |
| 6 | MO-1（§162） | 同 DP-0，dropped 样本残差底座换上一帧 detach feat | 活 | 同帧 innovation | 同上 | **UNRESOLVED**：ratio 1.506 达 PARTIAL 线（收窄 29.28%），但 win 0.340 未过 0.5，且 target 方差 0.1093 > 2×N4 振幅护栏触发 | 单卡不横比；峰 39.2533@ep9 | 尺度归因审计（§162.10）：改善非纯振幅伪影（三口径归一化后仍改善 22–25%），但 prior 仍输 persistence；**有真实但不足以利用的时序信号** |
| 7 | PPR 12e（§172） | N4/BPTT1，检测读出改 `feat+0.05·Conv([h,mu_p])`，无 predictor | — | — | —（只读出） | ep8/ep12 均 PRIOR_BELOW_PERSISTENCE（R² gap −0.240/−0.254） | ep8–12 均值 38.4738（单卡自比） | 把 prior 接进读出不等于 prior 可预测 |
| 8 | KL-balanced PPR + next-frame predictor（§180） | 同上+predictor `g([h_t,mu_p])→e_{t+1}`，pred_weight=1 | 活（BPTT1） | 干净（跨帧） | e_{t+1} 绝对图 | **M1 FAIL**：ep8 gap −0.0801/win 0.348；ep12 −0.0746/win 0.361；尺度归因排除振幅伪影（ratio 1.15–1.18） | 相对 KL-only 仅 +0.1006（3/5 epoch 正），相对 PPR-only −0.2395 | pred_loss 0.153→0.0021 可优化，但**绝对目标 82% 公共模可被平滑解拟合**，未来信息未写回 prior |
| 9 | A-4 oracle 上界（§182） | 冻结 ep18，`z+α(z_{t+1}−z_t)` 反事实 | — | oracle（不可部署） | — | WEAK_POSITIVE：α=0.25 配对 +0.7605；α=1.0 −14.45 | 只授权一次 12e 筛选 | 未来增量信息真实但少，且只能小幅混入（量级契约 D8） |
| 10 | Posterior-delta（§183/§187） | `z+0.25·g([h_t,mu_p])`，目标 sg(z_{t+1}−z_t) | 活（历史 detach 缓存+当前帧重算） | 干净 | 残差 | **M1 FAIL**：ratio 2.1919、future_win 0.0153、cosine≈0 | ep8 训练 val 39.66 不作数 | 预测范数 1.96× target、方向无信息；**关闭全局预测线** |
| 11 | 前景门控交付三探针（§184） | 只读，oracle 未来残差 × 7 种空间门控 | — | oracle | — | **载体否定**：七配置中 `G≡1` 严格最优（+0.7605），gt_next（完美下一帧前景门）最差（+0.1729）；反门控两臂也损失（§184.6） | — | oracle 增益空间弥散；**任何空间选择性交付都破坏价值**——未来预测的交付通道问题先于预测能力问题 |
| 12 | WM-0 frame-drop（§188） | leaky 体系（missing_obs ep12）零训练 | — | — | — | PRIOR_USE_PARTIAL：k1 保持 82.61% 3D，但 BEV −2.85/2D −4.03 击穿 | — | prior 路径非空，但主要载体是当前帧 alignment 泄漏 |
| 13 | WM-1 严格 prior（§191） | 移除 ConvGRU 前当前帧 deform-align，12e | 活 | 干净（去泄漏） | — | **prediction FAIL**（h=1 gap −0.1197~−0.1403）；strict frame-drop k1 3D 保持率仅 **37.58%**（vs 泄漏 82.61%）；transplant h/z 显著伤 AP（−1.24/−3.64/−5.41） | ep8–12 均值 36.0241（比 leaky PPR 低 1.8–2.4） | 判 **M1_DEPENDENCE_ONLY**：state 被因果使用，但不是可预测 prior；**82.61% 的旧读数主要由 current-feature align 泄漏贡献** |
| 14 | WM-2 compact 世界模型（§193） | 16×16×32 detached 分支+Doppler action，12e | 活（latent 侧） | 干净 | 画布 latent | latent probe ep4/ep8 **PASS**（gap 8.54/43.11、win 0.85/0.93）；但 P3 object-delta 仅 PARTIAL（delta 无独特目标运动信息：与 mu_q/shuffle 同效）；P4 **ACTION_NOT_NECESSARY**（actual/zero/shuffle gap 差 <0.004） | ep8–10 均值 35.23（同 12e 屏最低），ep11 人工止损 | 低维状态**可以**预测自身 latent，但该能力 (a) 与 action 无关 (b) 不含对象级运动信息 (c) 检测完全断开无 AP 价值；**detached compact carrier 关闭** |
| 15 | 完整 detector Q integration（§171） | Q 进全模型联训 24e | 活 | — | — | — | ep12–16 38.1499：对 seed0 −0.3954 候选门 FAIL；同 ckpt Q-on−off +0.29~+0.48，但 Q-off 本身相对 seed0 −2.62 | Q 辅助梯度损伤共享表示 > 部署期重排收益 ⇒ **隔离条件（冻结共享表示）是 Q 线成立的前提** |
| 16 | Lagged Doppler action（§192） | CPU 只读 640 帧 | — | — | — | LAG_ACTION_PASS 但近似恒等：t−1 vs t ego 解算位移差 q90 0.0033 m（≈0.01 格） | — | 滞后 action 不是独立变量；DC-RSSM-2 的 24e 负结果（§68.9i/j：−0.7464，Ped −6.35）不能靠 lag 修复 |
| 17 | Doppler action 6e gate → 24e（§176/§178） | 零初始化 7→16→2 action 注入 ConvGRU | 活 | — | — | 接线 PASS（available=1、非零） | 6e：+1.2784/+1.5509（early signal）；**24e ep18 FAIL STOP：−1.3923/−2.0756，Cyc loose −5.66/−6.07（3D/BEV/2D 三口径同塌）** | early signal 是瞬态；共享主干全模型联训把局部信号变成类别 tradeoff；action 健康读数 ≠ 预测价值 |
| 18 | BalanceV1 上主线（§208） | 三件套移植 official parity N3/18e mask_v2 | **predictor 死** | — | e_{t+1} | §107.9 ep2/8/12：cal_gap 最接近 −0.035、win 0.423，仍未过门 | **−1.6581**（窗口），14/18 epoch 负；BEV −1.78 同步下降 | ① per-cell free-bits 量纲错位（256ch 求和后 clamp → 有效 floor 低 256 倍）→ KL raw→0.0066，随机通道信息增量被抹平；② L_rep 压 posterior（mu_diff² 0.0043→0.0008）；③ **§208.8 修正：BPTT0 下 predictor 是死代码**（checkpoint 12 键 max\|Δ\|=0，`find_unused_parameters=True` 静默豁免），pred「回升」只是 no-grad 观测读数 |
| 19 | inline pred × LACA（§209，prereg 20261107） | 主线逐元素 KL + 内联 `g(h_t,mu_p)→ê_t`（当前帧目标） | **活且拉偏**（ep2→4 权重 Δ=0.113；共享路径漂移 transition 0.43/prior_mu 0.56/align 0.48–0.73） | **泄漏坐实**（deform-align 吃目标帧 feat；prereg §8.2 预警成真） | e_t（当前帧） | **PRIOR_BELOW_PERSISTENCE**（ep8 gap −0.228/win 0.318；ep12 −0.215/0.307）；same-frame 大胜（gap +1.108）仅证明 prior=当前帧再编码器 | ep12–13 对主线 −0.7/−2.3；ep8 深 V 36.09（Car −12.3 全类同跌）→ 判负 | pred_loss 0.15→0.0006「收敛」与探针恶化并存 = 泄漏解+公共模态双重糊弄；**活的梯度被引向错误目标**（与 §208 死梯度是两种不同失败） |
| 20 | bufpred（§210，prereg 20261108） | `BufferedPredictiveRSSMFusion`：keep_pred_grad+checkpoint 跨帧残差目标（一次关掉死梯度/泄漏/公共模态三病根） | **活**（门 2 PASS：ep2 vs ep4 权重 max\|Δ\|=0.1237） | 干净（跨帧评分） | 残差 `e_{t+1}−align_z(e_{t+1})` | **门 3（探针主判）未跑**——ep11[300/1902] 被用户提前终止（2026-11-09 13:58），机制判决悬置（epoch_8.pth 在盘可补跑） | ep9 44.3218（峰，未落盘）/ep10 42.7744（best saved）；对指定对照 SGCB 单卡 −3.2~−3.6，**对主线同期未落后（ep9 +0.45）** | predictor 在三卡形态下未在 SGCB 之上兑现增量（第三次 AP 不兑现）；但单卡→三卡协议效应与 predictor 效应在本 run 内不可分 |
| 21 | B-b fusion-only bptt1（§212，prereg 20261109） | `FusionOnlyBPTTBufferedPredictiveRSSMFusion`：t=1 整帧 fusion checkpoint 带图，KL/检测梯度首次穿递归 | 设计活（CPU 19/19 过） | 干净 | 残差（双对） | 未启动 | 两次 launch **均 OOM 于首 backward**（请求 210MB 失败，已分配 22.27GB）——判定为**真实容量溢出**（峰值 ≈ bufpred 22.5GB +1GB > 可用 23.2GB），allocator 旋钮（gc 0.9/0.6）无解 | 递归梯度格被显存封死；§212.4 列削峰方案（t=2 前向 checkpoint / 关 t=0→t=1 对）待用户恢复 |
| 22 | CanvasDynamics（prereg 20261109，**未启动**） | stride-2 低分辨率画布 128ch@108×124 附加式载体 + obs-blind 演化 + 固定低通零初始化写回 + SGCB canvas_ctx 注入 | keep_pred_grad 沿用 | 同帧评分（索引钉死：预测对象=即将到来的评分帧，输入不得含该帧观测；硬单测 blind_to_current_obs） | 当帧画布残差 | 门 3 = 画布版探针 cal_gap>0 且 win>0.5（persistence=上一帧画布残差，同分辨率同式） | 门 4 = ep12 ≥43.53 + canvas-off eval 单列（SGCB-v1 三卡首测数） | 最新一步到位替代方案：把 predictor 载体从全分辨率密集图搬到低维画布；停止条件=两次 PRIOR_BELOW_PERSISTENCE 即判负 |

### 1.3 共同失败模式（结构性 vs 可修复）

**结构性（换载体/换叙事才可能解决，不是调参能救）：**

- **S1 prior 从不 load-bearing**：训练从不出现「无观测也要出 latent/出框」的时刻，prior 唯一梯度来源是 free-bits 钳死后的 KL（99.81–99.84% 元素零梯度，§105/§201.4）。DP-0/MO-1 证明即便人为制造观测缺口，只要 `feat` 残差底座/当前帧 alignment 还在，模型的最省力解仍是「把修正项做小」（§160.9、§162.1）。
- **S2 persistence/公共模态双无敌**：BEV 85.6% 样本无关公共能量（残差/raw=7.91×，§104.37.5）；e_{t+1} ~82% 可由平滑共模拟合（§180.5）；绝对目标可被「复制」解通过。persistence 赢的根本原因是场景静态占比高（idea bank §0 锚点）。
- **S3 z 的双角色**：`output = output_proj(z_t)+feat` 让 z 同时承担「外观存储」与「动力学」，这是 KL/预测目标都收敛到平滑解的根源（IDEA §2.6 核心判断；§107.4 align_z 疑点未裁决）。
- **S4 交付几何问题**：即使 oracle 级未来信息，任何空间门控交付都单调损失（§184：G≡1 严格最优）——**先解决「未来信息往哪里交付」，才谈「未来信息如何预测」**。
- **S5 机制-AP 解耦**：latent probe PASS ≠ 检测收益（WM-2）；AP 疑似正 ≠ 机制成立（MCI-Pred §136）；机制过门 ≠ AP 过门（臂 R 设计风险、§184 前车之鉴）。四象限逻辑（§81.6）。
- **S6 共享主干联训的类别零和**：Doppler（§178）、Q integration（§171）、A 簇 IoU（§164/165）、C3（§166）全部呈「Car/Truck 涨、Cyc/Ped loose 崩」的同构指纹；只有**冻结共享表示的读出侧操作**（Q-only §179、互补读出 §123、SGCB probe1 §209.2）绕开了这个模式。

**可修复（已修复或已有规范）：**

- 死梯度：keep_pred_grad + 局部 enable_grad + checkpoint 重建（§208.8 规范「跨 BPTT 移植辅助支路必先验梯度活跃性」；bufpred 门 2 PASS 实证）。
- per-cell free-bits 量纲：floor 必须按 latent_dim 重新定标或退回逐元素（§208.6）。
- 因果泄漏：同帧目标→跨帧 buffer 残差目标（bufpred）；alignment 吃当前帧的泄漏通道已由 inline prereg §8.2 预警并在 §209 坐实。
- 探针效度：尺度不变量（RMSE ratio）+ 振幅护栏 + bootstrap CI（§162.4/§162.10 修订）。

---

## 2. 论文可用资产清单（统一口径，全部带出处）

> 口径声明：区间均值 = fixed window ep12–16 五轮等权（不完整写实际跨度与 n）；全轮峰值 = 值@epoch（与权重是否落盘无关）；best saved 仅表 checkpoint 可用性。**两套基线并存且不可混表**：corrected 24e 线（lr 1.5e-4，`b403963`）与 official parity 18e 线（officialized bundle，AdamW 2e-4，含 GDC/SRP/depth/FRPN/MRF3Net、关 PDF/IGDR；todo.md「GPU5/6/7 接力」条目）。

### 2.1 基线（主表锚点）

| 资产 | 数字（窗口 / 全轮峰值 / best saved） | seed 数 | 出处 |
|---|---|---|---|
| corrected N3/BPTT0 matched 24e（论文旧主表基线） | **37.8594 ± 0.8128**（三 seed；极差 1.5837）/ 42.1409@ep9 / 39.3082@ep7 / 41.3900@ep18 等 | 3 | §174 |
| seed0 单点（配对对照） | 38.5453 / 42.1409@ep9 / 41.3900@ep18 | 1 | §151/§150 |
| matched GRU 三 seed（RSSM−GRU = −0.1298 ± 1.9470，95% CI [−4.97,+4.71]，1正2负 ⇒ **UNRESOLVED**） | GRU 37.9892 / RSSM 37.8594 | 3+3 | §194/§201 |
| **official parity N3/18e mask_v2（当前主表基线）** | **44.2573 / 45.0920@ep13**（单 seed） | 1 | §207.5/§208.1 |
| N4（seq_len 4）BPTT0（admissible negative：−1.0604/−1.7204，Cyc loose −4.21/−5.27） | 37.4849 / 38.5919@ep10 | 1 | §163 |
| BPTT1 matched（−0.3191；Truck +5.05 / Cyc loose −4.10） | 38.2262 / 39.4481@ep6 | 1 | §151 |
| N2 BPTT1（−1.6328） | 36.5934 / 40.0807@ep6 | 1 | §153 |
| 数据流修复包（pre→post，+2.5345；Truck +3.34、Cyc loose +7.01） | — | 1 | §150 |
| commit 链归因（459f3f2 单独 −2.3463 → a502959 +2.3953；完整包 window-neutral/峰 −2.0759） | — | 1 | §157 |

### 2.2 正结果（当前全部读出/选择侧或 oracle 级）

| 资产 | 统一口径数字 | 单变量声明 | 出处 |
|---|---|---|---|
| **Q-only 三 producer**（只训 conv_iou 12,336 参数，冻结 producer ep24） | Overall 3D Δ `+0.5933/+0.4698/+0.9258`，均值 **+0.6630**（sample std 0.2358），3/3 正；BEV +0.5734 3/3 正；Truck strict +2.3912 3/3 正 | **多 producer 复现，但 Q 训练 seed 固定 0（三格是 producer replication，非 Q 训练 seed）**；81 项按三 seed 均值 35正/46负，Car 2D 0/6 正 | §179 |
| Q-only 早期口径（ep18 producer，2e/4e） | seed0 +0.4549 / seed1 +0.4520（两 seed 均值 +0.4535）；4e 固定 endpoint +0.4275 | 2 个 Q 训练 seed | §154/§155/§156 |
| Q-only 因果定性 | **纯候选选择收益**：26,751 个 GT 的 raw max IoU 改变量 0/0/0；boxes×scores 交互项 +0.64/+0.97/+0.70；retained-post GT 重排 Car +231/Truck +20.3/Cyc −158.3/Ped −49 | — | §190.3/§190.4 |
| GRU+Q 对照（GATE_FAIL） | +0.2074（3/3 正但 Overall 2D −0.69/−0.81 击穿保护门）；**RSSM+Q − GRU+Q = +0.4556，95% CI [+0.1743,+0.7369]，3/3 同向** | 三 producer | §197 |
| **SGCB 单卡观测 run（LACA+SGCB v1，18e-horizon ep17 受停）** | **46.3990**（ep12–16 n=5）/ 峰 47.5247@ep9 / best saved 46.4998@ep16；对 parity_base 同口径 **+2.1417**；BEV +2.0135 / 2D +1.9656；**Car strict −3.1627 保护门红灯**（Truck +5.73、Cyc loose +6.47、Ped −0.47） | 双开关同开（LACA+SGCB），单卡 GA6 协议单列不与三卡横比；LACA-only/SGCB-only 拆分臂未跑 | §207.5/§207.6 |
| **SGCB probe1 同 checkpoint on/off 配对**（ep16，唯一变量=Δ 界） | **Overall 3D +3.0724**（on 46.7876 vs off 43.7152）；Car strict **+13.4989**（off 臂 Car 48.58 ≪ 基线 64.63 ⇒ SGCB 是补偿者非伤害者；候选 c 排除，a/b 支持） | 单 checkpoint、单 seed | §209.2/§209.6 |
| SGCB 机制诊断 | Δ 头塌缩为近常数饱和形变（w 维 100% 饱和、\|Δ_trans\|≈1.75–1.81 m 但实际交付 \|gate·Δ_trans\| 仅 0.075–0.077 m）；keypoint 常数模式错位（Truck 85.8% >0.5 m，A 臂依据）；published h/z 对 Ped 中心残差无线性增益（ΔR² −0.13/−0.79） | — | §209.3–§209.5 |
| **SGCB v2**（解耦残差 Δ_bias⊕Δ_cand + decoded footprint + 蒸馏初始化） | §211 正式 18e 于 2026-11-08 启动（GPU4，进行中）；冒烟 250 步全 finite，loss 5.07→3.49 | 蒸馏初始化含 v1 习得信息（论文主表需披露或关 distill 重训） | §211（及未编号节「SGCB v2 实现+250 步冒烟」） |
| 互补读出（冻结 legacy source，Car 图像几何 + Truck 质量分 reader） | 组合 43.26812（**+1.13932**）；双新 reader seed +1.1141/+1.1693；Car/Truck 5/5 epoch 正 | **post-hoc、同 source、已查看 val**；未移植 corrected/parity 线 | §122/§123 |
| A-4 oracle 未来后验（不可部署上界） | α=0.25 配对 **+0.7605**（Car +1.34/Truck +0.82/Ped +0.88/Cyc +0.01）；α=1.0 −14.45 | oracle 反事实，WEAK_POSITIVE | §182 |
| GP-MSF（legacy） | 同 seed +1.3293 / 三 seed +0.1701（**低于当期可分辨量级**）；峰 41.8270@ep15 | 融合+DL-0 变量混杂（§104.24.14 用户纠正记录在案） | §104 |
| arm A（GP-MSF+BPTT1，legacy） | 窗口 41.2327（同 seed +1.9518 / 三 seed +0.7927，均低于 +2.0 门槛） | 同上 | §108.5 |
| checkpoint averaging BEV（§45，legacy） | +0.41（BEV） | legacy | §45 |

### 2.3 方法论资产（探针/审计工具链，论文 Analysis 章直接可用）

- **§107 冻结探针族**：`probe_prior_prediction.py`（128 序列、64/64 互斥校准、stride 8、calibration-mean 去除+affine 校准、逐元素 win）+ `probe_prior_scale_attribution.py`（channel-macro 归一化、affine calibration、1000 次 sequence bootstrap、shuffle null；三臂旧 JSON 216 个数值复现至 6.7e-16，§162.10）。
- **历史反事实电池**：13 臂（§104.37）+ corrected 三 seed 复测（§190.5）+ GRU 同五臂对照（§195.4）。
- **量级契约 α 扫描 / 公共图扣除 β 扫描**（§104.38/§104.39，Case B 判定 + head 无 norm 代码级根因 E27）。
- **候选链审计**：pre-NMS 三级审计（§128–§133：raw→topK 丢 1551 GT、预算 +0.0255/+0.0247、legacy quality 重排否决）、staged coverage + official one-to-one match（§195.2/195.3）、Q-only pre-NMS 因果审计（§190.3）。
- **近失带几何审计**：`nearmiss_geometry_audit.py`（oracle 分解 +4.14，Car z 62.9%/Truck size+h 67.0%，§110/§164/§168/§175/§189.6）+ `cyclist_damage_decompose.py`（逐 GT 配对四象限判别，§167）。
- **eval power audit**（§111）：窗口 n_eff、seed-null 阈值（见 §3.6）。
- **前景/门控探针族**（§184 P0-1/2/3 + 反门控两臂）、**WM 探针族**（frame-drop、transplant、object-delta、action-necessity）。
- **GT 往返自检**（§159）：评估链端到端无损（3D/BEV=101.25 上限），2D=89.57 投影口径天花板。
- **门控纪律本体**：预注册冻结制（64 份 prereg）、三口径记录规范、anomaly off + numba-jit eval 启动硬门（AGENTS.md；jit 29.1×、81/81 逐位等价 §104.28）。

---

## 3. 硬约束清单

### 3.1 显存 / 吞吐 envelope（三卡 24GB 卡）

| 项 | 数字 | 出处 |
|---|---|---|
| corrected N3/BPTT0 主线 | 10,061.7 MB/rank；1.0177 s/iter | §163.6 |
| BPTT0 GP-MSF | 13.7 GiB/rank；BPTT1 17.9–21.8 | §104 |
| bs4+active+BPTT0 | ≈23,646/24,576 MiB（96%，禁用） | §104.14 |
| BPTT≥2 | OOM >24GiB | §104.10 |
| val batch | bs=4 上限（bs6 OOM）；b250e0d | §51 |
| bufpred（三卡 bs2×GA2） | 稳态 22.5GB，余量 <1GB；bs1×GA4 硬否决（BN1d 拒绝 (1,33)）；首次 OOM=1.42GB 碎片空转，`max_split_size_mb:128,gc_threshold:0.6` 修复 | §210.1 |
| B-b fusion-only bptt1 | **两次 launch OOM 于首 backward**（已分配 22.27GB+210MB 请求失败）= 真实容量溢出；净增 +1.0–1.5GB | §212.3 |
| SGCB 单卡（bs2×GA6） | 23.7–24.0 GB（余量 ~340MiB，数据相关 OOM 尾部风险）；逐 anchor 输出张量 +140MiB | §207.2/§207.4 |
| anomaly off | 2.58× 提速、数值不变（5.22→2.02 s/iter，it2 指纹相同） | §104.20.12 |
| numba-jit eval | 29.1×（481.3s→16.56s warm），81/81 AP 逐位相等 | §104.28 |
| DDP 税 | SGCB 小算子图使 DDP 每 iter +~1.5s（单进程 2.5s vs 三卡 4.39s）；`find_unused_parameters=True` 静默豁免死参数（§208.8 事故） | IDEA §3 关联备忘 |
| 单卡/三卡口径 | BN 批组成不同 ⇒ 单卡 12e 永不与三卡横比（E28）；单卡 GA6 与三卡 GA2 等价性先例：§180/§207/§211 | §116/§135 |

### 3.2 工程陷阱（每次启动必须绕开）

1. **legacy Box3D flag**：`training_old_version.use_old_version()` 必须在 mmdet3d import 前置位；runpy/exec 包装入口会让 spawn worker 重放包装文件 → flag 冻结为 False → ep1 塌缩到 0.46（§104.20 全链条闭环）。
2. **`rssm_bptt_steps` 静默默认 1**：类签名默认，76 个历史 run（含 43.1449 seed1）中招；driver v2 对缺 key ABORT（§104.29.4）。
3. **checkpoint interval=2 漏峰**：42.1409@ep9、44.3218@ep9（bufpred）等峰值权重均未落盘；奇数 epoch 无 val/权重（Run 10 ep11、§210.2 同款损失）；CanvasDynamics prereg 已用 `evaluation.interval=2` 自洽化处理。
4. **探针口径事故**：`use_old_version()` 晚于 import → evaluator 静默降级（39.51 vs canonical 42.24，prediction SHA 逐位不变，只看 SHA 会漏判，§104.38.3）。
5. **评估 harness 漏传参数**：supervisor `run_eval` 忽略 context_mode 第三参数 → 三路评估同结果误判 FAIL（§181.6，修复 `d3d31d4` 后重评）。
6. **watchdog 误杀/误续跑**：SIGTERM traceback 追加同 log 触发整文件 grep 误杀（§104.31，修 `afe3f28` 轮转）；posterior-delta FAIL 停止后残留 CUDA context 被误判崩溃错误续跑（§183.4）。
7. **git worktree 缺 data 软链**：新快照启动 bootstrap 失败（§179.5 data symlink 根因）；run script 已自动建链。
8. **DDP kill 模式匹配**：rank cmdline 为相对路径，`grep fusionbptt1` 匹配不到，需按 master_port/PID（§212.3）。

### 3.3 探针方法学（§107 精确定义与全部 verdict）

**定义**（`docs/drop_pred_screen_prereg_20261025.md`、§107、`me_rssm/sanity/probe_prior_prediction.py`）：冻结 checkpoint 上取 128 个等距 val 序列、calibration/evaluation 64/64 互斥、spatial stride 8；主判轴 `next_frame/frame2` = prior μ_p(t) 预测 posterior μ_q(t+1)；rival = persistence `posterior_now = μ_q(t)`。指标：specific R²（先去除 calibration-half 均值图再逐元素 affine 校准）+ 逐元素 win（margin 0.02/0.55）；`same_frame` 轴与 target 共享 h_t，**只作对齐 sanity，不得当未来预测证据**（§107/§162.7/§180.4 一致声明）。修订读数（§162.4/§162.10）：尺度不变量 ratio = RMSE(prior)/RMSE(persistence) + win + channel-macro 归一化 + 1000 次 sequence bootstrap 95% CI；振幅护栏 = target 方差 >2× 参照 ⇒ UNRESOLVED。

**正式 verdict 全表（同口径）：**

| verdict 点 | checkpoint | h=1 gap（cal） | win | 出处 |
|---|---|---|---|---|
| ① 主线 ep16 | N4 legacy 24e | **−0.0636** | 0.439 | §107 |
| ② arm A ep18 | GP-MSF+BPTT1（臂 P 闸） | **−0.0792** | 0.437 | §107.8 |
| ③ balanced_pred | 12e ep2/ep8/ep12（最接近） | −0.035（ep12） | 0.423 | §107.9 |
| PPR | ep8/ep12 | −0.240/−0.254 | 0.369/0.364 | §172 |
| KL-bal PPR+pred | ep8/ep12 | −0.0833/−0.0736 | 0.348/0.361 | §180 |
| DP-0 | ep4/8/12 | −0.1395→−0.0732 | 0.312→0.345 | §160.7 |
| MO-1 | ep4/8/12（ratio 1.949/1.506/1.436） | −0.0670→−0.0407 | 0.300→0.351 | §162.7 |
| WM-1 严格 | ep8/ep12 | −0.1403/−0.1197 | 0.347/0.356 | §191.3 |
| inline pred | ep8/ep12 | −0.174/−0.230 | 0.318/0.307 | §209（20261107） |
| klonly_laca 对照 | ep8（无 predictor） | −0.138 | 0.405 | §209 |

**结论**：9 个臂 × 3 个 horizon 的所有已测 checkpoint 均为 PRIOR_BELOW_PERSISTENCE；`same_frame` 高分（0.68–1.11 gap）在全部臂上重现并被一致定性为共享 h_t 伪影。**探针方法学本身是最成熟的可复用资产**（§209.5 inline prereg 直接引用其协议与门）。

### 3.4 82% 共同模态 / 残差量级

- temporal residual/raw = **7.91×**（median 8.085），残差能量 **85.6%** 为样本无关公共图；特异 RMS≈0.41 仍为 raw RMS 0.164 的 2.5×（§104.37.4–5，E02）。
- 公共图不可扣：β=1 → 2.7368（比残差清零 2.9495 还差），随机置换图 0.0784（E04）。
- Case B：head（`shared_stem=False`、无 norm 1×1 conv）使 logits 对 α 严格仿射；α=0 → 2.9495（−39.30）、α=0.5 → −7.87、α=0.75 → −0.20、**α=0.9 峰 +0.48**、α=1.25 → −4.85；可用带宽 [0.75,1.1] 无平台（E03/E27）。
- 历史深度 k=2 饱和（k=0→1 +15.68、1→2 +2.17、2→3 −0.02，E05）。
- 候选链：raw→topK 丢 1551 GT（最大单项损失），预算 3000/6000 仅 +0.0255/+0.0247（新 TP 全在低分尾部，98%+ 新框为 background FP，§128/§133）。

### 3.5 弱类压力

- **Pedestrian**：strict 口径全模型贴零（0.10–0.2，物理瓶颈：BEV 格 0.32 m、行人足印 2×2.5 格、λ-recall@0.5=4.5%，§29；Ped 40.7% GT 零雷达点 §112.2）。Overall 杠杆：Ped strict +1 仅贡献 ~+0.1，**Ped loose +5 才贡献 ~+0.6**（IDEA §5 用户定调：主攻 loose）。
- **Cyclist loose**：跨 seed std **3.8462/4.1512**（§174），是四类最噪指标；A 簇/C3/Doppler/A8 全部在此类崩（−4.2~−8.2）。
- **Car strict**：3D 税 15.88 = 垂直几何（70.3% 近失配 BEV 已过 0.5 线；z oracle 62.9%/h 26.9%/size 15.6%，§110）；但跨臂「Car 涨 Cyc 崩」的零和指纹使其增益无法直接入 Overall。
- **Truck strict**：窗口极差 2.857（§167.5）；对结构改动最敏感（BPTT1 +5.05、C3 +4.20、Q +1.42~2.39）。
- Candidate mediation（§195.2）：RSSM−GRU 损失先发生在 **raw 几何**（−1.31pp），top-k/NMS 放大（−3.69pp after NMS）；Car 是最大残差（final TP −395）。

### 3.6 seed 噪声与可分辨量级

- corrected 三 seed 窗口 Overall sd **0.8128**（§174）；旧栈窗口 sd 1.35（§48.2/§111）；单 seed 配对 d_i 的窗口 sd ≈1.3（§111）。
- 窗口 n_eff≈**1.3–1.5**（自相关 ρ≈0.54–0.64，五轮不是五个独立样本）；纯 seed 零假设可产生 +1.53（逐 epoch，20/21 为正）/+2.22（窗口）效应（§111）。
- **可分辨量级：Overall ≥+1.5（逐 epoch 配对）/≥+2.2（窗口）；论文主张门槛 ≥+2.0 且三 seed 配对同号**（§111.7、reset §7.4、SGCB plan §6）。
- 类别级：Car strict sd 3.06–3.52、Cyc loose 2.48–4.15 ⇒ 单 seed 类别差 ≤1σ 一律不可判定（§167.5 把 A 簇主指标结论整体降级为「不可判定」的先例）。
- 样本量需求：检出 +1.0 需 n≈27/臂（双臂重采样口径），+2.0 需 n≈7/臂（§167.7 边界 4）。

---

## 4. 必答行（论文必须回答、当前未答）

| # | 必答行 | 现状 | 出处 |
|---|---|---|---|
| 1 | **DL-0 同结构 deterministic 对照**（概率包必要性：移除 prior/std/采样/KL，恒用 posterior_mu） | `DeterministicMotionAlignedLatentFusion` 已存在（`rssm_fusion.py:1119-1244`，BPTT0 下安全）；草案+启动硬门已写；**DRAFT / NOT LAUNCHED** | reset §6、todo 论文主线首条、SGCB plan §3.1 |
| 2 | **RSSM vs GRU** | 三 seed 配对 −0.1298，UNRESOLVED；两架构 history battery 敏感度接近（GRU shuffle −3.53 vs RSSM −3.41）⇒「RSSM 更会用历史」不成立 | §194/§201/§195.4 |
| 3 | **采样 vs KL vs prior 单变量拆分** | 从未跑（KL0 三 seed −1.05 是 legacy 且为组合包）；DL-0 通过后才许拆 sample→mean、KL→0 | §105-②、reset §6、§25 |
| 4 | **recon-off 消融** | recon 占总 loss 0.18%，全 val AP 消融从未做；recon 是否是 z 的观测锚未证 | §105-①、BN-11 |
| 5 | **seed 数** | corrected 主线 3 seed 已齐（§174）；**所有机制臂全部单 seed**；官方 parity/SGCB/bufpred 线单 seed | §174 vs 各臂节 |
| 6 | **scene-disjoint 确认集** | 无。同一 2040 帧 val 已被上百次自适应选择使用（prereg 冻结制缓解但不能消除选择偏差）；reset §3 明确要求冻结设计后整段 scene 隔离确认集，历史帧不得跨分区 | reset §3/§8 |
| 7 | **第二数据集** | 无（VoD 已列入 reset §8 计划，未跑） | reset §8 |
| 8 | **概率条件增益**（校准 NLL、interval coverage、弱观测分层净 TP） | 未测；reset §7.1 证据契约已定义（控常量方差/温度校准/fixed-noise 后 held-out 仍降 NLL） | reset §7 |
| 9 | **LACA-only / SGCB-only 归因** | 双开关同开（§207.4 声明）；拆分臂排在 SGCB plan §6 阶段 2，未跑 | §207.4/§209.6 |
| 10 | **bufpred 门 3 探针**（predictor 机制判决） | 悬置：epoch_8.pth 在盘，零训练单卡即可补跑（§210.2/§212.4） | §210.2 |
| 11 | **align_z 通道混合疑点**（z_aligned 对 mu_q cal_r2 仅 0.099 vs 未对齐 0.557） | 未裁决；需 reduced-rank/CCA 探针；只能记疑点不得写「对齐毁掉信息」 | §107.4、BN-16 V-1 |
| 12 | **2D 口径天花板脚注** | GT 灌入 2D=89.57（3D 角点投影 vs 标注框包络差）；所有 2D 数字必须带脚注 | §159/BN-17 |
| 13 | **文献近邻全文级核验** | 6 篇仅摘要级；CRT-Fusion/RCBEVDet++/CVFusion/Sparse4D-Radar/SGDet3D++ 全文待补；R4Det 基座贡献不可重新认领 | reset §4、todo |

---

## 5. 最强候选方向评估（只列证据与风险，不裁决）

> 排序依据 = 证据支撑强度 × 与现有失败模式的兼容性 × 剩余工程量。四条方向分别对应 IDEA.md §2（画布）、IDEA #26 方向 5 / SGCB 线（对象级）、§210 残差 predictor 的候选级变体（实例传播）、reset §5（放弃 dense predictor 叙事）。

### 5.1 候选 a：dense RSSM 状态降维画布（IDEA §2.6 具体化设计；CanvasDynamics prereg 2026-11-09 已冻结）

**设计要点**（IDEA §2.6 + prereg）：h_c/z_c = 128ch @ 108×124（stride-2；stride-4 54×62 为后续臂），相对现役 256ch@216×248（13.7M）**32×↓**；三结构性自强制——①容量（画布装不下全分辨率观测，z 外观副本通路物理砍断）②频率（写回 = `g⊙up(lowpass(z_c))`，固定高斯核 band-limited，g∈R^128 零初始化）③精度锚定当帧（几何精度由 SGCB 当帧 keypoint 采样承担，画布只给「往哪偏」）；KL 只取 DreamerV3 per-dim free nats 缩放教训，不导入 balancing 双支包（§208 −1.66 教训）；obs-blind 演化 + 当帧残差目标 + blind 硬单测。

**证据支持**：
- E02/E03/E04（7.91× 残差、85.6% 共模、Case B）= 「dense 全分辨率状态承载外观」的直接量化；IDEA §2.6 判断「与 Dreamer 本质差异在消费方——z 直接写回检测流」与 §104.38 readout 契约证据互洽。
- WM-2（§193）：16×16×32 compact latent probe **PASS**（gap 8.54/43.11、win 0.85/0.93）= 低维状态可预测的直接正证据；但其三个否定面（P3 delta 无对象运动信息、P4 action 不必要、检测断开）必须被画布设计正面绕过（画布接检测写回 + SGCB ctx，正是绕法）。
- CanvasDynamics 的 run 内自分离仪器（canvas-off eval = SGCB-v1 三卡首测数；ctx shuffle 配对）是本项目预注册制度下最强的归因设计。
- §211 SGCB v2 在跑 = 精度锚定端已有活跃载体。

**风险（全部有先例）**：
- **§50 低维压缩无补偿 −6.5/−6.9**（16×16×32 无补偿压缩两次负结果）——画布的赌注恰在第 1+3 条互补设计；IDEA §2.6 自己写明「§50 说明压缩风险真实」。
- 残差预测需要空间精度，stride-2 丢精度可能反使探针变差（IDEA §2.5 风险自记）。
- §208「形似移植翻车」教训：任何跨形态搬 KL/free-bits 必须先验证梯度活跃性与量纲。
- 结构重写量大（fusion+探针口径+SGCB 采样接线）；显存净增未知（B-b 前科：+1GB 即 OOM）。
- 主判探针必须用**画布残差 + 同分辨率 persistence**（prereg 门 3 已写死，防止全分辨率口径不公平比较）；停止条件 = ep8/ep12 两次 PRIOR_BELOW_PERSISTENCE 即判负。

### 5.2 候选 b：对象/instance 级时序状态（IDEA #26 方向 5；SGCB/ObjectBEV/ObjectQuery 已有工程验证）

**证据支持**：
- **SGCB v1 是当前全仓库最大的读出端正结果**（单卡 +2.1417 / 配对 +3.0724），且其本质就是「对象（候选）级状态接地几何读出」——9 keypoint 从对齐后 h/z 状态采样 → 逐 anchor 残差+logvar+gate；§209 probe1 的 Car +13.50 证明部署期几何修正路径真实。
- Q-only +0.6630（三 producer）证明**候选级操作 + 冻结共享表示**是绕开 S6 类别零和的唯一已验证模式（§190.3：0/26751 raw 改变）。
- WM-2 P3 的否定面（delta 无独特运动信息）同时说明：对象级状态的**监督信号**（对象间对应/位移真值）在 TJ4D 上缺失（无 track ID、无 ego pose、无 timestamp）——这解释了为什么「候选级 keypoint 读出」（SGCB，无需对应）先于「对象级传播」（需对应）成立。
- §200 candidate probe：state 有非噪声信号（P1−P0 +0.030、P1−shift +0.043、优于 GRU P2）但线性 ridge consumer 无阈值可用性（net crossings −54,540）⇒ 需要**训练过的非线性 consumer**（SGCB 正是该形态）。

**风险**：
- SGCB 自身问题未清：Car strict −3.16 保护门未解释（候选 a/b 待拆，§209.6）；Δ 头塌缩为近常数饱和形变（gate 全关 + 界饱和代偿）；v2 三件套的修复效果未出（§211 在跑）。
- ObjectBEV/ObjectQuery（§203/§204/§206）两条完整对象级实现均未验收：B1 BN 失败/B2 安全门阻断（§203.3）、ep12 无对照 + grad 尖峰 3.1e7 + 32 样本 clear/shuffle 无差异（§206.9）——「有更新但无稳定历史收益」。
- 对象级传播（StreamPETR 式 top-K state carrying）在 TJ4D 缺 ego pose/timestamp（SGCB plan §4.2 明确「不可直接用」）；跨帧一致性目前只能由 deform align + RSSM 隐式承载，显式传播的对应监督缺失（WM-2 P3 反证）。

### 5.3 候选 c：predictor 作为实例级传播（top-K state carrying）而非 dense 帧预测

**证据支持**：
- S6 模式（§1.3）+ Q-only/SGCB 的成功 = 「在候选域操作」与「冻结共享表示」两个已验证前提；把 predictor 的消费端从全图残差搬到候选域，与两者兼容。
- §200 P1 信号在 near 距离集中（+0.0879 uplift/+16,204 crossings，mid/far 反向）⇒ 候选域（近距前景）是 state 信息的富集区。
- A-4 oracle α=0.25 +0.7605 全类近均匀（含 Ped +0.88）⇒ oracle 增量不是前景局部信息（§184 P0-1），实例级「携带」比「预测」更贴合信息结构（把复制白送给对齐/携带，predictor 只补残差——idea bank §0 锚点 (b) 的候选域版本）。

**风险**：
- TJ4D 无 ego/timestamp ⇒ 显式 motion 传播只能靠学习对应；WM-2 P3 显示 delta 无对象级运动信息，P0-3 显示前景运动真实（0.5–1.2 m/帧间隔）但部署源（FRPN recall 0.53）覆盖不足——**传播的对应环节没有现成监督**。
- §184 已否定前景局部交付（任何门控损失价值）；实例级携带若等价于「前景局部交付」则先验为负；需要的是全弥散交付下的候选域**内容**更新而非空间选择性。
- bufpred 的跨帧残差 predictor 已是「残差化」终态且 AP 未兑现（§210）——候选域化是剩余的最后一步改动，但其探针门（若沿用 §107 latent 探针）可能因目标空间缩小而更难过；需要重定义探针轴（候选级残差 vs persistence），而 §200 的教训是候选域探针协议极易出协议偏离（P0 30 维 descriptor 事故 §201.6）。

### 5.4 候选 d：放弃 dense-predictor 叙事 → 主线改为「概率状态 + 模块化读出（SGCB）+ 机制探针方法学」

**证据支持（当前最强）**：
- 正资产集中在读出侧：SGCB +2.14/+3.07（§207/§209）、Q-only +0.6630（§179）、RSSM+Q − GRU+Q +0.4556 CI 全正（§197）、互补读出 +1.14（§123）。reset §5/SGCB plan §9 已给出三贡献论文形态（现象与诊断 / 方法 / 机制与泛化）。
- 负结果链完整且每次都有机制归因（§1.2 的 22 笔台账全部有探针/审计级证据）——reset §8.1 把「现象与诊断」列为第一贡献；SGCB plan §2.2/§2.3 的 D1–D12 机制证据表已汇总成型。
- 探针方法学（§3.3）+ eval power 自审（§111）+ 候选链分解（§190/§195）是同类工作中少见的严谨度资产。
- predictor 线四格覆盖齐全后关闭即「无争议」（B-b prereg §7：四格覆盖 → 资源回 Q 线）。

**风险**：
- **Car strict −3.16 保护门未解释**——SGCB plan §6 的口径是「即使三 seed 复现 +2.1 也需先解释/修复 Car 回吐再谈投稿」（§207.5）。
- 单卡口径 + 双开关同开：主表数字（三卡 co-training）尚无；LACA/SGCB-only 拆分臂未跑；三 seed 未跑。
- RSSM 必要性必答行全部未答（§4 表）：DL-0、RSSM−GRU、概率条件增益——如果 DL-0 判 deterministic ≥ +0.30，整个「概率状态」叙事降级为「历史状态读出」（SGCB plan §8 备选路线 2 已预案）。
- val 泄漏嫌疑：全部读出侧结果在同一 2040 帧 val 上产生（Q-only 明确声明 split 已用于训练期 val，§179.5）；scene-disjoint 确认集是投稿硬前提（reset §3）。
- 主指标「大幅提升」目标（≥+2.0 三 seed 配对，reset §7.4）目前无任何臂在 corrected/parity 基线上达成（SGCB +2.14 是单卡协议且含 Car 回吐）。

### 5.5 四条候选的公共前置（无论选哪条）

1. DL-0 启动（todo 论文主线第一优先；`DeterministicMotionAlignedLatentFusion` 现成）。
2. bufpred 门 3 探针补跑（零训练，epoch_8.pth 在盘）——把 predictor 线的机制判决从「悬置」变成「有据」。
3. SGCB v2 结算（§211 在跑）+ LACA/SGCB-only 拆分 + Car 回吐归因（§207.6 已列出探针具备执行条件：on/off 配对 eval ≈19.2 min/次）。
4. scene-disjoint 确认集划分 + VoD 方案（reset §8）。

---

## 6. 证据指针索引

**文档**（全部相对 `/home/lurui/workspace/R4Det/`）：
- `docs/training_runs_full.md`：§104.20（entrypoint 事故）、§104.28（jit eval）、§104.29.4（bptt 静默默认）、§104.37–39（反事实电池/Case B）、§105（claims 审计）、§107/107.8/107.9（探针）、§111（eval power）、§116/§135/§136（balanced/MCI-Pred）、§150–§157（修复包/BPTT/commit 链）、§160–§162（DP-0/MO-1）、§163–§168（N4/A 簇/C3/seed）、§171（Q integration）、§172（PPR）、§174（三 seed 基线）、§175（A11）、§176/§178（Doppler）、§179（Q-only GO）、§180（predictive PPR）、§181–§186（detached/additive/candidate-local quality）、§182/§187（A-4/posterior-delta）、§188–§193（WM-0/1/2/lagged）、§190/§195（阶段 0/1 审计）、§194/§201（GRU 三 seed/论文重审）、§196–§200（Ped rerank/quality/candidate probe）、§197（GRU+Q）、§202–§206（box-query/ObjectQuery/ObjectBEV/pre-RSSM）、§207（LACA+SGCB）、§208（BalanceV1 归因+§208.8 死梯度）、§209（SGCB 探针+inline 判负）、§210（bufpred）、§211（SGCB v2）、§212（B-b OOM）。
- `docs/todo.md`：论文主线 DL-0 条目、训练启动硬性两条、GPU 接力条目（officialized bundle 配方）、WM-3/4/5 挂起条目。
- `IDEA.md`：§1 两阶段训练、§2 降维画布具体化设计、§3 N 扫描、§4.1–4.3 历史想法分组、§5 Ped loose 主攻。
- `docs/rssm_paper_research_reset_20261104.md`：§2 失败链条、§3 方法论四条补丁、§4 六篇近邻、§5 主问题、§6 DL-0 草案、§7 对象几何 belief 证据契约、§8 论文证据结构、§9 执行顺序。
- `docs/sgcb_readout_topconf_plan_20261105.md`：§2 证据全景（D1–D12）、§3 剩余审判、§4 文献、§5 SGCB 设计（P1–P8）、§6 验证阶梯、§8 备选路线。
- `docs/prediction_line_idea_bank_20261025.md`：§0 persistence 锚点、§1 探针效度（E-1~E-4）、§15 WM 注册表（WM-0~5 + 15.4 禁止事项）。
- `docs/bottleneck_audit_and_month_plan_20261025.md`：§1 证据底账 E01–E30、§3–§4 BN-01~BN-17、§8 禁止事项、§12 EXP-01~72。
- `docs/rssm_bottlenecks_and_related_work_20261104.md`：§2 P0 协议偏离披露、§8 H1/H2 假说。
- prereg（现行 predictor 线，全文精读）：`inline_pred_laca_prereg_20261107.md`（§8.2 泄漏预警）、`laca_sgcb_bufpred_prereg_20261108.md`（§1 三失败表、§9 终止补记）、`fusion_only_bptt1_prereg_20261109.md`（§1 四连败格覆盖、§6 显存阶梯、§7 停止条件）、`canvas_dynamics_prereg_20261109.md`（**全文冻结，未启动**）。其余 60 份 prereg 均逐份标题扫描确认与训练记录对应。

**代码**（快照 `/data/lurui/source/r4det_laca_sgcb_20261105/`）：
- `mmdet3d/models/fusion_layers/rssm_fusion.py`（2783 行）：`ConvGRUCell`(L13)、`BEVRSSMTemporalFusion`(L65，kl_loss L327 逐元素 free-bits L353-355、残差读出 L493-494)、`MotionAlignedRSSMFusion`(L516，deform align L659-677、零初始化恒等 L627-652、publish hook L723-724)、`BufferedPredictiveRSSMFusion`(L775，keep_pred_grad L916-923、残差目标 L1045-1048、checkpoint L1071-1078)、`DeterministicMotionAlignedLatentFusion`(L1119，DL-0 载体)、`FixedNoisePosteriorLatentFusion`(L1244)、`PosteriorOnlyLearnableStdLatentFusion`(L1260)、`LowDimFutureConsistentLatentFusion`(L1402，低维家族)、`MotionAlignedInnovationRSSMFusion`(L2263，MAI)、`BalancedPredictiveRSSMFusion`(L2449，三件套)。
- `me_rssm/sgcb/sgcb_head.py`（541 行）：`SGCBRefiner`（8 常数 keypoint 模式 L152-198、no-grad 采样+chunk checkpoint L218-265、decode→add(gate·Δ)→encode L296-351、零初始化恒等 L136-143）、`SGCBAnchor3DHead`（ctx 发布 L413-421、NLL/gate loss L501-541）。
- `mmdet3d/models/detectors/R4Det.py`（3011 行）：`rssm_keep_pred_grad` 条件传参 L1144/1340-1356、burn-in 循环 keep_pred_grad 判定 L2003-2023、SGCB ctx 发布 L1433-1439、`rssm_bptt_steps` 语义 L1998-2002。

**关键 json 证据**（`docs/evidence/`）：`n3_three_seed_baseline_20261029.json`、`qonly_ep24_three_producer_20261031.json`、`rssm_paper_evidence_audit_20261104.json`、`phase1_gru_three_seed_final_20261103.json`、`candidate_geometry_probe_ep24_seed0_20261103.json`、`wm1_strict_prior_ep12_20261102.json`、`posterior_delta_readout_ep8_fail_20261101.json`、`doppler_action_resume24e_ep18_fail_20261030.json`、`a4_oracle_future_ep18_seed0_20261031.json` 等（各节内已标注）。

---

## 附：与本报告相关的三条时效性事实（2026-11-09 当日）

1. `docs/canvas_dynamics_prereg_20261109.md`（15:19 落盘）是 `training_runs_full.md` §212 之后新增的 predictor 线预注册，主文档尚无对应节——引用时以 prereg 原文为准。
2. bufpred 终止（2026-11-09 13:58 UTC）与 B-b 两次 OOM（14:05/14:19）均发生在主文档 §210/§212 记录之后至当日；GPU5/6/7 已释放（7 MiB），GPU4 由 SGCB v2（§211）占用。
3. 报告写作期间未运行任何 GPU/CPU 计算任务、未修改任何现有文件；本报告是本次任务唯一写入物。

（报告完）
