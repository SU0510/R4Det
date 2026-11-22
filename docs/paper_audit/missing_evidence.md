# 论文证据缺口与叙事风险综合审计（missing_evidence）

> 生成：2026-11-18，分支 `codex/q-quality-screen`，综合侧审计。
> 输入地基：`docs/paper_audit/research_factbook.md`（代码侧，§6 不一致 17 条）、
> `docs/paper_audit/method_code_mapping.md`（表 1 共 28 条映射）、
> `docs/paper_audit/experiment_factbook.md`（实验侧，§7 矛盾 17 条）。
> 本文件为综合审计的**唯一写入**；其余全部只读。复核方式：grep 训练记录裁决原文、
> grep 代码锚点（`use_igdr` 在 R4Det.py 计数=0、`mmdet3d/kl_hook.py` 缺失、
> `rssm_fusion.py:79-82` docstring、`R4Det.py:1389-1390` deterministic 接线、
> `tests/test_rssm_paper_evidence.py:13-19`、`eval.py` Overall 聚合段）。
> 所有数字与上游档案核对一致；发现的一处**口径措辞差异**见 §0 末尾注记。

> **范围修正（2026-11-19 运行时复核）**：C-9 / M4 / §4-7 / R8 / 补救② 中关于 `kl_hook` 缺失与 `use_igdr` 无效键的表述，经实测**只适用于 workspace 当前分支，不影响任何实际实验**：全部在跑训练（§223/224/225 四臂）cwd 均为快照树 `/data/lurui/source/r4det_laca_sgcb_20261105`，该树 `kl_hook.py` 存在、`use_igdr` 为真实参数且 mask_v2 基线与 4 臂 config 均设 `use_igdr=False` ⇒ IGDR 模块不构建（R4Det.py:651/:655），**2×2 矩阵与 §208 基线对照同口径、无 IGDR 污染**。C-9 的"launch 注释与代码不符"改判为：对实验树为真（IGDR 确实 disabled），仅 workspace 副本漂移；原"需运行时探针"降级为已按源码级关闭。M4/R8/补救② 的复现性合并诉求不变（workspace 仍跑不了主线 config）。详见 research_factbook §6 顶部范围修正。
>
> **M4/R8 定版进展（同日）**：实验代码已定版为 tag `paper-mainline/laca-sgcb-20261119`（4d4bb66，parent 7e2aeec）与 `paper-mainline/writeback-eid-20261119`（ac59a2d，parent e271dbe），`diagnostics_20261108` 以 sha256 锚定——细节与剩余冒烟步骤见 `docs/paper_audit/repro_anchors.md`。M4/R8 状态：代码锚点已关闭，待 1-iter 冒烟后正式销项。
---

## 总体评估（5 句）

1. 当前证据链**不足以支撑"RSSM 提升检测精度"的主创新点主张**：matched 栈内 RSSM−GRU 三 seed = −0.1298（UNRESOLVED，§194），而 44.26 vs 37.86 的主指标提升来自 official 化配置栈（2D mask 监督/SRP/GDC/anchor 配方），两条主线的 RSSM 超参逐位相同（research_factbook §3）。
2. 证据最厚的机制是 **Q-only 部署期质量重排**（两 seed +0.4535 + 三 producer +0.6630 GO，[json]）与 **KL 组件必要性**（KL0 三 seed −1.05，[doc-only]），但前者被 §171 完整联训 NOT RETAINED 限制为"部署级"，后者溯源等级为 doc-only。
3. LACA/SGCB 线的 +2.14 是**单卡、双开关、Car strict 保护门红灯**的筛查级信号，三卡已塌陷（§221），归因分解正押在在跑的 2×2 因子矩阵（§224/§225）上，收口前不可写入论文。
4. 复现性存在硬缺口：mask_v2 主线 config 与 `mmdet3d/kl_hook.py` 不在当前分支（只在 `codex/official-parity-20261105`），EID/writeback_concat/SGCB 依赖外部快照树——论文 release 前必须合并，否则第三方无法复现主线数字。
5. 预测线（RSSM 的"P"侧）**全线判负且 prior 低于 persistence**（§107/§172），这本身是可写的机制发现；论文若把 RSSM 定位为 filtering/状态聚合而非 next-frame prediction，负结果可转化为 Analysis 章节素材而非弱点。

---

## §1 论文候选创新点逐项对应表

> 名称均为**归纳措辞（非论文原文）**。"证据强度"：强 = 日志/JSON 溯源且多 seed 或配对；中 = 有 AP 级证据但单 seed/单 run 或 doc-only；弱 = 仅探针/机制级；负 = 已判负；无 = 完全无实验。
> "论文可用性"：主创新点 / 次要贡献 / 分析材料 / 不建议主张。

| # | 创新点（归纳） | 实现位置（文件:行） | 引用 config | 实验证据（区间均值 + 全轮峰值，两口径） | 证据强度 | 论文可用性 |
|---|---|---|---|---|---|---|
| I1 | Motion-Aligned RSSM（deformable 对齐 + ConvGRU + 先验/后验随机状态的 BEV 时序模块） | `rssm_fusion.py:516-917`（forward :843-917，对齐恒等 init :699-727） | 两条主线（mask_v2 dump:261-277 / m24e dump:211-227，逐参相同）+ configs/r4det 27 处 | mask_v2 44.2573 / 45.0920@ep13（§208 [log]）；matched 37.8594±0.8128 / 42.1409@ep9(s0)（§174 [log+json]）；**vs GRU −0.1298 UNRESOLVED**（§194 [log]）；vs KL0 −1.05（§25 [doc-only]） | 强（作为机制组件）；负（作为"超越 GRU"增益主张） | 可作主创新点的**机制设计+诊断**部分；不可作精度提升主张——缺 official 栈内 RSSM 单变量 A/B |
| I2 | RSSM 状态复位/有效性语义（reset_state / reset_for_samples / is_prev_frame_valid） | `rssm_fusion.py:294-312`；`R4Det.py:2018-2019,2038-2039,1786-1796`；`TJ4D_dataset.py:322-385` | 全部 RSSM config | 无独立 AP 消融；仅探针级（§226 实测 val 中 2% 样本含无效前帧） | 弱 | 只能作设计描述/分析材料 |
| I3 | BPTT0 有界 burn-in 梯度截断 | `R4Det.py:2021-2067`；`rssm_fusion.py:907-912`（detach 写回） | 两条主线均为 0；bptt1 变体多个 | BPTT1 对照 §151：38.5453→38.2262（**−0.3191**）/ 42.1409@ep9→39.4481@ep6 [doc-only]；GP-MSF armA（BPTT1）+1.9518 落噪声带（§108/§111） | 中 | 可作消融行/次要贡献（注明 doc-only、单 seed） |
| I4 | 训练期 reparameterization 采样 / 推理取均值 | `rssm_fusion.py:320-325,884`；`R4Det.py:1389-1390`（`deterministic = not self.training`） | 两条主线 | 行为本身 [verified-code]（本次已复核）；确定性消融判负：§21 37.0806（−1.31）、§23 36.3474、§24 37.0408 [doc-only 单 seed] | 行为=强（代码级）；收益主张=弱 | 行为描述可写（**须先纠正 docstring :79-82**）；"采样带来收益"不建议主张 |
| I5 | 逐元素 free-bits KL + KL ramp 调度 | `rssm_fusion.py:353-357,363`；`kl_scale_scheduler.py:13-61` | 两条主线 free_nats=1.0、ramp ep0→8/10 | KL0 三 seed 37.9448 vs 38.9962（**Δ −1.05**，KL 必要性方向一致）（§22/§25 [doc-only]）；ramp 无独立消融；"99.8% 钳死"有 stat_clamped_ratio 对应 | 中 | 可作消融行；ramp 只能作设计描述 |
| I6 | recon 自重建辅助损失 | `rssm_fusion.py:900,207-224`；`R4Det.py:1454-1455,2169` | 两条主线权重 1 | **无单变量消融**（全库无 recon-off 对照 run 记录） | 无 | 不建议主张收益；只能作设计描述 |
| I7 | BalanceV1：KL balancing + per-cell free-bits + next-frame predictor | `rssm_fusion.py:2251-2585`（kl_loss :2343-2424；pred :2520-2548） | balanced_pred* 系 | 上主线 **−1.6581**（42.5992 vs 44.2573）/ 43.1052@ep9（§208 [log]）；v1 12e 42.9290@ep8（§116 [log]）；pred 支路 BPTT0 死梯度（§208.8 + rssm_fusion.py:2523-2545 [verified-code]） | 强负 | 负结果/机制分析材料 |
| I8 | Innovation posterior（MAI）/ MCI | `rssm_fusion.py:2065-2247`（μ_q=μ_p+… :2204-2211）；`mci_rssm.py:104` | mai/mci 臂 | MAI 三 seed 39.8529±0.3850 vs 40.4400±1.3475（**Δ −0.5872±1.4105**，机制可复现、AP 不可复现）（§62-67 [doc-only]）；MCI 39.3786 / 42.9447@ep7（§68/§106）；MCI-Pred 40.4694 但机制门未执行（§136） | 负 | 不建议主张 |
| I9 | 低维 latent 世界模型（LowDim / WM-2） | `rssm_fusion.py:1204-2061`（latent 16×16×32）；`compact_action_rssm.py:148` | lowdim_z* 6 变体、wm2 | 路线 C ep12 机制首过 2% 但 AP 止损、候选 A/A2-R/C1/F1 门控全败（§50-61）；WM-2 35.8646@ep7、latent M2-1 PASS 但 AP 未保留（§193） | 负（AP 级）/ 中（机制诊断级） | 分析材料 |
| I10 | 预测线家族（PPR / bal-PPR / posterior-δ / DP / MO / inline / bufpred） | `prior_readout_rssm.py:47`；`balanced_prior_readout_rssm.py:32`；`posterior_delta_readout_rssm.py:44`；`drop_pred_rssm.py:66`；`missing_obs_rssm.py:67` | 各 1-2 config | **全线判负/UNRESOLVED**：DP-0 38.3844@ep12 FAIL（§160 [log]）；MO-1 38.0753 UNRESOLVED（§162 [log]）；PPR 38.4738 NOT RETAINED（§172）；bal-PPR 38.2343（§180）；post-δ 33.8302（§183）；inline 43.1579 判负（§209-inline）；bufpred 44.3218@ep9 用户终止（§210 [log]）；klonly 42.6472 未过交接线（§218）；机制侧 §107/§172 **PRIOR_BELOW_PERSISTENCE** | 强负 | 负结果分析章节素材（可写成机制发现） |
| I11 | Doppler action 注入 / Doppler 动静 mask | `rssm_fusion.py:630-643,803-841`；`radar_motion_chain.py:66,127` | doppler 臂 config | 6e gate +1.2784 过门（§176）→ 24e continuation **NOT RETAINED** −1.3923/−2.0756 / 40.7693@ep9（§177/§178）；Run13 36.21@ep8 判负（§13） | 负 | 不建议主张 |
| I12 | WM-0/1（prior-use / 严格因果 prior） | `strict_prior_readout_rssm.py:34-48`（物理删除对齐模块）+ tests/test_strict_prior_readout_rssm.py:35-50 | strict_prior_readout_20261101.py | WM-0 PRIOR_USE_PARTIAL（k=1 保持 82.61%，BEV/2D 门击穿，§188）；WM-1 M1_DEPENDENCE_ONLY 37.2917@ep9（§191） | 机制级中、AP 级负 | 分析材料 |
| I13 | GP-MSF 几何配对多尺度融合 | `geometry_multiscale_fusion.py:121,941`；接线 `R4Det.py:1324-1341` | gpmsf* 臂 | BPTT0 40.6101 / 41.8270@ep15（§103-104 [log]）；armA 41.2327 / 42.1124@ep16（同 seed +1.9518，**落 seed 噪声带** §111） | 弱 | 只能作分析材料（不单独立法） |
| I14 | LACA（官方 BackwardProjection/DFA3D 重启，pre-RSSM 观测侧） | `backward_projection.py`；开关 `use_backward_projection`（`R4Det.py:590-591`） | official_parity+laca 系（快照/在跑） | 双开关单卡 46.3990 / 47.5247@ep9（§207 [log]，**与 SGCB 同开不可归因**）；LACA-only §224 **RUNNING**（ep11 峰值 43.4248@ep7 [log]）；2×2 矩阵未收口（§225） | 无独立证据（在跑） | **等 §224/§225 收口后**再判；当前不可主张 |
| I15 | SGCB 逐 anchor 几何残差读出头（SGCBAnchor3DHead，post-RSSM、RSSM 外部） | 快照树 `sgcb_head.py`（§207.1；**本分支 R4Det.py 无接线**，与 EID 同属外部快照依赖） | laca_sgcb 系 | 单卡双开关 +2.1417 但 **Car strict −3.16 保护门红灯**（§207 [log]，数字已复核）；同 ckpt 配对 **+3.0724**（§209-探针，探针级单点）；三卡 **43.5399（−0.7174）主张塌陷**（§221 [log]）；v2 判负（§211）、warm-start FAIL +0.08（§212-ws [log]）、dfpt **−2.6900 终审关线**（§217 [log]） | 单卡 AP 级带红灯 + 探针级；三卡负 | 不可作主线贡献；"SGCB=部署期补偿器"解释只能作分析材料（探针级，见 §2-B） |
| I16 | writeback concat 读出（P1，add→concat+1×1） | 快照树 `rssm_fusion.py:1066-1105`（MotionAlignedWritebackConcatRSSMFusion） | writeback_concat.py（快照树） | 三卡 18e **44.7836（+0.5263）** / 46.3681@ep13（§222.4 [log]，已复核）；单 run 单 seed；预注册强正线判读存在记录内张力（§222.4 自注"+0.53>0.30 按预注册字面达强正"） | 中（数字 A 级溯源，主张 B 级——缺第二 seed/复现） | 可作次要贡献候选——复现后再定位（见 §0 注记） |
| I17 | Q-only 质量重排（部署期 conv_iou 读出，冻结其余） | `anchor3d_head.py:457,724-729`；`iou3d_quality.py:42,59`；分数融合 get_bboxes_single:1494-1502 | matched 链 use_iou_branch | 两 seed **+0.4535**（§154/§155）；4e +0.4275（§156）；三 producer ep24 **+0.6630 GO**（§179 [json] 已核对）；**完整联训 NOT RETAINED**（§171.7）；GRU 栈 GATE_FAIL（§197）；81 项 35 正/46 负须如实报告 | 强（部署级）/ 负（联训级） | 可作次要贡献（明确限定"部署期质量重排"，不做训练级主张） |
| I18 | CBM（候选级概率 belief 记忆，256 槽 predict→correct） | 快照树 `me_rssm/cbm/` + `sgcb_head.py` 集成（§213） | cbm 系 | 死锁臂 ep6 判停（emb/ctx 投影精确全零，§213.0-.2）；cbmfix **43.8107 / 44.4181@ep15**（§213.4 [log]）prereg FAIL；**probe7 统一口径改判 CBM 效应 −0.21**（§223，同权重同口径 ep16 单点） | 负 | 不建议主张；可作初始化方差工程教训 |
| I19 | EID（Echo-Identity Disentanglement：Doppler 静/动/空证据场 + identity 辅助头 + 有界残差读出） | `me_rssm/eid/__init__.py:56,266,296`；`manager.py:40`；**依赖外部快照树** `/data/lurui/source/r4det_e271dbe_writeback_20261113` | writeback_eid.py（未跟踪） | **仅 CPU 契约**：test_eid_invariants.py 10 条不变量 + wiring 17/17 PASS（§226.9）；**零 GPU 实验**；前置 DEAR 探针 T2 已证伪原假设（union 恢复率仅 15.2%，§226.0），T3/T4 正向（静态持久率 79.2%） | 无（AP 级） | 不建议主张；需先合并快照再单卡筛查 |
| I20 | GRU 时序基线对照（TemporalDeformableFusionBaseline） | `temporal_r4det_fusion.py:10,123,170` | temporal_baseline 系 7 处 | 三 seed 36.6954/38.2682/39.0040（均值 **37.9892**）；峰值 39.0101@ep9 / 40.9025@ep8 / 41.5683@ep7（§194 [log]）；阶段一 Run1 34.50@ep12（§0 [dir deleted]） | 强（对照基础设施） | 论文核心消融表对照行；**注意它≠"去随机 RSSM"**（research_factbook §6-14：无随机状态无 KL，另有 deformable 对齐差异） |
| I21 | official_parity 配方栈（2D mask 监督 + SRP painting + GDC + anchor/head 配方 + freeze_images） | SRP：`R4Det.py:812-822,1283-1316`；GDC：GeometryDepth_Net use_radar_depth；2D：dump:102-151,530-544 | mask_v2 dump | mask_v2 44.2573 / 45.0920@ep13 vs matched 37.8594±0.8128——**跨栈 +6.40**，但**无栈内单变量分解**（SRP/GDC/2D mask/anchor 各自无消融） | 中（整体 A/B 对比成立）；各单组件无证据 | 可作"系统配方/工程贡献"或附录；**不可与 RSSM 混合归因**（research_factbook §3 结论性事实） |
| I22 | IoU 质量分支（matched 头 legacy 组件） | `anchor3d_head.py:122,126-134,457`；`iou3d_quality.py:42,59` | matched 链 use_iou_branch=True | 与 I17 相关（Q-only 即其部署期重排读数）；分支本身无独立 on/off 消融 | 弱 | 设计描述 |
| I23 | Object-Query / Object-BEV RSSM | `me_rssm/object_query/*`、`me_rssm/object_bev/*` | me_rssm/configs | §203-204：B1 BN 失败、B2 安全门阻断，未全面完成；ObjectBEV 18e ep12-stop 无严格对照（§206） | 负/无 | 不建议主张 |
| I24 | Box-Query 筛查协议 | `box_query_r4det.py:19-103`；`me_rssm/box_query/*` | box_query_v1 等 | 双 seed 复核 +1.14120（§123）→ 最终判负（§118 GT 一致性误报、§121 离线审计、§122 短筛） | 负 | 不建议主张（可作筛查方法论） |
| I25 | checkpoint averaging / SWA | 工具级 | — | §45 平均权重 40.5152（Overall +0.09、**BEV +0.4052** 唯一稳升）；§161 SWA −0.42/−0.97 | 负（Overall 维） | 不建议主张 |
| I26 | 数据流修复包 + 评测协议工程（numba-eval 29.1×、GT 往返自检、两口径定稿） | `eval.py:127,751,935-963`（Overall 聚合，已复核）；§150 修复包清单 | §150 修复后 matched 链 | 修复包同 ckpt 回放 **+2.5345**（36.0108→38.5453）/ 42.1409@ep9（§150 [doc-only]）；GT 往返 3D/BEV 无损（§159）；Overall 聚合公式 [verified-code] | 中 | 工程附录/可复现性章节素材 |

**结论**：28 条映射 + 实验侧增补收敛后，具备"主创新点"资格的只有 **I1 的机制设计+诊断叙事**（且必须与 I21 配方栈解耦表述）；I17（Q-only 部署级）与 I16（writeback concat）是当前仅有的两个"正向、有日志/JSON 溯源"的机制增益，量级 +0.45~+0.66 / +0.53，均为部署级或单 run，只能作次要贡献。其余正向候选（I14/I15）或在跑、或带保护门红灯。

---

## §2 证据三级分类

> 分档标准（显式）：
> **A 已被实验验证** = 数字有日志/JSON 溯源（[log]/[json] 或本次复核）、对照成立、多 seed 或同 ckpt 配对。
> **B 合理推测** = 有探针/单点/单卡/doc-only 证据，但缺复现、缺多 seed、或对照不完整——写明缺哪一环。
> **C 目前无证据支持** = 与已有证据冲突、完全无实验、或仅 docstring/注释/过时快照声称。

### §2.1 A 档（已验证，可直接写进论文，注意口径标注）

| 主张 | 支撑证据 | 出处 |
|---|---|---|
| A-1 matched 24e 三 seed 基线 = 37.8594±0.8128（冻结论文基准） | 三目录逐 epoch 复算全符；证据 JSON 锚定 config SHA | §174，experiment_factbook §5-K1/K2 |
| A-2 在 matched 栈、三 seed 口径下，**RSSM 未优于 GRU**（−0.1298，t95 [−4.97,4.71] 跨 0，配对 +1.85/−0.20/−2.04） | 三 GRU 目录复算全符；区间已钉进 tests/test_rssm_paper_evidence.py:13-19 | §194 [log]（中性事实本身是 A） |
| A-3 official_parity mask_v2 主线 44.2573 / 45.0920@ep13 | 日志复算一致 | §208 [log] K3 |
| A-4 Q-only 部署期重排稳定为正：两 seed +0.4535、三 producer ep24 均值 +0.6630（GO），1,125 非 Q tensor 不变 | JSON 证据已核对（唯一跨 producer 稳定为正的机制） | §154/§155/§179 [json] K6 |
| A-5 完整 Q 联训 NOT RETAINED（联训损伤共享表示） | §171.7 裁决原文已复核 | §171 |
| A-6 BPTT1 判负 + N4（seq_len=4）判负 | BPTT1 §151 [doc-only] 与 N4 §163 [log B2]——**N4 部分达标 A**（两窗口日志复算一致）；BPTT1 因 doc-only 降 B（见 B 档） | §163 [log] |
| A-7 DP-0 三点机制门 FAIL、MO-1 UNRESOLVED（预测线两臂负/悬置） | 日志复算一致（B3/B4） | §160/§162 [log] |
| A-8 SGCB 三卡不复现：43.5399 < 44.2573（−0.7174），"+2.14 三卡主张塌陷" | §221 表格与结论原文已复核（L36184/36193） | §221 [log] |
| A-9 LACA+SGCB v1 单卡 46.3990 / 47.5247@ep9（**数字**），且 Car strict −3.16 触发保护门红灯（**事实**） | 日志复算一致 K4 | §207 [log] |
| A-10 writeback concat 三卡 44.7836（+0.5263）/ 46.3681@ep13 | 日志复算一致 B8 | §222.4 [log] |
| A-11 cbmfix 43.8107 / 44.4181@ep15，prereg 门 FAIL 判停 | 日志复算一致 K7 | §213.4 [log] |
| A-12 评测协议事实：Overall=(Car_strict+Truck_strict+Ped_loose+Cyc_loose)/4、AP40、strict=0.5/loose=0.25、GT 往返 3D/BEV 无损 | eval.py L935-963 本次复核 + §159 | experiment_factbook §0/§1 |
| A-13 训练采样/推理取均值的行为差异（与 docstring 矛盾的代码事实） | R4Det.py:1389-1390 vs rssm_fusion.py:79-82，两处均本次复核 | research_factbook §4-g/§6-3 |

### §2.2 B 档（合理推测：写明所缺环节）

| 主张 | 已有证据 | **缺失的证据环节** | 出处 |
|---|---|---|---|
| B-1 "SGCB 是部署期补偿器"（on 46.7876 / off 43.7152 = +3.0724，Car +13.50） | 同 ckpt ep16 配对 eval，单点 | 缺第二 checkpoint/第二 run 的配对重复；诊断 json 在快照 `diagnostics_20261108/` 不在 repo；且该解释与 §221 三卡塌陷并存，"补偿"对象（单卡协议效应）本身未定性（等 §223 复现） | §209-探针 |
| B-2 KL 组件必要性（KL0 三 seed −1.05） | 三 seed 方向一致判负 | 溯源仅 [doc-only]，未做日志复算；窗口均值记录缺失（阶段三旧口径） | §22/§25 |
| B-3 BPTT0 vs BPTT1（−0.3191）与修复包必要性（+2.5345） | 同 seed 配对、机制自洽（§157 commit 二分） | [doc-only] 未回放日志；单 seed | §150/§151 |
| B-4 writeback concat 是稳健增益（+0.5263） | 三卡 18e 单 run，日志已核 | 缺第二 seed/复现 run；预注册强正线判读口径有记录内张力（§222.4 自注）；无逐类拆解归因 | §222.4 |
| B-5 GP-MSF 有效（armA +1.9518 同 seed） | 两 run [log] | 效应落 seed 噪声带（§111 实测单 seed 窗口噪声 ±2.2），缺三 seed 定案 | §104/§108/§111 |
| B-6 "随机 latent 有益"（确定性消融 −1.31 / −1.65 / −2.95 一致负向） | §21/§23/§24 三臂方向一致 | 全部 [doc-only] 单 seed；且这些臂在 no2d_igdr 栈，与现役 official 栈不同栈 | §21-§24 |
| B-7 official_parity 配方栈整体有效（44.26 vs 37.86） | 跨栈 A/B 对比（两端数字均 A 级） | 中间变量未分解：2D mask/SRP/GDC/anchor/协议各自无单变量消融；跨栈还混入 epochs/lr/协议差异（research_factbook §3 差异表 17 维） | §174 vs §208 |
| B-8 CBM 不成立（统一口径 −0.21） | probe7 同权重同口径 ep16 配对（两口径首次一致） | 单 ckpt 单点；ep12/14/16 已清理不可补测，窗口级结论不可恢复 | §223 |
| B-9 deterministic/inference 取均值本身有 AP 影响 | §21-§24 方向 | 同 B-6 | 同上 |
| B-10 LACA 有正贡献（2×2 分解中） | §207 双开关 +2.14；§224 LACA-only 在跑（ep11 峰值 43.4248@ep7，暂无优势迹象） | §224/§225 未收口；无窗口均值 | §224/§225 |
| B-11 评估双口径系统差（trainer val vs standalone −0.11~−0.43） | probe7 四臂窄带一致 | 机制根因未探针（probe8 待做，留 wrapper 伪影归因） | §223/§7-#13 |
| B-12 stage-2 起三 seed 复现纪律（Run10 39.00） | B1b [log] 复算一致 | 与 B6 协议差异 4 项，只作历史参考不作主张 | §19 |

### §2.3 C 档（目前无证据支持；与已有证据冲突或仅声称）

| 主张 | 判 C 的理由（缺的环节） | 出处 |
|---|---|---|
| C-1 **RSSM 提升检测精度**（相对无 RSSM/GRU） | 唯一同栈多 seed 对照为 −0.1298 UNRESOLVED；44.26−37.86 是配置栈差异、RSSM 超参逐位相同；缺 official 栈内 RSSM-off/GRU 替换消融 | §194 + research_factbook §3/§7 |
| C-2 RSSM 优于 GRU | 同 C-1；且 UNRESOLVED 判决明令"不得写等效/一方更优" | §194 |
| C-3 mask_v2 线收益归因 RSSM | 同 C-1；缺官方栈 RSSM 单变量 A/B | 同上 |
| C-4 LACA+SGCB 收益可复现 | 三卡 −0.7174 直接反证（A-8）；§223 复现未收口前连"单卡协议效应"都未定性 | §221/§223 |
| C-5 SGCB 部署期贡献可外推到三卡/其他协议 | 探针级单点（B-1）+ 三卡反证 | §209-探针/§221 |
| C-6 **EID 机制收益** | 零 GPU 实验；前置 DEAR 探针 T2 已证伪其数据假设（union 15.2%）；config 依赖外部快照，本分支不可跑 | §226/§226.9 + research_factbook §6-2 |
| C-7 **预测线任何收益**（DP/MO/PPR/bal-PPR/post-δ/inline/bufpred/klonly/WM-2/AP 级） | 全线判负/UNRESOLVED；且机制侧 PRIOR_BELOW_PERSISTENCE（prior 不含超持久基线的信息） | §160/162/169/172/180/183/187/209-inline/210/218/§107 |
| C-8 CBM 收益 | 死锁 + prereg FAIL + probe7 改判 −0.21 | §213/§223 |
| C-9 **"IGDR disabled"**（launch 快照注释声称） | `use_igdr=False` 是无效键（R4Det.py 无该参数，本次 grep 计数=0）；IGDR 链路在 mask_v2 静态活跃（R4Det.py:655-658 构建、2275-2291 前向）；实际注入频率未探针 | research_factbook §6-5 |
| C-10 "训练与验证都用 posterior mean"（docstring rssm_fusion.py:79-82 声称） | 与检测器接线直接矛盾（deterministic=not self.training → 训练采样） | §6-3 |
| C-11 recon 辅助损失有收益 | 无任何单变量消融 | §1-I6 |
| C-12 me_rssm 10 个零引用机制（ME-RSSM/SemanticReadout/ValidityGated/ReliabilityGated/DC-RSSM-1/2/MCI/GP-MSF/Stash/Motion 链）在主线协议下的收益 | configs/r4det 零引用；实验只存在于 me_rssm/configs 且均为判负臂 | research_factbook §6-13 |
| C-13 Object-Query/Object-BEV/Box-Query 收益 | 工程未完成/判负 | §203-204/§118-123 |
| C-14 hidden_dim=128 是 GRU 状态宽 | GRU 状态宽是 out_channels=256；128 只是 encoder/decoder 隐宽 | research_factbook §6-8 |
| C-15 KL ramp 调度本身有独立收益 | 无 ramp 消融（只有 KL0 消融） | §1-I5 |

---

## §3 缺失材料清单（论文写作视角）

| # | 缺什么 | 为什么缺 | 对论文的阻塞 | 补救成本 |
|---|---|---|---|---|
| M1 | Run1–5 逐 epoch 数字（GRU baseline_temporal 34.50@ep12 等） | work_dirs 已删，全盘 find 无果（§5-K9） | 阶段一"RSSM 起步"历史叙事、GRU 历史对照行；时间线图 | **不可补救**（只能重训或不引用；唯一 [dir deleted] 项） |
| M2 | §212-ws 正文（warm-start 6e 逐轮配对过程） | 并行会话写入丢失，仅总览/TOC/§17 表引用（experiment_factbook §7-#2，本次已核实 §212 只有 B-b 臂正文） | 几何读出线判决的过程性证据；附录门控表 | **只读可补救**：从 `work_dirs/sgcbv2ws_sgcbonly_6e_gpu4_20261110`（6 val，peak 46.8719@ep3）复算回写 |
| M3 | VoD/KITTI 正式实验 | 训练记录 §0–§226 无任何 VoD/KITTI 正式训练/评估（experiment_factbook §1）；train_vod/test_vod 只是脚本沿用名 | 多数据集泛化主张、与 SOTA 对比表 | **多卡多 seed 级**（数据管线+配方迁移+三 seed）；论文不做跨数据集主张则不阻塞 |
| M4 | mask_v2 当前分支可运行性 | `mmdet3d/kl_hook.py` 只在分支 `codex/official-parity-20261105`（commit b7037d6），本分支缺失（本次复核 ls 失败）；主线 config 本分支亦无 | **复现性/代码 release 硬阻塞**：第三方无法用当前分支重启主线 | 只读+工程（合并 hook 与 config，1 iter 冒烟即可验证） |
| M5 | me_rssm 10 个零引用机制的 configs/r4det AP 证据 | 这些臂只存在于 me_rssm/configs 且判负（research_factbook §6-13） | 若论文 ablation 清单以 configs/r4det 为准，这些模块缺席 | 不可补救/不主张（C-12） |
| M6 | EID 的 GPU 实验 | §226.9 仅 CPU 契约；且本分支 R4Det.py 无 eid 接线（复核 grep=0），依赖快照树 | EID 作为创新点的任何主张 | 单卡 12e 筛查起步（需先合并快照；前置 DEAR T2 证伪提示需先改设计） |
| M7 | 保护门红灯类别（Car strict −3.16，§207）的归因/处理 | 双开关臂未做类别归因消融；三卡塌陷把问题复杂化 | LACA+SGCB 任何正向主张、类别平衡表 | 等 2×2 矩阵（在跑）或降级主张；彻底解决需类别专项实验 |
| M8 | 当前 4 个在跑实验（§223 复现 / §224 LACA-only / §225 两格）收口数据 | 训练中（GPU4 ep12、GPU5 ep14、GPU6 ep11、GPU7 ep2，2026-11-18 现状） | 2×2 因子分解表、SGCB 复现判决、协议敏感性结论 | **等待**（ETA ~17h~3.4 天不等；SGCB 臂落后 base 9 epoch） |
| M9 | official 栈 RSSM-off / GRU 替换 A/B（核心因果链） | 从未在 official_parity 栈跑过非 RSSM 时序对照 | §1-I1 的精度主张、§2-C1/C2/C3 的唯一补救路径 | 单卡 18e 起步 ×1-2 臂；若正信号需三 seed |
| M10 | Q 隔离训练方案（只训 Q / stop-grad） | §171.7 明令"只允许另行预注册隔离方案"，未执行 | Q 从"部署级"升"训练级"主张 | 单卡预注册实验 |
| M11 | probe5/6 wrapper −2.1 伪影根因（probe8） | 留待 probe8（§223 probe7 下一步①） | 评估方法学附录的完整性 | 单 GPU 时探针（plain 路径 + 显式 set_cbm_active 对照） |
| M12 | 3card/cbmfix ep12/14/16 checkpoint | 磁盘清理已删（probe7 实查 12 请求 6 存活） | 三卡家族窗口均值阶梯、B-8 窗口级结论 | **不可补救**（重训级） |
| M13 | Run6–15/§20–48 的 ep12-16 窗口均值 | 旧口径时代只有全轮峰值（experiment_factbook §7-#10） | 历史消融表的窗口口径统一 | 多数目录在，日志回放只读可补；Run1–5 除外（M1） |
| M14 | §209-探针诊断 JSON 归档 | 在 source 快照 `diagnostics_20261108/`，不在 repo | B-1 的证据可引用性 | 只读拷贝归档 |
| M15 | SGCB/writeback_concat/EID 配置与类进入主分支 | 实现散在 3 个快照树 | 代码 release 与复现 | 工程（同 M4） |

---

## §4 代码↔方法描述不一致汇总（合并去重、按严重级排序）

> 合并 research_factbook §6（17 条）与 experiment_factbook §7（17 条）；每条保留原始出处。

### 严重级 I：阻断复现

1. `mmdet3d/kl_hook.py` 本分支缺失，mask_v2 config `custom_imports='mmdet3d.kl_hook'` 启动即 ImportError（research §6-1；本次复核）。对应 M4。
2. EID/writeback_concat/SGCB 实现与 config 散在外部快照树（`/data/lurui/source/r4det_e271dbe_writeback_20261113`、r4det_laca_sgcb_20261105 等）；EID wiring 测试把源码契约钉在快照路径（research §6-2；method_code_mapping 表 4）。对应 M15。
3. matched 24e runtime config 并非 repo 源链直接合并（dump 尾部 `_cfg_dir=/tmp/tmp7w15lhck`），证据 JSON 的 SHA 锚定的是 dump 非 repo 文件（research §6-7）。
4. Run1–5 work_dirs 已删，阶段一数字仅存文档表格（experiment §7-#10 + §5-K9）。对应 M1。
5. `work_dirs/` 存在 3card run 目录与 config dump 目录同名混淆，脚本 glob 会误取无 val 记录者（experiment §7-#14）。

### 严重级 II：影响叙事/事实表述

6. 类 docstring 声称"训练与验证都用 posterior mean"，检测器实际训练采样（rssm_fusion.py:79-82 vs R4Det.py:1389-1390；research §6-3；本次两处复核）。
7. `use_igdr=False` 是无效键（R4Det.py 无该参数，复核 grep=0），IGDR 链路在 mask_v2 静态活跃，launch 注释"PDF/IGDR are disabled"与代码不一致；实际注入频率未探针（research §6-5）。
8. mask_v2 optimizer paramwise 引用 `ifgd_fusion.*` 前缀，实际模块是 `igdr_fusion`，死配置（research §6-6）——说明该 config 从 IGDR 带参版本复制而来。
9. 两条主线 merged config 顶层与 model 字典双定义（use_msk2d_supervision / use_backward_projection），实际生效 model 字典值，阅读易误判（research §6-4）。
10. `hidden_dim=128` 只是 encoder/decoder 隐宽，GRU 状态宽=256（research §6-8）。
11. GRU 对照基线是 TemporalDeformableFusionBaseline（deform 对齐+门控卷积，无随机状态无 KL），不是"去随机的 RSSM"——单变量性弱于表面（research §6-14）。
12. mask_v2 val/test dataset `test_mode=False`（训练式 prepare + `_rand_another`），与 matched 线协议不同，数值影响未验证（research §6-10）。
13. 44.26 vs 37.86 等跨栈窗口均值不可横比：三栈（no2d_igdr N4/matched N3/official_parity 18e）基线相差 4–6 分是数据流/协议差异（experiment §7-#9）。
14. §19 的 40.42±0.51 是旧口径（峰值均值），窗口均值实为 39.00；引用必须带口径标签（experiment §7-#8）。
15. 评估双口径系统差：trainer val 与 standalone test_vod −0.11~−0.43 窄带（四臂一致，probe7）；跨口径数字不得混用（experiment §7-#13 + §223）。
16. 空间约定两次转置（R4Det.py:1353 与 :1506）+ EID/Doppler 画布自有的 avg-pool+transpose：数据流图漏掉任一次即与代码不符（research §6-16）。
17. me_rssm 顶层 10 个模块在 configs/r4det 零引用，若论文 ablation 以 configs/r4det 为准则全部缺席（research §6-13）。

### 严重级 III：记录级瑕疵

18. 撞号五组：§209-探针/§209-inline、§212-Bb/§212-ws、§215 协议臂/§215.1-.8 probe5、§222(P6)/§222-P1、§223(Probe7)/§223(复现)——后两组无勘误行；引用必须带后缀（experiment §7-#3,4,5,6；本次核实 §223 双头存在）。
19. §222 与 §223 结论冲突已由 probe7 清算但 §222 正文未回写：引用 CBM 效应只能用 §223 的 −0.21，不得引用 §222 悬置区间（experiment §7-#7）。
20. armA ep16 数字漂移：总览表 42.1288 vs 正文与日志 42.1124，引用一律 42.1124（experiment §7-#1）。
21. §212-ws 正文缺失（见 M2；本次核实 §212 标题只有 B-b 臂）（experiment §7-#2）。
22. §174 best saved 集合漂移（seed1 ep4/12/16 权重被清理，从 {8,24} 复算）（experiment §7-#11）。
23. §213.3 resume 重放分叉：cbmfix ep5 val 双值（41.1917/40.6563），引用曲线需注明（experiment §7-#12）。
24. §217 总览状态快照过时（仍标 RUNNING，实际 11-13 已收口 FAIL）；引用结论用 §217.5（experiment §7-#15）。
25. `## 104.20` 小节占用 `##` 级标题，检索需区分（experiment §7-#16）。
26. §3 表注与 §6.5 的 KL 归因推断互相不一致，文档自标"均为推断"，只可作历史假设（experiment §7-#17）。
27. MRF3Net/config diff 位置的 in_channels=5 是 radar pillar 维度非 MRF3Net（research §6-11）；BEVRSSMTemporalFusion 强制 in==out 使 config 写 out_channels 无意义（research §6-9）；GPMSFWiringStatsHook 无挂载点 [uncertain]（research §6-15）。

---

## §5 论文叙事风险清单（审稿人视角）

| # | 风险点 | 证据链 | 防守策略 |
|---|---|---|---|
| R1 | **主指标提升与 RSSM 无因果**（最危险）：审稿人要求 RSSM 单变量消融时无法提供 official 栈对照；且 matched 栈内 RSSM 不优于 GRU | §194 −0.1298 UNRESOLVED + research_factbook §3（RSSM 超参两线逐位相同）+ §7 结论提醒 | 补 M9（official 栈 RSSM-off/GRU 臂，单卡起步）；或改叙事：主贡献=系统配方+机制诊断，RSSM 作时序框架组件而非增益来源；明确不写 44.26−37.86 为 RSSM 增益 |
| R2 | **唯一对照 UNRESOLVED**：RSSM vs GRU 三 seed 判决明令"不得写等效/一方更优"，审稿人问"为什么用 RSSM" | §194（区间已钉进 tests/test_rssm_paper_evidence.py:13-19，无法改口） | 降级主张（机制诊断价值：free-bits 钳死率、KL0 敏感性）；或补 seed/延长窗口提高分辨力（注意 §111 噪声带 ±2.2 的方法论红线）；或转向"何时随机状态无用"的分析贡献 |
| R3 | **保护门红灯类别**：LACA+SGCB +2.14 伴随 Car strict −3.16，审稿人视为类别再分配而非提升 | §207 [log]（含逐类拆解）+ §209-探针 Δ 头塌缩/keypoint 错位量化 | 降级为分析材料；等 2×2 矩阵定位 LACA/SGCB 份额后再判；如实写"类别再分配 + 单卡协议敏感"叙事 |
| R4 | **单卡不复现**：+2.14 三卡塌陷（−0.72），单卡协议效应本身未定性 | §221 [log] + §223 复现在跑 | 等复现结果再定稿；若复现成功可写"单卡协议敏感性"作为发现；失败则 SGCB 贡献降级重估（§223.1 已预注册两种判读） |
| R5 | **撞号引用风险**：§209/§212/§215/§222/§223 五组撞号，论文或 rebuttal 引用错节将引出事实错误 | experiment §7-#3,4,5,6 | 写作前统一引用规范（必须带后缀）；清账 §222→§223 CBM 改判回写 |
| R6 | **预测线全败 vs 动机矛盾**：RSSM 的 stochastic/predictive 部分无 AP 收益且 prior 低于 persistence，审稿人问"随机状态买到了什么" | §160/162/169/172/180/183/187/209-inline/210 + §107 PRIOR_BELOW_PERSISTENCE | 把负结果写成机制发现章节（free-bits 钳死率 99.8%、prior 不含超持久基线信息）；叙事定位 RSSM 为 filtering/状态聚合器；这正是"负结果也是贡献"的合规路径 |
| R7 | **Q 收益的部署级限制**：Q-only 是同 ckpt 重排，完整联训 NOT RETAINED，审稿人指"非训练贡献" | §171.7 + §179 GO + §197 GRU 栈 GATE_FAIL | 明确限定"部署期质量重排"并给 81 项 35 正/46 负全表；不做训练级主张 |
| R8 | **复现性缺口**：当前分支跑不了主线 config（kl_hook 缺失），核心实现散在 3 个快照树 | research §6-1/§6-2（本次复核） | release 前合并 hook+config+SGCB/writeback 类；或论文声明快照树与 commit hash（现有 §174 证据 JSON 的 SHA 锚定做法可扩展） |
| R9 | **writeback +0.5263 判读张力**：预注册"≥+0.30 强正"字面已达，但单 run 单 seed，且档案 A33 记为"弱正带" | §222.4 [log]（记录内自注）+ experiment_factbook A33 | 引用时给双口径并注明单 seed；补第二 seed 再定位（低成本高收益） |
| R10 | **docstring 陷阱**：论文若引用 rssm_fusion.py:79-82 将写错采样/均值行为 | §6-3（本次复核两处代码） | 以检测器行为为准改文档；论文写"训练采样、推理取均值" |
| R11 | **数据集单一且规模小**：仅 TJ4D（train 5706/val 2040），无 VoD/KITTI 正式实验 | experiment_factbook §1 | 降级泛化主张；或按 M3 补一个数据集（多卡多 seed 级成本，需立项决策） |
| R12 | **CBM/§222 悬置区间若被误引**：旧文档 "+0.27~−2.32 悬置" 与新裁决 −0.21 并存 | experiment §7-#7 | 只用 §223 probe7 的 −0.21；§222 正文回写勘误 |

---

## §6 补救行动建议（按成本排序，≤10 条）

| # | 行动 | 解决问题 | 只读/训练 | GPU 成本 | 对论文的影响 |
|---|---|---|---|---|---|
| 1 | 从 §212-ws 日志复算逐轮配对并回写正文；§222 回写 CBM 改判勘误；统一撞号勘误 | M2、记录#19、R5 | 只读（文档） | 0 | 附录证据链完整；引用安全 |
| 2 | 合并 `mmdet3d/kl_hook.py` + official_parity config 链回当前分支（或反之声明权威分支），跑 1 iter 构建冒烟 | M4、R8、严重级 I#1 | 只读+工程（无训练） | 0（1 iter 冒烟） | 复现性硬缺口关闭；release 前提 |
| 3 | 归档 §209-探针诊断 JSON（diagnostics_20261108/ → docs/evidence/） | M14、B-1 证据可引用性 | 只读 | 0 | SGCB 补偿器叙事有据可查 |
| 4 | 等待并收口 4 个在跑臂（§223/§224/§225），出 2×2 因子表 + SGCB 复现判决 | M8、R3、R4、B-10 | 等待（已在跑） | 0（已投 ~4 GPU×2-3 天） | LACA/SGCB 归因从 C/B 升级；决定 I14/I15 论文地位 |
| 5 | official 栈 RSSM-off（或 GRU 替换）单变量 A/B，单卡 18e 起步 | M9、R1、R2（核心） | 训练 | 1 GPU × 18e ≈ 3 天 | 决定 RSSM 能否作为精度主张；R1/R2 的唯一根本补救 |
| 6 | 若 #5 正信号 → 三 seed 定案；若负信号 → 转分析叙事不再追 | R1/R2 收尾 | 训练 | 3 GPU × 24e（视 #5） | 主创新点资格判定 |
| 7 | writeback concat 第二 seed 复现（三卡 18e） | B-4、R9 | 训练 | 3 GPU × 18e ≈ 2 天 | I16 从"次要贡献候选"升"可写贡献" |
| 8 | Q 隔离方案预注册实验（只训 Q / stop-grad，按 §171.7 边界） | M10、R7 | 训练 | 1 GPU × 12e 筛查起步 | Q 从部署级升训练级（可选） |
| 9 | IGDR 运行时注入频率探针 + probe8 wrapper 伪影归因（plain 路径 + 显式 set_cbm_active 对照） | §2-C9、B-11、M11 | 只读探针（单 GPU 时） | <0.5 GPU 日 | 消灭 C-9；评估方法学附录完整 |
| 10 | EID：先合并快照与改设计（DEAR T2 证伪后按 T3/T4 修正方向），再单卡 12e 筛查 | M6、C-6 | 训练（前置工程） | 1 GPU × 12e | EID 只在筛查过门后才可入论文；否则保持"不建议主张" |

> 不可补救项（不列行动）：M1（Run1–5）、M12（ckpt 已清理）、M5（零引用机制）——论文侧处理方式是不引用或改口径，不重训。

---

## §0 附注：与上游档案的核对结果

- 全部关键数字（§174/§194/§207/§208/§209-探针/§213.4/§221/§222-P1/§179）经本次 grep 训练记录原文复核，与三份档案**零数值冲突**。
- 代码锚点复核：`use_igdr` 在 R4Det.py 出现次数=0；`mmdet3d/kl_hook.py` 不存在；`rssm_fusion.py:79-82` docstring 原文、`R4Det.py:1389-1390` deterministic 接线、`tests/test_rssm_paper_evidence.py:13-19` 统计量、`eval.py` Overall 聚合段均与档案一致。
- **一处口径措辞差异（非数值）**：experiment_factbook §4-A33 把 writeback concat 记为"弱正带（0~+0.30 强正门判读见记录）"，而训练记录 §222.4 正文末自注"按预注册字面 +0.53 已达强正线"。两处数字一致（44.7836/+0.5263/46.3681@ep13），仅判读标签存在记录内张力——本文件按 B 档处理（单 run 单 seed），并列入 R9。
