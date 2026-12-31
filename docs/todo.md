# TODO

> 整理说明（2026-10-16 更新）：本文件正文只保留**未完成 / 进行中**事项；所有已完成条目（`[x]`、
> 「已完成」叙述、以及被新 run 取代的历史过程记录）统一移入文末 `## 已完成` 归档。归档条目保留
> 移入时的原始记录与出处、不再作为待办；如与训练记录冲突，以 `docs/training_runs_full.md` 为准。
>
> **统一规则（2026-11-25）**：新结论以 **Peak-3 Mean 为主判据**，Best Val 与 ep12–16 mean/median
> 只作辅助；只有**同物理卡且同训练协议**的 run 才能形成干净单变量结论。下文历史状态中的
> “区间均值/全轮峰值/best saved”等旧口径仅保留原文，不用于新排名或机制归因。
> **探针硬规则（2026-11-27）**：只读/冻结探针只能诊断，且须先验证探针本身有效；涉及训练目标、模块收益或 AP 因果归因时，最终判据必须同协议匹配训练。
> **显存/OOM 修复硬规则（2026-12-24）**：速度优先时先用 activation checkpointing 降低激活峰值，禁止用 `garbage_collection_threshold` / `max_split_size_mb` / `RSSM_EMPTY_CACHE_EVERY` 三项作为修复手段；仅 checkpointing 已评估仍不可行时，先报告并取得用户明确同意，才可作为兜底。GPU 必须用物理 UUID 锁卡。详见 AGENTS.md 第15条、`docs/training_runs_full.md` §392。

## 当前主线与运行中实验

> 运行快照：2026-12-23 17:10 UTC+8；后续增量以 `docs/training_runs_full.md` §375–§382 为准。

- **〔12-26，§407〕StageB Max v8 SGCB/DKP + IGDR + prior_readout 修复与验证完成（GPU6）**：已实现 neutral gate/closed gate-sparsity、scale-normalized bounded NLL/logvar、DKP clamp、`prior_readout` channel RMS 归一化、IGDR bounded residual + normalized gate + Kaiming init；`tests/test_sgcb_head.py` 12 passed、IGDR contracts 4 passed；500-iter preflight completed exit0（step500 1.1G、finite/clamp0、peak 21.1GiB、~2.65s/iter；SGCB gate_pos mean .335/active 1.0/sat 0；IGDR delta rel .142；prior/post std .949/.921）；8-batch step500 梯度审计见 §407，结论 **loss 权重保持不变**（rssm_all aux/det 47.81%，prior_logstd det .00520 仍活；等待 ep1/ep2 复看 prior_logstd aux share 与 SGCB logvar floor）。证据 `docs/evidence/stageB_max_v8_audit_20261226/REPORT.md`。
- **〔12-26，§406 补录〕PathC v5c vs PathC+IGDR 终态诊断完成（GPU6 只读）**：PathC Peak-3 48.4050（12/16/15）、Best 48.8455@ep12；IGDR Peak-3 47.7604（15/14/17）、Best 48.6158@ep15（−0.6446；跨卡/跨 snapshot/stale 重启混杂，不作单变量归因；13 segments、7 失败）。IGDR 特有异常：`prior_readout_cls_res_abs_mean` 0.068→0.299（PathC 0.071→0.056，4.38×），与 `aligned_prior_s_raw_norm` corr +0.911；SGCB/DKP 在老 run 及近期 v2/v6 仍同款 `decoded_4corners_4mids`，gate mean 衰减、logvar 13–15% 压 −6、NLL 持续更负，未健康解决。证据 `docs/evidence/pathC_igdr_diagnosis_20261226/REPORT.md`；未改运行中训练。

- **〔12-19，§377 补录〕Stage B v4 读出/对齐架构筛选与泄漏审计**：A0–A3 clean 300-iter、noleak C0/B1/B2、D0/screen s1/s2 均完成，全部 clamp0、无 val AP；A2 clean cls 最低 .6340 但 A1/A2 有当前帧对齐泄漏；B1/B2 去泄漏 swap=0；leak audit 主路径 `mu_p` feat_zero/feat_other rel-L2 `1.3385/.6860`，forced gate 下 A3 swap0/residual2581.227；D0 高 KL、screen 无稳定排名，后续拆 PathB/PathC。证据 `docs/evidence/alignment_leak_audit_20261219/`、`stageB_v4_arch_compare_20261219/`、`stageB_screen_*`。
- **〔12-19～20，§378 补录〕Stage A v5 / v5b / v5c**：v5 state-only 在 ep1 iter1850 停止（无 epoch 权重）；v5b 首轮在 ep1 iter1150 中断，r2 完成 3ep（val3 rel gain .6790、forecast .1375、post_recon .2383、KL raw .0562）；v5c 完成 3ep（rel gain .6932、forecast .1314、post_recon .2303、KL raw .0565）；v5c prior logstd 探针 corr `.857`/dead0/std `.973/.928`。v5b→PathB、v5c→PathC。
- **〔12-20～21，§379 补录〕PathB/C 校准诊断、冻结 RSSM、IGDR smoke、B1 final**：500-iter decay/grad/optimizer/branch-off 校准完成；`stageB_diag_20261221` 确认 B1 ep9 漂移大、PathB prior_mu 检测梯度 0、PathC prior_mu .0913/KL .00342（≈26.7×）、branch-off 仅 −0.12%/−0.04%；冻结 RSSM r8 3ep val `31.3652/36.0451/35.5191`（Peak3 34.3098），差，停止；IGDR StageA memsmoke OOM、StageB IGDR smoke bs2 通过 peak20.678 GiB；B1 final Best `47.1486@ep9`、Peak3 `45.8460`（ep9/8/16）。
- **〔12-22～23，§380 补录〕v5d A/B/C 与 AB-split 选址**：A/B/C 均完成 3ep（A 07:10 UTC、B 03:03 UTC、C 04:29 UTC）；验收 rel gain A `.6719`/B `.6599`/C `.6733`/AB `.6801`，AB 的 rollout H1 `.4101` 最高，选 AB；C std 偏低（.9382/.9022）仅对照。balance4–8 均 500-iter short，B8 endpoint `forecast .1036/post .0554/KL raw .2211/std .8365/.8789` 选 B8；balance4_rcs OOM、balance9 只到 iter75/500，均非候选。
- **〔12-23 17:02 UTC+8，§381 补录〕Stage B 当前结果曲线**：PathB ep1–11 曲线至 ep11 43.8766，Best `46.2019@ep9`、Peak3 `45.5087`（已停 ep12 iter350）；PathC ep1–17，Best `48.8455@ep12`、Peak3 `47.5013`（ep12/9/8），active ep18 `[2350/5706]`；PathC+IGDR ep1–4 val `31.3273/36.1532/38.5908/42.1062`，active ep5 `[5250/5706]`，期间 CUBLAS 错误后从 latest 续训（epoch1 iter5706 / epoch4 iter22824），NRestarts=0。B1 当前不在 active、checkpoint 到 ep16。

- **〔12-23 16:49 UTC+8，§375–§376〕Stage A v5d-AB-split balance8 定稿并正式 3ep**：balance4→balance8 500-iter calibration 完成，balance8 顶层梯度份额 step0/250/499 为 `26.1/43.6/22.6/7.4 → 2.3/39.9/51.2/3.9 → 1.2/50.4/42.6/4.7`（KL/forecast/post/prior），KL raw `.221`、prior/post std `.879/.837`、prior structure corr `.745`/dead0；balance3 因 iter150 OOM 停止。正式 unit `predpretrain-stageA-v5d-AB-split-balance8-gpu5.service` active/running（MainPID `306725`，NRestarts=0），16:48 UTC+8 到 `Epoch[1][300/5706]`，memory 23046 MiB、3.10 s/iter，ETA 约次日 07:20 UTC+8；GPU5 上 OOM 已用 `max_split_size_mb:128` + `RSSM_EMPTY_CACHE_EVERY=1` 修复并重启。
- **〔12-23 16:49 UTC+8，§376〕balance8 自动验收已排队**：`stageA-v5d-AB-split-balance8-accept-gpu5.service` active/running（MainPID `328878`，`WAIT_TRAINING start`），等训练 unit 退出 + `epoch_3.pth` + completed receipt 后自动跑 8-batch 梯度归因（含 `prior_occ_cont_head`）、全量 val3 诊断、prior structure 200 batches、3-step rollout 64、open-loop 64 归档；输出目录 `/data/lurui/work_dirs/stageA_v5d_AB_split_balance8_acceptance_20261223`，完成标记 `BALANCE8_DONE`。GPU6 PathC+IGDR、GPU7 PathC 继续 running；磁盘约余 32G 需持续盯。

- **〔12-18 计时根因＋修复，§358〕** 训练 3.1–3.5 s/iter vs 历史 2.1–2.2 的根因 = `PYTORCH_CUDA_ALLOC_CONF` 的 `max_split_size_mb:128`（隔离：split-only 3.465 / gconly 2.047 / 无 2.008）；4 个 predpretrain unit 已改 `garbage_collection_threshold:0.6`；Stage A v3 已 10:08 UTC 重启生效（iter50 1.993 s/iter）；Stage B 由 unit `allocfix-stageB-restart` 看门狗在 ep3 val 后自动重启生效（进度见 §358）。
- **〔12-19 03:18 UTC+8，§359〕Stage A v4 正式 3ep 已在 GPU5 启动**：v3 于 03:18 UTC+8 完成（`epoch_3.pth` + completed receipt，exit 0），watcher 自动交接，v4 MainPID `1804004`、active/running、snapshot fresh base `fe4a969a89`；首条日志 `Epoch [1][50/5706]` 03:20:24 UTC+8，1.994 s/iter、37 项数值全 finite、ETA 约 12-19 12:47 UTC+8；`/data` 余量 20G（97%）需关注。
- **〔12-19 10:37 UTC+8，§360〕v4 ep1/ep2 只读诊断完成**：GPU7 上 8-batch 梯度 + 全量 valdiag；ep2 梯度份额 occ/vel/z/rcs = .319/.413/.280/.409、KL .330、props .582，较 v3 ep2 更均衡；post_occ IoU .903、vel R² .793、latent probes 全面改善；watch item = raw forecast_mean .141（推断 history-frame 分量），不打断训练。v4 epoch3 2250/5706，ETA ~12:26 UTC+8；`/data` 当前 29G（95%）。
- **〔12-19 12:22 UTC+8，§362〕v4 prior-structure + prior-only rollout 完成**：prior-structure 无 dead KL，v4 ep2 corr(mu_q,mu_p)=.827、sample corr .923、std .932/.898（ep1 .703/.714/ .655）；rollout 64 samples×3：strict history-only 在 H1 后塌（occ IoU .07→.0002），oracle-aligned prior 在 H1-3 occ IoU .884/.871/.870（posterior .904/.904/.902）、vel MAE 1.31-1.44ms、R² .806→.760（posterior .823）；说明 KL-only prior 在训练匹配对齐下可用，但 strict history consumer 是 OOD 域，需 StageB 自己训练/验证。证据 `docs/evidence/stageA_v4_prior_probe_20261219/REPORT.md`。
- **〔12-19 12:52 UTC+8，§363〕Stage A v4 3ep 收官 + ep3 诊断完成**：v4 completed exit 0（epoch_3 1.2G，receipt 04:26:43 UTC）；ep3 val：post_occ IoU .936、post_recon .2484、vel R² .872/MAE .964ms、forecast_occ IoU .483、latent parity .959、forecast_mean .1206、KL raw .0421/clamp0；梯度份额 occ .124/vel .198/z .137/rcs .208/post .393/KL .083/props .234（forecast 绝对梯范翻倍）；prior/transition 梯度非零。watch：enter recall .541↓、exit FP .326↑、enter BCE 上升；磁盘 27G（96%）。证据 `docs/evidence/stageA_v4_valdiag_20261219/REPORT.md §5`。
- **〔12-19 13:11 UTC+8，§365〕v4 ep3 prior/StageB final 探针完成（GPU7 只读）**：ep3 prior-structure `corr=.898`、`dead=0`、样本相关 `.976`；aligned prior H1–3 occ IoU `.935/.930/.930` 与 posterior `.933/.934/.933` 持平，但 strict history-only 仍塌（IoU `.072→.0025`）；StageB v4 strong 在 ep3 上 smoke/grad 全部 finite（峰值 19.78/21.85 GiB），post gate grad 1.207、swap invariance 0、residual 0；detection→prior_mu .1203（ep2 .0673，约 1.8x），KL→prior_mu .000656（约 170x 差距）记 watch。磁盘仅余 21G（97%）需优先处理。证据 `docs/evidence/stageA_v4_ep3_prior_probe_20261219/REPORT.md`、`docs/evidence/stageB_v4_ep3_probe_20261219/REPORT.md`。
- **〔12-19 14:15 UTC+8，§366〕StageB v4 ep3 300-iter 控制/取证完成，最终候选定稿（未发射正式 18e）**：基线/KL2x/KL4x/postocc4 四臂均 300 iter finite/clamp0；KL4x（beta .5/.05）iter300 raw .160、mu² .249、prior/post std .977/.926、bbox 1.142，健康与检测 loss 最优；KL2x 次之（.187/.259/.923/.857），postocc4 否决（std 更低/bbox 1.171）；8-seed 梯度归属显示 transition 15.8%、posterior_mu 8.3%、logstd 5.6%、encoder 9.2%、prior_mu 1.4%，det/KL 250–755x（watch）；KL2x gate 动态探针 gate norm .051→.423、residual 1266、clamp0/finite；最终候选 `configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v4_final_ep3_18e.py`（load_from ep3、KL4x）已校验。4 个 smoke unit 已停、无 checkpoint、GPU5/7 空闲；`/data` 余 20G（97%）是正式发射前硬阻塞。证据 `docs/evidence/stageB_v4_ep3_validation_20261219/REPORT.md`。

方案：`docs/rssm_paper_research_reset_20261104.md`；本轮审计与完整曲线见训练记录 §201。
现有 **Peak-3 RSSM−GRU = +0.1795**（三 seed Δ `+2.6444/−0.2854/−1.8204`，sample std `2.2684`），仍 UNRESOLVED；ep12–16 的 `−0.1298` 只作稳定性体检。不要把扩 seed 当新机制实验。

- GPU5：**〔12-11 晚更新〕fwv2abd2 方法臂（A+B+D2，24e，§303）在跑：ep8 = 45.491 同期反超 fwv1 +0.84；今晚 D2 统计路径空 tensor bug 两次崩溃 → _record 空守卫修复（主仓 46370a4，§307）+ 续训恢复（resumed ep9）**：判定门 Peak-3 ≥47.6 成立 / ≥46.1 无害 + 机制门 2，ETA ~12-14 晨。〔12-09 原条目：fwv1-h2 写入供给臂 18e（§285/§292）〕：机制门全过（E1 AUC 0.837/0.826/0.843@ep8/10/12，E2 距几何上界 −0.04 无捷径，shuffle 1.565），早期 AP 缺口已收窄（ep9 45.69 vs fwv1 46.19）；终态 ~12-09 深夜，三向解读定 write 线走留。〔原条目：future_write v1 18e 后程〕（快照 2026-12-02 深夜）：**Peak-3 = 46.6240（ep15 46.9088 / ep14 46.4930 / ep16 46.4701）**，对同卡对照 v1-repro（45.7505）**+0.8735**；完成 ETA 12-02 ~24:00 UTC+8，ep18 val 出后按三口径冻结终态。**验尸（§253.8，零 GPU 部分）**：①逐类归因 Ped +2.27 / Cyc +2.25 / Car +0.38 / Truck −1.21——收益由 VRU 双驱动，预登记假设方向成立；②负例定性修正：非批次饥饿而是**负例质量稀薄**（每帧 pos 7.75 vs neg 0.31，pos_weight 0.149 质量配平），C2 价值=提升负例多样性；③写头未学尽（wloss 0.0054→0.0025 单调、logit_std 1.12→2.42 仍涨）——容量/horizon 维度有依据。待 GPU7 释放（≈12-04 下午，用户决策 12-02）：GPU 验证包 P1-P4 执行（§253.9 预登记已冻结），读数齐后再设计 v2。〔执行修正 12-02 深夜：watcher 自治推进，目标卡改 GPU5（v1 同卡）优先；用户批准扩围 P5 preNMS 审计 + P1-ext train AUC 入队列（§253.9 追补），全部读数出来后用户晨起定 v2 最终设计〕
- GPU6：**〔12-09 晚更新〕trunk 确立臂（n3pkg 版）在跑（§297，05:48:57 UTC 发射）**：laca+sgcb+dkp+**fw n3v3/n3v4 包**（fwv1 五键 + neg_filter/boundary_margin，用户裁决）首次同框；代码树 = `r4det_n3v4_20261206`（8d00793，原生 BN 闭合 + 原生两键支持，零移植）；nondist 启动（DDP×reentrant checkpoint 结构性冲突，三段发射史与崩溃证据见 §297）；smoke 过（iter50、显存 21449 MB、neg_filtered 0.20 生效）；判定门 = prereg §3（Peak-3 ≥45.57 迁移成立 / ≥46.12 主干确立），树漂移 caveat：双锚跑 11-05 老树，跨树=混杂参照；ETA ~2d19h（12-12 上午）。〔原条目：n3 线终态冻结（§295），GPU6 空闲；更早：fw-n3 writeback 树 §264.7，曲线 ep1-7 见彼〕
- GPU7：**〔12-11 14:15 更新〕fwnats01 已按用户令 ep6 出数即掐（§308）：机制 M1 判负（§306），AP ep1-6 = 22.93/29.03/38.08/33.71/40.88/40.42（ep4 深坑瞬态，ep5/6 落后 fwv1 −1.2/−3.1 跨卡标注），ep1-6 冻结为 BPTT 臂 matched control，ep1-5 ckpt 已清理；GPU7 随即由 BPTT k=2 臂接管（§308，18e+2e-4，rssm_bptt_steps 0→2 单变量 vs fwnats01，14:12 UTC+8 发射验收过，ETA ~2.6 天）**：M1 = 状态时序 AUC vs 对照不倒退且上升（探针 ep6/ep12 采样），M2 = guard 账本重测定，AP 无害线 = dkpdet 45.07 −1.0；预注册 docs/fw_bptt2_prereg_20261211.md。〔前情：dkpdet12e 判死（§305.1）、free_nats 臂接管（§305）、M1 判负+消费者破产诊断（§306）〕〔原 12-10 条目：dkpdet12e 判死掐停、终态冻结（§305.1）：Peak-3 = 42.4545 / Best 42.8683@ep11（11 epoch 全曲线），vs 锚 dkp-det 45.0699 Δ −2.62 判死，12e+3e-4 筛查制式作废**；GPU7 随即由 **free_nats 激活臂接管在跑（§305，18e+2e-4，free_nats 1.0→0.1 单变量，21:00:32 UTC+8 发射）**：ETA ~12-14 晨，M1 = stat_kl_raw_mean 爬 0.1 地板（ep2-3 读），AP 无害线 = dkpdet 45.07 −1.0，与 GPU5 fwv2abd2（~12-14）双裁决。〔12-10 午间插曲：fuser -k 误杀 → epoch_9 续跑恢复（§304），resume 漂移后验无异常显形〕〔12-09 原条目：§294 lr 3e-4 补偿短线臂发射〕〔原条目：dkpdet 18e 在跑〕：config = official_parity_N3 + laca_sgcb + **decodedkp**，seed 0/deterministic，laca 树执行，保护性启动验收合规；ep1[3250/5706]，ETA 约 12-04 下午；对照对象由发射会话定义（dkp 系：同卡 v1-repro 45.7505 / dkp 训练口径 45.5182）。BASQ v1 已完成冻结终态（§265：Peak-3 45.1836，+4.25）。另：v1 验尸 watcher（transient unit `fw-v1-autopsy-watcher`，2026-12-02 挂）GPU 探针以 GPU5（v1 同卡）优先、GPU7 仅兜底——dkpdet 占用 GPU7 期间兜底不可用，预期走 GPU5，不会抢占本卡。
- GPU4：空闲；repro2 挂起，GPU4 仍失联待修。
- [x] **N=3 双边 recency future-write：监督与 smoke 已验证；matched base 试验停止，treatment 改接已完成 official_parity GPU6 base（§263→§264）**：旧 persistence 标签 96.2% 正例 → 改为「减 per-sample 中位流 + batch 中位切分」相对运动标签；GPU6 UUID smoke **nonzero 7/8、both-edges 7/8、grad_finite=True**。原误发射的 24e base 已在 12 分钟后停止（无 val/AP）；§263 matched base 在 ep1[1550/5706] 停止（无 val/AP）。最终 treatment 直接接已完成 `official_parity_N3_18e_rssm_bptt0_gpu6base_det_seed0_20261128`（Peak-3 45.9064），GPU6 UUID `GPU-31dee648-2a5f-3d6e-72a8-4a58361751d2`、seed0/deterministic；首次发射的 86 restart crash-loop 与修复见 §264.3。
- [x] **n3 线终态冻结（2026-12-09，§286/§295/§295.1）：家族三点 vs det 45.9064 = n3 44.20（标签不可学，AUC 0.566）/ n3v3 43.83（四损伤假设证伪）/ n3v4 44.46（BN 闭合 +0.63，晚期压平签名消失，Best@ep18）；BN 轮换闭合（穷尽 stateful 快照/恢复）追回损伤 ~1/3 并成为一切双边重开臂强制继承项；振幅通道证伪（§295.1）；剩余 −1.45 归 clean 基座兑现上限（§287 基座依赖）。write 收益基座锁定 LACA+SGCB。后续见本文件顶部 GPU6 行。**
- [ ] **N=3 双边 future-write writeback 树重发（GPU6 在跑，§264.7）**：已移植到 `r4det_e271dbe_writeback_20261113`（tag `fw-n3-port-20261201`，S1 基线 `6c96bb4` → port `e14dad7`），400iter/7200key bit-equality smoke 逐位相等 PASS 后经持久化 unit `fw-n3-wbtree-gpu6` 于 2026-12-01 12:29 UTC+8 发射，work_dir `future_write_n3_gpu6base_18e_seed0_20261201_wbtree`；对照 = 同树同卡 gpu6base_det（Peak-3 45.9064），§264.6 跨树注记消除；workspace 旧 fw 副本废弃不改。当前 AP 未知，不进入排名。

**排队等卡窗口（2026-11-30 补立项，聊天议定但此前未落文档；优先级 1 > 2 > 3）：**

1. [ ] **dkp ep17–18 续跑**（2 epochs，~8h；需 GPU7 空窗）：ep16 截断（§249.2），Peak-3 **45.8511（ep14/15/16，2026-12-01 用户指令：ep16 复评 45.4651 计入曲线，§249.2/§250.8 已修订）**，窗口 ep12-16 n=5 = 45.2731/45.4651；`epoch_16.pth` 在盘。det 时代唯一能与 gpu6base_det（Peak-3 45.91，§257.1b）同批比较的 LACA+SGCB 臂，补齐 18e 后 horizon 完整。
2. [ ] **existence ep17–18 续跑**（2 epochs，~8h；需 GPU 空窗）：§250.3 终态截断于 ep16，`epoch_16.pth` 在盘；resume 待办此前未立项。
3. [ ] **v1+no-2D 拆解臂**（~2 天，18e）：hz64 提速包总代价已由 gpu6base_det 钉到 **−1.82**（§257.1b），但包内多变量（no-2D / h·z64 / 免重算）未拆；跑 "v1 原配置 + 仅 no-2D" 单变量臂定位凶手，决策 gpu6base 系后续配置取舍。

- [x] **SCQR-E v1 修复版 18e 收尾（GPU5）——判负关闭（2026-11-29 用户授权提前停训）**：ep13[1150/5706] 掐停，Peak-3 = **39.2349（ep12/9/11，实际跨度 ep1–12）**、Best 39.4274@ep12，对同卡 v1-repro **−6.52 判负**。机制归因闭环：Δ_base 饱和钉死 clamp 4.0（tanh 边界）、Δrms≈3.0 分数场大幅重写、QFL 平台不降、主干损失持平 ⇒ 伤害在 `quality_mode='real'` 推理重写，与 SGCB-Q 审计缺陷 ①⑤ 同族；修复验证归 BASQ v1（GPU7）。记录 §252.6；Q-only/state 对照如需成立仍须另开同协议匹配训练臂（§252.5）。
- [ ] **SGCB-Q 18e 收尾与同协议对照（GPU7，在跑）**：完整跑完 18e，按 Peak-3 Mean / Best Val / ep12–16 mean+median 记录；v1-repro GPU5 仅作【⚠️跨卡条件参照】，正式归因需 GPU7 同卡同协议 baseline。
- [ ] **SGCB-Q 低迷根因探针（已诊断待跑，2026-11-28）**：同卡证据——ep12–14 Q 臂 41.53/40.61/39.78，同卡 DKP（共享 LACA+SGCB）44.47/44.35/46.27、sgcb-gpu7（无 LACA）44.11/43.62/42.97，且 Q 臂 3D/BEV/2D-投影全线同步下陷（Cyc loose −11.9/−13.0 vs 两臂）；训练侧无损（loss_cls/bbox 单调降、gn 稳定、零 NaN、QFL 已 detach 不回流 base 头）。**代码/配置审计（2026-11-28，实现忠实于 §248.2 预登记；缺陷在预登记设计本身）**：① joint logit 目标 = (IoU−τ)/T（T=0.05 ⇒ 斜率 20/IoU 单位），QFL 最优解把分数场重定标为 Q 头的 IoU 线性回归（斜率 20 ⇒ IoU 预测误差 0.05 = 1 logit 分数噪声，直接进 top-1000/NMS 排序 ⇒ 震荡）；② 负样本监督实际为零——QFL 调制 |t−p|²·BCE 在 t≈0（背景目标 −5/−10）时梯度 ~1e-7，512 全图等距 pool 无学习信号，99.5% 未监督区 Δq 为外推；③ 代码已有对症 `candidate_mining='deployment'`（rank/topk/tail 配额）但 config 用默认 `legacy` 全部关闭；④ τ=[.25,.25,.5,.5] 低于 strict 评测阈（Ped/Cyc 0.5、Car 0.7），IoU 次阈框被抬至 p≈0.73–0.95 进 NMS 竞争；⑤ `delta_clamp=None` 无界，容量不对称：高 raw 硬负样本压不到位、raw∈[−2,+5] 中段重排完全生效（部署 `nms_pre=1000/score_thr=0.0` 下中段即全部闸门）；⑥ 次要：`radar_occ` 实为 |radar BEV| 均值非 occupancy、`cls_score.clamp(±12)` 截断 Q 输入。同卡 DKP/sgcb-gpu7 均保持 base 分数场，唯一重写分数场的是 Q 臂。**修复方案（2026-11-28 文献卡 11 + 仓库历史定稿）→ 已实施并完成 Layer 0（2026-11-28）**：审计修复 ①②④⑤ 已并入 BASQ config（未发射，无 lineage 冲突）：`target_mode='real_iou'`（GFL 忠实，正/负例共用真实 IoU 单尺度，τ/T 退役）、`class_mask=[False,True,True,True]`（Ped 架构级门控，loss 与推理同一掩码）、`delta_clamp=2.0`、deployment mining/rank/topk/tail/safe_band/hierarchy 沿 BASQ 原设计；work_dir `basq_v1_18e_20261128`。代码：`quality.py`（target_mode/class_weights/class_channel_mask，persistent=False）、`sgcb_head.py`（构建接线 + `_quality_loss`；SCQR-E 默认行为不变）。**Layer 0 状态（全部完成）**：① CPU 回归 **41 passed**（新增 formal head init-identity 断言：给定同 base 权重 forward 与 Anchor3DHead 逐位一致 + formal 新键落位）；③ 复现锚点 = snapshot commit `4a887f7` / tag `basq-v1-auditfix-20261128`（排除 diagnostics 474M；增量 `bd966dc` audit 工具 --allow-short-test-gpu 显式开关、`3c8c39a` _kpt_units allowlist、`46c04a4` plain-Q Δq/candidates 统计日志）；④ 预登记 `basq_v1_prereg_20261128.json` status=layer0_executed_awaiting_gpu_window，**veto_reference 已回填**；② audit dry-run **已完成**（2026-11-28 用户指令走 GPU0-3 快速通道：SGCB-Q epoch_2.pth 全量 2040 帧 4-shard 并行 ~10min，merge 全门通过 parity 24/24、覆盖无缺口；参照表 raw→pre_nms：Ped 99.0→56.0 / Cyc 98.9→71.4 / Car 89.0→75.8 / Truck 60.3→47.4，post_nms 再降 0.5–3 点 ⇒ top-1000 类无关闸门即覆盖瓶颈所在；证据 `docs/evidence/sgcbq_ep2_prenms_audit_20261128/`）。**Layer 1 计划（GPU7 明晨释放后）**：真实 batch smoke（~30min）→ fresh ep1–2（~8h）→ ep2 veto 读数（对照 SGCB-Q `epoch_2.pth` 同卡同 lineage：pre/post-NMS recall、ranking AUC、score-vs-IoU 校准、逐类）；通过 ⇒ 同 run resume 18e（余程 ~57h），失败 ⇒ 8h 止损。v1→v2 决策规则已冻结：校准差+外推主导→v2=稠密覆盖；校准好+排序差→v2=影响加权；都好+AP 不行→查 base 轨迹不动 head。未改：Varifocal 权重（defer v2）、radar_occ 语义、cls clamp(±12)。验收按 lit 卡 §7.4：Peak-3 + pre/post-NMS recall（工具族已备）+ 逐类 + 校准 + ranking AUC；对照基线=GPU7 同卡 SGCB-Q 终值（bundle 归因），跨卡参照仅条件性。**诊断路径（遵守 §252.5：推理摘 Q=qoff/qonly 属未训练配置，禁止用作对照）**：只读 dump 原配置 val 输出，离线验证审计 ①–④；Q 净效应归因须另开 GPU7 同卡同协议无-Q 匹配训练臂。当前 GPU0–3 被占、GPU4 禁触、GPU5/6/7 长训，探针/BASQ 待卡窗口。
- [ ] **BASQ v1 ep2 机制审计 veto：字面触发但 AP 强势，训练续跑 18e（2026-11-30）**：4-shard GPU6 审计（merge 全门、2040 帧）对冻结参照 **3/3 机制门 FAIL**——覆盖 flat：Ped pre-NMS −18.0/post −16.7、Cyc −18.1/−17.7、Truck −3.4/−5.3（仅 Car +1.1/+1.8 过）；AUC pre-NMS 逐类 0.366/0.403/0.442/0.469 全 <0.5（对 SGCB-Q 参照三类改善）；校准 0.0-0.1 bin 仍逐类最高。clamp 契约 PASS（Δq absmax=2.0000 tanh 边界）、候选数 PASS（1264.5）。**但同卡同协议 ep12 AP 44.1442 vs SGCB-Q 41.5318（+2.61），四类全升（Ped+2.34/Cyc+11.00/Car+0.68/Truck+1.34，3D_moderate_loose），截至 ep12 Peak-3 44.3359 已超 SGCB-Q 终值 +3.40** ⇒ 预登记机制假设（收益来自 pre-NMS 构成/NMS 排序改善）不成立，收益来源待 ep12 审计定位；训练不中断（GPU7 无租户，中断摧毁 Peak-3 证据），已续跑 ep13（cgroup/iter100/deterministic 验收过，ETA 12-01 ~22:00 UTC+8）。证据 `docs/evidence/basq_ep2_prenms_audit_20261130/` + ep12 追补 `basq_ep12_prenms_audit_20261130/`；记录 §259（含 259.4）。**ep12 追补**：覆盖 ep2→ep12 普遍恢复（Cyc/Car/Truck 过参照线，Ped 仍 −10.5），但 AUC 仅 Car 0.539 过 0.5、校准仍反序 ⇒ 预登记机制未修复，AP 增益不归因于该机制；SGCB-Q ep12 对照经用户判定取消（弱参照，推断力不足），Q 净效应归因走 GPU7 同卡无-Q 匹配臂（BASQ ep18 后接）。执行事故闭环：审计索引映射失误落 GPU7 → 6 连 OOM 烧尽重启预算 → 清幻影孤儿 worker（4.1GB）后实例 6 干净续跑；再次教训：一律 UUID 锁卡。另：探针 7 进程默认线程池把 128 核打到 load 351（越加越慢），taskset 热限核后吞吐 +80~150%——已成文 AGENTS.md 规则 12（OMP_NUM_THREADS≤4 + taskset 热改）。
- [x] **BASQ v1 18e 终态冻结（2026-12-01，§265）**：Peak-3 **45.1836**（ep18/7/15）、Best **45.3101@ep18**、窗口 44.0964/44.3521（n=5 完整）；对同卡 SGCB-Q 终值 **+4.25** 大幅正（SGCB-Q horizon 截断注记见 §265）；GPU7 线历史最高。机制归因未闭（预登记假设被 ep2/ep12 审计否决，收益来源待定位）；GPU7 同卡无-Q 匹配臂待排。

- [ ] **BASQ v1 解剖探针四条硬结论（2026-12-01，GPU0-3 并行只读；记录 §259.5）**：① post-NMS oracle 上界 ep16 +8.93 / ep14 +8.76（Overall_3D_moderate 官方口径，双 epoch 复现）⇒ R1（post-NMS 有界重打分，3D IoU-Net 路线）GO；② 捷径 B 实锤——shuffle 盲测 corr(Δq,Δq_shuffled) 0.97-0.99（4类×2epoch），偏相关 ≈0 或负 ⇒ Δq 是 cls 的冗余反信息重标定，v1 加性路线判死；③ gate 塌缩 = SGCB 内禀：四臂（BASQ ep14/16、DKP ep16 同卡、SGCBv1 ep18 跨卡【⚠️诊断参照】）gate_mean 0.006-0.009、开口率全 0、部署 IoU 增益 ≤0.008 ⇒ SGCB 几何修正全家族部署端 no-op，臂间差异来自训练期效应；gate 近常数 ⇒ R1 rescorer 禁用 gate 输入；④ 测量链校准：1.8 差值 = cuDNN kernel 确定性差异，oracle 同 kernel 差值有效。**下一步：R1 立项预登记**（设计约束 = §171 frozen 部署期融合、§196 不指望修覆盖、§199 shuffle 先行判死机制、§200 logvar 可用性先验、gate 剔除），等 ep18 终值与 GPU7 排队（DKP resume → 无-Q 臂 → R1 frozen-Q 短训）后按优先级发射。
- [ ] **局部未来写入臂发射前验收（未发射）**：SGCB-v1 单变量叶配置已完成，13 项单测与 CUDA 融合 checkpoint smoke 通过；全模型真实 batch smoke 仍待空闲可用 GPU。不得把融合 smoke 当作完整 run 验收（§253）。

## 训练启动前必查（通用硬性三条 + dense-head C0/G 附加硬门，2026-10-16/21，第 3 条 2026-11-27 增补）

任何新训练启动前必须同时满足下面两条；缺一条即视为**配方不合规**，结论不得与既有曲线直接混拼，偏离必须在 `docs/training_runs_full.md` 对应该 run 的节内显式标注。

1. **必须关闭 anomaly detection**：统一走 runtime 入口
   `bash tools/dist_train_runtime.sh <cfg> 3 --detect-anomaly off --work-dir <dir>`。
   旧入口 `tools/dist_train.sh → tools/train_vod.py:12` 硬编码 `torch.autograd.set_detect_anomaly(True)`
   （全仓库唯一设置点、无处关闭）⇒ 默认全程带 anomaly ON。启动后必须用 runtime receipt 确认
   `detect_anomaly_effective=false`（`<work_dir>/runtime_receipts/rank_*.json`，或日志里三行
   `RUNTIME rank=… anomaly=off`）。依据：§104.20.12 GP-MSF 栈实测 **5.22 → 2.02 s/iter（2.58×）**，
   `data_time` 不变，it2 指纹逐项相同、窗口差 <3%（§104.20.10/12）⇒ 在该固定配对中只观察到提速与数值稳定；不能外推为任意输出都零阈值翻转。
   （MCI/ConcatConv 这类算子数较少的栈收益量级待实测，但方向为正值。）
2. **必须用 numba-jit 版 eval**：确认 `tools/eval_tools/TJ4D-eval.py` 与
   `mmdet3d/core/evaluation/kitti_utils/eval.py` 的 sha256 = `af4079a3beee…`（`@numba.jit(nopython=True)`
   已恢复，§104.28）；启动日志须出现 `USING EVAL TOOLS OF TJ4D DATASET`。依据：81/81 AP key 逐位相等、
   阈值翻转 0、argmax 0（§104.28）；`kitti_eval` **481.3 s → 16.56 s warm（29.1×）**，每 epoch 省 6.6–7.5 min。
3. **必须带 `--deterministic --seed 0`**（2026-11-27 增补；与 AGENTS.md 启动规范第 7 条、训练记录必查第 3 条同源）。

> **Dense-head C0/G 附加源码硬门（2026-10-22 更新）**：数据流全面修复后的当前实验源码基点为
> `a502959a6b1169b0428ec7c4a7e20e139d49bd5c`（tree `817ce3d3351aacc5dd7a73531ea174bdacf9dd63`）。
> 低学习率 C0 及其后续 matched G 必须共用这一基点；旧 `e95971c0166af95b9f94a03c587c59d432af3bde`
> 仅适用于已完成的 4e matched 历史对照，不能与新 calibration 拼接。启动前必须确认实际训练源码与该 commit
> 的代码/评估实现一致；后续纯文档 commit 不改变实验源码基点。C0/G 必须共用基点，并在 runtime receipt/run
> manifest 中记录 commit SHA（及可用的 tree SHA）。使用其他源码 commit 或让 C0/G 分属不同基点，均视为
> matched 配方不合规。

> 已知偏离：`mci_v2_2x4_24e_seed1`（§106）ep1–7 走 legacy 入口 ⇒ 那段 **anomaly ON**；**2026-10-17 06:08 UTC 已从 `epoch_6.pth` 经 runtime 入口（`--detect-anomaly off`）原地续训**（详 §106.2），引用时须标注 ep1–7 / ep7+ 两段代际。

## 未完成事项

- [x] **val 提速 A/B + bs4 逐位验证（2026-11-30 完成，GPU0-3 4卡分片，hz64 epoch_18.pth，2040帧全量）**：A(bs2+EC) 266.6s / B(bs2去EC) 261.6s / C(bs4去EC) 251.6s。**B==A 逐位相同+AP全等(44.1313)** → empty_cache 移除数值安全但提速仅 ~2%（预估 20-35% 证伪，瓶颈不在 allocator）→ 不改，保留防御代码。**C 不逐位且 AP 漂 +0.099(44.2303)** → bs4 判负：不得用于补评入档，审计用途须注明 AP 会漂 ~0.1。证据 `docs/evidence/valbench_abc_20261130/`。**代码侧收口补录（§256.6）**：eval forward 冗余审计（纯只读）三嫌疑全排除——history 帧 posterior mean 为设计语义（rssm_fusion.py:102-109 / R4Det.py:1839-1841）、radar depth history 监督已剪且 precise_depth 推理必需（R4Det.py:1817/1844→1897）、future_write 头显式 train-only（rssm_fusion.py:920）；可回收 <2-3%。剖析（§51.4/§104.28/§256.5）+ 代码审计双线均闭环，剩余提速路线仅异步 val（前置双探针）/快看档/方案A。
- [x] **取证三件归档（2026-11-30 完成，training_runs_full §257）**：①gpu1base 11-20 错配置（gpu1sgcb.py ×8 receipts）事故定案——commit 验证训练时即错，ep16-17 混血，干净三值 Peak-3 43.9598（ep14,11,12）/Best 44.0595@ep14/窗口 43.5654,43.8338（ep12-15 n=4），K16/§227.1/§228 原地加 supersede 指针，不重跑（由 §255 gpu6base_det 取代）；②9 案 config 漂移 commit 取证——4 良性基建 + 3 语义但 0 受影响 epoch + 1 语义边缘（cbm），laca_gpu4「干净」维持（附 ep17 迭代重跑注记），无任何 val 点跨版本；③§209 探针 ckpt 来源核查——receipt sha256+mtime+git 三证确认干净 ep16，+3.0724 维持有效。

### RSSM StageA/StageB 后续尝试方向（2026-12-22，详见 `docs/rssm_stageA_stageB_next_directions_20261222.md`）

> 前置：先完成当前明显候选（StageA v5d-AB 验收与初始化选择、PathC+IGDR 结果、StageB 消费 prior_logstd）；下面两项是收口前仍可解释、可单变量验证的 RSSM 侧候选。每次只改一个变量；正式对照必须同物理卡同协议，或固定同一组三卡并先重跑 baseline。主判据仍是 Peak-3 Mean。

- [ ] **history consumer 门控/归一化候选（StageB 读出，低风险）**：先只读统计现有 PathC 的 `stat_arch_history_gate_abs_mean/max`、`residual_norm`、`s_raw_norm/s_norm_norm`、gate 饱和与 branch-off 反事实；再按单变量比较 `channel_rms` vs `none`/mean-centered RMS/可学习 affine、`gate_activation/gate_scale`，以及把 `prior_logstd` 的 reliability 接入 strict-history gate（绝不引入当前帧 feat）。先 300-iter smoke + 梯度/泄漏探针，再决定是否正式训练；无稳定收益即停。不要与多 horizon 同时改。
- [ ] **多 horizon prior/rollout 监督候选（优先 StageA，工程量较大）**：当前只有 1-step forecast 与当前帧 prior_occ；先做最小成本探针——利用现有 N=3 窗口从 frame0 无观测 open-loop 滚到 frame2（无需未来帧数据），与 teacher-forced/static 对照；探针脚本已落 `tools/probe_within_window_openloop_20261222.py`（CPU py_compile/--help 通过，待 GPU 空闲运行）。若显示价值，再考虑增加 prior-only rollout K=2/3 监督，用未来帧 raw-radar occupancy/velocity/height/RCS 作损失（未来帧只作 target，不进入 encoder/alignment），确认训练数据能取到未来帧后再扩窗到 K=3 并做 horizon 权重/有效帧 mask。先看 rollout h2/h3 是否超过 static/teacher-forced 基线，再看梯度/显存与 StageB AP；h2/h3 无提升则关闭，不接 StageB、不继续堆。BPTT2 的 3 帧 teacher-forced 训练不等价于该开环多步监督（详见方向文档）。

### 论文主线推进（2026-11-04：证据门先于结构）

- [x] **Class-agnostic existence head 18e 臂——终态 FAIL（2026-11-27 结算，§238.6）**：
  §236.6 端到端 objectness 短臂完成。同卡 GPU5 v1-repro 对照：Peak-3 **45.2284（ep14/16/15）**
  vs **45.7505（ep13/15/9）** = **−0.5221**（噪声级），Best 45.3760@ep14 vs 45.9422@ep13，
  ep12–16 44.6611/44.9632 vs 45.1484/45.2530。主门（≥+1.0）FAIL，仅关闭「existence 目标
  单独塑形 RSSM 足够」，不关闭纯 readout / 混合梯度臂。机制归因：`loss_existence` ep2 起
  塌缩至 ~0.00003——存在性目标被 f_cur 平凡解出，RSSM 塑形只被 ep1–2 瞬态梯度检验过；
  与 §235.1（occupancy 被 score 吸收）、§236（frozen 读出负增量）共同说明：**本
  existence bundle 未产生持续 RSSM 梯度或 AP 收益，不能外推为所有存在性目标**。
  逐类：Car +1.41 / Cyc −2.05 / Truck −1.12 / Ped −0.19。
  下一步按 §236.6 顺序转 §237.2 safe-band；若重启存在性线，目标须改为 f_cur 不可导出的量
  （持续/预期 objectness）。详见训练记录 §238.6。

- [x] **存在性分诊探针（A persistence / B anticipation）——B 关闭，A 待端到端检验
  （2026-11-27，§251）**：冻结 v1 LACA+SGCB ep16，1020/2040 帧（<2 fps 触发
  blocks1020 规则），logistic + GroupKFold(5) OOF AUC。A 臂（radar=0 持续子集，
  n=1369，正例率 0.9211）：f_cur 0.8259 / hz 0.7540 / hz+f_cur **0.8378**，两门均
  FAIL（−0.0833 / +0.0119）。B 预注册臂差分 +0.0003 但任务饱和（geom 0.9913，构造
  空地可被坐标分离）；B 敏感性（分布匹配负例，geom 0.5143）hz+f_cur 0.9788 vs
  f_cur 0.9761，差分 **+0.0027** 仍 FAIL。**结论仅限当前冻结 checkpoint 与上述
  读出：B 类目标判负关闭；A 类只说明无既存可读信号，不能关闭端到端训练路线**。
  Analysis 章不得据此宣称机制链完整；下一步转 §237.2 safe-band。勘误：CUDA
  `CUDA_VISIBLE_DEVICES=4` 实际落在物理 GPU5（UUID GPU-31776cd7…），"CUDA 索引 4"
  ≠ 物理卡 4。证据：`docs/evidence/existence_triage_probe_20261127/`。

- [ ] **DL-0 启动前契约**：复用 `DeterministicMotionAlignedLatentFusion`，冻结同结构
  deterministic 对照；先核验共享 tensor 初始化、无效 history/sample mask、重建 loss 与
  KL hook 移除边界。草案不是已运行实验，不直接启动 24e，不干扰现有 GPU5/6/7 队列。

- [ ] **概率职责同结构对照**：契约通过后先 seed0 完整 24e；最终判断至少 seed0/1/2。
  prior/std/sampling/KL 一起移除属于概率包对照，不写成 sampling 单变量；通过才拆分。

- [ ] **全文近邻与独立确认协议**：完成 CRT-Fusion / RCBEVDet++ / CVFusion /
  Sparse4D-Radar / SGDet3D++ 全文及概率 tracking/object-state 近邻检索；审查预训练来源、
  scene-disjoint train development/confirmation 和 VoD 验证方案，避免继续自适应过拟合同一 val。

- [ ] **条件立项对象几何 belief**：仅在概率条件增益成立后预注册任务接地的对象目标与
  训练过的直接 geometry consumer；机制与 AP 双门不过，不叠新模块，不重复失败 ridge carrier。

- [ ] **Box-query corrected 真实 3 帧 smoke**：待 GPU5/6/7 同时满足 used≤1,024MiB、util≤5%
  后运行；不得绕过 guard。当前 NOT_RUN，真实输出 parity、forward 冻结 digest、history/reset
  与投影均未验证。本 smoke 非性能实验、非 seed，Peak-3 / Best Val / 窗口均值中位数均 N/A。

- [ ] **B-b 臂（fusion-only bptt1 + 残差 predictor）代码级削峰后重启**（2026-11-09，§212）：
  实现与 CPU 验收已完成（19/19，快照 `r4det_fusionbptt1_20261109`，预注册
  `docs/fusion_only_bptt1_prereg_20261109.md`）；两次 launch 均 OOM 于首 backward，
  根因=真实容量溢出（峰值 ≈ bufpred+1GB > 可用 23.2GB），allocator 旋钮无解。
  待办：(a) t=2 fusion 前向 checkpoint 化（省 ~0.8-1.4GB）；(b) 备选关闭 t=0→t=1
  predictor 对；削峰后 CPU 回归 + GPU 前 50 iter 双验证再启动。

- [ ] **bufpred §107 补跑探针（悬置）**：epoch_8.pth 在盘，探针未执行（§210.2 门 3），
  零训练单卡即可；用户决定是否执行。

- [ ] **v1 多 seed 复现：seed 42/1234/2026 暂停待补跑**（2026-11-22，用户裁决
  「现在跑没什么意义」）：原队列 `queue_v1_seeds_20261119.sh`（多 seed 循环 +
  babysit/resume 预算 10，快照 `r4det_laca_sgcb_20261105`）已于 11-22 杀停，
  3407 由专用 babysitter `babysit_seed3407_only_20261122.sh`（work_dirs 下，
  同 resume 逻辑）接管跑完。**当前进度**：seed0 为 GPU5 fresh/det=True，Peak-3
  **45.7505（ep13/15/9）**、窗口 **45.1484 / 45.2530**；seed3407 为 GPU5
  resume/det=False，Peak-3 **43.7348（ep14/13/16）**、窗口 **43.0548 / 43.2764**。
  两者同卡但 lineage/deterministic 不同，只能作跨协议条件参照，不能当纯 seed 方差样本。
  **补跑条件**：待 seed3407 窗口与 §229.2 双 seed 交互项结论落地后，由用户
  决定是否需要第三/四个 seed 收窄置信区间；启动方式 = 复制原队列脚本、
  `for SEED in 42 1234 2026`、逐 seed fresh 18e（bs2×GA6，GPU5 串行，
  port 27574 沿用）。三个 seed 全部未开跑（work_dir 均未创建）。

### GP-MSF 与机制验证未完成事项

- [ ] **BalancedPredictiveRSSM v2 的 ep12 机制 probe 缺失（§135）**：ep8 probe 已产出且
  `prior_cal_r2=0.7937`、rival `0.8343`、gap `−0.0407`、win `0.3916`，结论为
  `PRIOR_BELOW_PERSISTENCE`；ep12 probe 未执行，不能把 12e 筛选 run 记为机制 PASS。

- [ ] **MCI-Pred 的 ep8/ep16 G2 机制 probe 缺失（§136）**：当前没有对应 JSON，故 AP 曲线虽可比较，
  机制 verdict 仍为 `UNRESOLVED`，不得写 PASS；需补同 checkpoint/同协议的 prior calibration、
  posterior-now 与 prediction 检查后再裁决。

- [ ] **时序信用分配阶梯未立项（§104.32）**：① BPTT3 满窗口 → ② 状态跨 step 携带
  （真流式 TBPTT）→ ③ 4 帧全监督。机制验收须含 prior-only rollout / h·z 干预；现役 run 不得热改。

- [ ] **重设计 readout 后重训（§104.37/§104.38）**：Case B（head 依赖 residual 绝对幅度）+
  公共图是功能载体 ⇒ 先重设计 readout；h/z 降维（256→64）与 `seq_len=8` 后置。
  §107.8 已判 arm P 负结果归档，剩臂 R 为主攻，设计细化见「方法探索 / readout 重设计与预测监督双臂」。

- [ ] **GP-MSF bs4/BPTT0 短更新 AP 与单变量 BS4/BPTT0 归因（§104.15）**：ep5 Overall
  3D moderate `7.4085`，原 ep4 `37.1528`，该 run 已受控停止；需同协议 B0 对照与可回放证据。

- [ ] **重启后必办**：同起点、同协议 B0 对照；bs4/active/BPTT0 单变量探针需在健康 legacy
  entrypoint 上重跑。

- [ ] **GPU-4 例外留痕**（§104.20.10）：后续仍严格执行「尽量只用 5/6/7」；当前 GPU4 是用户指定的
  12e 单卡筛选例外，需在正式引用时保留这一资源差异。

### 训练效率

1. [ ] **validation 提速**：优先评估 `workers_per_gpu 2→4` 与 IoU 后处理并行化；保持 `evaluation.interval=1`，避免漏掉 Peak-3 候选 epoch。历史实测与已否决路线见文末归档。

2. [ ] **burn-in 帧跳过 RSSM decoder/output_proj/KL（未执行；零风险，≈2.4%）**：burn-in 帧只需把 h/z 递推下去，`rssm_history_losses is None and detach_state=True` 时 decoder/output_proj/KL 三个返回值必然被丢（`R4Det.py:1018-1060` 调用点、`1557-1565` burn-in 循环）⇒ 给 fusion forward 加显式 skip 开关，只在这条路径跳过。
   - 依据（§104.25.E.3）：单次 RSSM 前向（no_grad）**56.6 ms** 中 decoder 4.5 + output_proj 2.2 + kl_loss 7.1 = **13.8 ms（24%）**；BPTT0 三个 burn-in 帧 ⇒ ≈41 ms/iter ≈ **1.3 min/epoch（2.4%）**；arm A（BPTT1）只剩两个 burn-in 帧 ⇒ ≈1.7%（折叠帧 t2 的 recon/KL 被 history loss 用掉，不能跳）。
   - 边界：**只跳过 burn-in 计算，不得以此删 decoder/recon 支路**——recon 仅占总 loss ≈0.18%，但主线从未做 recon-off 全 val AP 消融（§105 第 5 条），且 §25 KL0 三 seed 均值 −1.05 ⇒ 删支路属未证机制变更。
   - 验收：开关在 `detach_state=False`/带 history-loss 路径上必须不生效（或直接 raise）；先证明 h/z 数值与 AP 口径不受影响再进队列；现役 arm A 禁热改。

3. [ ] **7 帧 clip 复用观测特征（未执行；观测前向段上限 16/7≈2.29×）**：现役 `seq_len=4`、stride 1 滑窗 ⇒ 同一物理帧最多被 4 个样本各跑一遍完整观测前向（ResNet50 + depth + LSS + radar + RCFusion/GP-MSF）；改成 7 帧 clip（覆盖 0-3/1-4/2-5/3-6 四个监督窗）复用重叠帧观测特征 ⇒ **16 次逐帧前向 → 7 次**。
   - 已否掉的路（§104.25.F）：**跨样本缓存不可行**——`__getitem__` 每次重新 `random.randint` 播种，同一 idx 不同次访问的 `ida_aug/bda` 不同，没有稳定缓存键。
   - 剩余两条路：① 先做同样本内 4→1 合并 backbone 调用（估 3–8%，需逐帧 img/bda 逐位等价验证）；② 再评估改 sampler 做 7 帧 clip 复用（协议变更）。
   - 口径与风险：2.29× **只是观测前向段倍率**，不是端到端（前向占单步 76%，且 RSSM 在每个窗口内仍要重跑）；train 模式 BN 依赖 batch 组成 ⇒ 合并/复用会改数值，必须先过逐位或 AP 等价验收（§104.25.G#6，风险中高）；现役 bs2+GA2 下"每 rank 每 optimizer step 16 次观测前向"计数不变（§104.32.5）。
   - 背景：§104.25.F、§104.32.5；同一杠杆的激进端是 §104.32 方案 B（状态跨 step 携带，前向 ~1×，但改时序语义）。改动须在新 run 预登记后生效，不得热改现役 arm A。

### 方法探索

- [ ] **下一项：两阶段 bias-free RSSM residual（待预注册）**：冻结 §179 Q-only
  读出，只训练零初始化且无最终 bias 的 `rssm_quality_proj`，避免当前联合训练及
  重复 `conv_iou.bias` 对局部 Q 的干扰；仍用 real/zero/shift 与 Q-only 加法控制，
  必须超过 Q-only 且守住 Ped/Cyc/2D。不得先扫 hidden size、学习率或 epoch。

### 结构级候选池（2026-10-13 核验；训练记录 §89/§90）

- [ ] **方向 1：几何约束、多尺度 deformable cross-modal fusion（优先）**
  - **完整方案状态：设计论证（§91）、CPU 数学/训练集几何核验（§91）、首版实现 + CPU 接线门禁 10/10（§95）、
    真实管线接线 + 排队审查/硬门修复 + CPU 回归（2026-10-13，§97/§98）均已完成；两臂450iter已完成，GPU S0资源硬门FAIL（6.7145×），正式训练与 AP 仍待完成。**
    **2026-10-13 首次冒烟诊断（§99）：确诊 query/channel 轴混排；原 chunk 等价测试被零残差遮蔽。此前 CPU PASS 不代表完整空间接线正确。**
    **2026-10-13 修复（§100）：两方向消息合并已按 `permute(0,1,3,2)` 写回源码；新增 T11 非零残差 chunk 等价、T12 直接消息+梯度、
    T13 空间 impulse 与 1 项 pytest 回归，均通过「先红后绿」有齿证明。CPU 门禁 **13/13**、wiring **11**/queue **27**（合跑 38 passed）。
    修复未上 GPU：§99 的 6.7145×/1.0544× 属错排旧实现，须在新 attempt 重拆成本并重跑 S0；错排 `iter_450.pth` 禁用。**
    **2026-10-13 修复确认与正式启动（§102/§103）：head 向量化完成且 golden 逐位等价（输出 max|Δ|=0，梯度 8.94e-08）；
    真实 train/val preflight PASS（16/16，§103.7核对原始JSON纠正）；用户指令「确认全部修复正确以后直接开始正式训练」⇒ 16:43 UTC 在 GPU 5/6/7
    直接启动正式 24e（DDP3 seed0，pgid 3551130，`phase.json` 冻结 832 源文件）。**资源门未过**：in-situ ≈5.05 s/iter
    ⇒ ≈3.26×（B0 1.550530），显存 17,900 MiB ⇒ ≈1.055×，已如实记录、未伪造 S0 通过；错排期间的旧 S0 数字禁止混用。**
    详见 `docs/geometry_multiscale_fusion_design_20261013.md`（GP-MSF：共享米制地址、原生 image/radar 多尺度配对取证、null+camera fallback、基线保持残差）；首轮保留现有 RSSM/head。
    实现 `mmdet3d/models/fusion_layers/geometry_multiscale_fusion.py`（新增 0.1777 M 参数，step-0 与基线逐位一致），门禁 `me_rssm/sanity/gpmsf_cpu_checks.py`（10/10；§100 修复后 **13/13**）；
    arm config `me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf.py`（差异键恰为 `['RCFusion']`），
    `R4Det.py` 已在融合调用点按 `accepts_geometry_sources` 传 `geo`（原生雷达三层在 SECONDFPN 前缓存），
    单测 `me_rssm/sanity/test_gpmsf_wiring.py` 7/7（§98 增至 10，§100 增至 **11 passed**；连 queue 27 项合跑 **38 passed**）；预登记 `docs/gpmsf_prereg_20261013.md` 已冻结。
  - **已完成里程碑（2026-10-13~14）：首版实现/GPU 冒烟诊断/消息轴修复/成本拆分/head 向量化/正式启动/快训入口/异常配对/S1 候选压缩/BPTT1-vs-BPTT0 探针等，已迁入文末归档。**
  - [ ] **快训实测/安全续训与资源闭环（§103.9）**：完整checkpoint落盘后受控切换；
    真实N4/DDP两臂anomaly on/off诊断，后续off配对450iter S0、整步提速/显存/恢复证明；
    原1.20×资源门未豁免；必要时depth双通道采样合并、chunk外复用等价优化。不得把工具就绪写成已提速。
  - **已尝试且失败的相关项**：恢复预训练 `Cross_Modal_Fusion`（§40，至 ep16，成熟门 FAIL，Car/Ped 回退）。
    源码 `mmdet3d/models/necks/BEVCross_modal_attention.py:13–50` 实际是两路 avg/max 空间掩码互乘后 concat+conv，
    **不是**几何约束、多尺度可变形跨模态采样；不能只恢复它再称新方案，也不能据此否定完整候选。
  - **已有基础/历史排队记录**：同文件有 `Virtual_pts_BEV_Warp`、`RadarBEVFusionWithDCN`；
    DCN+SE 堆叠不等同完整方案。F1 已实现但**已让位**：2026-10-13 用户指令「替换当前训练队列的 F1，在当前训练结束后直接接上」，
    GP-MSF 队列 `me_rssm/sanity/queue_gpmsf.sh` 曾 armed（§97），2026-10-13 15:02前因S0资源硬门自行退出，24e未开（§99.6）；
    F1 仍是 ConcatConv+雷达可靠性门，实现与预登记保留、可随时重排。
  - [ ] **补外部watchdog fail-closed与结束闭环**：区分ready未到轮(code3)和证据错误(code1)，报告失败不许DONE；
    记录trainer真实exit0、源hash、epoch24与完整24轮val成功。不能热改冻结研究Python或误杀trainer；另须明确资源例外。
  - **旧bs2 BPTT0配对S0排程被用户新指令取代（§104.14）**：未运行、未通过，不记完成。
  - [ ] **bs4/BPTT0异常归因与重启门（§104.15）**：ep5严重退化已停，不自动完成ep5–24；记录显存/吞吐/数值、完整曲线、**Peak-3 Mean / Best Val / ep12–16 mean+median**及逐类/机制诊断；另补同协议B0。
  - **旧S0后续计划（已被§104.14覆盖）**：S0 通过后，从旧 `epoch_4.pth` 以 `--resume-from` 另开 work-dir 续训 ep5–24；该续训跨越 BPTT1+anomaly-on → BPTT0+anomaly-off 协议边界，不能与旧段合并成严格单配方 AP 结论。必须另补 BPTT0 B0 完整对照。
  - **后续优化候选（S0 未通过才执行）**：在 **S1 候选压缩**（只对有效 (view,candidate) 取证；数学精确等价、
    但放弃逐位相同、需新等价契约）、**S2 逐头 GEMM 合并**（§102 已证有退化风险）、**S3 减 DtoD/memset**、
    **S4 重审候选基数**（k/n_h/level 稠密组合 = 语义变更，须预登记）之间选择；**不得**缩 N4、砍尺度、删 fallback。
    旧 BPTT1 主线配置保持不变，禁止直接放宽旧 verdict 的单变量契约。

- [ ] **方向 2：对象 query 驱动的多模态检测器（与方向 4 二选一）**
  - **2026-10-18 文献/设计已完成（§114）**：见 `docs/box_query_geometry_design_20261018.md`；收敛为已有 proposal 初始化显式 box query、多高度图像/原始 radar 重新取证。与方向4合成一个候选，不重复立两套检测器。
  - [~] **原image-v1目标策略单变量短筛（暂停，未完成）**：该隔离消融未实施；§122的新多假设/质量头不是这项单变量测试，不能替代勾选。现有冻结原型停止叠加与阈值搜索。
  - [ ] **独立source/未见数据确认与论文机制**：双新reader seed稳定性已完成（§123），但完整source seed/未见数据仍未确认；下一阶段先审计训练期真实pre-NMS候选能否补足高分可修复teacher，再立真实3D质量监督的单变量试验。RSSM机制贡献未完成，禁止把固定类路由组合当新RSSM检测器成果或直接启动长训。
  - **状态：收敛的冻结几何观测器已接入；正式全数据/迁移/对象级RSSM创新仍未完成。** 不把Car/Truck冻结原型说成全类别联合训练新检测器。
  - **可复用基础**：`mmdet3d/models/sparsebev/sparsebev_rc.py` 已有 `SparseBEV_rc`；
    `sparsebev_transformer_rc.py:395–457` 已按 query box/offset 生成采样点，读取多尺度图像与 radar BEV。
    代码存在不代表当前 TJ4D 配方可直接运行；本次未发现 `configs/` 内该 detector 的引用。
  - **与既有实验边界**：A/A2 的 z-only 辅助头与 logits residual（§71–§75）不是 query detector；A2-R 补训不计作本方向。
  - **下一步**：先核验旧 SparseBEV 代码的接口/坐标/数据兼容，再决定复用或局部改写；保留无雷达对象的图像候选。
    消融 BEV-only vs 原图+雷达取证、单次 vs 迭代采样；不同时替换 RSSM。

- [ ] **方向 3：联合 depth-height / 局部 sparse 3D 观测表示**
  - **状态：雷达辅助 depth 等基础代码已有；完整联合深度—高度方案待实现，未发现对应训练归档。**
  - **已存在/已训练的相关项**：`GeometryDepth_Net.py:359–367` 已有 `use_radar_depth` 聚合路径；
    FG-FULL/no2d 继承前景相对深度监督（§46/§47），不能再称“第一次加深度监督”。
    当前主线仍在 camera lifting 后取高度均值（`R4Det.py:829–830`），完整保高方案未接入。
  - **边界**：仅开 `use_radar_depth`、加已有 depth loss 或伪复制高度维不等于联合 3D 表示。
  - **下一步**：设计真实高度切片/局部 3D volume、多深度假设与雷达几何锚；
    对照原 lifting、depth-only、height-only、联合方案，并报 3D/BEV AP 与几何误差。

- [ ] **方向 4：全类别、端到端的多模态 3D RoI 二阶段取证（与方向 2 二选一）**
  - **完整方案状态：全类别/端到端联合训练版本仍待验证。** 与方向2合并的第一阶段冻结Car/Truck几何观测器已实现/预登记/通过CPU检查（§115），真实GPU与AP门待执行；不是本条全类别class/box联合版本已完成。
  - **已尝试的相关项**：FG-FULL 已训练 2D RPN/RoI+IGDR（§46/§47）；当前 no2d_igdr 明确关闭，
    **恢复它不是新 3D RoI 方法**。§29–§39 的 Ped-only refinement/CenterHead/尺寸先验/0.16 m 支线已归档且未通过。
  - **必须有的区别**：所有类别、原始多模态重采样、联合训练；不是冻结主干、detach 旧 BEV 后再接 Ped 专用 residual。
  - **下一步**：先确保 coarse proposals 的召回空间，再对照 BEV-only refinement、原图/雷达取证、冻结/联合训练；
    一级完全漏检不能归功于二级“可修复”。

- [ ] **方向 5：对象中心、几何接地 RSSM，状态直接生成检测**
  - **状态：此前已提出 B/D，完整对象状态方案未实现/未正式训练；本轮是深化，不是新增首次提案。**
    原出处：`docs/rssm_paper_directions_20261008.md` 候选 B（§3）/D（§5）。
  - **已尝试且失败的相关项**：旧“路线 C：Object-Centric Latent Supervision”（§59–§61）是
    dense correction 上的类别 heatmap 辅助监督，推理丢弃辅助头；ep12 AP 止损。
    **它不是每对象独立 `(h_i,z_i)`/跨帧身份/对象状态直接检测**，也不能把同一 heatmap 头再包装成对象 RSSM。
    全图低维未来目标（§50–§58）、A/A2 语义 residual（§71–§75）也已试；A2-R 已补完成熟窗口并关闭（§88.1），不等于本方向已启动。
  - **下一步**：接已验证的方向 2/4 对象观测器，建立对象 birth/关联、几何 prior、局部 posterior 与直接 class/box 读出；
    对象未来监督仍须可靠对应，不假定 TJ4D 有真实 ego pose。
    消融同容量 object-GRU/no-z、无时序、单/多假设，z 干预须检查实际预测和 AP。

- [ ] **方向 6：雷达点—局部区域层级编码，重写早期观测聚合**
  - **状态：现有 pillar/scatter 与物理证据基础已有；完整局部关系/图像引导编码待实现，未发现对应训练归档。**
  - **已尝试/已有的相关项**：§38 已做冻结 Ped 0.16 m radar 高分辨率支线且未过门；
    `me_rssm/radar_motion_chain.py` 已有原始 Doppler 统计旁路，MAI/MCI/DC 系列已归档（§62–§69）。
    旁路/门控不是早期 point-to-region 表示重写；仅换 scatter 或重新开 Ped high-res 不计作本方向。
  - **下一步**：保持点级几何，在粗 BEV 前建立多尺度局部区域交互；对照同容量 encoder、去 image guidance。
    先按已核验通道使用 SNR/速度，速度需 ego-correct（§77），不能假定配置中有 RCS；按类/稀疏组报告收益。

- [ ] **条件方向 7：对象/几何级 teacher-student 蒸馏（后置）**
  - **状态：通用蒸馏基础代码已有；本候选未接入当前 R4Det/RSSM，未发现对应训练归档。**
  - **已有基础**：`mmdet3d/apis/train_distill.py`、`epoch_based_runner_distill.py` 与 `models/losses/pkd_loss.py`；
    它们不证明已具备可用强 teacher，更不证明对象/几何级蒸馏已成功。
  - **启动前提仍未核实**：train-only LiDAR 或确实更强的 teacher 可用性；监督/额外模态需单列，严禁 val/test 泄漏。
  - **下一步**：条件成立才设计对象对应与几何蒸馏；对照无蒸馏、仅 feature、对象/几何蒸馏，不作为单独 RSSM 创新。

- [ ] **选择一个结构候选后另写预登记**：推荐先方向 1，随后方向 2/4 二选一，成功对象观测器再接方向 5；
  方向 3/6 是独立备选，方向 7 条件后置。新方法可由必要模块共同构成，但不一次堆七项、不偷改无关训练配方。
  ep6 仅排雷；性能以 **Peak-3 Mean 为主判据**，同时记录 Best Val 与 ep12–16 mean/median，保留完整逐轮/逐类曲线；只与同物理卡、同协议 run 比较，成功后做多 seed。
  新架构若需更长预算，双方训练前共同定窗口/日程；本条不覆盖既有审批、冻结门或训练队列。

### readout 重设计与预测监督双臂（2026-10-16 立项记录，依据 §104.37/§104.38/§105 审计）

- [ ] **臂 R：readout 重设计 —— RMS 去耦合残差读出**
  - **状态：设计完成（2026-10-16），未实现。**
  - **依据**：§104.38 Case B 实测（α=0.5 → −7.87 AP 无平台、β=1 公共图扣除崩至 2.7368 < 残差清零 2.9495）；
    §104.37.5 残差 7.91× raw 且 85.6% 样本无关公共图；「进行中」既有结论「先重设计 readout，降维与 seq_len 后置」。
    根因链：`output_proj` Xavier 非零初始化（`rssm_fusion.py:265-269`，防门控冷启动）+ 加法读出无幅度上界
    ⇒ z 以自由量级进入 head 输入并被绑定为绝对幅度契约。
  - **改动**：`MotionAlignedRSSMFusion` 派生新类，仅改 forward 末两行：
    `output = feat + res_scale · (r / rms(r))`（逐样本全图 RMS）；`output_proj` 保持 3×3 Xavier **不零初始化**
    （归一化只除幅度不除方向，z 的空间模式从 step 1 全强度进 head，同时幅度钉在 `res_scale` 上）；
    `res_scale` 可学习标量，初始化使初始 residual/raw ≈ 0.3（raw RMS 实测 0.164 ⇒ init ≈ 0.05）。
    config 差异键仅 `temporal_fusion.type` + readout 两键。**不做**：零初始化（冷启动有案底）、
    纯 concat 不归一化（conv 后幅度仍自由）、冻结权重上推理期改（§104.38 已证必崩，必须重训）。
  - **验收门（重训后冻结 ckpt 重跑 §104.37/38 电池）**：① α 扫描出现平台（α=0.5 与 1.0 的 Δ 在噪声内）＝Case B 解除（核心门）；
    ② β=1 扣除不再崩至 direct baseline 以下；③ `‖residual‖/‖raw‖ ≈ res_scale` 有界、specific_frac 从 0.144 显著上升；
    ④ AP 门（诚实版）：机制门过 **且** 同协议 12e Peak-3 自比 ≥ 基线 −0.5 算 GO；掉幅 >1 即否决本方向并做机制归因，Best Val 与 ep12–16 窗口只作辅助。
  - **风险留痕（先记，防事后合理化）**：当前契约运行点近最优（α 单峰）⇒ 机制门通过≠AP 提升；归一化使
    `output_proj` 权重尺度不变，AdamW wd=0.01 下有效 lr 动力学改变；`res_scale` 若训练中被推回大量级
    ＝「head 确需强时序项」的负结果证据，须如实记录并转入臂 P 主攻 z 内容。

- [ ] **两臂共同排程约束**：均为单变量；单卡（GPU 4，按 §104.20.10 例外流程留痕）做冒烟 + 12e 机制筛查，
    `cumulative_iters` 2→6 保持等效 batch 12、lr 不动；**bs4 崩塌前科（§104.15）⇒ 单卡/3 卡口径严禁混比**，
    AP 结论只能出在 3 卡正式协议（bs2×GA2×3）；单卡 12e 仅用于机制门与单卡内部自比（自比需同协议单卡基线，2×34h）。
    两臂各自过门后，才谈合并与 24e×3seed；任一臂否决票均按负结果归档，不回滚堆叠。

### 其他研究与工具待办

- [ ] **分类读出独立分支（§7 分叉 (a)）未立项**：A2 两臂 ep6 机制门均 NOT ALL PASS 后未继续该分支；
  若要做，须先补预登记（唯一变量、门槛、采样契约、早期门与成熟门分离）。
  禁权重/KL/增益扫描、禁 ep24 抢救、禁 DC 家族继续叠层。

- [ ] **C1 后续未跑（§80/§87）**：C1-D 确定性对照、多 seed 配对、z 排他因果实验（C1 本体已 FAIL 归档）。

- [ ] **被剪臂补训未排程（§82.4）**：A 父对照、A2-S 各一次成熟窗口尚未排程；待 A2-R 成熟窗口结果决定是否值得 ~10h/臂。

- [ ] **早停检验（可选，§81.5）**：若要检验早停本身，需另立训练时长验证臂；未立项。

- [ ] **z/AP 预测级归因待补（§94/§96，GPU 执行未排程）**：四臂 runner 已完成（reference / identity / residual_off / 当前帧 prior_only），11 条 CPU 单测、真实 val batch/ep6 checkpoint/head 预检通过；`me_rssm/sanity/paired_z_prediction.py` 保存真实 AP、部署 top-k 候选与隔离指纹，执行与判定契约见 `docs/rssm_z_evidence_contract_20261013.md`。
  - **2026-10-15 更新（§104.37）**：同义四臂已在**独立 runner**上拿到真实全 val AP —— reference 42.2445 / identity 42.2445（bit-exact）/ residual_off≡`direct_only` **2.9495** / 当前帧 `prior_only` **33.0085**，并附 `zero_z` 2.7108、`shuffle_z` 28.5298 与特征层配对 L2；因此本条目**剩余的独立价值仅为 contract 指定的 top-k 候选隔离证据**（`paired_z_prediction.py`），AP 层证据不必再重复跑。注意 §104.37 的 `direct_only` 会让 AP 崩到 ~3（残差清零＝分布外），不能当作「移除 z 后仍有 x AP」的证据。
  - **2026-10-15 更新（§104.38，同族推理期干预 + 一次评估口径事故）**：本节同族干预已把「残差量级」做成功能证据 —— residual scale α 单峰（α=0.75 仅 −0.20，α≤0.5 立刻 −7.87/−19.97/−39.30）、common-mode 扣除不可用（β=1 → 2.7368，比残差清零 2.9495 更差），⇒ **Case B + readout 需重设计**。同时发现并修掉：早期探针把 `use_old_version()` 放在 `main()` 里，晚于 mmdet3d bbox 模块 **import 时**的 flag 快照 ⇒ evaluator 静默降级（reference in-run 39.5118 vs canonical 42.2445，Truck 21.5506 vs 28.9104，而 prediction SHA 逐位不变，只看 SHA 会漏判）。**规约：该谱系任何探针的 `use_old_version()` 必须早于任何 mmdet3d import，并把 legacy flags 写进 report + fail-fast 校验；跨口径绝对 AP 不得混用**（§104.38.3 / §104.38.10）。本节口径修正说明：`paired_z_prediction.py` 路线若重启，同样受此规约约束。
  - 未完成：真实管线 GPU 冒烟、ep6/预登记 ep16 full-val、TP/FP/IoU/PR 分解、同容量确定性配对训练。工具就绪不等于归因完成；direct residual off 不等于移除 z 全路径，prior_only 也不等于无当前观测；随机必要性仍需匹配训练。
  - 排程建议（§96 当时）：A2-R 正常完成后先诊断、F1 后置；当时未调整原 F1 队列，未自动启动诊断。
    **后续状态（2026-10-13 10:12 UTC，§97）**：按用户指令已把等待中的 F1 队列替换为 GP-MSF
    （`me_rssm/sanity/queue_gpmsf.sh` armed），A2-R 结束后自动启动的是 GP-MSF 单测/冒烟/训练，**不再会启动 F1**；
    本 z 工具链仍未被自动排程。

- [ ] **z_t 失效总目标未解决**：冻结诊断（§49）已完成；18e 对照、低维瓶颈、路线 A/B/C、MAI、MCI、DC 系列
  均已归档（见文末「一、历史实验归档」）。**2026-10-13 状态复核（§93）：A2-R ep6 机制门未全过；ep11 iter350 的 KL 元素 clamped 99.54%，只代表局部元素梯度，多 seed/成熟 z 因果与 KL 改造仍未闭环。**尚存三条后置设计项（原文保留）：
  - ④ KL 口径改动**仍后置**：待结构有效性过 ep6 门控后再做 stop-gradient 拆分（`L_dyn=KL(sg(q)||p)`、`L_rep=KL(q||sg(p))`，建议 `beta_dyn=1.0`、`beta_rep=0.1`）与按 cell 聚合的 free-bits（沿 channel 求和后 ~1.0 nat/cell，先固定不退火）。**不要在缺重建项时单独调 free-bits。**
  - 低维 bottleneck 与排他未来任务这两个设计方向**尚未被证伪**；本轮证伪的是「在无重建锚定 + prior 脱离 `h_t` 的前提下使用它们」。标准 RSSM 的四条关键要素（prior 依赖 `h_t`、观测似然/重建项、KL balancing、输出吃 `(h_t,z_t)`）与逐条对照见第 50.6.7 节。
  - categorical/unimix 放在上述步骤之后验证，只在低维 z 仍表现出多峰/离散切换表达不足时再引入；不要直接把逐像素 256ch Gaussian 全量替换成 categorical。

- [ ] **RSSM 机制审计（§105，2026-10-16）遗留的决定性实验**：CPU 只读审计已完成
  （`tools/probe_rssm_claims.py` + `docs/rssm_claims_audit_20261016.md` + 两份 JSON）：部署确定性、
  训练真采样（σ_q≈0.119，≈ z 逐元素 RMS 的 27–34%）、主线无未来预测目标、prior 稳态
  99.81% 元素零 KL 梯度、recon 占总 loss ≈0.18%（ep24）。以下三项**未跑**：
  ① **主线 recon-off / recon 权重单变量全 val AP**——唯一能直接判定「decoder 是否贡献」的实验（需 GPU 窗口）；
  ② **匹配容量三臂对照** {完整 RSSM} × {posterior+noise} × {deterministic}（同卡同协议多 seed，Peak-3 为主判据，ep12–16 只作稳定性），
  回答「随机件可否被替换」（§21/§25 目前只有单 seed/不稳定证据）；
  ③ 若仍要保留「预测 / world model」叙事，需先给 prior 定义并训练真实未来预测目标，再复测 prior_only AP。
  注：§104.37 已提供 prior_only 的 AP 层证据（42.2445→33.0085），无需重跑推理期四臂。
  **2026-10-16 更新（§107，实验 1 已跑完）**：③ 的前半句现在有了定量答案——冻结 ep16 上做样本外预报对照,
  prior 在 h=1/h=2 两个视界上都**输给**平凡 persistence（cal_r2 0.4917 vs 0.5553、0.2529 vs 0.3106,
  逐元素胜率 0.439/0.454 < 0.5），同帧 0.9028 的高分只来自与 posterior 共享 h_t。
  ⇒ **「预测 / world model」叙事当前不成立**。
  **2026-10-17 更新（§107.8，arm A ep18 复测）**：最强单变量格（BPTT1+GP-MSF）上 prior next_frame
  cal_r2=0.5134 < posterior_now 0.5925（win 0.437）、two_step 0.3065 < 0.3756（win 0.454）⇒
  **臂 P 的 go/no-go 闸 FAIL，判负归档**（在现役 RSSM 上给 prior 加预测监督救不活它）。
  prior_only 的复测前提（先让 prior 具备预测能力）现在没有候选路径；若仍要"预测 / world model"叙事，
  需先改 prior 的结构定义与训练目标（§105-③ 的"真实未来预测目标"要重做，不是在死 prior 上贴监督），
  或走 Option A（裁掉 prior/KL/decoder，改 deterministic 或 posterior+noise）并先对齐 §105-② 的匹配容量三臂对照。
  ①②仍未跑。

- [ ] **DreamerV3 BlockGRU scaling 与超参数用法探索**：未开始。官方尺寸基线已核对并记录于 `training_runs_full.md` §104.35：输入图像 64×64（多数环境）/96×96（Atari、procgen），编码器 4 级 conv+2×2 max-pool ⇒ ÷16（96→6×6、64→4×4）后 flatten；默认档 `h_t=(B,8192)`、`z_t=(B,32,64)` 展平 2048、`feat=(B,10240)`；现役空间 RSSM 为 `(B,256,248,216)`，约 2680× —— 两者不是同一类状态，scaling 探索必须以这个差异为前提。

- [ ] **ep6 报告器跨窗口基线展示与泛用 A 提示清理**：现有输出仍旁列成熟基线，不可用于早期性能排名；未改代码。

- [ ] **M4 门槛基数 landmine 去留需拍板**：把 M4 门槛基数 `chance_1_over_c` 渲染进共用 M4 块 ⇒
  会打破 A 的 §72 逐字节一致性（需连同 A 归档一起改）；或维持现状只留记录。未改代码、未改门槛。

- [ ] **bnmode 探针 landmine（记录，未改探针）**：`probe_semA_bnmode.py` 的
  `eval_reproduces_frozen_gate.reproduces` 比的是 A 的冻结常数（0.1167 / 0.0833），故对 A2-S/A2-R 恒为 `False`；
  正确自检是 `eval_running_stats` 与本臂 `semreadout_ep6_gate.json` 的 M1 逐位比较
  （A2-S 0.1458/0.1042 ✓、A2-R 0.0712/0.1292 ✓，§74.11）。若将来要渲染它，须先改成按臂比对。

- [ ] **队列控制与 F1 S0 窄修（§85，仅记录待办，尚未执行）**：S0 不能用隐藏层初始非零冒充 gate 已学习，
  需排除 Inf/缺失 loss 字段；GPU 等待超时不得放行；ep6 FAIL 须按预登记停并复查，早期窗口双方须完整；
  A2-R 异常/报告失败不能写成功 DONE，停训限定自有进程组并确认 ep16 val/权重/完整窗口；
  C1 报告须等五条 val 而非只等 epoch16 权重。改动用版本化脚本安全替换，禁止原地编辑正在执行的 bash；
  不新增机制否决、不重排训练。

- [ ] **方法成功验收（追踪项）**：zt 修复、z 排他性/同容量确定性对照、四类成熟稳定提升、匹配消融、多 seed。
  C 最小臂已实测（FAIL，§86/§87）；B/D 尚未正式验证；匹配消融与多 seed 均未做。

### 方向 5：OCGR 候选框条件化几何精修（2026-10-17–18，dense v1 已完成并止损）

- [ ] **后续机制验证（不直接上 Transformer）**：先在同一 checkpoint 上保持分支启用，做逐候选 residual 方向/幅度与定位误差、score、range、类别的可分离性诊断；只有发现可分离的有害修正，才预登记并训练 candidate-positive/quality gate 的 matched on/off 对照。若要检验原始 OCGR 的训练期净作用，必须跑 matched train-time ablation，不能再次用 inference-off 代替。现有同 seed 训练期 ep14 证据仍为 baseline `40.3853` vs OCGR `38.8429`（`−1.5424 AP`，n=1）。

### 预测路线条件项（WM-3–WM-5；WM-0–WM-2 已归档）

- [ ] **WM-3 prior-only 多步 rollout（条件排队，当前无合格胜者）**：WM-0/1/2 已按 §188–§193 完成，但未产生可进入 WM-3 的 PASS 胜者；若后续重立合格单步臂，再从 `mu_p` 连续生成 h=1/2/3，禁止未来观测泄漏，报告逐 horizon R²/win、塌缩率与 AP 保护门。

- [ ] **WM-4 prior 实际消费者（条件排队）**：定义缺失观测、遮挡、延迟补偿、未来帧或候选运动中的至少一个真实使用场景；普通全观测当前帧 AP 只作保护门，不能单独作为预测能力验收。

- [ ] **WM-5 Dreamer-faithful carrier bundle（条件/高成本，当前条件不满足）**：仅当 WM-2/WM-3 有 PASS/PARTIAL⁺ 时，作为一个完整语义包测试 categorical+unimix、action、8–16 帧窗口、full BPTT 与每步 latent loss；不拆成孤立超参网格。

### 训练宿主同步批量化提速（2026-11-24 立项 → 2026-11-30 GPU smoke 证伪收口）

- [x] **mmdet `_parse_losses` 单次同步版 + NaN 守门合并同步：判负收口（2026-11-30，§260，原文误编号 §258 已勘误）**。50-iter GPU 双臂 smoke（同批 50 batch、U=上游逐 key `.item()` / F=fused 单次 D2H，LACA+SGCB config，GPU6 UUID 锁卡）：**提速为零**（U 2.457 vs F 2.460 s/iter，−0.1%；预期 5-15% 证伪）——`.item()` 硬同步开销被前向计算流水线完全掩盖，与 val A/B（EC 预估 20-35%→实测 2%）同构。**bit-equality 契约在本模型不可测**：iter0 逐位相等、iter1 起 eps 级发散、50 步后权重差 1e-7；U-vs-U 双跑同型发散 ⇒ 根因 = voxel encoder scatter backward 的 atomicAdd 环境级非确定性（cudnn.deterministic 不覆盖），fused 无罪（`--deterministic` 语义仅 cudnn/cublas 级，run 间本就非逐位复现，与「多次运行取最好」口径自洽）。**处置：不改发射路径**，fused 实现留在快照中不启用（对不选它的 config 零影响）。证据 `docs/evidence/sync_smoke_20261130/`（result.json / result_uvu.json / smoke 脚本）；排障链：多进程 worker 被宿主内存压力杀（ancdata）→ mmseg persistent_workers 强制 → meta_info 注入 → use_deterministic_algorithms 断言伪影 → 包装层分发。
  - [x] ~~50-iter bit-equality 冒烟~~（已做，结论如上：逐位契约不可测，改为 eps 带验证）
  - [x] 红线检查：NaN 检查频率/对象/跳步语义未变（fused 版语义等价由 T1-T5 CPU 测试保证）
  - [x] 口径注记：不启用，无口径变化。

- [ ] **方案 A：历史帧冻结 backbone 批量化（2026-11-24 立项，略微语义变更、可证明）**：实测 `R4Det.forward_train`（`R4Det.py:2050`）把 burn-in 历史帧逐帧送 `extract_feat`（3 次独立 bs2 no_grad 前向），而 `freeze_images=True` 使主干为纯前向特征器——可拼接为单次 bs4/bs6 前向。语义变化仅来自 cuDNN 按 batch 选算法（~1e-7 舍入差）；双验收：N-batch 双跑 max|Δfeat| + 12e screen ΔAP。预期 3-7% iter。工程注意 `extract_feat` 与 is_valid_mask/radar_depth 的逐帧配对。落地时机=当前预登记臂全部结束后，重跑 base screen 重锚定。

- [ ] **方案 B：冻结 backbone 前向 bf16（预登记 screen 认证制，非免费重构）**：主干+neck 冻结（BN eval）可 autocast bf16，预期 15-25% iter（主干为最大单项）。特征差 ~1e-3，无法解析证明，必须预登记 12e screen + ΔAP<0.1 认证门，论文声明。depth_net/视角变换/检测头/RSSM/val 管线禁碰。收益核算：未来 seed 队列 + DVC 叠加等十余个 18e 行程 ≈ 省 4-5 GPU 日 > 1 天 screen 成本，划算。

### sgcbv1 激进提速 18e（2026-11-25，GPU6 UUID）

- [x] ep14 中期（2026-11-27）：本臂 Peak-3 43.9295（ep12/7/14）、Best 44.0699@ep12。证据 `interim_20261127.json`。
- [x] **最终冻结（2026-11-28，§246.6，勘误版）**：18e 跑完（receipt completed，UTC+8 10:12）。本臂自身读数：Peak-3 **44.0860（ep16/12/18）**、Best **44.1914@ep16**、ep12–16 43.8618/43.9932（n=5）、长训 s/iter（epoch-median）1.8388。**跨卡不作对比**（历史 sgcbv1 参照均在 GPU4/GPU5）：不再引用任何 ΔAP/逐类差值/s-iter 比值，同卡证据仅 §246.3 短测（−26.23% / −3.00GiB，同 checkpoint A/B）。
- [ ] **h/z64 keep/drop 悬置，待 GPU6 同卡同协议 sgcbv1 baseline**（h/z256、2D 开、重算版，协议与本臂对齐）；§255 的 official_parity base 与本臂差 LACA/SGCB/h-z64/no-2D/免重算多变量，不能充当。GPU6 空出（§255 ETA ≈ 11-29 晚）后再排基线或 h/z128 + 免重算同卡配对臂。

### 训练补充

1. **【历史队列 · 暂停，非当前任务】给 GP-MSF BPTT1（`…_no2d_igdr_gpmsf_formal24e_dense_bptt1.py`）补 seed1 / seed2**（**旧 seed1 已非运行态，停在 `epoch_23.pth`/`signal 15`，需先核验续跑或重跑；seed2 未开始**）。该队列在 2026-10-17 曾等待 N3/BPTT0 matched seed2 让出 GPU5/6/7；现为历史暂停项，不占用当前 GPU，也不与当前 existence/hz64/SGCB-Q 混写。**若恢复本历史队列且预算只够一次，再按用户 2026-10-17 预登记优先跑其 seed1**（§112.6）：与**已有 BPTT1 基线 seed1** 配对成 `d_1`；只补 BPTT0 seed1 复现的是「GP-MSF+BPTT0 组合」，不能确认 GP-MSF 净作用。
   - 历史背景：旧记录曾用 ep12–16 窗口观察到 GP-MSF 相对 no2d_igdr 的正 Δ；该窗口读数只作稳定性背景。现行口径下「GP-MSF 有效」必须由同卡、同协议的 Peak-3 多 seed 结果裁决，不能沿用旧窗口净增益作主结论。
   - 口径要求：同 config（BPTT1 格）、同 seed 配对基线 `fgfull_N4_no2d_igdr_2x4_24e_seed{1,2}`；统一记录 **Peak-3 Mean（均值+3 个 epoch）/ Best Val（值+epoch）/ ep12–16 mean+median**，并给逐类别（尤其 2D moderate 弱项）与 GP-MSF 机制 probe。

2. 给 `fgfull`（完整 FG-FULL N=4）和 `temporal baseline` 补 seed1/seed2，以支撑消融的配对比较（未开始，需要 GPU 5/6/7 空闲窗口）。
   - 起因：no2d_igdr 三 seed 的 ep12-16 标准差 1.35，与 47.2 节单 seed 得到的 0.74 效应量同量级，配对比较目前的样本量不足以支撑结论。

4. 给 `mci_v2_2x4_24e_seed0`（MCI-v2，innov 通道复活）补 **seed1 / seed2**（**seed1 已停止于 ep19/iter1300、24e 未完成；seed2 未开始**）。
   - **[seed1 已启动 2026-10-16 09:08:56 UTC，详 §106]**：GPU **1/2/3**（用户指定；5/6/7 由 arm A §104.40 占用），同 config（work_dir 快照与 seed0 仅 3 行路径差），**唯一计划内变量 = seed 0→1**（`--seed 1 --deterministic`）；checkpoint `interval=2`（预期 epoch_2..24 共 12 个），val 每轮；eval 为 **numba-CPU-jit 代际**（`tools/eval_tools/TJ4D-eval.py` sha `af4079a3…`，§104.28 已证与未 jit 代际 81/81 AP key 逐位相等 ⇒ 与 seed0 曲线可同口径比较）；seed0 是 ep16 门控停训，seed1 按 `max_epochs=24` 全跑。tmux `mci_v2_seed1` / pgid 2789258 / work_dir `/data/lurui/work_dirs/fgfull_N4_no2d_igdr_mci_v2_2x4_24e_seed1`。**停止状态：seed1 于 2026-10-17 16:18 UTC 停在 ep19/iter1300；逐轮 val 记录见 §106，统一口径 v2 三值 + 逐类别/机制 probe 仍未完成。**
   - 现状：MCI-v2 seed0 的 Peak-3 为 **42.2171（ep7/12/10）**，高于 GP-MSF BPTT0 seed0 的 **41.5108（ep15/14/16）**；旧窗口 `39.3786` 仅作稳定性背景。单 seed 不能区分真实方法增益与轨迹波动，仍需同卡同协议多 seed。
   - 口径要求：与 seed0 同 config、同 GPU、同 seed 配对基线 `fgfull_N4_no2d_igdr_2x4_24e_seed{1,2}`；统一记录 **Peak-3 Mean / Best Val / ep12–16 mean+median**，并给逐类别（尤其 Ped）与机制 probe。

5. 给 `mci_pdrop10_2x4_24e_seed0`（MCI-pdrop10，Ped 修复）补 **seed1 / seed2**（未开始，需要 GPU 5/6/7 空闲窗口）。
   - 现状：MCI-pdrop10 seed0 的 Best Val 为 **42.6611@ep12**，但 Peak-3 **41.1726（ep12/15/10）** 低于 GP-MSF BPTT0 seed0 的 **41.5108**；旧窗口 `39.8998` 仅作稳定性背景。单 seed 不能支撑结论，需同卡同协议三 seed 复现。
   - 口径要求：同 config、同 seed 配对基线、**Peak-3 Mean / Best Val / ep12–16 mean+median** + 逐类别 + 机制 probe。
   - 依赖/顺序备注：与训练补充 1（fgfull / temporal baseline 补 seed）和现役 GP-MSF 队列共用 GPU 5/6/7，需排优先级；MCI-v2/pdrop10 的 seed1/seed2 属历史线的多 seed 补证，优先级应低于现役 GP-MSF 主线与 arm A/BPTT 消融。

6. **BPTT0 + `seq_len=3`（N=3）对照 run**（未开始，需 GPU 5/6/7 空闲窗口）。
   - 目的：现有 BPTT0-vs-BPTT1 只在 **N=4** 上做过；补一个 **N=3** 格，把「窗口长度 N（=seq_len，帧数）」与「历史帧梯度（BPTT 0/1）」拆开——回答 BPTT0 下缩短窗口是否改变结论（对照 §7/§8 的 N3-vs-N4 容量-帧数规律）。
   - 配方（拟）：`…_no2d_igdr_gpmsf_formal24e_dense_bptt0.py`，把 base 里 4 处 `seq_len=4`（`configs/r4det/TJ4D-R4Det_motion_align_rssm_det3d_N4_2x4_24e_pretrained_v2_head.py:230/408/420/432`）改成 3，其余不变（bs2+GA2、DDP3、24e cosine+KL 调度、pretrained、seed0、`rssm_bptt_steps=0`）；若要做 N 单变量，配 `seq_len=3` + BPTT1 格作配对对照。
   - 口径：**Peak-3 Mean（均值+3 个 epoch）/ Best Val（值+epoch）/ ep12–16 mean+median** + 逐类别；对照现役 **BPTT0 N=4**：Peak-3 **41.5108（ep15/14/16）**、Best **41.8270@ep15**、窗口 **40.6101 / 41.3524**。
   - ⚠️ 待用户确认：`N=3` 按仓库惯例取 **`seq_len=3`（帧数）**；栈默认沿用 GP-MSF 主线。

## 已完成

- [x] **A2-R ep6→ep16 续训收尾（§88.1，2026-10-13）**：ep16 val/权重与完整 ep12–16 窗口已齐；Peak-3 **39.2390（ep11/16/14）**、Best **39.4519@ep11**，B0 seed0 Peak-3 **39.9922（ep14/16/8）**，差 **−0.7532**。旧窗口 Overall **38.3778** 只作稳定性；冻结窗口门 FAIL，A/A2-R 线关闭。
- [x] **WM-0/1/2 路线注册与首轮实验（§188–§193）**：WM-0 为 PRIOR_USE_PARTIAL，WM-1 为 M1_DEPENDENCE_ONLY，WM-2 latent M2-1 PASS 但 AP 未保留并早停；没有可进入 WM-3 的 PASS 胜者。WM-3–WM-5 仅保留为条件排队，不得重开 posterior-delta 权重网格。

### 2026-11-26 整理：原正文迁入的已完成 / 历史条目

#### 未完成项内已完成子条目

**来源：body / 结构级候选池（2026-10-13 核验；训练记录 §89/§90）**

  - [x] **实现/可执行预登记/CPU准备（2026-10-18，§115）**：`BoxQueryR4Det`+3层显式box reader、原图多高度/原始radar/RSSM-BEV重采样、真实source/BN冻结、目标类/slot/score隔离；reader 645,086参数。固定参考/hash/split/边界/优化/停止判据，完整手册 `docs/box_query_v1_prereg_20261018.md`；低存储四臂screen、在线正式配置、oracle/gate/resume均已实现。最终CPU回归 **65/65**（新54+旧GP-MSF11，旧strict测试OMP1），真实checkpoint/原始N4数据子集/投影几何CPU预检通过；检查证据 `docs/box_query_v1_checks_20261018.json`。

  - [x] **真实GPU冒烟（2026-10-18，§117）**：按用户授权停止旧GPU5/6/7任务后，GPU5三步smoke通过；source冻结、geometry更新、29项检查/anomaly off均实证，峰值1808.84MiB。门控调度已启动。

  - [x] **准备阶段失败CPU归因（2026-10-18，§118）**：loader合法过滤Other/-1，但sample_record拿未过滤ann做全等检查；局部50帧的15例全部精确解释。未修代码/未重启，不是模型方向判负。

  - [x] **GT检查兼容修复/回归/更新seal并重启（§119）**：严格遵循loader仅过滤-1，原GT/预测/官方评测不变；34项新回归、合计88项通过，新封存23文件。

  - [x] **修复版全量GT数据契约与真实GPU smoke（§119.5）**：5706train+2040val全通过，含Other帧保留；GPU6新plan29项检查通过。

  - [x] **历史source批口径核验（§120.6）**：完整三卡batch4精确重现42.1124；batch1参照42.1288单列。停止额外性能验证。

  - [x] **paired screen学习性筛选已完成/当前v1未过门（§120.14）**：完整S_ep12–16，四臂effect_gate均false；逐轮/逐类/逐项窗口均值/几何诊断均归档。both均值+0.50676且Truck退，不转长训。

  - [x] **官方匹配/分量/目标离线归因已完成（§121）**：22项历史类AP复现、134640次官方逐帧count一致；Truck-z两臂五轮均负，候选过滤仅小部分，低分/超bound/检测目标不一致有实证。无source前向/新训练。

  - [x] **TJ4D原论文与方向空间审计（§122）**：8篇原文存档；确认现有IoU侧头实为xy-centerness且未用于推理分数；21几何假设与IoU重排oracle只作诊断，不作性能上界。

  - [x] **同预算两轮短筛及保护读出（§122）**：各16轮，完整曲线归档；误差暴露能修复合成压力样本但自然校准过修，未过门，不推广失败几何分支。

  - [x] **三卡完整val质量排序与互补探索（§122）**：2040帧/五配对；排序主臂失败，source-only Truck有用；组合43.26812（+1.13932）、全记录峰值43.3995@R_ep14，两目标类五轮均正。22项定向CPU测试通过。

  - [x] **固定组合双新reader种子稳定性复核（§123）**：全部十权重对/2040帧/81项AP；两个新seed各自窗口+1.11410/+1.16926，均过+.8门，Car/Truck每轮均正，保护类不变。30项CPU测试与真实缓存帧runtime逐位一致。原+2门未过，非独立source/未见数据确认。

  - [x] **原检测头真实3D质量监督修复与真实缓存帧冒烟（§124）**：已实现`aligned_iou3d`目标、旧权重评分拒绝、可选真实背景质量覆盖和NMS前显式评分链路；39项定向回归通过。尚无完整训练/AP，下一步仅目标-only短训，禁止直接长训。

  - [x] **Truck尺寸-only可学习修复实现与GPU4短训（§134，16e完成但机制门FAIL）**：修复“有Truck proposal、无同帧Truck GT”时target长度0的实现bug后，相对identity target全缓存544帧/24,794行对齐；retry1 preflight复现source Overall 42.1288，GPU4完成16e（821.6s，PID 308071）。实际fit/cal可修复正例为146/30（预登记949/168未按该target契约复现）；cal系统门可修复数≥10、原TP损伤0通过，但median size-IoU gain 0.000486（门>0.05）、score≥0.25 Net TP 0（门>0）、Truck cal AP 90.2479<source 90.2566失败，按规则未跑2040帧full val。`S_ep12-16` calibration Truck AP均值90.25312（n=5，Δ−0.00348），全轮calibration峰值90.2566@ep1；无正式Overall val/全轮峰值。停止当前尺寸-only路线，不改bound/epoch/阈值重试；证据`/data/lurui/work_dirs/truck_size_repair_short_gpu4_20261020_retry1`。

  - [x] **Car/Truck类条件候选审计（§137，Stage-A完成，Stage-B不启动）**：冻结source完成2040帧只读审计，21次wrapped/unwrapped parity与前后state digest一致，保存549,741个最终框；用正确KITTI参考和官方evaluator重放81/81项AP精确一致（Overall 42.1288）。moderate Truck GT 1203个中，raw Car-argmax/Truck-second严格几何仅22个（1.83%），最终可做类别切换反事实仅4个且未新增Truck TP；全部final Car的GT-conditioned same-score oracle Overall仅+0.0526。782个source Truck non-TP中531个第一瓶颈是raw几何<0.5，其中528个位于0.25–0.5近邻区间。按预登记门不启动class-aware quality reader，下一项改为冻结source上验证0.25–0.5真实近邻候选的中心/几何联合回归，同时测原TP损伤和逐类AP；证据`/data/lurui/work_dirs/car_truck_class_candidate_audit_gpu4_20261020_full`。

**来源：archive / 训练宿主同步批量化提速（2026-11-24 立项，下一批发射前统一基建）**

  - [x] 实现一版（2026-11-24，`r4det_laca_sgcb_20261105` @ `04dbfd5`，未发射）：`mmdet3d/models/detectors/base.py::_parse_losses_fused`（MRO 实测覆盖 R4Det）+ `me_rssm/nan_guard.py`（复用 fused flag、grad 扫描批量化——原实现每 step 边界对每个参数单独 sync，量级比 `.item()` 更大）。

  - [x] CPU 等价性单测 ALL PASS：`me_rssm/test_sync_fused_parse.py`（T1-T4 log_vars 逐项相等/finite 语义=只看总损失、T5/T5b grad 扫描与逐参参考一致）；既有 `me_rssm/sanity/test_nan_guard.py` 3/3 PASS。

- [x] **Box-query corrected current-frame preflight 子任务（2026-11-04，§202）**：corrected
  N3/BPTT0 seed0 ep24 Q-off，CPU/plan/test contract PASS；`real_data=false`、
  `launch_ready=false`。5 个测试文件 `62 passed in 26.94s`，
  `source_loaded_exactly=true`、source digest 一致、non-reader missing/unexpected 均 0，
  reader expected missing 79。fit/calibration `4340/1366`、screen `432/112`，均 train-internal
  且交集 0；`production_cpu.zero_identity` 仅合成 reader identity，不是候选/evaluator parity。
  旧 reader 仅 Car/Truck 图像+raw radar。

## 近期运行状态（2026-11-04 更新；各条保留实际取证日期）

- **GPU5/6/7：post-fix seed42 运行中；pre-fix 两个排队臂已取消（2026-11-04）**：
  corrected N3/BPTT0 post-fix seed3407 已按用户要求在 ep19 `[1600/1902]` 终止，仅作部分
  记录：Peak-3 **38.3220（ep6/15/8）**、Best Val **38.6485@ep6**、ep12–16
  **37.0822 / 36.9177**；属于截断条件值，不得进入正式 seed 统计。
  post-fix seed42 继续运行，work-dir
  `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed42_20261103`；
  截至 `2026-11-04T15:31Z` 为 ep20 `[100/1902]`，日志 ETA 约 `2h42m`，继续跑满 24e。
  原计划在 seed42 后自动启动的 pre-fix `e6e147a` seed3407/42 已由用户取消：prefix
  queue watcher 已终止（`rc=0`），两个 prefix work-dir 均未创建，也没有 prefix
  训练进程残留。prefix 快照 `/home/lurui/source/r4det_e6e147a_20261104` 与配置仅保留
  作复现材料，不再自动排队。
- **GPU5/6/7 接力：seed42 完成后直接启动 officialized bundle（2026-11-04 更新）**：
  当前 seed42 释放 GPU5/6/7 后，officialized bundle watcher 会先做真实 GPU smoke，再启动
  18e seed0；已取消的 prefix 队列不再是依赖。watcher 自动检查 GPU 空闲，pid file
  `/home/lurui/work_dirs/queue_officialized_minus_pdf_igdr_initial_head_after_prefix_20261104/queue.pid`。
  配方为 corrected N3/BPTT0、workers=2（保持 matched control）、initial 8-anchor head、
  GDC+SRP+2D RPN/RoI bbox+完整 depth/FRPN/MRF3Net，显式关闭 PDF/BackwardProjection、
  IGDR 与未使用的 VLSAM RoI mask 分支。优化改为 R4Det 官方 detection-stage 配方：
  AdamW `lr=2e-4`、`betas=(0.95,0.99)`、`weight_decay=0.01`、完整 18e cosine、
  `min_lr_ratio=1e-5`、无 LR warmup、grad clip 35；保留 bs2×GA2×DDP3 的 effective
  batch 12。KL ramp 按训练长度由 ep0-10/24e 缩放为 ep0-8/18e，最终权重仍为 1.0。
  配置
  `/home/lurui/source/r4det_officialized_bundle_20261104/configs/r4det/TJ4D-R4Det_fgfull_N3_2x4_18e_pretrained_v2_head_officialized_minus_pdf_igdr_bptt0.py`，
  work-dir `/data/lurui/work_dirs/fgfull_N3_officialized_minus_pdf_igdr_2dbbox_initialhead_depth_18e_seed0_20261104`，
  预注册 `docs/officialized_feature_bundle_prereg_20261104.md`。启动前预检已完成：同配置
  真实 GPU 2-step train + 2-sample val smoke PASS，峰值 `18.64 GiB`；期间发现并修复
  bbox-only 2D RoI 推理返回解包错误（`e86290e`），`test_dataflow_contracts.py`
  `118 passed`。正式队列在 GPU5 仍会重新跑 smoke，不会使用本次 GPU4 预检结果跳门。

- **GPU4：pre-RSSM geometry matched retraining ep14 screen AP_FAIL / STOPPED（2026-11-04）**：
  corrected N3/BPTT0 seed0、24e schedule、single-GPU effective batch 12；分类/IoU quality
  保持 RSSM-fused，bbox/direction 从第一步走 pre-RSSM BEV。watchdog 在 ep14 checkpoint
  落盘后停止训练，未继续 ep24。独立 2040 帧 `test_vod.py` 复评（GPU4）得到 Overall 3D
  moderate `35.4885`，reference ep14 `37.8114`，**Δ `−2.3229`**；Overall BEV/2D 为
  `−4.2535/−4.1585`。Car `+0.0042`、Truck `+2.9291`，Car+Truck 合计 `+2.9333`；
  但 Ped loose `−2.0739`、Cyc loose `−10.1511`、Overall 2D `−4.1585` 均击穿保护门，
  **AP gate FAIL**。未完成 raw Car/Truck mechanism audit，因 `audit_pre_nms_recall.py`
  只允许物理 GPU5/6/7，而三卡正被 post-fix seed42 占用；因此当前只能确定 AP_FAIL/停止，
  `FAIL` vs `MECHANISM_ONLY` 的最终归类待 mechanism audit。证据
  `docs/evidence/regression_pre_rssm_matched24e_ep14_20261104.json`，预注册
  `docs/regression_pre_rssm_matched24e_gpu4_prereg_20261103.md`。

- **GPU4：Pedestrian 候选重排 Stage A 已完成，POOL_FAIL（2026-11-03，只读）**：
  frozen qoff corrected N3/BPTT0 seed0 ep24、2040 帧、21 次 output parity、首尾 state digest 一致。
  部署 Ped top-k coverage `542/997=54.36%`；top-k + Ped-score top 4096 池仅 `676/997=67.80%`，
  低于 98.5% 池门。池内 ridge `52.66%`，oracle `65.10%`；局部扩池 50 帧最好也只有
  per-cell/per-Ped-anchor top-6 的 `95.97%`。结论：不能靠小候选缓存离线重排，必须在正常 forward
  中给全部 raw anchors 打 quality。证据 `docs/evidence/ped_candidate_rerank_stage_a_20261103.json`，
  预注册 `docs/ped_candidate_rerank_prereg_20261103.md`，记录 §196。
- **GPU5/6/7：Phase-1 winner/loser 候选 mediation 已完成，主损失定位到 raw 几何（2026-11-03，只读）**：
  六个 ep24 checkpoint 均完成 2040/2040 staged recall、official-style one-to-one match 与
  RSSM/GRU 同五臂历史 battery；部署输出 parity、identity bit-exact 与首尾 model state 门 PASS。
  三 seed 等权 RSSM−GRU Overall candidate coverage 为 raw `−1.3080 pp`、top-k `−2.0111 pp`、
  after-NMS `−3.6858 pp`、final `−2.6728 pp`；official final matched TP `15219 vs 15668`
  (`−449`)，其中 Car `−395`。seed0 虽 final TP `+22` 且排序相关更高、支持 AP `+1.8083`；
  seed1/2 的 AP `−2.5427/−2.6220` 对应 final TP `−341/−130`。结论：先修 raw Car/Truck
  几何，top-k/NMS 为放大器，排序不是 seed1/2 的主因。历史 battery 显示两架构都真实依赖
  history；GRU current-only `−25.7675`、shuffle `−3.5308`、reverse `−1.7799`，RSSM 对应
  `−10.2382/−3.4067/−1.4269`，不支持 RSSM 独有历史利用。记录 §195，
  证据 `docs/evidence/phase1_candidate_mediation_ep24_20261103.json`、
  `docs/evidence/phase1_history_battery_comparison_ep24_20261103.json`。
  **不新增 recurrent/readout 模块；AP 优先路径转向已 GO 的 Q-only 与 GRU+Q/RSSM+Q 同配方对照。**

- **GPU5/6/7：regression-only RSSM counterfactual 已完成，DEPENDENCE_CONFIRMED / POLLUTION_UNRESOLVED（2026-11-03，只读）**：
  fixed corrected N3/BPTT0 RSSM seed0 ep24、2040 帧；分类/IoU quality 保持 RSSM fused，
  仅 bbox/direction 切回 pre-RSSM BEV。三 shard recall + match 均 parity/state 门 PASS。
  raw coverage `85.3987%→67.6124%`（`−17.7863 pp`），Car `−26.4389 pp`、
  Truck `−9.1168 pp`；official final TP `5221→3984`（`−1237`，Car `−991`）；
  same-protocol Overall 3D AP `37.7602→20.1451`（`−17.6151`），81 项仅
  `3正/78负`。这确认部署 geometry readout 强依赖 fused BEV；但 pre-RSSM 路由对
  conv_reg 属 OOD，不能据此裁决污染假设、宣称 latent 无几何信息或否定 matched retraining。
  记录 §198，预注册 `docs/regression_only_rssm_counterfactual_prereg_20261103.md`，
  证据 `docs/evidence/regression_only_rssm_counterfactual_ep24_seed0_20261103.json`。
  **下一步只做 candidate-level geometry probe，不先实现 geometry carrier。**

- **GPU5/6/7：matched-GRU Q-only 4e 三 producer AP screen 已完成，GATE_FAIL / NOT_DEPLOYED（2026-11-03）**：
  预注册 `docs/gru_qonly_ep24_three_producer_prereg_20261103.md`。三 run 均
  `completed/exit0/anomaly off`，各 1,106 个共同非 Q tensor 与 matched-GRU ep24 producer
  逐位相同。同 checkpoint Q-off→Q-on Overall 3D moderate Δ
  `+0.0424/+0.2069/+0.3729`，均值 `+0.2074`（95% t CI `[−0.0712,+0.4860]`），3/3 为正；
  但 Overall 2D moderate Δ 为 `−0.3504/−0.6924/−0.8141`，seed1/2 击穿 `−0.50` 保护门，
  故 GRU+Q 不可部署。81 项三 seed 均值仅 `16正/65负`，3D 收益由 Truck strict
  `+1.5291` 承载，Car strict 均值 `−0.5265`。架构对照 RSSM+Q−GRU+Q 为
  `+0.5509/+0.2629/+0.5529`，均值 `+0.4556`，95% t CI `[+0.1743,+0.7369]`，3/3 同向；
  RSSM+Q 保持更优工程基座，但这仍是候选选择收益，不是 RSSM 机制证明。
  记录 §197，证据 `docs/evidence/qonly_gru_ep24_three_producer_20261103.json`。

- **GPU5/6/7：阶段1 matched GRU 三 seed 最终结算 UNRESOLVED（2026-11-03）**：
  直接复核原始 logs/receipts，RSSM/GRU 三 run 均 24/24 val 完成，epoch24 checkpoint 存在，
  3 rank completed/exit0/anomaly off。**Peak-3 RSSM−GRU** 为
  `+2.6444/−0.2854/−1.8204`，均值 `+0.1795`、sample std `2.2684`，
  df=2 95% t CI `[−5.4555,+5.8146]`，`1正/2负`；ep12–16 的
  `+1.8499/−0.1969/−2.0423`（均值 `−0.1298`）只作稳定性体检。
  窗口诊断中 Truck `−0.3658`、Cyc loose `−1.0406` 击穿保护门。RSSM未过优势门、GRU未达正式favored门，
  Peak-3 CI也不支持±0.30等效。**阶段1训练收尾完成，不新增模块；优先匹配候选/历史replay。**
  证据 `docs/evidence/phase1_gru_three_seed_final_20261103.json`（最终收尾）与
  `docs/evidence/phase1_gru_three_seed_interim_20261103.json`（完整曲线至ep22），记录§194。
  同结构deterministic-latent机制对照仍未完成；Q-only收益继续独立记账。

- **GPU5/6/7：阶段 0 收尾完成（只读，无训练/无网络改动）**：Q-only pre-NMS
  producer seed0/1/2 与 matched Q-off 全部 2040 帧完成，各 21 次 parity、模型状态前后一致；
  Q-only 1125 个非 Q tensor 逐位不变，Q-off/Q-on raw max IoU 对 26751 个 GT 最大差 `0.0`。
  Q-only Overall 3D Δ `+0.5933/+0.4698/+0.9258`（均值 `+0.6630`）只经 candidate selection、
  NMS 与 `max_num`，不是 raw geometry 增益。corrected N3 历史电池三 seed：current-only
  Overall 3D Δ 均值 `−10.2382`、history-shuffle `−3.4067`、reverse-time `−1.4269`，
  identity 三 seed bit-exact，故 recurrent history 仍被使用；截至 2026-11-01 当时 corrected
  matched GRU 仍缺失，**RSSM-specific value 当时维持 UNRESOLVED**。阶段 0 关闭，不添加新模块；
  随后由阶段 1 matched GRU 三 seed 补足，deterministic-latent 仍未完成。证据
  `docs/evidence/phase0_stage0_completion_20261101.json`，记录 §190。

- **GPU4：旧 PPR 12e 已完成，ep8/ep12 机制门均为负（2026-10-28）**：
  `next_frame/frame2` raw specific RMSE ratio `1.12330`（95% CI `[1.10850, 1.12361, 1.14168]`），
  calibrated `1.11858`、channel-macro `1.16049`，raw win 仅 `0.39876`；相对 MO-1 ep4 的
  `1.949` 已明显改善，但仍稳定输给 `posterior_now`，冻结探针判 **`PRIOR_BELOW_PERSISTENCE`**。
  same-frame 共享 `h_t`，只能作 sanity；two-step ratio `1.04607`、win `0.45419` 仍为负。
  ep8/ep12 正式探针均为 **`PRIOR_BELOW_PERSISTENCE`**（ep8 win 0.3685，ep12 win
  0.3636）；不启动该臂 24e/JEPA/multi-step。
- **GPU4：KL-only balanced PPR 12e 运行中（2026-10-29）**：该臂是 PPR 读出 + 既有
  BalancedPredictive v1 的 KL 部分（`beta_dyn=1.0`、`beta_rep=0.1`、
  per-cell free-bits=1.0）；明确不启用 next-frame predictor。由于 balancing
  与 per-cell free-bits 联动，它仍不是 KL balancing 单变量消融。
  预注册 `docs/balanced_prior_readout_prereg_20261028.md`。
- **GPU4 下一臂已排队（2026-10-29）**：KL-only 12e 正常结束后，先补其 ep8/ep12
  探针和尺度归因，再启动 **KL-balanced PPR + next-frame predictor** 12e。
  相对 KL-only 只增加 `g([h_t,mu_p]) -> e_{t+1}`、`pred_weight=1.0`。
  预注册 `docs/balanced_predictive_prior_readout_prereg_20261029.md`，队列
  `me_rssm/sanity/queue_balanced_predictive_prior_readout_after_kl.sh`。
- **GPU5/6/7：C3 高度分箱 24e 已跑完并结算（2026-10-26 18:04Z → 10-27 08:38Z，三 rank completed/exit 0）**：
  唯一变量 = `zbound` 从 6.0 m/1 bin 改为 2.0 m/3 bin（Z=3，实测 `nx=[216,248,3]`）
  + `height_fold='channel'`（图像 BEV 256→768 通道）。**结论 NOT RETAINED**：
  ep12–16 Overall 3D moderate `37.8070` vs 基线 `38.5453`（`−0.7383`，n=5）；
  ep12–18 `37.8018` vs `39.2083`（`−1.4065`，n=7）；全轮峰值 `40.3073@ep6`
  （基线 `42.1409@ep9`），best saved `40.3073@ep6`（基线 `41.3900@ep18`）。
  逐类 ep12–16：Truck strict `+4.2007`（BEV `+4.7770`、2D `+1.4520`，三口径同向，本簇唯一
  可保留的单点发现）、Car strict `+1.1148`（但 BEV `−1.5350`，混合读数）、
  Cyclist loose `−8.1901`、Ped loose `−0.0786`。预算门全程 PASS（`1.0572 s/iter`、`10400 MB`）。
  **机制端点已完成（2026-10-28）**：ep16 同 epoch 审计显示 Cyclist near-miss 中位 `|Δh|`
  `0.28 m → 0.20 m`、Car `0.20 m → 0.16 m`、Ped `0.11 m → 0.10 m`，高度信息确实被取用；
  但 Cyclist near `558→376`、miss `422→682`、TP `1014→936`，说明大量框被推入 miss 而非升到 TP。
  负 AP 应归因于 BEV/深度与候选几何整体恶化，不能写成“高度无效”。
  完整记录：`docs/training_runs_full.md` §166、§168；证据 `docs/evidence/c3_mechanism_audit_ep16_20261028.json`。
- **GPU5/6/7：基线 seed1 校准 24e 已完成并结算（2026-10-27T10:02:51Z → 23:58:28Z，三 rank completed/exit 0）**：
  唯一变量 `seed 1 vs 0`，源码/解析后 config/起点/协议与 seed0 相同；24×81 AP 全部有限，
  运行完成记录为偶数 checkpoint 与 `epoch_24.pth` 全落盘；当前归档实际保留 `[8, 24]`。
  ep12–16 Overall 3D moderate
  `38.5453 → 38.0713`（`−0.4741`，n=5），ep12–18 `39.2083 → 37.6073`（`−1.6011`，n=7）；
  全轮峰值 `42.1409@ep9 → 40.0658@ep9`，best saved `41.3900@ep18 → 39.5026@ep8`。
  逐类 ep12–16：Car strict `+0.1936`、Truck strict `−2.1950`、Ped loose `+2.7131`、
  Cyc loose `−2.6080`。按冻结预注册规则，`|Δ5 Overall|=0.4741<1.0` 且
  `|Δ5 Cyc loose|=2.6080<4.0`，**不触发 A 簇降级**；seed1 仅作第二样本，不替换/不平均 seed0。
  记录 §168，证据 `docs/evidence/n3_seed1_calibration_20261028.json`。
- **GPU5/6/7：基线 seed2 24e 已完成（2026-10-28T02:50:43Z → 16:57:59Z）**：
  唯一变量 `seed 2`，24/24 val、24×81 AP 有限；运行完成记录为 `epoch_2…24` 与
  `epoch_24.pth` 全落盘，当前归档实际保留 `[8, 24]`；
  三 rank 均 `completed / exit 0 / anomaly off`。ep12–16 Overall 3D moderate
  `36.9616`（n=5，逐轮 `37.6545/35.7855/38.6187/36.0503/36.6992`），ep12–18 `36.5211`
  （n=7）；全轮峰值 `39.3082@ep7`，best saved `38.6254@ep8`。逐类 ep12–16：
  Car strict `54.5107`、Truck strict `26.1990`、Ped loose `27.2691`、Cyc loose `39.8677`。
  至此 seed0/1/2 的 ep12–16 主端点均值为 `37.8594 ± 0.8128`（sample std，极差 `1.5837`）。
  完整三 seed 表、逐类 mean±std 与 81 项 AP 证据已回填：证据
  `docs/evidence/n3_three_seed_baseline_20261029.json`、生成器
  `tools/build_n3_three_seed_baseline_evidence.py`，完整记录 §174。
- **GPU5/6/7：完整 detector Q integration 已主动停在 ep21 并完成诊断（2026-10-29）**：
  attempt 2 保留 ep1–20 完整 val 与 `epoch_2…20.pth`。ep12–16 Overall 3D moderate
  `38.1499`，相对 seed0 `−0.3954`、相对三 seed 均值 `+0.2905`，候选门 FAIL。
  同 checkpoint 独立评估 Q-on−off：ep18 `+0.4773`、ep20 `+0.2927`，说明部署期重排为正；
  但 Q-off 相对 seed0 同 epoch 为 `−2.6244/−1.4064`，完整训练中的共享表示损伤抵消收益。
  **NOT RETAINED**；不扩 Q seed。证据
  `docs/evidence/q_integration_matched24e_stop_ep20_20261029.json`，记录 §171。
- **GPU5/6/7：A11 Car-only rotated-3D IoU 已停在 ep20，裁决 NOT RETAINED（2026-10-29→30）**：
  ep12–16 Overall `38.5453→39.3295`（`+0.7842`）；ep12–18 `39.2083→39.6568`（`+0.4485`），
  两窗口均未过 `+1.0` 主门。Car strict `+3.1783/+3.6519` 过门，Truck 无损伤；但 Ped loose
  ep12–18 `−1.1194`、Cyc loose `−1.4652/−1.4121`，保护门 FAIL。ep14 同源 replay Overall
  `37.8231→40.6773`、Car `51.2913→58.7011`，说明单点机制确实生效；但 Car near 仅
  `503→461`（`−8.35%`，未到 `≥20%`），Car TP `1951→2080`。AP 与机制门双 FAIL，不扩
  seed1/2，不进入组合；证据 `docs/evidence/n3_arm11_caronly_iou_seed0_stop_ep20_20261030.json`，
  完整记录 §175。
- **GPU5/6/7：Doppler action 6e gate 已完成，POSITIVE_SIGNAL_BUT_UNSTABLE / NOT_RETAINED（2026-10-30）**：
  ep4–6 Overall `38.0206` vs matched seed0 `36.7421`（`+1.2784`，n=3），对三 seed 均值
  `+1.5509`（3-seed std `0.4374`）；BEV `+1.1900`、2D `+0.4617`。逐类 Car `+1.9039`、
  Truck `+4.2883`、Ped loose `+5.4783`，但 Cyc loose `−6.5566`。ep4 `+5.8106` 后，
  ep5/ep6 为 `−0.5150/−1.4603`；ep1–6 峰值 `39.3100@ep5` 低于 baseline `40.2301@ep6`。
  Doppler action 六轮全程 available=1、mean `0.0102–0.0118`、max `2.25–3.44`，机制接线
  PASS；无未受控 NaN/OOM。因预注册无数值 retention cutoff，不称 formal PASS、不扩 seed、
  不直接接组合。证据 `docs/evidence/doppler_action_6e_gate_20261030.json`，记录 §176。
- **GPU5/6/7：Doppler ep6→24e continuation 已按预注册 ep18 FAIL STOP / NOT RETAINED（2026-10-30）**：
  ep12–16 Overall `−1.3923`、ep12–18 `−2.0756`；Cyc loose `−5.6568/−6.0669`，
  在 3D/BEV/2D 三口径均同时下降约 5.5–6.2 AP。Car 仅 `+0.1008/+0.2833`；
  81 项 AP 两窗口 `30正/51负`、`27正/54负`，不是全局噪声。action 健康但幅值从 ep6
  `0.0114` 增至 ep18 `0.0191`，与 Overall/Cyc 后期恶化呈负相关（描述性 `−0.56/−0.66`）。
  不扩 seed、不续 ep24、不接组合；证据
  `docs/evidence/doppler_action_resume24e_ep18_fail_20261030.json`，记录 §178。
  **策略闸门**：暂停继续在共享主干上叠新模块。下一步优先把唯一双 seed 稳定的正信号
  `Q-only` 从单 producer 验证到 seed0/1/2 三个 frozen producer，再决定是否升级正式方法。

- **GPU4：KL-balanced PPR + next-frame predictor 12e 已完成，M1 FAIL / NOT RETAINED（2026-10-31）**：
  `2026-10-29T22:48:46Z → 2026-10-31T00:28:26Z`，runtime `completed / exit 0`，
  12/12 val 与每轮 81/81 AP 有限。ep8–12 Overall 3D `38.2343`（KL-only `38.1337`，
  Δ `+0.1006`，n=5），全轮峰值 `40.6411@ep4`，last `37.6686@ep12`。
  ep8/ep12 next-frame 主判均 `PRIOR_BELOW_PERSISTENCE`：R² gap
  `−0.0801/−0.0746`、win `0.3482/0.3610`；two-step 同为负。target variance
  `0.0860/0.0697` 未触发振幅护栏，raw/calibrated/channel-macro RMSE ratio 仍为
  `1.17/1.15` 一带。训练侧 `stat_pred_loss` 已降到 `0.0017–0.0044`，说明 predictor
  能优化平滑目标，但没有把未来信息写回 prior。该线不扩 24e、不接 JEPA/multi-step，
  完整记录 §180；证据 `docs/evidence/balanced_predictive_ppr_*_20261031.json`。

- **下一步潜力调查已完成（2026-10-31，只读）**：五类因果链修复中，
  **冻结 detector 后的候选级 detached RSSM state consumer** 潜力最高；直接依据是
  Q-only 三 producer Overall 3D `+0.6630`、3/3 为正且仅改变 Q 参数，以及 Car 3D
  近失配 `70.3%` BEV 已过线、z oracle `62.9%`。全局 posterior 增量只建议做探针，
  h-free predictor 仅作消融；predicted future 只有在候选级、低维、detached 消费时
  才值得接检测。报告 `docs/next_step_potential_investigation_20261031.md`。
  下一步只允许先写 **F1 = Q-only + detached h/z candidate quality** 的 mini 预注册，
  不启动全局 RSSM 或新的端到端 24e。
- **GPU5/6/7：detached RSSM candidate-quality 4e 三 producer 已完成（2026-10-31）**：
  三个 run 均 `completed / exit 0 / anomaly off`，1,125 个非 Q tensor 全部逐位一致。
  首轮四路评估因 supervisor 漏传 `rssm_quality_context_mode`，zero/shift/real 实际都跑成
  real，得到无效 FAIL；修复提交 `d3d31d4` 后重评。正确结果为 **MECHANISM_GO / NOT METHOD_GO**：
  `real−zero Overall 3D = +0.5350`（3/3 正），`real−shift = +18.3772`（3/3 正），
  但 `real−qoff = +0.5339` 低于 Q-only 控制 `+0.6630`，三 producer 分别低
  `0.2391/0.0230/0.1250`。记录 §181，证据
  `docs/evidence/rssm_quality_ep4_three_producer_20261031.json`。

- **GPU4：Drop-Pred 12e 机制筛查已完成并判 FAIL（2026-10-26T17:39:25Z 正常退出，exit 0）**：
  观测丢弃 p=0.25 + KL 平衡（dyn 1.0/rep 0.1，free bits 0.5）+ innovation 预测的三项
  bundle，目标激活 prior 的真实预测能力（§107 线：现役 prior 输给 persistence）。
  **ep4/ep8/ep12 三点齐备，按冻结参考一致判 FAIL**（gap_cal −0.0636→−0.1103→−0.0732、
  win 0.439→0.337→0.345、RMSE 比 1.03→2.13→1.49；ep8 的 cal_r2 抬升由潜变量振幅膨胀
  4.8× 造成，ep12 方差回落后 prior 仍输，见 §160.7–160.8）。
  根因已定位：`output = feat + proj(z)`，drop 只换掉修正项、观测仍在，模型把修正项做小
  即可过关。AP 三口径：区间均值 ep9–12 (n=4) 38.4020 / ep5–12 (n=8) 37.8110（12e 单卡，
  固定 ep12–16 窗口不存在，不与主线横比）、全轮峰值 40.2014@ep8、best saved 40.2014@ep8。
  记录 §160；口径偏离已记（冻结的 DP-1 free_nats 单项未跑，实际改跑 MO-1 结构臂）。
- **GPU4：MO-1 missing-obs 12e 已完成，最终 UNRESOLVED（主读数达 PARTIAL 线）**：
  `2026-10-26T17:44:28Z → 2026-10-27T19:54:04Z`，单卡 12e seed0，receipt
  `completed / exit 0 / anomaly off`，12 点 val 各 81/81 项 AP 有限。mechanism probe 三点
  齐备：next-frame RMSE 比 `1.949 / 1.506 / 1.436`（ep4/8/12）、win `0.300 / 0.340 / 0.351`；
  ep8 相对 DP-0 的 2.130 改善 29.3%，达到 PARTIAL 线，但 `gap_cal` 仍为负、two-step
  继续为负，不能声称 prior 学会预测。**最终按冻结振幅护栏判 UNRESOLVED**：ep8 target
  方差 0.1093 > 2×N4（0.0576），尽管低于 2×DP-0（0.2776）。健康门的 blackout/fallback
  越界已定位为“只记录当前帧 stats、理论值按四帧汇总”的口径错位；保留为预注册偏离，
  不倒推 PASS。AP：ep8–12（n=5）38.30664、全轮峰值 39.2533@ep9、best saved 同点，
  单卡不与主线横比。完整曲线、逐类别与归因见 §162；free_nats 0.25（DP-1）仍未跑。
- **MO-1 下一步已执行：ep8 尺度归因审计完成，结论 NOT RETAINED（2026-10-28，GPU5 只读）**：
  MO-1/DP-0/N4 三臂均按 128 samples、cal/eval 64/64、stride 8、`next_frame/frame2`
  重跑；旧探针指标复现（最大浮点差 `6.7e-16`），新增 9 条 scale-attribution 测试，合跑 29 条
  全部通过。MO-1 相对 DP-0 的 raw RMSE 比改善 29.28%，channel-macro 归一化后仍改善 25.41%、affine 校准后
  24.84%，故**不是纯 latent 振幅伪影**；但 raw/calibrated win 仅 0.340/0.374，三类 ratio
  仍大于 1，且相对 N4 在 channel-macro 归一化后反转为 +7.64% 更差。判决维持 **UNRESOLVED**
  并归档为 **NOT RETAINED**：不追加 JEPA/multi-step/目标区域加权，不基于该已触发护栏的臂
  继续扫超参；任何尺度匹配 readout 须另立单变量预注册。记录 §162.10，证据
  `docs/evidence/missing_obs_prior_scale_attribution_ep8_20261028.json` 等三份。
- **GPU4：dense-head low-lr matched G 已完成并 FAIL；旧 BPTT1 评估回放已完成**：G restart1 于
  `2026-10-22T15:03:17Z → 18:47:21Z` 完成，receipt `completed / exit 0 / anomaly off`，两轮均
  2040 帧且 81 项 AP 有限。ep1–2 均值 Overall `32.8177` vs C0 `37.0969`（G−C0 `−4.2793`），
  Car `−6.5780`、Cyc strict `−3.5062`、Ped loose `−9.1510`；仅 Truck `+0.8766`。预登记 geometry
  gate 明确 FAIL，拒绝 longer-G/Q。随后 GPU4 完成旧 pre-fix BPTT1 `epoch_20/epoch_24` 的最终代码
  2040 帧评估回放：Overall 分别 `37.5802` / `37.3646`，相对旧训练内记录仅 `−0.0047` / `−0.0123`，
  未反转两点排序；这是辅助评估审计，不覆盖训练数据流/RSSM mask。GPU4 现已空闲。详见 §147–148、
  `docs/evidence/dense_head_lowlr_g_2e_20261022.json` 和
  `docs/evidence/n3_prefix_bptt1_postfix_eval_replay_20261022.json`。

- **GPU5/6/7：最终源码 N3 post-fix matched 24e pair 已完成（BPTT0/BPTT1；GPU5/6/7 当前空闲）**：
  BPTT0 work_dir
  `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed0_20261022`
  在 `2026-10-22T18:09:49Z → 2026-10-23T08:13:14Z` 完成 24e；BPTT1 work_dir
  `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt1_postfix_matched24e_seed0_20261022`
  在 `2026-10-23T08:25:44Z → 2026-10-23T23:10:20Z` 完成 24e。两臂的 3 rank receipt 均为
  `completed / exit 0 / anomaly off`，24×81 AP 全部有限，无 OOM/Traceback/NaN。两臂共用 source
  checkpoint、数据、预算和评估，唯一配方变量 `rssm_bptt_steps=0/1`；ep2 参数更新证明两臂均有
  775/1067 个同形张量更新，RSSM mask 契约测试为 `2 passed, 114 deselected`。
  **最终 pair 结论：BPTT1 未改善 BPTT0。** ep12–16 Overall 3D moderate 等权均值
  `38.5453 → 38.2262`（`−0.3191`），全轮峰值 `42.1409 @ ep9 → 39.4481 @ ep6`，best saved
  `41.3900 @ ep18 → 39.4481 @ ep6`；BEV `45.9856 → 45.6536`、2D `47.2293 → 46.8882`。
  类别上 Truck strict `+5.0531`，但 Cyclist loose `−4.0973`、Ped loose `−1.5995`、
  Car strict `−0.6327`；24 个 3D 点中 14 个低于 BPTT0。BPTT1 首次 transition 因干净 worktree
  未带入 `.gitignore` 的 `data/TJ4D` 与 `checkpoints/pretrained_tj4d.pth` 而在启动校验处中止，
  仅补齐两个已验证符号链接后从同一 checkpoint 重跑，未改源码、配置或训练配方；BPTT1 训练期间未再中断。
  详见 §151 与 `docs/evidence/n3_postfix_matched24e_20261022.json`；旧 pre-fix 24e `507aa96`
  仍明确排除出最终消融表。BPTT0 相对 `e6e147a` pre run 的 `+2.5345` 数据流影响、最终评估回放
  与证据仍见 §150、`docs/evidence/n3_postfix_bptt0_dataflow_impact_20261023.json`、
  `docs/evidence/n3_prefix_bptt0_postfix_eval_replay_20261023.json`。
- **GPU5/6/7：post-fix N2 BPTT1 24e 对照已完成（2026-10-23T23:27:28Z → 2026-10-24T10:22:30Z，§153）**：
  本 run 检验 `seq_len=3 → 2` 能否减轻 BPTT1 的历史信用分配副作用。保持 `hidden_dim=128`、
  `rssm_bptt_steps=1`、同一 `pretrained_tj4d.pth`、seed 0、DDP3、每 rank batch 2 +
  gradient accumulation 2、24e 与同一 2040 帧验证。配置
  `configs/r4det/TJ4D-R4Det_fgfull_N2_2x4_24e_pretrained_v2_head_no2d_igdr_bptt1.py`；
  work_dir `/data/lurui/work_dirs/fgfull_N2_no2d_igdr_bptt1_postfix_matched24e_seed0_20261023`；
  source commit `4316a2c8571c7fd10a582399177d3265df58a055`。24 个 epoch、24×81 AP 全有限，
  三 rank 均 completed/exit 0/anomaly off，`latest.pth → epoch_24.pth`，12 个偶数 checkpoint 齐全。
  **结果：N2 FAIL，不升级。** ep12–16 Overall 3D moderate 等权均值 `36.5934 vs N3 BPTT1 38.2262`
  （`−1.6328`）；全轮峰值 `40.0807 @ ep6 vs 39.4481 @ ep6`（`+0.6326`），但 ep20–24 均值
  `−2.4771`，24 个 3D 点中 19 个低于 N3。Car/Truck/Cyc loose 分别 `−2.9429/−1.2556/−2.6832`，
  仅 Ped loose `+0.3506`；BEV/2D 固定窗口也分别 `−0.4960/−0.8938`。
  **源码边界：** N2 实际 source 为 `4316a2c`，N3 BPTT1 为 `b403963`；新增 runtime 代码来自
  `6cf820e` Q-only quality 扩展，但本配置未启用 `quality_head_only/iou_per_class/iou_geometry_samples`，
  legacy active-path 定向测试 2 passed。该漂移仍使本轮不能称字节级同源，故 `−1.6328` 不能严格
  归因为单一 `seq_len` 因果量；若升级为论文正式消融，需在同一 source snapshot 重跑 N3 BPTT1。
  历史 pre-fix N2（hdim64）仍排除；证据 `docs/evidence/n2_vs_n3_bptt1_postfix24e_20261024.json`，
  可复跑 `tools/build_n2_vs_n3_postfix_matched24e_evidence.py`。
- **GPU5/6/7：N3 BPTT1 commit-chain 中间臂 `459f3f2` 24e 已完成（2026-10-24T10:35:07Z → 2026-10-25T01:23:34Z，§157；GPU5/6/7 当前空闲）**：
  work_dir `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt1_audit459f3f2_full24e_seed0_20261024`；
  同 config/checkpoint/seed/数据/24e/2040 帧预算补跑 commit `459f3f2`。三 rank 均
  `completed / exit 0 / anomaly off`，24×81 AP 全有限，12 个偶数 checkpoint 与 `epoch_24.pth` 完整；
  参数更新和 `459f3f2` dataflow contract `115 passed` 均已复核。**结果：中间提交单独加入使
  ep12–16 Overall 3D moderate `38.1772 → 35.8309`（`−2.3463`），全轮峰值 `41.5240 → 39.3619`；
  随后 `a502959` validity 透传恢复到窗口 `38.2262`（相对中间点 `+2.3953`），但完整包相对 pre-fix
  仅 `+0.0490`、峰值 `−2.0759`。** 因此准确结论是完整修复包 window-neutral / peak-negative，
  不是“修复整体提升 BPTT1”；该臂只用于 commit 归因，不进入 BPTT0/BPTT1 最终主表。证据
  `docs/evidence/n3_bptt1_audit459f3f2_24e_20261025.json`，可复跑
  `tools/build_n3_bptt1_audit459f3f2_evidence.py`。
- **旧 GP-MSF BPTT1 seed1 已非运行态**：`/data/lurui/work_dirs/gpmsf_formal24e_dense_bptt1_seed1`
  的 `latest.pth` 指向 `epoch_23.pth`，train log 尾部的 `SignalException` 记录 `signal 15`；runtime
  receipts 仍保留 running 文本，但对应进程已不存活。因此不能继续把该 run 写成“运行中”，也不能把
  GPU5/6/7 当前占用误归给它。

### GP-MSF 与机制验证未完成事项

- [x] **论文基线三 seed 已完成（§174）**：matched N3/BPTT0 postfix seed0/1/2 的 Peak-3 为
  **41.2909 / 39.7178 / 38.8508**，三 seed 均值 **39.9531 ± 1.2370**；ep12–16 窗口均值
  **37.8594 ± 0.8128** 只作稳定性体检。旧预登记中的 Car@0.5 次判据保留为历史门，不替代
  Peak-3 主判据。历史 GP-MSF BPTT0 seed1 ep3 中止与 BPTT1 seed1 非完整 receipt 属另一条线，
  不与本次三 seed 基线混写。
- [~] **GP-MSF GPU 反事实电池（CPU 侧已完成，GPU 侧待 5/6/7 排空）**：按 §112.3/§112.5
  对 bptt0 ep15/ep24 与 arm A ep16 跑 reference/identity/no_branch/no_r2c/no_i2r 五臂，
  产出 `preds_*.pkl` + `ap_*.json`；配对分析工具与恒等自检已在 CPU 侧完成。

## 训练补充

3. ~~清理 `no2d_igdr` N4 RSSM seed2 的中间权重~~（**已完成 2026-10-03，§17.5.3**；目录现只剩 ep14 = best saved 41.9586 + ep24 = last）。
   - 目录 `fgfull_N4_no2d_igdr_2x4_24e_seed2` 保存了 ep2-24 全部偶数 epoch，按 17.5 规则只留 best saved（ep14）与 last（ep24），其余删除约释放 6.40 GB。
   - 该 run 在 2026-09-24 那轮清理时仍在训练，被整体排除，已在第二轮（2026-10-03）并入并执行。

7. **给 GP-MSF BPTT0 主线（`…_gpmsf_formal24e_dense_bptt0.py`）补 seed1**（**已按用户要求中止；2026-10-18 07:38 UTC 停在 ep3 `150/1902`，仅 ep1/ep2 val，24e 未完成**）。
   - **启动核验**：work_dir `/data/lurui/work_dirs/gpmsf_formal24e_dense_bptt0_seed1`；driver pid `1118995`，三 rank pgid `1119276`；contract PASS（bptt=0 seed=1）；三 rank receipt 均 `detect_anomaly_effective=false`；3× numba-jit eval 日志；`--seed 1 --deterministic`，无 resume。ep1[50] `loss=5.0847`、`grad_norm=10.3815`，无 NaN/Inf/OOM。详见 `training_runs_full.md` §109.7。
   - **停止前结果（2026-10-18 07:38 UTC）**：ep1/ep2 Overall 3D moderate `20.4768` / `27.1162`；全轮峰值 `27.1162 @ep2`，best saved 同为 `27.1162 @ep2`；标准 ep12–16 区间均值 n=0。ep3 在 `150/1902` 中止，未保存、无 val。
   - 目的：BPTT0+GP-MSF 目前只有 seed0（区间均值 40.6101 / 全轮峰值 41.8270@ep15，§104.24.18）；配合 arm A BPTT1 的 seed1/seed2（本表 #1）把「GP-MSF 有效」提到 ≥2 seed。
   - 严格复刻：相对 seed0，**唯一差异 = `--seed 1` + 新 work_dir**；config 复用同一文件（未新增）。
   - 交付物：driver `run_gpmsf_24e_runtime_fast_v2.sh` 新增第 5 参数 `seed`（默认 0，向后兼容）；一键启动器 `me_rssm/sanity/launch_gpmsf_bptt0_seed1.sh`（含 GPU 5/6/7 排空等待，默认 WD `/data/lurui/work_dirs/gpmsf_formal24e_dense_bptt0_seed1`、TAG `formal24e_dense_bptt0_seed1`）。契约自检已跑通 `contract PASS: bptt=0 seed=1`。备查 §109。
   - 两条硬性规则自动满足：runtime 入口 ⇒ anomaly off；jit eval（sha `af4079a3…`）。提速审计见 §109.5：**对本次复刻唯一「确定不改语义」的加速即这两条**，其余候选（find_unused_parameters、NCCL P2P、determinism、burn-in skip、val 并行、bs4、backbone 复用）要么改复刻同一性、要么需 A/B/等价验证，均不并入本 run。

## 训练效率

1. 加快每个 epoch 的 validation（当前约 61 min/epoch，其中 val 前向 ~10 min / IoU+eval ~1 min / ckpt ~1.6 min）。
   - **⚠️ 2026-10-15 重新实测（§104.25，现役 BPTT0+GP-MSF run）：这组旧数字已过时。** 现役每 epoch **64.9 min**，其中 train 53.4 min、ckpt 写盘 **1.2 s**（可忽略）、val 前向 **≈3.3 min**（7.8 sample/s × 2040）、**IoU+AP 后处理 ≈8.2 min（纯 CPU 单核，GPU 0–2% 空转）** ⇒ **val 全段 11.5 min = 17.5% 墙钟，最大单块是 eval 后处理而不是 val 前向或 dataloader**。可选项中收益最高且不动模型的是把 `calculate_iou_partly`（`kitti_utils/eval.py:507`，串行 num_parts + numba-CPU）并行化 / 只在 ep12-16 窗口算全套 IoU。
   - **除缓存外的其余余量（§104.25.G 完整表）**：`find_unused_parameters: True→False`（~1–3%）、去 `NCCL_P2P_DISABLE/NCCL_IB_DISABLE`（~1–3%，需 A/B）、去 `--deterministic`（~3–8%，放弃 bitwise 复现）、burn-in 帧跳过 RSSM decoder/output_proj/KL（**2.4%，零风险**）、同样本内 4 次 backbone 前向复用（唯一未否掉的结构性收益）。**已实测否掉**：合并 `grid_sample` 调用（前向 2.064→2.133 ms、反向 13.344→12.916 ms，噪声内）；**已判不可行**：burn-in 跳过整个 GP-MSF（会改 RSSM h/z 递推数值）。
   - **val batch size 已完成（2026-09-26，§51）：等效但收益有限**——bs=4 为上限（bs=6 OOM），
     端到端仅 1.18x；完整数字见文末归档「五、训练补充 / 训练效率」。
     **真正的瓶颈是 dataloader，不是 batch size**。
   - **下一步：`workers_per_gpu` 2→4（未执行，约省 51 ms/sample）**：loader 单独耗时 workers=2/4/8 =
     111.2/59.9/34.1 ms/sample，占端到端约一半；worker 增加会与训练侧抢 CPU
     （实测 workers=8 端到端反而回落到 1.14x）。
   - **`evaluation.interval` 1→2（未执行，零风险项）**：与 `checkpoint_config.interval=2` 对齐；
     奇数 epoch 的 val 本就没有落盘权重、进不了 best saved，改动后每个保留点数值完全不变，
     只是 ep12-16 窗口从 5 点变 3 点。当前 run 仍按 interval=1 跑。
   - 附注：离线 eval harness 比训练内 EvalHook 低约 2.2 个 3D 点（2D 完全一致），原因未追（§51.5）；
     横向对照请统一只用一种来源。
   - 口径约束：若启用 interval 改动，seed1 与 seed2 会跑在不同代码/config 版本上；最稳做法是
     seed1 跑完后、seed2 起跑前改，并在 `training_runs_full.md` 记录该差异。

## 方法探索

> **总作战地图（2026-10-25）**：全部证据的交叉验证底账（E01–E30）、17 个瓶颈卡
> （BN-01~BN-17，各含完整分支树）与一个月排程/决策闸门统一在
> `docs/bottleneck_audit_and_month_plan_20261025.md`；预测线细节以
> `docs/prediction_line_plan_20261025.md` 为准，具体实验判据以各预注册为准。
> 该文档 §9 记录的未入账事项已基本回填：SWA pilot 负结果 → training_runs_full §161（2026-10-25）；
> B 线 N4 重基线 → §163；近失带 Arm1 → §164；A6a → §165；C3 高度分箱 → §166；
> Cyclist 损伤判别 + seed 噪声地板 → §167（2026-10-27）；Drop-Pred → §160、MO-1 → §162
> 均已结算（MO-1 为 UNRESOLVED，scale-attribution 只读诊断 wrapper 不改变判决）；seed1 校准、
> C3 与 A6a 机制审计已回填 §168。seed2 已完成并冻结三 seed 论文基准 `37.8594 ± 0.8128`（§174，2026-10-29）。
> 2026-11-11 完整性复查补遗：klonly_laca_gc 臂（2026-11-07，此前仅以交接注记存在）已补记 §218；
> §209/§212 撞号与 §211.0/§211.4 误插已在 training_runs_full 归位并加勘误标识
> （§209-探针/§209-inline、§212-Bb/§212-ws）。

### 近失带几何修复线（A 簇：可微旋转 3D IoU 回归损失）

- **已否**：Arm1（全类加性 IoU 项，w=1.0）ep12–16 `+0.699` / ep12–18 `−0.081` 双口径异号
  ⇒ 判负；同轮机制审计给出「Car 近失带转 TP 是真的」（预算内 Car TP 也 `+78@k=5`）。
  2026-10-27 的 CPU 逐 GT 判别（`training_runs_full` §167）把 Cyclist 损伤定位到 0.25 带的
  边际候选池（`geoOnly 148/205`、`scoreOnly 2`、top-k=5 `−71 TP`），既不是置信度路径，
  也不是 Cyclist 自己的 IoU 梯度。2026-10-28 的 seed1 校准进一步给出本 config 的
  `Δ5(Cyc loose)=−2.6080`，低于预注册 `4.0` 阈值，因此不触发“机制叙事未确立”条款。
  但前提未被证成的两条路线仍**不启动**：结构隔离 `cyc_bbox_branch` 与 threshold-aware hinge。
- [x] **A6a（类别条件 IoU，Cyc=0）已完成：判 H3，按用户决定停在 ep20（未跑满 24e）**。
  结算（文末归档）：ep12–16 `−0.4349`（n=5）/ ep12–18 `−1.0655`（n=7）双口径同号负，
  Cyc `−5.32`/`−6.25`，全轮峰值与 best saved 均为 `40.4048@ep14`；主端点判
  **NOT RETAINED**（Car 独涨 `+3.11` 不足以过 Overall ≥ +1.0 门）。
  过程事实：2026-10-26 06:06Z 启动；ep2 曾因退化框 `union=0` 崩溃，用
  `sanitize_boxes`（对正常框逐位恒等）+ 无原地写法修复后重启（崩那次归档
  `..._crash_ep2_nanfix`）。ep20 val `37.035` + `epoch_20.pth` 于 17:54Z 落盘后人工停止，
  17:58Z 结算（`overnight_monitor_20261026.md` 的 FINAL 行）。
- [x] **裁决后分支已定**：H3 ⇒ A 簇降级，转 **C3 高度分箱**（A6a 停后立即启动 24e 正式 run，
  见 `docs/c3_height_binning_prereg_20261026.md` §8 与本文「近期运行状态」首条）。
  分支树与每日台账见 `docs/geometry_improvement_plan_20261025.md`。
- [x] **补账已完成（2026-10-27）**：B 线 N4 重基线 → `training_runs_full` §163、
  Arm1（含 ep16 同轮机制审计）→ §164、A6a（含 ep2 崩溃与 nanfix 偏差声明）→ §165。
  三节保留了逐 epoch 曲线、逐类拆解、81 项 AP 散度、训练动力学与机制归因；数值摘要采用当时的
  旧窗口/峰值口径，现行引用统一按 v2 的 Peak-3 Mean / Best Val / ep12–16 mean+median 重算。
- [x] **C3 ep16 机制端点审计已完成（2026-10-28）**：C3 vs seed0 同 epoch，独立 replay。
  Cyclist near-miss 中位 `|Δh|` `0.28 m→0.20 m`、Car `0.20 m→0.16 m`、Ped `0.11 m→0.10 m`；
  高度信息确实被取用。但 Cyclist TP `1014→936`、near `558→376`、miss `422→682`，说明大量框被
  推入 miss 而非跨到 TP；负 AP 归因于 BEV/深度/候选几何整体恶化，不是“高度无效”。
  证据 `docs/evidence/c3_mechanism_audit_ep16_20261028.json`；记录 §168。
- [x] **A6a best saved（`epoch_14.pth`）同 epoch 审计已完成（2026-10-28）**：对照 seed0 ep14，
  同工具同口径。Car near `567→527`，仅降 `7.1%`，预注册 `≥20%` 机制门 **FAIL**；
  Cyclist near `679→491`、TP `804→1006`，但官方 Cyc loose replay `48.1478→45.4479`
  （`−2.6999`）。CPU 判别：lost TP `103` 中 `geoOnly 80`、`scoreOnly 4`、`both 14`、
  `neither 5`；top-k `k=1/3/5` Cyc ΔTP `+97/+119/+148`，每帧 `n>0.1` 检测数 `11.32→8.47`。
  结论仍是候选池/排序问题，不足以启动结构分支或 hinge。
  证据 `docs/evidence/a6a_mechanism_audit_ep14_20261028.json`、
  `docs/evidence/cyclist_damage_decompose_a6a_ep14_20261028.json`；记录 §168。
- [~] **基线 seed2 24e 运行中（2026-10-28T02:50:43Z 启动）**：唯一变量 `seed 2`，预注册
  `docs/n3_seed2_replicate_prereg_20261028.md`。目的仅为补齐论文主表三 seed mean±std；
  结算前不启动新的结构臂。Car@0.5 是三 seed 后唯一允许继续讨论的跨臂同向信号，但必须先另写
  单变量预注册，不能直接把 seed0 上的四臂读数当成 n=3 证明。

### 完整 detector Q integration matched 24e（已截断、判负归档）

- [x] **`q_integration_matched24e_n3_bptt0_seed0_20261029_r2` 诊断完成：NOT RETAINED**：
  attempt 1 在 ep1 约 100–149 iterations 因 nonfinite decoded Q box 退出；guard 修复后
  attempt 2 跑至 ep21 时按用户要求停止，保留 ep1–20 val 与 ep2–20 checkpoint。
  ep12–16 Overall 3D moderate `38.1499`（n=5），对 seed0 `−0.3954`、对三 seed 均值
  `+0.2905`，候选门 FAIL。固定 ep18/ep20 的同 checkpoint Q-on−off 为 `+0.4773/+0.2927`，
  但同一 Q-off 权重相对 seed0 `−2.6244/−1.4064`，说明 Q 辅助梯度损伤共享表示。
  不做 Q seed 扩展；后续若继续 Q，必须另写“只训练 Q / 共享特征停止 Q 梯度”的隔离预注册。
  证据 `docs/evidence/q_integration_matched24e_stop_ep20_20261029.json`，记录 §171。

### Doppler action 注入 gate（ep18 confirmation 已 FAIL，冻结关闭）

- [x] **`motion_doppler_action_6e_gate_20261030` 完成**：ep6 val 后 watchdog 正常停车，
  ep1–6 val 与 checkpoint 全齐。ep4–6 Overall `+1.2784` vs seed0（`+1.5509` vs 三 seed
  均值），但 ep5/ep6 连续低于 baseline、峰值低 `0.9201`，Cyc loose `−6.5566`。
  `POSITIVE_SIGNAL_BUT_UNSTABLE / NOT_RETAINED`；不扩 seed，不直接跑组合。
  证据 `docs/evidence/doppler_action_6e_gate_20261030.json`，记录 §176。
- [x] **`motion_doppler_action_6e_gate_20261030` ep6→24e confirmation 已结算：FAIL / NOT RETAINED**：
  `08:36:29Z` 从 `epoch_6.pth` 恢复，`16:00:02Z` 在 ep18 完整窗口后受控停止；
  ep12–16 Overall `37.1530` 对 seed0 `38.5453`（`−1.3923`），ep12–18
  `37.1328` 对 `39.2083`（`−2.0756`）。Cyc loose `−5.6568/−6.0669`，且 Cyc BEV
  `−5.7783/−6.2032`、Cyc 2D `−5.4705/−5.7645`，说明不是单纯 3D 回归；81 项 AP
  `30正/51负`、`27正/54负`。峰值 `40.7693@ep9` 低于 baseline `42.1409@ep9`。
  证据 `docs/evidence/doppler_action_resume24e_ep18_fail_20261030.json`，记录 §178。
- [x] **Q-only ep24 三 producer 复验完成：GO（§179）**：GPU5/6/7 三 run 均正常 exit 0，
  Q 训练 seed 固定 0、4e cosine；三个 checkpoint 的 1,125 个共同非 Q tensor 全部与
  producer 逐 tensor bit-identical。Overall 3D moderate Δ `+0.5933/+0.4698/+0.9258`，
  **均值 `+0.6630`，3/3 为正**；Overall BEV `+0.5734` 也为 3/3 正。Truck strict
  `+2.3912`（3/3 正），Car strict `+0.4804`（2/3 正，seed1 `−0.4564`）；Ped `+0.0080`、
  Cyc strict `−0.0412`，保护门 PASS。81 项按三 seed 均值 `35正/46负`，Car loose/2D 有回退，
  不能写成全指标胜利。证据 `docs/evidence/qonly_ep24_three_producer_20261031.json`。
- [x] **matched-GRU Q-only ep24 三 producer AP screen 完成：GATE_FAIL / NOT_DEPLOYED（2026-11-03，§197）**：
  三 run 均正常完成，1,106 个共同非 Q tensor 逐位不变。Q-on−off Overall 3D moderate
  `+0.0424/+0.2069/+0.3729`（均值 `+0.2074`，3/3 正），但 Overall 2D
  `−0.3504/−0.6924/−0.8141`，seed1/2 击穿 `−0.50` 保护门；81 项三 seed 均值
  `16正/65负`。RSSM+Q−GRU+Q Overall 3D 为 `+0.5509/+0.2629/+0.5529`，均值
  `+0.4556`、95% CI `[+0.1743,+0.7369]`，RSSM+Q 保持更优工程基座。
  证据 `docs/evidence/qonly_gru_ep24_three_producer_20261103.json`。
- [x] **Regression-only RSSM counterfactual 完成：DEPENDENCE_CONFIRMED / POLLUTION_UNRESOLVED（2026-11-03，§198）**：
  seed0 ep24、完整 2040 帧；分类/quality 保持 fused，只将 bbox/direction 改为
  pre-RSSM。raw coverage `−17.7863 pp`、official final TP `−1237`、same-protocol
  Overall 3D AP `−17.6151`，81 项 `3正/78负`。部署 geometry 依赖 RSSM fused BEV；
  但 pre-RSSM 对已训练 conv_reg 属 OOD，不能据此判断 residual 在训练期是否有害。
  证据 `docs/evidence/regression_only_rssm_counterfactual_ep24_seed0_20261103.json`。
- [x] **candidate-level RSSM/GRU geometry probe 完成：GATE_FAIL / NO CARRIER（2026-11-03，§200）**：
  corrected N3/BPTT0 seed0 ep24、1,000 train + 2,040 val 帧，GPU5/6/7 三 shard 均完成
  parity/state 门。RSSM P1−P0 decoded IoU `+0.030013`，且比 shifted state
  `+0.043305`、比 GRU P2 `+0.015479`（P2 相对自己的 GRU P0 为 `+0.014534`），
  说明 state 有非噪声信号；但 Truck uplift `−0.005812`、overall net crossings
  `−54,540`，near-threshold 子集 P1 还比 P0 mean IoU `−0.012834`、crossings
  `−170`，机制门失败。不实现 zero-init carrier，不跑 seed1/2，不扫 ridge
  alpha/range/class weight。证据
  `docs/evidence/candidate_geometry_probe_ep24_seed0_20261103.json`。
- [x] **RSSM candidate-quality 预注册与三 producer 启动（2026-10-31，§181）**：
  `docs/rssm_quality_readout_prereg_20261031.md` 已在开跑前冻结；源码 `e8849c9`，
  GPU5/6/7 三 run 已进入 ep1，runtime receipt 为 `running / anomaly off`。首轮曾因
  fusion `(216,248)` 与 head `(248,216)` 的规范转置缺失而快速失败；修复只接受这一种
  精确转置、其他空间错配继续 fail closed，定向测试 `5 passed`，失败目录已归档。
- [x] **RSSM candidate-quality 结果 gate（三 producer 4e + 四路部署读数，§181）**：
  正确裁决 **MECHANISM_GO / NOT METHOD_GO**。`real−zero Overall 3D`
  `+0.4104/+0.7729/+0.4218`，均值 `+0.5350`，3/3 正；`real−shift` 均值
  `+18.3772`，空间错配会破坏 Car/Truck quality。`real−qoff`
  `+0.3542/+0.4468/+0.8008`，均值 `+0.5339`，但低于 Q-only `+0.6630`
  且 3/3 均低于各自配对控制，故不得升级主方法。81 项中 real−qoff 仅
  `26/26/28` 为正，Overall 2D 均值 `−0.1868`。
- [x] **评估 harness 的 context-mode 漏传已修复并重评**：首轮 `zero/shift/real`
  三路 result SHA 在每个 seed 内完全相同；根因是 supervisor `run_eval` 忽略第三参数，
  未把 `rssm_quality_context_mode` 传入 `--cfg-options`。提交 `d3d31d4` 后重新执行
  3×4 路评估，旧目录/verdict 全部归档为 `*_wrong_context_mode_20261031`，81 项均有限。

### Dense-head corrected G matched 实验（4e 已执行并否决；待低学习率 schedule calibration）

- [x] **以 `e95971c0166af95b9f94a03c587c59d432af3bde` 为 C0/G 共同源码基点跑 matched 对照**（训练记录 §141.5；运行结果 §142；post-fix 回放审计 §143）。
  - 结果：C0 ep1–4 Overall 区间均值 `37.7000`（实际跨度 4 epoch，`n=4`）/全轮峰值 `37.9860 @ ep4`；G `35.7207`（`n=4`）/`36.0140 @ ep4`；G−C0 区间均值 `−1.9792`。`459f3f2` post-fix ep4 回放 G−C0 Overall `−2.0102`，未推翻负结果。
  - 关闭边界：当前配置下，已发现的数据流与几何契约问题完成静态实现及定向回归闭环，具备进入实验阶段的条件。该结论**不证明** corrected G 提高 AP、短期 head-only 训练足以适应新 anchor 网格，或修复后模型可直接与旧源码历史结果比较；这些只由 matched 实验回答。
  - 固定项：C0/G 必须共用同一 checkpoint、同一 producer、同一评估范围、同一数据顺序和同一训练预算；不得在不同源码快照或不同 eval contract 下拼接结论。
  - 启动检查：corrected G 的 runtime smoke 用于实验启动前确认接线/运行事实，不属于静态审查未完成项，也不能替代 matched AP 对照。
  - 交付：C0/G 完整逐 epoch 曲线、**Peak-3 Mean / Best Val / 窗口 mean+median**、逐类别 AP、runtime receipt，以及唯一变量和源码/config SHA。
- [x] **C0 低学习率 schedule calibration（2026-10-22 完成，PASS）**：预登记见
  `docs/dense_head_lowlr_c0_prereg_20261022.md`；配置为
  `configs/r4det/TJ4D-R4Det_dense_head_c0_lowlr_calibration_20261022.py`，只改 `lr=2e-5`、`max_epochs=2`
  并保留 `cumulative_iters=6`、source checkpoint、dense-head-only 与全部数据和几何契约。GPU4 运行
  `2026-10-22T07:15:13Z → 10:53:02Z`，PID `189372`，receipt 为 completed / exit_code=0 / anomaly off。
  完整结果与证据见训练记录 §144 和 `docs/evidence/dense_head_c0_lowlr_2e_20261022.json`。
  - Overall 区间均值 `37.0969`（实际跨度 ep1–2，`n=2`）/全轮峰值 `37.3278 @ ep2`；best saved
    `epoch_2.pth`，Overall `37.3278 @ ep2`。
  - 相对同源码 fresh source：Overall `+7.0741`、Car strict `+11.5121`、Truck strict `+7.0851`、
    Cyc strict `+0.7262`、Ped loose `+5.9630`；全部高于预登记 retention floor。
  - fresh source Overall `30.2537` 与 historical `42.1124` 差异很大；gate 只使用同协议 fresh source，
    C0 的绝对增益不得与 historical 三卡结果混比。
- [x] **同一低学习率 schedule 重跑 matched G（2026-10-22 完成，FAIL）**：
  `lr=2e-5 × 2e`、`cumulative_iters=6`，与 §144 C0 共用 source checkpoint/数据/评估；restart1 为
  `/data/lurui/work_dirs/dense_head_lowlr_g_2e_20261022_restart1`，receipt completed / exit 0 / anomaly off。
  ep1–2 均值 Overall `32.8177` vs C0 `37.0969`（`−4.2793`），Car `−6.5780`、Cyc strict `−3.5062`、
  Ped loose `−9.1510`，Truck `+0.8766`；全轮峰值/best saved 均为 Overall `33.2014 @ ep2`。预登记
  geometry gate FAIL，拒绝 longer-G/Q。详见 §147 与
  `docs/evidence/dense_head_lowlr_g_2e_20261022.json`。

### 结构级候选池（2026-10-13 核验；训练记录 §89/§90）

> 完整结构、hypothesis、风险与消融：`docs/rssm_architecture_options_20261013.md`。
> 下列 `[ ]` 指**完整候选仍待验证**，不是把已有模块/旧失败实验重新记成未做。
> “未发现训练归档”限定本项目完整训练记录；代码存在不代表已接入当前 RSSM 主线或已训练成功。
> **七项均未因本次文档更新获准实现/开训或新增排程**；A2-R 续训、F1 排队保留原审批。

### readout 重设计与预测监督双臂（2026-10-16 立项记录，依据 §104.37/§104.38/§105 审计）

> 2026-10-16 用户指令立项记录。**两臂均未实现、未预登记、未排程**；实现与开训仍须先过本节门禁并另写预登记
> （差异键冻结、冒烟门、单变量契约）。现役 arm A（BPTT1）不得热改。

- [x] **臂 P：BEV 空间潜预测一致性监督（LeWM 式，现有 readout 上直接加）—— 判负归档（§107.8，2026-10-17）**
  - **状态：判负归档，不立项、不预登记、不排程。** go/no-go 闸由 arm A（BPTT1+GP-MSF）ep18 上的
    §107 探针直接构成；arm A 是与 43.1449 基线单变量（只换融合 + BPTT0→1）的一格，最强的一格。
    **设计完成（2026-10-16）但从未实现；机制缺口已由实验 1 定量测出（§107，2026-10-16），验收门已换成已测基线。**
  - **go/no-go 闸结果（§107.8，2026-10-17 02:38 UTC）**：arm A ep18（BPTT1+GP-MSF，同探针同口径）上
    next_frame 轴 frame 2：prior `cal_r2` = **0.5134**（较 mainline ep16 的 0.4917 微升 +0.0217），
    但仍**低于 `posterior_now` 的 0.5925**，更**低于 mainline `posterior_now` 基线 0.5553**；
    逐元素 `win` = **0.437**（仍 < 0.5，与 mainline 0.439 几乎不动）；two_step `win` = 0.454 恒定 < 0.5。
    三条门槛（§107.6-2）**一条都没过** ⇒ **判负归档**。
  - **机制级归因（AGENTS.md 要求）**：prior 的梯度来源被 free-bits KL 切断（§105 审计：99.8% 元素零 KL 梯度）
    + 无任何重建/未来预测目标 ⇒ 训练只施加"贴近 posterior"约束，而 posterior 自身已被 §107 证明是 h_t 的有损副本
    ⇒ prior 永远学不到超出 h_t 已含信息的新内容。**在现役 RSSM 结构上给 prior 加辅助预测监督的前提
    （prior 至少在结构上能被引导到预测方向）在 arm A 上仍未满足。**
  - **GP-MSF + BPTT1 没有改变 prior 的性质**：prior 与 posterior_now 同比抬升（prior +0.0217 / rival +0.0372），
    说明 GP-MSF 与 BPTT1 改善的是 BEV 特征整体的可预测性（更平滑的时序特征让一切预测器都更准），
    而非 prior 本身的预测能力；`cal_gap` 反而从 −0.0636 扩到 −0.0792（劣势不减反增）。
    same_frame 假象依旧（prior cal_r2=0.8791、win 0.774，shared-h_t 免费相关性，h=1 时立刻跌到 0.5134）。
  - **依据（设计期保留，作机制归因上下文）**：KL 逐元素 `clamp(min=free_nats)`（`rssm_fusion.py:353-355`）
    + 99.8% 元素零 KL 梯度（§105 审计）⇒ prior 唯一梯度来源被切断、无任何预测压力；
    §104.32.1 BPTT0 递归边零梯度 ⇒ 最省力解 `h_t ≈ g(当前观测)`；
    `shuffle_z` −13.71 AP 证明 head 对 z 内容极度敏感 ⇒ z 内容改进可穿过现有 readout 契约转化为 AP
    （这是臂 P 不需要等臂 R 的理由：辅助损失不改部署路径，不在 §104.38.9 的降维门管辖内）。
    **§107 实测把上面这条推理变成了测量**：冻结 ep16 上 prior 与 posterior 同帧 cal_r2 = 0.9028（共享 h_t），
    但做样本外预报时 h=1 cal_r2 = **0.4917** < 平凡 persistence `mu_q(t)` 的 **0.5553**（逐元素胜率仅 **0.439**），
    h=2 同样输（0.2529 vs 0.3106，win 0.454）⇒ **prior 目前不具备预测能力，缺口真实存在且可复测**。
    **§107.8 arm A 复测**：next_frame prior cal_r2=0.5134 < posterior_now 0.5925（win 0.437），
    two_step 0.3065 < 0.3756（win 0.454）⇒ arm A 也未过闸。
  - **改动（设计留存，未实现）**：新增小 conv predictor `g(h_t, z_t) → ê_{t+1}`，损失 `‖ê_{t+1} − sg(e_{t+1})‖²`
    （e_t = `self.encoder(feat)`，`rssm_fusion.py:697` 每帧已有；挂点用 folded 窗口历史帧的 KL+recon 槽位，
    `R4Det.py:1568-1578`）。**辅助损失、不改部署路径**；权重为唯一新增超参，初值须预登记。
    **§107.3-5 追加的设计约束**：latent 的样本特异分量是**均值回复**的（一阶外推最优增益 0.48，h=2 时 0.30，
    原始尺度外推过冲 2–3.3×）⇒ predictor 不得用固定系数外推，必须带可学习增益/幅度。
  - **验收门（数值基线来自 §107，同一探针 `probe_prior_prediction.py` 同参数重测）**：
    ① 冒烟：grad_norm / stat_* 不塌、预测损失下降且非塌缩解（ê ≠ 常量图；§107.5 冷帧对照已给出
    「常量图 ⇒ specific_r2 与 gain 恒为 0」的判别器，可直接复用）；
    ② **机制（核心门，已测基线）**：next_frame 轴 frame 2 上 prior 的 `calibrated_specific_r2`
    从 **0.4917** 抬到**高于** `posterior_now` 的 **0.5553**，且逐元素 `win_rate` **> 0.5**（基线 0.439）；
    two_step 同步（0.2529 → **> 0.3106**）；同时 same_frame 的 `stat_mu_diff_sq` 必须**真实增大**
    （基线 ≈0.0072）而不是继续贴 0——否则只是换了个方式复制 h_t；
    ③ AP：12e 同轮自比超同轮基线。任一条不过 ⇒ 臂 P 判负并按负结果归档（须给机制归因）。
    **arm A ep18 实测：next_frame prior cal_r2=0.5134 < 0.5925（rival），win=0.437 < 0.5；two_step 0.3065 < 0.3756，win=0.454；门槛 ② 不过 ⇒ 判负。**
  - **附带疑点（§107.4，另立探针级条目，不需训练）**：`align_z` 输出 `z_aligned`（= ConvGRU 的输入 `x`，
    `rssm_fusion.py:687-690`）对 `mu_q(t)` 的逐通道 specific 解释力只有 cal_r2 **0.099**（最优增益 −0.012），
    而未对齐的 `z_{t-1}` 原样复制是 **0.557**。**口径警告**：`z_aligned` 通道已被 deform conv 混合，
    逐元素 R² 会系统性低估它，本探针未做通道混合不变检验 ⇒ 只能记作疑点，**不得**写成「对齐毁掉信息」。
    需要的检验：reduced-rank regression / CCA / 训练一个线性 readout。排在臂 P 之后（臂 P 已判负，此疑点仍可独立做）。

### 其他研究与工具待办

- [x] **论文机制重审与六 run 原始证据审计完成（2026-11-04，§201，CPU）**：
  六 run 24×81 AP、receipt、log SHA256、三窗口配对与 KL clamp 复核完成；16 tests passed。
  输出 `docs/evidence/rssm_paper_evidence_audit_20261104.json`；研究主线与 DL-0 草案已落盘，
  未训练、未改网络；六篇近邻仅完成原始摘要级核验，不冒充全文新颖性结论。

- [x] **2026-11-03：Ped-only frozen quality head 4e FAIL / NOT RETAINED（§199）**：
  仅将 `iou_score_classes` 从 `[2,3]` 改为 `[0]`，frozen producer 上只训练 `conv_iou`，
  GPU4 4/4 epoch 完成。固定 ep4 Overall 3D `37.4709` vs qoff `37.7956`（`−0.3247`）；
  Ped 3D strict `0.0810` vs `0.0985`（`−0.0175`）、loose `23.7874` vs `25.1331`
  （`−1.3457`）。全 2040 帧候选审计中 Ped baseline coverage `54.1625%` vs qoff
  `54.3631%`（`−0.2006 pp`），score–IoU Spearman `0.3702` vs `0.3913`；机制门和 AP 门
  同时失败。预注册关闭该路线，不扫融合指数、类别权重、epoch 或 seed。证据
  `docs/evidence/ped_quality_qonly_ep24_seed0_20261103.json`。
- [x] **2026-10-31：Q-only ep24 三 producer 复验 GO（§179）**：Overall 3D moderate Δ
  `+0.5933/+0.4698/+0.9258`，均值 `+0.6630`、3/3 正；Overall BEV 均值 `+0.5734`、
  3/3 正。Truck strict 均值为 `+2.3912`，Car `+0.4804`（seed1 `−0.4564`）；
  Ped `+0.0080`、Cyc strict `−0.0412`，保护门 PASS。三个 checkpoint 的 1,125 个非 Q
  tensor 全部 bit-identical；81 项按 seed 均值 `35正/46负`，不称全指标胜利。证据
  `docs/evidence/qonly_ep24_three_producer_20261031.json`。
- [x] **2026-10-30：Doppler ep6→24e confirmation 在 ep18 FAIL STOP（§178）**：ep12–16
  Overall `38.5453→37.1530`（`−1.3923`），ep12–18 `39.2083→37.1328`（`−2.0756`）；
  Cyc loose `−5.6568/−6.0669`，且 Cyc BEV/2D 同幅恶化；峰值 `40.7693@ep9 < 42.1409@ep9`。
  action available=1、非零且数值健康，但 action 幅值持续增长时指标反向，裁决
  `NOT RETAINED`。证据 `docs/evidence/doppler_action_resume24e_ep18_fail_20261030.json`。
- [x] **2026-10-30：Doppler action 6e gate 完成（§176）**：ep4–6 Overall
  `36.7421→38.0206`（`+1.2784`，n=3），三 seed 上下文 `+1.5509`；BEV `+1.1900`、
  2D `+0.4617`。Car `+1.9039`、Truck `+4.2883`、Ped loose `+5.4783`，Cyc loose `−6.5566`。
  ep5/ep6 连续低于 baseline，峰值 `39.3100@ep5 < 40.2301@ep6`；action 六轮全程有效但
  裁决为 `POSITIVE_SIGNAL_BUT_UNSTABLE / NOT_RETAINED`。证据
  `docs/evidence/doppler_action_6e_gate_20261030.json`。
- [x] **2026-10-29→30：A11 Car-only rotated-3D IoU 完成并判负（§175）**：seed0 DDP3，
  ep20 受控停止。ep12–16 Overall `38.5453→39.3295`（`+0.7842`），ep12–18
  `39.2083→39.6568`（`+0.4485`）；Car strict `+3.1783/+3.6519` 过门，Truck
  `+1.5605/+0.6737`；但 Ped loose `−0.1367/−1.1194`、Cyc loose `−1.4652/−1.4121`
  破坏保护门。ep14 replay Overall `+2.8542`、Car `+7.4098`；Car TP `1951→2080`，
  near `503→461`（仅 `−8.35%`），机制门 FAIL。证据
  `docs/evidence/n3_arm11_caronly_iou_seed0_stop_ep20_20261030.json`。
- [x] **2026-10-26：A6a（类别条件 IoU，Cyc=0）完成，裁决 H3**（自动归档）：ep12–16 `38.1104` vs `38.5453` （`-0.43`，n=5）；ep12–18 `38.1429` vs `39.2083` （`-1.07`，n=7）；全轮峰值 `40.4048@ep14`；best saved `40.4048@ep14`；逐类 ep12–16：Car `+3.11`、Pedestrian `+2.06`、Cyclist `-5.32`、Truck `-1.59`；逐类 ep12–18：Car `+2.95`、Pedestrian `+1.06`、Cyclist `-6.25`、Truck `-2.02`。checkpoints [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]；run 目录 `/data/lurui/work_dirs/fgfull_N3_no2d_igdr_bptt0_iou3darm_clsw_seed0_20261026`。**已补记：`docs/training_runs_full.md` §165。**

- [x] **2026-10-25–26：近失带几何 Arm1（全类可微旋转 3D IoU 回归损失）完成并判负**：
  GPU5/6/7、seed0、DDP3；相对 N3 BPTT0 postfix 基线**只**加 `loss_bbox3d`
  （`RotatedIoU3DLossLidar`，w=1.0）。区间均值 ep12–16 `39.2445` vs `38.5453`
  （`+0.6992`，n=5）、ep12–18 `39.1276` vs `39.2083`（`−0.0808`，n=7）⇒ 双口径异号
  且均未过 `+1.0` 门，判负。逐类（ep12–18）：Car `+5.296`、Truck `+1.431`、
  Ped `+0.056`、Cyc `−7.105`；ep12–19 八轮 Car 全正、Cyc 全负（稳定的类别重分配）。
  全轮峰值 `41.1836 @ep5`（基线 `42.1409 @ep9`）；best saved `40.5030 @ep8`
  （基线 `41.3900 @ep18`）。ep20 主动停止（两窗口已定档、峰值不可翻）⇒ 曲线 ep1–20，
  非 24e。同轮机制审计（ep16 臂 vs ep16 基线，各 2040 帧）：Car TP `1914→1965`、
  near `573→499`（机制确实生效）；Cyc near `558→480`、miss `422→522`（框被挤出
  0.25 带，rec@.25 `78.8%→73.8%`，`|dxy| 0.23→0.30 m` 恶化而高度 `0.28→0.18 m`
  改善）；Truck 持平；Ped TP `72→88`。产物：预注册
  `docs/nearmiss_geometry_arm1_prereg_20261025.md`、审计
  `/data/lurui/work_dirs/arm1_mechanism_audit_20261026/`、启动源码
  `..._iou3darm_seed0_20261025/source_at_launch/`；代码 `65e12cf`。
  **已补记：`docs/training_runs_full.md` §164。**
- [x] **2026-10-24–25：B 线 N4 重基线（B1）完成并判负，主线维持 N3**：GPU5/6/7，
  N4/BPTT0 postfix matched 24e，相对 N3/BPTT0 postfix：ep12–16 `37.4849` vs `38.5453`
  （`−1.0604`，n=5）、ep12–18 `37.4879` vs `39.2083`（`−1.7204`，n=7）；全轮峰值
  `38.5919 @ep10` vs `42.1409 @ep9`；训练跑完 ep20 并落 `epoch_20.pth`（16:19Z）后停止，
  val 覆盖 ep1–19（ep20 val 未落盘，为 Arm1 让出 GPU5/6/7）；B2（N4/BPTT1）取消。
  **已补记：`docs/training_runs_full.md` §163。**
- [x] **2026-10-19：BalancedPredictiveRSSM v2 12e 续筛完成（§135）**：GPU4 单卡 12e 筛选 run
  于 2026-10-19 13:09 UTC 干净完成。实际跨度仅 ep12、n=1 的区间均值 `39.7817`；全轮峰值
  `40.1773 @ep9`；best saved 同为 `40.1773 @ep9`。相对 v1 峰值 `−2.7517`、ep12 `−2.2509`；
  ep8 probe 判 `PRIOR_BELOW_PERSISTENCE`，ep12 probe 缺失。该 run 是筛选结果，不是机制 PASS，
  不转正式长训。
- [x] **2026-10-19–20：MCI-Pred 24e seed0 完成（§136）**：GPU5/6/7，2026-10-20 01:52 UTC
  三 rank `FINISH`。ep12–16 区间均值 n=5 为 `40.4694`；全轮峰值 `42.0882 @ep15`；
  best saved `41.6185 @ep16`；ep24 `39.0195`。相对 MCI-v2 seed0 ep12–16 均值 `+1.0908`，
  但相对其全轮峰值 `42.9447 @ep7` 为 `−0.8565`；Car `−2.5272`、Ped loose `+5.5067`。
  ep8/ep16 G2 probe 均缺失，机制 verdict 保持 `UNRESOLVED`。
- [x] **2026-10-18：固定互补读出两新 seed 复核完成（§123）**：reader 种子 20261019/20261020
  的 ep12–16 n=5 均值分别 `43.24290`（`+1.11410`）/ `43.29806`（`+1.16926`），全记录峰值
  `43.5257 @R_ep16` / `43.4918 @R_ep13`；Car 与 Truck 两 seed 五轮均正，Ped/Cyc 不变。
  两 seed 通过预登记 `+0.8` 收益保留门，原 `+2` 门均未过；同 source/已查看 val，属于复现证据，
  不是独立 source/数据确认。完整记录见 `docs/tj4d_readout_replication_results_20261018.md`。

- [x] **2026-10-17–18：GPU5/6/7 上一轮训练队列归档**：BPTT0+GP-MSF seed0 已干净完成
  （§104.24）；arm A BPTT1+GP-MSF seed0 于 2026-10-17 06:08 UTC 受控停止于 ep21
  （§104.40）；MCI-v2 seed1 于 2026-10-17 16:18 UTC 停在 ep19/iter1300（§106）。
  这些条目的逐轮 val、窗口均值与机制结论已移入训练记录，正文不再作为现役队列。

- [x] **2026-10-18：Anchor/proposal-instance/3D-query 文献核对与项目几何方案设计**（训练记录 §114；`docs/box_query_geometry_design_20261018.md`）：比较 Sparse4D/v2、TransFusion、CRAFT、RCM-Fusion、SparseBEV、RaCFormer、SpaRC、CVFusion 与两篇2026预印本；区分多seed gap/单dump oracle，明确真冻结、输出隔离、跨模态重采样和大效应筛选。仅文献/设计完成，方向2/4实现/正式训练未完成；0 GPU，无新AP。

### 2026-10-16 整理：正文迁入的已完成 / 历史条目

> 依文首「整理说明」从正文迁入；保留移入时的原始记录与出处，不再作为待办。训练明细以 `docs/training_runs_full.md` 为准。

#### 原「进行中（GPU 5/6/7）」已完成 / 历史条目

- [x] **阶段 0「历史到底有没有帮助」全 val 反事实电池已完成，归档为 §104.37**（2026-10-15 13:13–15:20 UTC，GPU 4 只读；未触碰 pgid 995373）：13 臂（10 主 + 3 深度）全 val 各 2040 样本，identity 门控 bit-exact、`state_sha` 零改动、跨进程预测逐位相同。**判据被否**：`shuffle_history` −7.18 AP、`reverse_history` −3.70、`shuffle_z` −13.71、`prior_only` −9.24、`current_only` −17.83、`zero_history` −20.46、`direct_only` −39.30、`zero_z` −39.53。历史深度收益在 **k=2 饱和**（k=0 24.41 → k=1 40.10 → k=2 42.27 → k=3 42.24）。真瓶颈是**残差量级 7.91× raw + 85.6% 样本无关公共图**，不是窗口长度。下一步（建议）＝推理期残差缩放/公共图扣除对照，先于 `seq_len=8`。**（2026-10-15 16:45–19:22 UTC 更新：该「下一步」已执行完并归档为 §104.38** —— 16 臂推理期反事实（residual scale α 扫描 + common-mode β 扣除 + 随机图/A-B 交叉两个对照，全 val，GPU 4 只读；未触碰现役 BPTT0 run **pgid 1339867**（三 rank，GPU 5/6/7，§104.31 续训后的存活进程）与 arm-A chain **pgid 1340073**；§104.21 时代的旧 driver pgid 995373 已被 §104.31 原地续训取代）。结果：用户 §7 判定表命中 **Case B（head 已依赖 residual 绝对幅度）**——canonical α=0.75 → 42.0423 只 −0.20，但 α=0.5 → 34.3706（−7.87）、α=0.25 → 22.2762（−19.97）、α=0 → 2.9495（−39.30）、α=1.25 → 37.3926（−4.85），**无可用平台**；**公共图不可扣**（β=0.25 −0.31 / β=0.5 −4.55 / β=1.0 → 2.7368，比残差清零还差；随机置换图 0.0784；mapA/mapB 128 交叉 2.7214/2.7612 ⇒ 非校准噪声）。⇒ §8 gating：**先重设计 readout 并重训**，h/z 降维（256→64）与 `seq_len=8` 都后置。另发现并修掉一个评估口径事故（`use_old_version()` 晚于 mmdet3d import ⇒ evaluator 静默降级，in-run 39.5118 vs canonical 42.2445，预测逐位不变），详见 §104.38.3/§104.38.10。）**（2026-10-16 补充：放大侧 α 扫描已闭合并归档为 §104.39** —— 峰值在 **α≈0.9**（42.7266，**+0.48**，12 个点里唯一正增益；但 BEV −0.21、Cyclist −0.61），1.1 −1.00 / 1.25 −4.85 / 1.5 −11.75 / 2.0 −26.10 / 3.0 −39.52 / 4.0 −41.51；`residual/raw` 在全部扫描点恒为 7.87、残差能量占比 94–99% ⇒ AP 变化不能用"残差占比"解释。**代码级根因**：`Anchor3DHead` 本 config `shared_stem=False`，`conv_cls/conv_reg` 是无 norm 的 1×1 卷积，融合输出到 logits 全链路无归一化 ⇒ `logits = W(feat + α·r) + b` 对 α **严格仿射**。⇒ readout 重设计的判据更新为：`residual/raw ≤ 1`、α 平台覆盖 [0.7, 1.3]、一阶敏感度 ≲0.5 AP/0.1α。）
- [x] **「4 帧只反传 1 次为何还慢 4–5 倍」真机逐步 profile 归因已归档为 §104.26**（2026-10-15 05:20–05:50 UTC，只读 + idle 单卡真 batch）：实测**前向 4 帧占 76%（1.23 s）、反向仅 24%（0.386 s）**；GP-MSF 每步只 0.35 s（21%），墙钟只 +8.6%；**「4–5 倍」= anomaly ON 2.58× × N=2→4 约 1.9× × BPTT1→0 1.19×**，其中最大项与 GP-MSF 无关。单卡 1.62 s vs 三卡实测 1.683 s ⇒ DDP 只差 0.07 s。**未触碰现役 run。**
- [x] **运行时耗时审计（2026-10-15 04:20–05:10 UTC，只读 + idle GPU 0 微基准）已归档为 §104.25**：现役 1.683 s/iter（data_time 3.4%）、epoch 64.9 min、val+eval 11.5 min（其中 IoU/AP 后处理 8.2 min 纯 CPU）、GP-MSF 模块级 120 ms 前向 / 608 ms 前向+反向、GPU 利用率 66–69%、算子 profile（grid_sampler 31.6% / elementwise 21.3% / sgemm 6.3%）。**未改动现役源码或配置，未触碰 pgid 995373。**

  - [x] **对照口径警告（已决，2026-10-15 04:52 UTC）**：用户指令「跑完直接续接 a 吧」⇒ 采用 **(a) BPTT1+GP-MSF 24e**（与 43.1449 基线构成**融合单变量**对照）。链路脚本 `me_rssm/sanity/chain_armA_after_bptt0.sh`（commit `0863b72`）已于 **04:52:09Z** 以 setsid 独立会话进入只读等待（首次 pid 1077979 → 06:40 重挂 1203453 → **08:40:20Z 再次重挂 pid 1289754，当前唯一存活 chain**；重挂原因 = chain 升级为 v2 driver + 显式 `rssm_bptt_steps` 契约，§104.29.3）：现役 driver 995038/pgid 995373 结束后，经 5 道守卫（GPU 5/6/7 全空、CPU 重放 spawn 指纹 = legacy、入口 flag 断言、`bptt==1` 契约、work_dir 干净）自动启动 arm (a)。work_dir `/data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0`，tag `formal24e_armA_bptt1`，预计 ≈30 h  ⚠️ 并注意：并行会话存在未提交的 `me_rssm/sanity/resume_gpmsf_bptt0_jit.sh`（08:42 仅 dry-run，未武装），若其真跑会**先杀 chain 再原地重启现役 run** ⇒ arm A 不会自动接续，需人工重挂。详 §104.23。**基线 `…_no2d_igdr_2x4_24e_seed1` 口径：区间均值 ep12-16 = 41.9185（n=5）；全轮峰值 43.1449 @ep15（该轮无权重落盘）；best saved 42.2904 @ep16。** 三个 run（seed1 基线 / 现役 BPTT0+GP-MSF / arm A BPTT1+GP-MSF）全部完成前不得下 GP-MSF 结论。

    - [x] **ep1 = 16.4442**（04:57:24 UTC，闸门 ≥5.0 **PASS**，余量 11.44）已记入 **§104.24.1**：三口径（窗口 n=0 / 峰值 16.4442@ep1 / best saved 16.4442@ep1）+ 逐类 3D/BEV 表 + 训练锚点 + KL 观察项。对照：塌缩臂 0.4622/0.2000/0.5177/0.4012，健康 legacy BPTT1 ep1 17.1547。
    - [x] **ep2 = 26.9294**（06:08:05 UTC，闸门 ≥10.0 **PASS**，余量 16.93）已记入 **§104.24.2**；**同栈 BPTT1 差从 −0.71（ep1）拉大到 −5.10（ep2）**（Truck 3D −8.85、BEV Car·Cyc −6+）；ep1 末 `kl_eff 29.3` 尖峰经 ep2 证为瞬态（回落 1.0–1.5）。观察项：ep3–ep6 若差距持续 ≥5，则 arm A 升为主线候选。
    - [x] **ep3 = 33.2489**（07:13 UTC，观察段无触发）已记入 **§104.24.3**：与 43.1449 基线**同 epoch 打平**（3D moderate −0.06 / hard −0.04），BEV/2D 仍落后 2.5–3.2；Car 3D +7.09 与 Truck 3D −1.65 对冲。三口径：窗口 n=0 / 峰值 33.2489@ep3 / best saved 33.2489@ep3。
    - [x] **ep4 = 36.5781**（08:18 UTC）已记入 **§104.24.4**：**首次反超 43.1449 基线同 epoch**（+2.15 3D moderate / +2.33 hard / +2.00 easy；BEV 由 −3.23 转 **+1.04**），仍落后 2D moderate −1.06。驱动项 Car 3D **+9.28**、Cyclist BEV +5.54；**强负项 Truck 3D −7.21**。posterior 未坍缩（post_std 0.12–0.14 / prior_std 0.34）。三口径：窗口 n=0 / 峰值 36.5781@ep4 / best saved 36.5781@ep4（`epoch_4.pth`）。**结论仍等 ep12–16 窗口，不提前停、不调参。**
    - [x] **ep5 = 33.95**（09:24:39 UTC，观察段无触发）已记入 **§104.24.5**：**首次相邻 epoch 回落（36.5781→33.95，−2.6281）**，与 43.1449 基线同 epoch 由 ep4 的 **+2.1450** 转 **−2.2703**；回落由 Car 3D −9.19 驱动，同期 Cyclist +3.31 / Truck +4.01 反向上升 ⇒ 类别方差再分配而非全面退化；数值侧无退化签名（loss 1.4489→1.3298、gn 6.43–7.07、`post_std` 0.117–0.140 vs `prior_std`≈0.34，未坍缩）。三口径：窗口 n=0 / 峰值 **36.5781@ep4** / best saved **36.5781@ep4**。**ep5 val 是本 run 最后一个由未 jit eval 产生的读数。**
    - [x] **ep6 = 35.3563**（10:39:21 UTC，观察段无触发）已记入 **§104.24.6**：**首个 jit eval 读数**；从 ep5 的 33.95 回升 +1.41 但仍低于 ep4 峰值 36.5781，对基线差由 −2.27 微收至 **−1.9691**；回升由 Car 3D +6.15 / Truck 3D +2.74 驱动、Cyclist 3D −7.46 回落 —— 与 ep5 互为镜像 ⇒ 类别方差再分配。**训练段 s/iter 1.642–1.758 与重启前一致**（§104.31 预期成立）。三口径：窗口 n=0（跨度 ep1–ep6，n=6）/ 峰值 **36.5781@ep4** / best saved **36.5781@ep4**（`latest.pth`=ep6）。**✅ jit 加速实测：val+eval 12.03 min（ep5，未 jit）→ 4.42 min（ep6，jit），每 epoch 省 7.61 min（−63%），24e 剩余 18 轮 ≈ 省 2.3 h。**
    - [x] **ep7 = 36.1336**（11:39:52 UTC，观察段无触发）已记入 **§104.24.7**：同 epoch 对 43.1449 基线 **3D moderate −2.40**（ep5/6/7 连续 −2.27/−1.97/−2.40，ep4 的 +2.15 未守住），但 **BEV moderate 仅 −0.35**、落后集中在 Car/Truck 3D 回归（各 −4.42）与 2D mod（−4.67）；posterior 未坍缩。三口径：窗口 n=0 / 峰值 36.5781@ep4 / best saved 36.5781@ep4。
- [x] **ep8 = 39.8744**（12:44:54 UTC，观察段无触发）已记入 **§104.24.8**：3D moderate 从 36.13 跳到 **39.87**，与 43.1449 基线差距 **−2.40 → −0.80**；**差距几乎全在 Car 3D（−5.90）**，Cyclist（+1.05）/Truck（+2.49）已反超；posterior 未坍缩。三口径：窗口 n=0 / 峰值 39.8744@ep8 / best saved 39.8744@ep8。
- [x] **ep9 = 40.7181**（13:44:55 UTC，观察段无触发）已记入 **§104.24.10**：差距 **ep7 −2.40 → ep8 −0.80 → ep9 −0.35**；easy −0.09、**BEV moderate 首次反超（+0.94）**；Truck（3D +5.44 / BEV +10.40）、Cyclist 3D +1.26 反超；落后收敛到 **Car 一类**（3D −4.10 / BEV −4.72），2D −1.21。三口径：窗口 n=0 / 峰值 40.7181@ep9 / best saved 40.7181@ep9。
- [x] **ep10 = 40.5409**（14:44:57 UTC，观察段无触发）已记入 **§104.24.11**：差距 **−0.35 → −0.21**，easy/hard 压到 −0.16/−0.09（实质持平）；**逐类落后位置翻转**（ep9 Car −4.10 → ep10 Car +6.59、Truck −5.59）⇒ 单 epoch 的逐类差是噪声主导，不能据此下"某类拖后腿"的结论；2D mod 波动大（−3.76）。三口径：窗口 n=0 / 峰值 40.7181@ep9 / best saved 40.7181@ep9。
- [x] **ep11 = 38.9518**（15:44:58 UTC，无触发）已记入 **§104.24.12**：**差距重新拉开 −0.21 → −1.69**（基线微降 40.75→40.64，现役 40.54→38.95）；Truck 连续两轮为最大负项（−5.59/−4.99）、Cyclist 转负 −2.22，Car 回到持平；KL 走完最终档 1.00，posterior 未坍缩。**§104.24.9 的"同相位"结论本轮出现反例**。三口径：窗口 n=0 / 峰值 40.7181@ep9 / best saved 40.7181@ep9。
- [x] **ep12–ep20 逐轮补记 + ep12–16 窗口首个正式读数** 已记入 **§104.24.13**：窗口均值（n=5）**3D moderate 40.6101 vs 基线 41.9185，Δ −1.3083**；easy/hard/BEV 的窗口 Δ 一致（−1.38/−1.28/−1.32），**2D mod −3.41**；窗口内逐点全负（−2.25/−1.55/−0.49/−1.32/−0.94），仅 ep14 在噪声带边缘。逐类落后位置继续轮换（无稳定落后者）。全轮峰值（至今）**41.8270 @ep15**，best saved 同上。
  - ⚠️ 该窗口仍捆绑 GP-MSF 融合变量（现役 GP-MSF+BPTT0 vs 基线 ConcatConv+BPTT1），**−1.31 不能归因给 BPTT0**；BPTT 归因等 arm A。训练侧无异常（kl 走完 1.00、post_std 0.113–0.118 vs prior 0.285–0.299、未坍缩），ep16→ep20 loss 仍在降（1.557→1.507）。
- [x] **⚠️ 用户纠正：不能拿 seed0 比 seed1（2026-10-16 01:50 UTC，§104.24.14）**：已核实现役 = **seed 0**，此前参照 = seed 1。同 config 三 seed 的 ep12–16 窗口均值为 **39.2809 / 41.9185 / 40.1207（均值 40.4401，极差 2.6376）**；现役 seed0 = 40.6101 ⇒ **对同 seed 基线 +1.3293（领先）**、对三 seed 均值 **+0.1699（持平）**、对 seed1 才 −1.3083。**此前的"落后 1.31、实质差距"作废**；§104.24.9 的平移检验同样作废（跨 seed）。**真实 seed 噪声 sd ≈1.32，远大于此前用的 0.3–0.5 带宽**；且"43.1449 版"是三 seed 最高值（乐观约 +1.48）。后续对照一律并列「同 seed Δ + 三 seed 区间」，论文须给 ≥3 seed。
- [x] **ep21 已记入 §104.24.15**（seed0 = 39.5462；**自本节起执行 §104.24.14 同 seed 口径**：同 seed Δ +0.769、对三 seed 均值 +0.261）：改用同 seed 后 ep21 为领先；2D moderate 系统性为负（同 seed −1.40 / 三 seed −2.63）。三口径：窗口均值 n=5 = 40.6101（同 seed 基线 39.2809 ⇒ +1.3293；三 seed 均值 40.4400 ⇒ +0.1701）/ 全轮峰值 41.8270 @ep15 / best saved 41.8270 @ep15。

  - [x] **用户质询「已知历史帧梯度不值，为何后面还用 BPTT1」已闭环（§104.29.2/§104.29.3，commit `c8a3604`）**：结论 = **静默默认值，不是决策**。`094d663`（08-19）把 z 接回计算图并引入 `rssm_bptt_steps`，**类签名默认 = 1**；`no2d_igdr`（09-21 `8eeadbc`）头注释只写「RSSM 分支继承不改」，**全文无该 key** ⇒ 43.1449 基线及整套 noigdr 家族**全部靠默认值拿到 BPTT1**。Run 10/Run 14（08-19）的负结果只约束「**零梯度**」（比 BPTT0 更狠），且**近两个月未在同栈重跑**。堵口已落地：arm A config 显式 `rssm_bptt_steps=1`；新 driver **v2** 与 chain 在 key 缺失时 **ABORT**（v1 不动，现役 run 零影响）。**取证补充（§104.29.4，09:05–09:30 UTC，只读）**：扫了 `/data/lurui/work_dirs/` **98 个 run 的 config 快照** ⇒ 08-19 之后 90 个 RSSM run 里 **76 个从不写该 key（静默默认 1）**，包括 43.1449 的 seed1 与整个 noigdr/mai/mci/dcrssm/semA/c1valid 家族；主线血缘来自 **08-14 的 head-v2 base（早于该 flag）**，后代 config 只覆盖自己想改的东西。**同时更正 §104.29 初稿的一处错误**：Run 10 并非「零 recon/KL 梯度」——pre-094d663 代码里历史帧 no_grad 但**当前帧 full-grad**，且 `loss_rssm_kl/recon` 早已进 loss，Run 10 自己的日志打印 `loss_rssm_kl 1.0000`（ep6 起）⇒ Run 10 ≈ **BPTT0 + 均值 z**；`094d663` 是**三合一**改动（开采样 + 1 帧历史入图 + 历史 loss 并入），当年那对 run 不是干净的单变量 BPTT 消融。**遗留**：主线历史 config 仍普遍不写该 key，后续新增实验一律显式写。
  - [x] **交接动作已完成：现役 run 已于 ep5 落盘 + val 后原地切到 jit eval（2026-10-15 09:39:35–09:40:09Z；§104.31）** —— `me_rssm/sanity/resume_gpmsf_bptt0_jit.sh` 以 `RESUME_EPOCH=5 SKIP_STOP=1 SKIP_PROVENANCE=1` 执行：`WAIT satisfied (ep5=33.95)` → `PREFLIGHT ok (eval sha=af4079a3… jit)` → `train.log` 轮转 → `START pgid=1339867` → **`ATTEST resumed epoch=5, dst sha=af4079a3…`** → **arm-A chain 已自动重挂（pid 1340073，等 pgid 1339867）**，不再需要人工重挂。⚠️ **中途事故已闭环**：09:25:08Z 的第一次武装在 attest 通过后 **25 秒被自身看门狗误杀**（`reason=exception`），根因 = 续训输出**追加**到前一个进程已写入 SIGTERM traceback 的同一 `train.log`，而看门狗整文件 grep 历史文本；已修并提交 **`afe3f28`**（轮转 `train.log` → `train.ep1-5.log` + `SKIP_STOP` 互斥守卫 + pgrep 发现 chain）。副作用：该误杀触发 chain 于 09:27:11Z 自动启动 arm A（pgid 1330049），已 TERM/KILL，其产物目录整目录隔离为 `…armA_dense_bptt1_seed0.prelaunch_abort_0927`（原路径清空，否则 chain 的干净目录守卫会在真正需要时 ABORT）。口径：ep1–5 val 用未 jit eval、ep6–24 用 jit eval，两者 81/81 AP key 逐位相等（§104.28）+ 阈值/argmax 穷举 0 翻转，故曲线可直接拼接；`eval_source.sha256` 已记录该分界。**最简单后续动作 = 等 ep6 val 落盘，确认 s/iter 不变且 val 段耗时下降（预期省 6.6–7.5 min/epoch）。**
  - [x] **评测代码 provenance / numba jit 恢复（2026-10-15 07:10 UTC 闭环，§104.28；原 §104.29.1 待办）**：4 个 `@numba.jit(nopython=True)` 已恢复并提交 **`db230ef`**（`tools/eval_tools/TJ4D-eval.py` 与 `mmdet3d/core/evaluation/kitti_utils/eval.py` 同步，sha256 `af4079a3…`，clean vs HEAD，基线 `27a75687…`）。**等价性 PASS（全量 2040 帧）**：阈值翻转 0 / argmax 变化 0（穷举 3×2,574,336 pair）、`compute_statistics_jit` 18,360 次调用决策不一致 0、端到端 **81/81 AP key 逐位相等**且 `ap_str` 相同。`kitti_eval` **481.3 s → 16.56 s warm（29.1×）**，每 epoch 省 **6.6–7.5 min**（24e ≈ 2.7–3.0 h）。现役 BPTT0 run 不受影响（模块 ep1 val 已入内存，ep1–ep24 口径不变）；**arm A 启动即用 jit**，chain 守卫此后记 clean_vs_HEAD，**无需冻结 eval 重评**。复现：`me_rssm/sanity/check_eval_jit_equivalence.py`；证据：`docs/eval_jit_equivalence_audit_20261015.json`。
  - [x] **交付前总检查完成（§104.22，04:16 UTC）**：防塌缩再验证（spawn 重放指纹与 legacy 仅差 `pid`、阴性对照复现塌陷、`runtime_source.sha256` 4/4 MATCH）、现役全量配置表、与 43.1449 基线逐 key 差异（37 key = 5 非语义 + 32 实质，实质仅 4 组）、GP-MSF 问题史索引 14 条。**双变量警告仍在**：现役 BPTT0+GP-MSF vs 基线 BPTT1+ConcatConv，单变量归因需配对 B0。

- **GP-MSF 塌缩根因已定位：runpy/exec entrypoint（2026-10-14，§104.20；GPU 5/6/7）**：用户指令「受控停止 + 单变量 ep1-only 探针 + 定位后重启 24e」已执行完毕。
  - bs4/active/BPTT0 现役 run 已于 **16:45:20 UTC 受控停止**（只停自有 PGID 503479/503175；GPU 已释放）。其 ep1 val（16:07:38 UTC，§104.18）：**Overall 3D moderate 0.4622**（口径：区间均值 ep12-16 n=0；全轮峰值 0.4622 @ ep1；best saved 0.4622 @ ep1，`epoch_1.pth` 在盘）。
  - 三探针（16:59:25 UTC 起顺序执行，各自跑完 ep1 val 即受控停止）**全部塌缩**：①`bs2_active_bptt0` **0.2000** ②`bs2_active_bptt1` **0.5177** ③`bs2_dense_bptt0` **0.4012**（口径同上，各自 best saved = 同点，区间均值 n=0）。→ 单变量隔离**证伪**「bs4/active/BPTT0 任一单独致因」；但三探针与 104.18 现役 run **共用被污染 entrypoint**，故其致因归因**全部作废**（§104.19 结论 VOID）。
  - 决定性对照：**唯一有效变量 = 执行方式**。`tools/dist_train.sh`（真实 `python tools/train_vod.py`）= 健康，窗口 it1-50 `loss 5.1713 / bbox 1.7661 / gn 13.87` 对 2026-10-13 参照 `5.1913 / 1.7832 / 14.61` 逐项 <1.5%；`dist_train_runtime.sh`（runpy 包装，commit `c85516b`）与自写 exec 最小复现（`diag_entry_legacy_exec.py`）**在 it2 逐项完全相同**并持续塌缩（窗口 `7.62–7.82 / 3.99–4.14 / 33.3–34.1`）。融合文件版本（arm C）、anomaly 开关（B/C/E）、数据、环境、pretrained、bs4/active/BPTT0 全部被反证排除。
  - [x] **机制已闭环（2026-10-14，§104.20.10）**：runpy/exec 包装入口下，spawn DataLoader worker 重放的是**包装文件**而非 `tools/train_vod.py`（CPython `spawn._fixup_main_from_path` + `mmcv init_dist` 的 `set_start_method('spawn')`），于是 worker 内 `training_old_version.use_old_version()` 从未执行，`mmdet3d/core/bbox/structures/*` 在 import 时把 `TRAINING_OLD_VERSION` 冻结为 `False`，flip/rotate/translate 等盒变换静默切到*当前*实现 → worker 产出的 GT 盒与 legacy 不同（122 个 sha 中恰 2 个 GT 盒差异，图像/点云/矩阵全同）→ it1 起 image/GT 损失分叉 → ep1 塌缩。证据：真实 spawn 子进程 `root_flag=True`（legacy）vs False（包装）；受控复现表与行为摘要见 §104.20.10。
  - [x] **CPU-only 探针完成**：`me_rssm/sanity/probe_entry_diff.py`（in-main 数据/权重 digest：逐位相同）+ `me_rssm/sanity/probe_mp_child_oldver.py`（spawn boot 重放：flag/字节码行号/行为/数据摘要，定位到具体分支）。二者均 CPU-only、无 CUDA 上下文，`nvidia-smi -i 5,6,7` 前后不变。
  - [x] **修复（§104.20.11）**：`tools/train_vod_runtime.py` 与 `me_rssm/sanity/diag_entry_legacy_exec.py` 模块顶层补 `training_old_version.use_old_version()`（等价 legacy 第一条语句）；CPU 复验：两臂 flag 全 True、flip sha `d62576ff…`、dataset 与 legacy direct 差异 **0/122**。
  - [x] **修复的 GPU 级验证：已完成并通过（2026-10-15，§104.20.12）**。修复后入口 + `--detect-anomaly off` 在真实 GPU 管线实跑，it50 指纹 **loss 5.1483 / cls 1.1590 / bbox 1.7457 / gn 12.5671**，与 legacy 验证 run（5.1855 / 1.1598 / 1.7946 / 15.6344）及 2026-10-13 健康参照（5.1913 / — / — / 14.61）落在同一窄带；而**修复前同一入口、同一 config、同 anomaly=off** 是 7.6248 / 1.0550 / 3.9975 / 33.3417 ⇒ 唯一变量 = flag 修复，修复充分性 GPU 级证实，anomaly-off 无数值偏移。**anomaly-off 2.58× 提速路径自此正式纳入配方。**
  - **速度归因（与塌陷无关的第二条原因，§104.20.12）**：慢 = `tools/train_vod.py:12` 无条件 `torch.autograd.set_detect_anomaly(True)`（纯性能项，§104.20.6 已证明只影响速度不影响数值）。legacy 5.22 s/iter vs 修复入口 2.02 s/iter（同配方同 DDP3，it100→it300 各 200 步；两臂 data_time 均 ≈0.06 ⇒ 差异全在 compute）。

  - 正式 24e 已按预登记 fallback 在**真实 legacy entrypoint** 重启：work_dir `/data/lurui/work_dirs/gpmsf_formal24e_legacy_seed0`，pgid 789757，2026-10-14 20:37:05 UTC 启动，驱动 `me_rssm/sanity/run_gpmsf_24e_legacy.sh`（gate ep1≥5.0 / ep2≥10.0，只停自有 PG；首个窗口 it1-50 已核对健康 5.1855/1.7945/15.63）。整夜自动监控，异常即受控停止+分析，不盲目重启。
  - **（2026-10-15 02:53:10 UTC）该 legacy 验证 run 已受控停止**（仅自有 PG 789757），使命完成：ep1 17.1547 / ep2 32.0286 两道门已归档（§104.20.7.1/7.2），权重与完整日志留盘。停跑理由：修复已充分（上一行），且 legacy 入口的 anomaly 模式使每 epoch 多花 ≈1.8 h。
  - **现役正式 24e = `gpmsf_formal24e_fast_seed0`（进行中）**：work_dir `/data/lurui/work_dirs/gpmsf_formal24e_fast_seed0`，pgid **936187**，driver `me_rssm/sanity/run_gpmsf_24e_runtime_fast.sh`（commit `409b04d`），2026-10-15 02:54:00 UTC 启动。契约校验 PASS；三 rank receipt 均 `anomaly=off`；driver 硬断言入口含 flag 修复，否则 ABORT。实测 **2.02 s/iter（2.58×）**，含 val 预计 ≈1h13m/epoch，24e 预计 **2026-10-16 ≈08:00–10:00 UTC** 收尾；逐轮 val 按统一三口径记入 §104.20.12 及后续小节。gate ep1≥5.0 / ep2≥10.0，只停自有 PG。
  - **ep2 val 完成（2026-10-15 02:28:01 UTC）：Overall 3D moderate 32.0286**（口径：区间均值 ep12-16 n=0，run 进行中；全轮峰值 32.0286 @ ep2；best saved 32.0286 @ ep2，`epoch_2.pth` 在盘）。逐类别 Car 42.0862 / Truck 20.9714 / Ped 18.6912 / Cyc 46.3655；对照健康参照 ep2 31.1923（+0.8363）。门禁 ep2≥10.0 **PASS**。详见 §104.20.7.2。
  - **ep1 val 完成（2026-10-14 23:32:57 UTC）：Overall 3D moderate 17.1547**（口径：区间均值 ep12-16 n=0，run 进行中；全轮峰值 17.1547 @ ep1；best saved 17.1547 @ ep1，`epoch_1.pth` 在盘）。逐类别 Car 29.4915 / Truck 7.9195 / Ped 13.9116 / Cyc 17.2964；对照 2026-10-13 健康参照 ep1 16.7038（+0.4509），塌缩臂 ≤0.52。门禁 ep1≥5.0 **PASS**（gate rc=0，无 tripped）。详见 §104.20.7.1。

#### 原「方法探索 · 方向 1」已完成里程碑

  - [x] **慢速诊断勘误 + 独立快训入口/CPU证明（2026-10-14，§103.8–103.9）**：
    新增 `tools/train_vod_runtime.py` / `tools/dist_train_runtime.sh`，必填显式anomaly模式，保留原模型/配置/CLI及GPU5/6/7；
    非零残差、2帧burn-in+2帧有梯度、chunk+checkpoint下，on/off的输出、60参数/输入梯度、AdamW更新及BN状态逐位一致；
    入口测试16项PASS，完整审计见 `docs/gpmsf_runtime_fast_cpu_audit_20261014.json`。现役832源冻结未动，未停训/未切换。
  - [x] **首次 GPU 冒烟只读诊断与 CPU 反例取证（2026-10-13，§99）**：确认资源超限、复现消息轴混排；
    独立进程仅补转置后非零残差的 chunk 等价恢复。当前仓库研究代码未修、未停队列、未启动额外 GPU 任务。
  - [x] **消息空间轴修复与漏检单测补齐（2026-10-13，§100，纯 CPU）**：写回两方向 `permute(0,1,3,2)`；
    新增 T11/T12/T13（非零残差 chunk 等价、hook 读直接消息+60 参数梯度、雷达 impulse 只亮对应 2×2 且 +1 平移）
    与 pytest 回归 `test_chunked_residual_messages_are_not_scrambled`；临时回退旧写法时四项**全部 FAIL**、`t8` 仍 PASS
    （漏检机制解释），恢复后全绿。未启动 GPU；错排 checkpoint 已标记禁用。
  - [x] **成本拆分（2026-10-13，§101，单卡只读微基准）**：融合块 kernel 数 **74,450**（B0 仅 16），
    冻结配置 714 ms（anomaly 关）/ **3125 ms**（anomaly 开，4.37×）；ckpt 1.61×换6.1 GB；分块 2.4–3.0× 且关 ckpt 时不省显存。
    ⇒ 成本是**算子数/调度**而非 FLOPs。证据 `docs/gpmsf_cost_decomposition_20261013.json`。
  - [x] **head 向量化提速（2026-10-13，§102）**：头轴显式化后几何/采样一次广播，`Linear` 保持逐头
    （einsum 合头被实测慢 20×，已回退）；CPU golden 逐位等价（输出 max|Δ|=0，梯度 8.94e-08），门禁 13/13 + 38 passed。
    冻结配置融合块 **714→277 ms（anomaly off）、3125→1322 ms（anomaly on）**，kernel 74,450→27,105，显存不变；
    分块不再是时间惩罚但仍是显存必需项（2.3 vs 8.9 GB）。
  - [x] **修复确认与正式 24e 直接启动（2026-10-13，§103，GPU 5/6/7 进行中）**：冻结提交 `1188acf` 上重跑
    CPU 门禁 **13/13**、pytest **38 passed**；用**干净 worktree @4332858 重新生成**的参考张量做 golden 比对得
    **GOLDEN MATCH**（M_R/M_I/输出 max|Δ|=0，梯度 8.94e-08，排除"改后自比"）；真实 train/val preflight **PASS 16/16**（§103.7纠正漏数）
    （step0 head/output 逐位一致、几何误差 ~1.2e-4 px、内部offset/key第0步梯度0、第1步非零；output projection第0步已有梯度）。随后按用户指令
    **越过 fail-closed 的 S0 硬门**直接启动正式 24e（pgid 3551130，独立会话 + 仓库外 watchdog：异常/OOM 终止、
    ep6 止损、ep16 报告）。启动期 iter100 = **5.050 s/iter, 17,900 MiB**，无 NaN/OOM。
    **未跑修正实现的配对 S0**，"是否 ≤1.20×"仍 UNRESOLVED；旧 S0 数字属错排实现，禁止混用。
  - [x] **现役训练合规核验（2026-10-14，§103.7）**：832源hash与actual配置/epoch2权重匹配；重跑CPU13/13、pytest38，独立old/current golden通过。
    ep4运行正常；但新配对S0未跑、实测约3.40×预算未达标；仓库外watchdog吞ready错误且可假DONE，不能称全门合规。
    本轮仅记录、未改训练或守卫；全val峰值截至ep3为36.4467@ep3，best saved31.1923@ep2，成熟窗口N/A。
  - [x] **段 A 受控停止 + anomaly on/off 配对整步测量（2026-10-14，§104，GPU 5/6/7）**：
    ep4 检查点与 val 落盘后（04:42:33 UTC，`checkpoint_sha256=167dcad8…`，ep1–4 = 16.7038/31.1923/36.4467/37.1528）
    先停 watchdog 再停训练，**不是崩溃也不是门通过**。真实 config/N4/DDP3、同起点跑到 iter100：
    arm on **5.4445**、arm off **2.2210**、B0 off **1.4650** s/iter（均值口径；稳态 5.270/2.032/1.240）。
    ⇒ 关 anomaly 对 arm **2.45×（均值）/2.59×（稳态）**，对 B0 仅 1.06×/1.25×；24e 训练 ≈**28 h vs 67 h**。
    **但资源门仍未过**：arm/B0 = **1.516×（均值）/1.639×（稳态）** vs ≤1.20×。
  - [x] **为什么等价四刀不够（2026-10-14，§104.6，单卡 profile）**：一次 fwd+bwd **27,105 launch**，其中
    elementwise/reduce **81.8%**（22,181）、gemm 2,153（948 个 `sgemm_32x128`）、memcpy 980、memset 527；
    四刀合计只减 ≈200–250 launch/iter（**≈1%**），而门要求砍掉增量（0.756 s/iter）的 **61%** ⇒ 必须重审密集取证结构。
  - [x] **S1 有效候选压缩：全门通过 + 真实整步/真实数据等价（2026-10-14，§104.9，未开长训）**：
    唯一变量 `RCFusion.active_cells_only`（默认 False）。跳过**可证为零**的 BEV cell（全候选无效：无图像有效性且无雷达回波支持），
    不丢任何全局有效候选，保三尺度和 camera-only fallback，不用 GT 路由。修复 `_addresses` 强制第 0 行 cell 的 gather 错位。
    CPU 门全过：A1–A10（10/10，等 chunk param+input grad=0.0）、`gpmsf_cpu_checks` 13/13、golden **worst|Δ|=0.0**、pytest 38。
    真实数据（ep4 帧）：active 12,873/12,713 of 53,568 ⇒ 丢 **76.1%**；chunk4096 dense-vs-compact m_r **0.0**/m_i **7.3e-5**/out **7.1e-5**；
    决定性对照（纯稠密 4096 vs 1365）m_i 9.09e-2/out 3.6e-3 ≈**1000×**⇒ 7e-5 是既有舍入非压缩。mask pass 仅 3.39 ms/call。
    模块 fwd+bwd **280.31→101.21 ms（2.77×）**、kernel **27,148→8,130**。真实整步短测 arm **1.712/1.773** vs B0 **1.465** s/iter ⇒ **≈1.21×**（仍近门，短测≠S0）。
    **提交 `bd1ac10`**。`active_cells_only` 目前只在 probe 配置；arm 主配置未开，正式 S0 前须显式打开。
  - [x] **BPTT1 vs BPTT0 真实配对探针（2026-10-14，§104.10）**：
    N=4 默认 `rssm_bptt_steps=1` 使 t0/t1 burn-in、**t2 历史 + t3 当前共 2 个有梯度 forward**（非两次 optimizer update；`cumulative_iters=2`）。
    `rssm_bptt_steps=0` 只删 t2 反向图（保留 4 帧前向），预计中等收益、非数量级。探针 config 已建（arm/b0 × bptt1/bptt0，probe-only）。
    150-iter 真实配对结果显示 BPTT0 arm/B0 = **1.190×**，显存约 **18.0→10.4 GB**；该结果仅为短测，不替代 S0。
  - [x] **bs4 + 去 GA + BPTT0 + GP-MSF 显存/速度冒烟（2026-10-14，§104.14）**：
    `samples_per_gpu=4`、去 `cumulative_iters`、BPTT0、GP-MSF+active，resume ep4，anomaly off，N4/DDP3，iter50/100/150。
    **无 OOM**但显存逼近上限：mmdet **19,642 MiB**、nvidia-smi 峰值 **≈23,646 / 24,576 MiB（~96%）**，headroom ~1 GB。
    **不减半训练时间**：单 iter 2.72–3.13 s（约 bs2 的 2×），epoch 951 iter ⇒ s/epoch ≈45.3 min vs bs2+cum2 ≈49.9 min，只省 **~5–9%**。
    结论：**不采用 bs4+no-GA**（近 OOM + 边际收益 + BN 口径 2→4 成第二变量）；建议回 bs2+cum2+BPTT0 跑 450-iter 配对 S0。

### RCFusion与Transformer融合结构辨析（2026-10-15，§104.30）

- [x] 查询原论文/作者团队公开IAM实现，对照本地旧Cross_Modal_Fusion；forward AST相同，确认是交叉空间门控+concat/conv而非Transformer。对照GP-MSF已有多头取证与RCBEVDet/++的attention后concat融合，研究记录`docs/rcfusion_transformer_fusion_review_20261015.md`。
- 仅研究完成；未改现役训练。局部/deformable Transformer候选、同协议强对照和机制/AP验证均未实施，不写完成。

### GP-MSF现役版本深度核验（2026-10-14，§104.17.5）

- [x] 核实实际进程已切换到no2d_igdr架构+GP-MSF、标准pretrained起点、BPTT0、bs4/noGA、DDP3 GPU5/6/7；不是继续加载seed1-ep16权重。
- [x] 对照历史43点run、共享B0与展开配置；847项冻结源码匹配；CPU重建1129项共享tensor逐位一致、1069项pretrained加载一致、四项新残差全零、optimizer覆盖全部可训练参数；6项旧head-v2 shape警告与历史一致。审计`docs/gpmsf_live_config_audit_20261014.json`。
- 仅配置/启动审计完成；首轮val、完整AP曲线、同协议B0和旧塌陷因果仍待。controller无早期AP自动停门，不能把本次核验标成AP/S0 PASS。

### 方向 1：几何多尺度 fusion 的设计论证（2026-10-13，§91）

- [x] 核验旧 `Cross_Modal_Fusion` 是同位置互乘空间掩码，不是几何 deformable；重读完整历史日志，区分旧同栈 −0.4113 与跨栈参照 −1.3019。
- [x] 对比 R4Det、SGDet3D、Doracamom、CVFusion、RCFusion、LXL、RCBEVDet++，补 MSSF/SGDet3D++ 最近邻；DR-Net 原始全文未取得，明确题录级核验边界，不采用未核模块细节。
- [x] 完成 GP-MSF 设计、几何/高度/source index 契约、同初始化残差、最小消融/失败解释及 RSSM 主线验证路径；训练集统计与 CPU 投影/采样数学核验通过。
- 状态边界：无新 AP、无实现/GPU S0/冻结预登记/训练；完整方向仍在上文 `[ ]`，A2-R/F1 排程未动。
- 文档：`docs/geometry_multiscale_fusion_design_20261013.md`；CPU 证据：`docs/geometry_multiscale_fusion_audit_20261013.json`。

### 方向 1：几何多尺度 fusion 首版实现与 CPU 接线门禁（2026-10-13，§95）

- [x] 实现 `GeometryPairedMultiScaleFusion`（`mmdet3d/models/fusion_layers/geometry_multiscale_fusion.py`，注册 `FUSION_LAYERS`）：共享米制地址 + 原生 image/radar 三级配对取证 + 双向 null + 无回波时的 camera fallback + 零初始化残差；新增参数 0.1777 M，共享 `fusion_conv` 与基线逐元素一致。
- [x] 写出 CPU 接线门禁 `me_rssm/sanity/gpmsf_cpu_checks.py`（10 项，契约等同真实管线）并跑到 **10/10**：step-0 逐位等价、RNG 隔离、六源米制→索引、图像像素级回读（6.0e-08）与三高度解析校验、零雷达 `M_R≡0`、全无效 `M_I≡0`、两步梯度、分块等价、地址有界、checkpoint 冒烟；`flake8` 干净。
- [x] 门禁抓到并修复 5 个真实缺陷：图像 v 方向误用宽度归一化（会让真实 480×640 每级读整体错行）、跨 view 计数聚合、offset 通道排布、浮点 mask、3-D 张量进 Conv2d/LayerNorm。
- 状态边界：**无 config 引用、`R4Det.py` 未传 `geo`（模块当前不可达）、无 GPU S0/预登记/训练、无 AP**；A2-R 续训与 F1 排队未动。
- 记录：`docs/training_runs_full.md` §95。

### 方向 1：GP-MSF 真实管线接线、单测与训练队列替换（2026-10-13，§97）

- [x] `R4Det.py` 真实接线：`extract_pts_feat` 在 SECONDFPN 前缓存原生雷达三层；融合调用点新增
  `accepts_geometry_sources` 分支传 `geo=self._gpmsf_geometry(...)`，旧 `accepts_obs_valid`（F1）与两参数分支不变；
  `require_geo` 训练期未接线直接报错，eval 保留 concat 回退；`last_stats` 每次 forward 复位。
- [x] arm config `TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_gpmsf.py`（差异键恰为 `['RCFusion']`）、
  冒烟 `gpmsf_smoke_450iter.py`、探针 `gpmsf_stats_hook.py`、S0 判定器 `gpmsf_s0_verdict.py`。
- [x] 接线单测 `me_rssm/sanity/test_gpmsf_wiring.py` **7/7 PASS**（opt-in 声明、`require_geo`、单变量配置、冒烟门禁、
  `geo` 契约含多 view 与形状拒绝、真实形状下 step-0 逐位等价）；CPU 门禁复跑 **10/10**。
- [x] 定位并绕过环境级 pytest 故障：`hydra-core` egg 的 pytest11 插件要求已不存在的 `omegaconf.vendor`，
  必须用 `-p no:hydra_pytest`（否则单测根本没执行）；并补上 `_gpmsf_geometry` 的 `post_rots`/`post_trans` 末维断言。
- [x] 冻结预登记 `docs/gpmsf_prereg_20261013.md`（公式/几何/S0 门/ep6 与 ep12-16 判据/四臂控制/止损）。
- [x] **队列替换（用户指令）**：终止等待中的 F1 队列（pid 1477871，仅有 armed 日志、无任何训练产物），
  GP-MSF 队列 `me_rssm/sanity/queue_gpmsf.sh` 于 2026-10-13 10:12:25 UTC armed（pid 2894048，独立会话），
  串在 A2-R 续训之后；A2-R 队列与训练未被触碰。F1 实现/预登记保留，可随时重排。
- 状态边界：**无 GPU S0、无训练、无 AP**；GPU 5/6/7 仍由 A2-R 占用。记录：`docs/training_runs_full.md` §97。
### 方向 1：排队脚本/config 审查与 fail-closed 修复（2026-10-13，§98）

- [x] 修复统计关闭 checkpoint、投影 bias 破坏缺测恒等、eval 未接线静默回退、仅隔离 CPU 却重设 CUDA RNG、DDP 多 rank 写同一 JSON；bs2/N4/累积2/LR/24e/RSSM/head 保持不变。
- [x] 队列补真实数据可运行 preflight、同配方 B0 资源 smoke、完成/新鲜度/NaN/Inf/完整诊断/DDP/资源硬门；只清理自有会话，ep6 执行止损，ep16 不冒充24e DONE，正式曲线独立于 C1 阈值。
- [x] CPU 回归/整模型初值与 RNG/真实 train-val loader 验收，详见 §98；预登记 v1.1 在首次 GPU 前勘误。
- **未完成**：GPU forward/DDP450/resource实测、正式训练/AP、控制臂与机制归因。整个方向保持 `[ ]`，不得把审查通过写成 S0 或 AP 成功。

> 归档区（2026-10-13 整理）：原正文中的已完成 / 已收尾条目按主题移入此处，保留移入时的原文与出处；
> 每条后的「后续」行为 2026-10-13 整理时补注的状态收敛说明，不改变历史判定。

### 〇、文档整理记录

- **七个结构方向逐项核验并补入候选池（2026-10-13 04:29 UTC，§90）**：已检查完整训练记录、相关源码与只读进程；
  分开标注旧失败实验、可复用基础代码、此前设计提案和当前 A2-R/F1 状态，避免把代码存在当已成功训练，
  或把旧失败路径包装成新方法。检查与文档补录已完成，七个完整候选本身仍未获本次实现/训练授权。

- **todo.md 结构整理（2026-10-13）**：按用户要求把已完成条目（含散落于「方法探索」「当前状态快照」
  的 `[x]` 与「完成」条目）全部移入本归档区，正文仅保留未完成 / 进行中事项；已完成条目原文移入
  （仅去掉 `[x]` 标记、调整缩进），未完成条目在正文保留全部约束。本轮仅改文档，
  未改模型/代码/config，未改训练队列。

### 一、历史实验归档（2026-09 ~ 2026-10-11；§49–§71）

> 注：本节前半为原「方法探索」编号清单的条目 2 明细与条目 3–5（条目 1 与条目 2 的总目标
> 仍未完成，见正文「方法探索」）；后半为 §70/§70.6/§71 的只读审计、候选 A 证据链与决策更新。

- **完整 18e 主模型对照（2026-10-02 排队 → 2026-10-03 完成）**：MAI seed2 ep16 完成停训和四个 probe 后，watcher 自动从零启动 `MotionAlignedRSSMFusion`（标准主线，非 MAI）seed0、完整 18 epoch。配置 `configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_18e_pretrained_v2_head_no2d_igdr.py`：`max_epochs=18`、完整 18e cosine（峰值 LR 仍 `1.5e-4`）、KL warmup `0->1.0` 缩到 ep0-8；架构、优化器、梯度累积、val_bs=4、checkpoint cadence 与 24e 基线一致。接力保护见 `me_rssm/sanity/watch_after_mai_seed2_run_fgfull18_seed0.sh`。
  - **结果**：ep1-18 连续训练，2026-10-02 19:30:44 UTC 发射、2026-10-03 13:41:54 UTC 完成（`attempt 1`，无崩溃恢复），无 OOM/NaN，显存 16971 MiB。三口径（完整 18e 无 24e 标准 ep12-16，主窗口取最终五轮 ep14-18，n=5）：区间均值 **39.7896 ± 0.4574**；全轮峰值 **40.3094 @ ep16**；best saved **40.3094 @ ep16**（峰值落盘）；last val **39.6617 @ ep18**。补充 ep12-16（n=5）`39.5086 ± 0.7197`、ep1-18 均值 `36.7615`。
  - **与历史 24e seed0 对照（不同日程，非因果）**：ep12-16 `+0.2277`、ep14-18 `+0.5019`、ep18 单点 `+0.6295`，但 18e 峰值 `40.3094` 低于 24e 峰值 `40.3853`；18e 的 LR 在 ep18 到达该日程最低点、KL warmup 为 ep0-8，24e 同点 LR 仍约 `2.9e-5`、warmup 到 ep10，**差值不能当作日程优劣**。可读出的只有「完整 18 轮足以达到 24e 平台量级」。
  - 该 run **未跑** z-util/source 机制探针，本节不给出任何 z 使用程度结论。完整逐 epoch、逐类别、训练诊断与复现命令见 `docs/training_runs_full.md` 第 66 节；跨 run 汇总见第 67 节。
- 因果诊断结论：`zero_z` 在 no2d_igdr seed0 ep14 上使 BEV 特征平均变化 82.53%、head 输出平均变化 38.02%，所以 z 不是完全无因果作用；但 `shuffle_z` 只使 head 平均变化 4.67%，prior `mu_p` 只使 head 平均变化 5.87%，clean 主线也得到同构结果。这说明 z 主要是公共偏置/底色，缺少样本级判别信息。
- **进度（2026-09-26）**：低维 bottleneck + 排他未来任务已实现，但首轮正式训练因 detector 解包接线错误（把 `z_t` 当 loss、丢弃真正的 KL+future 目标）而无效，ep1-4 全部作废，详见 `docs/training_runs_full.md` 第 50 节。接线、未来任务方向、KL 二次归一化、mask 广播、`stat_*loss` 命名共 5 处已修复（commit `f5d900f`），29 个单测 + 450 iter 冒烟通过，随后重启 24e 正式训练（结果见下条）。
- **结果（2026-09-26，负结果）**：低维 bottleneck（16×16×32）+ 排他未来任务训练到 ep12 后按预设止损终止。ep8-12（n=5，实际跨度，窗口不完整）Overall 3D moderate `33.3887`，低于 no2d_igdr 三 seed 同窗口 `39.8979 ± 0.9554` 达 **6.51 点**；全轮峰值 `35.6352 @ ep9`（该 epoch 无对应权重），best saved `34.4123 @ ep6`。KL 被 free-bits 完全截断（`clamped_ratio → 0.980`），`mu_diff²` 腰斩（0.0256→0.0024），future MSE ep9 后平台化。完整曲线、逐类别拆解与归因见 `docs/training_runs_full.md` 第 50.6 节。**该配置判为负结果，不再继续训练。**
- **归因（2026-09-26）**：三条已核实——① 本变体删掉了 decoder/重建项（`rssm_fusion.py:1008` 起的类没有 `self.decoder`），而重建是标准 RSSM 里把 `z_t` 锚定到当前观测的唯一梯度源；② 先验/后验被改成只看 `z_prev`（`prior_mu(z_prev)`，标准应为 `h_t`），predict-correct 结构被破坏；③ 输出经 FiLM 门控旁路（`gate_init_bias=-1.0`），z 更易被绕开。对照证据：标准 `MotionAlignedRSSMFusion` 的 KL 同样长期被钳（`clamped_ratio≈0.998`、`loss_rssm_kl≈1.00`），但它靠 `loss_rssm_recon≈0.0037` 锚定 z，指标可用。**结论：KL/free-bits 不是首要病因，优先级下调。**
- **反事实诊断（2026-09-26，工具已修正）**：旧工具 hook `output_proj`/`decoder`，只覆盖 z 的两条下游分支（漏掉 FiLM/gate 与写回 `z_state`），且本变体没有 `decoder` 属性、会直接 `AttributeError`。已改为 hook `posterior_mu` 输出（确定性重放下 `z_t = mu_q`），一处改写即覆盖全部下游；新增 10 条单测（`tools/test_diagnose_z_utilization.py`），断言 `out[4]` 等于干预后的 z、lowdim/标准 RSSM 都能跑、normal 重复逐位一致、shuffle 来源不得是自己。commit `dd2fb75`。
- **ep12 重测结果（修正探针，旧结构）**：三个样本窗各 4 条均为「zero 高、shuffle/prior 极低」——`[3,4,5,6]` head 比值 zero `0.0214` / shuffle `0.000097` / prior `0.00065`；`[100..103]` `0.0196` / `0.000052` / `0.00064`；`[1800..1803]` `0.0249` / `0.000088` / `0.00066`。即 z 的因果作用几乎完全是**与样本无关的公共偏置**。修正探针在标准 RSSM（no2d_igdr seed0 ep14）上给出 `0.3802` / `0.0467` / `0.0587`，与第 49.2 节旧数字逐位一致，确认是严格超集而非换口径。
- **结构修复（2026-09-26，commit `dd2fb75`）**：按标准 RSSM 一次性落地两项，不做残缺中间实验——① prior/posterior 条件从 `z_prev` 改回 `h_t`（`p(z_t|h_t)`、`q(z_t|h_t,e_t)`）；② 加回观测似然 `decoder(cat[h_t,z_t]) -> pooled 且逐样本标准化的当前帧 BEV`，`recon_loss_weight=0.1`，与 KL、future 一起折进 index 2（index 1 保持 `None`，不重复计账）。新增 `stat_recon_mse`。RSSM 全量 31 条单测通过；100 iter 与 450 iter 冒烟通过（recon 1.1714→0.6420，future 1.0388→0.9239 同步下降）。
- **结果（2026-09-27，负结果）**：`lowdim_z_recon_ht_3x2x2_24e_seed0` 跑到 ep13 验证完成后按**预先登记的 AP 止损**终止（ep8-12 五轮均值比基线低 2 点即停）。ep8-12（n=5，窗口完整）Overall 3D moderate `32.9976`，低于 no2d_igdr 三 seed 同窗口 `39.8979 ± 0.9554` 达 **6.90 点**（上一版为 −6.51，差距反而扩大）；全轮峰值 `34.7784 @ ep13`（无对应权重），best saved `33.6799 @ ep12`。逐类别 ep8-12 3D strict：Car `41.7478`（−9.44）、Truck `18.7115`（−11.17）、Cyclist `23.8772`（+0.81）、Pedestrian `0.0985`（−0.12）。完整曲线、逐类别拆解与归因见 `docs/training_runs_full.md` 第 52 节。
- **机制门控逐条（未通过）**：`shuffle_z` head 仅 **0.000340**（要求 ≥0.10，差约 294 倍；上一版 0.000097）；`prior_only` head 0.001106（上一版 0.00065，仅 1.7 倍）；recon 0.157→0.163 基本持平；raw KL 有界（0.032-0.371，通过）；`mu_diff²` 0.02816→0.00324 仍单调塌缩。三窗结果一致（`[3,4,5,6]` / `[100..103]` / `[1800..1803]`）。
- **失败机制（已定量定位）**：重建项**确实被使用**——零化 z 让重建 MSE 从 0.19-0.20 涨到 2.96-3.00（+1385%~+1470%）；但**换用另一个样本的 z，重建损失只变化 −0.09%~+9.07%**。用缓存 BEV 特征分解重建目标：当前实现（pool16 + 逐样本全局标准化）**92.1% 的方差是所有样本共享的模板，仅 7.9% 样本特异**；`pool32` 为 11.2%、全分辨率为 18.6%、逐 cell 标准化只有 3.2%（更差）、按留出集去均值只到 10.1%。另有独立证据：当前帧目标相对上一帧的 MSE 仅 0.0407，而跨样本 MSE 为 0.1691（比值 0.241），即 h_t 光凭上一帧就能解释掉相当一部分目标。**结论：存在一个「样本无关的 z」就能同时满足重建与 future 两项，因此 `shuffle_z` 无感。**
- 下一步（按代价从低到高）：① 换掉重建目标——改用 `pool32`/全分辨率，或**直接以「与上一帧的差异」为重建目标**（差分重建，证据最直接：被 h_t 解释掉的部分不该由 z 承担）；**不要再试逐 cell 标准化（3.2%）或全局去均值（10.1%），已证无效**。② 给 z 一个当前观测独占且 h_t 无法预测的任务（box-centric/occupancy 监督，或让 future 任务也走差分层）。③ 若前两步仍不改善 shuffle_z，考虑放弃「低维 bottleneck + FiLM/gate 旁路」这一组合，回到输出直接吃 `(h_t,z_t)` 的标准形态。④ **KL balancing/free-bits 仍然后置**：本轮 raw KL 一直有界（≤0.37），已再次证明它不是瓶颈。
- **方案一（2026-09-27，已完成，门控未通过）**：`correction_t = mu_q − stopgrad(mu_p)`，decoder 只吃 `correction_t`，重建目标改为标准化帧间 BEV 残差，future loss 关闭，correction 直接送检测残差。配置 `..._lowdim_z_delta.py`（commit `12cfc65`）；RSSM 单测 33 条通过。450 iter 冒烟（`/tmp/lowdim_delta450.log`）：recon `1.2204→1.0851`（**−11.1%**，要求 ≥15%）、correction² `0.0155→0.0039`（要求 ≥0.005，且后 150 iter 仍在下滑）、clamped `0.896`（通过）。**未过门控。**
- **方案二（2026-09-27，已完成，门控未通过）**：加 batch-roll 排名损失（`discr_loss_weight=0.1`、`margin=0.2`，负样本 `roll(1)`，batch<2 跳过），配置 `..._lowdim_z_delta_discr.py`（commit `3d8aefa`），单测 35 条通过。450 iter：`neg−pos` gap 仅 **0.0111**（要求 ≥0.1，差约 9 倍）且最后 50 iter 停滞；correction² 仍滑到 0.0039；recon −10.8%（与方案一几乎相同）。**关键证据：recon `1.09` 已高于「恒输出零」的 `1.00`，`pos`/`neg` 只差 1%，说明 decoder 输出几乎不依赖收到哪个 correction。未过门控。**
- **方案三（2026-09-27，已完成，门控未通过）**：删 global pool + FiLM/gate，改 `output = feat + h_proj(h_t) + z_proj(correction_t)`（均 `Conv2d(32,256,1)`，16×16 投影后双线性上采样）。`LowDimFutureConsistentLatentFusion` 新增 `readout_mode`（`'film'` 默认、`'spatial'` 新路径，`spatial`+`latent_pool='global'` 报错），commit `9f6c84f`；单测 **41 条通过**。配置 `..._lowdim_z_delta_spatial.py`。450 iter：recon `1.2235→1.0856`、correction² `0.0159→0.0038`、clamped `0.909`，**与方案一在噪声水平内相同**；三窗口 `shuffle_z` head 仅 `2.3–2.8e-5`（要求 ≥1%）。**读出结构不是瓶颈。**
- **根因定位（2026-09-27，新增两个只读探针，已定量）**：`tools/probe_correction_scale.py` + `tools/probe_posterior_source.py`。① **上游信息在 `F.normalize(e_pooled)` 处被抹掉**：跨场景抽样下 `feat` pool16 的样本特异能量占比 **23.3%** → `encoder` 输出 `e_t` **7.2%** → `normalize(pool(e_t))` 后只剩 **1.28%**（分母被 1.90 RMS 的公共分量主导）→ `h_t` **0.27%** → `mu_q` **0.81%**；被重建和检测共用的 correction（`mu_q−mu_p`）只剩 **0.78% 样本特异能量（即 99.2% 是公共偏置）**，三窗口一致。标准 `MotionAlignedRSSMFusion` 的 posterior 直接吃未归一化的全分辨率 `e_t`，不做这一步。② **下游增益不足**：训练后 `z_proj` 权重仍停在 `std=0.01` 初始化尺度（weight RMS `0.0101`），检测损失没有把它推大；把 `z_proj` 增益 ×10 后 `shuffle_z` head ratio 由 `2.9e-5` 升到 `0.0126`（越过 1% 门槛），×100 到 `0.139`，三窗口同样形状，证明**读出通路是通的，只是信号幅度和上游信息量都不够**。
- **下一步（按代价从低到高，尚未执行）**：① **去掉 `e_pooled` 的 L2 normalize**（改回标准 RSSM 做法，或换 LayerNorm / 仅对 `z_prev` 保留），这是唯一被定量证明会直接抬高样本特异占比的一步，改动一行、风险最低。② 若 ① 后 `mu_q` 特异占比仍上不去，再考虑放开 `h_t` 的公共偏置（`h_t` 本身只有 0.27% 特异能量，GRU 实际收敛成了常量状态）。③ 只有机制门槛（`shuffle_z` head ≥1%）通过后，才做方案四的 KL balancing 与按 cell 聚合的 free-bits；**当前 raw KL 一直有界（450 iter 时 0.0376），再次确认它不是瓶颈**。
- **路线 A：2×2 机制矩阵（2026-09-27，已完成，门控未通过）**：新增 `posterior_obs_mode ∈ {l2, scaled_raw}` × `z_proj_init ∈ {small, xavier}` 两轴（commit `48417c1`，单测 45 条通过），四组各 450 iter、其余变量完全固定，详见 `docs/training_runs_full.md` 第 54 节。
  - **上游修复生效**：`scaled_raw`（`pool(e_t)*0.1`）把 `e_pooled` 样本特异占比从 **1.28% 提到 10.31%**（8.1 倍），correction 从 4.79% 提到 6.01%。
  - **下游修复生效**：`z_proj_init='xavier'`（实测 RMS 0.0835，是 `small` 0.0099 的 **8.43 倍**）独立把 head 响应放大 **约 10 倍**（shuffle `2.77e-5 → 2.79e-4`，zero `5.98e-4 → 6.21e-3`）；训练后权重稳在初始尺度（0.0827），说明不是被压小而是没被推大。
  - **两者叠加仍不够**：最好的组 4（raw+xavier）`e_pooled` 14.19%、correction **12.11%**、`z_proj` RMS 0.0827，但 `shuffle_z` head 仅 **3.14e-4**（门槛 1%，差 32 倍），correction² 0.0044（门槛 0.005），recon −11.8%（门槛 15%）。raw KL 有界（0.0424）通过。
  - **关键判读**：`shuffle/zero` 比值在四组间恒定在 **0.036–0.046**——Xavier 把公共偏置和样本身份一起放大了，没有偏向后者；correction 特异占比涨 2.5 倍而 head 只涨 12%。**结论：缺的不是信号幅度而是结构**，即 `correction = mu_q − mu_p` 由两个公共大向量相减得到，绝对幅度小且方向未被约束。这直接对应路线 B 的设计动机。
  - **勘误**：53.6.2 原尺度表把 `z_proj` 的 weight 与 bias 一起放大，读数被高估。分离后：仅 weight ×10 时 head ratio `2.30e-3`，weight×10+bias×10 才 `1.263e-2`；即原「×10 越过 1%」主要来自 bias 注入的样本无关偏置。探针已改为分别报告 `10.0` 与 `10.0_both`，文档已加勘误。
  - **运行事实**：四组均 GPU 5/6/7、3 卡 DDP、seed 0、deterministic、IterBasedRunner 450 iter；显存均 `7436 MiB`，`1.09–1.11 s/iter`。**四组均无 val 记录**，因此无区间均值/全轮峰值/best saved，也不能给出任何 AP 结论。
- **路线 B：Innovation-Conditioned RSSM（2026-09-27，已完成，机制门槛 3/3 通过、性能门槛未过）**：`e_hat_t = obs_prior(h_t)`（只由 `L_obs_pred` 训练）→ `innovation_t = e_pooled − stopgrad(e_hat_t)` → `delta_mu = posterior_delta(cat[h_t, innovation_t])` → `mu_q = mu_p + delta_mu`，且 **`correction_t = delta_mu`（不再是两个公共大向量之差）**；`L_total += 0.05*L_obs_pred + 0.1*L_recon`。commit `d354232`，RSSM 单测 **55 条通过**，工具单测 12 条通过，详见 `docs/training_runs_full.md` 第 55 节。
  - **机制门槛 3/3 通过**：① `innovation` 特异占比 **14.27% > e_pooled 7.75%**（obs_prior 减掉的主要是公共成分）；② `delta_mu` 特异占比 **13.51%**（≥5%）；③ `prior_only` head 1.8e-3 明显低于 posterior 4.5e-3（0.40×）。
  - **首个系统性改善**：`shuffle/zero` head 比值从路线 A 四组恒定的 **0.032–0.046** 提升到 **0.064–0.092（约 2 倍）**，三窗口一致；`mu_q` 特异占比 1.79%→**3.93%**（+2.2 倍）。`zero_z` 绝对值同时下降（7.0e-3→4.5e-3），即整体公共偏置被削弱。
  - **性能门槛仍未过**：`shuffle_z` head 最好 4.19e-4（门槛 2%，差约 48 倍）；recon −11.5%（门槛 15%）；raw KL 有界 0.0466 通过；`stat_obs_pred` 0.0050→0.0021（−58%）。
  - **工具适配**：两个诊断工具原先硬编码 `posterior_mu` 输出为 `mu_q`，在 innovation 结构下会读错张量；现均检测 `posterior_struct` 并做 `desired − mu_p` 反演 / `mu_q = mu_p + delta` 还原，新增 2 条工具回归测试。
  - **结论**：结构方向被验证（支持 Kalman 式 predict-correct 动机，可作论文机制证据），但路线 B 解决的是「correction 由什么构成」，没有解决「correction 如何被检测头放大」；路线 A 已证明单纯放大 `z_proj` 会等比放大公共偏置与样本身份，所以不能再只调增益。
  - **运行事实**：GPU 5/6/7、3 卡 DDP、seed 0、deterministic、450 iter；显存 `7436 MiB`，`1.095 s/iter`。**无 val 记录**，无区间均值/全轮峰值/best saved，**AP 尚未测量**。
- **路线 B ep6 门控（2026-09-27/28，已完成，AP 止损、机制通过 ep6 门槛）**：正式训练跑到 ep6 验证落盘后主动停止（保留 24e 余弦日程，避免 LR 对照失真），GPU 5/6/7、seed 0、deterministic。详见 `docs/training_runs_full.md` 第 56 节。
  - **AP 止损**：ep6 Overall 3D moderate `31.4895` vs no2d_igdr **seed0** 同 epoch `34.0243`，差 **−2.5348**，超过 2.0 阈值。附记：交接摘要里那张 ep6 = 37.3254 的对照表实际是 **seed1** 曲线，已在本节勘误；本判定按 seed0 真实曲线执行。
  - **机制门槛通过**：`innovation` specific `43.51% > e_pooled 25.66%`；`delta_mu` specific `39.32%`（≥10%）；`shuffle_z` head `0.73%–1.09%`（三窗口，越过 ep6 继续门槛 0.2%，比 450 iter 高 20–25 倍；论文最终门槛 2% 仍差约 2 倍）。
  - **未过项**：`shuffle/zero` 比值从 450 iter 的 0.064–0.092 回落到 **0.041–0.071**（绝对放大主要来自公共偏置）；`correction²` ep1→ep6 `0.1489→0.0596` 仍单调下降、**未形成平台**；recon `−6.75%`（门槛 15%）。
  - **归因**：ep6 的 `mu_q` 对 `h_t` 的依赖（removal 0.259）强于对观测的依赖（removal 0.165），`h_t` 自身 specific 已升到 12.19%，即 correction 的样本性中混入了递归状态成分，与 `z_prev` 先 L2 normalize 再进 GRU 直接相关。
  - **三口径摘要**（6 条 val，跨度为 ep1-6，标准 ep12-16 窗口不存在）：区间均值 `27.1488`（n=6，实际跨度 1-6）；全轮峰值 `34.8551 @ ep5`；best saved `31.4895 @ ep6`（`interval=2`）。
- **路线 B 后续：`z_prev` normalize 450 iter 单变量消融（2026-09-28，机制 4/4 正向、绝对量级仍不足）**：新增 `z_prev_normalize` 开关（默认 `True`，与此前所有 run 逐位一致），配置 `..._lowdim_z_innovation_rawnorm.py`（commit `d895f10`），RSSM 单测 **58 条通过**。详见 `docs/training_runs_full.md` 第 57 节。
  - **四个观察点全部正向**：① `correction²` 首次形成平台（最后 100 iter 稳定 0.0054，路线 B 同期仍从 0.0047 滑到 0.0041）；② `mu_q` 对观测的依赖首次超过对 `h_t` 的依赖（removal e 0.315 > h 0.276，路线 B ep6 为 0.165 < 0.259，比值 1.57 → **0.874**）；③ `h_t` specific 0.86% → **1.73%**（+2.0 倍）、`innovation` 14.27% → **36.95%**、`correction` 13.51% → **30.97%**；④ `shuffle/zero` 比值 0.064–0.092 → **0.084–0.129**，三窗口同向。
  - **但绝对量级仍不足**：`shuffle_z` head 1.96e-4–3.12e-4（与 normalize 冒烟同量级，距 2% 最终门槛约两个数量级）；`zero_z` 绝对响应同时减半（4.5e-3 → 2.4e-3），即比值上升是「分子分母同时下降、分子降得更慢」；`correction` RMS 0.0574 → 0.0290（−50%）。recon 轨迹几乎重合（末端 1.0852 vs 1.0812），raw KL 0.0657 有界。
  - **结论**：`z_prev` 的 L2 normalize 确实是压制样本信息的因素之一，**该动且要保留**；但它不是充分条件，不构成「可进论文主表」的证据。**即便机制正向，是否继续仍必须由 AP 决定**——这是 ep6 门控分支的硬约束，不能因为机制读数变好就跳过 AP。
  - **运行事实**：GPU 5/6/7、3 卡 DDP、seed 0、deterministic、450 iter；显存 `7436 MiB`、约 `1.08 s/iter`；`iter_450.pth` 已落盘；**无 val**，故无区间均值/全轮峰值/best saved。
- **rawnorm ep6 三方对照（2026-09-28，AP 通过止损、机制全面优于路线 B）**：work_dir `/data/lurui/work_dirs/lowdim_z_innovation_rawnorm_3x2x2_24e_seed0`，GPU 5/6/7、seed 0、24e 日程跑到 ep6 验证落盘后停。详见 `docs/training_runs_full.md` 第 58 节。
  - **AP 差距收窄到 −1.1263**：ep6 Overall 3D moderate `32.8980` vs no2d_igdr seed0 `34.0243`；路线 B 同 epoch 为 `31.4895`（−2.5348）。这是低维 z 系列首次把 ep6 差距压到 1.2 点内（历史：第 50 节 −6.51、第 52 节 −6.90、路线 B −2.53）。**落入预登记的 1–2 区间**。
  - **机制全面优于路线 B ep6**：`shuffle_z` head `0.84%–1.38%`（B 为 0.73%–1.09%，论文门槛 2% 仍差约 1.5 倍）；`shuffle/zero` 比值 `0.077–0.125`（B 为 0.041–0.071）；`innovation` specific `46.70% > e_pooled 16.32%`；`delta_mu` specific `38.01%`；`zero_z` 绝对响应同时低于 B（0.11–0.13 vs 0.15–0.18），即分子升、分母降。
  - **两条反向证据（必须与 450 iter 结论并列）**：① `correction²` 在正式训练里仍**逐 epoch 单调下降**（0.2218→0.0685），第 57 节的「450 iter 平台」不是稳定性质；② `mu_q` 对 `h_t` 的依赖**重新超过**对观测的依赖（removal h/e = 1.46，路线 B ep6 为 1.57，450 iter 曾反转到 0.874）。**结论：rawnorm 改善的是 recurrent 通路的幅值尺度，不是信息流向**；「放大信号 ≠ 改变信息结构」。
  - **三口径摘要**（6 条 val，跨度为 ep1-6）：区间均值 `28.4652`（n=6，实际跨度 1-6）；全轮峰值 `33.8487 @ ep5`（无对应权重）；best saved `32.8980 @ ep6`。
  - **运行事实**：显存 `7438 MiB`、约 `1.05 s/iter`；ep1 前半段 `correction²` 冲到 0.5457、`grad_norm` 峰值 15.87 后自行回落，全程无发散；落盘 ep2/4/6；看门狗在 07:04:50 UTC 于 ep6 验证落盘后停止训练。
- **路线 C 实现 + 450 iter 机制门控（2026-09-28，机制部分通过、绝对身份信号仍不足）**：实现 commit `6d7e865 feat(rssm): add object-centric latent supervision (route C)`，详见 `docs/training_runs_full.md` 第 59 节。
  - **实现**：辅助 head 只吃 `posterior_correction`（`h_t` 不可见，有 pre-hook 回归测试断言 head 输入与 `stat_correction_sq` 逐位一致）；CenterNet 风格 focal loss（alpha=2, gamma=4）；GT 热图由当前帧 `gt_bboxes_3d/gt_labels_3d` 生成（`bev_centers_to_heatmap`，纯 torch）；历史帧不带 target；默认权重 0 时 loss 逐位不变、head 根本不 forward；推理零开销；辅助头在 `init_weights()` 最后初始化以保持旧 checkpoint 逐位可比。**RSSM 单测 74 条通过**（新增 11 条）。
  - **预登记升权有证据**：0.05 跑完 450 iter 后首层 RMS 0.04817 vs Xavier 初值 0.04811（+0.12%）、末层 bias −2.19000 → −2.19207，命中「梯度太弱」条件，按预登记升到 **0.1**；head-only 过拟合探针确认 focal 目标本身可学（40 步内 `prob_at_gt` 0.133 → 0.953），排除接口写错。
  - **机制正向（四项）**：① hit@1 `0.0141 → 0.3988`（约 28 倍，单调）；② `correction²` 最后 150 iter 平台 `0.0077 → 0.0075`，平台值比 rawnorm 450 iter 的 0.0054 高 39%；③ `correction` specific `28.17%`（≥5% 门槛）；④ **上游 `e_pooled` specific 7.62% → 15.33%（+2.0 倍）**，是此前任何配置都没做到的 encoder 侧推进。recon `1.2268 → 1.0682`、raw KL `0.2209 → 0.0764` 有界，未发散。
  - **核心门槛仍未过**：`shuffle_z` head 最好仅 `0.000580`（0.58%），距 2% 论文门槛差约 3.4 倍；`shuffle/zero` 比值三窗口**全部下降**（0.129→0.087、0.120→0.078、0.084→0.061），原因是 `zero_z` 涨得更多（+158%~+174%）而 `shuffle_z` 只涨 72%~88% —— **公共偏置与身份信号同时放大，公共分量放大更多**。结论：路线 C 让 correction 编码了更多观测内容，但没让检测头更依赖样本身份。
  - **诊断口径修正**：首版 recall 用 `prob>0.5`，对 focal 软目标恒为 0（是口径问题不是模型问题）；现改为「每个**有 GT 的类别通道**内 argmax 是否落在该类 GT 中心」的 hit@1，另报 `stat_object_hm_thr50` 作参考。
  - **ep6 门控已完成（2026-09-28/29，AP 通过、身份信号增强、`correction²` 仍塌缩）**：work_dir `/data/lurui/work_dirs/lowdim_z_innovation_rawnorm_oc_3x2x2_24e_seed0`，GPU 5/6/7、seed 0、24e 日程跑到 ep6 验证与权重落盘后停。详见 `docs/training_runs_full.md` 第 60 节。
  - **AP 门控通过，首次单点反超基线**：ep6 Overall 3D moderate `34.2513` vs no2d_igdr seed0 `34.0243`（**+0.2270**），落入预登记的「差距 ≤1」分支。但 ep1-6 均值仍低 `2.2319`（`26.8101` vs `29.0420`），ep1 尤其慢（`13.6636`，比 base 低 1.60），单点反超不能推广为整体追平。
  - **ep6 四类构成不均**：Truck strict `+4.7601`（`26.6900` vs `21.9299`）、Car strict `+0.8743` 为正；Ped loose `−3.9130`（`23.2093` vs `27.1223`）、Cyc loose `−0.8132` 为负。Overall 反超主要由 Truck/Car 贡献。
  - **身份信号相对 450 iter 增强 23–31 倍**：`shuffle_z` head 三窗口 `1.141%–1.364%`（450 iter 为 `0.369%–0.580%`），越过 ep6 继续门槛 `0.2%`；`shuffle/zero` 比值 `0.0753–0.0995`，三窗口均不低于 450 iter，不再退化。论文最终门槛 2% 仍差约 1.5 倍。
  - **source 探针继续正向**：`e_pooled` specific `16.32% → 30.98%`（+90%，450 iter 为 15.33%）、`correction` specific `38.01% → 44.90%`、`innovation` `46.70% → 50.13%`；`correction` RMS 稳定在 `0.25656`（450 iter 时 0.06239），即增益来自方向分化而非幅度膨胀。`delta_mu` specific `44.90% ≥ 10%`，`innovation > e_pooled` 均通过。
  - **两条反向证据（必须与 AP 并列）**：① `correction²` 正式训练里仍**逐 epoch 单调下降** `0.2736 → 0.0793`（−71.0%，逐轮 −20.2%/−33.3%/−24.3%/−18.1%/−12.2%），第 59 节的 450 iter 平台未保持，形态与 rawnorm 几乎相同；② `mu_q` 对 `h_t` 依赖仍**超过**观测（removal h/e = `1.456`，rawnorm ep6 为 `1.458`），posterior 仍由 `h_t` 主导。
  - **三口径摘要**（6 条 val，跨度为 ep1-6）：区间均值 `26.8101`（n=6，实际跨度 1-6）；全轮峰值 `34.2513 @ ep6`；best saved `34.2513 @ ep6`（两者相同）。
  - **ep12 门控已完成（2026-09-29，AP 止损、机制首次越 2%、两者解耦）**：从 `epoch_6.pth` 续训至 ep12，保持 24e 日程与优化器状态，看门狗在 ep12 验证与 `epoch_12.pth` 落盘后停止（06:26:57 UTC SIGINT，GPU 5/6/7 已释放）。详见 `docs/training_runs_full.md` 第 61 节。
  - **AP 止损成立**：ep12 Overall `34.9091` vs no2d_igdr seed0 `39.2953`，差 **−4.3862**；ep8-12 窗口均值 `35.0289` vs `38.8906`，差 **−3.8617**，均超 2 点阈值。ep7 冲到 `35.9549` 后 ep8-12 横盘 34.3–35.9，无后期追赶，**不续 ep16**。
  - **机制侧首次部分过论文门槛**：`shuffle_z` head `[3..6]` 窗口 **2.4290%**（ep6 1.3640%、450 iter 0.0580%），4 条样本一致（2.364%–2.499%）；但 `[100..103]` 1.7101%、`[1800..1803]` 1.0703% 仍未达标且远距离偏离散大。**「已过 2%」只能按窗口限定表述**。
  - **h/e 依赖比首次持续转向观测侧**：`1.456 → 1.275`（`removal e` 0.1380→0.1483、`removal h` 0.2010→0.1891），`innovation` specific 升至 `57.39%`（全程最高）。这是低维 z 系列第一次看到跨 epoch 的信息流向改善。
  - **两条反向证据**：① `correction²` 12 轮**全程单调下降** `0.2736 → 0.0537`（−80.4%），从未持平，辅助监督没有阻止 correction 幅值被压缩；② Truck/Cyc 是主要缺口（ep12 `−6.9324` / `−7.0035`，窗口均值 `−6.2554` / `−3.7707`），唯一持平项是 Car（ep12 +0.1878）。ep6 时 Truck +4.7601 的「优势」被证明是早期波动。
  - **联合判定**：本例是 **AP 明确退化 + 机制明确增强**，既不是成功也不是「机制退化被 AP 掩盖」，而是**机制可测但未转化为检测收益**。按预登记「AP 差距 >2 → 路线 C 单独不成立」，**路线 C 单独止损**，不得据此宣布 B+C 组合版有效。
  - **三口径摘要**（12 条 val，跨度为 ep1-12）：区间均值 `35.0289`（标准 ep12-16 窗口不存在，用实际共同区间 ep8-12，n=5）；另附 ep1-12 均值 `30.9967`（n=12）；全轮峰值 `35.9549 @ ep7`（无对应权重）；best saved `34.9091 @ ep12`（落盘 ep2/4/6/8/10/12 中最高）。
  - **下一步（区分实验，不改变 KL 口径）**：① 把 `z_proj` 直连更高分辨率读出（当前 16×16 再上采样到 216×248，可能不足以影响 Truck/Cyc 的尺寸/朝向回归）；② 把 object 监督从「只监督目标中心」换成尺寸/朝向/速度辅助目标（缺口正集中在需要几何回归的类别）。两者可与路线 E 解耦。
  - **仍未做**：路线 D（跨样本去塌缩 `L_common + L_var`）/ E（KL balancing + 按 cell 聚合 free-bits）未开始。注：当前 `clamped_ratio` 0.9440 是**逐元素**口径（`free_nats=0.1`，8192 维），不能据此断言 free-bits 失效，只作路线 E 动机。
- **本次主线结论**：三项结构修复（差分重建、排名损失、空间读出）全部未过门控，路线 A 的两轴修复均已证实有效但叠加后仍差 32 倍，完整曲线与归因见 `docs/training_runs_full.md` 第 53、54 节。
  - **回主线：Motion-Aligned Innovation RSSM（MAI）（2026-09-29/30，450iter 冒烟 + ep6 门控全部通过、ep12 门控通过，ep16 续训中）**：按用户第 61 节后结论，低维路线止损、回到全分辨率主线，只把 innovation posterior 移植过来。新类 `MotionAlignedInnovationRSSMFusion`（父类 `MotionAlignedRSSMFusion` 全保留：216×248 latent、ConvGRU `transition`、deformable h/z 对齐、`output_proj` 残差读出、KL+recon），唯一新增 `obs_prior(h_t)` 与 `L_obs=0.05*smooth_l1(e_hat, stopgrad(e_t))`；`delta_mu=posterior_mu([h_t, innovation])`、`mu_q=mu_p+delta_mu`。commit `3acbdcb`，RSSM 单测 **85 条通过**（原 75+新 10，含父类 RNG 流不变与主线 checkpoint 可加载），工具单测 12 条通过。详见 `docs/training_runs_full.md` 第 62 节。
  - **标准 RSSM 同 epoch 机制基线（用户步骤 1，已完成）**：seed0 的 ep6/12 权重已被 2026-09-24 清理删除，改用配置相同、权重完整的 **seed1**。216×248 全分辨率三窗口 `shuffle_z` head：ep6 `49.73% / 3.30% / 3.36%`、ep12 `2.71% / 4.71% / 4.14%`；`zero_z` head ep6 `36.97% / 40.87% / 44.29%`、ep12 `26.39% / 47.66% / 54.34%`。**近距 ep6 的 49.73% 是单样本主导的假象**（样本 3 达 161.6%，样本 4/6 仅约 1.1%），须单独标注。
  - **基线关键判读**：标准主线 `e_t` sample-specific 33.74%→66.35%（上游信息充足），但 `mu_q` 特异占比反向从 22.48% 降到 18.75%，h/e 依赖比 2.228→2.338 —— **posterior 越来越依赖 h_t、越来越忽略信息充足的 e_t**，正是 MAI 要修的形态问题。同时标准主线中/远距 shuffle（4.71%/4.14%）**高于路线 C**（1.71%/1.07%），验证了「低维还没超过原主线」的判断。
  - **450 iter 冒烟通过（步骤 3）**：GPU 5/6/7、seed 0、deterministic、无 val、`EXIT=0`、无 NaN/Inf、17.27→17.28 GiB/卡、1.55–1.61 s/iter。recon `0.9537→0.1649`（−82.7%）、`stat_obs_pred 0.1249→0.0484`（−61.2%）、`innovation²` 0.81–0.94 有界、raw KL `1.7304→0.2258` 有界、grad_norm 稳在 16。**唯一下行风险：`mu_diff² 0.3178→0.0417`（−86.9%），仅末 100 iter 持平**，须由 ep6 门控核查是否再次塌缩。
  - **ep6 门控已完成（步骤 4，2026-09-29，三项门控全部通过且 AP 反超）**：work_dir `/data/lurui/work_dirs/fgfull_N4_no2d_igdr_mai_2x4_24e_seed0`，GPU 5/6/7、seed 0、24e 日程跑到 ep6 验证与权重落盘后停（val 19:15:12 UTC 写完，看门狗 `me_rssm/sanity/watch_mai_ep6.sh` 自动停训并跑 probe，SIGINT 退出）。详见 `docs/training_runs_full.md` 第 62.9–62.15 节。
    - **AP 反超基线 +1.9046**：ep6 Overall 3D moderate `35.9289` vs no2d_igdr seed0 `34.0243`；逐类别 delta Car **+8.0021**、Truck +1.5706、Ped +0.0140、Cyc **−1.9681**（唯一负项，仍在 ≤2 内）。ep1-6 均值 `30.1764` vs 基线 `29.0420`（**+1.1343**，n=6）；ep3-4 曾分别落后 0.42/1.18，ep6 才重新反超。
    - **身份信号三窗口全部越过 2% 论文门槛**：`shuffle_z` head 近/中/远 = **14.94% / 8.11% / 5.68%**（标准 RSSM 同 epoch 3.30%/3.36%，即 2.5×/1.7×；路线 C ep6 仅 1.36%/1.16%/1.14%）。`shuffle/zero` 比值 0.302/0.168/0.118，标准为 0.081/0.076。保留项：远距窗口仅近距的 38%，样本离散未消失。
    - **h/e 依赖比首次降到 1.0 以下（0.9996）**：标准主线 2.228、路线 C ep12 最低只到 1.275。`h_t` specific 20.65%→13.51%、`mu_p` 22.25%→11.56%，而 `mu_q` RMS 0.297→0.394、`correction` RMS 0.108→0.165 —— posterior 不再靠 `h_t` 的公共底色撑幅度。`innovation` specific 47.93% > `e_pooled` 27.43%。
    - **`mu_diff²` 首次出现非单调回升**：ep1 1.2663 → ep4 0.0976 → **ep5 0.1627** → ep6 0.0686，直接否定「correction 必然单调塌缩」。`obs_pred` 稳定 0.027–0.034，`innovation²` 0.98→0.71 未塌缩，`kl_raw` ep1 15.9 后稳定 0.62。
    - **三口径**（ep6 截断，n=6）：区间均值（实际跨度 ep1-6）`30.1764`；另附 ep3-6 均值 `33.2634`；全轮峰值 `35.9289 @ ep6`；best saved `35.9289 @ ep6`。
    - **判定**：按预登记「AP 差距 ≤1 且机制继续增强」成立，已从 `epoch_6.pth` 续训至 ep12（`mai_ep12` + `mai_ep12_watch`）。ep12 复核项：ep8-12 均值 ≥ `38.3906`（基线 −0.5，目标 `39.3906`）；`shuffle_z` 是否继续向 2% 靠拢；h/e 比是否守住 ≤1；`mu_diff²` 是否保持非单调。
    - **保留意见**：单 seed、单 epoch 的 +1.90 不能当结论（基线三 seed 在 ep12-16 的 std 为 1.35），且 ep3-4 曾连续落后；判定依据是「按预登记规则可继续」，不是「已统计证实」。
  - **三口径（450 iter 冒烟）**：IterBasedRunner 无 val，**不产生区间均值/全轮峰值/best saved**，不能给 AP 结论。
 - **ep12 门控已完成（步骤 5，2026-09-30）**：2026-09-30 01:34:35 → 07:49:07 UTC，从 `epoch_6.pth` 恢复到 ep12 验证与 `epoch_12.pth` 落盘后停（24e 余弦日程与优化器状态保留，GPU 5/6/7、seed 0）。详见 `docs/training_runs_full.md` 第 63 节。
   - **AP 门控通过、小幅领先**：ep8-12 五轮均值 `39.3392` vs no2d_igdr seed0 `38.8906`，差 **+0.4485**（门槛为 ≥ `38.3906`，目标 `39.3906` 差 0.05 未达）；ep12 单点 `39.2805`（−0.0148）；全轮峰值 `39.6165 @ ep10`；best saved 同为 `39.6165 @ ep10`。逐类别窗口均值 Car **+4.0009**、Truck **+1.4678**、Ped −1.2272、Cyc **−2.4457**（Cyc 已越过 2 点缺口）。
   - **机制优势部分回落**：三窗口 `shuffle_z` head `3.4918% / 4.3686% / 5.9410%`，近距从 ep6 的 14.94% 回落 76.6%；相对标准 RSSM ep12（2.71%/4.71%/4.14%）仅 1.29×/0.93×/1.43×。**「z 样本判别力大幅增强」只在 ep6 成立，不能作为 ep12 结论。**
   - **唯一持续强化的是依赖方向**：h/e 依赖比 `0.9996 → 0.8418`（标准主线同期 2.228 → 2.338，反向移动），`correction` specific `35.76% → 46.28%`、`innovation` specific `47.93% → 66.39%`；但 `innovation²` 0.708→0.287、`mu_diff²` 0.0686→0.0364，correction 绝对幅度仍在收缩。按预登记「AP 恢复到基线 −1.0 内 → 继续 ep16」启动续训；用户第 6 步几何辅助监督的触发条件（AP 保住但无提升且 Cyc 缺口扩大）尚未满足，暂不加新监督。
 - **ep16 续训已完成（步骤 5 延伸，2026-09-30）**：2026-09-30 10:37:10 UTC 从 `epoch_12.pth` 恢复，ep16 val 14:42:29 UTC 写出、`epoch_16.pth` 落盘，看门狗 14:42:51 停训并于 14:44:44 完成三窗口 + source 探针；GPU 5/6/7 已释放。详见 `docs/training_runs_full.md` 第 64 节。
   - **三口径**（16 条 val，跨度 ep1-16）：区间均值（标准 ep12-16，n=5）**40.1242 ± 0.8614**；另附 ep1-16 均值 `36.0257`（n=16）、ep13-16 均值 `40.3351`（n=4）；全轮峰值 **41.4160 @ ep16**；best saved **41.4160 @ ep16**（落盘 ep14/ep16 中最高）。
   - **AP 判定**：对同 seed0 基线 `39.2809` 高 **+0.8434**；对三 seed 基线 `40.4400 ± 1.3475` 低 **−0.3158**，在 seed 间噪声内。ep12-16 逐类别 vs seed0：Car **54.9341 vs 47.8399（+7.0942）**、Truck **30.8444 vs 29.7246（+1.1198）**、Ped **27.5324 vs 30.9277（−3.3953）**、Cyc **47.1859 vs 48.6313（−1.4454）**。Cyc 缺口从 ep8-12 的 −2.4457 收窄到 −1.4454，Ped 缺口从 −1.2272 扩大到 −3.3953；增益仍集中在 Car/Truck。
   - **机制判定（ep12→ep16）**：`shuffle_z` head 近/中/远 `3.4918/4.3686/5.9410 → 3.8653/4.1821/5.4094`，近距小幅回升但中/远回落，仍与标准主线同量级（ep12 标准 2.71/4.71/4.14）；h/e 依赖比 **0.8418 → 1.1236**，**不再保持 <1**（标准主线 2.338）；`correction` specific `46.28% → 38.01%`、`innovation` specific `66.39% → 67.03%`、`obs_prior` specific `60.80% → 55.12%`。**MAI 的早期机制优势没有随训练保持；ep16 的 AP 提升不能归因于 z 身份信号持续增强。**
   - **训练稳定性**：ep13-16 `recon 0.0053→0.0044`、`kl_raw 0.5476→0.5383`、`clamped 0.9924→0.9931`、`mu_diff² 0.0338/0.0345/0.0325/0.0335`（非单调、有平台）、`obs_pred 0.0192→0.0174`、`innovation² 0.2171→0.1595`；无发散，`mu_diff²` 未回到低维路线的单调塌缩，但绝对量级仍小。
   - **下一步判定**：AP 未停滞（ep16 单点 41.4160 为全程最高，窗口均值高于同 seed0 基线、低于三 seed 均值 0.32），且 Cyc 缺口未扩大、反而收窄；按用户第 6 步的触发条件「AP 保住但无提升」尚不完全满足。当前优先补 seed1/2 复现该单 seed 结论，再决定是否单变量加几何辅助监督；路线 E（KL balancing/free-bits）仍最后。
 - **MAI seed1 复现已启动（2026-10-01）**：`seed1`、GPU 5/6/7、deterministic，配置与 seed0 完全相同，仅 `--seed 1` 与 work_dir 不同；work_dir `/data/lurui/work_dirs/fgfull_N4_no2d_igdr_mai_2x4_24e_seed1`，日志 `/tmp/mai_seed1_ep16.log`。tmux `mai_seed1_ep16` + `mai_seed1_ep16_watch`，看门狗 `me_rssm/sanity/watch_mai_ep16.sh` 已参数化，ep16 落盘后自动停训并输出 `/tmp/z_util_mai_seed1_ep16_{w3,w100,w1800}.json` 与 `/tmp/post_source_mai_seed1_ep16_stride700.json`。目的：判定 seed0 的 +0.84（对同 seed 基线）是否为 seed0 对点波动；同时复核 h/e 依赖比是否在所有 seed 都回升到 >1。
   - 运行保护：看门狗新增 `START_EPOCH` 判定，仅当 `epoch_16.pth` 修改时间晚于本次看门狗启动时才触发，防止复用旧日志/旧权重误触发（2026-10-01 03:08 的 seed0 默认参数误触发已修正，probe 数值经核对与原记录一致）。
   - **中期观察（ep1-6，2026-10-01）**：seed1 ep1-6 Overall `17.82 / 28.14 / 35.98 / 37.36 / 36.61 / 42.77`，ep6 已显著高于 seed0 ep6 `35.93` 与 seed0 基线 `34.02`；ep6 逐类别（Car/Truck/Ped/Cyc，moderate lane）`51.64 / 35.31 / 31.92 / 52.23`。**但 seed1 的 no2d_igdr 基线本身就更强（ep12-16 = 41.9185 vs seed0 39.2809），绝对单点不能直接比较，必须以 ep12-16 同 seed 配对窗口为准。**
   - **配对更新（ep7，2026-10-01）**：seed1 MAI 逐轮 vs 同 seed no2d_igdr 基线差值：ep1 `−0.16`、ep2 `+2.97`、ep3 `−0.05`、ep4 `+2.92`、ep5 `+0.39`、ep6 **`+5.45`**、ep7 `+0.29`。早期与 seed0 的 +1.90 ep6 同向；seed1 基线后期更强，最终仍只认 ep12-16 配对窗口。
   - **seed2 自动续接已上线（2026-10-01 17:13 UTC）**：旧的 seed1 专用 watcher 已替换为链式脚本 `me_rssm/sanity/watch_mai_seed1_then_seed2_ep16.sh`。它会在 seed1 ep16 验证与 `epoch_16.pth` 落盘后停训、等待 seed1 四个 probe 完成并确认 GPU 5/6/7 空闲，再以 `seed=2`、同一 MAI 配置、`deterministic`、work_dir `/data/lurui/work_dirs/fgfull_N4_no2d_igdr_mai_2x4_24e_seed2` 启动 seed2，最后在 seed2 ep16 落盘后停训并执行同一套 probe。脚本已做隔离彩排：验证了行号/时间双重 stale-guard、半成品 checkpoint 过滤、seed2 崩溃后清理残留 tmux 并从最近完整权重恢复、探针失败不阻断续接、探针 30 min 硬超时。正式运行时不改 `max_epochs`，仍靠 ep16 闸门停训。
   - **首夜中断与恢复（2026-10-02）**：链式 watcher 在 10-01 19:36:54 正确命中 seed1 ep16 并发 SIGINT，但 torch distributed 退出耗时超过原定 600 s；watcher 在 19:46:55 以 `seed1 did not stop cleanly` 退出，**seed2 未自动启动**。seed1 的 `epoch_16.pth`（19:25 落盘，694 MB）与 ep16 验证均完好，GPU 5/6/7 随后空闲。修复：`STOP_TIMEOUT_SEC` 放宽到 1800 s，且停训超时后只要 GPU 已空闲即视为停止成功；新增 `START_PHASE=seed2` 支持中途接管。10-02 03:01:08 以该模式启动 seed2，03:05 `Epoch [1][100/1902]`，训练正常。seed1 缺失的四个 ep16 probe 已由人工补跑并落盘。
   - **MAI seed1 ep16 结果（2026-10-02，已完成）**：见 `docs/training_runs_full.md` 第 65 节。现行 Peak-3 为 **41.1204（ep6/15/16）**，对同 seed1 no2d_igdr 基线 **42.4257** 为 **−1.3053**；旧 ep12–16 窗口 `39.4122 vs 41.9185` 只作稳定性背景。MAI 的 seed0 收益未在 seed1 复现，按当时预登记继续到 seed2。
   - **MAI seed2 ep16 与三 seed 终判（2026-10-02，已完成）**：见 `docs/training_runs_full.md` 65.8/65.9 与第 67 节。seed2 Peak-3 **40.5551（ep12/14/8）**，对同 seed2 基线 **41.4676** 为 **−0.9125**。三 seed Peak-3 配对 Δ = `+0.5815 / −1.3053 / −0.9125`，均值 **−0.5454 ± 0.9955**；旧窗口均值 `39.8529 vs 40.4400` 只作稳定性背景。结论仍是 seed0 收益未复现，不作为 AP 正主张。
   - **机制与 AP 解耦（已定量）**：三 seed 都能测到 `shuffle_z` head 4.75%–6.74%、`innovation` specific 高于 `e_t`/`obs_prior`、`correction` specific 稳定 37–39%、h 侧依赖低于标准主线 2.338；但 seed1/seed2 机制读数更好时 AP 反而更低或持平。**判定：innovation posterior 保留为机制级组件（Method/Analysis），不作为 AP 主张；检测收益赌注转到 MCI 合并模型。** 类别上 Cyc loose 是唯一三 seed 同号缺口（−1.4454 / −5.8917 / −1.4660，均值约 −2.93）。

3. **框架级审查（2026-10-02，纯分析，无训练动作）**：遍历全部训练记录与代码后的 RSSM 机制级问题清单（P1 读出把 z 退化为公共偏置、P2 free-bits 短路 KL、P3 predict-correct 不闭环、P4 Doppler 未进动态、P7 机制-AP 解耦——含 seed1 ep16 探针新读数：机制读数良好但 AP −2.51）与改进路线（MAI×ME-RSSM 合并 + 可靠性门控读出 + state_init/差分重建）、实验序列建议（不打断当前 seed2/fgfull18 队列），见 `docs/rssm_review_20261002.md`。
4. **两项只读测量完成（2026-10-09，GPU4 用户授权窗口；结果入档 §69）**：
   - 测量(1) 区域依赖分解（GT 框前景 / 能量匹配背景 / Doppler 分区）：**DC-RSSM-1 ep16 的 `shuffle_z` 在前景上无集中**（fg−bg_hi = −0.0001，5/12；fg 甚至低于全背景均值），而 **baseline MAI ep14 的前景集中极强**（fg 0.1888 vs bg_hi 0.0438 = 4.3×、vs bg_top10 12.1×，12/12）。⇒ 按预登记判读规则：**瓶颈在读出头而非状态容量，「方法探索 2」里的「前景-only RSSM」方向不立项**。DC 代际（确定性 + innovation 后验）丢失了 MAI 具有的「目标特异」状态内容——这是跨代际条件参照，只能作为 Analysis 线索，不能归因于单一模块。
   - 测量(2) 重建目标 headroom：现役 `pool16_globalstd` 目标在 DC-RSSM-1 ep16 上 **95.5% 的方差是样本无关模板**（特异仅 4.5%）；换成**帧差分**目标后样本特异占比 **97.8%（21×）**，三个 checkpoint 稳定；L1 解析自车全补偿后仍保 **68.8%**。工具校验锚已复现 §51/52 表（偏差 ≤2.3 pt）。⇒ **重建目标改革升为首要候选**，取代「裁剪状态／前景-only」。
   - DC-RSSM-2 ep16 必查项已闭环：`warp_scale` 平台在 ep7 起被打破，但到 ep16 也只到模块满程位移的 **12.93%**（P5 口径，见 §68.9j）。
5. **DC-RSSM-2 ep16 终判完成（2026-10-10，入档 §68.9j）：AP 门 REJECT、L1 机制门 PASS。**
   - AP：ep12-16 窗口 **38.5345**（基线线 39.2809 → **−0.7464**；MCI-v2−0.5 线 38.8786 → **−0.3441**）；Car +5.5747 PASS、Truck +1.0659 PASS、**Ped −6.3493 FAIL**；峰值/best saved 41.1838@ep8、last val 39.2968@ep16。
   - 机制：**P5 L1 toggle 8/10 通过**（learned vs 强制 0 降低静态格跨帧残差；非惰性 0.058 m/frame = 满程 12.93%；**强制 1.0 只赢 5/10** ⇒ 收益幅度敏感、局部于约 13% 工作点）；P1 三窗 `shuffle_z` **5.62/5.39/5.54%**（家族最好）；P2 `correction` 特异 41.77%；P4 稳健解误差 0.1–0.2%（朴素 24–95%）。
   - **判定动作（按预登记）**：**停止 DC-RSSM 方向**，不写 GO、不启动 ep16→ep24 续训，不做超参扫描；机制归因已入档，转论文机制分析（§69.8 + `docs/rssm_paper_directions_20261008.md`）。
   - 家族形态第五次复现：Car/Truck 大涨、Ped/Cyc 大跌、Overall 不过门（MCI 三 seed + DC-RSSM-1/2）；机制读数越好、AP 越不动（P7）仍是未解的核心问题。

- **契约审计已完成（2026-10-10，只读，见 §70）**：真实目标 = 全分辨率**原始**
  未标准化当前帧 `bev_feats`，**无 detach**、权重 1.0、
  **实际只有最后 1 帧历史 + 当前帧**计 recon、等权平均（`rssm_bptt_steps`
  默认 `1`、config 未覆盖 ⇒ `burn_in=2`；前 2 帧仅 burn-in、无 loss）；
  低维家族的 pool+标准化+detach 契约**不同**（§53 的失败不能外推）。
  实测：recon 项自 ep4 起低于总损失 0.5%、ep24 仅 **0.18%**；KL 被 free-bits
  完全吸收（clamped 0.9985、raw KL 0.597 < 1.0）；`μ_q−μ_p`² 单调降到 0.0072。
  ⇒ **目标项太小是各代改状态侧/读出侧都不动 AP 的直接解释**。
  另实测：窗口内各帧**共享同一几何增强**（`TJ4D_dataset.py:333-335,369-370`），
  差分目标「被增强差异主导」的风险不成立。

- **阶段 0.2 GPU 只读复测已完成（2026-10-10，GPU5，见 §70.6）——目标改革的
  承重前提被否**：① 真实目标在跨场景 16 样本窗口上 **56.5% 是样本特异的**，
  不是「95% 共享模板」；§69 的 95.5%/21×/6.28× 主要由**同场景连续帧窗口**
  + pool16 候选构造产生（同一 checkpoint 换窗口：pool16 5.7%→32.9%、
  fullres 13.5%→59.8%）。② 差分目标特异占比 93.7% **等于纯噪声地板**
  (S−1)/S = 93.75% ⇒ 该统计量对「是否含信息」没有区分力。③ 按现役契约
  （权重 1.0、不缩放）换差分会把目标能量压到 **4.0%**，recon 项从 0.18%
  进一步降到 ~0.007%，**削弱**对 z 的约束，与立项目标相反；补尺度即第二变量。
  另：草案原命令（`--stride 17 --require-classes 2`）只选到 **2 帧**——全 val
  满足「四类同时 ≥2 GT」的帧仅 35 个且集中在同一场景块，S=2 的地板恰是 50%，
  那一次产物已作废。

- **候选 A 已按排序落地（2026-10-10，见 §71）：代码 + 单测 + S0 只读探针 +
  450 iter 机制冒烟全部完成，未做任何 AP 宣称。**
  - 实现（commit `76d2721`）：`SemanticReadoutRSSMFusion`，只动两处 ——
    z 专属 CentreNet 热力监督 `loss_rssm_sem` + 零初始化 `z_cls_logits`
    加到 `conv_cls` 的分类残差；重建目标/KL/对齐/头几何/日程全部沿用标准
    `no2d_igdr`。控制臂 `sem_supervision_weight=0`（C2）、`cls_residual=False`（C1）、
    `sem_head_input='h'|'feat'`（C3）。
  - S0 门（只读，GPU5）：**S0-b 身份 PASS**（分类/回归输出与基线逐位相同，
    max|Δ|=0.0；额外缺失键恰为新模块 6 个）；**S0-d 压力 PASS**
    （语义项占 z 上梯度 90.2%）；**S0-e 存活/分离 PASS**（`∂loss_cls/∂W_cls=0.871`，
    `∂loss_rssm_sem/∂W_cls=0`）。
  - 探针修正一处（commit `44cb425`）：首轮 S0-e 的 FAIL 是**判据选样错误**——
    train split 第一个 batch 是历史帧无效的边界样本，残差被设计性置零
    （只影响 0.75% 样本）；且零初始化下"前向残差恒为 0"本身就是 S0-b 的身份契约，
    不能兼作存活证据。现已改为「选有效历史 batch + 用 `∂loss_cls/∂W_cls`
    与扰动后残差两条独立读数」。
  - 450 iter 冒烟（3 卡 GPU5/6/7、seed0、`iter_450.pth` 落盘、无 NaN/OOM、
    17099 MiB、1.53–1.60 s/iter）：`loss_rssm_sem` 21.40 → 2.27（−89.4%，
    末 5 点均值 2.398，占总损失 39.3%）；`stat_cls_res_rms` 0 → 0.184（读出被激活）；
    **但 `hit@1` 仅 0.120、`thr50` 仅 0.0033**（450 iter ≈1% 日程内的早期读数，
    不是机制判据，S1 判据在 ep6）。另记录一处口径差异：`KLScaleSchedulerHook`
    只实现 `before_train_epoch`，`IterBasedRunner` 从不调用它 ⇒ 冒烟里
    `kl_scale` 恒为 1.0，recon/KL 绝对量不可与 epoch 模式逐点比较。
  - 回归：`test_rssm_fusion` 85 passed、`test_semantic_readout_rssm` 11 passed、
    `test_grad_paths` / `test_config_build` / `test_fgfull_config` /
    `test_mci_config_build` / `test_equivalence` 全绿。
  - 正式 S1 训练已启动（2026-10-10，3 卡 GPU5/6/7、seed0、deterministic、
    24e 完整日程，`--work-dir ..._semA_seed0`），ep6 看门狗 `semA_watch`
    在 `Epoch(val) [6]` + 新鲜 `epoch_6.pth` 同时出现后中断训练并跑
    M1–M4 门 + 三窗反事实 + source 探针；**判定仍是人工步骤**，脚本从不自动
    启动后续训练。
  - ep6 证据链三次预检修复（ep6 未产出时完成，全部有单测；这些若留到
    ep6 后才暴露，会让 6 小时训练的整包证据作废）：
    1. `52fc69d`：M4 donor residual 未随 `pts_feats` 一起搬到 CUDA，
       `_expand_cls_logit_residual` 的 `index_select` 会 device mismatch 抛错。
    2. `6c26bc3`：看门狗 P1/P2 探针是 MCI/DC 专用，semA 上直接
       `AssertionError: target model is not a gated variant`。新增
       `probe_z_utilization_standard.py`（`dz.ZIntervention` 后验重写 +
       **转发部署态 class residual**），`probe_z_util_region_split.py` 同样
       转发（旧配置下为 `None`，§69 读数不受影响）。
    3. `bc0bd9d`：`object_min_radius` 从 config 读出后被丢弃，四个
       `make_target` 调用全部落到硬编码默认值 2（当前 config 恰好也是 2，
       所以只是"碰巧正确"）；现改为必填参数并加拦截测试。
  - 判据口径两处写定（均在 ep6 读数未知时，避免事后调门，门槛数值一律不动）：
    `fdbded2` M2 的「`h_t`（或 `feat`）」按 **z 排他性**严格读法固定为
    **两臂各自** ≤ −30%（与探针既有实现一致）；`f287057` 记录 M1 的
    `hit@1 ≥ 0.60` 是**跨网格外推**（先例 route-C 在 16×16 池化网格、
    `min_radius=1`；A 在 full-res 216×248、`min_radius=2`，随机基线
    1.6e-2 vs 7.5e-5），故新增 `hit1_chance` / `hit1_excess_over_chance`
    作为**不进门的补充读数**；若 M1 因口径擦线，按「证据不足」处理并补
    full-res 同口径对照，不直接当机制否定。
    A 侧训练期同口径（train split）ep1/ep2：`hit@1` 0.159/0.241、
    `thr50` 0.073/0.232。
  - ep6 证据链第四处预检修复（`0b4e0cc`，ep6 未产出时完成）：
    **看门狗没有失败传播**——它是一串不打 `&&` 的探针调用，任一探针死掉
    （OOM / CUDA error / 融合族不匹配）都不写 JSON，而日志仍走到
    `probes done`，缺产物会被误读成"门没过"。现由判定器
    `semA_ep6_verdict.py` 的 `check_evidence()` 逐一校验五份产物的存在性与
    schema，证据包不完整时**即使四门全过也报 `NOT EVALUABLE`**，绝不输出
    `ALL PASS`；同时 gate JSON 新增 config/checkpoint 的
    sha256/size/mtime 指纹，防止读到被覆盖的旧权重。新增
    `test_semA_ep6_verdict.py`（16 条，含生产者—消费者契约测试：判定器要求的
    键必须是探针实际写出的键，任一侧改名会让测试红而非静默 INCOMPLETE）。
    门槛数值、采样窗口、模型与日程均未动；看门狗脚本本身未改（正处等待
    循环，改它须重启会话）。详见 §71.9.6。
  - ep6 证据链**第六处**（最严重一处）预检修复（`118fa2a`，ep6 未产出时
    完成）：M1–M4 的 GT 读错位置。`rollout()` 从 `img_metas[-1][0]` 取
    `gt_bboxes_3d`/`gt_labels_3d`，但 `CustomCollect3D2.meta_keys` **不含 GT**；
    GT 在 sample 顶层且是逐帧列表（`[-1]` 为当前帧，与 `R4Det` 交给
    `set_object_gt` 的当前帧 GT 同源）。后果：每次运行都在**第一个 clip**
    抛 `KeyError` 且**不写 gate JSON**，四门 + 三窗 + source 整包证据全废。
    已抽出唯一入口 `sample_current_gt()` 并加 6 条回归测试（回退修复即红）。
    用 450-iter 冒烟权重实测：旧版 `KeyError` 无 JSON，新版正常写出四门。
    等价性：10/10 clip 标签与 `get_ann_info` 一致，热图与训练同款光栅化器
    逐位相同。同批静态核验其余三件（z-util 三窗索引 4/4、source 探针
    正确选 `transition`、看门狗 offset 无自映射）**均无需改动**。详见 §71.9.7。
  - ep6 证据链**第七处**预检修复（`7d13b19`）：gate JSON 原先只在 M1–M4
    全部走完后一次性落盘，M3/M4 中途崩溃会把算完的 M1/M2 一起丢。现改为
    `write_report()` 原子写（temp + rename），并在 M1/M2 后、M3 后各 flush；
    判定侧同步把「门键缺失」渲染为 **`NOT MEASURED`** 而非 `FAIL`（没测到
    ≠ 测到没过）。新增 4 条测试，`test_probe_semreadout_ep6` 增至 36 条；
    450-iter 冒烟实跑确认四门正常写出且无 `.tmp` 残留。详见 §71.9.8。
  - ep6 证据链**第八处**修复（`e7fbb77`）：§71.9.3(2) 的 M1 例外原先只是
    一句 `NOTE`，聚合行仍报 `NOT ALL PASS`，**预登记的例外从未生效**。
    现写成可执行分支 `m1_grid_limited()`（阈值全部由预登记值导出：
    `excess >= 0.60 − 0.016`），触发需 thr50 过线 + hit@1 掉线 + 超额健康
    + **M1 为唯一未过的门**；命中时输出 `INSUFFICIENT EVIDENCE`，不记为
    机制否定。新增 8 条互斥性测试，三份 probe 测试合跑 64 passed。
    详见 §71.9.9。
  - ep6 证据链预防性加固（`30333b0`）：看门狗加环境预检
    （`command -v python` + `python -c 'import torch, mmcv, mmdet3d'`），
    任一失败即 `ABORT` 退出而不是让每个探针静默失败、日志仍写
    `probes done`。本机现行 `.envrc` 实测可正常激活（该风险当前未触发）。
    正/负向路径均已实跑验证；改脚本后已重启看门狗会话。详见 §71.9.10。
  - ep6 证据链**第九处**修复（`0fae53f`）：`_sem_source()` 对未识别的
    `sem_head_input` **静默返回 `feat`**，而 M2 靠运行时切换该属性构造
    h/feat 控制臂——拼写错误会让 h 臂静默等于 feat 臂，把同一张量的两次
    测量当作两个控制臂。现改为非法值 `raise ValueError`；新增 T13
    （三合法臂 + 7 个非法值），回退即红，`test_semantic_readout_rssm`
    12 passed。详见 §71.9.11。
  - ep6 证据链预防性加固（`f691561`）：看门狗**不能在这里执行**，故参数名
    漂移/窗口缺失只会在 ep6 当场炸成「探针 argparse 退出、不写 JSON」。
    新增 `test_watch_semA_ep6_cli.py`（10 条纯静态测试）：解析看门狗真实
    调用，断言每个 flag 都被目标探针接受、必需 flag 齐全、三窗口与 gate
    clip 计划未变、`--output` 互不重复、判定器仍在最后且脚本不含任何续训
    路径。改坏 flag 即在测试里被发现。五份测试合跑 86 passed。详见 §71.9.12。
  - §72 训练记录**机械生成器**上线（`7abd4ee`）：AGENTS 规则 5/6 要求三口径
    分别写清 + 逐 epoch 曲线 + 逐类别拆解，手抄正是本项目出过错的地方。
    新增 `semA_ep6_record.py`（只读、CPU）：`import` 判定器并复用其
    `check_evidence`/`m1_grid_limited`/`val_by_epoch`/`EVIDENCE`（门槛逻辑
    **单源**，一致性有测试断言），从证据包 + `*.log.json` 渲染 §72 草稿到
    work_dir（**不改正典**），无法自动取得运行事实写成可见 `FILL` 并在
    stderr 计数告警。同时修**证据侧**一处缺陷：M1/M2 逐 clip 条目原先不带
    clip 索引，三臂只能按位置对齐，某 clip 因无 GT 被丢弃时会**错位比较
    不同 clip**；现附上调用索引（纯增量，丢弃时不错位，已单独验证）。
    另加三窗**同一索引警告**：真实看门狗按 `start-index=3/100/1800` 取窗，
    三窗由构造保证不同，故该警告是防探针回归/手工改窗的护栏；已在手工
    同窗**替身包**上验证触发（替身只验告警路径，不作机制读数——冒烟是
    `IterBasedRunner`，没有真实三窗 JSON）。看门狗在判定器之后自动渲染
    草稿，CLI 契约测试扩到 12 条。回归 **117 passed**（含 §72.8 修复新增的
    3 条，见下）；看门狗会话已按偏移
    约定重启（新起点 18:13:58 UTC），训练同 PID 未受影响。详见 §71.9.13。
  - §72.8 只读 `rms` 的缺陷修复（`eeaa32d`）：初版渲染丢掉
    `sample_specific_energy_frac`（审计线依赖量）与 `mu_q_removal_of_h/e`
    比值（跨代对照 2.338/0.8418/0.605），且「只有 `rms`」的**残缺** source
    文件会渲染成半空表而无提示——**等于可以把替身当读数粘进记录**。现渲染
    完整四字段块 + h/e 比值，缺失时明确标注「不是完整读数、不得引用」；
    用真实 MAI ep12 产物校验（`e_pooled` 64.28%、h/e 0.842 复现记录），
    删护栏即测试变红。`test_semA_ep6_record` 增至 29 条、六份合跑 117 passed。
    详见 §71.9.13。
  - 残缺证据包下的**不实渲染**修复（`6594de5`）：H1 标题原先把「什么都没
    测到」也写成「未全门通过」（该措辞意为「测了、有门没过」，属机制结论），
    现为 `NOT EVALUABLE（证据不完整）`；M3 的 `None/None` 与 M4 的 `bar`
    亦改为 `NOT MEASURED`/`n/a`。同时发现上一版断言**可被正文同名字样满足**
    （删掉修复不会变红），新断言只看首行、回退即红。`test_semA_ep6_record`
    36 条、六份合跑 **124 passed**。详见 §71.9.13。
  - 门控采样点在**真实** val 集上的只读预检（§71.9.14）：gate 采样点解析为
    `[3,203,...,1803]` **满 10 个**（M3 的 ≥8 与 10 帧符号检验由构造满足）；
    10 个采样点当前帧 GT 为 3/4/3/11/4/2/6/6/1/2、**无空帧**且主类含
    Car/Truck/Cyclist **三类**，任意 clip 都能找到异类 donor（M4 不会退化到
    兜底分支）；z-util 三窗解析为 `[3..6]/[100..103]/[1800..1803]`
    **互不相同**。**注意**：clip `1603` 只有 1 个 GT 目标，M3/M4 每 clip
    读数只能取 0 或 1，§72 不得由该 clip 单独支撑结论。纯只读、不占 GPU。
- **候选 A 的 S1 ep6 机制门已完成：NOT ALL PASS（M1/M3/M4），按 §7 归档负结果。**
  **已完成**（2026-10-10 停训 + 探针，记录见 `docs/training_runs_full.md` §72）：
  训练在 ep6 由看门狗按预登记中断（SIGINT，预期动作），GPU 5/6/7 已释放。
  四门：**M2 PASS（但证据强度有限）**（h/feat 两臂 `thr50` 均为 0.0000 vs
  z 0.1167 ⇒ 该语义头**依赖它训练时的输入**；但这**不能**证明「语义只存在于
  z」——把 h/feat 喂给一个只被 z 监督过的 head 属于分布外输入，即使其中含有
  同样的对象信息也读不出来。真正的 z 排他性检验在预登记 **C3 臂**
  （`sem_head_input='feat'` 从零训练），**本次未执行**，故「概率状态」这一
  主张在本次测量中**既未被否证、也未被证实**）、
  M1 FAIL（`thr50` 0.1167 / `hit@1` 0.0833）、M3 FAIL（7/10，需 ≥8）、
  M4 FAIL（`own_hit` 0.7379 过线但 `donor_transfer` 0.3818 < 0.45）。
  **M1 的跨网格例外条款（§71.9.3(2)）已判定为「不适用」**，且该判定
  **不依赖口径选择**：门槛先例 §59 route-C 报的是 **train 侧** epoch 均值
  （§60.5/§61.5，38 条 train 记录），本门按 §5 预登记在 **val** 上测量，
  故两种读法并列记录——val 口径 `thr50` 0.1167 / `hit@1` 0.0833；
  A 自身 train 口径（`stat_sem_*` ep6 epoch 均值）`thr50` **0.4923（过线）** /
  `hit@1` **0.3586（未过 0.60）**。要点：该头**确实找得到目标中心**（train
  口径 thr50 过线），但单格 argmax 落不到 GT 格上；`excess <= hit@1`
  给出 train 口径 excess 上界 0.3586 < 0.5840，故两边都不满足例外。
  **不做** ep16 续训、不做权重/KL 扫描、不做 ep24 抢救（§7 预登记）。
  归档范围限于**本次候选 A 的读出/监督设计**，不是「z 无信息」，也不是
  「所有语义监督/残差读出方向」。
  - 机制侧正面读数（供转 A/B 时复用）：z-util 三窗 `shuffle_z` head 为
    近距 **2.6509%** / 中距 **7.4311%** / 远距 **4.2138%**（三窗均越过 2%
    论文线）；posterior source `mu_q` 样本特异 12.45%、`e_pooled` 52.48%、
    h/e 依赖比 1.517（较 MAI 0.8418 / MCI 0.605 更依赖 h）。
  - 早期 AP **仅作上下文、非 S2 宣称**：ep1-6（n=6）均值 34.0459，
    全轮峰值 38.2203 @ ep3，best saved 35.7608 @ ep6；对照基线同跨度
    29.0420，但基线 ep12-16 为 39.2809，四类均高于本 run 的 ep1-6。
  - **归档后审计（2026-10-11，只读，§71.9.17）修正了三处推论口径**，结论方向不变：
    (1) M1 门槛的 train/val 口径混用已按两种读法并列核过（见上）；
    (2) **z 契约错配嫌疑已排除**——训练喂 `mu_q + sigma*eps`、eval 喂 `mu_q`，
    同 checkpoint/同 clip/同评分下切换契约，z 实际移动 **35.26%** 而
    `thr50`/`hit@1` **一点不变（Δ=0.0000）**，故 train/val 的 4.3× 差距不是
    采样契约造成的，**来源仍未定位**；
    (3) M2 的表述已从「未被否证」收紧为「**既未被否证、也未被证实**」。
  - **M4「读出不可用」的机制定位（2026-10-11，只读，§71.9.18）**——把上一轮唯一
    没被质疑过的读数也查了一遍，发现**两处自身口径缺陷 + 一个机械解释**：
    - **bar 比错对象**：预登记的 chance 取 1/C = 0.25，但这份 val 窗口的前景格
    GT 类别计数为 `[5,8,20,6]`（Car 占 51.28%）。**永远投 Car** 的残差就得
    0.5128，已过 0.45 线；per-clip 多数类地板均值 0.6970、最大 1.0000。
    复算 `own_hit` 0.7379 与门控 JSON 逐位一致，**超出 pooled 地板 +0.2251**
    ⇒ 「残差含类别信息」**未被推翻**，但**有效证据量是那 0.225 的余量，
    不是 0.7379**；且 M4 的 FAIL 本就由 `donor_transfer` 0.3818 判定。
    - **`head_swap_to_donor` 0.1167 不能读成「头忽略 z」**：`residual` 全图 RMS
    1.0015 vs `conv_cls` 14.3501（比值 0.0698），前景格 `conv_cls` 的 top1−top2
    间隔均值 2.7782 / 中位 2.1186，而 `residual` absmax 均值只有 1.5961 ⇒
    **仅 25.30% 的前景格上残差在算术上有能力翻转 head argmax**。这是尺度事实。
    - **尺度过增益曲线**（同特征/权重，只乘 residual；按格加权）：关 0.6410 /
      现状 k=1 **0.6923** / k=2,4,8 **均 0.6923** / 强制 1e6 0.5897。
      即：**关掉会掉 5.1 pt**（残差确实参与决策，不是纯装饰），但**放大 2–8 倍
      完全不动** ⇒ 当前**不是靠调增益可救的欠尺度问题**；着力的地方是
      residual 与 `conv_cls` 的**相对尺度/耦合方式**。
    - 强制臂未复现 residual 自身 argmax（0.7379），已逐格定位为**通道投影口径**：
      head 只把每类一个 logit 写进 48 通道中的 12 个（`dst=[0,4,8,...,47]`），
      探针却是「max-over-anchor 再 argmax」，`k→∞` 两者不等价 ⇒ 该强制臂
      **只作内部一致性检查，不作判据**。
    - 产物：`semA_m4floor_ep6.json`；探针 `me_rssm/sanity/probe_semA_m4floor.py`
      （只读，GPU5 一次）；`test_probe_semA_m4floor.py` 8 条。**§72 的 M4 判定
      （FAIL）不变**，变的是它的解释强度与下一步的切入点。
- **下一步（待用户抉择，无训练在跑）**：候选 A 已按预登记归档；机制读数为
  下一步提供两个只有证据支持的分叉（**均未预登记、未获批准，不得自行启动**）：
  (a) 若按「z 有语义但检测不吃」这一读数继续，则转 **A 的分类 residual 读出**
  单变量验证（§71.9.18 已把切入点收窄为「residual×`conv_cls` 的相对尺度/耦合」，
  并给出预登记必须包含的三个对照：**多数类先验地板**、**尺度过增益曲线**、
  **anchor 广播/通道投影口径**）；(b) 若认为 M2 的正面结论值得单独主张，则先补
  **z-exclusive residual** 口径的预登记再做。弃选项：目标內容+尺度的配对设计
  （原 §3A 选项 B，§70.6 已否掉其承重前提）；S2 数值门（ep12-16
  Overall ≥ 40.00 等）随本次归档**不再启用**。**注意**：审计同时发现 M2 的
  弱点（分布外输入），故 (b) 若要做，其预登记必须写明 C3 臂（`sem_head_input=
  'feat'` 从零训练）才算真正的排他性检验；仅凭 M2 不足以支撑该主张。

- **下一步决策更新（2026-10-10；检查完成，实施未开始）**：DC 停止续训。
  先核对真实 fullres raw 重建目标、梯度与历史契约，补新 run 正式预登记，
  再做标准 no2d_igdr 的有限 current/difference 配对验证；若任务收益不成立转 A，
  C 按缺测类别证据单独验证，B/D 后置。详见 §69.11 与
  `docs/rssm_next_step_audit_20261010.md`。95.5% pool16 是候选探针，不是现役目标；
  区域 baseline 是标准 RSSM，不是 MAI。没有新训练、没有已完成性能修复。

> 后续（2026-10-13 整理）：该决策链路已由 §70/§70.6 收束——目标改革承重前提被否，
> 原 current/difference 配对臂按规则放弃（见「建议落实进度检查」）；差分目标自身未再开训。

### 二、候选 C 诊断与结构方向审查（2026-10-12 ~ 10-13；§75–§79、§89）

- **方向审查（2026-10-12，完成，§75.15）**：建议 C 先做缺测/弱测量分组诊断，
  **不是选 b 即开训**。split 泛化差距不能直接证明缺测根因或确定性不足。
  诊断支持后再预登记最小独立臂、明确匹配确定性对照并等待用户批准；
  不支持则转对象级读出/空间泛化诊断。本次未开训、未运行 GPU 探针。

> 后续（2026-10-13 整理）：C 诊断链已执行至 §79；C 最小臂 C1 已立项、执行并归档（§80/§86/§87）。

- **候选 C 立项诊断（第一步·数据侧，训练记录 §76，2026-10-12 只读）**：
  建立 `class × 雷达覆盖` 分组契约（阈值**只用 train**：zero=0 不取分位、low 1–4、
  mid 5–10、high ≥11），并做混杂控制。结论：val 有 **1801/9081 = 19.8%** 对象
  `num_points_in_gt == 0`，类别次序稳定（Ped 40.7% ≫ Cyc 25.9% > Car 15.9% > Truck 7.2%），
  且 zero 组 **98.9%** 对象图像框 ≥25 px ⇒ **相机先决条件在数据侧成立**。
  同时钉出两个必须写进预登记的混杂：①覆盖与距离/尺寸强相关（zero 组 train 中位 54.15 m
  vs high 31.65 m）；②**split 本身移动了覆盖分布**（zero 占比 train 30.6% → val 19.8%，
  同一边界下 val high 组覆盖中位 49 vs train 21）⇒ 不能把 §74.11 的 split 差距读成
  「val 缺测更多」。**数据侧不构成立项**：尚未测到失败富集证据。

- **执行顺序审查（2026-10-12，完成，§76.5）**：先 CPU 核验列语义/冻结运动分组，
  再 GPU 失败富集。原始索引 3/5 在运动链中对应选维后径向速度/SNR；仍须查数据生成端。
  低幅 Doppler 不等于静止/不可分辨，速度离散度不等于测量冲突；无可靠预测则冲突未测。
  本次未运行新探针；运动轴实现与 GPU 失败富集仍待完成，不自动投训。

> 后续（2026-10-13 整理）：运动轴实现与 GPU 失败富集均已按该顺序完成（§77/§78）。

- **运动轴执行（2026-10-12，完成，§77）**：按用户指定顺序**先 CPU**，实现
  `probe_c_motion_axis.py`（+17 条单测，全通过），stride=1 全量扫 train/val。
  关键产出不是「四组切分」，而是**拒绝切错**：选维后 idx4 是 SNR 不是速度；
  dim7 不是俯仰角（UNIDENTIFIED）；速度通道是**未补偿**径向速度（ego 共模 0–43.5 m/s）
  故幅度轴必须 ego-correct；低幅**不得**叫静止/分辨率，冲突记 **NOT MEASURED**；
  零覆盖另分 `frame_level` / `object_level`。**未开 GPU、未训练**；
  GPU 失败富集评分契约在运行前已冻结到独立文档，等批准。

> 后续（2026-10-13 整理）：运动轴探针已实现并 stride=1 全量跑完 train/val；GPU 失败富集已执行（§78）。

- **候选 C 诊断的第二根轴：运动可观测性（训练记录 §77，2026-10-12 CPU 只读，完成）**：
  探针 `me_rssm/sanity/probe_c_motion_axis.py` + 17 条 CPU 单测；stride=1 扫过 train 5706 / val 2040 帧。
  (i) **列语义**：选维后 idx3 = 原始 idx3 = 径向速度、选维后 idx4 = 原始 idx5 = SNR；
  dim4 == 距离（max|err| 3.4e-05）、dim6 == **−**atan2(y,x)（max|err| 5.1e-06，实测精确）、
  dim7 **不是**俯仰角（max|err| 30.0°，斜率 −1.074）⇒ **UNIDENTIFIED**；
  `dim2==0` 与 `dim7==0` 是同一集合（5.0–5.5%）⇒ 缺俯仰标记；原始 exporter 不在仓库
  ⇒ 单位只写「与 m/s 一致，未证明」。(ii) **实测出最大的口径问题**：速度通道是**未补偿的径向速度**，
  逐帧 ego 共模项 `v = a·cosθ + b·sinθ + c` 幅度 0–43.5 m/s（train 中位 8.29、20.4% 帧 <1 m/s；
  val 中位 7.22、9.3% <1 m/s），干净帧 R²=0.996、残差 0.048 m/s ⇒ 幅度轴**必须**用
  `v_corr`；(iii) 阈值只用 train 冻结：`v_amp_low ≤2.079`、`mid ≤9.421` m/s，zero ⇒ `no_return`；
  (iv) 三个新混杂：**帧级掉线 ≠ 对象级缺测**（val 1790 对象级 vs 11 帧级）、
  **幅度×类别强耦合**（`v_amp_high` 里 Ped 恒为 0）、幅度轴的遮挡构成差异（overlap 最高格 occl 0.73）。
  **本节不产生失败富集证据 ⇒ 不构成立项、不自动转训练。**

- **候选 C 立项诊断（第一步·失败富集侧；训练记录 §78，2026-10-12 GPU 只读，完成）**：
  把检测结果挂到 §76/§77 的分组上。**运行前已冻结**
  `docs/rssm_c_failure_enrichment_contract_20261012.md`：
  TP/FN 匹配用仓库同源 `clean_data`+`compute_statistics_jit`（metric=2，3D IoU），
  类阈值取被解释指标自己的口径（Ped/Cyc 0.25、Car/Truck 0.5），score 操作点 0.25
  （0.10/0.50 仅敏感性），**未匹配 FP 进独立桶、不塞进任何 GT 缺测组**，
  自然缺测与受控雷达屏蔽分开报，§51.5 的约 2.2 点只作**口径差**（禁止当校正常数）；
  判定门槛 Δrecall ≥3.0 点 + ≥2 个距离箱同向 + scene-cluster bootstrap 95% CI 不跨 0。
  **实测（自然缺测，谷）：Δrecall = +34.78 点**（zero 1760 条 16.70% vs covered 7157 条
  51.49%），**11/11 场景为正**，≤50 m +43.10、50–70 m +11.37 达标、>70 m 仅 +2.62，
  bootstrap 95% CI **[21.57, 46.55]** 不跨 0，四类**全部为正**
  （Ped +48.19 / Cyc +46.83 / Car +30.57 / Truck +22.06）；
  score 0.10/0.50 敏感性同向（+34.71 / +33.37）。⇒ **判定 ENRICHED = TRUE，C 立项前提成立**。
  同 harness 复核 3D moderate **40.3853** 与训练日志 ep14 逐位一致（§51.5 的 ~2.2 点差本次未出现，
  仅作观察）。**必写边界**：效应集中在 ≤50 m；pooled 含距离/类别组成效应；
  幅度轴与覆盖轴高度嵌套（非独立证据）；这是相关性、不是因果，**受控屏蔽未测**。
  **未训练、未改模型/config；下一步的 C 最小独立臂预登记等用户批准，不自动开训。**

> 后续（2026-10-13 整理）：受控屏蔽对照 §79 已完成（causal_supported=TRUE）；C 最小臂 C1 已执行并归档（§86/§87 FAIL）。

- **失败富集执行（2026-10-12，完成，§78）**：CPU 运动轴（§77）完成后才开 GPU 只读半边——
  用 `epoch_14.pth` 导出一次预测（GPU5，非训练），再用 CPU 探针把 TP/FN 挂到冻结分组上。
  **自然缺测下富集成立**（Δrecall +34.78 点，11/11 场景为正，bootstrap CI 不跨 0），
  ≥2 个距离箱达标；但效应集中在 ≤50 m、pooled 含组成效应、幅度轴不独立、因果未证。
  **未训练、未改模型/config**；C 的最小独立臂预登记等批准。

> 后续（2026-10-13 整理）：受控屏蔽 §79 与 C 最小臂 C1 已先后完成（§79/§80/§86/§87）。

- **候选 C 因果补证：受控雷达屏蔽对照（训练记录 §79，2026-10-12 GPU 只读 + 单次输入干预，完成）**：
  规则先冻结在 `docs/rssm_c_failure_enrichment_contract_20261012.md` §8（无 margin、无逐帧挑选、
  不改 score 点、禁止改掩码范围再试）。**透明性**：identity 全 val 2040 帧与冻结基线 dump
  **逐帧逐位相同**（`identical: true`、max_abs_diff 0.0、583,163 框），独立重跑 `test_vod.py`
  同样逐位一致、进程内 AP 40.3853 与 §78 冻结 json 相等。**干预审计**：删 389,750/5,428,297 点
  （7.18%），触及 2031/2040 帧，被屏蔽 GT 四类合计 7157（与冻结主总体一致），
  `zero` 组框内被删点 **0/1030**、其中心落入屏蔽框 0 次。**主判定**：同一批 7157 个 covered GT
  的召回 0.5149 → 0.3518，**Δ_mask = −16.31 点**（TP→FN 1269 / FN→TP 102），
  scene 聚类 bootstrap 95% CI **[−19.75, −11.62]** 不跨 0，四类全负
  （Cyc −25.33 / Ped −16.39 / Car −13.58 / Truck −12.89），≤50 m −17.80 与 50–70 m −12.90 达标
  ⇒ **causal_supported = TRUE（四条判据全过）**。**次级（不参与判定）**：Δ_vs_zero = +18.48
  （屏蔽并未把 covered 压到自然缺测水平，且两侧构成不同）；屏蔽臂自身自然富集 ENRICHED = FALSE
  （Δ+20.01，仅 ≤50 m 达标）；该臂离线 harness Overall_3D_moderate 20.3606（口径可见性，禁止加减）。
  **未训练、未改模型/config**；C 的最小独立臂预登记与投训**等用户批准**，本次到此为止。

> 后续（2026-10-13 整理）：C 最小臂 C1 预登记/实现/训练/归档均已完成（§80/§86/§87）。

- **C 立项审查（2026-10-12，完成，§79.8）**：§78 自然富集与 §79 屏蔽因果筛选通过，
  下一步写 C 最小臂预登记，不再追加无关诊断；相机断路/概率必要性仍为待证假设。
  须先写真实更新入口、无 GT 推理门控、匹配确定性控制矩阵、早期机制与成熟任务门。
  正式方法预登记仍待编写/确认；本次未改网络、未跑探针、未授权开训，A/A2 不续训。

> 后续（2026-10-13 整理）：预登记已写入 `docs/rssm_c_validity_update_prereg_20261012.md`；C1 已执行并归档（§86/§87）；A2-R 经用户批准续训至 ep16（§88）。

- **下一步决策更新（2026-10-12）**：A2 两臂（A2-S 监督侧排序、A2-R 通道覆盖）均已在
  ep6 机制门归档为 **NOT ALL PASS**，两臂都未进 ep16。M3 FAIL + S0-5 flip **0.2930**
  （A 0.2530、A2-S 0.3555）⇒ §7 的「**通道覆盖不是瓶颈**」分支成立。**待用户裁决**：
  (a) 立项「分类读出是否应走独立分支」的单变量验证（须先补预登记：唯一变量/门槛/
  采样契约/早期门与成熟门分离）；(b) 转候选 C（缺测分组证据），论文主线转向
  「为何确定性状态在缺测下不足」；(c) 其他。**本次未自动立项、未投训。**
  另：A2 的 z 契约对账与 split/BN 归因已补齐（§74.11 / §75.13），不改变任何门读数。

> 后续（2026-10-13 整理）：分支 (b) 已执行（§75–§80、§86–§87，C1 FAIL 归档）；分支 (a) 未立项，见正文「方法探索」未完成列表。

- **结构级候选审查（2026-10-13，训练记录 §89）**：按用户要求给出六种大改造与
  条件蒸馏方向；完整 hypothesis/结构/消融/风险/prior art 见
  `docs/rssm_architecture_options_20261013.md`。优先真正的跨位置多尺度 fusion，
  再选对象 query 或全类别 3D RoI 取证，最后接对象中心 RSSM。
  明确 F1 仍是 ConcatConv+可靠性门，不算融合范式更新；不重复冻结 Ped-only 负结果。
  另纠正 moderate 为累计 0–70 m，47.29 的 split/recipe 未完成严格对齐。
  **仅研究建议，未改模型/队列、未授权训练**。

### 三、A2 系列（2026-10-11 ~ 10-12；§73–§75）

- **A2 四项契约已补齐、代码已实现、两臂 S0 全过（2026-10-11，§73.6；A2-S ep6 训练中）**：
  四项审查点已按预登记写死并在实测上定值 —— (1) 排序项 `q=0.999`/`margin=1.0`/
  `λ_rank=0.1` + 逐占用通道归约 + 空通道处理，且 `λ` 与 `margin` 的取值有实测依据
  （train 侧 `margin=0` 只有 1/37 通道有梯度，`margin=1.0` 为 7/37）与梯度预算记录；
  (2) A2-R 的 48 通道展开公式 + 同参数量，`num_anchors` 由 `R4Det` 从检测头读取而非
  在 config 重抄；(3) 采样/统计契约冻结为 20 clip 且逐位核对选样，`top-k`/并列/均值
  中位计数逐门写死，Ped 仅覆盖 5/20 已标注为弱证据；(4) 早期门与 S2 成熟门分离、
  等号统一为 GO `≥` / 停止 `<`。**口径更正**：实测 `get_bboxes_single` 的 reshape 是
  `(cell, anchor, class)`，推理时**不存在跨 anchor 的 max**；故 §71.9.18 的
  `frac_cells_residual_can_flip=0.2530` 是探针代理口径、与推理语义不等价
  （§71.9.18 判定不变）。代码 + 18 条单测（T14–T19 新增）通过；
  两臂 450-iter S0 四项全 PASS（身份 `0.0/0.0`、压力 0.896/0.900、readout live、
  语义项不动 readout、无 NaN、`iter_450.pth` 落盘）。**A2-S 24e 训练进行中**
  （seed0/deterministic/GPU5/6/7，挂 `watch_semA2_ep6.sh`）；**A2-R 按 §6 串行，
  尚未开跑**。S0 只证接线，**不证明机制成立**；A 的 S1 仍 NOT ALL PASS、ep16 未授权。
- **A2 看门狗证据缺失已修复（2026-10-11，§73.6.5；训练中修复，不改判据）**：
  首版 `watch_semA2_ep6.sh` 漏跑 `semA_ep6_verdict.py` 必需的四个家族标准产物
  （`z_util_std_ep6_w3/w100/w1800.json`、`post_source_std_ep6_stride700.json`），
  也不调用 verdict/record —— 按旧版跑完会判 **INCOMPLETE BUNDLE**。三层修复：
  (1) 看门狗补齐四个产物 + verdict/record（窗口/offset/stride 与 A 完全一致）；
  (2) 新增幂等补跑器 `finish_semA2_ep6.sh`（仅在产物缺失时补跑，已在
  `10:48:35 UTC` 挂到 A2-S 补跑，A2-R 开跑后同样要挂）；
  (3) `test_watch_semA_ep6_cli.py` 10 → **19 条**，新增六条把 A2 看门狗/补跑器
  纳入静态契约。负向验证：用 `8ae570d` 的旧脚本跑同一测试，新测试 **3 条失败**
  ⇒ 测试确实拦住该缺陷。**未改判据数值、未改模型/超参、未重启训练**；A 的归档
  判定不变。
- **A2 草案技术审查完成（2026-10-11，§73.5；整稿/训练未批准）**：同意 S/R
  分离和保留 S2 筛选数值；投训前须固定排序项 q/margin/系数/归约、48 通道
  映射及参数量、采样/聚合/有效性契约，限定类别非劣门仅用于 ep12–16 并消除
  ≥/≤ 等号冲突。A 仍 S1 NOT ALL PASS；本次未实现、未重跑测试、未启动训练。

- **建议落实进度检查（2026-10-11，完成）**：真实目标审计/复测及按规则放弃原差分臂、
  候选 A 实现/S0/冒烟/ep6 S1 与后续只读归因均已核验，见训练记录 §73。
  S1 总 NOT ALL PASS，不进 ep16；C/B/D 未进入正式验证。补充公平 ep1–6 配对：
  A Overall **34.0459** vs baseline **29.0420**（+5.0039），仅为早期上下文。
  “z 修复/随机状态必要/四类稳定提升”仍未完成；本次不启动任何训练。

- **语义头 train/val 4.3× 差距归属闭环（2026-10-11，完成；只读，见 §71.9.19）**：
  `docs/training_runs_full.md` §72.10 遗留的「来源仍未定位」已由新探针
  `me_rssm/sanity/probe_semA_bnmode.py` 拆解。**主因是数据 split**：同 pipeline、
  同 eval 模式，只换 info 文件 ⇒ train **0.4739/0.4167**、val **0.1280/0.0417**
  （n=20；train 侧已接近 train logger 自己那组 0.4923/0.3586）。**BN 归一化模式
  是次要因素**（val 侧只切 z 路径 4 个 BN：`thr50` +0.1173、`hit@1` +0.1375），
  z 采样契约此前已排除。校准：eval 臂在 val n=10 复现冻结门控 0.1167/0.0833；
  bs=1 与 bs=2 读数一致（批量中立）；范围对照（同数量 out-of-scope BN）移动≈0；
  GT-shuffle 地板近零 ⇒ 读数确为对象对齐而非位置先验。
  未做：全 split 统计、多 seed、任何训练。**不改变** S1 归档判定，**不**授权续训。
  下一步仍需用户重新预登记：轴已收窄为「留出场景泛化 + anchor/readout 耦合」。

- **失败机制分解完成（2026-10-11，完成；只读，见 §71.9.20）**：M1 的两个读数都是
  **阈值读数**，分不开「排序错」与「置信度低」。新探针
  `me_rssm/sanity/probe_semA_rank.py` 补标度无关读数 + GT-shuffle 对照：
  val `auc` **0.9235** vs 打乱目标地板 **0.4684**（17/20 clip ≥0.8）⇒
  **对象排序确实进了 z，且在留出场景泛化**；但 val **16/20** clip 的
  `max_gt_prob < 0.5`（中位 0.2072，即固定 0.5 阈值**结构上不可能过**），
  argmax 中位偏 **12.2 格**（train 1.0 格）、`recall@top-k` 0.3462→0.1024。
  ⇒ 失败 = **排序泛化、标度与定位不泛化**，两个机制同时成立。判定不变。

- **A2 重新预登记已写好（2026-10-11，草案，见
  `docs/rssm_candidate_A2_prereg_20261011.md`）**：按用户指令把上述两个机制拆成
  两条**串行**单变量对照 —— **A2-S**（监督侧，唯一变量 `sem_target_mode`：
  逐格高斯 vs 对象级池化）先做；**A2-R**（读出侧，唯一变量 `cls_readout_mode`：
  4→4 广播 12/48 通道 vs 按 `anchor_class_mapping` 写满 6 个 anchor 槽）后做。
  明令禁止：放大增益（§71.9.18 已否）、扫 `sem_supervision_weight`/KL、
  续 ep16、叠层。S2 数值与 A 的 S2 **逐字相同**；新增 `auc`/`max_gt_prob`
  只作 A2 自己的 M1'/M1-loc 诊断门，**不得回溯重判 A**。
  **§5 数值门待用户批准；未实现代码、未投训练。**
  - **自我校正（§71.9.21，只读）**：预登记初稿把失败写成「高斯把中心摊开、
    `hit@1` 只认一格」——实测**方向相反**：GT 标记区每通道有 **4–59 格**
    （`min_radius=2` 起步、随框尺寸增长），`hit@1` 比单格更宽容。真实机制是
    **背景峰压过 GT 峰**（val idx403 class2：GT 两格 0.624/0.651 均 >0.5，
    但 `bgmax=0.720` ⇒ `topk_recall=0`）。故 A2-S 的监督侧已从「收窄成一格/ROI」
    改为**排序型**（要求该通道 GT 峰压过自己的背景峰）。另：漂移双峰
    （val ≤2 格 7/20、>20 格 9/20；train >20 格 0/20），配对须逐 clip。
  - **M1-loc 门槛再校正（§71.9.22，只读）**：初稿用「`bgmax > gtmax` 的通道数」
    作门，实测**无区分力**（序统计量必然结果：val 40/42 通道、train 也 21/37）——
    背景有 53,568−n_pos 个候选而 GT 标记区只有 4–59 格。改用 **`recall@top-k`**：
    val 中位 **0.0000**（11/20 clip 为 0）、train 中位 0.3333（4/20 为 0）。
    故 M1-loc = `max_gt_prob ≥ 0.5` 的 clip ≥12/20 **且** `recall@top-k` 中位 ≥0.25。

以下事项已经收尾，保留结论和结果出处；不再在正文中只标 `[x]`。

- 论文级 z 修复/全类别改善方向研究（2026-10-08，**研究已完成，实施未开始**）。
  - 详见 `docs/rssm_paper_directions_20261008.md` 与训练记录 §68.9g。
  - 候选：对象语义 latent 直接分类读出、对象 RSSM、分模态可观测性校准、
    对象条件未来预测。每项含假设、原论文基础、消融、风险和证伪条件。
  - 优先独立验证语义读出与缺测校准，不宣称 z/四类 AP 已修复，不启动训练。

1. 已存在的 `no2d_igdr` baseline 的两种口径（2026-09-23 完成）。
   - 已跑完 temporal/GRU 控制组，ep20 val 后按预设判据截断；结果见 `docs/training_runs_full.md` 47.5.2。

2. `no2d_igdr` N4 RSSM 三 seed 补齐（2026-09-25 完成）。
   - seed0 val ep1-23、seed1 val ep1-21、seed2 val ep1-24 均已跑完；逐 epoch 曲线与三 seed 汇总见 `docs/training_runs_full.md` 48.2。
   - 固定窗口均值：ep12-16 Overall 3D moderate `40.4400 ± 1.3475`，ep18-20 `39.5780 ± 1.0651`；全轮峰值均值 `41.8296 ± 1.3843`（三 seed 峰值分别在 ep14/ep15/ep14）。
   - 结论修正：seed 间 std（1.35）与 47.2 节单 seed 判定 no2d_igdr 劣于 FG-FULL N=4 的效应量（0.74）同量级，该单 seed 结论不可靠；后续补配对比较见「训练补充」第 1 项。
   - 附注：seed2 原计划在 ep21 截断，因人工截断未执行而自然跑满 24e，是三个 seed 中唯一训完 24 轮的；其末尾权重清理单列为「训练补充」第 2 项。
- **ep6 判据口径对齐修复完成（2026-10-11，§73.6.6；训练中修复，不改归档判定）**：
  逐行核对探针/判定器/渲染器后，发现**三处代码与预登记不一致**，全部在 A2-S 的
  ep6 产出**之前**修复，故不构成事后调门：
  (1) **M3 的线是绝对条数**（`min_wins=8`）：A 用 10 clip 是 80%，A2 冻结契约
  改成 20 clip 后同一条门**悄悄变成 8/20 = 40%**。改为**比例 8/10**、
  条数按窗口换算（A2 ⇒ **16/20**），冻结样本量改为**必填参数**，窗口不足读
  NOT MEASURED（不得当更弱的通过）。
  (2) **A2 新增的 M1'/M1-loc 无任何工具评估**：两读数在 `semA_rank_*.json`，
  而判定器只读 M1–M4 ⇒ 一个两门全挂的 A2 臂仍会打印 "S1 ALL PASS"。已新增
  `arm_of_bundle()`/`a2_readings()` 与 **A2 AGGREGATE** 行（只有 M1–M4 **与**
  增补门全过才允许请求 S2），渲染器同步把两门写入 §72 表格、标题跟随全门集合。
  **按 config 路径识别臂**，不按产物是否存在——A 的归档包也含一份事后跑的
  `semA_rank_val_ep6.json`，按文件判会把 A 的归档判定重新打开。
  M1-loc 仅对 A2-S 生效。
  (3) **M4 的 `own_hit` 用错线**：代码查 `1/C + 0.20 = 0.45`，预登记写的是
  **pooled prior floor + 0.20**（A 的窗口地板 0.5128 ⇒ 真线 0.7128）。§71.9.18
  早已诊断但**只写进分析未回改代码**；现把实现对齐预登记，无地板读数时返回
  **None（NOT MEASURED）**，不回退到宽松线。
  **A 的归档逐位不变**：M3 重算仍 7/10 FAIL；M4 的 FAIL 仍由 `donor_transfer`
  0.3818 < 0.45 决定（`own_hit` 由「按错线过」改为「按对线过」）；S1 仍
  **NOT ALL PASS**、**不进 ep16**。新增 17 条回归测试，11 个相关文件合跑
  **218 passed**。**未改模型/超参、未重启训练**；A2-S 仍在 GPU5/6/7 训练中
  （11:43 UTC 检查：ep2 已过、显存约 19.7–20.4 GB/卡、无 OOM/Traceback）。
- **ep6 判定链路的口径与渲染修复完成（2026-10-11，§73.6.6–§73.6.11；训练中修复）**：
  在 A2-S 训练期间完成一轮**只读审计 + 修复**，覆盖 6 个问题：
  (1) **M3 比例化**——绝对条数在 20-clip 窗口会从 80% 悄悄松到 40%，改为比例
  `8/10` + 必填分母（A2 ⇒ 16/20），窗口不足读 NOT MEASURED；
  (2) **A2 增补门（M1'/M1-loc）接进判定器**——此前无人评估，M1–M4 全过即打印
  "ALL PASS"；新增 `A2 AGGREGATE` 行，只有两套门全过才允许请求 S2；
  (3) **M4 用 pooled 地板**——代码查 `1/C+0.2=0.45`，预登记是
  `pooled floor+0.2`（A ⇒ 0.7128）；并写入 `per_clip` 替代口径供核对但**不进门**；
  (4) **渲染器 A 代硬编码**（4 处）——`[watch]` 正则读不到 `[watch-A2S]`、
  日志名/看门狗名/预登记文档写死成 A 代；全部改为臂感知；
  (5) **标题与归档措辞臂感知化**——A2 草稿不再自称"候选 A"，失败原因会列出
  M1-loc，归档范围按 §7 分叉表给出；
  (6) **A2-R 冗余探针**——通用块已跑同一 val 排序探针，A2-R 块是逐字节重复
  且 `_a2r.json` 无消费者；**刻意不在训练中改动在跑脚本**，仅记录，待 A2-R 前清理。
  **关键只读核验**：在跑看门狗 bash 的脚本 fd 停在字节 1951，而新旧版首个差异
  在 **5700**、前 5699 字节逐字节相同 ⇒ **实时运行会执行修复后的尾部**，
  §73.6.5 的第一层修复对本次运行**有效**（合成文件独立复现）。
  **A 的归档判定逐位不变**：M3 重算 7/10 FAIL、M4 仍由 `donor_transfer` 0.3818
  判 FAIL、A 包不被误判为 A2、重渲染的 §72 草稿除预期措辞外逐字节相同。
  新增 24 条回归测试；11 个相关文件合跑 **225 passed**。
  **未改模型/超参/训练流程，未重启训练**；A2-S 正常训练中（12:09 UTC：ep3 val
  已完成、3 个 rank 全部存活）。**A2-R 开跑后仍需挂 `ARM=A2R
  finish_semA2_ep6.sh`**。
- **ep6 判定链路第二轮审计完成（2026-10-11，§73.6.13；训练中修复）**：审出并修复
  4 处，全部只读代码 + 单测，**未触碰在跑的 A2-S 训练**。
  (1) **结论方向级缺陷**——§71.9.3(2) 的跨网格例外**越权适用**：该例外是为 A 的
  M1–M4 写的，原判定式未把 A2 增补门算入，故「M1′/M1-loc 实测 FAIL + M1 恰落例外
  形状」会被软化成「证据不足、需补同口径对照」，即**用仪表口径掩盖已测出的机制
  否定**。新增 `grid_limited_applies()` 作为唯一适用范围判定（M1 未过 + 其余
  M1–M4 全过 + 例外形状 + **本臂增补门全过**），判定器与渲染器**共用**；渲染器
  原先自写的旧二子句式已删除。判定器那句 `PRE-REGISTERED RULE APPLIES` 也改为
  「读数具备形状，是否适用见聚合判定」（原先在未知其余门时就宣布适用）。
  (2) **H-A2 的 train/val 对照在草稿里缺失**——M1′ 只在 val 判，而该臂的命题
  就是「峰预算能否离开训练场景」。看门狗已跑 train split 但无人读；新增
  `a2_split_contrast()` 渲染双 split 的 `auc`/`shuffle`/`max_gt_prob`/`recall@top-k`
  中位与均值/`max_gt_prob≥0.5` clip 数 + `train−val` 差（A 的同口径差并列作参照，
  仅机制定位、不是门槛）。
  (3) **§72.1「唯一变量」写的是 A 代双旋钮句**——会同时描述错 A2-S 与 A2-R，
  且掩盖对照物是 A 底座而非 `no2d_igdr`。新增 `arm_single_variable()` /
  `arm_comparator()` 按臂输出；`变量取值` 行仅对 A2 输出，保证 A 草稿逐字节不变。
  (4) **A2 专属产物刻意「只报告不门槛化」**——新增 `check_a2_evidence()` 列出
  两份 rank 产物的存在性与 schema，但**刻意不并入 `evidence_ok`**：并入会让
  「train/val 对照缺失」把**已实测的 FAIL** 降级成 `NOT EVALUABLE`，方向是错的
  （用缺仪表掩盖负结果）；能否判定增补门由 `a2_readings()` 的 blockers 决定。
  **验证**：新增 19 条单测，11 个相关文件合跑 **243 passed**；A 的归档判定与
  §72 草稿重生成后**逐字节不变**；合成 A2 捆绑（A 产物 + `config_path` 改
  `..._semA2S_24e.py`）实测走通 A2 路径（臂识别、M1p PASS/M1loc FAIL、双 split
  对照、单变量措辞、臂感知标题）。

- **ep6 渲染器第四轮审计完成（2026-10-11，§73.6.17；训练中修复；A2-S ep6 未产出）**：
  本轮改用**「生成器输出 vs 文档 §72 逐行 diff」**的角度，查出三处**反向漂移**
  （文档已更正、生成器仍旧）加一处**放行级**缺陷，全部已修并回归。
  (1) **§72.10 归因只存在于文档**——§71.9.19 的「差距来自数据 split」是手写插入，
  生成器仍打印「来源仍未定位」；再渲染会**删掉**该更正。新增 `split_attribution()`
  从**本包自己的**产物推导该表，支持 n=20（A 的临时探针）与 n=10（A2 看门狗固定
  产出）两条路径并按实际 n 标注；两包皆无时输出 `来源归属：NOT MEASURED`
  （仍可断言契约错配不是原因，但不得断言差距来自泛化）。数字不硬编码，有结构测试
  禁止已发表读数出现在源码里。
  (2) **A2 聚合判定越权（放行级）**——标题已要求「M1–M4 与 A2 增补门」全过，但
  §72.0/§72.9 的 `elif all_pass` 仍只看 M1–M4；实测构造（M1–M4 全绿、M1′/M1-loc
  全红）会渲染出「标题=未全门通过」+「§72.0=S1 聚合判定 ALL PASS」+
  「§72.9=请求批准并续训 ep16」即**同一节自相矛盾且授权一个已被否证的臂进 ep16**。
  两处分支改为 `all_pass and added_all_pass and not grid_limited`，NOT ALL PASS
  原因列表补上增补门名；新增 2 条测试（一致性 1 条 + 防把真通过卡死 1 条）。
  (3) **§72.9 S2 止损线范围更正也只在文档里**——`dbf6bdd` 手写的「该非劣线属
  S2、ep6 不适用」未被生成器输出，再渲染会恢复成 ep6 止损线的误读。现由生成器
  输出，用固定更正日期常量，避免随 run 日期漂移。
  (4) **§73.6.17 初稿自身的一处过度声称（已更正，见 commit `8c955cb`）**：初稿把
  n=10 的 bnmode 对写成「A2 看门狗固定产出」——**不成立**，`watch_semA2_ep6.sh`
  只跑 val 侧（无 `--split-ann-file`），train-split 臂从不执行，故 A2 包**默认就
  渲染 NOT MEASURED**（这是诚实结果，不是缺陷）。**两组产物都只对 A 存在**；要在
  A2 上复现该归因必须显式补跑 train-split 臂，不能回退到 A 的数字。同时补 1 条
  测试钉住 A2 看门狗的真实产物形状（若哪天开始渲染表格即失败）。
  **验证**：把 §72 整节重新渲染后与文档逐行对比 ⇒ **IDEMPOTENT**（文档正文已与
  生成器对齐）；11 个文件合跑 **260 passed**（250 + 10）。A 的门读数与判定逐位不变。

- **ep6 渲染器第五轮审计完成（2026-10-11，§73.6.18；训练中修复）**：扫生成器内部
  字面量，发现 §72.7 的 A2 对照句把 **A 的参照值硬编码**，与 §72.11「未手抄任何
  读数」自相矛盾（数值当前正确，但会陈旧、且在 A 归档不可读时越权引用未测参照）。
  新增 `A_REFERENCE_RUN` / `a_rank_gap()`，从 A 自己的归档推导同一组聚合量，
  不可用时显式输出「A 的同口径参照不可用」。推导值与旧硬编码**逐位一致**，
  不改任何已发表读数。新增 2 条测试（禁字面量 + 断言不可用分支）；
  `test_semA_ep6_record` 107 passed，§72 仍 IDEMPOTENT。

- **ep6 渲染器第六轮审计完成（2026-10-11，§73.6.19；训练中修复）**：把 §73.6.17
  缺陷二的判据从「草稿」延伸到**判定器控制台**——人工裁决实际先看到的输出。
  构造 M1–M4 全绿 + M1′ FAIL 的 A2-S 捆，控制台会连打 `S1 AGGREGATE: ALL PASS`
  与 `A2 AGGREGATE: NOT ALL PASS … does NOT enter ep16`，**同一臂两行相反**且第一行
  是放行。修为：A2 臂若增补门未全过，`S1 AGGREGATE` 直接输出 `NOT ALL PASS`；
  A 代分支逐字节不变。新增 2 条 subprocess 测试（真跑交付脚本）；11 个文件合跑
  **264 passed**，A 的判定与 §72 草稿仍不变。

- **ep6 渲染器第七轮审计完成（2026-10-11，§73.6.20；训练中修复）**：A2 预登记 §5
  把「类别覆盖」写成**必须输出的报告字段**（并实测 val 分布 1 类×4/2 类×11/3 类×4/
  4 类×1），但生成器从未输出过。后果：归档里读不到「某类只覆盖少数 clip」这一
  会削弱类别专属结论的事实；A 的 M4 窗口（n=10）**一个 Car 都没有**，pooled floor
  0.5128 由 Cyc 主导（counts [5,8,20,6]），而报告只给一个总体 `own_hit`。
  新增 `class_coverage()` 从本包 rank 产物推导 val/train 覆盖并在 §72.6 输出；
  A 代不输出（其 rank 产物不属冻结契约）。推导值与预登记手记**逐位一致**，
  不产生新读数。新增 2 条测试；`test_semA_ep6_record` 109 passed，11 文件合跑
  **266 passed**，A 的 §72 仍 IDEMPOTENT。

- **ep6 渲染器第八轮审计完成（2026-10-11，§73.6.21；训练中修复）**：发现
  `semA_m4floor_ep6.json` **没有任何消费者**（判定器只声明常量、渲染器从未读），
  而它承载两项被判据依赖的读数：M4 的 `own_hit` 线基准 `pooled_prior_floor`
  （A=0.5128）与 A2-R 的 S0-5 `frac_cells_residual_can_flip`（§5 明写要记录）。
  测了却没有报告携带 ⇒ 记录上与「没测」不可区分。新增 `m4floor_readings()` 与
  §72.6 地板/读出存活表（pooled floor、margin、flip 比例、前景间隔、尺度曲线），
  **仅 A2 臂渲染**。新增 2 条测试；`test_semA_ep6_record` 111 passed，11 文件合跑
  **268 passed**，A 的 §72 逐字节不变。

- **A2 看门狗 z-util 重复块（2026-10-11 记录，§73.6.22；**待 A2-S 结束后清理**）**：
  `watch_semA2_ep6.sh` 把 `probe_z_utilization_standard.py` 调 5 次但只有 3 个不同
  输出——w3 与 w100 各被跑两遍（参数完全相同、仅 GPU 设备号不同），成因是修
  「证据不全」时整段追加了 A 家族的三窗，与早期的 A2 专属块叠加。探针种子固定，
  第二次只是**覆盖同值**，故非正确性问题，仅浪费每个重复窗约 1–2 min GPU。
  **A2-S 看门狗仍在运行时不得改脚本**（bash 按字节偏移读取在执行中的脚本，
  §73.6.5 已踩过），故本轮只记录。清理时机：A2-S 结束、**A2-R 开跑之前**，
  与 §73.6.10 的 `_a2r.json` 冗余块一并删除。

- A2-R ep1–6 完成、S1 门核验与负结果归档（训练记录 §75）。Overall 实际 ep1–6
  等权均值 33.9502（n=6），全轮已有 val 峰值 38.4943 @ ep5；best saved 36.3491 @ ep6。
  M1′/M2 PASS，**M1/M3/M4 FAIL**，总 NOT ALL PASS；**不进 ep16**。
  关键机制读数：S0-5 `frac_cells_residual_can_flip` **0.2930**（A 0.2530 / A2-S 0.3555）
  ⇒ §7 的「通道覆盖不是瓶颈」分支成立，分叉指向「分类读出是否应走独立分支」。

- A2-R 只读补测（2026-10-12，未改权重、未启动训练）：z 契约对账（10-clip 与
  本臂 20-clip 两个契约，部署/训练读数**逐位相同**，且 20-clip 复现 M1 实读）、
  train split BN 对照（差距主要来自**数据 split**）；A2-S 的 `semA_bnmode_ep6.json`
  与 `semA_zcontract_ep6.json` 一并补齐。见 §74.11 / §75.13。

- [[A2 生成器最后一个手写常数]]（commit `919e6b8`）：§10 结论句原把 A 的比率当常数
  渲染（4.3×，且是「末值 train ÷ 20-clip val」两个口径混写），会原样复制到 A2-R
  （其自身是 0.4923/0.0591）。现两个操作数各带口径从本包读出、不再打印乘数；
  新增回归测试。修好后 §75.14 的「未手抄任何读数」才成立。

- A2-S ep1–6 完成、S1 门核验与负结果归档（训练记录 §74）。Overall 实际 ep1–6
  等权均值 33.6768（n=6），全轮已有 val 峰值 37.3276 @ ep5；best saved 34.9702 @ ep6。
  M1′/M3 PASS，M1/M4/M1-loc FAIL，总 NOT ALL PASS；不进 ep16。

- A2 看门狗重复 z-util 清理、BN OOM 防护（既有 commit `c25ca30`）。
  旧 §73.6.22 的「待结束后清理」已完成；这不代表缺失的 BN 实测已补跑。

- A2-S 扩展 BN/采样-deploy z 契约对账：**2026-10-12 已补**（GPU5/6/7 空闲期，
  只读探针）：`semA_bnmode_ep6.json`、`semA_bnmode_ep6_trainsplit.json`、
  `semA_zcontract_ep6.json` 均已落盘，读数见 §74.11。原缺口（§74.3 的「BN probe 未写出 /
  z 契约未测」）作废，**不改变** M1/M4/M1-loc 的 FAIL。
  看门狗已修（BN `--batch-size 2`，commit `c25ca30`）——该修复对本 run 的补跑即已验证生效。

- A2-R 正式独立臂：代码/S0/450 iter smoke 完成，**2026-10-11 15:53:23 UTC 已开训**
  （GPU5/6/7、seed0、deterministic、24e、从零；run dir
  `fgfull_N4_no2d_igdr_2x4_24e_semA2R_seed0`），看门狗 `ARM=A2R` 15:54:17 UTC 起等 ep6。
  运行的是已修复版看门狗，故不挂 finisher。详见训练记录 §74.10。

- 生成器两处「有产出、无消费者 / 静默吞行」缺陷修复并归档为 §73.6.23/§73.6.24：
  补充排序读数（`mean_gt_prob`/`mean_bg_prob`/argmax 距离）现已被聚合渲染；
  split「来源归属」兜底行不再被 z 契约分支吞掉。§73.6.22 的重复 z-util 清理已由
  `c25ca30` 执行，§74.9 记录修复后重渲染。

- 「产物字段 → 消费者」系统扫描（训练记录 §73.6.26）：结论一 = 不存在
  「预登记要求却没人渲染」的字段（剩余未消费项属诊断，不是违约）。
  另记三处 landmine：M4 门槛基数 `chance_1_over_c` 未渲染（C=4 下数值无害）、
  三组**聚合口径不同**的同名读数（0.740 vs 0.770 等，不是矛盾）、
  `e_t_pooled_normalized` 与 `e_t_pooled_raw` **构造上逐位相同**。

- **高优先级**：`residual_class_map` 对 A2-R 的 48 通道残差**静默误读**（训练记录 §73.6.27）。
  会让 M4 门（`own_hit`/`donor_transfer`）与 A2-R 预登记 S0-5
  `frac_cells_residual_can_flip` 变成垃圾数。已于 A2-R ep6 电池**之前**修复并加回归闸；
  A2-S 经内部一致性验证不受影响（pooled own_hit == forced-max head hit = 0.690000）。

- A2-R ep6 归档时须复核：`semA_m4floor_ep6.json` 的 `frac_cells_residual_can_flip`
  实测 **0.2930**（A 0.2530、A2-S 0.3555），已写入 §75.11 并按预登记 §5 S0-5
  「只记录不设线」处理；ep6 电池跑的是**修复后**的 `probe_semreadout_ep6.py`。
  ⇒ §7 的 M3 分叉读作「通道覆盖**不是**瓶颈」（0.2930 只比 0.2530 高 4.0 pt，
  且低于同代 A2-S），**待人工裁决**是否立项「分类读出独立分支」。

- A2-R 草稿导语缺陷（训练记录 §73.6.28）：导语原写死「A2 臂另跑 M1'/M1-loc」，
  与判定器的 `n/a for A2-R` 自相矛盾。已按臂参数化并加双渲染测试；
  A 的 §72 重渲染仍逐字节相同。合成捆绑**仅作彩排**，不含任何读数。

- M4 隐含前提核验（训练记录 §73.6.29）：无效样本会把残差**整张清零**，
  探针不挡全零；A2-S/A 两个捆绑实测均无全零 clip ⇒ 本代未受污染。

- A2-R ep6 归档时用它当哨兵：`semA_m4floor_ep6.json` 的
  `residual_absmax_fg_mean` 最小值 = **0.8867** > 0、**无**零 clip、逐 clip `cells` 全 >0
  ⇒ M4 逐格读数全部有效（§75.11）。

### 四、候选 C1、队列决策与 F1（2026-10-12 ~ 10-13；§80–§88）

- **候选 C 最小臂 C1 已实现并启动（2026-10-12，§80）**：按用户一次性指令完成
  「预登记 + 最小实现 + 回归/S0 + 短冒烟 → seed0 24e 启动」，不再追加泛化探针延迟开训。
  唯一研究因素：`z_t = mu_q + (g_t−1)(mu_q−mu_p)`，`g_t=1+tanh(W_v[h_t;valid_t]+b_v)`，
  `valid_t` 由**输入点云**逐 BEV cell 占用构造（无 GT 推理输入）。
  - 预登记冻结：`docs/rssm_c_validity_update_prereg_20261012.md`（附录 A：ep6 改早期曲线检查、
    分组召回机制门移到 ep14、zero 组 CE 改逐类 3D AP 非劣）。
  - 450-iter 冒烟 **S0_ALL_PASS**（S0-1..S0-4 全绿；门权重 `abs_mean=0.001724`；
    `v_gate_mean` 0.99693→0.99380，iter450 `valid=0.98781`/`invalid=0.99384`）。
  - 容量：B0 9,191,510 → C1 9,257,558（+66,048 活跃参数）；C1−C1-D = 2,360,064。
  - 回归：`test_validity_gain_rssm.py` **14 passed**（需 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`）。
  - 运行：`/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_c1valid_seed0`，GPU 5/6/7，
    seed0 24e，09:03:33 启动，看门狗 09:10:22 武装（ep6 早期检查 → ep14 机制门 → ep12-16 任务门）。
  - **门结果（2026-10-13，§86）**：ep6 早期检查 **PASS**（窗口 +4.77）；ep12-16 成熟窗口
    **n=5 完整、任务门 FAIL**（Overall **39.8303** < 40.00；Car/Truck PASS，
    Ped **−4.8880** / Cyc **−5.9530** 越过 −2.0 止损线）；ep14 归因探针因工具缺陷未产出
    （`tool_c_masked_inference.py` 未注入 `meta_info`），已修 + 18 passed，待 A2-R 队列
    safety net 在 C1 退出后自动补跑。
  - **已剪枝（用户 2026-10-13 批准）**：C1 停在 **ep18 iter 1050/1902**（02:57:56 UTC，
    只 SIGTERM 本臂进程组）；权重/日志/判定 JSON 全保留；A2-R 队列 02:58:13 接管并跑 ep14 归因。
  - **ep14 归因已产出（2026-10-13 03:17，§87.3）**：M1 covered Δrecall **−1.0200**、
    M2 zero Δrecall **−2.1023**、M3 逐类 AP（离线 harness，配对）Car **+1.1618** /
    Truck −2.2747 / Ped −5.4884 / Cyc −10.9734 ⇒ `ALL_PASS=false`。
    分层 recall：high **+4.4137** vs low **−6.7401** / zero **−2.1023** —— 与成熟窗口的
    Car/Truck 涨、Ped/Cyc 跌三重印证「重分配而非增强」。归因只作解释，不剪枝（附录 B）。
  - **未完成**：C1-D 确定性对照（未跑）、多 seed、z 排他因果实验。
  - **本环境 pytest 需 `PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`**（conftest→hydra→`omegaconf.vendor`）。

- **早期门预测效力已量化（2026-10-12，§81；CPU 只读）**：31 个跑满的 run 显示 ep1-6 均值
  对 ep12-16 均值的 r=0.808（全体）/0.600（竞争带 ≥37），斜率仅 0.33–0.51；
  早期前 6 名有 5 个成熟名次大幅回落（DC-RSSM-2 +15 位），成熟前 3 名里有 2 个早期只排
  12/13。同配方 seed σ：早期 0.96、成熟 1.35。⇒ ep6 只能抓灾难、不能识别赢家；
  单 seed 成熟窗口也不足以下成功结论。
  - **已批准并执行（用户 2026-10-12，§82）**：C1 的 ep14 机制门降级为归因诊断（不剪枝，保证 ep12-16 n=5）；
    未来新臂默认跑满 ep12-16，剪枝权移到 ep16→24 尾部；代价是单臂 ~6h → ~24h，
    必须同时减少同时立项臂数。**ep14 条款须在 ep14 产物（约 23:05）产生前修改才合法。**
  - A/A2 既有归档判定不改写；若要检验早停本身，另立训练时长验证臂，排在 C1 之后。

- **A2-R 已跑完并判定 FAIL（2026-10-13 13:26:55，§88）**：resume `epoch_6.pth`→ep16，
  ep12-16 n=5 窗口 Overall **38.3778** vs B0 39.2809（**−0.9031**，未过 40.00）；Car +1.8938 PASS，
  Truck −2.8959 / Ped −2.3160 **触发止损**，Cyc −0.2944 PASS。峰值 39.4519 @ ep11，
  best saved 39.4322 @ ep16。⇒ ep6 机制门 + 成熟窗口**双失败**，A/A2-R 线关闭。
- **F1 已被 GP-MSF 取代（2026-10-13，另一会话 `5cd0886`/`0413abd`）**：GP-MSF 队列在 A2-R 后接管，
  13:27:53 preflight → baseline smoke → 13:41:58 gpmsf smoke → S0 通过才进 24e；**F1 不再排程**。

- **停止规则修订 + A2-R 续训排程（2026-10-12，用户批准；§82）**：
  - **C1 的 ep14 机制门降级为归因诊断**（预数据冻结修正，附录 B）——ep12-16 一律跑满 n=5，
    剪枝权移到 ep16→24 尾部。修订时 C1 在 ep5，无任何 ep14 产物，属预数据修正。
  - **优先级声明**：最重要目标是提 AP；机制未成立但 AP 大幅提升也接受结果。
    唯一硬约束在写作——论文 claim 必须等于实际成立的机制；单 seed ±1 点不算「大幅」
    （MAI seed0 +0.8434 / seed1 −2.5063），门限为同 seed 配对 Δ ≥ +2.0 且多 seed 一致。
  - **A2-R ep6→ep16 续训已武装队列**（`queue_semA2R_resume.sh`，14:02:26）；
    接线等价性已核对（`obs_points` 传递仅对声明 `accepts_obs_valid` 的 fusion 生效，
    A2-R 不在其列）。停点在 ep16（省 8 h），产物走 `merge_val_curves.py` 出三口径。
  - 余下被剪臂（A、A2-S）**未排程**：按 §81.5 优先级，待 A2-R 结果决定是否值得 10h/臂。

- **旧臂补训选择纠偏（2026-10-12，审查完成；§82.4）**：A2-R 同时 M1/M3/M4 FAIL，
  不能因 M3 接近门槛认定它优于 A/A2-S。三个 ep6 权重均在，成熟 AP 均未验证。
  建议 C1 后保留现有 A2-R 队列，并补 A 父对照、A2-S 各一次成熟窗口；后两臂尚未排程。
  本次仅更新理由与建议，不新增训练或队列；历史无效/硬故障 run 不自动补训。

- **F1 可靠性感知前端融合：实现完成 + 已排队（2026-10-12，§83）**：
  - 立项证据：历史 `crossmodal_fusion` 的 ep12-16 五轮均值对 B0 为
    Overall −1.3019 / Car −2.0772 / Ped −5.2413，Truck +1.7612 / Cyc +0.3495；
    该模块无可靠性估计、无缺测处理 ⇒ 只能否定「盲目 concat→attention」，不能否定融合方向。
  - 唯一变量：`alpha = 1 + tanh(gate([occ, |radar|_mean, |radar|_max]))`，
    `out = fusion_conv(cat([img, alpha*radar]))`；occ 来自**输入点云**（GT-free）；
    **配置差异键恰为 `['RCFusion']`**（机械核验）；+593 参数（+0.040%）；
    零初始化 ⇒ step 0 与基线**逐位相同**。
  - 验证：`test_reliability_fusion.py` **8 passed**（与 C1 合计 22 passed）；
    `relfus_s0_verdict.py` 纯产物判定 + 合成目录自检通过。
  - 排程：`queue_relfus.sh` 于 **15:13:16** 武装，排在 C1 → A2-R 之后；
    冒烟 → S0 通过才跑 24e → ep6 任务损害 → ep12-16 三口径。
  - **未完成**：450-iter 冒烟（等 GPU）、S0 实跑、24e、α 机制探针（ep14 前补，不阻塞开训）。

- **现役训练队列与F1对照审查（2026-10-12，§85）**：配置/24e日程/GPU5-7/
  A2-R自身ep6 optimizer恢复/F1仅RCFusion改动已核对；四脚本语法PASS、聚焦单测22passed。
  F1以标准no2d_igdr家族为骨架，当前seed0配对39.2809均值/40.3853@ep14峰值；
  43.1449@ep15是同族seed1（窗口41.9185），40.88旧栈非当前对照。审查未改训练/门槛/队列。

### 五、训练补充 / 训练效率（已完成部分）

- **validation val batch size 提速（2026-09-26 完成，§51）**：`R4Det.forward_test`/`simple_test`/`simple_test_pts`/
  `preprocessing_information` 的 batch 支持在 `a18f966` 落地，`data.val.samples_per_gpu` 提到 4（`b250e0d`）。
  完整 2040 样本 A/B：峰值 2.36/3.11/5.92 GiB、Overall 3D mod 38.4516/38.4947/38.5420；
  速度用交错测量 bs=1/2/4 → 271.8/238.6/230.9 ms/sample（1.14x/1.18x）。
  退回产生 ep16 的修订（`c0c53ba`）后同 harness 得到逐位相同的 3D/BEV 数字，
  且无 batch 间串扰、DDP per-rank 顺序不变。**结论：等效但收益有限**（纯前向 1.06x、端到端 workers=2 时 1.18x）。
  bs=6 OOM，故 4 为上限。

- **val/eval「CPU 单核」根因（2026-10-15 完成，§104.27）**：GPU 只接了旋转 BEV IoU（`bc06162`，实测 201 part / 0.14 s）；
  `image_box_overlap`、`d3_box_overlap_kernel`、`compute_statistics_jit`、`fused_compute_statistics` 的 `@numba.jit`
  在 `256f0c8` 重写 `tools/eval_tools/TJ4D-eval.py` 时被删除，现为纯 Python，占 `kitti_eval` 的 **84–86%**
  （现役 ep1/ep2 实测：val 653/711 s = 前向 231/235 s + 结果转换 7 s + kitti_eval 415/469 s，三条 IoU bar 仅 ~65 s）。
  **[x] 已完成（2026-10-15 07:10 UTC，§104.28）**：四个 jit 已恢复并提交 `db230ef`；frozen fixture（val GT + `c_failpred_ep14_dump.pkl`，全量 2040 帧）等价性 **PASS**
  —— 精确翻转枚举 0、决策调用 18,360 次 0 不一致、端到端 81/81 AP key **逐位相等**、`ap_str` 相同；`kitti_eval` 481.3 s → **16.56 s warm（29.1×）**，
  每 epoch 省 **6.6–7.5 min**（24e ≈ 2.7–3.0 h）。**未采纳** `d3_box_overlap_kernel` 的 `parallel=True`（§104.27.F 第 1 项的旧建议）：
  只恢复 `nopython=True`，因并行归约需另做等价证明而收益边际很小。不改模型、不改指标口径；现役 run 的 ep1–ep24 口径不变，arm A 启动即生效。

### 六、z/AP 只读归因（2026-10-13）

- [x] **机制有局部响应但 AP 未稳定提升：CPU 归因审计完成（§94）**：重算 A2-R ep1–11/B0 同轮曲线与 ep6 全部探针；定位验证高分峰预算、辅助头/部署读出差异、GT 格代理与真实 anchor/IoU 口径差异、跨类抵消。详细报告 `docs/rssm_z_ap_gap_diagnosis_20261013.md`，原始数据/来源哈希与纯 CPU 复现脚本齐全，7 条单测通过。无新增 GPU/训练/评测，未改队列；根因的预测级因果补证与 z 修复总目标仍未完成。

- [x] **预测级 z 因果诊断入口与闭环契约完成（2026-10-13，§96）**：四臂只读 runner、11 条 CPU 单测、真实 val/checkpoint/head 预检与 source SHA 齐全；仅分类残差开关的 bbox/dir/IoU 不变量、缺失历史的当前帧定位和异常恢复得到验证。真实 GPU 前向/AP/逐框归因与 z 修复仍待执行，不更改原训练队列。

### 方向1：bs4/BPTT0受控续训启动（2026-10-14，§104.14）

- [x] 建立bs4/noGA共享B0与arm配置；CPU回归43项通过；保持原N4/三尺度/fallback。
- [x] 保留epoch4权重与Adam状态，按真实group sampler换算global iter，以resume-from另开目录；controller361048、DDP361348，ep5/100已有有限loss/grad norm。
- 正式训练/AP和同协议B0对照仍未完成，见正文待办；bs4配对S0未做，不记PASS。

### 方向 5：OCGR 候选框条件化几何精修（2026-10-17–18，dense v1 已完成并止损）

- [x] **实现并完成 CPU 验证 dense OCGR v1**：保留 coarse Anchor3DHead，新增零初始化、有界 residual，
  只作用于 `dz/dw/dl/dh/dyaw`，coarse condition 与 feature 初版 detach；不改分类、prior、BPTT、seq_len 或 GP-MSF。
- [x] **训练前硬门**：CPU config build、baseline checkpoint 加载、关闭/零初始化逐位等价、几何维隔离、
  backward/NaN、GPU 真实 batch 短冒烟均 PASS；正式训练已用 anomaly-off runtime + numba-jit eval 启动。
- [x] **正式训练门（dense v1 未通过，已止损）**：seed0 正式训练完成 ep15 val 后停止；ep12–15 Overall 3D moderate 区间均值 `38.2466`，全轮峰值 `38.8429 @ ep14`，best saved `38.8429 @ ep14`；同 seed baseline 可比 ep12–14 均值差 `−1.0779 AP`，且 ep14 单点差 `−1.5424 AP`。BEV 反而提升但 Car/Cyc 3D 退化；KL free-nats clamp 为 baseline 共同背景，非 OCGR-specific 根因。详见 `docs/training_runs_full.md` §113.4–113.6。
- [x] **同 checkpoint A/B 敏感性检查（已完成，但非因果消融）**：同一 `epoch_14.pth` 在 legacy Box3D 评估口径下精确复现 A `ocgr_refine=True` 的 3D/BEV moderate `38.8429/48.9598`（81/81 历史 metric key 逐位一致）；B `ocgr_refine=False` 为 `30.9901/46.9283`，Δ(B−A) 为 `−7.8528/−2.0315`。由于 checkpoint 的训练过程已包含 OCGR，B 属于 train/inference mismatch，只能反映该 checkpoint 对 residual 的依赖，**不能确认或排除 dense residual 是相对 baseline 新增退化的来源**。详见 `docs/training_runs_full.md` §113.7。
- **预登记文档**：`docs/geometry_conditioned_box_refinement_prereg_20261017.md`。
- [x] **方向复核与梯度契约审计（2026-10-18）**：已核实 detach 不保护 coarse，补齐 ep12–15 同窗逐类对照并撤回 dense v1 高优先级判断；见 `docs/ocgr_v1_direction_audit_20261018.md`。未启动新训练；gate/Transformer 不作为默认下一步。

- [x] **真实3D质量目标-only短训已完成（§125，2026-10-19）**：ep1–4均值40.1177、全轮峰值/best saved 40.9426@ep3，无提升信号、不转长训。
- [x] **pre-NMS夜间任务执行补跑（§125–126）**：32帧smoke和2040帧全量执行完成，GPU6、exit0；不等于有效性PASS，raw数值错误已独立复现。
- [x] **pre-NMS数值修复与CPU回放（§127）**：float64直接裁剪替代失败IoU核，真实首帧raw/pre/post与独立GEOS一致；17项回归通过，纠正164个Other混入总体。
- [x] **pre-NMS三卡全量安全重算/有效性门（§127–128）**：GPU567各680帧、2040帧完整合并；277461对独立几何核验max误差<3e-8、21次forward parity、首尾state/GT类别距离计数/帧无重漏门通过。raw→topK损失1551GT，NMS几何/同类资格损失332/500，最终300再损96/76；Truck raw覆盖51.4957%。不是正式AP；下一步同checkpoint候选预算正式AP门，未自动长训。

- [x] **ep16候选预算正式AP对照执行完成（§129）**：1000/3000/6000 AP=42.1288/42.1543/42.1535，Δ=+0.0255/+0.0247，无明显收益，不改默认预算/不长训。2040帧/输入hash/state门通过；历史42.1124已核实为batch4完整回放、42.1288为batch1基线，均按对应batch协议复现，不再是未解释差异。CPU复核新增同类几何覆盖189/192GT却未兑现AP；后续由§133官方matcher解释。

- [x] **topK300/500/1000同前向正式AP对照（§130，完成且无收益）**：GPU567各680帧、合计2040次source forward共享三预算；AP=41.9491/42.0699/42.1288，缩小Δ=−0.1797/−0.0589，四主类均未升。21次额外parity、帧序/唯一性/state/hash门通过；1000与§129的81项完全一致。历史42.1124已核实为batch4完整回放、42.1288为batch1基线。保留1000，停止预算扫描，不长训；下一步官方matcher归因而非coverage代替AP。
- [x] **pre-NMS官方一对一匹配/score-quality/Truck几何归因（§131，GPU3只读完成）**：2040帧、官方moderate 8523；pre/after/post有效TP=5984/5491/5415（post候选空间上限63.53%，非AP），NMS损493、最终max_num损76。分类score非全局失效（IoU>0.1的Spearman=0.5491，GT-class score=0.6996），但现有legacy quality分支在Ped/Cyc显著变差、在Truck明显更好，不能全局开`iou_score_fusion`。Truck raw未覆盖531：仅换尺寸/height/length通过69.30%/45.95%/31.07%，换xy+尺寸94.54%，且40.11%最佳框argmax为Car。下一步另立类别条件化真实IoU质量排序与Car/Truck几何/分类修复的matched on/off预登记，不直接改NMS/Transformer/GPMSF/BoxQuery。

- [x] **pre-NMS配额保持legacy quality重排（§132，GPU3只读完成且否决）**：同一ep16 checkpoint/2040帧/单forward五臂；baseline 81项精确复现42.1288。最佳`quota_sqrt_car_truck`仅+0.0020 AP，`quota_sqrt_truck +0.0001`；直接quality臂−4.3701/−0.7905。主门与防拆东墙门均FAIL，停止该路线，不再扫sqrt系数。下一步转Car/Truck尺寸/中心回归与Car↔Truck分类分离的matched on/off预登记。

- [x] **候选预算正式AP误差分解（§133，CPU只读完成）**：2040帧复用同一ep16 checkpoint的1000/3000/6000 KITTI输出，三组81/81项精确重放，AP=42.1288/42.1543/42.1535。已输出完整逐类2D/BEV/3D AP、72条41点PR、全分数TP/FP/FN、duplicate/background FP和最终输出transition；3000/6000新增最终框249175/251324，其中仅269/282成为TP，98%以上为background FP，新增TP全部低于0.1且best-F1工作点不变。保留1000并停止topK扫描；63.53%仅为旧一对一诊断匹配率，不是官方AP上限。下一步另立类别条件化真实3D quality学习并按完整AP验收。

### 2026-10-20 dense head主线修复（§138）
- [x] 独立读取冻结source配置/代码，完成5706帧train标注CPU探针；确认quality目标缺失几何及anchor网格偏移。**2026-10-21 更正：初版探针未启用legacy Box3D，尺寸轴结论错误，已由 corrected probe 撤回并重建 G，详见训练记录§140。**
- [x] 固定三问题修复方案 `docs/dense_head_repair_plan_20261020.md`：原始dense框G、真实quality Q、pre-topK/NMS一致评分。不再自动执行§137的post-NMS联合几何补丁。
- [x] **corrected legacy probe（2026-10-21，CPU）**：fresh process与`TJ4DDataset.get_ann_info()`逐元素对齐；5706帧/23029 GT复算。报告 `docs/evidence/dense_head_contract_cpu_20261021_legacy.json`。结论：source Cyc/Car/Truck sizes已对齐legacy GT；旧G尺寸交换作废。
- [x] head实际y/x布局、decoded bottom-z/center-z可微IoU、C0/corrected-G matched配置、真实checkpoint加载与head-only冻结已验证；旧G 100-step anomaly-off smoke只保留为historical接线证据，不代表corrected G。corrected G配置为 `configs/r4det/TJ4D-R4Det_dense_head_g_legacy_geomfix_20261021.py`。
- [x] corrected-G 100-step runtime smoke与matched C0/G 4e正式训练已完成：实际GPU4执行（GPU5/6/7被长训占用），按§140修正后的变量记录；4e G在当前高温schedule下否决，禁止引用旧G尺寸交换结论。详见训练记录§139–140、§142–143。
- [ ] G固定框上拟合Q、同权重quality off/on正式AP；记录逐epoch、逐类、ep12–16均值及全轮峰值。未启动；前置C0/G低学习率schedule gate未通过，当前4e G不得作为Q底座（§142–143）。

## 2026-12-03 v2a+c / v2e 状态标记

- [x] v2e 推理期消费免费试：**判负关线**（Δ Overall_3D_moderate = −0.3871
  ≤ −0.15；写头 GT 中心标定不迁移到预测框中心，s 中位 0.444 系统性压低
  匹配框；证据 docs/evidence/v2e_20261203/）。
- [x] v2a+c 打包臂实现 + 预登记（docs/v2ac_prereg_20261203.md）+ 发射失败
  双根因修复（管线 aligned_fields 漏 gt_occluded/gt_truncated；
  DDP×future-write 重入结构不兼容 → 协议对齐非分布式）+ 重发射四项验收
  通过（§266，commit 7333b65，unit v2ac-18e）。
- [ ] v2a+c 18e 在跑（GPU5，ETA ≈ 12-06 晚 UTC+8）：完成后按预登记 §5 门
  判读（Peak-3 vs 46.6240；Truck 恢复；Ped/Cyc 保护门）；ep1-2 ckpt 跑
  disp-shuffle 因果探针（§4.5）。
- [ ] v2b 存在性+位移：等 v2a+c 判读后按 §265.4 编排进第二波。
- [x] DKP-det 终态（§269/269.1）：Peak-3 45.0699（ep15/16/14，勘误后），Best 45.3342@ep15；vs 原臂 45.93 = 挑峰红利+轨迹散布 ~0.9；det 压分推论否定。
- [x] GPU7 履历盘面审计完成：gpu1sgcb-v1 截断（43.64，CVD=7 铁证，未入档）、DKP ws6e 放弃、3卡 DDP 时代 5,6,7 共卡。
- [ ] GPU7 已空：候选 = v1-det 补跑（补齐同卡 DKP-vs-v1 干净对照）existence ep17-18 续跑、Head-G 集成臂——待用户排位。
- [x] SCD 探针验证包完成(§272):几何条件化前提 NO-GO(状态几何信息对 BEV 冗余,+0.017 R²),两臂立项撤销;真实发现 = 9kp 读取丢弃最可读状态部分;z/h 幅度比 21.6×。
- [ ] **制度(2026-12-05 用户裁定):设计未经探针验证不得进预登记**——今后任何新模块先做最小验证包(假设树→探针映射→P0 自检),数据定 GO/NO-GO。
- [ ] 廉价后续(未排期):h_cur/z_cur 内容探针(最近未测环)、状态对 cls/existence 价值、9kp→1pt(仅作 un-gate 配套)。
- [ ] GPU7 空闲;新模块方向待定:现有唯一正证据仍是 future_write(+0.87);v1/n3 线改进在 GPU5/6。
- [x] h_cur/z_cur 补测(§273):假设树 100% 关账——当前帧状态对 BEV 同样冗余(+0.026 全合并),"状态读出"方向正式关闭;状态的价值=训练塑造(future_write),非推理读出。
- [ ] 方向重议(待用户):GPU7 空闲;唯一正证据 future_write(+0.87)属 fw 线(GPU5);本周尸检链(SGCB 坍塌→DPx 双证伪→existence −0.5→读出全矩阵 NO-GO+9kp 发现)已构成 Analysis 章完整骨架。
- [x] historical source-head online C0/G 4e continuation已完成（GPU4）：该实验从source成熟head低学习率续训、训练中仍做冻结producer前向，只回答continuation问题；4e G否决，且不得冒充fresh-head/cache主线。详见训练记录§139–143。
- [x] **persistent-cache fresh-head matched C0/G 4e screen已完成（2026-10-23，GPU4，§149）**：正式5706帧/约54 GiB cache，训练内无producer前向；C0/G同fresh head digest且不加载source head，source只用于评估合并。数据流以`a502959`为审计基点、24/24 repair hash一致。C0 Overall均值`36.2900`/峰值`37.0195 @ ep4`，G均值`34.5201`/峰值`35.4333 @ ep4`；Δmean`−1.7699`，Car strict`−4.0134`、Ped loose`−4.6075`，主门与防拆东墙门均FAIL。8×81 AP有限、无契约/运行错误。证据`docs/evidence/dense_head_cached_fresh_c0_g_4e_20261023.json`；gate FAIL且确认无后续Q后，5706个`.npz`已回收，仅保留manifest/index/provenance（§149.8）。
- [x] **Q-only per-class quality 2e screen（§152，GPU4完成，relative PASS、not promoted）**：从成熟source head只训练`pts_bbox_head.conv_iou`（1,185个非Q tensor逐位不变），同checkpoint/2040帧Car/Truck pre-topK+NMS同分融合。ep2 Q-off→on Overall 3D moderate `30.2612→31.3019`（`+1.0407`），Car `+1.2503`、Truck `+3.1539`，Ped/Cyc 3D strict `−0.0029/−0.0038`；81/81 finite且两套evaluator精确一致。但Car 2D moderate strict `−1.9848`、Overall 2D `−0.4440`，不能称为全指标胜利。绝对基线低的根因已隔离为旧source与`floor()`的兼容回归：parent `42.1124`、修复后旧checkpoint `29.5242`、仅回滚该行`42.1124`且81/81与trace 2,468/2,468精确恢复。结论：Q相对信号成立，不扩Q超参/seed，不回滚`floor()`；证据`docs/evidence/quality_head_qonly_ep2_20261024.json`。
- [x] **corrected-dataflow producer matched baseline + Q-only off/on（§154，GPU4完成，预注册PASS）**：最终修复数据流N3/BPTT0 producer `epoch_18.pth`（best saved `41.3900 @ ep18`）独立复评精确为`41.3900`；同一checkpoint只训练`conv_iou`两参数（12,336个），1,125/1,125非Q tensor逐位不变，Q-off预测2,040/2,040帧与producer完全一致。ep2 Q-off→on Overall 3D moderate `41.3900→41.8449`（`+0.4549`），Car `+0.6720`、Truck `+1.4220`，Ped/Cyc 3D `+0.0013/−0.0317`，Overall 2D `+0.0894`，Car 2D `−0.1432`；81/81 finite，预注册门控PASS。保留Car BEV strict `−0.5204`与Car loose几何指标下降的非均匀性，不能称为全指标胜利。证据`docs/evidence/quality_head_qonly_n3_bptt0_ep18_20261024.json`。
- [x] **Q-only confirmation seed1（§155，GPU4完成，独立复现PASS）**：唯一变量`--seed 1`，同一N3/BPTT0 producer、config、2e预算和评估协议；1,125/1,125非Q tensor逐位不变，Q-off 81/81 metrics与2,040/2,040帧预测精确复现producer。seed1 ep2 Q-off→on Overall 3D `41.3900→41.8420`（`+0.4520`），Car `+0.6045`、Truck `+1.4736`，Ped/Cyc `+0.0012/−0.0322`，Overall 2D `+0.0841`；Car 2D `−0.3488` 已保留。seed0 `+0.4549` 与seed1 `+0.4520` 两seed等权均值 `+0.4535`，复现门控PASS。证据`docs/evidence/quality_head_qonly_n3_bptt0_ep18_seed1_20261024.json`。
- [x] **Q-only 4e stability（§156，GPU4完成，预注册PASS、未提升为最终方法）**：固定N3/BPTT0 producer `epoch_18.pth`，只改`max_epochs 2→4`并保持seed0；只训练12,336个Q参数，1,125/1,125非Q tensor逐位不变，Q-off 81/81 metrics与2,040/2,040帧预测精确复现producer。固定ep4 Q-off→Q-on Overall 3D `41.3900→41.8175`（`+0.4275`），Car `+0.4071`、Truck `+1.4948`，Ped/Cyc `+0.0006/−0.0324`，Overall 2D `+0.0416`；四轮Overall均高于Q-off，epochs 3/4分别为`41.7951/41.8175`，预注册门PASS。但Car BEV `−0.3807`、Car 2D `−0.2494`，81项仅30正/51负，不能称全指标胜利。证据`docs/evidence/quality_head_qonly_n3_bptt0_ep18_4e_20261024.json`；下一步只能另行预注册Q与完整训练/RSSM主线集成或长跑对照。
- [x] **完整detector Q integration 100-iteration preflight（§158，GPU4完成，wiring/numerical PASS、无AP）**：固定corrected-dataflow N3/BPTT0配方，全模型训练100 iterations（fresh 48-channel Q，因为pretrained无Q tensor）。10/10日志点total loss、`loss_iou=0.2160–0.4093`、grad norm均有限；`_iou3d_supervised_batches=100`，checkpoint Q权重`[48,256,1,1]`/bias`[48]`。单帧Q-off与base/Q-off boxes/scores/labels逐tensor精确相等；Q-on有限且scores改变，融合仍在pre-topK/NMS。runtime `completed/exit0`，稳态`1.060 it/s`，观察到GPU4峰值`12,590 MiB`。该结果只证明可安全集成，不证明AP或收敛；证据`docs/evidence/q_integration_preflight_n3_bptt0_100it_20261025.json`，下一步需另行预注册matched full-detector对照。
- [x] **旧 pre-fix N3 BPTT1 ep20/ep24 最终代码评估回放（2026-10-22，§148）**：固定旧 `507aa96` checkpoint，在 GPU4 用最终 `b403963`（含 `a502959`）评估链各跑 2040 帧；ep20 Overall `37.5849 → 37.5802`（`−0.0047`），ep24 `37.3769 → 37.3646`（`−0.0123`），81 项 AP 差异均小且未反转两点排序。该审计不覆盖训练增强/RSSM mask，不进入最终消融；证据 `docs/evidence/n3_prefix_bptt1_postfix_eval_replay_20261022.json`。
- [x] **matched N3 BPTT0 post-fix 24e 与数据流后续修复包 AP 影响（2026-10-23，§150）**：`b403963` post run 完成 24e/24×81 AP，Peak-3 **41.2909（ep9/18/17）**；现存 `e6e147a` pre run Peak-3 **37.5421**，Δ **+3.7488**。旧 ep12–16 窗口 `38.5453` 与 `+2.5345` 只作稳定性背景；Truck/Cyc/Car/Ped 的旧窗口拆解同步降级为诊断。最终代码 `b403963` 直接回放 pre checkpoint ep12/14/16/20/24，Overall 差为 `+0.0086/+0.0064/+0.0751/+0.0425/+0.0222`，ep12–16 已落盘三格均值仅 `+0.0300`，评估侧不是多 AP 差值来源；但本节只隔离 `ec2d07e/e95971c/459f3f2/a502959` 后续修复包，不等于完整六次修复因果量。证据 `docs/evidence/n3_postfix_bptt0_dataflow_impact_20261023.json`、`docs/evidence/n3_prefix_bptt0_postfix_eval_replay_20261023.json`。
- A6a 补记：已完成（2026-10-27 写入 `training_runs_full` §165，含双口径 + 全轮峰值 + best saved + 逐 epoch + 逐类 + 机制归因）。
- [x] **C3 高度分箱 24e 正式 run（§166，GPU5/6/7 完成，NOT RETAINED）**：ep12–16 Overall 3D `37.8070` vs `38.5453`（`−0.7383`，n=5）、ep12–18 `37.8018` vs `39.2083`（`−1.4065`，n=7）；全轮峰值 `40.3073@ep6`（基线 `42.1409@ep9`），best saved `40.3073@ep6`（基线 `41.3900@ep18`）。逐类：Truck strict `+4.2007`（BEV `+4.7770`、2D `+1.4520`，三口径同向）、Car strict `+1.1148`（BEV `−1.5350` 混合）、Cyclist loose `−8.1901`、Ped loose `−0.0786`。预算门 `1.0572 s/iter`、`10400 MB` 全程 PASS；24/24 val 点与 `epoch_2..24` 全部落盘，三 rank `completed/exit 0`。**机制端点（Cyclist `|Δh|`）未测**，见待办。
- [x] **Cyclist 损伤来源判别 + seed 噪声地板（§167，CPU，零 GPU）**：`tools/cyclist_damage_decompose.py` 对 ep16 base/arm 两个 pkl 逐 GT 配对。Cyclist 丢失 TP `205` 中 `geoOnly 148`、`scoreOnly 2`、`both 44`、`neither 11`；配对角 `ΔScore` 中位 `−0.018`、幸存 TP `ΔIoU` 中位 `−0.025`；top-k 预算 k=1 `−8 TP`、k=3 `−63`、k=5 `−71`，而 Car 同预算 `+29/+69/+78` ⇒ 损伤在 0.25 带的**边际候选池**，非置信度路径、非 top1 框。结合 A6a（只回收 8%/12%）与 C3（无 IoU loss 仍 `−8.19`），**路线 1 `cyc_bbox_branch` 与 threshold-aware hinge 均不启动**。噪声地板：CycCls 三 seed 逐 seed 配对（Overall sd `1.30`）与旧三 seed 组（极差 `2.637`）一致 ⇒ A 簇 Overall 差值 `−1.06 ~ +0.70` 全部在 1σ 内，主指标结论降级为不可判定。
- [x] **A-4 oracle future ceiling（§182，GPU4 只读完成）**：matched N3/BPTT0 ep18、2040 帧、2029 个连续 pair；`alpha=0.25` 时 Overall 3D 配对增量 `+0.7605`（Car `+1.3383`、Truck `+0.8168`、Ped `+0.8761`、Cyc `+0.0110`），冻结源码 `b403963` 复现，model state 未变。`alpha=1.0` 为 `−14.4487`；裁决 **WEAK_POSITIVE**，只授权一次 12e posterior-delta residual-readout 机制筛选，不授权 24e、权重扫描、绝对 `e_{t+1}`、JEPA 或 multi-step。证据 `docs/evidence/a4_oracle_future_ep18_seed0_20261031.json`。
- [x] **GPU4 posterior-delta residual predictor S0 + 12e 启动（§183）**：固定 `alpha=0.25`，目标 `sg(z_{t+1}-z_t)`，预测器只读 detached 历史 `h_t/mu_p` 并在当前 grad 段重算 loss；10 个定向测试与 100-iter smoke PASS，零初始化末层已真实更新，GPU4 于 `2026-10-31T04:58:41Z` 启动 12e。证据 `docs/evidence/posterior_delta_readout_smoke_100it_20261031.json`。
- [x] **posterior-delta 12e ep8 结算（§187，2026-11-01，M1 FAIL / STOP）**：ep8 probe `ratio=2.1919`、`cosine=0.0110`、`future_win=0.0153`，未达 PARTIAL（ratio≤1.0 或 future_win≥0.5）；2029/2040 pairs，`state_sha_unchanged=true`。按预注册立即关闭全局 posterior-delta predictor 线并停止 ep9–12，不扫 delta weight/alpha/pred weight，不转绝对 future/JEPA/multi-step。前景 mask 特征门控 fallback 已被 §184 否定；后续转 geometry A8。证据 `docs/evidence/posterior_delta_readout_ep8_fail_20261101.json`。
- [x] **前景门控增强载体三探针（P0-1/2/3，2026-10-31，只读完成，载体否定）**：用户提案"RSSM 预测前景变化→fg 门控（+FiLM）→与 feat_bev 组合增强"启动前三问。P0-1（GPU6，192 序列分层）：prior 对 persistence 的 win-rate 在 a_union/a_new/cyc/bg 全层 0.416–0.449（latent 与 readout 双空间同构），H_fg 前景局部预测优势否定，fg 仅承载 2.78%（cyc 0.13%）目标特异方差；P0-2（GPU5，2040 帧五臂 AP，α=0.25，wiring 校验 nogate=39.7673 与 A-4 recorded future 逐位一致）：门控交付损失单调——gt_next（完美下一帧前景门）−0.5876、gt_cur −0.4782、gt_cur_dil4 −0.2428、frpn@0.5 −0.0094，对照 nogate +0.7605，前景单元是 oracle 残差增量的负贡献位置，载体不启动训练；P0-3（GPU7，2040 帧）：前景真实运动（GT mask 帧间 IoU 0.70，新增/消失单元各 15.4%，位移 Car 1.04m/Truck 1.25m/Cyc 0.54m/Ped 0.76m），但 FRPN former @0.5 recall 仅 0.5346，部署门控源覆盖不足。详见训练记录 §184；证据 `docs/evidence/fg_stratified_prediction_ep18_seed0_20261031.json`、`docs/evidence/fg_gated_oracle_ep18_seed0_20261031.json`、`docs/evidence/fg_gate_source_ep18_seed0_20261031.json`。未动 GPU4 posterior-delta 训练。
- [x] **Additive bias-free RSSM residual on frozen Q-only（§185，2026-10-31）**：三 producer 的 `real−zero` Overall 3D 为 `+0.1614/+0.0299/+0.0840`，均值 `+0.0918`，3/3 同向但低于 `+0.10` 机制门；Overall 2D `−0.5802/−0.5313/−0.3848` 击穿保护门，BEV 三 seed 同负。zero 严格复现 Q-only（81 项 max abs 0），1127 个冻结 tensor 逐位不变；裁决 **FAIL / NOT RETAINED**，关闭 additive global-RSSM consumer，不扫 hidden/lr/epoch。证据 `docs/evidence/rssm_quality_additive_ep24_threeproducer_20261031.json`。
- [x] **Candidate-local RSSM residual F1（§186，2026-10-31，PARTIAL / NOT RETAINED）**：冻结 Q-only，仅训练 `proj([detach(anchor_feat),detach(h),detach(z)])`，同一 4e/三 producer 四路部署。空间控制 `real−shift` Overall 3D 均值 `+4.4785`（3/3 正），保护门与 1,127-tensor 冻结门 PASS；但机制 `real−zero` 仅 `+0.0326`（1/3 正，低于 `+0.10`），完整 consumer 对 external Q-only 为 `−0.1155`（3/3 负；BEV `−0.5273`、Truck strict `−0.8885`）。**关闭 candidate-local RSSM state consumer 线**，不扫 pooling/通道/lr/epoch/context。证据 `docs/evidence/rssm_quality_candidate_local_ep24_threeproducer_20261031.json`。
- [x] **Geometry A8 z/height code weight 24e seed0（训练完成，2026-11-01，AP_GO_FAIL / NOT RETAINED）**：唯一变量 `model.train_cfg.pts.code_weight=[2,2,2,1,1,2,1]`，24/24 val、exit0、无 NaN/Inf。Overall 3D ep12–16 `38.5528`（Δ `+0.0075`）、ep12–18 `38.8882`（Δ `−0.3202`），主门失败；Cyclist loose `−2.8146/−3.2647` 保护门失败。峰值 `41.4264@ep9`、best saved `40.0420@ep14`。Car strict `+5.6658/+5.5309`，Truck strict `−3.6966/−4.3127`，Cyc strict `+3.9506/+3.7232` 而 loose 反跌；类别零和。§189.6 ep16 审计：Car TP `+125`/near `−52` 但 `|Δz| 0.45→0.50`、`|Δh| 0.20→0.23`，仅 Cyc 高度 `0.28→0.20`；z/h 机制未验证。关闭 A 簇权重扫描，不扩 seed/不拆 Car-only/单 z/单 h。证据 `docs/evidence/a8_code_weight_z_h_ep24_20261101.json`、`docs/evidence/geometry_a8_code_weight_z_h_24e_seed0_20261101.json`。
- [x] **WM-0 prior-use / frame-drop 零训练底数（2026-11-01，完成，PRIOR_USE_PARTIAL）**：`missing_obs` ep12、完整 2040 帧、GPU4，三组 81/81 AP finite。k0 Overall 3D/BEV/2D `38.0655/44.3208/45.1729`；k1 当前 posterior→prior 并移除当前 `feat` 残差后为 `31.4454/41.4704/41.1381`，3D 保持率 `0.8261`，但 BEV `−2.8504`、2D `−4.0348`，判 `PRIOR_USE_PARTIAL`；k2 为 `32.1010/41.0439/41.4981`，非单调，说明当前帧 alignment 仍是主要载体。同 ckpt h=1/h=2 latent prior 仍为 `PRIOR_BELOW_PERSISTENCE`（gap `−0.0518/−0.2248`），所以不能把 82.61% 解释成未来预测能力。下一步 WM-1 去当前帧泄漏；证据 `docs/evidence/wm0_prior_frame_drop_missing_obs_ep12_20261101.json`，记录 §188。
- [x] **WM-1 去泄漏严格 prior 12e screen（§191，2026-11-02，完成，M1_DEPENDENCE_ONLY）**：只移除 RSSM ConvGRU 前的 current-feature `align_h/align_z`，posterior/PPR/KL/N4/BPTT1/12e 配方不变。ep8–12 Overall 3D/BEV/2D 均值 `36.0241/43.1788/44.5715`，全轮峰值 `37.2917@ep9`；相对 leaky PPR ep8/ep12 3D 分别 `−1.8268/−2.4382`，AP guard 仍 PASS。prior probe ep8/ep12 h=1 gap `−0.1403/−0.1197`、win `0.3466/0.3555`，h=2 gap `−0.1645/−0.1463`，均 `PRIOR_BELOW_PERSISTENCE`。strict frame-drop k1 3D retention 仅 `0.3758`（leaky 为 `0.8261`），判 `PRIOR_USE_CLOSED`。全量 M1-H：identity bit-exact，shuffle/reverse Δ3D `−5.4782/−4.6907`，transplant h/z/hz `−1.2376/−3.6422/−5.4103`，`TEMPORAL_DEPENDENCE_PASS`；说明 state 被因果使用但不是可预测 prior。组合判 `M1_DEPENDENCE_ONLY`，按预注册不自动开 WM-2/WM-3、不扫 predictor、不扩 24e。证据 `docs/evidence/wm1_strict_prior_ep12_20261102.json`，记录 §191。
- [x] **Lagged ego-motion causal-action audit（§192，2026-11-02，CPU 只读完成，LAG_ACTION_PASS）**：160 个 val sequence/640 帧、477 个连续 pair，复用 DC-RSSM-2 robust Doppler ego 解算。solve rate `0.9953`；t-1 vs t 的 vector error 中位/q90 `0.0106/0.0329 m/s`，angle q90 `0.315°`，dt=0.1 s 位移误差 q90 `0.00329 m`（约 0.01 个 BEV cell）。裁决：lagged Doppler 可作为因果 action，但与 current Doppler 实际近似恒等，不是新机制。结合 DC-RSSM-2 的 ep12–16 `38.5345 vs 39.2809` 与 forced-1 warp 仅 5/10 改善，关闭 spatial causal-warp 12e；不再在 full-BEV h/z 上试 lag/current warp 或 align 容量网格。证据 `docs/evidence/lagged_ego_motion_probe_20261102.json`，记录 §192。
- [x] **WM-2 compact action-conditioned RSSM（2026-11-02～03，§193；latent PASS，object/action/detection FAIL）**：预注册 `docs/wm2_compact_action_rssm_prereg_20261102.md`。16×16 latent、h=64、z=32、上一帧 robust Doppler ego action；检测输出逐位不变，compact feature 从 detector 断开。S0 100-iter PASS。12e GPU4 实际跑到 ep11 iter850 后按 AP 价值人工止损，未生成 ep12；ep8–10 Overall 3D/BEV/2D `35.2309/40.9033/41.4775`，全轮峰值 `35.8646@ep7`，best saved `35.2842@ep8`，低于同 12e 屏幕对照 `36.4052–39.3706`。ep4/ep8 latent probe 均 PASS（ep8 gap `43.11095`/win `0.92808`），但后续 P3 object-delta 仅 PARTIAL：moving MAE `delta 0.50309` vs `mu_q 0.50051`/shuffle `0.50079`，delta 无独特目标运动信息；P4 action 反事实判 `ACTION_NOT_NECESSARY`（gap actual/zero/shuffle `43.11095/43.10723/43.11093`）。KL 长期塌缩，detached branch 无检测价值。证据 `docs/evidence/wm2_compact_world_prediction_ep4_20261102.json`、`ep8_20261102.json`、`wm2_p3_object_delta_ep8_20261103.json`、`wm2_p4_action_necessity_ep8_20261103.json`。不补 ep12、不启动 consumer、不扫宽度/free-bits/Doppler canvas/predictor 权重；该 detached compact-carrier 方向关闭。

### EID（回波身份解耦）立项与 CPU 实现（2026-11-17，§226.9）

- [x] Probe 8 立项证据四问（§226.1-226.8）：T2 全量更正 24.6% union（75.4% 持续无回波）、
  T3 ego 补偿持久率 79.7%、T4 动静分离 0.8% vs 22-94%、FP 验尸静态靶区 29.6%（thr0.3）。
- [x] 预登记草案：`docs/eid_prereg_20261117_DRAFT.md`（G0 kill-test / G1 18e 主门 / G2
  消融阶梯三道独立门；§5 数值门待用户批准）。
- [x] 模块实现：`me_rssm/eid/`（2,319 参数，三组件）+ 17/17 测试；快照 R4Det.py 7 处
  零删除钩子 + 接线回归（源码锚点契约防漂移）。
- [x] G1 config：`TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_writeback_eid.py`
  （workspace+快照双份，merge PASS；启动必须从快照根目录 cwd）。
- [x] G0 kill-test（2026-11-20 执行完毕，六次队列迭代修复后 run5 成功）：**B_ALIVE**（≥2/3 通道AUC≥0.70），放行 G1（§227.3）。⚠️ 记录缺口：文档记载的证据 `docs/evidence/eid_g0_linear_ep16.json` 现已不在盘上，G0 的 AUC 原始值仅存于 §227.3 文字记载。
  AUC≥0.70 → B 组件保留；≤0.55 → 移除 aux 头只跑场+读出。
- [x] 200-iter 冒烟（2026-11-20 通过后发射 G1）：修复 tgt/logp 维度与 PYTHONPATH 后通过，零 Traceback、loss 单调降、显存 20.9GB（§227.3）。
  loss_eid_ident 是否下降。
- [x] G1 18e 三卡主臂（2026-11-20 发射，GPU4 实跑单卡，work_dir `eid_gpu1_seed0_20261120`，16e 早停完结）：**条件读数负，但同卡同协议证据不足**。窗口 ep12-16 43.7118 vs writeback 基座 44.7836 = **−1.07**【⚠️跨协议对照：本臂单卡GA6（GPU4）vs 基座三卡（GPU5/6/7），协议效应−1.6~−2.9未除；§230.1 的同卡口径对照为 gpu1base（GPU6），同样跨卡，见§239/§241标注】；新口径三值：Peak-3 44.3957 (ep11,14,16) / Best 44.6675@ep11 / 窗口 43.7118/43.8993。跨卡/跨协议只能作混杂参照，不能据此关闭身份线；归因补充（§234.3）：身份信号本身对车辆类不具判别力，不只是「身份→类分通路有害」。
  ep8 ≤−1.0 止损、ep12-16 ≥+0.30 强正 / <0 关线、Ped/Cyc 配对保护 −0.50、
  机制门 M1-M4（FP 压制 ≥15%、>40m recall、ECE、aux acc）。
- [x] G2 消融阶梯（仅 G1≥0 时）：场on/cov off、纯场诊断、λ∈{0.6,1.0}、时间 shuffle 同容量。**G1 同卡同协议证据不足，前置条件未满足，本项关闭，不再排程。**
- [x] 论文素材沉淀：DC-RSSM 系身份场失败 vs EID 读出注入的对照叙事已在 §230.1 + §234.3 成文；T2 持续无回波定量刻画已入 §226.2。
  T2 持续无回波定量刻画进 Analysis 章。

### speedcpu 候选：history 状态-only + 冻结前端批处理/bf16（2026-11-25）

- [x] CPU 实现一版（§244）：候选快照
  `/data/lurui/source/r4det_e271dbe_writeback_20261113_speedcpu_20261125`，配置
  `TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_writeback_concat_speedcpu.py`；
  基线快照未修改。
- [x] CPU 单测 6/6 PASS、全模型 CPU build PASS；`torch.cuda.is_initialized=False`。
- [x] 单同步 loss 标量解析：数值/梯度与 mmdet `BaseDetector` 一致；NaN/grad 守门未改。
- [x] GPU6 UUID 50–100 iter A/B（§245）：combined 0.9512 s/iter、16.7720 GiB，与同长
  baseline 0.9528 s/iter、16.7721 GiB 基本一致；state-only / batch / bf16 组件也无
  可测提速。**speedcpu 12e 不启动**。
- [x] GPU 兼容修正：FPN `nearest2d` 不支持 bf16，bf16 收窄到 ResNet backbone，FPN
  保持 fp32；修正后重测结论不变。
- [x] 证据与补丁：`docs/evidence/speedcpu_20261125.json`、
  `docs/evidence/speedcpu_20261125.patch`；GPU A/B 汇总
  `docs/evidence/speed_arm_ab_20261125_summary.json`。

### no-2D 单卡 12e AP screen（2026-11-25，GPU6 UUID，已停）

- [x] 候选快照 `/data/lurui/source/r4det_e271dbe_writeback_20261113_no2d_20261125`；
  仅移除 `img_rpn_head/img_roi_head`，其余继承 writeback concat。
- [x] GPU6 UUID 短测：repeat median 0.9119 vs baseline 0.9603 s/iter（−5.04%）；
  peak allocated 16.6588 vs 16.7680 GiB（−0.109 GiB）；参数 95.245851M→78.110963M。
- [x] 22:14:52 UTC+8 发射 12e；ep1[100] 1.622 s/iter、17544 MiB、无 NaN。
- [x] 用户指出完整 12e 无同制程对照，23:2x UTC+8 按 GPU6 UUID 掐停；停在 ep1、无 val，
  不进入 AP 排名。后续改为 sgcbv1 18e 基座。

### sgcbv1 激进提速 18e（2026-11-25，GPU6 UUID）

- [x] 在 sgcbv1 快照实现 deferred no-2D（1387 共享键初始化零漂移）、RSSM `h_dim`、
  SGCB `sample_norecompute` 补传；融合采样试验开关默认关闭。
- [x] GPU6 UUID 短测：h/z64 + 免重算 repeat median 1.1397 vs baseline 1.5449 s/iter
  （**−26.23%**）；peak allocated 17302.0 vs 20375.3 MiB（**−3.00GiB**），reserved
  **−2.36GiB**；参数 112.086955M→85.911363M。
- [x] 23:32 UTC+8 发射 18e：work-dir
  `/data/lurui/work_dirs/sgcbv1_hz64_speed18e_gpu6_seed0_20261125`，launcher pgid 1767707；
  18e cosine、bs2×GA6、KL0–8、deterministic/anomaly-off、checkpoint interval4。
- [x] 证据：`docs/evidence/sgcb_aggressive_20261125/summary.json`；完整记录 §246/§250.2。
- [x] 中期（2026-11-27 22:15 UTC+8）：ep14 本臂 Peak-3 43.9295、Best 44.0699@ep12（中期节的跨卡差值与「13.94% 提速」按规则降为混杂背景，见 §246.6 勘误）。
- [x] 最终冻结（2026-11-28）：本臂 Peak-3 **44.0860（ep16/12/18）**、Best **44.1914@ep16**、ep12–16 43.8618/43.9932、s/iter 1.8388；同卡证据仅短测 −26.23%/−3.00GiB。**AP 效果与长测提速均不可归因（无同卡同协议 sgcbv1 基线），h/z64 keep/drop 悬置**；详见 §246.6。

### GPU6 干净对照臂发射（2026-11-28，§255）

- [x] 立项与惯例核对：det=True 223 vs det=False 28 目录；gpu1base/laca_sgcb_3card
  为掉队例外；§221 SGCB 三卡判决补跨 det 勘误。
- [x] 发射：`gpu6base-det.service`（UUID 锁 GPU6、det=True、fresh、seed0、GA6 单卡
  18e），验收全项 PASS（receipt/cgroup/UUID/首迭代）。
- [ ] 18e 完成后按 §255.4 判读：Peak-3 vs DVC 44.5981 / writeback 43.2335，
  关闭两条悬案；DVC 若 0~+0.30 议 ep16-18 resume 补完。
- [ ] （移交）EID/G0 线另一会话；SCQR-E（GPU5）/SGCB-Q（GPU7）在跑；GPU4 空闲
  可选发 EID 的同款 det=True 对照臂（未与用户确认，不自动发射）。

### DPx post-NMS 决策点头训练线（2026-12-01/02，§262）

- [x] 缓存修复：trainfix dump 5706 帧 test-pipeline 重 dump，健康复核通过（max-iou median 0.9005）。
- [x] 探索矩阵 21 配置 + 漏斗 + 冠军 val 双臂 eval：**screen FAIL**（配对 Δ −0.085 vs 主门 +1.0）；
  三判死门均未触发（模块未证伪，被证伪的是 sqrt(s·q) 部署融合形态）；radar_occ 零贡献。
- [ ] 待用户裁决：Head-Q 单臂 / Head-G 单臂分离配对消融（缓存就绪，纯 CPU）；
  dump lineage 差异调查（dump actual 43.78 vs anatomy 42.55 同 checkpoint 不同源）。
- [x] DKP resume 终值 §261：Peak-3 45.9318（ep14/15/18），家族最优（SGCB-Q 40.94 < BASQ 45.18 < DKP 45.93）。
- [x] 单臂分离配对消融完成（§263）：Head-G 单臂 val +0.31（Car +1.21/Cyc +0.86，可迁移）；Head-Q sqrt(s·q) 单臂 val −0.43（损耗源）；screen 的 +1.4 为两臂正向交互。
- [x] DPx v2 预登记草稿：`docs/evidence/r2_dpx_v2_prereg_20261202.json`（DRAFT，待冻结）。
- [ ] 待用户裁决：v2 四个 open points（抖动 leak 范围 / q-reNMS 解锁 / fallback producer dump 条件 / 融合臂先验确认）；抖动网格 superset dump 上 GPU7（磁盘已核：/data 余 54G，可先清 5.5G 无效旧缓存）。
- [x] 抖动 superset dump 完成(5706/5706,四档单调降,unit 干净退出)。
- [x] v2 screen 完成(§264):13 臂全负,冠军 val 配对 −1.25 FAIL;q-reNMS 死刑、类门控空选;
  代理 +6.24 未迁移。**"q 逐框重打分作为部署融合"形态两轮证伪,冻结**。
- [ ] 待用户裁决:① Head-G refine(+0.31)是否值得接入整体 18e 训练;② DPx Q 线冻结转机制章确认;
  ③ fallback producer 重 dump 不再启用(预登记条款)。
- [x] DKP-det 干净对照发射(GPU7,§265):唯一变量 --deterministic,config sha 逐字一致,验收全 PASS,ETA ~3.5 天。
- [x] 发现原始 DKP 协议混合(ep7-15 det 进程),§261 表述勘误已记 §265;Peak-3 曲线 kernel 口径不一致。
- [ ] DKP-det 完成后按 §265 判读预记结算;Head-G 集成 / SGCB 摘除臂(A−B 裁决)预登记待用户裁决。

### 状态塑造目标挖掘(2026-12-05 立项,与 fw 线协调中)

- [ ] **背景**:§272-275 证明状态读出全矩阵 NO-GO,唯一活路 = 损失通道(需求塑造);
  future_write(+0.87)是范例。范式 = 把检测器失败模式翻译成状态上的训练损失(延迟信用)。
- [ ] **候选目标清单 v0**(待文献/代码/历史证据审查后定稿):
  ① 预期存在性面向漏检对象(recall 16-38%,最大桶;难例层唯一正读数 +0.015);
  ② NMS 误杀/保留预期(排序 oracle +8.93 前置化);
  ③ 候选几何将卡阈值下(几何 oracle 难例部分);
  ④ 时序一致性/轨迹连续(未量化,风险最高)。
- [ ] **纪律**:每个目标先做状态可学习性探针(现成 dump 半天级)再立项;与 fw 线会话对齐
  所有权与 GPU5/7 分工;设计未经探针验证不得进预登记(2026-12-05 制度)。
- [x] **状态塑造目标定稿清单(2026-12-05 三源审查定稿,代理报告全文见会话记录)**:
  成功五要素(标签锚未来帧/对象级稀疏/类平衡 BCE clamp/严格梯度契约/标签可学性先行)与
  失败三公共结构(当前帧语义塌缩/语义低于 BEV 分辨率/读出端消费)为判据底座。
  - **GO-1 预期存在性分层/去噪/horizon**(recall 桶)→ fw 线(v2 判读后第二波;①去噪已在 v2ac);
  - **GO-2 未来质量/排序预期写入**(ranking +8.93 前置化;新标签包;推理期零消费)→ **GPU7 新臂首选**,
    与 fw 线零冲突;探针:标签普查(歧义带 <40% 门)+ shaped/unshaped 双 dump 可学性(f_cur 对照);
  - **GO-3 几何阈值预期(分类版,禁回归版)** → fw 线 v2c 失败时替补;
  - **HOLD-4 轨迹连续**(两次踩雷区,解锁条件已列)。
  覆盖:recall/ranking/geometry 三桶全有候选;明示不补:协同 +28.2(留交互消融)、Ped FP 尾部(传感器/标注上限,写边界声明)。
- [ ] 下一步:GO-2 廉价探针(半天 CPU,现成 dump)→ 过门后预登记 → GPU7 发射;同时知会 fw 线议题包。
- [x] GO-2 探针判死(§276):四门全败,f_cur 饱和(AUC 0.95,shaped 增量 +0.003);"当前帧语义塌缩"第三次复现;ranking 桶经状态塑造捕获路径大概率不存在。
- [ ] GO-2 残值:margin/soft 重设需先过"f_cur 不可导出性"第一道门(先验低,不主动排);ranking 变体未测但归因大概率迁移。
- [ ] **状态塑造主线收敛到 GO-1(future-existence 家族,唯一不可由当前帧导出的目标族)**——与 fw 线对齐议题包待发(GO-1②③编排/GO-3 替补/成果互认)。

### C3 radar 局部区域早期编码(GPU7,2026-12-05 立项发射,§278 决议/§279 登记)

- [x] 预登记 d7bf37e + 实现 882d0d7(6 单测)+ 规则 11 快照 r4det_c3_20261205。
- [x] smoke 7 轮排障全过(证据 4960044):CPU 全前向不可行(上游 DFA3D 无 CPU 分支)→ GPU7 真跑;GPU atomicAdd 位非确定 → "init 恒等"契约改同模型噪声底对照(排序分数差 2.2e-7 级);delta 实帧精确零、梯度可达、非零路径活跃。
- [x] 保护性发射 §279:c3-gpu7.service 五项验收全过,--deterministic --seed 0,18e,overhead +0.77%(门 ≤10% PASS),ETA ~3.5 天,Peak-3 主判据对照 DKP-det 45.0699。
- [ ] C3 训练期:ep12-16 稳定性体检、逐类别拆解(Ped/Cyc 重点);完成后按 §279 判定计划结算。
- [ ] C11 ECE 校准探针(CPU,DKP-det ep18 重前向 + DFA3D CPU shim;主线程接管中,代理死于 key 12h 预算)→ 结论决定预登记。
- [ ] C4 学习式 radar 采样 P0 探针(CPU,固定 pillarization 信息余量)→ C11 后。
- [ ] fw 线议题包待发:horizon GO(§277)/白区 C1-C12/GPU5 归属(horizon 臂对照链在 fw 线)。
- [x] C4 P0 完成(§280):NO-GO——亚柱偏移均匀/池化方差损失可忽略/29.7% GT 零回波(传感器级 recall 天花板);C4 从白区清单划去。
- [x] C11 ECE 完成(§280):纯校准臂 NO-GO(欠置信单调,重校准保排序 → AP 零增益);**机制重定位**:score→IoU 排序不足(IoU@100 oracle gap +0.186 两臂一致,0/157 帧 score 更优)→ 新入口 "IoU/quality 重排线",先决探针 = IoU 可预测性 R²(现成 scd dump,零成本)。
- [ ] 探针 dump 语义教训入账:scd dump 的 anchor_cls 是类别索引非分数;后续"现成 dump"探针先核字段语义。

### IoU/quality 重排线(§281 GO-带缺口,2026-12-06)

- [x] IoU 可预测性探针(§281):BEV 特征质量 R² 0.81/capture 0.87(双臂一致),geometry 单独部署池负 capture,状态零增量(第 4 次复现);预注册门通过。
- [ ] **最终门(待卡)**:有界 GPU dump——部署池候选的 BEV 特征+精修框+score 同框落盘(~40min),验证部署池×精修口径×特征 capture;过门后预登记重排臂(单变量 vs DKP-det)。
- [ ] 臂设计要点:头挂 BEV 特征(a3 粒度)、目标=精修后同类 IoU、Ped 单列、零状态通道。
- [x] §281.1 历史对照补记:重排/质量线五次近亲(legacy 重排/§171 Q integration/§181 detached/§199 conv_iou 融合/DPx q 重打分)全负或未保留;§281 GO 收窄为信号层诊断;最终 GPU dump 门升级为"在 dump 上训实际小头+测部署池 capture",capture<0.40 判死重排线;消费形态禁用 sqrt(s·q)/score 加法/rescore 三个已证伪族。

### n3v3 终态探针排查（§287，2026-12-06，GPU6 只读完成）

- [x] 工具债修复（probe_fw_v1_autopsy 同族崩溃路径补齐 + ep8/v2ac ep18 双回放验证）。
- [x] P1n3 纵向头健康：ep8 0.8591 / ep14 0.8711 / ep18 0.8651——头全程健康（≥0.85），"晚期头退化"证伪。
- [x] G5-analog 因果门：ep14 ratio 1.99 → ep18 2.41——头未走捷径且判别力增强；附带供给端事实：clean base 写目标 87% 单类全正（负例供给极稀）。
- [x] 梯度干扰探针（n3v3+fwv1 × ep14/18）：cos(g_det,g_write) 全部 ≈0（正交非负对抗），|g_w|/|g_d|≈1/13~1/17，backbone 逃逸控制全净，两基座无差异——梯度干扰假设证伪。
- [x] BEV 状态质量读出（n3v3 vs det ep18）：t_prox_all R² Δ−0.010、h 振幅 −6.6%——无显著状态损伤；−5~7% 振幅漂移是 BN 轮换污染的唯一指纹（未因果闭合）。
- [x] 归因综合：四损伤通道全阴性；残留 = 基座依赖（唯一多臂支持）+ BN 轮换污染（唯一实测痕迹）+ Adam 正交小梯度注入（量级存疑）。结论：clean base 上 −2.08 非"部件损坏"，是"供给稀 + 缺消费结构"的全链不成立。
- [ ] GPU6 用途决策（待主线程）：①首选 sgcbv1/sgcb 同卡 det 基线（§246.6 悬置，基座依赖必要证据）；②次选 BN 轮换单变量闭合臂（n3v3+移植 h2 G4 snapshot/restore，回 45.9 则坐实 BN 通道）；③不建议再开标签/去噪变体臂。
- [ ] v2a-only 拆臂（GPU5，待空闲）：与 §287 结论正交，拆 v2ac 判负归因。
- [x] n3v4 BN 轮换闭合（§288，2026-12-06）：穷尽审计确认泄漏（4 BN 模块×3 字段，24/24 写窗口，零损失批同样轮换；W2 干净）→ 主仓修复 commit 8d00793（_forward_future_write 对象交换状态中性化）→ 复审+穷尽 G4 全零漂移 → v2 验收全过（parity 1329 张量全等/ep8 ckpt 零缺键/smoke G1-G8/配置逐字节一致）。**按用户指令暂不发射**（ep8 续跑口径待主线程与用户讨论）。
- [x] h2 跨臂耦合审计（§288）：h2 快照骨架同泄漏（同 12 buffer 清单，12/12 窗口）；h2 本体未触碰；处置两选项（resume 同步修复 vs 带缺陷跑完）事实清单已列 §288，待用户决策。
- [ ] GPU6 用途决策（待主线程，更新）：n3v4 修复已就绪未发射；①sgcbv1/sgcb 同卡 det 基线仍为首选建议；②n3v4 ep8 续跑臂发射参数待讨论后重定；③h2 处置（选项 A resume 同步修复 / 选项 B 跑完后 h2v2 闭合臂）待用户决策。
- [x] §290 C3 ep18 权重截断判定 + 合规 resume 发射(从 ep17 续,~4.7h 含 val);restart-from-scratch 坑入账(训练 unit 必须带条件 resume 或收紧 StartLimit)。
- [ ] C3 最终结算(等 ep18 val):Peak-3 当前 45.0752(ep12/15/13) vs 尺 45.0699 打平;ep18 出数后逐类别拆解 + 判定。
- [x] §293 C3 交接包排查收官:Peak-3 勘误(45.0752,交接包漏 ep12);模块"在做事"三层实锤(权重/物质性 8.5%/类别效应);**立项前提结构性证伪**(radar=0 pillar 不进编码器,帮 Ped 构造上不可能);写入近均匀弱密度调制(spearman 0.25)。
- [ ] C3 家族建议关闭(用户裁决中):追 density-gated 变体需新预登记+新前提,预期净收益小;GPU7 优先重排线 dump 最终门。

### n3v4 提升空间取证收官（§296，2026-12-09，GPU6 只读完成）

- [x] P-E 天花板定价：Cyc+Truck 全追平 +1.40→46.08（散布 ~1.4 警告）；逐类 Peak-3 分解 Cyc −4.36 承载 80%。
- [x] P-A/B/C 逐类取证（4 capture align_bad=0）：匹配噪声/头信号/逐类塑形量三层全证伪；目标侧修复全部关闭（与 §287"不开标签/去噪变体"互洽）。
- [x] 幸存归因 = 基座交互（write 正交小梯度塑形的类不对称效应；§293 radar-rich 敏感性 + §295.1 振幅通道三角互洽）。
- [ ] **n3v5 dead-write 归因臂（待主线程裁决）**：n3v4 + write 读出 detach 单变量；回 45.9 = 塑形载体坐实（写线净值判负）；仍 44.5 = 结构载体。预注册要点见 §296。
- [ ] sgcbv1/sgcb 同卡 det 基线（§246.6 悬置，优先级不变）。

### 泛化间隙 + 几何逐项 oracle（§313，2026-12-12，GPU0-3 只读完成）

- [x] **train split AP vs 配对 val AP**（§313）：trunk ep13 训练集 77.11 / 验证集 46.82（+30.29）；裸基线 ep18 84.64 / 45.59（+39.05）；四类间隙 +15~+65，Truck 训练集 97.4/97.3 → 家族卡在 46 是过拟合，不是表达能力（"裸基线"=gpu6base_det 含 RSSM，gap 对比只豁免 LACA/SGCB/DKP/fw；RSSM 是否贡献过拟合未裁决，详见 §313 口径勘误）（"锚框盖不住长挂车"不是 val 38 的原因）。val 重评与训练日志差 +0.09/+0.37，评测链路可信。
- [x] **几何逐项 oracle**（trunk ep13 val，actual 46.8185 与官方逐位一致）：near 全属性 +4.448（=51.27 上界）；Car near(586) 主因 x 纵向中心（near_xy +6.43，转 457/586）；Truck near(331) 主因车长（near_size +5.57，l 中位误差 3.28 m）；yaw 非因素（+0.09）；Ped/Cyc 无肉。
- [x] 工具教训入档：离线评测必须先 `training_old_version.use_old_version()`（否则同一份结果 45.04 vs 46.82）；CPU numba IoU 核与 CUDA 核等价。工具 `tools/run_paired_eval_4card_20261212.sh`、`tools/geo_attr_oracle_20261212.py`；证据 `docs/evidence/generalization_gap_20261212/`。
- [ ] **下一批臂方向待用户裁决（面向泛化）**：①权重平均 + BN 重校准：**已做，双线关闭（§316/§316.1 验收）**——W1 平均无增益 46.2245 < ep13 46.73（§161 复现）；朴素 BN 重校准有害（W2 train-recal 14.2187 / W3 val-recal 1020 全量仍 25.4521，非分布而是 eval 前向 regime 失配）；**无训后白捡，A1+A4 收益须来自训练期机制本身**；②正则/增广/训练日程臂；③Ped 单列（far 246/999 + 孤立误检，几何与正则都不对症）。
- [x] **更正（§313.1）**：§313 工具教训②"CPU 移植 IoU 核与 CUDA 核等价"作废——只对真实检测框成立，对贴近 GT 的框给 0/越界值；oracle 臂一律用官方 CUDA 核（`tools/geo_attr_oracle_20261212.py`、`tools/track_consistency_oracle_20261212.py` 已默认 CUDA）。
- [ ] **旧记录存疑**：12-01 BASQ ep16 几何 oracle（geo_full +6.11 / geo_near +4.46 / rerank +28.20）是 CPU 核跑的，很可能被低估；原始 dump 已清理无法重评，引用须标注。
- [x] **时间一致性探针（§313.1，官方 CUDA 核，GT 参考臂 +4.448 逐位复现）**：Car 近失 x 误差是随时间变化的偏移（ICC 0.36），整条轨迹平均可拿 +1.81（GT 上限的 77%），现役 3 帧窗口只得 +0.54（23%）；Truck 车长是逐目标偏差（ICC 0.55，平均后仍 2.61 m），时间平均无效。
- [x] **轨迹平滑后处理判 NO-GO（§313.2，2026-12-12，零训练，参数预注册）**：预测框版居中 ±5/±10 帧 −0.63/−0.67、因果 −0.23/−0.26（Car 因果仅 +0.06/+0.08，Ped −0.7~−1.7）；预注册门（居中 ±10 ≥ +0.5）未过，线关闭。原因：后 NMS 每帧 ~300 框、近重复极多（284 对/帧）、轨迹中位长度 1，oracle 的"整条轨迹平均"不存在；模型级读出聚合预期同步打折，立项前需自己的机制探针。
- [x] **EMA 臂已发射（§314，2026-12-12，GPU6，unit ema-gpu6，ETA ~12-15 午）**：配对设计修订入档——对照 = 从本臂 checkpoint 的 ema_* buffers 提取的同 run raw 权重（严格同轨迹配对），trunk 曲线降为次级参照；门：EMA ≥ raw+0.5 成立 / ≥ raw 无害 / < raw−0.5 判负。预注册 docs/ema_prereg_20261212.md（含 §6 修订）。
- [ ] **过拟合对策臂，待用户裁决发哪几条**：②GridMask（`use_grid_mask=False` 现关）③加强增广（现无颜色扰动，缩放 0.95–1.05）④序列倒放 ⑤加长时序窗口（3 → 8+，先冒烟；预期按 GT 上界打折）。每臂附训练集 AP 作机制读数；EMA 成立则后续臂默认带 EMAHook。
- [x] **val 逐段 AP（§313.3，2026-12-12，只读）**：11 段 Overall 16~44（段间 ±14 ≫ 重跑散布 1.4）；Ped 仅 5 段有真值且 4 段 AP<6（29 分几乎全来自 seq10=74.0）；Truck 有真值 7 段中 3 段 ≤12.8；裸基线逐段模式几乎相同 → 类是场景级集中，逐 epoch 抖动 = 少数场景阈值边缘框翻转；**今后臂判定必须带逐段账**。Ped = 按场景整体失效，单列线确认。
- [x] **官方 R4Det 同口径锚已查明（2026-12-17，替换旧"数字未知"；源 lit 卡 `docs/lit/02_radar_camera_temporal.md:543`，arXiv 2603.11566 CVPR2026）**：论文 Table 4 TJ4D **val** 3D mAP 阶梯 = baseline(无时序) 39.86 → +PDF 41.41 → +DGTF(官方 GRU) 44.86 → +IGDR(完整) **47.29**。**评测口径已确认与本项目一致 = IoU 0.5/0.25**（TJ4D 约定，即本仓库 `mmdet3d/core/evaluation/kitti_utils/eval.py:707` `lap1=0.5/lap2=0.25`；被注释掉的 0.7/0.5 才是 KITTI 标准）——**撤回此前会话一度误判的"论文用 KITTI 0.7/0.5 / test mAP 与本项目不可比（口径陷阱）"，该说法错，split(val)与 IoU 阈均一致**。⇒ 我们 trunk val Overall_3D_moderate 45.97 **贴官方满配 47.29（差 −1.32，落在重跑散布 ~1.4 带内）**，**不是复现缺口**；**~46–47 = 内在天花板（官方满配也就 47.29）**，"冲 50" = 超官方 ~3 分，与 §194 matched GRU≈RSSM(+0.18 噪声) 同向。**残留两点未严格对齐**：① 聚合口径（论文 moderate 为累计 0–70 m / 类均值，与本项目 Overall=mean(Car_st,Truck_st,Ped_lo,Cyc_lo) 是否逐位同，另见 §1813 注）；② 架构/协议混杂（trunk = 18e/eff12/lr2e-4 + RSSM+LACA/SGCB/DKP/fw；官方 = 两阶段 15+15=30e/global batch 32/lr4e-4 cosine + PDF+DGTF+IGDR）→ 故 −1.32 **不是单变量差**。**对增广/正则候选（GridMask/加强增广，见上条 L2490）的含义**：官方满配含自身几何增广也只 47.29 → 正则破墙 upside 有限，且官方刻意不用 GridMask（纯相机技巧/伤小目标）；候选降级为廉价投机探针，不再是"墙的正解方向"。
- [x] **BEV 背景扰动探针（§315，2026-12-12，GPU0-3，零训练）**：swap 置换敏感性 train −32.77 ≫ val −18.52（预注册判据成立，背景记忆方向不降级）；zero 背景 val +2.74（11/11 段 ≥0）、train +1.14 → 背景内容两 split 上都是净负资产，**背景置零/dropout 增广升级为过拟合对症候选臂**（swap 形态作增广太狠）；fgzero 对照 val −33.06 证通道有效；单卡恒等 run 与四卡干净值差 +0.03/+0.04（口径旁证）。产物 `/data/lurui/work_dirs/generalization_gap_20261212/bgp_*`。
- [ ] **增广臂预注册已冻结（`docs/aug_prereg_20261212.md`，2026-12-12，待用户批准实现与发射）**：三臂单变量，基座 = trunk n3pkg。A1 BG-Drop = 头主通道输入的背景格子以 p=0.5 置零（单值不扫档，原"0.5/1.0 两档"作废；打 §315 背景记忆）→ GPU6 同卡干净对照；A2 GT-DB 采样 + ObjectNoise、A3 CBGS 等长重采样 + 雷达丢点 q=0.15 → GPU5/7 先发，结论标跨卡混杂参照。**中段读数预注册**：ep10 末取 ep8–10 均值对照 trunk 44.92，低 2 分以上且无上升趋势才止损，其余跑完 18 轮；正式判定 = Peak-3 对照 45.9742 的 ±2.0。发射前须过冒烟门与磁盘门（三臂并行约 59 GB，现可用 57 GB，A3 等 A2 中段读数）。距离辅助监督方案作废（模型已内置深度监督）。
- [ ] **图像大分辨率配方臂（候选，排队在 A1-A3 增广臂之后，触发条件 = 增广臂 + ema/fwbptt2/fwv2abd2 主线结算确认后）**：旋钮 = `ImageAug3D2` 的 `final_dim`/`final_dim_test`（现役 480×640；原图 1280×960，现值仅 1/4 像素，上探是真下采样空间）。**显存账（12-13 已核）**：img backbone+neck 冻结（`freeze_images=True`，参数梯度+反向激活均省）⇒ 涨幅主要来自三处 ∝ 像素数的训练端——depth_net（`freeze_depths=False`）、LSS frustum 物化（D×H′×W′×C，最大单项）、FPN 末端特征；608×800（1.6×）粗估 +1-3G 可试，原生 960×1280（4×）frustum 项危险（需降 depth bins 或减 batch）。**发射前置门**：50-iter GPU smoke 实测峰值显存；配套复核 `resize_lim`（现值配套 480×640 调的），`DownsampleDepthMap target_shape` 独立于图像分辨率不动；单变量纪律 = 只改 final_dim 两键 + resize_lim，冒烟不过则 samples_per_gpu 降 1 + cumulative_iters 翻倍保有效 batch。
- [ ] **RSSM 原生稠密预训练臂（§327，2026-12-16 立项，待用户批准发射）**：消费探针绿灯（§326）后立项。规格 `docs/rssm_pretrain_arm_spec.md`（自包含可派发）；Stage A 配置已落盘 `configs/r4det/TJ4D-R4Det_rssmpretrain_stageA_dense_2e.py`；Phase 0 CPU 可行性 ALL_PASS（官方第2层制度实读一致 / model dict 与 trunk 只差 box 一键 / 加载账 GRU27+rssm0 与 trunk 同 / sgcb 在框门内=预期关闭 / Stage A val 已禁用防 KITTI eval 崩）。待办：Phase 1 单 batch GPU smoke（待卡）→ Phase 2/3 发射（需用户显式批准，GPU6，~3 天）。对照 trunk Peak-3 45.9742 ±2.0 预注册。

- [x] **Stage A balance8 诊断与 h-only aux 修复筛选（§394，12-24 06:00–07:45 UTC / 14:00–15:45 UTC+8，GPU5/GPU7）**：StageB balance8-init 500-iter 消费诊断健康（decay500 clamp0、history_gate active .487/sat 1e-4、aligned-prior residual active .996；step500 det grad history_gate .263、prior_readout 13.0、aligned_prior_readout .0705、prior_mu .0711=10.5×KL；branch-off L_det_box −0.36%/+4.59% 混合）。历史帧监督探针确认 2 帧 post/prior/KL+frame1 forecast 梯度真实回传，非欠监督；根因是 `use_prev_z=True` 使 forecast 群梯度从 transition .042→.014、encoder .066→.221。h-only occupancy aux（weight .5，独立 `occ_pred_honly_head`，500-iter short 1173s/finite/clamp0）虽把 forecast→transition 补回 .0738 vs .0714，但 512-sample latent probes 与 H1/H2 open-loop 全面回退（post_hz clip .921→.893、post_z .909→.879、post_h .698→.626；forecast IoU .295→.268；enter recall .388→.196、persist .816→.638；H1 prior decoder occ IoU .093 vs .268），判定失败、不做 3ep，aux 代码已回退（证据保留 `/data/lurui/work_dirs/stageA_v5d_AB_split_balance8_honlyaux_calib_20261224/`）。balance8 仍为 StageA 候选；下一步应做 StageB AP 对比（balance8-init vs AB-init）或修 StageB prior_logstd/readout；P4 无效历史 mask 低优先。GPU6/7 未触碰，GPU5 已释放。

### 未开采的过拟合治疗候选 + 三个 gate 探针（2026-12-16 晚，会话盘点，均待批）

**2.6 天级候选臂（排在增广族结算后，需单独立项）**：
- [ ] **SWA 正宗版**：LR 循环重启 + 循环末快照 + 平均 + BN 重校准——W 线（离散终点平均）死因的文献正解，权重平均家族唯一未试物种；成本 ~2.6 天
- [ ] **自蒸馏 mean-teacher**：EMA 权重当 teacher、raw 当 student 加一致性损失——平滑进梯度而非只进 eval，EMA 基础设施现成；~2.6 天 + 几小时 hook
- [ ] **免费冻结嵌入表**：§317 V3 探针 ≈0（练了没长进），冻结零能力损失砍容量；验证需 18e 臂或搭车（搭车污染单变量须注明）

**gate 探针（只读，先问方向再花臂钱）**：
- [ ] **α 插值扫描**（四卡 ~1.5h / 单卡 ~4.5h）：W'=(1−α)W+α·W_init 逐模块扫 val 响应，先升后降=装记忆容量→LoRA 挂载裁决；§317 非破坏性工具缺口
- [ ] **外观压力扫描**（四卡 ~1-1.5h）：val 遮挡/调暗/色偏 AP 敏感度——gate GridMask/颜色/scale 整个增广加强族
- [x] **亮度-AP 相关（§357，2026-12-18，CPU 只读 46.6s 完成）**：val 逐段 AP（§313.3 trunks/base）× 段均图像亮度，11 段 n=11，**dark-img 门 FAIL/关闭**——trunk Overall rho −0.009/p=0.98、Car −0.164/p=0.63，base Overall −0.218/p=0.52、Car −0.264/p=0.43，全部 |rho|≤0.26 且若偏也偏负；中位切分低/高亮度 Overall 29.11 vs 30.96（trunk）、29.87 vs 30.43（base）；不立项 img_backbone 解冻。证据 `docs/evidence/brightness_ap_20261218/`、`tools/probe_brightness_ap_20261218.py`。

**EMA 双动量升级（近零成本，下个带 hook 臂默认）**：0.0002+0.001 双 EMA 并行维护，收官三评取 max——修 §327 定位的尾段滞后缺陷（ep18 raw 反超 −0.70 机制）。
- [x] **RSSM 预测式预训练首轮已收尾/被后续版本取代（§329/§330，12-17 发射）**：Stage A → static-copy 门 → Stage B 的自动链已完成历史周期；首轮 v1 平台及 KL clamp 问题已由 §358–§376 的 v4/v5/v5b/v5c/v5d 以及当前 balance8 主线取代，不再作为在跑任务；自动化监控只保留当前 §376 balance8 验收队列。Peak-3 对照基线仍为 trunk 45.9742。
- [x] **RSSM 逐 loss 梯度归属探针（§340，2026-12-17，GPU5，训练态只读完成）**：trunk ep13 `L_det` transition/out_proj=0.841、prior=0（恒零，仅帧内 h_t→posterior 路径、bptt0 无跨帧信用）；KL 被 per-element free-nats 截掉 99.91%/99.20% 元素，prior_mu 仅剩 raw 0.83%/1.69% 梯度；Stage A ep1 `L_forecast` 训 transition 0.0241 但不碰 prior，`L_post_recon` 主锚 posterior/encoder（transition 小 17×），全体 prior 仅 KL 尾部。证据 `docs/evidence/rssm_grad_attribution_20261217/`；工具 `tools/probe_rssm_grad_attribution_20261217.py`；GPU5 已释放。

- [x] **Step-0 RSSM 输入契约 + 历史依赖基线（§341，2026-12-17，GPU5，只读完成）**：24 val 样本 `O=B+S` 校验通过；`||S||/||B||` 中位 7.102、cos(S,B) 0.045、S 正交残差 0.999，B 通道共模 0.893/rank1 0.929 vs S spatial-DC 0.500/channel-common 0.00115，证实无配平 B-only 不可作状态内容 ablation。normal_repeat 全 delta=0；reset/transplant head-input rel-L2 0.667/0.232、pred abs score-sum delta 3.851/7.034（子集非全 val AP）；全 val 仍引 §326 A/B/B′ 46.6452/35.3343/1.9751。证据 `docs/evidence/rssm_input_contract_20261217/`；工具 `tools/probe_rssm_input_contract_20261217.py`；GPU5 已释放。

- [x] **P0 history-only RSSM 短探针（§344，2026-12-17，GPU5，只读完成）**：strict 原型 `S_hist=output_proj(prior_mu(transition(z_prev,h_prev)))`（identity，无当前 feat）。P0-1：current_feat_perturb 普通 B 变化修 1.378 rel-L2 而 S_hist 8/8 rel-L2=0（无泄漏 PASS），normal_repeat rel=0；reset/transplant S_hist rel-L2 2.771/0.734。P0-3：aux 梯度到 prior_mu/transition/output_proj（norm 40/65/57 等），encoder/posterior/align/prior_logstd 全 0（图路径 PASS；dummy 目标非目标质量证据）。P0-4：`||S_hist||/||B||` 中位 9.658、cos 0.018、chan RMS 8.26×；需独立归一化。next: P0-2 对象级目标历史增量探针。证据 `docs/evidence/history_only_p0_20261217/`；GPU5 已释放。

- [x] **A1+A4 合并臂收官 + ep15 机制验尸（§354/§356，2026-12-18，GPU7，只读完成）**：AP 判负（Peak-3 40.01，15/18）。BGP ep15 与 ep10 一致：clean 40.14 / zero 43.89（+3.75，+9.34%；ep10 +9.37%）/ swap 23.69（保留率 0.5903；ep10 0.5902，trunk +5.76%/0.604）→ **A1 压背景记忆机制否证**。train-AP 配对：a1a4 ep15 67.92 vs dkpdet ep15 79.32（Δ −11.40）；逐类 Δ：Car −7.25 / Ped −13.22 / Cyc −21.71 / Truck −2.14（集中在稀疏类，与 A4 包改变训练分布一致，合包不能归因 A1）；gap 33.98→27.94（−17.8%），val 39.98 vs 45.33/45.54（Δ −5.35/−5.57）。**增广族（A1/A4，A2/A3 未发射）收线**；后续如做须新立项/新预注册（单变量拆包或改目标），不沿用本臂。证据 `docs/evidence/bgp_a1a4_ep15_20261218/`、`docs/evidence/train_ap_signature_20261217/metrics_a15.json`；GPU7 已释放。

- [x] **StageB v4 strong 冒烟 + 拆分梯度归属 + strict history consumer + checkpoint（§361，2026-12-19，GPU7，只读完成）**：`configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_v4_strong_18e.py`（v4 ep2 初始化、future_write=None、bptt2、forecast/posterior aux、balanced no-free KL、box/SGCB 开、history_consumer 开、checkpoint=True）；1-batch smoke pre/post 均 finite（未加 checkpoint 时 peak 19.78→21.21 GiB；加 `_HistoryResidualCheckpoint` 后 bs2 post 19.78 GiB）；梯度拆分 pre `L_det_box` 对 prior_mu 严格 0，bs1 post（1 步 gate warmup）prior_mu=0.029709、transition=0.27896、gate=0.67191；bs2+checkpoint post `L_det_box` prior_mu=0.064046、transition=0.365992、gate=0.694502，peak 21.84 GiB 无 OOM（未加 checkpoint 时 bs2 per-term OOM 已记录）；current-feature swap max diff=0。证据 `docs/evidence/stageB_v4_consumer_20261219/`，工具 `tools/probe_stageB_v4_consumer_20261219.py`；未启动正式训练。

- [x] **StageB v4 ep3 梯度衰减探针（§367，2026-12-19，GPU5/7，只读完成，未正式跑）**：按 StageA v4 §359 做 200-step fixed-microbatch（bs2/accum1）base/KL2x/KL4x 三臂 + step0/100/200 8-batch core/后验四通道梯度探针；decay 非固定（detection g200/g0 .33–.39x，post_occ 11–20x，KL 4–6x）；KL4x 在 z/rcs/props/occ 控制、detection/KL ~8.4x（KL2x 15.2x、base 23.8x）上最佳，但 post_occ 仍漂移（step200 share 1.406 vs StageA 参考 .434）、KL share .758 偏高、vel .282 偏低；单 seed/200步/accum1/无 val AP，**不得据此称最终最优/不发射 18e**。证据 `docs/evidence/stageB_v4_decay_probe_20261219/REPORT.md`，原始 `/data/lurui/work_dirs/stageB_v4_decay_probe_20261219/`、`/dev/shm/stageB_decay_states/`；下一步保持 KL4x 做 posterior_occ 单变量控制/更长探针后再评审。

- [x] **Stage A v5d 三变体（A sample / B logstd-head / C std-calib）3ep 完成并验收（§369/§380，12-22 UTC，GPU1/2/3）**：A/B/C 均保存 `epoch_3.pth`；val3 rel gain A `.6719`/B `.6599`/C `.6733`，prior corr A `.8767`/B `.8580`/C `.8582`，C prior/post std `.9382/.9022` 偏低；AB（rel gain `.6801`、H1 rollout `.4101` 最优）被选作 StageA 首选。验收输出 `/data/lurui/work_dirs/stageA_v5d_acceptance_20261222/`，详见 §380。
- [x] **Stage A v5d-A 反复 OOM 修复与最终完成（§370/§380）**：A 在 epoch3 反复于 iter~220–250 OOM 后，经 env-gated `RSSM_EMPTY_CACHE_EVERY` 与显存配置修复、多轮重启，最终于 2026-12-22 07:10 UTC 保存 `epoch_3.pth` 完成；失败 PID/receipts 保留，最终验收 rel gain `.6719`、prior corr `.8767`。
- [ ] **Stage B PathB 止损 / PathC+IGDR GPU6（§371/§381/§383，12-23 17:58 UTC+8 更新）**：PathB 已停（ep12 iter350；Best `46.2019@ep9`、Peak-3 `45.5087`，ckpt ep9–11 保留）；PathC v5c 已结束（Best `48.8455@ep12`，终态 Peak-3 `48.4050`，ep18 `47.0017`）；PathC+IGDR active，val ep1..4 = `31.3273/36.1532/38.5908/42.1062`，ep5 已完成并保存 `epoch_5.pth`，ep6 进行中；期间 CUBLAS 错误后从 `latest.pth` 续训（epoch1 iter5706 / epoch4 iter22824），当前 NRestarts=0；allocator 消融去掉 `max_split_size_mb:512` 后 ep6 [50/100] time `2.741/2.610`（旧中位 2.854），memory `22192 MiB`，无 OOM，继续观察。
- [ ] **PathC v5c ep18 终态诊断（§384，12-23 20:00 UTC+8，GPU7 只读完成）**：`pathC_grad_ep18.json` / `pathC_branchoff_gate_ep18.json` 已产出；KL 份额继续衰减（prior_mu det/KL 51.8×、prior_logstd 仅 KL 梯度）、`aligned_prior_readout` 检测梯度近零、`history_gate` saturated ratio 6%→12–13%、branch-off 影响出现但符号不稳定；下一步等 balance8 验收后用最优 StageA 重跑同口径 8-batch 梯度审计，再决定 readout/prior_logstd 修复。
- [ ] **PathC v5c ep16 次优点诊断（§385，12-23，GPU7 只读完成）**：ep16 与 ep18 梯度/gate/branchoff 几乎同构（prior_mu det/KL 53.4× vs 51.8×、history_gate 残差/饱和近似相同），训练 loss 继续降但 val 48.32→47.00；ep9 后多峰更像余弦低 LR 平台波动/后拟合，而非第二机制阶段。结果在 `/data/lurui/work_dirs/stageB_diag_ep16_20261223/`。
- [x] **StageB v6 readout 3ep 已启动后因语义不一致止损（§386，12-23 23:08 UTC+8，GPU7）**：readout 死梯度与 prior_logstd 直接监督修复后，首次启动因 use_prior_sample 全 BEV 采样图 OOM；commit `46ec8ccea` 关闭 use_prior_sample、保留 use_logstd=True 后跑到 `Epoch[1][150/5706]`（首个有限迭代 `Epoch[1][50/5706]` time 2.587 s/iter、memory 22269 MiB）。随后确认关闭 use_prior_sample 改变 prior 重建采样语义且未重校权重，已停止 unit 并 reset-failed；无 epoch checkpoint，GPU7 释放。后续需用 checkpoint/重算恢复 use_prior_sample=True 并重做梯度校准后再发严格版本。
- [x] **StageB v6 prior occupancy checkpoint 显存修复（§387，12-23 23:21–23:26 UTC+8，GPU7）**：新增 `_PriorOccLogitsCheckpoint`（forward no_grad + backward 重算/RNG 恢复/BN clone swap），配置恢复 `use_prior_sample=True` 并启用 `prior_occ.checkpoint=True`；小分支 checkpoint 开关逐位等价（logits/loss/输入梯度/参数/BN/RNG 全 0 diff）；全模型 bs2 smoke 2 batches `all_iterations_ok=true`，backward peak `20.42/21.08 GiB`，prior_mu/prior_logstd/history_gate 梯度非零。证据 `docs/evidence/stageB_v6_ckpt_memory_20261223/`。
- [x] **StageB v6 恢复语义梯度校准（§388，12-23 16:05 UTC / 12-24 00:05 UTC+8，GPU7）**：500-iter decay（accum=6，peak `21.45 GiB`，finite、clamp0）+ step0/300/500 8-batch 梯度归因完成；step500 辅助/检测份额 transition `16.72%`、posterior_mu `18.82%`、posterior_logstd `10.31%`、encoder `16.52%`，`rssm_all` KL/det `2.05%`；prior_mu det/KL `12.6×`，prior_logstd 由 prior_recon 直接监督（`3.3×` KL），history_gate saturated `1.1e-4`。权重保持 `1.8/0.9/0.5 + KL 0.225/0.0225` 不变；证据 `docs/evidence/stageB_v6_calibration_20261223/`。
- [ ] **StageB v6 恢复语义正式 3ep（§389，12-24 00:28 UTC+8，GPU7，运行中）**：快照已同步到 `89487e15d5` 并通过 freshness；`stageB-v6-readout-gpu7.service` active/running，MainPID `900953`，NRestarts 0，work_dir `_r3`；首个有限迭代 `Epoch [1][50/5706]` time `2.581 s/iter`、memory `21910 MiB`，loss 全部有限。后续按 ep1/ep2 监测 KL/std、prior_readout/history_gate 与 val AP。
- [x] **GPU6 PathC+IGDR ep7 OOM 诊断与恢复（§390，12-24 00:26 UTC+8）**：16:26:45 UTC 于 ep7 iter≈2757 `loss.backward` OOM（tried 210 MiB，allocated 21.35 GiB / reserved 22.86 GiB / free 165.69 MiB）；因主仓新增 `a2c1a5e`、`b3af3bc` 未在旧快照 stale 豁免内，自动重启连续 6 次被 freshness guard 拦住后 failed。已加两个 `--allow-stale` 豁免并恢复 `max_split_size_mb:512`，从 `epoch_6.pth` 恢复，MainPID `913501` active/running；恢复后的 `Epoch[7][50/5706]` time `3.031 s/iter`、memory `22196 MiB`、loss finite、clamp0；ep7 前半段需重跑。
- [x] **Stage A v5d-AB-split balance8 ep3 验收（§391，12-23 23:07 UTC+8，GPU5）**：val3 forecast .0421（static .4283，90.2%）、occ IoU .4542、prior structure corr .8036/dead0/std .899/.953；8-batch gradient top-level shares KL 3.19/forecast 27.86/post 54.21/prior 8.68%，clamp0；rollout/within-window 已用物理 GPU5（`CVD=4`）补跑完成：h1 forecast IoU .4476、strict prior vel R² .7559（h2/h3 .630/.509 vs v5d-AB 负值），h1/h2 within-window open-loop 正常；详见 §391。
- [x] **GPU6 PathC+IGDR OOM checkpoint 修复（§392，12-24 03:17–03:34 UTC / 11:17–11:34 UTC+8，GPU6）**：commit `55960dfd5b` 给 mask head 与 BEVFormer encoder 逐层加 activation checkpoint，不再依赖 `max_split_size_mb` / `RSSM_EMPTY_CACHE_EVERY`；GPU6 bs2 smoke 峰值 `20.07 GiB`，从 `epoch_7.pth` 恢复；MainPID `1498136` active/running，iter50/100 `memory=20898/20903 MiB`、`time=2.588/2.507 s/iter`、loss finite、clamp0；快照同步豁免 `55960dfd` 已记录。

- [x] **文档审计补录：StageB v1 low-plateau 与 StageB history-only P0（§395，12-24 09:05 UTC+8，只读）**：补齐 `docs/evidence/stageB_v1_diagnosis_20261219/`（ep1–8 val 平台、ep8 权重漂移与单 batch 梯度）和 `docs/evidence/history_only_p0_stageB_20261218/`（StageB v1 ep2 strict history P0，8/16 样本指标与梯度门）；同时补齐 §391 balance8 rollout/within-window 已补跑结果及 v6 近期 workdir 索引。未改训练进程。
- [x] **Stage A balance8 P4 mask 修复与 P1/P3 修复筛选（§396，12-24 09:35–11:05 UTC / 17:35–19:05 UTC+8，GPU5）**：P4 invalid history mask 修复并验证通过（混合 batch 无效样本 history loss 独立性 max diff 1.34e-6；all-valid step0 与 baseline 一致；保留 `rssm_fusion.py` P4 与 `stageA_val_diag3.py` hist probe 跳过无效历史帧的修复，未 commit）。P3 prior-mu alignment（weight .2）500-iter 后 prior corr .7450→.6927、posterior/prior std 明显下降，拒绝并回退。P1 history-frame direct state aux（weight .25）500-iter 后 fixed val3 s512 hist_h clip .5794→.4270、post_hz clip .9211→.8693、forecast IoU .2949→.2190、H1 prior occ .268→.035，拒绝并回退。balance8 仍为 StageA 候选；GPU5 已释放，GPU6/7 在跑 unit 未触碰。证据目录：`stageA_v5d_balance8_p4_mask_test_20261224`、`stageA_v5d_balance8_p3_mualign_calib_20261224`、`stageA_v5d_balance8_p1_histaux_calib_20261224`。
- [x] **按用户要求停止 GPU7 StageB v6 readout resume（§397，12-24 11:18 UTC / 19:18 UTC+8，GPU7）**：`stageB-v6-readout-resume-gpu7.service` 已 stop，unit inactive/disabled、无进程；停止时 epoch5 iter300/5706，`latest.pth` 保留 `epoch_4.pth`（ep5 部分未落盘）；GPU7 释放为 1MiB/0%，GPU6 未触碰；释放 GPU7 用于后续 balance8-init 同卡 StageB 对照准备。

- [ ] **StageB balance8-init Max v2 prior_logstd hinge 正式 18e（§399，12-25 11:58 UTC / 19:58 UTC+8，GPU7，运行中）**：v2 snapshot + config `TJ4D-R4Det_rssmpretrain_stageB_v6_readout_balance8init_max_v2_18e.py`，prior raw hinge weight `0.02` target `+0.05`；两次 500-iter preflight 与 step500 gradprobe 已通过（raw mean `.383→.186`、prior_std `.968→.952`、reliability `.505→.520`；L_det prior_logstd grad `.00407`）。unit `stageB-v6-readout-balance8-max-v2-gpu7.service` MainPID `3798952` active/running，首个有限 `Epoch[1][50/5706]` time `2.705s`、memory `21043 MiB`；后续盯 ep1/ep2 prior_std>posterior、reliability、KL 与 val AP。

- [x] **StageA-Max (balance8 + H1 raw/feature + soft logstd) 3ep 验收与全套诊断（§400/§400.1，12-25 01:56–13:35 UTC / 09:56–21:35 UTC+8，GPU5）**：训练 `predpretrain_stageA_v5d_balance8_max_h1feat_ckpt_seed0_gpu5_20261225` 完成（receipt completed exit0，3ep ckpt 1.2G，finite/clamp0/peak20.35GiB）；验收 `stageA_v5d_balance8_max_h1feat_acceptance_20261225` 全套完成。修正 H1 leak probe 后复验（detached-state counterfactual + current-frame img perturbation，8/8 batch）：summary `38 PASS/1 WARN/0 FAIL/16 INFO`，原两个 FAIL 为 bptt2 历史帧共享参数梯度误判的假阳性；H1 raw/feat 的 encoder/posterior/align 梯度全为 0.0，raw loss 对当前帧图像扰动 abs_delta 0.0，核心 transition/prior/output_proj 梯度非零；唯一 WARN 为 `val3_hist_ok_fraction .9892`。核心结果：val3 forecast `.04198 vs .04210`、post IoU `.9389 vs .9328`、hist_h clip R² `.7612 vs .7499`、prior corr `.8201 vs .8036`、rollout h1/h2/h3 prior IoU `.4370/.3714/.3195 vs .3333/.2351/.1845`、within-window `.4089/.3604 vs .3228/.2326`；GPU5 已释放，GPU6/7 未触碰。
- [x] **StageB Max v3 三项修复 500-iter 预检与验证（§401，12-25 14:21–14:52 UTC / 22:21–22:52 UTC+8，GPU5）**：config `TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v3_18e.py`，从 StageA-Max ep3 初始化；probe/receipt 完整，step500 ckpt 1.1G、finite、clamp0、peak `21091 MiB`。iter450：history reliability mean `.5219`、`s_norm→s_evidence 5237→2689`、history gate active `.01963`/sat `.00013`/residual `850.27`；aligned gate active `.36841`/sat `.00079`；prior raw mean `.2594`、prior/post std `.944/.912`；readout cls capped `0`、bbox capped `.0002`（raw max `.538→.242`）。step500 consumer probe：swap 泄漏 `0.0`、`L_det` history_gate 梯度 `.03897`、prior_logstd `.005315`；scale0.5 vs 1.0 饱和 `.000684→.001449`；branch-off aligned 贡献 `L_det -0.0318`、history `-0.0020`（早期弱，需正式 run 盯）。未发正式 v3 18e；证据 workdir `stageB_v6_stageAmax_max_v3_preflight500_20261225/REPORT.md`。
- [x] **StageB Max v4 两项跟进修复 500-iter 预检与验证（§402，12-25 15:03–15:26 UTC / 23:03–23:26 UTC+8，GPU5）**：history gate 输入改为 history-only `s_norm`、reliability 只乘 residual；v4 config 将 prior hinge weight `.02→.04`。preflight completed exit0、step500 1.1G、finite/clamp0/peak `21080 MiB`；iter450 history active `.01963→.23126`、gate grad step500 `.03897→.10247`、branch-off history `L_det -0.00204→-0.00396`，swap 泄漏仍 `0.0`；prior raw `.2594→.2360`、raw>target `.538→.493`、prior/post std `.944/.912→.940/.917`（margin `.023`）。history 低活跃已实质修复；prior 未达 target `.05`、platform `.23–.24`，保留 `.04` 盯 margin（<~.015 回退 `.02`）。未发正式 v4 18e；证据 workdir `stageB_v6_stageAmax_max_v4_preflight500_20261225/REPORT.md`。
- [x] **StageB Max v5/v6 prior_logstd 根因试验（§403，12-25 15:42–16:34 UTC / 23:42–次日 00:34 UTC+8，GPU5）**：v5（严格上尾 + detach h_t）隔离成功但校准变弱（raw `.374`、tail `.770`、margin `.018`），拒绝；v6（严格上尾 + 共享 h_t）preflight completed exit0、step500 1.1G、finite/clamp0，raw `.260`、tail `.536`、prior/post `.948/.920`（margin `.0285`）、history active `.247`、aligned sat `.00074`、caps `0`/`1e-5`，swap leak `0`；L_calib 梯度到 prior_logstd/transition/encoder/posterior_mu。v6 保留为诚实根因版，但 raw 未到 `.05`，认定为目标契约/参数化问题，停止调 weight；其他修复审计未见失败掩盖。未发正式 v6 18e；证据 `stageB_v6_stageAmax_max_v6_preflight500_20261225/REPORT.md`。
- [x] **StageB Max v6 正式 18e 发射到 GPU5（§404，12-25 17:10 UTC / 次日 01:10 UTC+8）**：commit `0b57018d74d603fee5f84542b2d1497e9c1e02bb`；快照 `/data/lurui/source/r4det_stageB_v6_stageAmax_max_v6_20261225` fresh；unit `stageB-v6-readout-stageAmax-max-v6-gpu5.service` active/running、MainPID `19458`、NRestarts 0、cgroup 正确、receipt running；GPU5 23970 MiB/100%，首个有限迭代 iter50（17:13:28 UTC）、iter150 loss `3.0668`/clamp0/time `2.62 s/iter`；仅 checkpointing，无 allocator 三项/无 RSSM_EMPTY_CACHE_EVERY。早期 iter150 prior/post std `.9132/.9069`（margin `.0063`，需继续监控）；GPU6/GPU7 未触碰；记录见 `docs/training_runs_full.md` §404。
- [x] **StageB Max v6 权重审计（§405，12-26 04:29–04:37 UTC / 12:29–12:37 UTC+8，GPU6 只读）**：GPU6 PathC+IGDR 结束后对当前 StageB Max v6 `epoch_2.pth` 做 1+8-batch `probe_stageB_v2_grad_20261225.py`；`n_missing=0`、scanned16/skipped0、312.4s、peak 19.70GiB、all finite、clamp0、KL raw==eff .02828。aux/det（vs L_det_box，8b median）：transition 11.56%、posterior_mu 23.10%、posterior_logstd 19.31%、encoder 18.00%、history_gate 1.56%、prior_mu 20.40%、prior_logstd 27.33%、rssm_all 30.78%；KL/det 3.48%。prior_mu det/KL 11.1x、prior_logstd det .01448（KL 13.0x、prior_recon 5.1x）、calib .000723 且共享图 gradient .00406/.00371/.01172；prior_readout det 1.452、aligned_prior_readout .00445、history_gate .06523、active .744、prior_std .9325 > posterior .8957。**结论权重不变（1.8/.9/.5、KL .225/.0225、calib .04），不重启不热改**；次级发现 aligned_prior_gate saturated 从 ep1 .0007 升至 ep3 .852（ep2 探针 .7745），后续需关注，不在本次改动。证据 `stageB_v6_stageAmax_max_v6_weight_audit_20261226/REPORT.md`。
- [x] **StageB Max v9 SGCB logvar/DKP + prior_readout/history cell-RMS 修复 500-iter 预检（§408，12-26 10:09–10:32 UTC / 18:09–18:32 UTC+8，GPU6）**：`me_rssm/sgcb/sgcb_head.py` 移除 DKP 隐式 center/size clamp、logvar 退出回归 NLL 仅做 detached-target calibration；`prior_readout`/`history_consumer` 改 `cell_rms`，history 用有符号 tanh 零初始化门并删除 `nonneg_tanh`；preflight EXIT=0、finite、clamp0、step500 1.1G；iter490 logvar floor `0`、keypoint clip `0`、history active `.405`、sat `0`、residual norm `341.7`（v8 1034）；4-batch probe residual/ref `.094`、branch-off mean `-.00085`（2/4 负）、prior input RMS `.996`、IGDR support `.0164`（recall `.19–.68`/precision `.15–.35`，未盲目膨胀）。未发射 18e。证据 `docs/evidence/stageB_max_v9_rootfix_audit_20261226/REPORT.md`。
- [x] **StageB Max v9 step500 梯度审计（§409，12-26 11:18–11:26 UTC / 19:18–19:26 UTC+8，GPU6）**：8 batches finite，rssm_all aux/det 53.57%（v8 47.81%），prior_logstd 168.49%（v8 113.13%）、prior_mu 50.81%；prior_readout 7.61、sgcb_refiner 5.92、history_gate .0308、IGDR .7925（gamma .540/beta .579/gate .0135）均 alive；l r暂不改、IGDR 保持 1×，下一变量做单变量 loss weight 校准；无 val AP。证据 `docs/evidence/stageB_max_v9_weight_audit_20261226/REPORT.md`。
- [x] **StageB Max v9→v10/v11 梯度权重校准（§410，12-26 11:30–13:30 UTC / 19:30–21:30 UTC+8，GPU6）**：v10 prior_occ .25 趋势 56.4→53.1→72.3%（500 步总 aux 变差、det_head 26.66），拒绝；v11 forecast_occ 1.2 趋势 44.1→62.8→42.5%，500 步 det_head 29.44、rssm_all 1.788，prior/IGDR/history/SGCB 健康指标保留，选为最佳单变量；prior_logstd 161.8%/prior_mu 51.4% 仍高，未跑双变量组合；LR/IGDR lr 不变；配置 v11 已 parse，报告 `docs/evidence/stageB_max_weight_calibration_v9_v10_v11_20261226/REPORT.md`；无 val AP。
- [x] **StageB Max v11→v12/v13 prior 侧单变量校准（§411，12-26 13:36–15:02 UTC / 21:36–23:02 UTC+8，GPU6）**：基于 v11 只改 `prior_occ.loss_weight`；v12 .25 趋势 48.9→52.6→54.3%（prior_mu 41.8、prior_logstd 126.7），v13 .35 趋势 46.2→47.6→48.1%（prior_mu 39.3、prior_logstd 159.4），v13 总 aux 三点均 <50、趋势最稳，选 v13；v13 500 步 det_head 26.20、rssm_all 2.062、prior_readout 6.036、sgcb_refiner 5.536、IGDR .715、history .0411；margin .0315、SGCB floor/clip 0；LR/IGDR lr 不变；配置 v13 已 parse，报告 `docs/evidence/stageB_max_prior_calibration_v11_v12_v13_20261226/REPORT.md`；无 val AP。
- [ ] **StageB Max v13 正式 18e 发射到 GPU6（§412，12-26 16:55 UTC / 12-27 00:55 UTC+8，运行中）**：主仓 `e085cfca92`；快照 `/data/lurui/source/r4det_stageB_v6_stageAmax_max_v13_20261226` fresh；unit `stageB-v6-readout-stageAmax-max-v13-gpu6.service` active/running、MainPID `1639295`、NRestarts 0、cgroup 正确、receipt running；GPU6 `24024 MiB/100%`，首个有限迭代 `Epoch [1][50/5706]` `time 2.669 s/iter`、memory `20856 MiB`、loss `4.0516`、ETA `3 days 4:05:49`；仅 checkpointing，未设置 allocator 三项/`RSSM_EMPTY_CACHE_EVERY`。后续盯 ep1/ep2 prior/posterior std、margin、history/aligned gate、clamp0 与 val AP；`/data` 余 29G 需持续监控 checkpoint 增长。
- [x] **StageB Max v13-h1rel 中心化 reliability 与 H1 梯度审计（§413，12-27 15:32–16:16 UTC / 23:32–次日 00:16 UTC+8，GPU5）**：GPU5 v6 unit inactive、GPU5 `2 MiB/0%`；v13-h1rel smoke5 + preflight500 exit0，step100/250/500 各 1.1G、finite/clamp0。reliability 修复生效：iter490 aligned std `.01868→.05988`、min `.5→.396`、max `.6919→.9339`，history min `.5→.396`、max `.8697→.9992`、gate active `.372→.384`、sat0；mean `.523→.494` 为 center=`log(.9)` 正常响应。8-batch 梯度审计：H1 raw/feat rssm_all 占 L_det_box step100 `.39/1.56%`、step250 `.49/1.32%`、step500 `.36/0.84%`，梯度只到 strict transition/prior_mu/prior_logstd/output_proj，不碰 det_head/sgcb/history_gate；下一步单变量 `strict_history_h1_feature_weight .02→.05`（raw `.10` 不动），重点盯 step100 prior_mu 份额与 prior-posterior margin（当前 `.024`）。未发正式 v13-h1rel，GPU6 v13 未触碰；证据 `/data/lurui/work_dirs/stageB_v13_h1rel_preflight500_20261227/` 与 `stageB_v13_h1rel_weight_audit_20261227/`。
- [x] **StageB Max v13-h1rel r20f05 preflight/梯度审计（§414，12-27 16:30–17:20 UTC / 次日 00:30–01:20 UTC+8，GPU5）**：按用户要求同步抬 raw `.10→.20`、feature `.02→.05`；preflight500 receipt completed/exit0，step100/250/500 各 1.1G、finite/clamp0；iter490 prior/post std `.93438/.91078`（margin `.02360`）、reliability aligned std `.05609`/min `.39617`/max `.93269`、history mean `.51504`/max `.99951`、gate active `.40165`/sat0、H1 raw `.00235`/feature `.00867`。8-batch 审计：raw/feat rssm_all 占 L_det_box step100 `.72/2.75%`、step250 `.93/4.93%`、step500 `.62/2.65%`，合计 `3.47/5.85/3.28%`；step500 raw→prior_logstd `6.11%`、feature→prior_mu `15.33%`；无 det_head/sgcb/history_gate 梯度；证据 `stageB_v13_h1rel_r20f05_preflight500_20261227/`、`stageB_v13_h1rel_r20f05_weight_audit_20261227/`。
- [ ] **StageB Max v13-h1rel r20f05 正式 18e 发射到 GPU5（§414，12-27 17:27 UTC / 次日 01:27 UTC+8，运行中）**：主仓 commit `af8e1f0111`；快照 `/data/lurui/source/r4det_stageB_v6_stageAmax_max_v13_h1rel_r20f05_20261227` fresh（含 `data/TJ4D` symlink；首次 git archive 快照失败 5 次 receipt 保留，已 rsync 重建修复）；unit `stageB-v6-readout-stageAmax-max-v13-h1rel-r20f05-gpu5.service` active/running、MainPID `3095122`、NRestarts `0`、cgroup 正确、receipt running、GPU5 `24070 MiB/95%`；首个有限迭代 `Epoch [1][50/5706]` `time 2.77558 s/iter`、memory `20952 MiB`、loss `4.07418`、KL `.02563`、forecast `.0499`、H1 raw `.00246`、feature `.00982`、prior/post std `.9494/.91301`、clamp0。后续盯 ep1/ep2 prior_mu H1 份额、margin、reliability/gate、clamp0、显存/磁盘及 val AP；GPU6/GPU7 未触碰。
- [ ] **StageB Max v13-h1rel r20f05 fix 正式 18e 发射到 GPU5（§415，12-28 12:51 UTC / 20:51 UTC+8，运行中）**：主仓 `911a66be7c`；快照 `/data/lurui/source/r4det_stageB_v6_stageAmax_max_v13_h1rel_r20f05_fix_20261228` fresh；unit `stageB-v6-readout-stageAmax-max-v13-h1rel-r20f05-fix-gpu5.service` active/running、MainPID `40336`、NRestarts `0`、cgroup 正确、receipt running、GPU5 `24070 MiB/84%`；首个有限迭代 `Epoch [1][50/5706]` `time 2.793 s/iter`、memory `20957 MiB`、loss `4.0487`、KL `0.0276`、forecast `0.0474`、H1 raw/feature `0.0003/0.0004`、eta `3 days, 7:39:24`。GPU7 旧 Max v2 已 stop，16 个 epoch pth 已删（manifest 保留）；GPU6 v13 未触碰；`/data` 余 34G 需盯磁盘。
- [x] **GPU7 只读梯度探针（§416，12-28 13:09–13:23 UTC / 21:09–21:23 UTC+8，GPU7）**：对 GPU6 v13 ep10 与 GPU5 旧 r20f05 ep3 各跑 1-batch smoke + 8-batch 梯度探针（`EXIT=0/scanned16/skipped0/missing0/clamp0`，未写 checkpoint）；确认 r20f05 H1 feature 污染共享 output_proj（0.94% det_box 梯度）、prior_mu（8.76%）且 H1 将 aux/det 中位 46.36%→49.24%（最高 84.6%）；r20f05 `kl_raw .1092/mu_diff .1257` 高于 v13 ep10 `.0830/.0915`；v13 ep10 aux/det 47.98% 但批间噪声大。报告 `docs/evidence/stageB_readonly_probe_gpu7_20261228/REPORT.md`，输出 `/data/lurui/work_dirs/stageB_readonly_probe_gpu7_20261228/`；两臂 epoch 不匹配，不能直接归因 AP。
- [ ] **StageB fix4 + prior_mu mean alignment 0.03 正式 18e（§417，12-28 14:29 UTC / 22:29 UTC+8，GPU7，运行中）**：commit `da3a416a77`；预检/8-batch 审计确认 `mu_diff_sq .2754→.2620`、margin `.0286→.0310`、clamp0、H1 output_proj 仍 0；aux/det 含 H1+align `76.81→73.36%` 仍偏高；正式 unit `stageB-v6-readout-stageAmax-max-v13-h1rel-r20f05-fix-meanalign003-gpu7.service` active/running、MainPID `174936`、NRestarts `0`、receipt running、GPU7 `23846 MiB/100%`、首个有限迭代 `Epoch[1][50/5706]` time `2.831 s/iter`、loss `4.0568`、mean-align `.0079`、H1 raw `.0003`；后续 ep1/ep2 盯 mu_diff/KL/prior-posterior margin/aux det 与 prior corr。
