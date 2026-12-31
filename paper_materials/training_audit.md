# 训练文件与原始日志独立审计（2026-12-28）

> **目的**：直接核查 `/data/lurui/work_dirs`、`/data/lurui/source`、`configs/r4det` 中的原始训练日志、配置、checkpoint、runtime receipt、数据 pkl 与源码快照，而不是沿用已有文档或只抽查少量 run。
> **时间**：审计执行 2026-12-28T03:29–03:45Z（UTC+8 11:29–11:45）；状态快照点约 **2026-12-28T03:39Z**。
> **只读声明**：只读取文件；未修改任何源码、配置、日志、权重或结果。
> **证据标签**：`[LOG]` 原始 `*.log.json` / runtime receipt / stdout；`[CONFIG]` 实际配置解析；`[CODE]` 源码；`[DATA]` 直接读取 pkl；`[DOC]` 仅作次级对照；`[UNKNOWN]` 未验证。

## 1. 审计范围与方法

### 1.1 原始文件清点（`[LOG]`/`[CODE]`）

- 顶层 workdir 目录：**808** 个（`/data/lurui/work_dirs/*`）。
- 原始 `*.log.json`：**695** 个（`find -maxdepth 4 -name '*.log.json'`）；按所在目录聚合为 **418** 个 run/log 目录。
- 有 train 或 val 记录的 run 目录：**372** 个；有 `pts_bbox/KITTI/Overall_3D_moderate` val 指标的 run 目录：**216** 个；val 记录数 ≥18 的 run：**73** 个。
- `epoch_*.pth` checkpoint 文件：**138** 个；含 `runtime_receipts/` 的目录：**324** 个。
- 2026-11-20 之后有 val 指标的 run：**49** 个（本文件重点核对；历史 24e/更早 run 归为 legacy）。

### 1.2 独立复算规则

1. 对每个 log 目录，读取所有 `*.log.json`，按文件 mtime 从旧到新处理；
2. 仅解析 `mode=="val"` 且含 `pts_bbox/KITTI/Overall_3D_moderate` 的记录；同一 epoch 多次出现时后写入者覆盖；
3. Peak-3 Mean = 所有 val epoch 中按 `(value, epoch)` 排序取 top-3 等权平均（平局取较晚 epoch）；Best = 最大单点+epoch；
4. 同时统计 train 记录中的 non-finite 数值、最后 train epoch/iter/time/memory、checkpoint epoch、runtime receipt 状态；
5. 配置通过 `mmcv.Config.fromfile` 读取 workdir 配置或 receipt 指向的 config；核对 `load_from`/`resume_from`、`use_igdr`、temporal/consumer/SGCB 开关；
6. 数据统计直接读取 `/data/TJ4D/TJ4D_infos_{train,val}.pkl` 的 `annos['name']`；
7. 源码快照与当前工作区比较 `cmp`/`diff`，记录差异与缺失。

> 与早先一次脚本的差异：早先用两次 glob 叠加/重复计入日志导致 1111/508 的错误计数；本文件使用 `find` 唯一文件清单并去重，采用上述 695/372/216/73 口径，旧计数不得引用。

## 2. 当前运行状态（2026-12-28T03:39Z 快照）

三个 systemd unit 均为 `active/running`（`stageB-v6-readout-...v13-gpu6`、`...balance8-max-v2-gpu7`、`...v13-h1rel-r20f05-gpu5`）；三个 workdir 的最新 log 仍在增长。`Max v6` 已停止。

| Run / workdir | GPU/状态 | val epochs | Best Val@epoch | 当前 Peak-3（epoch） | 最后 train / val | checkpoint | receipt / 备注 |
|---|---|---|---:|---|---|---|---|
| `stageB_v6_readout_balance8init_max_v2_seed0_gpu7_20261225` | GPU7 active | 14 | **45.9747@13** | 45.8124（13/9/11） | train ep15 iter300; last val ep14=45.2573 | 1–14 | 1 个 receipt `running`；memory 21138 MiB，~2.66 s/iter；no nonfinite |
| `stageB_v6_readout_stageAmax_max_v13_seed0_gpu6_20261226` | GPU6 active | 8 | **44.6261@8** | 43.7388（8/7/6） | train ep9 iter250; last val ep8=44.6261 | 1–8 | 1 个 receipt `running`；memory 20946 MiB，~2.59 s/iter；no nonfinite |
| `stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_seed0_gpu5_20261227` | GPU5 active | 2 | **34.2357@2** | 34.0016（2/1） | train ep3 iter1500; last val ep2=34.2357 | 1–2 | 5 个失败启动 receipt（17:22–17:25Z）后，17:26:56Z 的 receipt `running`；memory 21034 MiB，~2.75 s/iter；no nonfinite |
| `stageB_v6_readout_stageAmax_max_v6_seed0_gpu5_20261225` | GPU5 stopped | 10 | **45.7281@9** | 44.2586（9/5/8） | train ep11 iter1300; last val ep10=42.5259 | 1–10 | receipt 仍为 `running`（stale）；unit inactive；last log 15:27Z；no nonfinite |

**当前曲线的精确定义**：
- v2: `e1..e14 = [34.1222,32.3384,36.9458,39.1856,42.2791,42.9002,41.8139,44.3110,45.8237,44.2401,45.6389,44.9340,45.9747,45.2573]`；Peak-3 45.8124；log `20261225_115853.log.json`。
- v13: `e1..e8 = [32.4368,36.9756,39.1824,38.0787,41.6343,43.0238,43.5665,44.6261]`；Peak-3 43.7388；log `20261226_165533.log.json`。
- h1rel r20f05: `e1=33.7676, e2=34.2357`；Peak-3 34.0016；log `20261227_172707.log.json`。
- v6: `e1..e10 = [29.6046,32.7165,38.1167,37.4044,43.7789,41.4588,42.2516,43.2688,45.7281,42.5259]`。

**状态判断注意**：
- `receipt.status=="running"` 不等于当前仍有进程；B1/PathB/v6 等旧 run 的 receipt 可能残留 `running`；以 systemd/日志时间与最后 train 行为准。
- h1rel 正式 18e 已于 2026-12-27T17:26:56Z 启动，**不是**此前材料写的“仅 preflight/尚未发射”；其 500-iter r20f05 preflight（`stageB_v13_h1rel_r20f05_preflight500_20261227`）已于 17:02Z completed/exit 0。
- 所有当前 active run 的 raw log 扫描 non-finite=0；partial val 不能进入最终 18e 主表。

## 3. 已完成/关键的原始日志结果

### 3.1 完整 18e 核心结果（raw log 复算；主表候选）

| Run | val | Peak-3 Mean（epoch） | Best Val@epoch | 关键配置/状态（从 config+receipt 核验） |
|---|---:|---|---:|---|
| `trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209` | 18 | **45.9742**（13/9/14） | 46.7306@13 | 2 个日志段（ep1–6/7–18）；2 receipts（初始 running + completed exit 0）；ckpts 13/18；`load_from=pretrained_tj4d.pth`；RSSM cold `bptt0/free_nats1/future_write on`；`use_igdr=False`；bs2×GA6 |
| `stageB_pathC_v5c_seed0_gpu7_20261220` | 18 | **48.4050**（12/16/15） | **48.8455@12** | 1 log/1 receipt `completed exit 0`；ckpts 16–18；load StageA v5c ep3；no IGDR；history channel_rms gate1 + aligned sgcb_readout + prior_readout；KL .225/.0225；state_only |
| `stageB_pathC_v5c_igdr_seed0_gpu6_20261222` | 18 | 47.7604（15/14/17） | 48.6158@15 | **13 receipts/13 logs**：7 failed、5 running、1 completed（最终 completed exit 0）；ckpts 16–18；config 与 PathC 相同 + `use_igdr=True`；跨卡（GPU7→GPU6）/重启/allocator 混杂，非干净单变量 |

### 3.2 本次审计补出的其它近期/历史 run（raw logs；不可与当前主表混比）

| Run | val | Peak-3 Mean（epoch） | Best@epoch | 备注 |
|---|---:|---|---|---|
| `stageB_final_B1_seed0_gpu5_20261219` | 16 | 45.8460（9/8/16） | 47.1486@9 | log 止于 ep17 iter600；receipt 仍 `running`；ckpts 8/9/11/15/16；load StageA v4；**history_consumer off**、aligned_prior on、prior_readout on、KL .5/.05；不应称完成 18e |
| `stageB_pathB_v5b_seed0_gpu6_20261220` | 11 | 45.5087（9/8/10） | 46.2019@9 | log 止于 ep12 iter350；receipt `running`；**history/aligned 均 off**、prior_readout on；load StageA v5b r2；partial |
| `stageB_frozen_rssm_pathC_v5c_seed0_gpu123_20261221_r8` | 3 | 34.3098（2/3/1） | 36.0451@2 | receipt completed exit 0；ckpts 1–3；config 名 `..._3e.py`、`cumulative_iters=2`；只有 3 val，不能当 18e |
| `predpretrain_stageB_n3pkg_18e_seed0_gpu6_20261217` | 10 | 43.5924（6/9/10） | 44.0722@6 | 旧 predictive 路径；load `pretrained_rssm_pred.pth`；receipt running；ckpts 2/6/8/9/10；partial |
| `fwfrzdepth_v1_18e_seed0_gpu5_20261215` | 16 | 45.8596（12/16/13） | 45.9618@12 | receipt failed/1；last train ep17 iter650；ckpts 12/13/16 |
| `emabnfix_n3pkg_18e_seed0_gpu6_20261214` | 8 | 46.0821（14/12/11） | 46.3696@14 | train 达 ep18 iter5700、receipt completed；但 log 只有 8 个 val，不能按 18e 完整曲线处理 |
| `fwbptt2_18e_seed0_gpu7_20261211` | 17 | 45.9225（9/16/15） | 46.5717@9 | last train ep18 iter350；receipt running；ckpts 9/15/16/17 |
| `c3_seed0_gpu7_18e_20261205`（+`c3_ep18resume_20261208`） | 17 + 1 | 45.0752（12/15/13）；resume ep18=44.7189 | 45.8856@12 | 两个 workdir；不能未经验证合并为同一 18e；旧 C3 实验 |
| `a1a4_dkpdet_18e_seed0_gpu7_20261215` | 15 | 40.0124（12/15/14） | 40.2536@12 | 旧栈/早期协议；receipt 无；ckpts 12/14/15 |
| `ema_n3pkg_18e_seed0_gpu6_20261212` | 11 | 41.5389（9/10/4） | 41.6608@9 | EMA 实验；receipt running；无 ckpt 记录 |
| `future_write_v1_18e_20261129` | 18 | **46.6240**（15/14/16） | 46.9088@15 | 历史 officialized 栈；receipt completed；ckpts 14/16/18 |
| `fwv2abd2_24e_seed0_gpu5_20261210` | 24 | 46.6502（17/15/20） | 46.7562@17 | **24e** 协议；receipt failed/1；ckpts 15/17/20/24；不可与 18e 排名混比 |
| `horizon_h2_18e_seed0_20261206` | 18 | 46.1169（18/17/9） | 46.4938@18 | receipt failed/1；无 ckpt 文件；历史实验 |
| `dkpdet_seed0_gpu7_18e_20261202` | 18 | 45.0699（15/16/14） | 45.3342@15 | receipt completed；ckpts 15/18；旧 SGCB decodedkp baseline |
| `official_parity_N3_18e_rssm_bptt0_gpu6base_det_seed0_20261128` | 18 | 45.9064（14/12/11） | 46.0454@14 | receipt completed；ckpt 18；officialized base det |
| `official_parity_N3_18e_rssm_bptt0_laca_sgcb_dkp18e_seed0_20261122` | 16 | 45.9318（14/15/18） | 46.2749@14 | receipt completed；ckpt 18；**只有 16 条 val 记录**，不可当 18e 完整曲线 |
| `sgcbv1_repro18e_gpu5_20261116` | 18 | 45.7505（13/15/9） | 45.9422@13 | 18e；历史 run |
| `writeback_concat_3card_seed0_20261113` | 18 | 45.4256（13/14/9） | 46.3681@13 | 18e；历史 run |
| `v2ac_18e_seed0_20261203` | 18 | 45.6915（9/14/15） | 45.7770@9 | receipt completed |
| `n3v4_bnclosure_18e_seed0_20261206` | 18 | 44.4604（18/12/17） | 44.6768@18 | receipt completed；ckpts 12/18 |
| `n3v3_fix_18e_seed0_20261204` | 18 | 43.8264（8/9/16） | 44.1631@8 | receipt completed |
| `basq_v1_18e_20261128` | 18 | 45.1836（18/7/15） | 45.3101@18 | receipt completed |

> 审计总览：216 个有 val 的 run 中 73 个达到 ≥18 val；这里列出与当前 officialized/RSSM 主线有关或近期仍在推进的条目，历史 24e/早期协议仅作背景，不能直接与当前 18e 主表比较。完整 49 个 2026-11-20 后 run 的筛选结果可由 §7 脚本复现。

## 4. StageA 原始训练/验收审计

### 4.1 StageA 训练日志（直接解析 `*.log.json`）

| Run | train rows | epochs | last train | ckpt | receipt | 结论 |
|---|---:|---|---|---|---|---|
| `predpretrain_stageA_v5d_balance8_max_h1feat_ckpt_seed0_gpu5_20261225`（StageA-Max） | 342 | 1/2/3（114 each） | ep3 iter5700 | 1,2,3 | completed exit 0（2026-12-25T12:25:48Z） | 3e 完整；非有限=0；max mem 20836 MiB（~20.35 GiB）；无 val（evaluation 关闭） |
| `predpretrain_stageA_v5d_AB_split_balance8_seed0_gpu5_20261223` | 344 | 1:116,2:114,3:114 | ep3 iter5700 | 1,2,3 | completed exit 0 | 4 个 log 段/重跑；StageB balance8/v2 的 init |
| `predpretrain_stageA_v5c_seed0_gpu7_20261219` | 342 | 1/2/3 | ep3 5700 | 3 | completed exit 0 | PathC/B1 相关 base |
| `predpretrain_stageA_v4_global_l1_weighted_seed0_gpu5_20261218` | 342 | 1/2/3 | ep3 5700 | 3 | completed exit 0 | B1 init |
| `predpretrain_stageA_v5b_weights2x_seed0_gpu6_20261219_r2` | 342 | 1/2/3 | ep3 5700 | 3 | completed exit 0 | PathB init |
| `predpretrain_stageA_v5d_A/B/C/AB_sample_logstd_*` | 342–395 | 1/2/3 | ep3 5700 | 3 | completed exit 0 | 早期 A/B/C 消融；日志存在多段 |
| `predpretrain_stageA_v5_state_only` | 37 | 1（未完成） | ep1 iter1850 | 无 | running（stale） | 中断，不能用 |
| `predpretrain_stageA_v5b_weights2x`（首次） | 23 | 1（未完成） | ep1 iter1150 | 无 | running（stale） | 中断，后由 `_r2` 重跑完成 |
| `predpretrain_stageA_v5d_AB_split_balance3` | 10 | 1（未完成） | ep1 iter500 | 无 | running（stale） | 中断 |
| `predpretrain_stageA_v5d_AB_split_balance8_max` | 2 | 1（未完成） | ep1 iter100 | 无 | running（stale） | 早期中断；后续 `h1feat_seed0_gpu5_20261224` 也不完整（285 rows/1e） |
| `predpretrain_stageA_v5d_balance8_max_h1feat_seed0_gpu5_20261224` | 285 | 1（重跑） | ep1 iter1150 | 无 | running（stale） | 被 `..._ckpt_seed0_gpu5_20261225` 取代 |

### 4.2 StageA-Max acceptance（直接读 JSON/REPORT）

- `stageAmax_ep3_acceptance_summary.json`：overall `WARN`；counts `38 PASS / 1 WARN / 0 FAIL / 16 INFO`；WARN 为 `val3_hist_ok_fraction .9892 < .99`。
- 训练健康：342 rows、3 epochs、non_finite=0、`stat_clamped_ratio=0`、KL dyn/rep clamp=0；last train loss .90016，memory 20836 MiB，time ~2.216 s/iter。
- 代理指标（StageA-Max vs balance8，来自 acceptance JSON/REPORT）：
  - val3：forecast mean .04198 vs .04210；relative improvement .9022 vs .9017；forecast occ IoU .4483 vs .4542；post occ IoU .9389 vs .9328；hist_ok .9892 vs .9951；
  - prior structure：corr(mu_q,mu_p) .8201 vs .8036；dead 0；mu_p_var .1897 vs .1706；KL p99 1.97 vs 2.14；
  - rollout prior decoder IoU h1/h2/h3：.4370/.3714/.3195 vs .3333/.2351/.1845；within-window open-loop h1/h2：.4089/.3604 vs .3228/.2326。
- H1 probe：修正后 `L_h1_raw`/`L_h1_feat` 对 encoder、posterior_mu、posterior_logstd、align_h_deform_conv、align_z_deform_conv 梯度 exact 0.0（8/8 batch）；当前图像扰动 raw H1 abs_delta median 0.0；核心 transition/prior/output_proj 有梯度。旧 2 FAIL 为 probe 假阳性，已由 `driver_run_probe_fix.log`/`REPORT.md` 更正。
- **结论**：StageA-Max 训练与代理验收健康，但只是代理指标；当前 StageB v13/v2/h1rel 都尚无完整 18e。

## 5. 关键配置谱系（从实际配置文件解析）

| Run | load_from | align/seq/BPTT | RSSM/aux/consumer/readout | IGDR | 备注 |
|---|---|---|---|---:|---|
| trunk | `pretrained_tj4d.pth` | 未设置 `align_offset_mode`（默认 `current_and_state`）；bs2×GA6；epochs18 | `free_nats=1.0`；`future_write` on；无 forecast/occ/H1/consumer | False | receipt config path 指向已不存在的 `r4det_n3v4_20261206`；日志=workdir 配置副本 |
| PathC v5c | `predpretrain_stageA_v5c_seed0_gpu7_20261219/epoch_3.pth` | `state_only`; seq3/BPTT2; 18e | `free_nats=0`; KL .225/.0225; history channel_rms gate1; aligned sgcb_readout; prior_readout | False | 1 completed receipt；18 val |
| PathC+IGDR | 同上 | 同上 | 同 PathC | True | 13 receipts；不能作干净 IGDR 单变量 |
| B1 | StageA v4 global_l1_weighted ep3 | `state_only`; seq3/BPTT2; 18e | KL .5/.05; **history_consumer disabled**; aligned_prior enabled; prior_readout enabled | False | 16 val；log 止于 ep17 iter600；receipt running |
| PathB v5b | StageA v5b r2 ep3 | `state_only`; seq3/BPTT2; 18e | KL .25/.025; **history/aligned consumers disabled**; prior_readout enabled | False | 11 val；partial |
| frozen RSSM PathC | StageA v5c ep3 | `state_only`; seq3/BPTT2; 18e config，实际 ep3 | history channel_rms gate1 + aligned sgcb_readout + prior_readout；`cumulative_iters=2` | False | 3 val/3 ckpt；`..._3e.py`；receipt completed |
| balance8 Max v2 | StageA balance8 ep3 | `state_only`; seq3/BPTT2; 18e | prior_logstd hinge .02; history channel_rms gate .5; aligned gate .5; prior_readout; KL .225/.0225 | False | active GPU7；14 val；SGCB 是旧 snapshot 公式 |
| StageA-Max Max v6 | StageA-Max ep3 | `state_only`; seq3/BPTT2; 18e | hinge .04; history reliability prior_logstd; aligned gate .5; SGCB gate .01 | False | stopped；10 val |
| StageA-Max Max v13 | StageA-Max ep3 | `state_only`; seq3/BPTT2; 18e | forecast1.2/prior.35; hinge .04; history cell_rms/reliability prior_logstd; aligned gate .5; prior_readout input_norm=cell_rms; SGCB v8+ gate0/logvar[-10,4]/reg.1 | True | active GPU6；8 val |
| v13-h1rel r20f05 | StageA-Max ep3 | `state_only`; seq3/BPTT2; 18e | v13 + H1 raw .20/feat .05/checkpoint + centered reliability (center_logstd=ln .9=-0.10536, T=.25) on history/aligned | True | active GPU5；2 val；源码 snapshot 与当前核心文件相同 |
| StageA balance8 / Max | `pretrained_tj4d.pth` | `state_only`; seq3/BPTT2; runner 3e | `use_box3d_supervision=False`；保留 2D/depth/props/msk2d；StageA-Max 加 H1 raw/feature；无 val AP | False | 3 ckpts；StageB init |

**源码/配置对应注意**：
- 当前 HEAD `42b33409b3c5116243344f16ccba0ffe59a18eac`；工作区已 clean（仅 untracked `PAPER_MATERIALS.md`、`paper_materials/`、两个 cleanup manifest）。
- h1rel snapshot `af8e1f0...` 的三个核心模型文件（`rssm_fusion.py`、`sgcb_head.py`、`R4Det.py`）与当前工作区一致。
- v13 snapshot `e085cfc...` 的 `sgcb_head.py`/`R4Det.py` 与当前一致；`rssm_fusion.py` 缺少后来加入的 `_parse_reliability_range_cfg`（v13 自己未用 center/T）。v2 snapshot `28bb5b...` 的 `rssm_fusion.py`/`sgcb_head.py`/`R4Det.py` 与当前不同；其 `sgcb_head.py` 使用旧 NLL `0.5*(res^2*exp(-logvar)+logvar)`，这正是 v2 日志 `loss_sgcb_nll~-0.63` 的来源，不能按当前 fixed-sigma+calibration 代码解释。v6 snapshot 也与当前三个核心文件不同。
- 旧 receipt 引用的 `r4det_n3v4_20261206`、`r4det_stageB_v5paths_20261220`、`r4det_stageA_v5d_balance8_max_20261224` 目录当前不存在（`ls` 证实）；其可复现代码依赖 workdir 配置副本 + 当前工作区/历史 commit，需在论文复现实验前补齐或记录 `[UNKNOWN]`。

## 6. 数据与 checkpoint 直接核验

### 6.1 数据集 pkl（直接读取 `/data/TJ4D/TJ4D_infos_{train,val}.pkl`）

| split | frames | 四目标类框数（Ped/Cyc/Car/Truck） | 四目标类合计 | `Other` 框数 | 全部框数 |
|---|---:|---|---:|---:|---:|
| train | 5706 | 3257 / 5212 / 11649 / 3963 | 24081 | 120 | 24201 |
| val | 2040 | 999 / 2153 / 4361 / 1404 | 8917 | 164 | 9081 |

- 数据条目结构为 `{image, point_cloud, calib, annos}`；类别名在 `annos['name']`，**不是**顶层 `gt_labels_3d`；不能按顶层 `gt_labels_3d` 统计（会得到空计数）。
- 四目标类数与旧 `docs/R4Det_RSSM_full_report.md` 一致；旧文档的“总框数”若写 24081，实际上遗漏了 pkl 中的 `Other` 120 框（train）/164 框（val）。

### 6.2 Checkpoint / 依赖

- `checkpoints/pretrained_tj4d.pth` 存在，大小 `1,091,397,096` bytes。
- StageA 依赖 ckpt 均存在：`predpretrain_stageA_v5c.../epoch_3.pth`、`...v4_global_l1_weighted.../epoch_3.pth`、`...v5b_weights2x...r2/epoch_3.pth`、`...balance8.../epoch_3.pth`、`...balance8_max_h1feat_ckpt.../epoch_3.pth`（均 1.196–1.207 GB）。
- 官方 `official_9418d1` 的 `load_from=work_dirs/TJ4D-R4Det_det3d_2x4_12e-final/epoch_2.pth` **不存在**；不能声称已复现官方论文 baseline。
- 主表 run checkpoint 保留情况（raw `epoch_*.pth`）：trunk 仅 13/18；PathC 16/17/18；PathC+IGDR 16/17/18；B1 8/9/11/15/16；PathB 9/10/11；v2 1–14；v6 1–10；v13 1–8；h1rel 1–2；StageA-Max 1–3。

## 7. 复现审计脚本（只读）

```bash
# 唯一文件清单 + 去重复算（本审计口径）
find /data/lurui/work_dirs -maxdepth 4 -name '*.log.json' -type f > /tmp/logfiles.txt
cd /home/lurui/workspace/R4Det
python /tmp/audit_logs.py        # 见本文件 §1.2；输出 /tmp/workdir_audit.json
# 注意：不要再用旧的重复 glob 计数（1111/508）；使用 find 清单得到的 695/372/216/73。
```

对配置的解析使用 `mmcv.Config.fromfile` 读取 workdir 配置或 receipt 的 `config` 路径；对所有关键 run 核对 `load_from`、receipt、checkpoint 和 `git/HEAD` 状态。原始日志与 `runtime_receipts` 是稳定证据，`docs/training_runs_full.md`/`docs/todo.md` 仅作交叉参考，若与 raw log 冲突以 raw log/config 为准。

## 8. 对前版材料的修正清单

1. **h1rel 状态**：前版写“仅 smoke/preflight、正式 18e 尚未发射”；实际 2026-12-27T17:26:56Z 已启动正式 18e（GPU5，5 次失败启动后 active），03:39Z 已有 2 个 val（33.7676/34.2357）。
2. **active 数值**：前版 v2=11 val/45.8237@9，v13=5 val/41.6343@5；现为 v2 14 val/45.9747@13（Peak-3 45.8124），v13 8 val/44.6261@8（Peak-3 43.7388）。
3. **遗漏 run**：补入 PathB v5b（11 val）、frozen RSSM PathC（3 val）、predpretrain StageB n3pkg（10 val）、B1/PathB 的 consumer 开关差异，以及 `future_write_v1`、`fwv2abd2_24e`、`fwfrzdepth`、`emabnfix`、`fwbptt2`、`horizon_h2`、`dkpdet`、`official_parity` 等历史/近期 run。
4. **B1 配置**：B1 实际 `history_consumer.enabled=False`、`aligned_prior_consumer.enabled=True`、`prior_readout.enabled=True`、KL .5/.05、StageA v4 init；receipt 仍 running/stale，不能当 completed 18e。
5. **PathC+IGDR receipt**：13 个 receipts = 7 failed + 5 running + 1 completed（最终 exit 0），13 个 logs；不能用“single failed/无序 OOM”简单描述，也不能用单变量归因 IGDR。
6. **stageB v2 `loss_sgcb_nll` 负值**：已核对 v2 snapshot 旧 `sgcb_head.py` 公式确实允许负 NLL；当前工作区公式已改为 fixed-sigma + logit/logvar calibration，不能用当前公式解读 v2 标量。
7. **数据类别计数**：pkl 原始含 `Other`（train 120 / val 164）；四目标类数分别 24081/8917 与旧文档一致，但“总框数”需注明是否含 Other。
8. **工作区/HEAD**：当前 HEAD `42b33409b3c5116243344f16ccba0ffe59a18eac`；tracked files clean；此前记录的 `M mmdet3d/models/fusion_layers/rssm_fusion.py` 已不存在（已提交），旧材料中“工作区有 rssm 修改”需更新。
9. **类别拆解列错配**：前版 `PAPER_MATERIALS.md` §11.3 的类别表把四类数值与列错配/混用了其它口径；已按 `pts_bbox/KITTI/{Pedestrian_3D_moderate_loose,Cyclist_3D_moderate_loose,Car_3D_moderate_strict,Truck_3D_moderate_strict}` 重新计算，四数平均严格等于 Overall（如 trunk@13: 29.4188/55.7056/63.8162/37.9819 → 46.7306）。
10. **StageA/源码快照**：StageA-Max acceptance JSON/REPORT 直接核对后确认 342 rows、0 nonfinite、WARN（38 PASS/1 WARN/0 FAIL）；旧 snapshot `r4det_n3v4_20261206`/`r4det_stageB_v5paths_20261220`/`r4det_stageA_v5d_balance8_max_20261224` 当前缺失；v2/v6 snapshot 与当前 code 有差异，h1rel snapshot 与当前核心文件一致。

## 9. 仍需补充的未知项（训练文件审计后）

- 原始 R4Det 官方 baseline 的权重/日志仍缺失；`official_9418d1` 的 `load_from` 不存在，`final_tj4d.pth` 未在本仓库结果中验证。
- 当前三个 active run 尚未完成 18e；h1rel 仅 2 val，v13 8 val，v2 14 val，均不可作为最终结论。
- `PathC+IGDR` 的 7 次失败/5 次 running receipt 的具体错误原因未逐条取证（只核实 receipt 计数与最终完成）；如论文报告复现成本需另做逐 receipt 日志归因。
- `emabnfix` 训练到 ep18 但仅 8 val 的日志原因未查明；`fwbptt2`/`fwfrzdepth`/`c3` 等 partial 是否可补齐 checkpoint/val 需与训练会话确认。
- 旧 source snapshot 缺失（`r4det_n3v4_20261206`、`r4det_stageB_v5paths_20261220`、`r4det_stageA_v5d_balance8_max_20261224`）；当前可用的源码证据以 HEAD + 现存的 v2/v13/v6/h1rel snapshots 为准。
