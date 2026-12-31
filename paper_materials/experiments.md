# 独立核验的实验结果与可比性台账

> 数据抓取时间：2026-12-27T16:57Z（UTC+8 2026-12-28 00:57；preflight 状态追加核验至 17:02Z）。抓取方式：遍历各 workdir 的 `*.log.json`，解析 `mode=='val'` 且含 `pts_bbox/KITTI/Overall_3D_moderate` 的记录；同一 epoch 多次出现时保留最后一次并在有差异时打印 `dups`（本次所有主表 run 均无 dups）。  
> 指标口径：Peak-3 Mean = 全部 val epoch 中 top-3 等权均值，排序键 `(value, epoch)`（平局取更晚 epoch）；Best = 最大单点 + epoch；ep12–16 mean/median 仅作稳定性体检。所有数字由日志直接计算，不抄录文档结论。`[LOG]`
> 前缀 `*` 表示尚未完成的 18e run：其“Peak-3”只是在当前已有 val epoch 上的临时值，**不能作为论文最终数字**。

## 1. 主结果表（仅保留可回溯到原始日志的 run）

| Run（workdir 简写） | 角色 / 初始化 | 卡位（docs/配置） | 已完成 val epochs | Peak-3 Mean（epoch 号） | Best Val @ epoch | ep12–16 mean / median | 状态 |
|---|---|---|---:|---|---:|---|---|
| `trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209` | 本仓库 mainline trunk；冷 RSSM，`bptt=0`，`free_nats=1.0`，`future_write` on，无 predictive aux/consumer；init `pretrained_tj4d.pth` | GPU6 (docs §309) | 18 | **45.9742**（13/9/14） | **46.7306@13** | 44.9736 / 45.2397 (n=5) | 完成；`[LOG]` 18 val rows |
| `stageB_pathC_v5c_seed0_gpu7_20261220` | StageB PathC v5c；StageA v5c ep3 init；SGCB + history + aligned-prior consumer + prior readout；无 IGDR | GPU7 | 18 | **48.4050**（12/16/15） | **48.8455@12** | 47.9795 / 48.0467 | 完成 18e；`[LOG]`/`[DOC §406]` |
| `stageB_pathC_v5c_igdr_seed0_gpu6_20261222` | PathC v5c + `use_igdr=True`；StageA v5c ep3 init | GPU6 | 18 | **47.7604**（15/14/17） | **48.6158@15** | 47.3470 / 47.1324 | 完成，但 13 个运行段（6 OOM+1 CUBLAS 等），跨卡/跨 snapshot/stale 重启混杂；不可作单变量归因 |
| `stageB_final_B1_seed0_gpu5_20261219` | StageB B1；StageA v4 ep3 init；早期 readout 方案，非当前 PathC 配置 | GPU5 slot | 16 | **45.8460**（9/8/16） | **47.1486@9** | 44.3907 / 44.4708 | 未跑满 18e（日志止于 ep17 iter600 前，checkpoint 到 ep16）；仅作谱系参考 |
| `stageB_v6_readout_balance8init_max_v2_seed0_gpu7_20261225`* | balance8 ep3 init；StageB Max v2（prior_logstd hinge .02；forecast 1.8/prior .5；无 IGDR） | GPU7 | 11（ep1–11） | 45.2579（9/11/8）* | 45.8237@9* | 未到 ep12 | **仍在运行**，2026-12-27 16:57Z 处于 ep12 [4250/5706]，~2.63 s/iter，日志末 memory 21138 MiB |
| `stageB_v6_readout_stageAmax_max_v6_seed0_gpu5_20261225`* | StageA-Max ep3 init；Max v6（prior_logstd hinge .04；history reliability；aligned gate .5；caps；无 IGDR） | GPU5 | 10（ep1–10） | 44.2586（9/5/8）* | 45.7281@9* | 未到 ep12 | **已停止**：unit 2026-12-27 15:30 UTC 收到 SIGTERM，训练到 ep11 [1300/5706] 附近；日志无 NaN，最后 val 为 ep10 42.5259；无最终 18e 结果 |
| `stageB_v6_readout_stageAmax_max_v13_seed0_gpu6_20261226`* | StageA-Max ep3 init；Max v13（forecast 1.2/prior .35；IGDR on；SGCB v8+ repair；history cell_rms/reliability；prior_readout cell_rms） | GPU6 | 5（ep1–5） | 39.6318（5/3/4）* | 41.6343@5* | 未到 ep12 | **仍在运行**，2026-12-27 16:57Z 处于 ep6 [3400/5706]，~2.59 s/iter，memory 20946 MiB；早期轨迹不用于排名 |

**关键读数（严格口径）**：
- 目前唯一完整的 18e 同协议候选对比是 **PathC v5c**；其 Peak-3 为 48.4050（ep12/16/15），Best 48.8455@ep12，ep12–16 mean/median 47.9795/48.0467。注意 `docs/rssm_stageA_stageB_next_directions_20261222.md` 的 47.5013 是 ep17 时“ep12/9/8”的旧部分结果；`§406` 已在 ep18 完成后改为 48.4050。
- **PathC+IGDR−PathC = −0.6446 Peak-3**，但跨卡（GPU7 vs GPU6）、跨 snapshot（base 05a2019c vs 615be8ba + stale commits）、运行段/allocator 变更，**不能**据此判定 IGDR 有害或有益；`§406` 只建议保留为混杂参照。
- **trunk 45.9742 vs PathC 48.4050** 差值大，但两者至少同时改变了：RSSM `bptt0→2`、`free_nats 1→0`、future_write off、新增 forecast/posterior/prior/H1 组合、history/aligned consumer、prior readout、StageA 初始化，且卡位不同（GPU6 vs GPU7）。`[INFERENCE]` 只能写成“officialized + predictive RSSM pipeline 相对 trunk 的系统级差距”，不能写成“RSSM 单独 +2.4”。

## 2. 完整逐 epoch 曲线（原始日志计算）

### 2.1 trunk（18e）
```
e1=25.2021 e2=30.6563 e3=36.7204 e4=37.2278 e5=42.1455 e6=40.1452
e7=41.9919 e8=43.7817 e9=45.6381 e10=45.3265 e11=43.3635 e12=43.4594
e13=46.7306 e14=45.5539 e15=45.2397 e16=43.8845 e17=44.1178 e18=44.5878
```
- Best 46.7306@13；Peak-3 45.9742（13/9/14）；ep12–16 44.9736/45.2397。

### 2.2 PathC v5c（18e）
```
e1=26.2309 e2=37.4470 e3=41.8263 e4=39.9235 e5=43.4143 e6=40.8854
e7=44.0830 e8=46.6313 e9=47.0271 e10=45.3214 e11=45.4762 e12=48.8455
e13=47.3489 e14=47.3335 e15=48.0467 e16=48.3227 e17=47.3679 e18=47.0017
```
- Best 48.8455@12；Peak-3 48.4050（12/16/15）；ep12–16 47.9795/48.0467。

### 2.3 PathC+IGDR（18e，含重启聚合）
```
e1=31.3273 e2=36.1532 e3=38.5908 e4=42.1062 e5=41.5849 e6=45.4570
e7=44.5953 e8=45.3982 e9=47.1790 e10=45.4233 e11=45.7292 e12=46.6392
e13=46.9474 e14=47.4003 e15=48.6158 e16=47.1324 e17=47.2652 e18=47.1082
```
- Best 48.6158@15；Peak-3 47.7604（15/14/17）；ep12–16 47.3470/47.1324。

### 2.4 B1 final（16e）
```
e1=35.1567 e2=33.9476 e3=41.9924 e4=39.2409 e5=38.7638 e6=42.3749
e7=45.0140 e8=45.2955 e9=47.1486 e10=44.2458 e11=45.0160 e12=43.2333
e13=44.3507 e14=44.4708 e15=44.8047 e16=45.0938
```
- Best 47.1486@9；Peak-3 45.8460（9/8/16）；ep12–16 44.3907/44.4708。

### 2.5 balance8-init Max v2（进行中，ep1–11）
```
e1=34.1222 e2=32.3384 e3=36.9458 e4=39.1856 e5=42.2791 e6=42.9002
e7=41.8139 e8=44.3110 e9=45.8237 e10=44.2401 e11=45.6389
```
- 当前 Best 45.8237@9；可用 val 的临时 Peak-3 45.2579（9/11/8）；ep12–16 尚未产生。注意该 run 使用 balance8 init（不是 StageA-Max init），且与 v13 同时差 forecast/prior 权重、history norm、aligned gate、IGDR/SGCB 修复与卡位。

### 2.6 StageA-Max init Max v6（已停机，ep1–10）
```
e1=29.6046 e2=32.7165 e3=38.1167 e4=37.4044 e5=43.7789 e6=41.4588
e7=42.2516 e8=43.2688 e9=45.7281 e10=42.5259
```
- 当前 Best 45.7281@9；可用 val 临时 Peak-3 44.2586（9/5/8）；没有 18e 结论。训练末端 ep11 iter1300 附近被 TERM；原因在当前 `training_runs_full.md` 只记“GPU5 v6 unit inactive，释放 GPU5 做 h1rel 预检”，没有正式“判负/止损门”结论，`[UNKNOWN]` 原因属操作调度而非已完成的 AP 判负。

### 2.7 StageA-Max init Max v13（进行中，ep1–5）
```
e1=32.4368 e2=36.9756 e3=39.1824 e4=38.0787 e5=41.6343
```
- 当前 Best 41.6343@5；仅 5 个 val epoch，**不能**与完整 18e 的 PathC/trunk 排名。截至 2026-12-27T16:57Z，GPU6 处于 ep6 [3400/5706]。

## 3. 逐类别 / 难度拆解（各 run 的 Best Val 记录；moderate 3D）

| Run（Best epoch） | Car strict | Truck strict | Pedestrian loose | Cyclist loose | Overall easy | Overall hard |
|---|---:|---:|---:|---:|---:|---:|
| trunk @13 | 63.8162 | 37.9819 | 29.4188 | 55.7056 | 50.6547 | 44.8251 |
| PathC v5c @12 | 64.8570 | 37.2209 | 29.2737 | 64.0303 | 52.0407 | 46.9914 |
| PathC+IGDR @15 | 64.7053 | 38.5530 | 29.5112 | 61.6937 | 52.2033 | 46.7150 |
| B1 final @9 | 63.6368 | 38.3293 | 32.3002 | 54.3281 | 50.6729 | 45.3716 |
| balance8 Max v2 @9 | 64.6299 | 36.4990 | 33.0362 | 49.1298 | 49.5295 | 43.9824 |
| StageA-Max Max v6 @9 | 63.0824 | 33.4232 | 31.7042 | 54.7025 | 49.1237 | 43.9624 |
| StageA-Max Max v13 @5 | 59.6484 | 27.9562 | 27.4120 | 51.5205 | 44.5656 | 40.2681 |

- `Overall_3D_moderate` 的代码定义（`[CODE]` `mmdet3d/core/evaluation/kitti_utils/eval.py:707-711, 806-808`）：类别顺序 `('Pedestrian','Cyclist','Car','Truck')`，`Overall = mean(Car strict@0.5, Truck strict@0.5, Pedestrian loose@0.25, Cyclist loose@0.25)`；输出 key `pts_bbox/KITTI/Overall_3D_moderate`。
- PathC 相比 trunk 的类别变化主要来自 Cyclist（+8.32）和 Car（+1.04），Pedestrian 略低；但由于多变量/跨卡，不能作为“RSSM 对 Cyclist 的因果增益”。`[INFERENCE]`
- 注意 ep12–16 窗口：trunk 44.9736 vs PathC 47.9795，但 PathC 高方差（ep12 48.85 → ep17/18 47.37/47.00）；论文应报告完整曲线与窗口，不只报 Best。

## 4. StageA 代理指标（无 val AP；独立 acceptance 读数）

StageA 配置 `evaluation.interval=1000000`，无 KITTI val AP；验收在训练后做只读 `val3`/prior structure/rollout/open-loop/gradient 探针（GPU5）。以下摘自 acceptance JSON/REPORT，属于 `[LOG]/[DOC]` 证据，不是主指标 AP。

### 4.1 balance8 ep3 vs StageA-Max ep3（val3 2040 帧）

| 指标 | balance8 ep3 | StageA-Max ep3 | 证据 |
|---|---:|---:|---|
| forecast mean（fg-weighted BCE） | .04210 | **.04198** | `stageA_v5d_AB_split_balance8_acceptance_20261223/stage...json`; `stageA_v5d_balance8_max_h1feat_acceptance_20261225/stageAmax_ep3_val3.json` |
| static-copy mean | .42830 | .42939 | 同上 |
| relative improvement vs static copy | .9017 | **.9022** | 同上 |
| forecast occ IoU | **.4542** | .4483 | 同上 |
| posterior occ IoU | .9328 | **.9389** | 同上 |
| hist_ok_fraction | **.9951** | .9892 | 同上 |
| hist_h clip R² | .7499 | **.7612** | 同上 |
| post_hz clip R² | **.9492** | .9343 | 同上 |
| prior std / posterior std (val3) | .9706 / .9332 | .9683 / .9324 | 同上 |

### 4.2 prior structure（200 batches, 4,079,616 cells）

| 指标 | balance8 | StageA-Max |
|---|---:|---:|
| dead_fraction | 0 | 0 |
| corr(mu_q, mu_p) | .8036 | **.8201** |
| mu_p_var | .1706 | **.1897** |
| sample corr mean | .9198 | **.9538** |
| posterior std / prior std | .8988 / .9525 | .9035 / .9475 |
| KL p99 | 2.14 | **1.97** |

### 4.3 rollout / open-loop（prior decoder IoU；h1/h2/h3）

| 探针 | balance8 | StageA-Max |
|---|---|---|
| strict prior rollout decoder | .3333 / .2351 / .1845 | **.4370 / .3714 / .3195** |
| aligned-prior decoder（StageA-Max only） | — | .4446 / .3740 / .3108 |
| forecast head | — | .4484 / .3742 / .3163 |
| within-window open-loop h1/h2 prior decoder | .3228 / .2326 | **.4089 / .3604** |
| teacher-forced posterior（h1/h2） | — | .9334 / .9354 |

- `[INFERENCE]` StageA-Max 显著改善了无观测 prior rollout/open-loop 指标，但这是 StageA 代理信号，**未证明**会转化为 StageB AP；当前 StageB v13/v6 尚未完成 18e。`docs/evidence/balance8_handoff_20261224.md` 也明确警告不能用 StageA 代理指标替代 StageB AP。

### 4.4 训练健康与 H1 因果性

- StageA-Max：342 条 train 日志，3 epoch 完整，`status=completed`/exit code 0（2026-12-25T12:25:48Z）；无 non-finite，`stat_clamped_ratio=0`、KL clamp 0，峰值 memory 20.35 GiB，~2.2 s/iter；ep3 tail：forecast .05604、KL .01775、post .00970、prior .03882、H1 raw .00192、H1 feat .00354、prior/post std .9597/.9251。`[LOG]`
- H1 leak 修正探针：detached-state counterfactual 下，对 `L_h1_raw` 与 `L_h1_feat`，encoder/posterior_mu/posterior_logstd/align_h_deform_conv/align_z_deform_conv 的梯度全部 exact 0.0（8/8 batch）；当前帧图像扰动对 `L_h1_raw` 的 `abs_delta` 中位数 0.0（`L_h1_feat` 约 .000307 来自 detached feature teacher）；核心直接参数（transition/prior_mu/prior_logstd/output_proj）有非零梯度。`[DOC §400.1]` + JSON
- 注意：原始 acceptance summary 第一次报 2 FAIL 是探针把合法 BPTT2 历史帧共享模块梯度误判为 leak；修正后为 38 PASS / 1 WARN / 0 FAIL（WARN 为 `val3_hist_ok_fraction .9892 < .99`）。论文/附录不要引用旧 FAIL。

## 5. 关键训练状态快照（2026-12-27 16:57Z）

| Run | 最后 train 行 | 最后 val | 日志行数 | NaN/Inf train 数字 | 备注 |
|---|---|---|---|---:|---|
| PathC v5c | ep18 iter5700 | ep18 47.0017 | 2052 train / 18 val | 0 | completed；`[LOG]` |
| PathC+IGDR | ep18 iter5700 | ep18 47.1082 | 2394 train / 18 val | 0 | completed（含重复行；13 segments） |
| balance8 Max v2 | ep12 iter4250 | ep11 45.6389 | 1336 / 11 | 0 | active/running，GPU7；继续观察 |
| StageA-Max Max v6 | ep11 iter1300 | ep10 42.5259 | 1166 / 10 | 0 | inactive，2026-12-27 15:30 UTC SIGTERM |
| StageA-Max Max v13 | ep6 iter3400 | ep5 41.6343 | 634 / 5 | 0 | active/running，GPU6；继续观察 |

- 当前 GPU UUID 状态（`nvidia-smi` 2026-12-27 16:39Z）：GPU5/6/7 均 ~24 GB 显存占用、95–100% 利用率；GPU6 v13，GPU7 balance8 Max v2。`[LOG]`/`[INFERENCE]` GPU5 的短预检不应混入正式实验表。
- GPU5 `stageB_v13_h1rel_r20f05_preflight500_20261227` 的 500-iter preflight 已完成：receipt `status=completed, exit_code=0`（2026-12-27T17:02Z），stdout 出现 `PREFLIGHT_STOP iter=500`、`FINISH`；这是短预检，**不是正式 18e**，无 val AP。正式 18e h1rel 尚未发射（docs §413）。`[LOG]`

## 6. 可比性与结论边界

1. **不能用不同卡/不同协议做单变量归因**：
   - `trunk` (GPU6, 18e, init `pretrained_tj4d.pth`) vs `PathC v5c` (GPU7, StageA v5c init, bptt2, aux/consumer) — 至少 7 个变量同时改变。
   - `PathC v5c` (GPU7, snapshot base 05a2019c) vs `PathC+IGDR` (GPU6, base 615be8ba + stale commits, 13 segments/7 failures) — 不是单变量；只能作为混杂参照。
   - `balance8 Max v2` (GPU7, balance8 init, no IGDR, v2 SGCB) vs `Max v13` (GPU6, StageA-Max init, IGDR, new SGCB/history/cell-RMS/prior weights) — 多个变量+跨卡，不能给出“v13 优于 v2”的结论；截至表生成时 v2 11 epochs / v13 5 epochs，均未结束。
2. **已完成的同配置单变量只到 500-iter 机制/梯度预检**：v9/v10/v11/v12/v13 的 forecast/prior 权重单变量校准、SGCB repair、reliability、H1 等只在短预检上比较梯度与健康指标，没有 val AP；不能把这些预检的“gradient share 更平稳”写成 AP 收益。`[DOC §407-§413]`
3. **没有原始 R4Det 官方论文基线复现日志**：`TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py` 的 `load_from` 指向 `work_dirs/TJ4D-R4Det_det3d_2x4_12e-final/epoch_2.pth`，当前工作区不存在该路径；`README.md` Model Zoo 的官方权重 `final_tj4d.pth` 也未在本仓库结果中产生独立验证日志。论文若声称“比原 R4Det +X”，必须先补官方 R4Det 同卡复现或明确引用论文数字并标注来源/口径不同。`[CONFIG]/[DOC]/[UNKNOWN]`
4. **`stageB_v6_readout_balance8init_max_v2` 的负 `loss_sgcb_nll`（约 −0.6）**：来自其旧快照的 SGCB 损失版本；当前工作区 `_sgcb_aux_losses` 已改成非负 fixed-sigma + calibration，v13 日志的 `loss_sgcb_nll` 约 +0.047。不要跨版本直接比较该标量。`[LOG]/[CODE]/[DOC §406-§408]`
5. **`stat_prior_std/stat_posterior_std` 是训练期运行统计，不是 val AP**：v13 当前 0.925/0.890（epoch 6 tail）等只用于健康度；StageB v2 训练末段 prior/post 0.847/0.795（旧快照/分布偏移），需结合配置版本解释。`[LOG]`

## 7. 文档中需要更正的过期数字

| 文档位置 | 过期说法 | 当前独立核验结果 | 处理 |
|---|---|---|---|
| `docs/rssm_stageA_stageB_next_directions_20261222.md` §0 | PathC v5c Peak-3 47.5013（ep12/9/8） | 完整 18e 日志：48.4050（12/16/15），ep16 48.3227 抬高 top-3 | 论文与材料用 48.4050；标注旧值来自 ep17 部分日志 |
| `docs/training_runs_full.md` §381（12-23 补录） | PathC v5c ep1..17，Peak-3 47.5013 | 同上；§384/§406 已记录终态 48.4050 | 不引用 §381 旧 Peak-3 |
| `docs/training_runs_full.md` §400 初次验收 | StageA-Max summary FAIL 2 项 | §400.1 修正探针后 FAIL 0，WARN 1 | 只引用修正后结果 |
| `docs/training_runs_full.md` §404/§413 | StageB Max v6 仍可能被当作 active | unit inactive at 15:30 UTC 27 Dec；10 val epochs，未满 18e | 引用当前状态时标“stopped/partial” |
| `docs/todo.md` / `R4Det.py` 注释 | “baseline config no img_rpn_head” | official_9418d1 有 img_rpn_head/img_roi_head；旧 3D 配置无 | 代码注释不作为架构事实；引用 official 配置事实 |
| `docs/training_runs_full.md` §406 | PathC/IGDR 类别差 | `§406` 给出的 Peak-3 类别差为 Cyclist −1.533、Truck +1.081、Car +0.311、Ped +0.110；本材料独立计算的是各 run Best Val 的类别表（见 §3），两者口径不同 | 保留但标明 Peak-3/Best 口径与跨卡混杂 |

## 8. 结论（可直接写进论文的主表约束）

- 目前能安全写入论文的**完整主结果**只有：trunk 45.9742 / PathC v5c 48.4050，以及作为混杂参照的 PathC+IGDR 47.7604。
- StageB Max v6/v13、balance8 Max v2 均未完成 18e；论文草稿中只能作为“in-progress / preliminary”或放入附录，不能作为最终主张。
- 若论文以“RSSM 模块优于 DGTF/官方基线”为核心，当前证据**不足**：缺原始 R4Det 官方配置同卡复现与 RSSM-vs-DGTF 单变量臂；目前最强可辩护主张是“在 officialized stack 上，predictive RSSM pipeline（含 StageA 预测式预训练与消费者）相对 trunk 有系统级提升”，且需补做干净单变量确认。
