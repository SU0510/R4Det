# 独立核验的实验结果与可比性台账

> 数据抓取时间：2026-12-28T03:39Z（UTC+8 2026-12-28 11:39；全量审计 03:29–03:45Z）。抓取方式：`find` 唯一清单读取 695 个 `*.log.json`（418 个 run/log 目录、372 个 run 含 train/val、216 个含 val、73 个 val≥18），解析 `mode=='val'` 且含 `pts_bbox/KITTI/Overall_3D_moderate` 的记录；按 mtime 顺序让后续 log 覆盖同 epoch。全量审计见 `paper_materials/training_audit.md`。  
> 指标口径：Peak-3 Mean = 全部 val epoch 中 top-3 等权均值，排序键 `(value, epoch)`（平局取更晚 epoch）；Best = 最大单点 + epoch；ep12–16 mean/median 仅作稳定性体检。所有数字由日志直接计算，不抄录文档结论。`[LOG]`
> 前缀 `*` 表示尚未完成的 18e run：其“Peak-3”只是在当前已有 val epoch 上的临时值，**不能作为论文最终数字**。

## 1. 主结果表（仅保留可回溯到原始日志的 run）

| Run（workdir 简写） | 角色 / 初始化 | 卡位（docs/配置） | 已完成 val epochs | Peak-3 Mean（epoch 号） | Best Val @ epoch | ep12–16 mean / median | 状态 |
|---|---|---|---:|---|---:|---|---|
| `trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209` | 本仓库 mainline trunk；冷 RSSM，`bptt=0`，`free_nats=1.0`，`future_write` on，无 predictive aux/consumer；init `pretrained_tj4d.pth` | GPU6 (docs §309) | 18 | **45.9742**（13/9/14） | **46.7306@13** | 44.9736 / 45.2397 (n=5) | 完成；`[LOG]` 18 val rows |
| `stageB_pathC_v5c_seed0_gpu7_20261220` | StageB PathC v5c；StageA v5c ep3 init；SGCB + history + aligned-prior consumer + prior readout；无 IGDR | GPU7 | 18 | **48.4050**（12/16/15） | **48.8455@12** | 47.9795 / 48.0467 | 完成 18e；`[LOG]`/`[DOC §406]` |
| `stageB_pathC_v5c_igdr_seed0_gpu6_20261222` | PathC v5c + `use_igdr=True`；StageA v5c ep3 init | GPU6 | 18 | **47.7604**（15/14/17） | **48.6158@15** | 47.3470 / 47.1324 | 18 val；13 receipts（7 failed/5 running/1 completed，最终 exit 0）、13 logs；跨卡/跨 snapshot/stale/重启混杂；不可作单变量归因 |
| `stageB_final_B1_seed0_gpu5_20261219` | StageB B1；StageA v4 ep3 init；**history_consumer off**、aligned_prior on、prior_readout on；KL .5/.05 | GPU5 slot | 16 | **45.8460**（9/8/16） | **47.1486@9** | 44.3907 / 44.4708 | 未跑满 18e（日志止于 ep17 iter600；receipt 仍 running；ckpt 8/9/11/15/16）；仅作谱系参考 |
| `stageB_v6_readout_balance8init_max_v2_seed0_gpu7_20261225`* | balance8 ep3 init；StageB Max v2（prior_logstd hinge .02；forecast 1.8/prior .5；无 IGDR） | GPU7 | 14（ep1–14） | 45.8124（13/9/11）* | 45.9747@13* | 未到 ep16 | **active**（03:39Z ep15 iter300），~2.66 s/iter，memory 21138 MiB；旧 snapshot SGCB loss |
| `stageB_v6_readout_stageAmax_max_v6_seed0_gpu5_20261225`* | StageA-Max ep3 init；Max v6（prior_logstd hinge .04；history reliability；aligned gate .5；caps；无 IGDR） | GPU5 | 10（ep1–10） | 44.2586（9/5/8）* | 45.7281@9* | 未到 ep12 | **已停止**：unit inactive；最后 ep11 iter1300；receipt 仍 running（stale）；无最终 18e |
| `stageB_v6_readout_stageAmax_max_v13_seed0_gpu6_20261226`* | StageA-Max ep3 init；Max v13（forecast 1.2/prior .35；IGDR on；SGCB v8+ repair；history cell_rms/reliability；prior_readout input_norm=cell_rms） | GPU6 | 8（ep1–8） | 43.7388（8/7/6）* | 44.6261@8* | 未到 ep12 | **active**（03:39Z ep9 iter250），~2.59 s/iter，memory 20946 MiB；早期轨迹不用于排名 |
| `stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_seed0_gpu5_20261227`* | StageA-Max ep3 init；v13 + H1 raw .20/feat .05/checkpoint + centered reliability（ln .9, T .25） | GPU5 | 2（ep1–2） | 34.0016（2/1）* | 34.2357@2* | 未到 ep12 | **active 正式 18e**（03:39Z ep3 iter1500）；17:26:56Z 启动成功（5 次失败 receipt）；~2.75 s/iter；memory 21034 MiB |

**关键读数（严格口径）**：
- 目前唯一完整的 18e 同协议候选对比是 **PathC v5c**；其 Peak-3 为 48.4050（ep12/16/15），Best 48.8455@ep12，ep12–16 mean/median 47.9795/48.0467。注意 `docs/rssm_stageA_stageB_next_directions_20261222.md` 的 47.5013 是 ep17 时“ep12/9/8”的旧部分结果；`§406` 已在 ep18 完成后改为 48.4050。
- **PathC+IGDR−PathC = −0.6446 Peak-3**，但跨卡（GPU7 vs GPU6）、跨 snapshot（base 05a2019c vs 615be8ba + stale commits）、运行段/allocator 变更，**不能**据此判定 IGDR 有害或有益；`§406` 只建议保留为混杂参照。
- **trunk 45.9742 vs PathC 48.4050** 差值大，但两者至少同时改变了：RSSM `bptt0→2`、`free_nats 1→0`、future_write off、新增 forecast/posterior/prior/consumer、prior readout、StageA 初始化，且卡位不同（GPU6 vs GPU7）；trunk 未设置 `align_offset_mode`（默认 `current_and_state`），PathC 是 `state_only`。`[INFERENCE]` 只能写成“officialized + predictive RSSM pipeline 相对 trunk 的系统级差距”，不能写成“RSSM 单独 +2.4”。
- **本次 raw 审计补出的其它 run**：B1 16 val（history off）、PathB v5b 11 val（history/aligned off）、frozen RSSM PathC 3 val、predpretrain StageB n3pkg 10 val；历史 18e/24e 还含 `future_write_v1` 46.6240、`fwv2abd2_24e` 46.6502、`horizon_h2` 46.1169、`dkpdet` 45.0699、`official_parity...gpu6base_det` 45.9064、`sgcbv1_repro` 45.7505 等（协议/初始化/epoch 各不相同，不能混入主表；详见 `training_audit.md` §3）。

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

### 2.4 B1 final（16 val，partial）
```
e1=35.1567 e2=33.9476 e3=41.9924 e4=39.2409 e5=38.7638 e6=42.3749
e7=45.0140 e8=45.2955 e9=47.1486 e10=44.2458 e11=45.0160 e12=43.2333
e13=44.3507 e14=44.4708 e15=44.8047 e16=45.0938
```
- Best 47.1486@9；Peak-3 45.8460（9/8/16）；ep12–16 44.3907/44.4708。log 止于 ep17 iter600，receipt 仍 running；config：StageA v4 init，`history_consumer.enabled=False`、`aligned_prior_consumer.enabled=True`、`prior_readout.enabled=True`、KL .5/.05；**非完成 18e**。

### 2.5 balance8-init Max v2（进行中，ep1–14）
```
e1=34.1222 e2=32.3384 e3=36.9458 e4=39.1856 e5=42.2791 e6=42.9002 e7=41.8139
e8=44.3110 e9=45.8237 e10=44.2401 e11=45.6389 e12=44.9340 e13=45.9747 e14=45.2573
```
- 当前 Best 45.9747@13；临时 Peak-3 45.8124（13/9/11）；03:39Z 处于 ep15 iter300（active），memory 21138 MiB，~2.66 s/iter；未到 ep16。
- 该 run 使用 balance8 init（不是 StageA-Max init），且与 v13 同时差 forecast/prior 权重、history norm、aligned gate、IGDR/SGCB 修复与卡位；log `loss_sgcb_nll` 为旧 snapshot 公式负值（-0.62555），不能按当前公式解读。

### 2.6 StageA-Max init Max v6（已停机，ep1–10）
```
e1=29.6046 e2=32.7165 e3=38.1167 e4=37.4044 e5=43.7789 e6=41.4588
e7=42.2516 e8=43.2688 e9=45.7281 e10=42.5259
```
- 当前 Best 45.7281@9；可用 val 临时 Peak-3 44.2586（9/5/8）；没有 18e 结论。训练末端 ep11 iter1300 附近被 TERM；原因在当前 `training_runs_full.md` 只记“GPU5 v6 unit inactive，释放 GPU5 做 h1rel 预检”，没有正式“判负/止损门”结论，`[UNKNOWN]` 原因属操作调度而非已完成的 AP 判负。

### 2.7 StageA-Max init Max v13（进行中，ep1–8）
```
e1=32.4368 e2=36.9756 e3=39.1824 e4=38.0787
e5=41.6343 e6=43.0238 e7=43.5665 e8=44.6261
```
- 当前 Best 44.6261@8；临时 Peak-3 43.7388（8/7/6）；仅 8 个 val，不能与完整 18e 排名。03:39Z GPU6 active ep9 iter250，memory 20946 MiB；日志无 nonfinite，无 H1 loss（`loss_rssm_strict_history_h1=None`）。
- `Max v13` 使用 StageA-Max ep3 init、IGDR on、history cell_rms/reliability prior_logstd、aligned gate .5、prior_readout input_norm=cell_rms；SGCB 为 v8+ 公式（`loss_sgcb_nll`≈0.04）。

## 3. 逐类别拆解（Best Val，直接用 `pts_bbox/KITTI/*_3D_moderate_{loose,strict}` 复算）

| Run（Best epoch） | Ped loose | Cyc loose | Car strict | Truck strict | Overall 3D moderate |
|---|---:|---:|---:|---:|---:|
| trunk @13 | 29.4188 | 55.7056 | 63.8162 | 37.9819 | 46.7306 |
| PathC v5c @12 | 29.2737 | 64.0303 | 64.8570 | 37.2209 | 48.8455 |
| PathC+IGDR @15 | 29.5112 | 61.6937 | 64.7053 | 38.5530 | 48.6158 |
| B1 final @9 | 32.3002 | 54.3281 | 63.6368 | 38.3293 | 47.1486 |
| PathB v5b @9 | 30.3832 | 57.8390 | 61.6880 | 34.8976 | 46.2019 |
| balance8 Max v2 @13 | 28.1139 | 54.2392 | 63.4625 | 38.0831 | 45.9747 |
| StageA-Max Max v6 @9 | 31.7042 | 54.7025 | 63.0824 | 33.4232 | 45.7281 |
| StageA-Max Max v13 @8 | 28.1418 | 60.2182 | 62.5478 | 27.5966 | 44.6261 |
| v13-h1rel r20f05 @2 | 19.3399 | 51.8195 | 45.2246 | 20.5589 | 34.2357 |

> 上表四类键与 Overall 严格满足四数平均；此前 root 的类别表曾错误混用列/数值（例如把整体 easy/hard 或其他 run 数值填入），本版以 raw keys 重新计算。不同 best epoch 不能作因果拆解。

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

- `[INFERENCE]` StageA-Max 显著改善了无观测 prior rollout/open-loop 指标，但这是 StageA 代理信号，**未证明**会转化为 StageB AP；当前 StageB v13（8 val）/v2（14 val）/h1rel（2 val）仍在运行，v6 停于 10 val。`docs/evidence/balance8_handoff_20261224.md` 也明确警告不能用 StageA 代理指标替代 StageB AP。

### 4.4 训练健康与 H1 因果性

- StageA-Max：342 条 train 日志，3 epoch 完整，`status=completed`/exit code 0（2026-12-25T12:25:48Z）；无 non-finite，`stat_clamped_ratio=0`、KL clamp 0，峰值 memory 20.35 GiB，~2.2 s/iter；ep3 tail：forecast .05604、KL .01775、post .00970、prior .03882、H1 raw .00192、H1 feat .00354、prior/post std .9597/.9251。`[LOG]`
- H1 leak 修正探针：detached-state counterfactual 下，对 `L_h1_raw` 与 `L_h1_feat`，encoder/posterior_mu/posterior_logstd/align_h_deform_conv/align_z_deform_conv 的梯度全部 exact 0.0（8/8 batch）；当前帧图像扰动对 `L_h1_raw` 的 `abs_delta` 中位数 0.0（`L_h1_feat` 约 .000307 来自 detached feature teacher）；核心直接参数（transition/prior_mu/prior_logstd/output_proj）有非零梯度。`[DOC §400.1]` + JSON
- 注意：原始 acceptance summary 第一次报 2 FAIL 是探针把合法 BPTT2 历史帧共享模块梯度误判为 leak；修正后为 38 PASS / 1 WARN / 0 FAIL（WARN 为 `val3_hist_ok_fraction .9892 < .99`）。论文/附录不要引用旧 FAIL。

## 5. 关键训练状态快照（2026-12-28 03:39Z）

| Run | 最后 train 行 | 最后 val | 日志行数 | NaN/Inf train 数字 | 备注 |
|---|---|---|---|---:|---|
| trunk | ep18 iter5700 | ep18 44.5878 | 2056 / 18 | 0 | completed；2 日志段；ckpt 13/18 |
| PathC v5c | ep18 iter5700 | ep18 47.0017 | 2052 / 18 | 0 | completed；1 receipt；ckpt 16–18 |
| PathC+IGDR | ep18 iter5700 | ep18 47.1082 | 2394 / 18 | 0 | 13 logs/receipts（7 failed/5 running/1 completed）；ckpt 16–18 |
| balance8 Max v2 | ep15 iter300 | ep14 45.2573 | 1603 / 14 | 0 | active/running，GPU7；Peak-3 45.8124（13/9/11） |
| StageA-Max Max v6 | ep11 iter1300 | ep10 42.5259 | 1166 / 10 | 0 | inactive（stale receipt running）；最后 log 15:27Z |
| StageA-Max Max v13 | ep9 iter250 | ep8 44.6261 | 918 / 8 | 0 | active/running，GPU6；Peak-3 43.7388（8/7/6） |
| v13-h1rel r20f05 | ep3 iter1500 | ep2 34.2357 | 259 / 2 | 0 | active/running，GPU5；正式 18e；5 次失败启动后 17:26:56Z running |

- 2026-12-28T03:39Z 三个 systemd unit 均为 `active/running`（GPU5 h1rel、GPU6 v13、GPU7 v2）；`Max v6` unit inactive。`receipt.status=="running"` 对 B1/PathB/v6 等旧 run 可能是 stale，需与 systemd/最后 train 行核对。
- 500-iter preflight `stageB_v13_h1rel_r20f05_preflight500_20261227` 已于 2026-12-27T17:02Z completed/exit0；它与 17:26:56Z 启动的正式 `stageB_v6_readout_stageAmax_max_v13_h1rel_r20f05_seed0_gpu5_20261227` 是不同目录。`[LOG]`
- 本次 raw audit 额外核验：`B1`（16 val，log 止于 ep17 iter600，receipt running）、`PathB v5b`（11 val，log 止于 ep12 iter350）、`frozen RSSM PathC`（3 val，completed）、`predpretrain StageB n3pkg`（10 val）、`fwbptt2`（17 val）、`fwfrzdepth`（16 val）、`emabnfix`（训练到 ep18 但只有 8 val）等；详见 `training_audit.md` §3/§4。

## 6. 可比性与结论边界

1. **不能用不同卡/不同协议做单变量归因**：
   - `trunk` (GPU6, 18e, init `pretrained_tj4d.pth`) vs `PathC v5c` (GPU7, StageA v5c init, bptt2, aux/consumer) — 至少 7 个变量同时改变。
   - `PathC v5c` (GPU7, snapshot base 05a2019c) vs `PathC+IGDR` (GPU6, base 615be8ba + stale commits, 13 segments/7 failures) — 不是单变量；只能作为混杂参照。
   - `balance8 Max v2` (GPU7, balance8 init, no IGDR, v2 SGCB) vs `Max v13` (GPU6, StageA-Max init, IGDR, new SGCB/history/cell-RMS/prior weights) — 多个变量+跨卡，不能给出“v13 优于 v2”的结论；截至 03:39Z v2 14 val / v13 8 val / h1rel 2 val，均未结束；`h1rel` 与 `v13` 还差 H1 与 centered reliability 两项。
2. **已完成的同配置单变量只到 500-iter 机制/梯度预检**：v9/v10/v11/v12/v13 的 forecast/prior 权重单变量校准、SGCB repair、reliability、H1 等只在短预检上比较梯度与健康指标，没有 val AP；不能把这些预检的“gradient share 更平稳”写成 AP 收益。`[DOC §407-§413]`
3. **没有原始 R4Det 官方论文基线复现日志**：`TJ4D-R4Det_det3d_2x4_12e_official_9418d1.py` 的 `load_from` 指向 `work_dirs/TJ4D-R4Det_det3d_2x4_12e-final/epoch_2.pth`，当前工作区不存在该路径；`README.md` Model Zoo 的官方权重 `final_tj4d.pth` 也未在本仓库结果中产生独立验证日志。论文若声称“比原 R4Det +X”，必须先补官方 R4Det 同卡复现或明确引用论文数字并标注来源/口径不同。`[CONFIG]/[DOC]/[UNKNOWN]`
4. **`stageB_v6_readout_balance8init_max_v2` 的负 `loss_sgcb_nll`（约 −0.626）**：直接核对 v2 snapshot `sgcb_head.py`：旧公式 `0.5*(res^2*exp(-logvar)+logvar)` 在零残差/负 logvar 时可负；当前工作区公式已改成 fixed-sigma + calibration，v13 末段 `loss_sgcb_nll` 约 +0.04。不要跨版本直接比较该标量。`[LOG]/[CODE]`
5. **`stat_prior_std/stat_posterior_std` 是训练期运行统计，不是 val AP**：只用于健康度；StageB v2/v13/h1rel 的数值需结合 config/版本解释。`[LOG]`
6. **当前 raw audit 发现遗漏/过时项**：此前未收录 PathB v5b、frozen RSSM PathC、predpretrain StageB、`fwfrzdepth`、`fwbptt2`、`emabnfix`、`future_write_v1` 等；B1 实际 history off/aligned on；h1rel 正式 18e 已启动；详见 `training_audit.md` §8。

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
- StageB Max v6（走10 val 停止）、v2（14 val）、v13（8 val）、v13-h1rel（2 val）均未完成 18e；B1（16 val）、PathB（11 val）、frozen（3 val）、predpretrain StageB（10 val）等为 partial；论文草稿中只能作为“in-progress / preliminary”或放入附录，不能作为最终主张。
- raw audit 另发现 73 个 val≥18 的历史 completion（很多为 legacy 24e/早期栈，协议不同）；它们不能混入 current 18e 主表，但可作为附录/消融线索，详见 `training_audit.md` §3。
- 若论文以“RSSM 模块优于 DGTF/官方基线”为核心，当前证据**不足**：缺原始 R4Det 官方配置同卡复现与 RSSM-vs-DGTF 单变量臂；目前最强可辩护主张是“在 officialized stack 上，predictive RSSM pipeline（含 StageA 预测式预训练与消费者）相对 trunk 有系统级提升”，且需补做干净单变量确认。
