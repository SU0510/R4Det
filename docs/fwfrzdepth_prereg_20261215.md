# fwv1-基座冻结 depth_net 臂预注册（2026-12-15 凌晨，写于发射前；用户口头批准"按照这样开始，不用过目，全自动推"）

## 1. 假设与变量

- **假设**：depth_net（12.1M 参数，图像→BEV 提升）是可拆的记忆基底。证据：V4 功能干预 revert 后 Δtrain −15.97 ≫ Δval −5.25（3 倍不对称）；深度误差探针 train 特异性优势随训练扩大（prob loss train 优势 0.022→0.040）。
- **变量（唯一）**：`model.freeze_depths=True`——depth_net 冻结在 pretrained_tj4d.pth 初始化，整个 18e 不更新。其余全部继承 fwv1。
- **对照（单变量三同）**：fwv1 = `future_write_v1_18e_20261129`，**同卡 GPU5、同树（恢复自 snapshot/disk-r4det_laca_sgcb_20261105，tree=ec295bd VERIFIED，即 fwv1 的原执行树）、同协议**（nondist 单卡、samples_per_gpu=2、seed 0、deterministic、lr 2e-4、18e、load_from pretrained_tj4d.pth）。

## 2. 判定门（冻结，先于任何读数）

主判据 = 18 轮全部 val 的 Peak-3，对照 fwv1 **46.6240**（ep15/14/16）：

| 结果 | 处置 |
|---|---|
| ≥ 47.12（+0.5） | **成立**：depth_net 记忆可拆且换来泛化，进主线候选 |
| 45.22 – 47.12 | 混杂区不采纳不否决（同配置跨 run 散布 ~1.4） |
| ≤ 44.62（−2.0） | 判负关臂 |

**中段止损（ep10 后）**：ep8–10 均值 vs fwv1 同三轮 **44.819**——≤ **42.82**（−2.0）且 ep10 非三轮最高（无上升趋势）→ 停机入档。正则化类臂收敛偏慢，−2 以内一律跑完。

**机制签名（判定后补，不参与判定）**：train AP 配对（本臂 best epoch vs fwv1 ep15 补测同口径 train AP）——预期本臂 train AP 明显低于 fwv1 且 val 持平/升 = "戒掉记忆、没丢本事"；train 不掉 val 掉 = 冻结只丢了能力（V4 的 −5.25 面兑现）。逐类/逐段账照 §313.3 口径。

**冻结验收（ep1 checkpoint 出后必查）**：depth_net 权重与 pretrained_tj4d.pth 逐位相等——不等于预训练即 freeze 未生效，立即停机排查。

## 3. 发射卫生

- 树：`r4det_fwfreeze_20261215`（git archive 自 `snapshot/disk-r4det_laca_sgcb_20261105`，无 .git）。**stale 豁免记录**：主线已前进 8 天（n3v4 等修复不在此树），本臂刻意用旧树换取与 fwv1 的树同一性——单变量纯度优先，豁免记入本节。
- 入口：`tools/run_arm_systemd_nondist.sh`（wrapper 数学等价于 fwv1 的 train_vod.py 直跑，增加 receipt/审计层，记录为口径差异）。
- unit：transient + `Restart=on-failure`、`RestartSec=30`、`StartLimitIntervalSec=1h`、`StartLimitBurst=5`（夜间防中断）；CVD=GPU5 UUID（GPU-31776cd7-2c41-cc9f-9c2b-5261c893f745）；`--deterministic --seed 0` 由 launcher 注入。
- 磁盘：`checkpoint_config = dict(interval=1, max_keep_ckpts=6)` ≈13G；/data 29G 可容。
- ETA：18 × ~3.95h ≈ **71h → 12-18 早上**（北京时间）。

## 4. 夜间值守（2026-12-15 00:30–08:30，用户睡眠段）

- 每 30 分钟 cron 看门狗：双 unit（emabnfix-gpu6 / fwfrzdepth-gpu5）存活检查 + 死亡自动重启（≤3 次/unit）+ 状态日志。
- 后台 watcher：任一 unit 退出即通知主会话。
- 判读纪律：中段读数只止损不排名；负结果必须做机制归因；所有读数入 `docs/training_runs_full.md`（追加前查尾部 § 号）。
