# fw v2 方法臂预注册：Temporal State Programming v2（A 课程化 + B 逐类梯度守护，24e）

2026-12-10 夜间审查定稿；发射前冻结。设计全文与证据总账：
`docs/fw_v2_design_20261210.md`（§2 探针账本 13 项全部可回查）。

## 1. 臂定义

- **基座**：laca + sgcb(dk) + fw 包（n3pkg 版键），与 trunk 臂同 spine；
- **唯一变量组（相对 trunk n3pkg@18e）**：
  1. `edge_layout='same_target'` + `e1_weight=2.0 / e2_weight=1.0`
     （n3pkg 本无 same_target——trunk 用 consecutive；h2 的 horizon 结构进场）；
  2. **A**：`FWE2CurriculumHook(start_epoch=4, end_epoch=10, max_scale=1.0)`
     ——E2 权重前 4 epoch 为 0，ep4-10 线性爬坡，之后满额；
  3. **B**：`class_grad_guard`（share_cap 模式，share_max=0.4，w_min=0.05，
     EMA γ=0.9，每 1500 写迭代测量一次，热身 500 迭代）——
     **同时 `e2_neg_class_balance=False`**（B 替代损失级配平，#6/§1.4b/§299 链）；
  4. **24e**（E1 AUC 未饱和 + 双臂 ep18 未拐头 + E2 需低 lr 学段）；
- **协议**：GPU5（fwv1 46.6240 同卡对照在场）、nondist（fw 家族契约）、
  `--deterministic --seed 0`、bs2×GA6、interval=1、cosine 随 24e 自动缩放
  （N4 24e 先例）、快照 = 主仓 commit `fec794f` 纯拷贝（规则 11）。

## 2. 判定门（冻结）

| 门 | 判据 |
|---|---|
| **主判据** | Peak-3 Mean（唯一口径，同值取 epoch 靠后者，写均值+3 epoch 号） |
| v2 成立 | Peak-3 ≥ fwv1 + 1.0 = **47.6** |
| 无害线 | Peak-3 ≥ fwv1 − 0.5 = 46.1 |
| 逐类 | Cyc 修复为焦点（h2 −1.05 / n3 −4.36 是损伤锚） |
| **机制门** | E2 AUC 纵向**不再倒退**（§299：0.847@ep12 → 0.772@ep18 的侵蚀签名消失 = B 防侵蚀兑现）；方法臂终态 AUC 探针照 §298 惯例发射 |
| 稳定性体检 | ep14-20 窗口均值/中位数（仅体检，不参与排名） |

## 3. 论文消融表（方法臂成立后补，同卡同协议）

det-24e / fwv1-24e（对照两行）/ **h2@24e（"包无调度"行——A 的直接证据）**
/ A-only / A+B（=方法臂−D2）。若 dkpdet12e（12-11 出数）验证 12e 筛查制式，
消融行用 12e 省一半卡时。

## 4. 发射前检查单

1. ☐ 夜间探针全链出数（Q1/Q2/Q3/D2/Q4）→ 设计稿证据 #12/#13 回填；
   B 的 mode/share_max 若需改按 Q1 读数改（改参不改结构，不重开设计）；
2. ☐ D2 定案：P4 GO → 方法臂照 §3.5 加 (iv)（实现另排）；NO-GO → A+B 照发；
3. ☑ v2 GPU 集成冒烟（`tools/smoke_fwv2ab_20261210.py`，报告
   `docs/evidence/fw_v2_probe_night_20261209/fwv2ab_gpu_smoke.json`，
   S1-S6 全 PASS @2026-12-10T02:16Z：guard 实测 Car→0.406≈理论 0.419，
   e2_scale=0 时 e2 权重 0.0/e1 2.0，损失有限）；冒烟另抓出并修复
   stats pos_weight 零权重除零（curriculum ep0-4 会崩训练，已修）。
4. ☐ 快照创建：`cp -a`（排除 .git）主仓 HEAD →
   `/data/lurui/source/r4det_fwv2ab_20261210/`；记录"快照 = 主仓 commit
   `<SHA>` 拷贝"；
5. ☐ `tools/launch_fwv2ab_gpu5_20261210.sh` 执行 → systemd 验收五项
   （ActiveState/MainPID/cgroup=app.slice/GPU5 UUID/receipt running +
   首迭代有限）。

## 5. 已知风险（发射前声明）

- B 的守护可能同时压掉 Cyc 的写入收益（AUC 0.858 可学性最好的类之一）——
  净效应判读：Cyc det 修复 > 写收益损失才净正；
- E2 爬坡起点 e0=4 依赖"E1 早期已建立状态可写性"（h2 的 E1 bce ep4 已
  <0.003）；若方法臂早期 E1 显著慢于 h2，爬坡时间线作废风险——机制门
  探针（E1 AUC 轨迹）覆盖；
- 24e 的 +1 天卡时；trunk（GPU6，12-12 出数）出数前方法臂结论不带
  dkpdecoded 组合的解释。
