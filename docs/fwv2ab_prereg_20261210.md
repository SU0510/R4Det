# fw v2 方法臂预注册：Temporal State Programming v2（A 课程化 + B 逐类梯度守护 + D2 漏检加权，24e）

2026-12-10 夜间审查定稿；**同日晨用户裁决 D2 并入方法臂**（原"D2 追加臂"
序列取消，A+B 成为后续消融行）。发射前冻结。设计全文与证据总账：
`docs/fw_v2_design_20261210.md`（§2 探针账本 14 项全部可回查）。

## 1. 臂定义

- **基座**：laca + sgcb(dk) + fw 包（n3pkg 版键）+ n3v4 树原生 BN 闭合，
  与 trunk 臂同 spine；
- **唯一变量组（相对 trunk n3pkg@18e）**：
  1. `edge_layout='same_target'` + `e1_weight=2.0 / e2_weight=1.0`
     （n3pkg 本无 same_target——trunk 用 consecutive；h2 的 horizon 结构进场）；
  2. **A**：`FWE2CurriculumHook(start_epoch=4, end_epoch=10, max_scale=1.0)`
     ——E2 权重前 4 epoch 为 0，ep4-10 线性爬坡，之后满额；
  3. **B**：`class_grad_guard`（share_cap 模式，share_max=0.4，w_min=0.05，
     EMA γ=0.9，每 1500 写迭代测量一次，热身 500 迭代）——
     **同时 `e2_neg_class_balance=False`**（B 替代损失级配平，#6/§1.4b/§299 链）；
  4. **D2**：`miss_weight`（tilt=0.5，clip [0.5, 2.0]，num_classes=4）——
     难度源 = det 头自己的 `conv_cls` 读源帧 BEV 特征（1×1 卷积对布局精确），
     对象寻址采样至 GT 中心、类通道 anchor 维取 max，s_i∈[0,1] 全程 detached；
     正例行 w_i ∝ (1−λ)+λ·(d_i/d̄) 保均值归一（clip 为软带，均值 1 是硬约束，
     写损失总质量不变），负例/无效行权重 1；难度头缺失/形状不符 → 全 1 回退
     且记 fallback 统计；guard 测量支路 = 含 D2（被控对象）、不含 guard 自身
     权重（控制器不观察自身）；
  5. **24e**（E1 AUC 未饱和 + 双臂 ep18 未拐头 + E2 需低 lr 学段）；
- **协议**：GPU5（fwv1 46.6240 同卡对照在场）、nondist（fw 家族契约）、
  `--deterministic --seed 0`、bs2×GA6、interval=1、cosine 随 24e 自动缩放
  （N4 24e 先例）、快照 = 主仓 commit `<发射时 HEAD>` 纯拷贝（规则 11）。

## 2. 判定门（冻结）

| 门 | 判据 |
|---|---|
| **主判据** | Peak-3 Mean（唯一口径，同值取 epoch 靠后者，写均值+3 epoch 号） |
| v2 成立 | Peak-3 ≥ fwv1 + 1.0 = **47.6** |
| 无害线 | Peak-3 ≥ fwv1 − 0.5 = 46.1 |
| 逐类 | Cyc 修复为焦点（h2 −1.05 / n3 −4.36 是损伤锚） |
| **机制门 1（B）** | E2 AUC 纵向**不再倒退**（§299：0.847@ep12 → 0.772@ep18 的侵蚀签名消失 = B 防侵蚀兑现） |
| **机制门 2（D2）** | 终态 D2 探针：难例正例存在性 AUC > 0.590 锚（fwv1 ep14，#12）或难例-易例 logit 缺口自 −2.84 收窄；探针照 §298 惯例发射 |
| 稳定性体检 | ep14-20 窗口均值/中位数（仅体检，不参与排名） |

**归因注记**：三组件一锅端，Peak-3 过门只证组合；组件级归因靠消融表
（A+B 行 = 方法臂 − D2，后续同卡补跑）与机制门分解。

## 3. 论文消融表（方法臂成立后补，同卡同协议）

det-24e / fwv1-24e（对照两行）/ **h2@24e（"包无调度"行——A 的直接证据）**
/ A-only / A+B（=方法臂−D2）。若 dkpdet12e（12-11 出数）验证 12e 筛查制式，
消融行用 12e 省一半卡时。

## 4. 发射前检查单

1. ☑ 夜间探针全链出数（Q1/Q2/Q3/D2/Q4）→ 设计稿证据 #12/#13/#14 回填；
2. ☑ D2 定案：P4 GO（#12）→ **用户裁决 2026-12-10 晨：D2 并入方法臂**
   （实现 `me_rssm/fw_miss_weight.py` 14/14 单测 + fusion/R4Det 接线）；
3. ☑ v2 GPU 集成冒烟（A+B，S1-S6 全 PASS @02:16Z：guard 实测
   Car→0.406≈理论 0.419；另抓出并修复 stats pos_weight 零权重除零）；
   **A+B+D2 扩展冒烟（S1-S8）另行执行中**，过门才进第 4 项；
4. ☐ 几百 iter 机制验证跑（GPU5，真实 config）：损失有限、D2 权重统计
   在界且 fallback=0、guard 测量照常、速度开销可接受；
5. ☑ 快照创建：主仓 commit `95d4bc8` 纯拷贝（排除 .git）→
   `/data/lurui/source/r4det_fwv2abd2_20261210/`；
6. ☑ `tools/launch_fwv2ab_gpu5_20261210.sh` 执行 → systemd 验收五项
   **全过**（active/running，MainPID 4150894，cgroup=app.slice，GPU5
   UUID，receipt running + Epoch[1][50] 首迭代损失有限 @04:49Z，
   2.33 s/iter，eta 3d16h）；发射插曲（幽灵 CUDA context 熔断一次，
   用户清卡重发）见 training_runs_full.md §303。
   **§303 参数核验 caveat**：config `load_from` 指向 workspace 的
   pretrained_tj4d.pth（快照外）——启动时一次性读取，已消费进显存，
   运行期零风险；launch 脚本已补 load_from 存在性断言防未来静默裸奔。

## 5. 已知风险（发射前声明）

- 三组件一锅端：若不过门，归因需消融行补跑（A+B 行已列）；若过门，
  D2 的独立贡献由机制门 2 + 消融行共同支撑，单臂不能归因 D2；
- D2 难度源 = conv_cls 读**未精炼**的源帧特征（头常规消费精炼后特征），
  分布有偏——但难度只需单调可用信号，且全程 detached 不进梯度；
  难度头自身仍在正常训练，信号随训练演进（有意为之：难度 = 当前检测器
  的盲区）；
- B 的守护可能同时压掉 Cyc 的写入收益（AUC 0.858 可学性最好的类之一）——
  净效应判读：Cyc det 修复 > 写收益损失才净正；
- E2 爬坡起点 e0=4 依赖"E1 早期已建立状态可写性"（h2 的 E1 bce ep4 已
  <0.003）；若方法臂早期 E1 显著慢于 h2，爬坡时间线作废风险——机制门
  探针（E1 AUC 轨迹）覆盖；
- 24e 的 +1 天卡时；trunk（GPU6，12-12 出数）出数前方法臂结论不带
  dkpdecoded 组合的解释。
