# fw free_nats 激活臂预注册（12e 筛查，2026-12-10）

用户指令（"先试试"）立项。**单变量 = `temporal_fusion.free_nats 1.0 → 0.1`**，
其余与 fwv2abd2 spine 逐字节继承（guard/D2/课程/same_target 全在）。
筛查协议 = dkpdet12e 制式：12e + lr 3e-4（补偿），GPU7 接 dkpdet12e 卡。

## 1. 假设与依据

- 实测：kl_raw ≈ 0.38 << 地板 1.0 → KL 恒为常数、零梯度（机制跑，
  2026-12-10）；前人记录：posterior→prior 塌缩 clamp>99.9% 慢性存在；
- 动力学三条腿中，KL（单步、BPTT0 下本来就有梯度）从未单变量开启过：
  BalanceV1 的 pred 支路是 BPTT0 死代码（§208.8），其 KL 被同一地板吸收，
  且为 bundle；BPTT1 在修复包代码上 matched 判负 −1.95（§150-151），
  bundled BPTT1+KL hook 线索 +0.59 方向为正；
- 本臂假设：**状态的时序通路缺的是可预测性训练信号，不是梯度深度**。

## 2. 判定门（冻结）

| 门 | 判据 |
|---|---|
| **M1（主）** | `stat_kl_raw_mean` 在 ep2-3 前爬上 0.1 地板（KL 真激活） |
| **M2** | posterior→prior 塌缩 clamp 占比显著下降（对照慢性 >99.9%） |
| M3（辅） | 状态时序 AUC（D1/D2 探针同款）ep6/ep12 采样，回升=强信号 |
| AP 无害线 | vs dkpdet12e det 锚：**−1.0 以内**（粗筛；v1 灾难先验 = KL 配错耗 ~3 点，但那是 scale 0.1+floor 0，全尺度+balancing 从未跑过） |
| **毒性哨兵** | **std 双饱和**（min_std 与上界同时顶格 = §218 klonly 教训的配方中毒信号，出现即判负） |

## 3. 纪律

- **bundle 禁令**：只动 floor。kl_scale 保持 1.0、balancing 保持继承、
  guard/课程/D2 一概不动；
- 保护性启动（systemd user unit、--deterministic --seed 0、GPU7 UUID）、
  快照 = 主仓 commit 纯拷贝（规则 11）、发射链显存预断言；
- **12e 读数边界**：慢性病（塌缩/KL）ep1-5 可判；**侵蚀（ep12-14 窗口）
  在 12e 上不可判**——侵蚀相关结论一律留给 24e。

## 4. 判决后的分叉

- M1+M2 过 & AP 无害 → free_nats=0.1 成为后续臂（含 BPTT 臂、方法臂
  下一循环）的新默认；"时序深度"假设（BPTT）必要性下降；
- M1 过 & 状态时序 AUC 仍死 → "消费方缺失"坐实，categorical z 维持否决，
  BPTT 带着明确机制理由上桌（十月的 −1.95 + 本臂证据 = 深度才是缺口）；
- AP 有害 → KL 激活伤 AP 的先验坐实，回到塌缩-保护与时序-信号的
  两难，转机制拆因（哪一类 cell 的 KL 在伤 AP）。

## 5. 已知风险

- KL 激活可能重演 v1 式 AP 损伤（无害线兜底，且本臂是 12e 筛查，代价半卡天）；
- 12e 的 lr 3e-4 补偿与 24e 主线不同口径——筛查结论向 24e 外推时
  标注混杂；
- M2 的塌缩占比需要从现有 stat 里挖或加一行 stats——实现时确认
  post_std==prior_std 的可观测性，不可观测则 M2 降级为 std 分布直方图。
