# 下一步潜力调查：候选级冻结读出 vs 全局 RSSM 预测（2026-10-31）

> 范围：只调查以下五类因果链修复谁最值得先做，不启动新训练、不改模型：
> 全局 posterior 增量目标、h-free predictor、predicted future 进入检测读出、
> 候选/目标区域预测、停止共享 backbone 梯度。
>
> 证据优先级：预注册机制探针 > matched AP > 冻结 checkpoint 反事实 >
> 单次 screen 曲线。单卡 12e 的峰值不作为方法收益。

## 1. 结论

**潜力最大的不是继续改全局 BEV predictor，而是：**

```text
冻结检测器
  + 候选级候选特征（detector RoI）
  + detached RSSM h_t/z_t
  + 只训练候选 quality / geometry consumer
```

也就是把“候选/目标区域预测”与“停止共享 backbone 梯度”合并成一条路线。
但第一步不能同时加入 future residual、geometry 和 multi-step；应以现有
Q-only 三 producer 结果作为控制，只增加 detached `h_t/z_t` 一个变量。

排序：

| 排名 | 路线 | AP 潜力 | 机制证据 | 成本 | 主要风险 | 决定 |
|---:|---|---:|---:|---:|---|---|
| 1 | **候选级 detached state consumer** | 高 | 强 | 中 | 候选特征工程 | **先做** |
| 2 | 候选级 future residual / geometry | 中高 | 中 | 中高 | 与 consumer 叠加过快 | 第二变量 |
| 3 | predicted future 进入全局检测读出 | 中 | 弱 | 中 | 全局残差再次被忽略 | 暂缓 |
| 4 | 全局 posterior 增量目标 | 中低 | 中 | 低 | 机制改善不传到 AP | 仅作探针 |
| 5 | h-free predictor | 低 | 中 | 低 | 直接导致表示不足/塌缩 | 只作消融 |
| - | 继续共享 backbone 端到端叠模块 | 很低 | 已被多项判负 | 高 | 类别 tradeoff、表示损伤 | 停止 |

## 2. 为什么候选级冻结读出排第一

### 2.1 已有唯一跨 producer seed 稳定的 AP 正信号

Q-only ep24 三 producer 的固定 checkpoint 结果：

- Overall 3D moderate 三 seed Δ：`+0.5933/+0.4698/+0.9258`
- 均值：`+0.6630`，3/3 为正
- Overall BEV 均值：`+0.5734`，3/3 为正
- Truck strict 均值：`+2.3912`，3/3 为正
- Car strict 均值：`+0.4804`，2/3 为正
- Ped/Cyc 基本保护，最低 Δ 仅 `−0.0011/−0.0514`
- 参数检查：1,125 个非 Q tensor 逐位不变，只训练了
  `conv_iou.weight/bias` 与监督计数

这说明：

1. 冻结共享表示、只训练小 consumer 可以稳定改善 AP；
2. 收益不依赖重训 backbone；
3. 候选级同框重排是真实有效的消费路径。

证据：`docs/evidence/qonly_ep24_three_producer_20261031.json`、训练记录 §179。

### 2.2 候选级误差本身有很大 headroom

三 seed 基线拆解：

- Car 3D 税 `15.88`，Truck `8.87`，Ped `2.93`，Cyc `1.91`
- 若各类 3D 达到自己的 BEV 水平，Overall 理论上界为 `+7.40`
- Car strict 近失配中 `499/710 = 70.3%` 的 BEV 已过 0.5 线
- 这批 pure-3D 失败中，仅修 z 可救 `62.9%`，排除 xy 后全修可救 `93.4%`

这比继续预测整张 BEV 更直接：未来/时序状态最终应落到候选的质量、
z/h 或尺寸上，而不是先生成一张全局 latent 再由全局残差读出。

### 2.3 全局预测的因果链没有闭合

predictive PPR 12e 的实测：

- 训练侧 `stat_pred_loss` 已降到 `0.0017–0.0044`
- ep8 next-frame：R² gap `−0.0801`、win `0.3482`
- ep12 next-frame：R² gap `−0.0746`、win `0.3610`
- same-frame win 约 `0.75`，next-frame 仅约 `0.35`

这是“当前帧状态回声”而不是未来预测。全局 predictor 即使降低了训练
SmoothL1，也没有让 prior 超过 persistence。

训练记录 §180、证据：
`docs/evidence/balanced_predictive_ppr_prior_prediction_ep8_20261031.json`、
`docs/evidence/balanced_predictive_ppr_prior_prediction_ep12_20261031.json`。

## 3. 五个候选的逐项判断

### A. 全局 posterior 增量目标

建议目标：

```text
Delta_target = sg(mu_q(t+1) - mu_q(t))
Delta_pred   = g(h_t, mu_p)
```

优点：

- 去掉 persistence 已经免费给出的当前 posterior；
- 训练目标与“是否比 persistence 更好”直接对齐；
- 若 prior 无增量信息，零预测是天然对照，解释清楚。

问题：

- 它首先改善的是机制探针，不保证改善检测；
- 输出仍是整张 BEV latent，背景/类别 tradeoff 仍存在；
- 必须回答 `Delta_pred` 通过哪个检测路径被消费。

**判断：值得做一次只读探针，不值得直接做 12e/24e。**

### B. h-free predictor

建议只允许 `mu_p` 进入 future predictor，禁止使用完整 `h_t`。

优点：

- 能直接检验 `mu_p` 是否携带未来信息；
- 失败时会给出明确的“prior 不承载 dynamics”因果结论。

问题：

- 当前 h 维度更大且信息更强，去掉后大概率训练损失变差；
- 很容易把“信息在 h 不在 mu_p”误判成“future predictor 不行”；
- 它是诊断臂，不是最有希望的 AP 方法。

**判断：作为 Delta-target 探针的消融，不单独训练 12e。**

### C. predicted future 进入检测读出

把 `e_hat(t+1)` 从旁路变成 detector readout 的输入。

优点：

- 真正闭合“预测 -> 检测”路径；
- 可证明 future predictor 不是纯辅助正则。

问题：

- 当前 predictor 输出是全局空间特征，近邻帧变化小，容易重现公共图；
- 若直接加到 detector，可能再次出现“新增分支被压小/类别零和”；
- 在 predictor 本身尚未超过 persistence 前，把 e_hat 接入检测没有可靠信息基础。

**判断：只能在候选级、低维、detached 的 consumer 中尝试，不能回到全局加法读出。**

### D. 候选/目标区域预测

把输入限制到检测候选或 GT 邻域，例如：

- candidate `h/z` pooled feature；
- candidate future `Delta score` / `Delta z,h` / `Delta dims`；
- 仅在这些局部 token 上计算预测损失。

优点：

- 避免整张 BEV 被静态背景主导；
- 与 Car z / Truck size / quality 的真实误差结构对齐；
- 可以直接输出 quality 或 geometry residual，AP 传输路径最短。

问题：

- 需要 extract/cache candidate features；
- 如果只做 RoI 池化，可能丢失空间上下文；
- 必须先冻结 detector，避免共享梯度再次造成类别损伤。

**判断：应作为最终方法的消费层，与 E 合并。**

### E. 停止共享 backbone 端到端

优点：

- 直接消除“辅助分支破坏共享表示”的已知失败模式；
- 与 Q-only 三 producer 的稳定正结果完全一致；
- 训练便宜，容易做三 seed 和负控。

问题：

- 单独的 detached 分支只解决优化隔离，不解决输入是否有用；
- 必须加入 `h/z` ablation，否则无法证明 RSSM 状态有贡献。

**判断：最高优先级的安全载体。**

## 4. 推荐的最小实验序列

### F0：Q-only 控制

- 冻结三个 matched producer；
- 使用三 producer 的 Q-only `+0.6630` 作为控制；
- 不重训、不重新选 checkpoint。

### F1：Q-only + detached RSSM state

只增加一个变量：

```text
candidate feature = detector pooled feature + concat(pool(h_t), pool(z_t))
```

要求：

- 检测器、RPN、backbone、existing Q 权重全部冻结；
- `h_t/z_t` 全部 `.detach()`；
- 只训练小 candidate quality consumer；
- 与 F0 使用同一候选、同一 topK、同一 NMS、同一 checkpoint。

建议门：

- Overall 3D 三 producer 均值至少比 Q-only 高 `+0.20`，且 2/3 为正；
- Overall BEV 不下降；
- Ped/Cyc 最低 Δ 不低于 `−0.50`；
- Overall 2D 最低 Δ 不低于 `−0.50`；
- `zero h/z` 与 `shuffle h/z` 负控必须变差，否则不能声称 RSSM 有贡献。

### F2：只在 F1 通过后增加候选级 future residual

第二变量只能是以下之一：

```text
candidate Delta score
candidate Delta z/h
candidate Delta dims
```

不同时加入三者。优先 Car `Delta z/h`，因为它的 oracle headroom 最大且
任务定义最明确。

## 5. 为什么不是先做全局 Delta / h-free / e_hat

三条路都可能给出更漂亮的机制曲线，但当前瓶颈是：

```text
机制信号 -> 候选级 AP
```

而不是：

```text
全局 latent 指标 -> 全局 latent 指标
```

Q-only 已经有 AP 正证据，Car 税已经指出具体几何靶点；先做全局 prediction
实验，即使机制 gate 过了，仍然要重新回答一次“如何传到检测”。这会增加一轮
但不会减少最终工作量。

## 6. 调查结论

**最大潜力：E + D，即冻结检测器后的候选级 RSSM state consumer。**
第一枪应是 F1，不是重新训练全局 RSSM，也不是继续调 predictor。

严格结论：

- 若 F1 相对 Q-only 无增益：该冻结候选 consumer 未提供增量，不推断其它训练目标或端到端路线无效；
- 若 F1 有增益但 F2 无增益：保留 state-conditioned quality，停止 future residual；
- 若 F2 的 Car z/h 机制与 AP 同时过门：才值得扩三 seed 的正式方法。

本调查不做模型修改，不启动训练；下一步只允许先写 F1 的 mini preregistration。
