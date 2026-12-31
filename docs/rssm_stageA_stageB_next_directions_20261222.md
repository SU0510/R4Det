# RSSM StageA/StageB 后续尝试方向（2026-12-22）

> 定位：记录当前明显候选收口后，RSSM 侧仍然值得验证、但不应无边界堆叠的两个方向。
> 不是现在立即替换主配置；前置仍是 StageA v5d-AB 验收与初始化选择、PathC+IGDR 结果、StageB 消费 `prior_logstd`。
> 正式对照必须固定同一物理卡和同协议，或固定同一组三卡并先重跑三卡 baseline；主判据仍为 Peak-3 Mean。

## 0. 当前参照与约束

- StageB PathC v5c：Best `48.8455 @ ep12`，Peak-3 Mean `47.5013`（ep12/9/8）。
- StageB B1：Best `47.1486 @ ep9`，Peak-3 Mean `45.8460`（ep9/8/16）。
- trunk 参照：Peak-3 `45.9742`。
- StageA v5d-AB 已在 GPU5 启动，训练完成后由 `stageA-v5d-AB-accept-gpu5.service` 自动做 val3、prior-structure、rollout 和隔离 8-batch 梯度验收（8 个单 batch 子进程 + merge，不直接 8-batch）。
- StageB PathC+IGDR 目前在 GPU6 作为早期筛选；它与 GPU7 PathC 是跨卡参照，不能作为最终严格单变量结论。

## 1. 先做完的明显候选

1. **选最好的 StageA 初始化**：完成 v5d-AB 的 val3 / prior_structure / rollout / 梯度验收，与 v5c、A、B、C 比较；不要只看单个 AP。
2. **StageA -> StageB 初始化对照**：用选出的 StageA checkpoint 接 PathC，保持 StageB 其他配置不变；换初始化后重新做 500-iter 梯度探针，不直接照搬旧权重配比。
3. **StageB 消费 `prior_logstd`**：当前 history/aligned prior 读出主要消费 `prior_mu`，`prior_logstd` 基本仍靠 KL；若 StageA 已把 logstd 训好，需要确认 StageB 是否真的使用它（例如 reliability 门控或 prior occupancy logstd 监督）。
4. **IGDR 组合**：只有 GPU6 早期趋势显示明确正信号后，才在正式协议下做“最好 StageA + PathC + IGDR”；IGDR 只允许进入当前帧观测/检测路径，不能进入因果 prior 分支。

## 2. 候选 A：history consumer 的门控/归一化

### 2.1 当前实现

`MotionAlignedRSSMFusion.strict_history_residual` 当前是：

```text
h_prev, z_prev（当前帧融合之前的历史状态）
  -> h_next = transition([z_prev, zero_action], h_prev)
  -> mu_p = prior_mu(h_next)
  -> s_raw = output_proj(mu_p)
  -> channel_rms: s_norm = s_raw / rms_{H,W}(s_raw)
  -> gate_logits = history_gate(s_norm) * gate_scale
  -> gate = tanh(gate_logits)   [当前配置]
  -> residual = gate * s_norm
  -> bev_feats = bev_feats + residual
```

当前配置：

- `history_consumer.enabled=True`
- `norm='channel_rms'`
- `gate_activation='tanh'`
- `gate_scale=1.0`
- `checkpoint=True`
- `history_gate` 是 `C -> C` 的 1x1 Conv，权重和 bias 零初始化（初始化时严格恒等）。

### 2.2 为什么可以改

`channel_rms` 只按 H×W 去除每个通道的 RMS，**没有去均值、没有可学习 affine**；而 BEV 非常稀疏，全局 RMS 会被空背景和少数高响应格子的相对占比影响。`tanh` 门在训练后也可能饱和或长期接近 0。另一方面，aligned prior 的 `_ReliabilityGate` 已使用 reliability/consistency，但 strict history consumer 当前只看 `s_norm`，没有使用 `prior_logstd`。

### 2.2.1 现有 PathC v5c 的 CPU 只读观测（2026-12-22）

来源：`/data/lurui/work_dirs/stageB_pathC_v5c_seed0_gpu7_20261220/20261220_070151.log.json` 的 train 行。

- `stat_arch_history_gate_abs_mean`：`0.02345`（iter 50）→ `0.45197`（ep14），末段约 `0.44–0.45`；
- `stat_arch_history_gate_abs_max`：`0.48492` → `1.0`，后期 saturate；
- `stat_arch_history_residual_norm`：`331.9` → `3981.7`；
- `stat_arch_history_s_raw_norm`：`6004.5` → `9278.6`；
- `stat_arch_history_s_norm_norm`：始终 `5237.06201`（`channel_rms` 后固定）；
- `stat_arch_aligned_prior_reliability_mean`：`0.5107` → `0.5861`；`stat_arch_aligned_prior_consistency_mean` 始终 `1.0`。

判读：history consumer 不是死分支，gate 已明显打开；`tanh` gate 的 max 后期碰到 1.0，存在饱和候选；`channel_rms` 的固定尺度与 strict history gate 未接入 `prior_logstd` reliability 是后续可以直接验证的两个点。

### 2.3 候选实验（一次只做一个）

- **归一化**：`channel_rms` vs `none` vs mean-centered RMS vs 可学习 per-channel affine（γ/β，初始 1/0）。
- **门控标定**：先看 `gate_abs_mean/max`、`residual_norm`、`s_raw_norm/s_norm_norm`；如果 tanh 饱和，比较减小 `gate_scale` / linear；如果 gate 长期近 0，检查 branch-off 与梯度，而不是盲目加 gate。
- **可靠性门控**：在 strict history 分支计算 `prior_logstd`，用 `reliability = 1/(1+exp(mean(logstd_p)))` 之类的统计量调制 gate；只使用历史状态，绝不引入当前帧 feat 或 posterior consistency。
- **可选空间上下文**：当前 gate 是 1x1；若诊断显示局部上下文不足，再考虑 3x3 或全局池化，优先级最低。

### 2.4 实施边界与验收

- strict history 分支保持无当前帧特征泄漏；不要复制 aligned prior 的当前帧对齐或 posterior consistency。
- 保持 gate 零初始化，确保初始化行为等价。
- 先只读统计现有 PathC checkpoint 的 gate 饱和、残差值、历史分支 branch-off、`L_det_box` 对 prior_mu/transition/history_gate 的梯度份额。
- 先做 300-iter smoke + 梯度/泄漏探针；通过后再正式训练。
- 判据：Peak-3、gate/residual 诊断、history branch-off、梯度份额；没有稳定收益就停，不要同时改多 horizon。

## 3. 候选 B：多 horizon prior/rollout 监督

### 3.1 当前实现与 BPTT2 的关系

当前 StageA 是 `seq_len=3`、`rssm_bptt_steps=2`：3 帧序列、2 次状态转移，历史帧在 checkpointed 状态链中带 per-frame KL/forecast 监督。这里的训练前向仍然在每个观测帧使用当前帧 feat/encoder/posterior（teacher forcing），不是“完全没有未来观测”的开环预测。

当前监督：

- `forecast_occ`：从 `h_{t-1}` 预测当前帧 occupancy（1-step）。
- `prior_occ`：从当前 prior `(h_t, mu_p/logstd_p)` 重建当前帧 4 通道 raw radar。
- `probe_prior_rollout_20261219.py`：只读诊断，从当前起始状态沿 `h_{t+1} = transition([z_t,0], h_t)`、`z_{t+1} = prior_mu(h_{t+1})` 无观测地滚 K=1/2/3，用未来帧 raw radar 目标评分；它目前不是训练损失。

**BPTT2 不等于开环多步监督**：

- BPTT2 是**基于观测的 3 帧 teacher-forced 图**，梯度跨 2 次状态转移，但中间帧有观测纠偏，且损失是每帧当前目标；
- 多 horizon 监督要求从同一历史状态出发，**不输入中间/未来帧特征**，只靠 transition + prior 滚 K 步，再对每个未来帧的未来 raw radar 目标算损失；
- 两者可以共用 transition/prior/head，但优化目标和测试条件不同。

### 3.2 候选设计

在 StageA（优先）增加开环 prior-only rollout：

```text
给定 h_t, z_t
for k = 1..K:
    h_{t+k} = transition([z_{t+k-1}, 0], h_{t+k-1})
    z_{t+k} = prior_mu(h_{t+k})    # 可选：训练时用 prior_logstd 采样
    用 head 预测未来帧 occupancy / velocity / height z / RCS
```

关键约束：

- 未来帧 raw radar 只作为 target，不进入 encoder、alignment 或 posterior；
- horizon 先做 `K=2` 或 `K=2/3`；
- 只对有效未来帧计 loss，使用 foreground BCE + masked L1，与 `prior_occ` 同一目标族；
- horizon 权重例如 `k1=1.0, k2=0.5, k3=0.25`，记录总梯度占比，不压过当前重建/KL；
- 先用少量训练帧确认数据 pipeline 能提供未来帧；若当前窗口只能取到历史+当前，需改序列采样/窗口，这是独立变量，必须单独记录。

### 3.3 你先前提到的“从第一帧 rollout 到当前帧”的探针

可以做，而且应该先做，但要明确区分两种探针：

1. **teacher-forced within-window probe**：按 BPTT2 训练方式，在中间帧传入观测 feat/encoder/posterior，只在最后比较预测；
2. **open-loop prior-only probe**：从第一帧 `h_0/z_0` 出发，中间帧不传任何观测，只用 `transition + prior_mu` 滚到当前帧，再和当前 raw radar target 比较。

第 2 种才是真正检验“prior 自己能否从第一帧预测到当前帧”，也是多 horizon 监督要训练的目标；第 1 种主要验证训练路径本身。

最小成本顺序：现有 `N=3` 窗口本身就能做 `frame0 -> frame2` 的 2 步开环探针，不需要新增未来帧数据；若它显示 prior-only 明显退化，再考虑在窗口内加 2 步 open-loop 监督，最后才扩展窗口到 K=3（后者需要数据管线提供未来帧）。实现脚本：`tools/probe_within_window_openloop_20261222.py`（只读，待 GPU 空闲后运行）。

### 3.4 判据与止损

- 先跑 rollout probe，看 H2/H3 是否优于 static persistence、当前 teacher-forced baseline；同时看 prior structure 的 std/dead/corr 和梯度占比。
- rollout h2/h3 没有提升，就不接 StageB，不继续堆 horizon。
- rollout 有提升再看 StageB AP；如果 AP 不动，作为机制分析保留，作为 AP 主线关闭。
- 显存/内存风险主要来自多步状态图，先 checkpoint/短序列 smoke，勿直接 18e。

## 4. 执行顺序与停止规则

1. 先收口明显候选（AB 初始化、IGDR、prior_logstd 消费）。
2. 若仍要继续挖：先做 Candidate A（StageB 读出，改动小、可直接看 AP/梯度/泄漏），再做 Candidate B（StageA 目标，工程量更大、主要看 rollout h2/h3）。
3. 每次只改一个变量；同一卡或固定三卡同协议；先 smoke/探针再正式训练。
4. 连续两轮没有超过噪声的主指标收益，停止结构探索，转入论文与消融。
