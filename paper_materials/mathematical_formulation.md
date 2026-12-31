# 数学表述、状态定义与损失函数

> 证据标签同 `PAPER_MATERIALS.md`：`[CODE]` 当前源码，`[CONFIG]` resolved config，`[LOG]` 日志，`[INFERENCE]` 推导。公式中的符号与 `mmdet3d/models/fusion_layers/rssm_fusion.py`、`R4Det.py` 对应；所有配置数值以当前 StageA/StageB 快照为准。

## 1. 符号与张量

| 符号 | 含义 | 形状 / 取值 |
|---|---|---|
| $f_t$ | 当前帧融合后的 BEV 特征（Cross_Modal_Fusion 输出，LACA 之前） | $B\times256\times216\times248$ |
| $h_t$ | 确定性 recurrent state | $B\times128\times216\times248$ |
| $z_t$ | 随机 latent state | $B\times256\times216\times248$ |
| $e_t$ | observation encoder 输出 | $B\times256\times216\times248$ |
| $h_{t-1}^{al}, z_{t-1}^{al}$ | 运动对齐后的历史状态 | 同上 |
| $o_t$ | 当前帧 raw-radar BEV occupancy target | $B\times1\times216\times248$, $\{0,1\}$ |
| $v_t,z^{geo}_t,r_t$ | 4D radar Doppler / height / SNR(RCS) BEV targets | $B\times1\times216\times248$，归一化见 §3.4 |
| $m_t$ | occupied-cell mask | $B\times1\times216\times248$，$m_t=\mathbf{1}[o_t>0.5]$ |
| $s_t$ | detection/aux loss 之前的 fused BEV 输出 | $f_t+\operatorname{output\_proj}(z_t)$ (+ consumer residual) |
| $a_t$ | action/velocity 输入 | 当前 `action_dim=0`，无动作分支 |

当前配置 `in_channels=out_channels=256`, `latent_dim=256`, `hidden_dim=128`, `kernel_size=3`, `align_kernel_size=3`, `align_z_state=True`，$H=216,W=248$（来自 `configs/.../TJ4D-R4Det_rssmpretrain_stageB_v6_readout_stageAmax_max_v13_fc120_prior035_18e.py` 与 `R4Det.py:569-641`）。`[CONFIG]`/`[CODE]`

## 2. 原始 R4Det DGTF 基线公式

`[CODE] mmdet3d/models/fusion_layers/temporal_r4det_fusion.py:9-119`

给定当前帧 $f_t$、上一帧 $f_{t-1}$：

$$
\begin{aligned}
\Delta_t, M_t &= \operatorname{Conv}_{off}([f_t; f_{t-1}]),\\
h_{t-1}^{al} &= \operatorname{DConv}(f_{t-1}; \Delta_t, \sigma(M_t)),\\
z^{gate}_t &= \sigma(\operatorname{Conv}_z([f_t; h_{t-1}^{al}])),\\
r^{gate}_t &= \sigma(\operatorname{Conv}_r([f_t; h_{t-1}^{al}])),\\
\tilde h_t &= \operatorname{Conv}_h([f_t; r^{gate}_t \odot h_{t-1}^{al}]),\\
h_t &= (1-z^{gate}_t)\odot f_t + z^{gate}_t\odot\tilde h_t,\\
y_t &= \operatorname{Conv}_{out}(h_t).
\end{aligned}
$$

- 这是确定性的局部 deformable gating，没有 $z_t$ 概率分布、prior/posterior、KL 或显式多步状态转移损失；论文中把它称为 stateless/无概率 latent 的 temporal fusion 基线。
- `TemporalDeformableFusionBaseline` 只复用同一公式并暴露 R4Det 的 6 元返回接口，`prev_feat` 做缓存（`temporal_r4det_fusion.py:122-178`）。
- 旧配置 `TJ4D-R4Det_det3d_2x4_12e.py` 的 `R4Det` 默认 `seq_len=2`（未显式覆盖）；`TemporalDeformableFusion` 本身只消费相邻两帧。

## 3. 当前 MotionAlignedRSSM 公式

### 3.1 状态初始化与 action

`[CODE] rssm_fusion.py:2215-2225, 2299-2304`

在序列起点（`forward_train`/`simple_test` 先调用 `reset_state()`），若 `h_state` 为空则 $h_0=0,z_0=0\in\mathbb{R}^{B\times\cdot\times216\times248}$。当前所有正式配置 `action_dim=0`，因此 `ConvGRUCell` 输入直接是 $z_{t-1}^{al}$，不拼接 velocity/action（velocity 分支在构建时被 `self.use_action` 禁用；`rssm_fusion.py:651-655`）。

### 3.2 运动对齐（`state_only` 版本）

`[CODE] rssm_fusion.py:2131-2155`

设 $c\in\{h,z\}$，`align_offset_mode='state_only'` 时 offset/mask 输入为 $[0; c_{t-1}]$（`torch.zeros_like(feat)` 与历史 state 拼接），因此**不读取当前帧 $f_t$**：

$$
\begin{aligned}
(\Delta^c_t, \tilde M^c_t) &= \operatorname{Conv}_{off,c}([0; c_{t-1}]),\\
M^c_t &= \sigma(\tilde M^c_t),\\
c_{t-1}^{al} &= \operatorname{ModulatedDeformConv}_c(c_{t-1}; \Delta^c_t, M^c_t).
\end{aligned}
$$

初始化：offset/mask conv 权重和 bias 全 0；deform conv 中心 tap 置 2.0，因此 $M=\sigma(0)=0.5$ 时中心贡献 $2.0\times0.5=1.0$，在无边界位置严格恒等（`rssm_fusion.py:1764-1790`）。`align_mode='deform'`；若设为 `identity` 则直接返回 state。当前配置 `align_offset_mode='state_only'`，`prior_occ` 构造函数强制该模式或 identity 才允许启用（`rssm_fusion.py:1492-1498`）。

### 3.3 Transition / prior / posterior / sampling

`[CODE] rssm_fusion.py:487-536, 2299-2349, 267-330`

$$
\begin{aligned}
r_t &= \sigma(\operatorname{Conv}_r([z_{t-1}^{al}; h_{t-1}^{al}])),\\
u_t &= \sigma(\operatorname{Conv}_u([z_{t-1}^{al}; h_{t-1}^{al}])),\\
\tilde h_t &= \tanh(\operatorname{Conv}_c([z_{t-1}^{al}; r_t\odot h_{t-1}^{al}])),\\
h_t &= (1-u_t)\odot h_{t-1}^{al} + u_t\odot\tilde h_t,\\
\mu_{p,t} &= \operatorname{Conv}_{p,\mu}(h_t), \qquad \ell_{p,t}^{raw} = \operatorname{Conv}_{p,\ell}(h_t),\\
e_t &= \operatorname{Encoder}(f_t),\\
\mu_{q,t} &= \operatorname{Conv}_{q,\mu}([h_t;e_t]), \qquad \ell_{q,t}^{raw} = \operatorname{Conv}_{q,\ell}([h_t;e_t]).
\end{aligned}
$$

`logstd` 约束（`rssm_fusion.py:809-815`）：

$$
\begin{aligned}
\ell &= m + \operatorname{softplus}(\ell^{raw}-m),\quad m=\log(0.1),\\
\hat\ell &= -\frac{1}{\beta}\operatorname{softplus}\bigl(\beta(0-\ell)\bigr),\quad \beta=10,\\
\sigma &= \exp(\hat\ell),\qquad \sigma\le1.
\end{aligned}
$$

- 第一式是软下界（std ≥ 0.1）；第二式是软上界（std ≤ 1.0），在边界仍有非零梯度（`_bound_logstd_upper_soft`，`rssm_fusion.py:19-28`）。
- 采样：`z_t = mu_q + eps*exp(hat_logstd_q)`，其中 `eps ~ N(0,I)`，仅当 `deterministic=False`（训练时 R4Det 传 `not self.training`）；
- 推理/`deterministic=True`：`z_t=mu_q`（当 `use_posterior=True`）。`use_posterior=False` 时用 prior mean/sample，但 R4Det 训练/推理均传 `use_posterior=True`（`R4Det.py:1848, 1927-1929`）。
- `z_t` 决定 detection residual：$y_t = \operatorname{Conv}_{out}(z_t) + f_t$（`rssm_fusion.py:2398-2399`）。注意 $f_t$ 是残差旁路，若没有消费者压力，RSSM 可退化为忽略 $z_t$；这是项目 `rssm_v1_audit_and_revival_20261211.md` 记录的“消费者破产”风险。`[DOC]`

### 3.4 状态 KL（V1/V2/V3 风格混合）

`[CODE] rssm_fusion.py:899-1015`

对每个 BEV 元素 $c$，先按 §3.3 约束 logstd：

$$
k_{raw}(c) = \hat\ell_p - \hat\ell_q
 + \frac{\exp(2\hat\ell_q)+(\mu_q-\mu_p)^2}{2\exp(2\hat\ell_p)} - \frac12.
$$

当 `kl_balance_enabled`（当前所有 StageA/StageB 配置均启用）时，`rssm_fusion.py:940-989`：

$$
\begin{aligned}
k_{dyn}(c) &= k\bigl(\operatorname{sg}(q),p\bigr),\qquad
k_{rep}(c) = k\bigl(q,\operatorname{sg}(p)\bigr),\\
L_{KL} &= \operatorname{mean}_{B,H,W}\left[
\beta_{dyn}\max(k_{dyn}, \mathrm{free\_nats})
+ \beta_{rep}\max(k_{rep}, \mathrm{free\_nats})
\right].
\end{aligned}
$$

- 当前配置：`free_nats=0.0`（无下界 clamp），StageA `beta_dyn=0.25, beta_rep=0.025`，StageB v13 `0.225/0.0225`；`kl_scale=1.0`。
- 历史帧与当前帧的 KL 在 `R4Det.forward_train` 中等权平均：$L_{KL} = \frac{1}{3}(L_{KL}^{t-2}+L_{KL}^{t-1}+L_{KL}^{t})$（当 seq_len=3、两历史帧均有效；若历史帧无效则只平均有效项）。见 `R4Det.py:3214-3256`。
- 注意 `kl_loss` 计算 `stats` 中的 `stat_kl_effective_mean` 是已乘 $\beta$、已 clamp 的均值；日志里的 `stat_kl_raw_mean` 是原始 per-element KL mean。两者不同，论文报告时要写清楚。
- `kl_dyn` 对 posterior 停止梯度（只训 prior），`kl_rep` 对 prior 停止梯度（只训 posterior），这是 Dreamer V2/V3 的 balancing 形式，不要写成 V1 原始 KL。

### 3.5 Raw-radar grounded occupancy targets

`[CODE] R4Det.py:1277-1357`

对点云 $P_t$ 的点 $(x,y,z,\text{vel},\text{snr})$（`LoadPointsFromFile use_dim=[0,1,2,3,5]`；列 2 为 z，列 3 为 Doppler velocity，列 4 为 SNR/RCS；`_build_radar_bev_targets` docstring 与 `RadarPillarFeatureNet` 注释一致）：

- 将 $(x,y)$ 映射到 BEV 网格 $(i,j)$，$i\in[0,H),j\in[0,W)$；
- `occ` 为 0/1 占据；`mask=occ`；
- 对每个占据 cell 内点求均值：
$$
v_t = \frac{\operatorname{mean}(\text{col3})}{20},\quad
z^{geo}_t = \frac{\operatorname{mean}(\text{col2})-z_{min}}{z_{max}-z_{min}},\quad
r_t = \frac{\operatorname{mean}(\text{col4})}{\text{rcs\_scale}}.
$$
StageA/StageB 使用 `vel_scale=20`, `rcs_scale=15`（见各 config；代码默认 `rcs_scale=1` 但配置覆盖为 15）。
- `_build_bev_occupancy` 只返回 0/1 occupancy，供 1 步 forecast 使用（`R4Det.py:1277-1301`）。
- 这些目标均为 raw radar 投影（无 GT box），声称 grounded 时可以说“sensor-grounded occupancy/Doppler/height/RCS targets”，但不要称其为 GT-free detection label；它们在训练中依赖原始点云。

### 3.6 Forecast / posterior_occ / prior_occ / H1

`[CODE] rssm_fusion.py:2429-2712`；`R4Det.py:2025-2182`

**(a) 1-step forecast**

从 $h_{t-1}$（`use_prev_z=True` 时为 $[h_{t-1};z_{t-1}]$）预测当前帧 occupancy logits：

$$
\hat o_t = \operatorname{Head}_{fc}(h_{t-1},z_{t-1}),\qquad
L_{fc} = w_{fc}\cdot\operatorname{mean}\bigl[w(o_t)\operatorname{BCEWithLogits}(\hat o_t,o_t)\bigr],
$$
其中 $w(o)=5.0$ 当 $o>0.5$，否则 1.0（`fg_alpha=5`）。`w_fc`：StageA balance8 2.5 / StageA-Max 1.5 / PathC 1.8 / v6 1.8 / v13 1.2。该头只在 `h_state` 非空且 `detach_state=True` 时计算（`rssm_fusion.py:2233-2237`）；历史帧通过 `_FutureStateCheckpoint` 也计算每帧 forecast。

**(b) posterior 4-channel reconstruction**

从 $(h_t,z_t)$ 解码 `[occ_logit, vel, z, rcs]`：

$$
L_{post} = w_{post}\left[
w_{occ}\operatorname{mean}(w(o)\operatorname{BCEWithLogits}(\hat o^{post},o))
+ \sum_{c\in\{vel,z,rcs\}} w_c\operatorname{L1}_{mask}(\hat c^{post},c)
\right],
$$
其中 masked L1 在 `masked_l1_norm='global'` 时按 `diff.sum()/diff.numel()`（整个 B,H,W 分母），不是只除占据 cell 数；`occ_weight=.7, vel_weight=1.8, z_weight=2.6, rcs_weight=1.5`；`w_post` StageA balance8 1.85，PathC/v6/v13 .9；`fg_alpha=5`。该损失只在当前帧计算（历史帧通过 checkpoint 侧路计算每帧版），见 `rssm_fusion.py:2620-2655`。

**(c) prior 4-channel reconstruction**

从 prior 的 `(h_t, mu_p, logstd_p)` 解码同 4 通道；`use_prior_sample=True` 且非 deterministic 时，prior latent 从 $N(\mu_p,\sigma_p^2)$ 采样；`separate_continuous_head=True` 时 occ 头输入 `[h_t, z_p, logstd_p]`，vel/z/rcs 头输入 `[h_t,z_p]`（`rssm_fusion.py:863-891`）；损失形式同 (b)，但权重独立：StageA balance8 prior .65/RCS 4.5，StageA-Max .65/RCS 2.0，PathC .5，v6 .5，v13 .35/RCS 1.5；StageB 启用了 `use_logstd=True, use_prior_sample=True, separate_continuous_head=True`，StageA 同样。

**(d) prior logstd calibration**

当前 StageB v6/v13 配置 `prior_logstd_calib_weight=.04`, `target=.05`, `beta=10`（`rssm_fusion.py:2695-2712`）：

$$
x = \ell_p^{raw} - 0.05,\qquad
L_{calib} = w_{calib}\cdot\operatorname{mean}\bigl[\mathbf{1}_{x>0}\cdot\frac{1}{10}\operatorname{softplus}(10x)\bigr].
$$

这是 one-sided upper-tail hinge：低于 target 的通道梯度为 0；`forward` 中传递的是共享 $h_t$ 的 `logstd_p`（`_prior_recon_logstd_calib = logstd_p`；见 `rssm_fusion.py:2309-2318`），所以校准梯度可以到达 transition/encoder/posterior，而非只到 `prior_logstd` 头；文档 §403 称 v6 采用共享图，v5 detached 版本被拒绝。`[DOC]`/`[CODE]`

**(e) strict-history H1（StageA-Max 与 v13-h1rel 候选）**

`strict_history_h1_total_loss`（`rssm_fusion.py:2535-2618`）从当前帧之前的 $(h_{t-1},z_{t-1})$ 做一次严格 prior rollout（无当前 feat、无 encoder/posterior）：

$$
h_{next}, \mu_p = \operatorname{strict\_prior\_rollout}(h_{t-1},z_{t-1},1),\quad
L_{H1}^{raw}=w_{raw}\cdot L_{prior\_occ}(\operatorname{Head}_{prior}(h_{next},\mu_p,\ell_p),\,target_{t}),
$$
$$
s_{norm}=\frac{\operatorname{Conv}_{out}(\mu_p)}{\operatorname{RMS}_{H,W}(\operatorname{Conv}_{out}(\mu_p))},\quad
t_{norm}=\frac{\operatorname{O}_{stopgrad}(\operatorname{Conv}_{out}(z_t^{post}))}{\operatorname{RMS}_{H,W}(\cdot)},\quad
L_{H1}^{feat}=w_{feat}\cdot\operatorname{mean}((s_{norm}-t_{norm})^2).
$$

当前 StageA-Max `w_raw=.10, w_feat=.02`；`z_post` 被 detach 只做 teacher；`_StrictHistoryH1Checkpoint`（`rssm_fusion.py:416-484`）在 forward 下算标量、backward 重算并保护 BN/RNG；StageA-Max 的 detached-state 探针确认 encoder/posterior/alignment 梯度 0（见 `experiments.md`）。v13-h1rel 候选才在 StageB 启用 H1；v13 正式 run 本身未启用 H1。

### 3.7 History residual 与 aligned prior evidence 消费者

**(a) `history_consumer`（strict-history residual）** `[CODE] rssm_fusion.py:1818-1931`

$$
\begin{aligned}
h' &= \operatorname{ConvGRU}(z_{prev}, h_{prev}),\quad
\mu_{p,prev}=\operatorname{Conv}_{p,\mu}(h'),\quad
s_{raw}=\operatorname{Conv}_{out}(\mu_{p,prev}),\\
s_{norm} &=
\begin{cases}
s_{raw}/\operatorname{RMS}_{H,W}(s_{raw}), & \text{channel\_rms}\\
s_{raw}/\operatorname{RMS}_{C}(s_{raw}), & \text{cell\_rms}\\
s_{raw}, & \text{none}
\end{cases}\\
r_{ch} &= \text{reliability}(\ell_{p,prev})\quad (\text{若 reliability\_mode='prior\_logstd'}),\\
s_{ev} &= s_{norm}\odot r_{ch},\\
g &= \tanh(\operatorname{Conv}_{gate}(s_{norm})\cdot \text{gate\_scale}),\\
y &= s_{ev}\odot g,\qquad f_{t}^{out} \mathrel{+}= y \quad(\text{valid history only}).
\end{aligned}
$$

当前 v13：`norm='cell_rms'`, `gate_activation='tanh'`, `gate_scale=.5`, `reliability_mode='prior_logstd'`，未设置 center/temperature → legacy **per-channel** `sigmoid(-hat_logstd_p)`（`rssm_fusion.py:833-855`）；v13-h1rel 才改为 `sigmoid((log(.9)-hat_logstd_p)/.25)`。`gate` 零初始化，故 step0 残差为 0；`history_gate` 输入只用 `s_norm`，reliability 只乘 evidence（`rssm_fusion.py:1878-1905`；这是 §402 修复后的行为）。

**(b) `aligned_prior_consumer`（sgcb_readout）** `[CODE] rssm_fusion.py:2025-2092, 2094-2129`

从当前 forward 的 prior 分布（state_only 对齐，故不读当前 feat）取 $\mu_p,\ell_p$，以及（仅当 `consistency_mode='mu_q'` 时）$\mu_q$：

$$
\begin{aligned}
s_{raw} &= \operatorname{Conv}_{readout}(\mu_p),\quad s_{norm}=\operatorname{channel\_rms}(s_{raw}),\\
r_{ch} &= \text{reliability}(\hat\ell_p),\quad s_{ev}=s_{norm}\odot r_{ch},\\
r_{cell} &= \operatorname{sigmoid}(-\operatorname{mean}_{C}\hat\ell_p)\quad(\text{legacy}),\\
c_{cell} &=
\begin{cases}
\exp(-\operatorname{RMS}_C(\mu_q-\mu_p)), & \text{consistency\_mode='mu\_q'}\\
1, & \text{none/ones}
\end{cases}\\
E_{prior} &= [s_{ev}; r_{cell}; c_{cell}] \in \mathbb{R}^{B\times258\times H\times W}.
\end{aligned}
$$

`sgcb_readout` 分支**不经过 `_ReliabilityGate`**（代码注释：旧 gate 在 ep2–3 饱和 77–85%，故绕过；`rssm_fusion.py:2067-2071`）；`bev_residual` 分支才使用 `_ReliabilityGate`（`_ReliabilityGate` 定义 1157-1175，零初始化）。`aligned_prior_readout` 加载 checkpoint 时若存在则用 checkpoint 权重，否则首次 forward 从前一层权重 `output_proj` 拷贝（`rssm_fusion.py:1933-1971`）。`prior_readout` 在 SGCB head 中按 `input_norm='cell_rms'` 归一化前 256 通道（保留 reliability/consistency 标量为原值），输出 cls/bbox residual 并加 soft cap（`sgcb_head.py:1033-1130`）。

### 3.8 SGCB 几何细化

`[CODE] me_rssm/sgcb/sgcb_head.py:500-504, 680-699, 1221-1328`

对每个 anchor 的 decoded box $b^{dec}$：
$$
\begin{aligned}
(\delta, \ell_{var}, g) &= \operatorname{MLP}(x_{anchor}),\\
\delta &= \tanh(\cdot)\odot [\text{max\_delta\_trans}\cdot\mathbf{1}_3,\text{max\_delta\_size}\cdot\mathbf{1}_3,\text{max\_delta\_yaw}],\\
b^{ref} &= b^{dec} + g\odot\delta,\quad
g=\sigma(g_{head})\in(0,1),\\
\hat b^{pred} &= \operatorname{Encode}(b^{ref}).
\end{aligned}
$$
正 anchor 的 SGCB 辅助损失（当前工作区代码）：
$$
\begin{aligned}
r &= b^{gt}-b^{pred}\quad(\text{7 dims; yaw 用 sin 差}),\\
r_{scaled} &= r / s,\quad s=[2,2,2,1,1,1,.5] \text{（对应 max_delta）},\\
L_{reg} &= \frac12\operatorname{mean}\bigl(\sum_d r_{scaled,d}^2\bigr),\\
\ell_{target} &= \operatorname{clip}(\log(r_{scaled}^2+10^{-4}),\ell_{min},\ell_{max}),\\
L_{calib} &= \operatorname{SmoothL1}_{\beta=1}(\ell_{var},\ell_{target}) \text{ (sum over 7 dims then mean)},\\
L_{SGCB} &= w_{nll}(L_{reg} + w_{reg}L_{calib}) + w_{gate}\operatorname{mean}(g).
\end{aligned}
$$
当前 v13：$w_{nll}=.05$, $w_{reg}=.1$, $w_{gate}=0$, $\ell_{min}=-10,\ell_{max}=4$；PathC/v6：$w_{gate}=.01$，默认 $\ell_{min}=-6,\ell_{max}=4$，$w_{reg}$ 默认 .01（以各配置/快照为准）。**注意**：`loss_sgcb_nll` 在旧快照（balance8 v2 / 部分 PathC 日志）为负值，是因为那些快照使用旧版 heteroscedastic NLL 公式；当前工作区 `_sgcb_aux_losses` 已改为固定 sigma + calibration，故不能用当前公式解释旧日志的负值。`[LOG]`/`[CODE]`/`[DOC §406-§409]`

### 3.9 IGDR 有界实例引导残差

`[CODE] R4Det.py:323-410, 796-911`

给定 LACA 后的 `RC_BEV` $R$、2D ROI 实例特征 $E\in\mathbb{R}^{N\times C}$ 与 BEV 实例支持图 $S_{BEV}$（每实例将 2D mask 沿预测深度采样 10 个点、Gaussian 权重投影到 BEV，`_build_bev_instance_map`）：
$$
\begin{aligned}
A &= \operatorname{softmax}(S_{BEV}/T),\ T=0.01,\\
E_{BEV} &= A^\top E\quad(\text{每 BEV cell 聚合并实例特征}),\\
E_{norm} &= E_{BEV}/(\operatorname{RMS}_{H,W}(E_{BEV})+10^{-4})^{1/2},\\
\Delta_\gamma &= 0.25\tanh(\operatorname{Conv}_\gamma(E_{norm})),\
\Delta_\beta=0.25\tanh(\operatorname{Conv}_\beta(E_{norm})),\\
\delta &= \Delta_\gamma\odot R + \Delta_\beta\cdot \operatorname{RMS}_{H,W}(R),\\
G_{bg} &= \mathbf{1}_{support>0}\odot \sigma(\operatorname{Conv}_{gate}(S_{norm})),\\
F &= R + G_{bg}\odot\delta.
\end{aligned}
$$
`conv_gamma/conv_beta` 采用 `std=1e-3` 非零初始化，确保 step0 残差非零（`R4Det.py:339-351`）。只有当前帧检测路径使用 IGDR；prior 分支不使用 IGDR。

### 3.10 其他稠密/检测损失

`[CODE] GeometryDepth_Net.py:98-248`, `BEV_FRPN.py:48-66`, `R4Det.py:3300-3449`

- **Depth**：`loss_depth_prob = 0.1 * KLD(softmax depth bins ‖ Gaussian target)`；`loss_depth_abs = 0.01 * SmoothL1(precise_depth, downsampled LiDAR depth)`；`loss_depth_sam2 = 0.02 * SmoothL1(precise_depth, my_gt_depth)`；`loss_depth_relative = 0.04 * (1.5*ranking_edge + 0.5*ranking_global)`（`relative_loss_weight=.04`，`w_edge=1.5,w_global=.5`）。KLD 的 foreground weighting 在 `use_radar_depth=True` 时使用 `rangeview_logit`（alpha=5）。
- **FRPN**（former/latter）：`BEV_mask_ce` BCEWithLogits `pos_weight=2.13` generation and `DiceL1` loss with `eps=1e-3`；`loss_weight` 在 StageA config 为 .05、StageB v13 为 .045（继承差异，按 config 记录）。
- **Range-view mask**：`MRF3Net` 由 `loss_box=0.1`, `loss_seg=0.1`（config `rangeview_foreground`）。
- **2D RPN/RoI/mask**：标准 RPN CE+L1、RoI bbox CE/L1、`FCNMaskHead` CE mask；`[LOG]` 中 `loss_cls/loss_bbox/loss_mask` 在 StageA 仍出现，证明 StageA 关了 3D box 但保留 2D 框/掩码监督（`[LOG]` StageA balance8/Max loss keys）。
- **3D Anchor3DHead**：Focal cls (`gamma=2, alpha=.25, weight=1`), SmoothL1 bbox (`beta=1/9, weight=2`), CE direction (`weight=.2`); anchors 4 classes × 4 ranges + rotations; `SGCBAnchor3DHead` adds SGCB NLL/gate and optional prior readout/existence. `test_cfg` NMS rotate, `nms_pre=1000`, `nms_post=300`, `max_num=300`, `score_thr=0`, `nms_thr=.5`.
- **总损失**：`Base3DDetector._parse_losses_fused` 对键名包含 `'loss'` 的子串求和（`base.py:156-214`）；`stat_*` 不算入 loss；因此 `loss_sgcb_nll`, `loss_rssm_*`, `loss_cls`, `loss_bbox`, `loss_mask`, `loss_depth_*`, `bev_mask_*_loss_*`, `range_loss_*` 会进入总 loss，`stat_arch_*` 不会。StageA/StageB 都有 `loss` 汇总。

## 4. 论文中需要冻结的公式约定

1. 所有 KL 公式必须注明 `free_nats=0`、`beta_dyn/beta_rep` 以及“per-element mean”口径；不要把 `stat_kl_raw_mean` 与加权后的 `loss_rssm_kl` 混用。
2. 任何 prior/occupancy 公式都要注明 `state_only` 对齐；否则会隐藏当前帧 feats 进入 prior 的路径。
3. `history_consumer` 的 `reliability` 在 v13 正式配置中是 legacy per-channel `sigmoid(-logstd)`，不是中心化公式；中心化公式仅在 `v13-h1rel` 候选/预检中。
4. `aligned_prior_consumer` 的 `sgcb_readout` 当前绕过 `_ReliabilityGate`；论文若画“可靠性门控”图，需区分 `bev_residual` 与 `sgcb_readout` 两条路径，不能把 `_ReliabilityGate` 画在 `sgcb_readout` 上。
5. StageA 并不是完全的“无检测监督”：它仍训练 2D RPN/RoI/mask；论文应写成“3D box supervision off, dense/2D auxiliary supervision on”。
