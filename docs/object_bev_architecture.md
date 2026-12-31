# ObjectBEV：对象级 BEV 几何分支与 Gaussian ObjectBEVRSSM 设计

日期：2026-11-04。状态：**代码实现、CPU 联合测试、真实 CPU 构造/权重校验、GPU4 单次前反向和 10-step AdamW 工程 smoke 已完成；正式训练、validation、AP 与机制收益均未做**。本页保留设计契约，不把工程 smoke 等同于性能验收。

主线程使用 r4det Python 联合运行旧 5 + 新 5 个测试文件：**103 passed, 15 warnings in 10.84s**；本文记录线程未重跑。旧 object_query 模块、2 配置、5 测试及 smoke 工具的 git diff 全空；三个新配置经 mmcv 合并后的 `pts_bbox_head/train_cfg/test_cfg` 与 native base 完全相等。此前旧 prototype 50 passed、state 9 passed 仅为分套回报，不与联合总数重复累加。

writer 参数已由 `chunk` 修正为 `chunk_size`，分块值仍为 8。真实 CPU 构造在禁止 CUDA lazy-init 的独立进程中通过，checkpoint frontend 1073 + native dense head 8 = 1081 tensors 零 mismatch；GPU5/6/7 各一次 preflight 均因利用率超过 5% 被阻断。经用户显式授权后，GPU4 在 24,075 MiB 空闲、0% 利用率时完成 B2×3-frame 单次前后向与 10 个 bank/writer AdamW step（peak reserved 7,224/7,369 MiB），但仍无 AP 或正式训练。报告与数值见训练记录 §204。
## 1. 结构边界

- 旧 `ObjectQueryHead` 检测头原型**冻结保留**：保留代码、参数和回放接口，不进入最终检测主路径，不接收梯度，不作为本方案收益证据。
- 新 `object_bev` 分支独立实现，不改变旧 `ObjectQueryHead` 的内部语义。
- object_bev 之前使用原 R4Det camera/radar/depth 前端；**原前端可训练**，dense temporal 必须为 `None`。
- object_bev 之后明确保持原 `Anchor3DHead`，候选生成、top-k、NMS 和最终后处理均不变。
- 局部残差只在检测头之前写回 BEV；**不在最终候选 top-k/NMS 后修框**。
- 不建立全局 RSSM additive residual，不对整张 BEV 做 dense recurrent state。

```text
camera/radar/depth -> 原前端（可训练） -> BEV / image FPN / depth
                                      -> ObjectBEV 分支（对象局部读写）
                                      -> 原 Anchor3DHead
                                      -> 原 top-k / NMS / postprocess
```

旧 dense 数据流、旧 `ObjectQueryHead`、Q-only 或旧排序/写回路线的任何 AP 差值均不可迁移到本结构，不能作为 ObjectBEV 的 baseline 增量或机制证据。所有新结论必须来自同一前端、检测头、后处理和统一统计口径下的新配对实验。
## 2. Query 与几何接口

首版固定：`K=128` 个对象 query，其中 `M=64` 个历史 slots；feature/hidden 宽度均为 `128`，latent `D_z=32`，对象 decoder `N=3` 层。每 query 状态概念上为 `(h,z,f,a)`，`a` 为显式 8D anchor。

`M=64` 之外的 query 用于当前帧新生候选或补充容量；新生 query 不伪造历史。slot 连续只表示实现上的槽位连续，**不是物理同一对象，也不是 GT tracking ID**。

### 2.1 13 keypoints 读取

沿用旧对象 query 分支的 `13 = 7 + 6` 个 box-relative keypoints：7 个固定几何点和 6 个可学习点。对 query `k` 的 anchor `a_{t,k}`：

$$
\mathcal P_{t,k}=\{p_{t,k,j}\}_{j=1}^{13}.
$$

每个点分别读取当前帧 fused BEV、image FPN 和 depth distribution：

$$
o^{geo}_{t,k}
=\operatorname{Agg}_{j=1}^{13}
\left[
\operatorname{Sample}_{BEV}(BEV_t,p_{t,k,j}),
\operatorname{Sample}_{FPN}(FPN_t,\pi(p_{t,k,j})),
\operatorname{Sample}_{Depth}(Depth_t,\pi(p_{t,k,j}))
\right].
$$

`π` 使用当前帧 `lidar2img` 和有效区域 mask。BEV 轴序、`pc_range`、image padding、depth bin 语义必须一致；无效 keypoint 不得用零值伪装成有效观测参与 softmax。

### 2.2 局部 occupancy 与 rank-16 residual

对象局部 decoder 输出：

1. `7×7` local occupancy logits；
2. `rank-16` local spatial residual。

对预测框中心 `c`、yaw `θ`、长宽 `(l,w)`，局部坐标定义为

$$
u=\frac{R(-\theta)^\top(p-c)}{(l,w)},\qquad |u_x|\le 1,\ |u_y|\le 1.
$$

这表示长、宽方向各放大的 **2× 框支持区**。occupancy 和 rank-16 residual 都定义在该局部支持区上。

写回按对象 query chunk 向量化执行，`chunk=8`：

```text
for query_chunk in split(object_queries, 8):
    evidence = vectorized_keypoint_read(query_chunk)
    occ, residual_rank16 = local_decoder(evidence)
    bev_residual = project_rank16_to_channels(residual_rank16)
    scatter_local_support(bev_t, bev_residual, query_chunk)
```

- `chunk=8` 只限制峰值内存；不同 chunk 大小必须得到数学等价结果。
- geometry 的 rank 投影和局部写回必须按 query chunk 真正 vectorized；禁止逐 query 构造全图 rank tensor，也禁止用 Python 循环逐对象扫整张 BEV。
- 支持区重叠时必须固定且测试累计/归一化规则，不能依赖 scatter 的隐式覆盖顺序。
- 最后一个 `1×1` 残差投影层零初始化；初始化时 `bev_residual=0`，ObjectBEV on/off 的 BEV 和 Anchor3DHead 输入严格 identity。
- occupancy 只作为局部表示或辅助监督；不得在 NMS 后直接修框，也不得变成全局 additive residual。
## 3. Box-footprint occupancy proxy

本设计的 occupancy 标签是：对当前帧匹配后的 GT 3D 框，在其 **BEV 旋转矩形 footprint** 内栅格化得到 `7×7` 标签。cell 中心落在 GT BEV footprint 内为 1，否则为 0。

因此它是 **box-footprint occupancy proxy**，不是 LiDAR 点云表面、真实物体表面或真实可见占据。高度、遮挡和可见性不进入标签定义。

### 3.1 理论风险

局部坐标按预测框 `(l,w)` 缩放。预测框越准确，GT footprint 越接近固定局部模板，occupancy/reconstruction loss 可能主要学习模板或框尺度捷径，而不是新增几何。**recon 下降不能证明学到新增几何。**

必须保留 `no-recon` 对照，并比较 history-only prior 的几何误差与 near-miss recall。若 recon 下降但几何误差和 near-miss recall 不改善，只能记为辅助损失现象，不能当作创新证据。near-miss 判定和分层规则须在实验前固定。

当前**不加入 LiDAR 表面重建、隐式表面场或表面 occupancy 监督**；深度标签语义尚未核实，不能把 projected depth、radar depth completion 和 LiDAR surface 混为同一监督。
## 4. ObjectBEVRSSM

### 4.1 Prior 与历史状态

对真实历史 slot `k`：

$$
h_{t,k}^{p}=f_{trans}(h_{t-1,k},z_{t-1,k},m_{t,k}),
$$

$$
(\mu_{t,k}^{p},\sigma_{t,k}^{p})=f_{prior}(h_{t,k}^{p}),
$$

$$
g_{t,k}^{p}=D_{local}(h_{t,k}^{p},\mu_{t,k}^{p}).
$$

`m_t` 是 **learned-frame-step motion**，不是已核实的物理 pose/timestamp motion。没有可靠的 pose、timestamp 或 GT identity 时，不宣称物理同对象跟踪或精确 ego compensation。

prior 只读取历史 `h` 和 `mu_p`，直接 decode 几何；**不读取当前观测、当前 GT 或当前 occupancy 标签**。prior 几何 delta 的缩放固定为：

$$
a_{t,k}^{p}=a_{t-1,k}+0.02\,\Delta a_{t,k}^{p},
\qquad \text{prior\_delta\_scale}=0.02.
$$

`prior_box_head` 末层零初始化，使初始化时 prior 几何 delta 为零。当前观测只通过 posterior 进入后验路径。

### 4.2 Posterior、Gaussian std 与 KL

当前观测只进入 posterior：

$$
q_{t,k}=\mathcal N(\mu_{t,k}^{q},\sigma_{t,k}^{q})
=f_{post}(h_{t,k}^{p},o_{t,k}).
$$

训练时 posterior sampling，eval 时使用 posterior mean；`deterministic` 直接令 `z=mu_q`。Gaussian std 使用平滑上下界：

$$
\sigma=\exp\!\left(\min\left(\log 0.1+\operatorname{softplus}(\rho-\log 0.1),0\right)\right),
$$

即 `σ∈[0.1,1.0]`，初始化目标 `σ≈0.5`。必须记录 raw std、有效 std 和边界触发比例，不使用硬 clamp 冒充参数化。

KL 使用 stop-gradient 双方向：

$$
\mathrm{KL}_{dyn}=\mathrm{KL}(\operatorname{sg}(q)\Vert p),
\qquad
\mathrm{KL}_{rep}=\mathrm{KL}(q\Vert\operatorname{sg}(p)).
$$

每个 query 先在 32 个 latent dims 上求和，再做每 query `free_nats=1`：

$$
\widetilde{KL}_{dyn,k}=\max(0,\sum_d \mathrm{KL}_{dyn,k,d}-1),
\qquad
\widetilde{KL}_{rep,k}=\max(0,\sum_d \mathrm{KL}_{rep,k,d}-1).
$$

首版权重：

$$
\mathcal L_{KL}=0.001\left(1.0\,\widetilde{KL}_{dyn}+0.1\,\widetilde{KL}_{rep}\right).
$$

KL 只在**最后 decoder 层**计算并加入优化，不在每层重复累加；只作用于真实历史 slot 且当前帧有效的 query。

### 4.3 共享局部 decoder 与辅助监督

posterior 与 prior 共享同一个局部 decoder `D_local`，但 prior 不读取当前观测。首版辅助权重：

| 路径 | 输出 | 权重 |
|---|---|---:|
| posterior | box classification/objectness | `0.25` |
| posterior | local occupancy BCE（proxy） | `0.10` |
| prior | box classification/objectness | `0.10` |
| prior | prior local occupancy BCE（proxy） | `0.10` |

即

$$
\mathcal L_{post}^{aux}=0.25\mathcal L_{boxcls}^{q}+0.10\mathcal L_{occ}^{q},
$$

$$
\mathcal L_{prior}^{aux}=0.10\mathcal L_{boxcls}^{p}+0.10\mathcal L_{occ}^{p}.
$$

prior 目标来自当前 posterior 的 Hungarian 匹配结果：当前 posterior 对当前帧 GT 匹配后，用匹配 GT 生成 prior box/occupancy 目标。该匹配**只用于 loss，不进入 forward，不是 GT tracking ID**，不能把当前帧匹配 ID 写回历史 slot。

prior 辅助损失只作用于 `has_history=True` 且 `current_valid=True` 的 slot；padding、无历史和无效 query 不贡献梯度。GT 只能出现在 loss 端。
## 5. 训练图与 current_only 控制

### 5.1 三帧 BPTT

- 使用 3 个有效帧；
- query 的 `h/z/f/anchor` 与 RSSM 转移跨 3 帧保留 truncated BPTT；
- 历史帧前端 `torch.no_grad()`，BatchNorm 使用 eval，不更新 running statistics；
- 当前帧前端可训练，梯度正常回流；
- dense head auxiliary 和 frontend auxiliary 只对当前帧计算一次；
- 历史前端 `no_grad` 不等于历史 query 状态 detach，二者必须分别测试。

temporal 辅助损失按有效帧和有效 slot 归一化：

$$
\mathcal L_{aux}=
\frac{\sum_{t\in\mathcal V}\sum_{k\in\mathcal M_t}\ell_{t,k}}
{\sum_{t\in\mathcal V}|\mathcal M_t|}.
$$

padding、无效帧和无历史 slot 不进入分母。

### 5.2 current_only

`current_only` 训练仍遍历同样的 3 个有效帧，但每帧执行 `state=None`，帧间 reset。三帧均做**等量 posterior 辅助监督**，防止 history 与多帧标签监督混杂；不传历史 state，prior 辅助损失为 0。

`current_only` 推理可只输入当前帧。它与 temporal 的差异仍包含 prior prediction auxiliary package：temporal 有 prior box/occupancy 辅助，`current_only` 没有。因此不能把二者 AP 差值直接写成纯 history 因果效应。

### 5.3 三配置

| 配置 | 历史 | Sampling | KL | 作用 |
|---|---|---|---|---|
| `rssm` | 是 | 训练时 posterior sampling；eval mean | 是 | Gaussian ObjectBEVRSSM |
| `deterministic` | 是 | 否，`z=mu_q` | 否 | 概率包的 matched control |
| `current_only` | 否，每帧 reset | 否 | 否 | 无历史对照 |

`rssm` 与 `deterministic` 除 sampling+KL 外，检测/辅助监督、有效帧数、BPTT、优化步数、数据顺序和随机性控制必须一致。`current_only` 与 temporal 的差异包含 prior auxiliary package，不能用训练对照单独证明“历史传播”的全部收益。

### 5.4 同 checkpoint 因果诊断

除训练对照外，必须固定同一 temporal checkpoint 做只读干预：

- `history-reset`：当前观测和参数不变，每帧重置历史 state；
- `history-shuffle`：保持 shape、mask 和有效 slot 数不变，打乱历史 query 顺序/来源；
- 可选 `history-reverse` 作为方向性诊断。

这些干预检查当前输出是否真的依赖历史，不替代训练对照。若 reset/shuffle 无影响，不能声称历史已被检测器使用。
### 5.5 本轮 18e 日程 / ep12 提前停协议

本轮使用独立短训配置
`me_rssm/configs/TJ4D-R4Det_object_bev_rssm_18e_stop12.py`。`runner.max_epochs`
保持 **18**，cosine、峰值 LR `1.5e-4`、grad clip 35、B2 + cumulative 2 与 R4Det
官方 18e 配方一致；`StopAfterEpochHook` 只在 ep12 的 validation/checkpoint 完成后
结束 runner，不把日程压成 12e。单卡有效 batch 为 4，官方 DDP3 的有效 batch 为 12，
因此本 run 不是多卡吞吐/有效 batch 的严格等价复现，LR 未做 autoscale。

数据加载只把 `workers_per_gpu` 从 2 提到项目已验证的 4；validation 保持
`bs=4`、每 epoch 全量 2040 帧。runtime 使用 anomaly-off、deterministic、
numba-JIT evaluator；`fp16=None`，未启用未验证的 AMP、persistent workers、
样本缓存或 `find_unused_parameters=False`。

对象 bank 是随机初始化分支，不能直接照搬预训练 dense RSSM 的零 KL warm-up。
一次无 checkpoint 的启动在 iter 2500 观察到 `kl_raw` 从约 `0.57` 升至 `651.65`；
该失败轨迹已停止并保留。正式 run 从 ep0 起保持设计值 `kl_weight=0.001`，
同样本量与优化器下 iter 2500 的 `kl_raw` 为 `26.39`，无 NaN/Inf。



### 6.1 消融矩阵

固定同数据、同前端初始化、同 Anchor3DHead/postprocess、同预算和同 seed：

| 编号 | 结构 | 回答 |
|---|---|---|
| A0 | 原 mainline，dense temporal=None | 当前基准 |
| A1 | ObjectBEV + `current_only` | 对象几何/query branch 包 |
| A2 | ObjectBEV + `deterministic` temporal | 历史+prior 辅助包 |
| A3 | ObjectBEV + `rssm` temporal | sampling+KL 概率包 |

A1-A0 是 ObjectBEV branch 包，不能事后把全部增量归给某一个子模块。A2-A1 是 history+prior auxiliary package；A3-A2 才是 probability package。若拆 occupancy/reconstruction，必须增加 `no-recon` 对照，并单独报告 history-only prior 几何误差、near-miss recall、proxy BCE 和 proxy IoU。

### 6.2 正式统计

主指标固定为 `pts_bbox/KITTI/Overall_3D_moderate`。后续使用 3 个 seed 的 paired design，每个 seed 先计算固定 `ep12–ep16` 五轮等权均值：

$$
d_s=\operatorname{mean}_{e=12}^{16}\left(Y_{treat}(s,e)-Y_{control}(s,e)\right).
$$

报告三个 `d_s`、配对均值、配对 SD 和 df=2 的 95% t 区间：

$$
\bar d=\frac{1}{3}\sum_{s=1}^3d_s,
\qquad
SD_d=\sqrt{\frac{\sum_{s=1}^3(d_s-\bar d)^2}{2}},
$$

$$
CI_{95}=\bar d\pm t_{0.975,2}\frac{SD_d}{\sqrt3},
\qquad t_{0.975,2}=4.3027.
$$

同时保留每个 run 的完整逐 epoch 曲线、逐类别拆解、窗口逐项均值，以及“指标值+epoch”的全轮峰值；best saved 只说明 checkpoint 可用性，不参与性能排名。**epoch 不是独立重复**，推断单位是 seed。Q-only 不得写成 RSSM，current_only 不得写成 history。
## 7. 假设、风险与诊断

### 7.1 必要假设

1. 输入帧顺序和序列边界正确，batch/场景之间不串历史。
2. 3 个有效帧的 valid mask、历史 slot mask 和 current mask 一致；缺失帧不进入辅助分母。
3. `lidar2img`、BEV 轴序、`pc_range`、depth bins 和 FPN 坐标语义一致。
4. 历史前端 `no_grad` 且 BN eval；当前前端可训练。
5. BPTT 只跨 3 帧；state 不跨场景、batch 或无效帧泄漏。
6. prior forward 不读取当前观测、GT 或当前 occupancy 标签。
7. GT 只在 loss 端；当前 Hungarian 匹配不被当作 GT tracking ID。
8. occupancy 是 box footprint proxy，不是真实表面占据。
9. 没有 pose/timestamp/identity 时，运动只能说 learned-frame-step。
10. 1×1 末层零 init 后分支严格 identity。
11. chunk 写回与非分块参考实现等价，重叠规则确定。
12. top-k/NMS 和 postprocess 未被改动。

### 7.2 主要风险

- 13 个稀疏点不能覆盖真实表面；投影、BEV 轴序或 depth 语义错误会产生系统性错位。
- 2× 支持区可能混入背景和邻近对象；重叠写回可能串几何。
- 局部坐标随预测框缩放，可能学习固定 footprint 模板或框尺度捷径。
- 无 GT tracking ID 时，slot 连续、遮挡、交叉和漏检可导致串目标。
- learned-frame-step motion 混杂 ego motion、物体运动和检测抖动。
- posterior 可能主要依赖当前帧，prior 可能退化为当前帧旁路。
- Gaussian sigma 不等于已校准不确定性；KL 下降可能来自塌缩或 free nats 饱和。
- frontend no_grad、BN eval、BPTT 和 loss 归一化错误可制造虚假历史收益。

### 7.3 必报诊断

- `raw_kl_dyn`、`raw_kl_rep`、free-nats 后 KL、每 query/每 dim KL 分布；
- KL clamp 触发次数/比例和被截断幅度；
- posterior/prior 的 `mu`、`sigma` 分位数、边界比例和 collapse 指标；
- posterior/prior box 几何误差、box-footprint proxy BCE/IoU；
- no-recon vs recon 的几何误差和 near-miss recall 差；
- 历史 slot、新生 slot、无效 slot 数量；
- history-reset/shuffle/reverse 的输出差；
- rank-16 residual 范数、支持区外零泄漏、重叠碰撞比例；
- 当前帧 frontend/dense aux 是否只出现一次。
## 8. 验收与停止条件

### 8.1 工程验收

- dense temporal 必须为 `None`；
- 零初始化 residual 使 ObjectBEV on/off 的 BEV、Anchor3DHead 输入和最终输出严格 identity；
- 三个有效帧、缺失帧、全无效帧和 batch reset 行为正确；
- 历史前端 no_grad/BN eval，当前前端可训练；
- 无效 slot 不贡献 posterior/prior/KL 辅助 loss；
- chunk=8 与非分块参考实现结果等价；
- geometry 按 query chunk 真正 vectorized，不逐 query rank 全图；
- prior 对当前观测的扰动不敏感，posterior 对当前观测敏感；
- `current_only` 三帧均 reset，且三帧 posterior 辅助监督等量；
- `deterministic` 与 `rssm` 除 sampling+KL 外对齐；
- same-checkpoint history-reset/shuffle 可运行且 mask/shape 合法；
- 所有 active path 出现 NaN/Inf 必须立即失败并保留现场；禁止用 `nan_to_num`、静默 mask 或 fallback 隐藏非有限值。

### 8.2 停止条件

1. identity 失败：先修复零初始化/写回，不启动训练。
2. GT 进入 forward、prior 读取当前观测或 occupancy buffer 泄漏：该 run 无效，不解释 AP。
3. BN/BPTT/mask/chunk 契约失败：停止后续对照，先修工程。
4. ObjectBEV+current_only 对 A0 无预注册正向信号：停止 temporal/RSSM 扩展，只诊断当前帧分支。
5. deterministic temporal 对 current_only 无信号，且 reset/shuffle 显示历史未被使用：停止 RSSM 主线。
6. rssm 对同结构 deterministic 无信号：记录 negative result，不搜索新概率超参或叠加模块。
7. recon 下降但 no-recon 几何误差、history-only prior 几何误差和 near-miss recall 无改善：撤下 recon 辅助路径，不把它写成创新。
8. KL 塌缩、prior 当前帧旁路、slot 串目标、尺度捷径或写回错位未定位前，不做学习率/free_nats/std/层数网格。

不预设无证据的性能阈值；阈值和正式样本量由实验前预注册确定。
## 9. 来源与可迁移边界

| 来源 | 已核验内容 | 本项目边界 |
|---|---|---|
| SGDet3D，DOI `10.1109/LRA.2024.3513041`，官方仓库 `https://github.com/shawnnnkb/SGDet3D` | README 证实 geometric depth completion、semantic radar PillarNet、object-oriented localization-aware cross-attention；代码存在多套 BEV cross-modal attention 实现，实际 active 配置未核实 | 借几何读取/定位感知注意力问题意识；不称复现，不把未核实配置当已采用 |
| Sparse4D v1 `https://arxiv.org/abs/2211.10581` | 空间时序 keypoints、depth reweight | 借对象局部几何读取 |
| Sparse4D v2 `https://arxiv.org/abs/2305.14018` | recursive sparse instance memory | 借稀疏递归 state，不借 dense BEV state |
| Sparse4D v3 `https://arxiv.org/abs/2311.11722` | temporal denoising、quality、decoupled attention | 首版不自动加入，不称复现 |
| DreamerV3 `https://arxiv.org/abs/2301.04104v2`，官方 `danijar/dreamerv3` | `rssm.py`/`configs.yaml` 的 KL 方向、free nats、dyn=1/rep=0.1；官方 categorical 32×64/unimix | 本项目使用 Gaussian adaptation；不复制 RL、reward decoder 或 actor-critic |

以上是设计依据，不是性能证据，也不证明组合已创新。代码、CPU 联合测试和短 GPU 工程 smoke 状态见页首；正式训练、validation、AP 与机制收益均未做，不把 loss 短暂下降解释为性能或创新收益。
