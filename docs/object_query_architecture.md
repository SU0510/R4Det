# ObjectQueryHead 首版架构与因果对照

日期：2026-11-04。状态：**首版结构；实现+CPU 集成通过，真实 build/frontend 加载成功；真实 full forward/backward 尚未验收，无正式训练/AP，工程未全面完成。本轮停止重试，可按后续证据调整。** 本文中的旧路线数字不得外推为本结构收益。

## 1. 首版边界

- 保留 R4Det 当前 camera/radar 融合 BEV 与 depth 前端；禁用 dense temporal RSSM。
- `ObjectQueryHead` **替换 `Anchor3DHead`，作为主预测器候选**，不是旧候选的 refiner。
- 首版规格：128 queries、64 memory slots、128 hidden、32 维 `z`、3 层。未经预注册证据，不做架构扫参。
- anchor 为显式 8D physical gravity-center 表示：`a=[x,y,z,log dx,log dy,log dz,sin yaw,cos yaw]`。解码框底高时使用 `z_min=z-dz/2`。
- 每帧保留 64 个高置信历史 slot；其余 64 个为可学习新 query。每个 slot 连续携带 `{h,z,feature,anchor}`，**不保存 dense BEV memory**。
- GT 不提供 object identity；slot 状态连续只是 query 槽位连续，**不等于同一真实物体保持**。`slot_id` 仅是簿记，不得当作 tracking ID。
- 借鉴 Sparse4D 的对象 anchor、稀疏采样和 recurrent query 思路；不声称完整复现，也不声称已验证创新性。

## 2. 单帧计算与状态更新

记第 `t` 帧第 `k` 个 query 的历史状态为 `s_{t-1}^k=(h_{t-1}^k,z_{t-1}^k,f_{t-1}^k,a_{t-1}^k)`。先验只读取历史，不读取当前帧观测：

```text
(h_t^{p,k}, mu_t^{p,k}, sigma_t^{p,k}, f_t^{p,k})
    = Prior(h_{t-1}^k, z_{t-1}^k, a_{t-1}^k)
```

随后 3 层共享同一个 prior。第 `l` 层以当前 anchor 从**当前帧** fused BEV、image FPN 和 `depth_probs` 采样证据：

```text
o_{t,l}^k = Sample(a_{t,l}^k; BEV_t, FPN_t, Depth_t, lidar2img_t)
(mu_{t,l}^{q,k}, sigma_{t,l}^{q,k}, z_{t,l}^{q,k})
    = Posterior(h_t^{p,k}, o_{t,l}^k)
a_{t,l+1}^k = Refine(a_{t,l}^k, f_{t,l}^k),  a_{t,1}^k=a_t^{p,k}
```

每层都相对**同一个 prior**做 posterior correction；上一层的 posterior 不升级为新先验。anchor 随层更新，`h` 不因层数推进时间。最终才写回下一帧的 `{h,z,feature,anchor}`，因此时间推进与 decoder 深度解耦。

预测头直接输出 set 的类别与 8D anchor，使用 Hungarian 一对一匹配和分类/回归损失；不做候选生成、RoI 重排或 NMS。每层可有辅助监督，最终输出取最后一层。

## 3. 两种状态模式

- `mode=rssm`：训练时 `z ~ N(mu_q, sigma_q^2)`，并计算 `KL(N(mu_q,sigma_q^2) || N(mu_p,sigma_p^2))`。
- `mode=deterministic`：`z=mu_q`，`KL=0`；其余 query、采样位置、匹配、损失和状态生命周期保持一致。
- 两模式 eval 均使用 posterior mean，不采样，保证评估可复现。
- B 对照只评价**采样+KL 联合包**，不能拆分 sampling-only/KL-only，也不能据此宣称 RSSM 普适或不可替代。

总损失可写为 `L=L_cls+lambda_box L_box+lambda_KL L_KL`；具体权重属于训练配置，不由本架构文档臆造。历史前端允许 `no_grad`，但 query 的 `h/z/feature/anchor` 在固定截断窗口内保留 BPTT。

## 4. 对照顺序、归因与记录口径

主指标固定为 `pts_bbox/KITTI/Overall_3D_moderate`。所有对照同数据、同预算、同 seed、同 query/匹配/损失：

1. **工程值 E**：首版 ObjectQueryHead 的预注册工程候选（deterministic temporal）对 matched mainline。先判断同预算下新 head 是否有工程价值；该差值属于整体替换包，不作 history 或 RSSM 的机制归因。
2. **历史门 A**：same-head current-only 对 deterministic temporal。仅该对照可把增量归因于历史传播。
3. **随机机制门 B**：完全同配置的 `rssm` 对 `deterministic`。仅该对照可把增量归因于采样+KL 联合包。

对每个 seed 先算 `d_s=mean_{e=12..16}(Y_treatment(s,e)-Y_control(s,e))`。报告 3 个 `d_s`、配对均值、paired SD 和 95% t 置信区间：

```text
d_bar = mean(d_s)
SD_d  = sqrt(sum_s (d_s-d_bar)^2 / 2)
CI95  = d_bar +/- t_{0.975,2} * SD_d / sqrt(3),  t_{0.975,2}=4.3027
```

**3 个 seed 是 3 个 seed-level 配对单位，不是 15 个独立重复；CI 的 df=2。** 同时报告每 run 的完整逐 epoch 曲线、逐类别拆解、区间均值，以及“指标值+epoch”的全轮峰值；峰值不替代区间均值做因果判定。无 AP 或逐类 AP 时写 `N/A`。

`+0.30` 只是**本次主线程选择的工程筛选门**，不是统计显著性门，不来自旧证据。旧数据流 `+1.7084` 与 Q-only `+0.663` 来自不同传播/排序路线，不归因于本结构，也不能作为 `ObjectQueryHead` 的收益证据。

## 5. 执行与停止规则

首次只做工程 smoke：仅用 GPU 5/6/7，双帧前向/反向、有限 loss、状态重置/掩码、eval posterior mean 可复现且无 NaN/OOM；通过前不启动正式训练。若 smoke 失败，停止并修复，不产生性能结论。

以下 `+0.30` 均为工程筛选门；即使 2/3 或 3/3 seed 为正，也只是**候选支持**，不能声称机制已证实。

- **E 工程候选**：配对均值 `>= +0.30` 且至少 2/3 个 `d_s>0`，可称“有工程候选价值”；否则不宣称替换 mainline 有收益。灰区先诊断，不扩新结构。
- **A 历史候选支持**：配对均值 `>= +0.30` 且至少 2/3 个 `d_s>0`，只能称 history 有候选支持。负结果或灰区停止 B 扩张，保留当前帧路径，不用 RSSM 解释失败。
- **B 随机机制候选支持**：同配置 `rssm-deterministic` 的配对均值 `>= +0.30` 且至少 2/3 个 `d_s>0`，只能称采样+KL 联合包在该 head/预算下有候选支持，不能称 RSSM 普适有效。
- B 负结果或灰区停止 RSSM 主线；灰区只做 KL 与 posterior 诊断，不搜索新结构。任何状态泄漏、mask 错位或匹配错误都使该 run 无效，不能判为正/负性能。
- fixed-history、fixed-memory、temporal-shuffle 只用于既有配置的机制诊断，不新增模块。

## 6. 风险与可声称边界

- 无可靠 pose、timestamps 或 GT tracking IDs。传播只能称 **learned frame-step propagation**，在传感器坐标系中学习；slot 连续不是同物体保持。
- 遮挡、交叉和 ego motion 可使槽位串目标；任意 latent KL 也不等于几何不确定性已校准。
- 当前观测经深度投影进入每层 posterior，存在绕过历史直接拟合当前帧的风险；必须依赖 A 门而非 loss 下降判断 history 生效。
- 固定 128 query 的 Hungarian set prediction 可能受容量、重复模式和分类/回归权衡影响；NMS-free 不自动保证无重复。
- camera 投影、BEV 轴序、padding/valid 区域和 geometry-center 解码均可能造成错位，smoke 必须先排除。
- 只有 E、A、B 完成统一口径记录后，才讨论 AP 或论文贡献；在此之前不声称“历史有效”“采样+KL 有普适优势”“复现 Sparse4D”或“创新已验证”。实际验证未完，结果只按指定记录追加。


## 7. 工程验证快照（2026-11-04，主线程回报）

已审阅修复主 head 替换、同一 ObjectQueryRSSM 的 mode toggle，以及 mask/IDs/BPTT/yaw/depth
坐标/frontend 加载契约。state 7、aggregation 8、head 11、detector 8、真实 component integration
16 项各单套已通过；初次 CPU 合并 **50 passed in 10.40s**；修 B2 后最终 5 文件一次运行
**50 passed in 10.57s**。本记录线程未独立重跑。

GPU5（`20261104T090235Z`）与 GPU6（`20261104T090410Z`）利用率 100%、safety blocked
仅为历史快照，不代表当前状态；GPU7 旧报告被覆盖。新预检报告位于
`/data/lurui/work_dirs/object_query_architecture_v1_20261104/smoke/20261104T093139_gpu{5,6,7}/report.json`：
GPU5/6 安全门 PASS，执行状态均为 `not_run_preflight_only`；GPU7 安全门 FAIL（util 16%）。
**首次真实 GPU5 尝试 FAILED**：报告
`/data/lurui/work_dirs/object_query_architecture_v1_20261104/smoke/20261104T093413_gpu5/report.json`。
B1 在当前帧原 depth frontend 的 BN 输入 `[1,33]` 处失败，**不是 RSSM 效果失败**。
build 成功，1073 个 frontend tensors 匹配、0 mismatch，54 个旧 keys 跳过，旧候选 0；
peak 641 MiB / reserved 690 MiB。未完成真实 forward，未执行 backward/optimizer，无 AP。
主线程仅修 smoke 为 B2 `[(0,64),(64,128)]` 满足原 BN，非冻结 BN、不改网络，预算 30% 不变；
第二次 GPU5 执行前安全门阻断，报告：
`/data/lurui/work_dirs/object_query_architecture_v1_20261104/smoke/20261104T094346_gpu5/report.json`。
util 100% 超过 5% 门限；free 12028 MiB ≥ 9417 MiB，显存门满足但利用率门失败。
该次未初始化 CUDA，未执行 forward/backward/optimizer；B2 修复未获真实运行验收。
**最终状态：实现+CPU 集成通过，真实 build/frontend 加载成功；真实 full forward/backward 尚未验收，
无正式训练/AP，工程未全面完成。不再重试。** 区间均值与全轮峰值均 N/A。
CPU 工程通过不证明 history/采样+KL 有收益，slot 保持不证明同物体保持，旧 +1.7084/Q-only 不归因于本方案。
详细事实见 `/home/lurui/workspace/R4Det/docs/training_runs_full.md` §203；本轮记录收尾，不启动更多尝试。
