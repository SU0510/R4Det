# 执行规格 (b)：RSSM grounded 预测式动力学预训练（predictive world-model pretrain）

> 派发执行 agent 的**自包含规格**，冷启动照做。完成后主智能体验收（§10）。
> **正式发射（Phase 2/3）需用户显式批准**；Phase 0/1（CPU 核对 + 单 batch smoke）可先行。
> 本规格取代 `rssm_pretrain_arm_spec.md` 的 Stage A 设计（那版 recon 已死、信号空心）；Stage B / 判定门沿用。

## 0. 一句话任务

把 RSSM 的预训练目标从"死掉的复制式 recon"换成**grounded 下一帧占据预测**：用 **prior 通路（无当前观测）** 从递归状态预测当前帧的**原始雷达 BEV 占据**，**bptt2 rollout** 让梯度穿过 transition/prior。
这才真正训练动力学——是官方无状态 GRU（历史帧零梯度）**架构上做不到**的事，是 RSSM 的机制创新点（论文目标 1）。

## 1. 为什么是 (b)：死 recon 的诊断与修复

- **死 recon 根因**（已实读）：`rssm_recon_loss = MSE(decoder(cat[h_t, z_t]), bev_feats_cache)`，z_t 取 **posterior**（`posterior_mu(cat[h_t, e_t])`，rssm_fusion.py:1048/1061），**posterior 直看当前帧观测 e_t** → 重建当前帧 = 平凡复制 → 实测 0.00138 死透。目标是学习特征（代理），无预测间隙。
- **修复**：改用 **prior 通路**（`prior_mu(h_t)`，rssm_fusion.py:1041，**只吃 h_t、不含 e_t**）解码，预测**当前帧的 grounded 几何**（原始雷达占据，非学习特征）。h_t = transition(h_{t-1}, z_{t-1})（1038）只含到 t-1 的信息 → 预测当前帧 = **真 1 步预测间隙**，posterior 无法复制。
- **bptt2 + fw 关**：fw 关 → 历史帧无 write target → 整窗 in-graph（执行会话已核 R4Det.py:2291-2317）→ 预测损失梯度穿过 2 步 transition rollout，**实打实训 transition/prior 动力学**。这是与 GRU 的本质区别。

## 2. 设计

### 2.1 预测目标（grounded、GT-free、稠密）
- **当前帧雷达 BEV 占据格**：从原始雷达点 (x,y) 投影到模型 BEV 网格（`point_cloud_range` + `voxel_size`，bev_h_×bev_w_，与融合同网格），每格占据=1（有点）/0。
- **前景加权**：雷达稀疏，占据格极少 → 用前景权重（参照 depth loss 的 `foreground_loss_alpha`）聚焦占据格，避免被空_cell 淹没。
- **GT-free**：只用原始雷达点，不用标注框（预训练无框监督）。
- 目标构造：pipeline 新变换或模型内从 `points` 计算（extract_feat 的 points 入参，逐帧）。**逐帧**构造窗内每帧的占据目标。
- （可选增强，先不做）delta-占据（预测帧间占据变化=运动）作后续消融。

### 2.2 预测通路（prediction gap）
- 在 RSSM forward 内，从 **prior** 解码：`pred_occ = occ_head(cat[h_t, z_prior])`，`z_prior = mu_p`（deterministic）或 `sample(mu_p, logstd_p)`。
- **occ_head**：新增小预测头（Conv2d → 1 通道占据 logit），区别于现有 decoder（输出特征通道、供死 recon）。
- **关键断言**：occ_head 的输入**不含 e_t**（prior 通路），保证预测间隙。posterior 通路仍供检测融合（不动）。

### 2.3 损失（Stage A）
- **新增 `loss_rssm_forecast`** = 前景加权 BCE（pred_occ logit vs 当前帧占据目标），**主信号**。
- **保留 KL**（prior vs posterior）：现在 prior 必须预测，KL 有意义（不再是对平凡复制 posterior 的弱约束）。free_nats=1.0（trunk 链继承，已核）。
- **保留 props_latter**（融合后 BEV seg，唯一到 RSSM 的稠密 aux）。
- **移除死 recon**（`rssm_recon_loss` 置 0 / 不计算）；**fw 关**（future_write=None）；**框关**（use_box3d_supervision=False）；eval 禁用。
- backbone 稠密 aux（depth/msk2d/props_former）照常训 backbone（freeze_images=True）。

### 2.4 梯度拓扑
- rssm_bptt_steps=2，fw=None → 3 帧全 in-graph。
- forecast 损失在每帧计算，梯度经 transition rollout 回传 → transition/prior/occ_head 被动力学预测训练。
- **smoke 必须实证**：反传后历史步入链的 transition/prior grad_norm>0。

## 3. 实现面（模型代码改动，非纯配置）

1. `rssm_fusion.py` MotionAlignedRSSMFusion：新增 `occ_head`（prior→占据）；forward 暴露 prior 预测（返回或挂属性）；新增 forecast 损失计算（或返回 pred_occ 由 R4Det 算 loss）。
2. 占据目标构造：pipeline 变换或 R4Det 内从 points 投影（GT-free）。
3. `R4Det.py`：接收 pred_occ + 目标，算 `loss_rssm_forecast` 加入 losses；死 recon 移除。
4. 配置：Stage A = trunk n3pkg + box off + bptt2 + fw None + forecast 启用 + recon 关 + eval 禁 + 2epoch。
5. **主仓 commit → 纯拷贝快照（排除 .git）→ SNAPSHOT_BASE → require_snapshot_fresh**；执行盘 git 只读。

## 4. Phase 0 — 可行性核对（CPU/读码，不需批准）

1. 确认 prior 通路无 e_t（rssm_fusion.py:1041 prior_mu(h_t) vs 1048 posterior_mu(cat[h_t,e_t])）。
2. 确认 bptt2+fwNone 整窗 in-graph（R4Det.py:2291-2317 折叠窗，历史帧无 no_grad）。
3. 确认 points 逐帧可用、BEV 网格参数（point_cloud_range/voxel_size/bev_h_/bev_w_）可投影占据。
4. 确认死 recon 移除后 RSSM 仍有 forecast+KL+props_latter 梯度承载。
5. 落 Stage A 配置 + 模型改动草稿，`Config.fromfile` 断言开关生效。

## 5. Phase 1 — 冒烟门（单 batch GPU，先过再发射；本方案核心 validity 全在此）

1. **forecast 损失活着**：`loss_rssm_forecast` 量级显著 > 死 recon 的 0.00138（不是近零）；有限、无 NaN。
2. **预测间隙实证**：断言 occ_head 输入不含 e_t；prior 预测与 posterior 重建分离。
3. **rollout 梯度实证**：反传后**历史步**入链的 transition/prior grad_norm>0（bptt2 真穿过状态链，不是单步）。
4. **★ 静态复制基线对照（防第二个死任务）**：计算"用上一帧占据当当前帧预测"的 static-copy 损失。**forecast 损失必须显著低于 static-copy 基线**，否则 RSSM 只在学静态复制、没学动力学 → 判 validity 失败，停下报告（不得发射）。
5. **目标 grounded sanity**：占据目标与原始雷达投影逐格一致（抽查几帧）。
6. **fw loss 键缺席**（fw=None 生效）；**框 loss 缺席**（box off）。
7. **VRAM 实测**：3 帧全 in-graph 无 fw checkpoint 保护 → 实测峰值；OOM 则 Stage A 降 bs1×GA12（预训练协议自定，不碰 Stage B 对照协议）。
smoke 任一不过不得发射；日志保留。

## 6. Phase 2 — Stage A 预训练发射（需用户批准）

- GPU6（UUID `GPU-31dee648-…`，与 trunk 同卡）；发射前查空 + grep 禁触；GPU4 禁用。
- 保护性 systemd 五件套（WorkingDirectory=快照、CVD=UUID、TMPDIR=/tmp、--deterministic --seed 0、Restart=on-failure/30s+StartLimit、ExecStartPre=require_snapshot_fresh）。
- 2 epoch（官方第2层 1epoch@8×A800，单卡给从零 RSSM 余量；smoke 看 forecast 收敛可微调）。
- 收敛读数 = forecast/KL/props_latter loss 曲线（eval 禁）；存每 epoch ckpt；产物 `pretrained_rssm_pred.pth`（forecast 收敛最佳/末 epoch）。
- 发射验收：unit active/running、MainPID cgroup=app.slice、receipt running、GPU UUID、首有限迭代；保留证据。

## 7. Phase 3 — Stage B 检测发射（需用户批准）

- trunk n3pkg 原样（bptt0+fw，开框），`load_from=pretrained_rssm_pred.pth`（RSSM 动力学预热），18e，协议与 trunk 逐项对齐（seq3/BPTT0/bs2×GA6=eff12/5706iter/lr2e-4 cosine/seed0）。
- GPU6 同卡、五件套、快照同流程。逐 epoch val Overall_3D_moderate。

## 8. 判定门（预注册，发射前冻结）

- **Peak-3 Mean** vs trunk **45.9742**，bs=1（R3.2），±2.0：≥47.97 成立 / 43.97–47.97 无差异 / ≤43.97 判负。
- 中段止损 ep8–10 均值 vs 44.92，≤42.92 且无升势停机。
- **机制读数（判定后补）**：① forecast 收敛曲线 + static-copy gap（动力学学到多少）；② KL raw mean（bptt2+fn1.0+fw关 首个干净组合）；③ train AP vs trunk 77.11；④ 逐类；⑤ 残差幅度比（vs 6.93）；⑥ **动力学预测质量与 AP 的相关**（本方案核心机制问题）。
- **公平性副产物**：RSSM 经 grounded 动力学预热，与无状态 GRU 的机制差异被实证（论文目标 1）。

## 9. 与 GRU 的机制对照（论文叙事）

- 官方 GRU：历史帧 torch.no_grad 零梯度（f07c0a2 实读）、无状态单步 → **架构上无法跨帧训动力学、无法做未来预测**。
- 本方案 RSSM：bptt2 rollout + prior 通路 grounded 下一帧占据预测 → **学动力学世界模型**，GRU 做不到。这是真正的机制创新点，不是 fw 假装动力学。

## 10. 验收标准（主智能体据此验收）

1. **validity 全过**（§5）：forecast 活着、预测间隙实证、rollout 梯度实证、**static-copy 基线显著击败**、目标 grounded、fw/框 loss 缺席、VRAM。
2. **实现正确**：occ_head 走 prior（无 e_t）、死 recon 移除、bptt2+fwNone 整窗 in-graph、占据目标 GT-free 投影正确。
3. **发射合规**：两阶段五件套、快照 SNAPSHOT_BASE+require_snapshot_fresh、deterministic seed0、GPU6 UUID、cgroup、receipt、执行盘 git 只读、OMP≤4。
4. **Stage A 产物**：pretrained_rssm_pred.pth + forecast/KL 收敛曲线 + static-copy gap。
5. **Stage B 完整曲线**：逐 epoch Overall、Peak-3（均值+3epoch）、Best Val、ep8–10、逐类。
6. **判定一致 + 机制读数齐全**（§8）。
7. **证据可追溯**：配置/ckpt SHA、GPU UUID+nvidia-smi、完整日志；training_runs_full.md 追加节（**先查尾部最大 § 号**）+ todo 标记。

## 11. 禁止 / 止损 / 风险

- 未经批准不得发射 Phase 2/3；不得按结果改 §8 判定门；不得扰动 GPU5/7 在训；GPU4 禁用。
- **static-copy 基线不击败 → validity 失败，停**（这是第二个死任务的防线，最重要）。
- forecast 近零 / rollout 无梯度 / 预测间隙破 → 停，报根因。
- 风险：① 雷达稀疏 → 前景加权 + static-copy 防线；② 场景静态 → forecast 退化为复制（static-copy 检测）；③ VRAM（3帧 in-graph）→ 降 bs 预案；④ **§316.4 数据侧墙 + bptt2 判平前科 → AP 预期低**。
- 日志/launch/receipt/曲线全保留；清理只删 *.pth 先写 manifest；UTC+8 汇报。

## 12. 诚实定位

**这是论文机制/公平性研究（目标 1），不是 AP 天花板赌注（目标 2）。** §316.4 数据侧墙 + fwbptt2 判平 + 死 recon 三重证据 → AP 突破预期低。
价值：① 把 RSSM 动力学监督做真（grounded 预测，非死 recon/fw 假装）；② 实证 RSSM vs GRU 的机制差异（世界模型预测能力）；③ 结 §194 公平性。
**AP 主赌注仍是数据侧 A1+A4。** 即便本臂 AP 判平，"grounded 动力学预热对 AP 无增益"也是数据侧墙的机制证据 + 论文创新点实证。

## 13. 下游

- 成立 → grounded 动力学预热进主线，RSSM 世界模型叙事立住。
- 判平/判负 → 记录机制读数（forecast 学到动力学但 AP 不变 = 数据侧墙又一证据），创新点（GRU 做不到的预测能力）仍入论文。
- static-copy validity 失败 → 说明雷达占据预测退化为静态，转 delta-占据（运动）目标或换 grounded 目标，另议。