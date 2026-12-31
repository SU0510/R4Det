# 局部未来存在性写入损失：预注册（2026-11-27）

## 1. 假设

BPTT0 截断了当前检测损失通往过去状态生产者的梯度，因此共享写入参数只能由当前帧目标训练，不能因“过去信息在未来被使用”获得直接信用分配。

本臂在最后一个历史帧 \(t-1\) 局部重开 RSSM 状态路径，用一个 state-only 对象头预测“上一帧 GT 对象在 \(t\) 帧是否仍存在”。它直接训练 \(t-1\) 的 encoder/transition/posterior/alignment，但不保留 backbone/LACA 图，也不把当前检测梯度接到历史帧。

## 2. 唯一干预

- 基线：`TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py`。
- 处理：`TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_future_write.py`。
- 唯一模型差：`model.temporal_fusion.future_write`。
- N3、BPTT0、SGCB-v1、初始化、有效 batch、18e cosine、KL schedule、评估协议均不变。

## 3. 目标与梯度契约

- 候选：\(t-1\) 帧全部有效 GT（排除 `label=-1`）。
- 正例：在 \(t\) 帧有同类、BEV 中心距离 ≤2m 的一对一匹配。
- 负例：未匹配的消失对象。
- 输入：\(h_{t-1}/z_{t-1}\) 在上一帧 GT 中心的 3×3 平均特征；不输入当前帧特征、当前雷达或未来观测特征。
- 损失：正负平衡 BCE，`loss_weight=0.1`；单批次缺少正例或负例时贡献零并记录计数。
- 雷达计数只作诊断；因缺少可靠 ego pose，本臂关闭 `radar_zero_only` 训练筛选，避免未来雷达选择偏差。关闭时训练路径不逐点统计雷达（计数记为 `-1`），radar=0 子集只在评估/机制探针中报告。
- 最后历史帧使用自定义 checkpoint：前向不保存状态路径 activation，反向重算并恢复 RNG/BN buffer。
- 历史 recon/KL 不进入总损失；当前帧 recon/KL 和检测损失保持基线。
- future head 推理时丢弃，只保留其对状态的塑形。

## 4. 发射前验收

1. `tests/test_future_write.py` 全部通过。
2. 全模型 CPU 构建：基线/处理共享 state_dict 逐张量一致，只多 future-head 参数。
3. 真实 batch smoke：
   - 当前帧公共 loss 与基线一致；
   - 融合 BN buffer 前向一致，checkpoint 反向前后不变；
   - future-only backward 对 head/encoder/posterior/transition/alignment 均非零；
   - 存储状态已 detach，pending loss 清空；
   - 无 NaN/Inf，目标同时有正负例；
   - 记录峰值显存。
4. 配置 diff 去除 `future_write` 后与基线完全相等。

### 4.1 已完成验收

- `tests/test_future_write.py`：13 passed。
- 全模型 CPU 构建：1439 个共享张量 `missing=0 / mismatch=0`；仅多 6 个 `temporal_fusion.future_write_head.*` 张量。
- 五个实现/配置文件 `py_compile` 通过。
- CUDA 融合 smoke（物理 GPU7，真实 SGCB ep16 融合权重，256 通道、16×16 合成 BEV）：state parity、BN forward parity、checkpoint BN preservation、state detach 均通过；future-only backward 对 head/encoder/posterior/transition/alignment 均非零，decoder 无梯度，loss=0.06494。证据：`docs/evidence/future_write_cuda_fusion_smoke_20261127.json`。
- 真实全模型 GPU batch smoke 尚未执行：GPU0–3/5–7 被占用，物理 GPU4 对 PyTorch 不可见。`CUDA_VISIBLE_DEVICES=4` 实际映射到已被占用的物理 GPU5，首次分配即 OOM；这不是空闲卡。不得抢占在跑训练。
- 全模型 CPU forward smoke 不能作为替代门：基线在自身 `deformable_cross_attention.py` 的 CUDA-only 3D 可变形注意力路径失败（`depth_score` 未赋值）；未修改该无关基线代码。

## 5. 训练机制门

- `loss_rssm_future_write` 不塌缩为常数，正负例计数持续非零。
- 序列留出集上，future head 超过 \(f_{cur,t-1}\)、几何和 persistence 基线；radar=0 子集单独报告。
- 固定当前特征、打乱/清零过去状态，在 radar=0 持续对象上 AP 或存在性读数显著下降。
- 若辅助头可学但主检测器对状态置换不敏感，只判“写入成功、读取未闭合”，不得声称存在性记忆已解决。

## 6. AP 门

- 同物理卡、同协议、同初始化/seed 对照。
- 主判据：Peak-3 Mean `pts_bbox/KITTI/Overall_3D_moderate` ≥ +1.0。
- Ped/Cyc 保护门不得低于基线；同时报告 Best Val、ep12–16 mean/median、逐类别和完整逐 epoch 曲线。
- 18e 完整跑完才作终态；6e/12e 只作明显失败筛选。

## 7. 失败归因

- 目标无双类：标签/匹配问题，停止，不加权调参。
- loss 塌缩：当前观测或 persistence 捷径，重定义目标，不扩 seed。
- 写入梯度消失：checkpoint/接线问题，修复后重跑 smoke。
- 写入通过、AP 不动：读取侧未闭合；另立读取压力臂，不与本臂混写。
- AP 下降且 Cyc 受伤：共享表示干扰，关闭本臂，不叠加第二个机制。

## 8. 已知边界

- 无实例 ID/可靠 ego pose，2m 同类匹配是含 ego 运动噪声的 proxy。
- 本臂不包含读取侧模态 dropout 或 existence consumer，不能单独保证 AP 提升。
- 完整训练尚未发射；必须使用 systemd user service 保护性启动，并按项目启动规范验收。
