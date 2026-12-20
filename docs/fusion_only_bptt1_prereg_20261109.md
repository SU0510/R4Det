# 预注册：B-b 臂 —— fusion-only 选择性 bptt1 + BufferedPredictive 残差 predictor（2026-11-09）

工作区：`/data/lurui/source/r4det_fusionbptt1_20261109`（主线
`r4det_laca_sgcb_20261105` 的 `cp -a` 快照，分支 codex/official-parity-20261105
逐位一致 + 本臂改动）。本文写于任何 24e/18e 训练数据之前。

## 1. 动机：递归死梯度是 predictor 线四连败未覆盖的格

predictor 线已四连败，每败各排除一个混淆：

1. **§180（common-mode shortcut）**：直接回归 e_{t+1} 被判负 —— 目标含 82%
   sample 无关平滑共模，平凡可拟合。
2. **inline pred（§209，2026-11-07）**：同帧目标存在因果泄漏
   （deform-align 看到了目标帧 feat，copy 解可达），探针
   `PRIOR_BELOW_PERSISTENCE`（cal_gap −0.0792、win 0.437）。
3. **BalanceV1（§208）**：per-cell free-bits/balancing KL 判负（−1.66），
   主线逐元素 free_nats 配方确立。
4. **§208.8（bptt0 死梯度）**：burn-in 整帧 no_grad 下 predictor 死梯度，
   bufpred 用 keep_pred_grad + checkpoint 修复了 predictor 自身，但
   **递归连接仍是断的**：当前帧用的 h_1/z_1 是 detach 常量，t=2 的 KL 与
   检测梯度不穿过 t=1。

四败格覆盖了「目标形式」「因果边界」「KL 配方」「predictor 活性」，唯独
**递归梯度通路**这一格没有单独打开过。历史全图 bptt1（§8 时代 fgfull
bptt1）OOM（22.5GiB）且变量混杂（backbone/LACA/头全带梯度），从未以
「只给 fusion 子图建图」的形式与 bufpred 配方组合测试。B-b 臂即补这一格。

## 2. 机制设计（实现于快照，非本仓库）

- 检测器 `R4Det.forward_train`：新配置参数 `rssm_fusion_only_bptt`。
  folded 循环（`rssm_bptt_steps=1` 覆盖 t=1）对 t=1 帧整帧
  `torch.no_grad()`（backbone/LACA/depth/FRPN 准备全部无图），fusion 以
  `fusion_bptt=True, detach_state=False` 调用；extract_feat 内
  `rssm_history_losses` 收集块局部 `torch.enable_grad()`，保证 t=1 的
  KL/recon/pred 历史损失带图进入总损失（加权语义与历史 bptt1 的
  `rssm_history_losses` 路径逐位一致：`(Σhistory + current)/(n+1)`）。
- fusion 新类 `FusionOnlyBPTTBufferedPredictiveRSSMFusion`（继承
  BufferedPredictiveRSSMFusion）：t=1 用
  `torch.utils.checkpoint(use_reentrant=False)` 从 detach 输入
  （h_0/z_0/feat_1）重建**完整** fusion 前向（align→ConvGRU→prior→
  posterior→decoder/output_proj→predictor，范围大于 bufpred 的
  `_prediction_path`），仅保留 detach 输入与必要输出；h_1/z_1 带图存储。
  predictor 跨帧残差目标逻辑不变（t=0 buffer 在 t=1 结算 + t=1 buffer 在
  t=2 结算，双对监督）。
- **双入口 detach**（钉死项）：t=1 的 feat_1 只以
  `feat_in = feat.detach()` 进入 fusion 图，posterior encoder 输入与
  deform-align 的 feat_cur 输入共用同一 detach 值。梯度只流经 fusion
  模块参数（align/GRU/prior/posterior/decoder/output_proj/predictor），
  止步于 detach 边界。
- checkpoint 重建的两条纪律（2026-11-09 探实证）：(1) 重建函数不读任何
  可变模块状态——`_pred_buffer`/`_pred_buffer_valid` 以 forward 时刻捕获
  的参数传入（否则 backward 重算时读到下一帧 buffer，梯度静默污染，
  probe 复现）；(2) 状态/buffer/per-sample 损失的发布在 checkpoint 返回
  之后进行。
- 已知代价：checkpoint backward 重算使 t=1 fusion 内 BN（encoder/decoder/
  predictor）running stats 双更新（momentum 0.1 同批两次），与 bufpred
  predictor 路径既有先例一致；对 eval 统计影响为每 iter 一次同批再混合，
  有界且方向中性，不构成混淆变量。

## 3. 单变量声明

相对**在跑的 bufpred run**（`..._bptt0_laca_sgcb_bufpred.py`，GPU 5/6/7），
唯一变量组 = **递归梯度通路**：

- `rssm_bptt_steps: 0 → 1` 且 `rssm_fusion_only_bptt: False → True`，且
  fusion 类型 → `FusionOnlyBPTTBufferedPredictiveRSSMFusion`。
- 该 flag 组合只有同时打开才生效：任一单独打开均为惰性（bptt_steps=0 时
  folded 循环为空；flag 关时 fusion_bptt 不传，走 bufpred 原路径）。
- 不变量：KL 主线逐元素 free_nats=1.0 配方、KLScaleSchedulerHook
  0→8e ramp、18e schedule、bs2×GA2 三卡有效 batch 12、LACA、SGCB、
  predictor 残差目标、pred_weight=1.0、init/pretrained 权重。

## 4. KL 约定（钉死项）

- 配方保持主线逐元素 free_nats=1.0 + kl_scale ramp（0→8e），禁止引入
  balanced/per-cell（§208 已判负 −1.66，不重试）。
- t=1 的 history KL 保留，与 t=2 同配方同 ramp 权重，实现对齐历史 bptt1
  （fgfull_N3_..._bptt1 / `rssm_history_losses` 路径）的加权语义。
- **写明**：bptt1 下 KL 项比 bptt0 多一项（t=1 + t=2 各一项，等权平均），
  KL 总压力略高，属 bptt1 语义自带，**非混淆变量**；若 B-b 与 bufpred 出现
  KL 相关动力学差异（clamped_ratio、kl_raw 轨迹），归因时按此项校正。

## 5. 验收门（对照 §209.5 探针协议与统一记录口径）

性能口径一律双写：区间均值（fixed window ep12-16 五轮等权）+ 全轮峰值
（指标值+epoch）；禁止含糊 BEST。

- **机制门（探针，ep8/ep12 各一次，协议同 §209.5/§107.6 只读探针）**：
  next_frame（h=1）prior vs rival 的 `cal_gap > 0` 且 `win > 0.5`。
  bufpred 在跑 run 的同期读数作为对照基线。
- **AP 门**：ep12 `pts_bbox/KITTI/Overall_3D_moderate ≥ 43.53`
  （bufpred 对应 readout 的同点对照线）。
- 双门全过 → 判机制成立，续跑至 18e 并做逐类拆解；机制门过、AP 门不过 →
  机制归因分析（逐类 + 误差诊断），不叠超参；机制门 FAIL → 走 §7 停止条件。

## 6. 显存与启动护栏（torch 2.0.1 口径，已实锤）

- **allocator**：环境 torch 2.0.1+cu118，`expandable_segments` 是 2.1+
  选项，**不可用**。默认 launch 配置：
  `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128,garbage_collection_threshold:0.9`
  （保留 max_split 防 1.42GB 连续块碎片 OOM；gc_threshold 0.6→0.9，GC
  仅近峰值触发而非每迭代——在跑 bufpred 慢 2.6×（4.40s/iter vs 主线
  1.72s vs 同配方无 predictor 臂 2.20s）的根因即 0.6 阈值 GC 风暴）。
- **回退阶梯**：launch 即 OOM → gc_threshold 依次 0.9 → 0.8 → 0.6
  （0.6 为已验证可跑配置）；替换依据记录进实验记录。
- **根因判断**：稳态显存峰值 ~22.5GB vs 单卡可用 ~23.4GB，余量 <1GB，
  属「容量 + 瞬态峰值为主、碎片为触发」的复合问题。
- **预期**：~2.3-2.5s/iter（3 卡 bs2×GA2，GC 风暴缓解后）；显存预算
  ~22-23GB；launch 后前 50 iter 校验 time 值，**>4s 即停下排查**（此时
  嫌疑是 checkpoint 机制而非设计，需给出分解证据）。
- **bs2 硬约束**：BN1d 拒绝 bs1（DP smoke 2026-11-08），不得以 bs1 试
  OOM。
- **实现侧压峰值**：t=1 checkpoint 重建只保留 detach 输入 + 必要输出
  （h_1/z_1/output/recon/e_hat），e_aligned_for_target 仅作 transient
  skip 输入，不新增长生命周期大 tensor（复用 bufpred 模式）。

### 6.1 显存增量估算（vs 在跑 bufpred，bs2×GA2 单卡口径）

- bufpred bptt0：t=1 为 keep_pred_grad 帧，只保留 predictor 子图 checkpoint
  输入/输出（~0.5GB 级）。
- B-b bptt1：t=1 完整 fusion 前向走 checkpoint。无 checkpoint 时 fusion
  子图激活保留约 ~0.8-1.4GB（bufpred docstring 口径，256ch×216×248×bs2）；
  checkpoint 后保留仅 detach 输入（h_0/z_0/feat_1 ≈ 3×110MB）+ 输出
  （h_1/z_1/output/recon/e_hat ≈ 0.5GB 级）+ backward 重算瞬态（单帧
  fusion 激活，~1GB 级、backward 内即释放）。
- 相对 bufpred 的净增量估计 **~+1.0-1.5GB 峰值**（状态图 + checkpoint
  输出 + backward 重算瞬态），落在 §6 的 <1GB 余量边缘之外 → 属「需要
  gc_threshold 护栏跑」而非「确定 OOM」；以 smoke 实测为准，若 launch
  50 iter 稳定超 23.4GB，按回退阶梯处理。
- 速度：fusion checkpoint 重建本身值几十 ms/iter（bufpred 经验），预期
  净变化由 GC 风暴缓解主导（0.6→0.9），总口径 ~2.3-2.5s/iter。

## 7. 停止条件

- ep8 或 ep12 探针 `cal_gap ≤ 0` 或 `win ≤ 0.5`（两读数均不达标即 FAIL，
  单点过线不续判）→ **predictor 线关闭**：递归通路格以负结果归档（给出
  机制级归因：t=1 梯度是否真的到达、prior 校准是否移动、AP 是否受损），
  四格（目标形式/因果边界/KL 配方/递归通路）覆盖齐全，predictor 不再
  立项，资源回到 Q 线。
- launch 50 iter >4s 且归因指向 checkpoint 机制开销 → 停训改设计，不换
  allocator 硬扛。
- 任何 NaN/loss 发散 → 按训练记录规范记录后停训归因。

## 8. 数据流差异图

```
bptt0 bufpred（在跑）：
  t=0 burn-in   : no_grad 整帧（backbone/LACA/depth/fusion 全无图）
  t=1 burn-in   : no_grad 整帧；fusion 内 keep_pred_grad：
                  predictor 子图 checkpoint 重建 → e_hat_1 带图入 buffer
                  状态存储 h_1/z_1 = DETACHED          ← 递归在此断开
  t=2 current   : 全图梯度；pred loss 结算 buffer_1；
                  KL_2 / det_2 只见 detach 常量 h_1/z_1

B-b fusion-only bptt1（本臂）：
  t=0 burn-in   : no_grad 整帧；fusion keep_pred_grad → e_hat_0 带图入 buffer
  t=1 folded    : 检测器整帧 no_grad（backbone/LACA/depth 零梯度）；
                  fusion fusion_bptt=True：完整前向 checkpoint 重建
                  （align→GRU→prior→posterior→decoder/output_proj→predictor），
                  状态存储 h_1/z_1 带图；t=1 KL/recon/pred 经
                  enable_grad 块入 history loss（同 bptt1 历史加权）
                  pred loss 结算 buffer_0（t=0→t=1 对）
  t=2 current   : 全图梯度；KL_2 与 det_2 经 h_1/z_1 反传穿过 t=1 的
                  align/ConvGRU/posterior/output_proj；
                  pred loss 结算 buffer_1（t=1→t=2 对）
```

## 9. 测试与证据（实现完成时点）

- 快照 CPU 单测 `tests/test_fusion_only_bptt.py`（10 项）+ 回归
  `tests/test_buffered_predictor.py`（9 项）全过（见最终报告全文）。
- checkpoint 语义实证 probe：outputs 带图、参数梯度可达、外部图张量
  （buffer）梯度可达、可变状态读取在重算时污染梯度（已按纪律规避）、
  RNG 保持、BN 双更新确认。
- CPU 端到端 smoke（真实 R4Det + 真实 TJ4D batch，forward_train+backward）
  结果见最终报告。
