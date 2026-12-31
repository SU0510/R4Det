# 预注册：SGCB + LACA + BufferedPredictiveRSSMFusion（v2 残差跨帧 predictor）18e（2026-11-08）

> 本文档在启动前冻结。跑前不改动任何验收门。

## 1. 问题与假设

三次 predictor 实验的负结果链（全部已归档）：

| 实验 | 梯度 | 因果 | 目标 | 结果 |
|---|---|---|---|---|
| §208 balancev1 主线 | **死**（BPTT0 no_grad 吞 buffer graph） | — | e_{t+1} | −1.66（全 KL 配方的锅，predictor 零参与） |
| §180 12e | 活 | 干净 | e_{t+1} | pred_loss 0.0033 但探针 PRIOR_BELOW_PERSISTENCE |
| inline（2026-11-07） | 活 | **泄漏**（alignment 吃目标帧 feat） | e_t | pred_loss 0.0006 但探针 win 0.31，AP −1.3，深 V 36.09 |

**H1**：三个失败对应三个独立病根（死梯度 / 因果泄漏 / 公共模态糊弄）。
`BufferedPredictiveRSSMFusion` 一次关掉全部三个：

1. **死梯度**：detector 在最后一个 burn-in 帧以 `keep_pred_grad=True` 调用
   fusion；fusion 内部 `torch.enable_grad()` 只为自身模块建图，backbone/LACA
   保持 no_grad（fusion 子图 ~0.8–1.4 GB）。
2. **因果泄漏**：目标回到跨帧 e_{t+1}——h_t 计算时 feat_{t+1} 不存在，拷贝解
   物理消失。
3. **公共模态**：目标改为残差 `e_{t+1} − align_z(e_{t+1})`（模型自身 z 对齐
   conv 扭曲后相减），~82% 平滑公共图相消；predictor 额外接收
   `align_z(e_t).detach()` 作 skip 输入但 loss 只评残差。

**H2**：SGCB 单卡观测 run（ep12–16 = 46.3990，峰 47.5247@ep9，probe1 同
checkpoint 配对 +3.07）说明读出端增益真实存在。本 run 检验「SGCB 读出 +
v2 predictor 机制训练」可否叠加为完整候选。

## 2. 变量边界（多变量声明，非单变量消融）

相对 **SGCB 单卡观测 run**（`..._laca_sgcb`，GPU4）：变 ① predictor 加入
（+buffer 接线+残差目标）② 协议单卡 GA6 → 三卡 GA2（BN 统计与梯度累积顺序
不同，与主线三卡口径对齐）。

相对 **inline_pred run**（GPU5/6/7，判负）：变 ① SGCB 加入 ② predictor 接线
inline→buffer 残差 ③ KL 同为主线版不变。

正/负结果均**不能单变量归因**。若为正且要拆分，需补：SGCB+LACA 无
predictor 臂（分离 predictor 贡献）；若为负，优先归因顺序：先查 predictor
是否重演 §180（探针），再查 SGCB 在三卡协议下是否复现单卡增益。

## 3. 实现与验证状态（2026-11-08，已完成）

- `BufferedPredictiveRSSMFusion`（commit `6ca6d72`）+ detector 口子
  `rssm_keep_pred_grad`（条件传参，主线签名零改动，commit `badb6cf`——修复
  过程中自查出无条件 kwarg 会让全部主线配置 TypeError 的缺陷）。
- CPU 单测 **9/9**：梯度活性（buffer graph → predictor/prior_mu/transition
  三级非零）、graph-less buffer 安全（非末帧 no_grad 产出零贡献常数）、
  eval 与主线父类**逐位一致**、KL 与主线**逐位一致**、残差恒等式、
  sample_valid 掩码、全无效 batch 有限、reset 清 buffer。
- 完整模型 config 链 build 成功；checkpoint 兼容性与已验证 SGCB run 完全
  一致（RSSM 模块本就随机初始化，pretrain 热启动 backbone/LACA/头；新增仅
  predictor 8 键）。
- 成熟加速全启用：LACA `gradient_checkpointing`（基座继承）、anomaly off、
  numba-jit eval。

## 4. 启动前硬门

- [ ] GPU5/6/7 空闲（inline_pred 18e 跑满后自动交接）。
- [ ] 契约检查：BufferedPredictiveRSSMFusion / free_nats=1.0 / pred_weight=
      1.0 / publish_aligned_states=True / SGCBAnchor3DHead / LACA+gc /
      N3 BPTT0 / 18e / bs2×GA2 / 无 beta_dyn / 无 free_nats_per_cell。
- [ ] 单卡冒烟 ALL OK。
- [ ] DDP 3 卡 2-iter 冒烟：stat_pred_loss 非零（跨帧 graph 通路活的直接
      证据）、无 NaN/OOM/Traceback、显存峰值记录。
- [ ] 冒烟 checkpoint predictor 权重非零门。

## 5. 运行验收门（跑前冻结）

1. **KL 稳态形态门**：kl_raw ~0.4–0.7 平台、clamped ≥90%、std 不饱和。
2. **梯度活跃门**：ep2 vs ep4 predictor 权重非逐位变化（§208.8 规范）。
3. **机制门（主判）**：ep8/ep12 §107 冻结探针 next_frame frame2
   `cal_gap > 0` 且 `win > 0.5`。泄漏解已在结构上移除，本门若仍 FAIL，
   说明残差目标仍被公共模态残余或 persistence 主导——如实归档。
4. **AP 门**：ep12 Overall 3D moderate ≥ 43.53（主线 mask_v2 ep12 44.5340
   − 1.0）；SGCB 单卡峰 47.52 提示上行空间，但单卡→三卡协议差使预期保守。
5. **pred 收敛形态**：stat_pred_loss 单调下降至 < §180 的 0.0033 视为正常
   （残差目标幅值本就小于绝对图）；关键是探针是否同步改善。

## 6. 统一口径

- 主窗口 ep12–16（n=5）区间均值 + 全轮峰值（+epoch）+ best saved，三者齐报；
- 对照：主线 mask_v2（44.2573 / 45.0920@ep13）、SGCB 单卡观测（46.3990 /
  47.5247@ep9，协议不同单列）、inline_pred（判负）、klonly_laca（−1.61 vs
  主线同窗口）；
- 单 seed 观测 run。

## 7. 停止条件

- ep12 AP 门击穿 → STOP + 探针归因；
- 显存 OOM 超出升级梯（fusion 子图自带 recompute：predictor 输入 detach 一路
  → stride-2 → bs 调整）可解范围 → STOP 重设计；
- std 饱和 / kl_raw 趋零 → 与 KL 配方相关的形态病，记录归因。

---

## 8. 启动后补记（2026-11-08，不改动任何验收门）

- **OOM 抢救链**：首次启动死于 backward 期碎片（allocated 21.47GB + 210MB
  请求失败，reserved 22.89GB，物理空闲 2.3GB）。修复：checkpoint 预测路径
  复用主 pass `e_aligned_for_target`（省 encoder/align 重算瞬态 ~0.8GB）+
  `max_split_size_mb:128,garbage_collection_threshold:0.6`。
- **bs1×GA4 否决**（升级梯最后级）：深度网 `mlp_input` BN1d 训练态吃
  `(1, 33)`，PyTorch 拒绝 batch-1 统计——不改主线共享代码不可跑。回退
  bs2×GA2，协议与主线/inline 完全一致（有效 batch 12），**无协议偏离**。
- 最终 13:13:56 UTC 启动，Epoch[1][50/1902] 越过致死窗口，stat_pred_loss
  非零；明细见 `docs/training_runs_full.md` §210.1。

## 9. 终止补记（2026-11-09，不改动任何验收门）

- **用户主导提前终止**（13:58 UTC，ep11[300/1902]）：判据为指定对照
  （SGCB 单卡观测）口径差距——ep9 44.32 vs 47.52（−3.2）、best saved
  42.77 vs 46.3990（−3.6），cosine 后段不支持追平；对主线同期未落后
  （ep9 +0.45）。属协议修订，非门触发；如实记档 §210.2。
- **门 3（§107 探针，主判）未跑**，机制判决悬置；ep8.pth 在盘可补跑。
- 门 2 PASS（ep2 vs ep4 权重 max|Δ|=0.1237）；门 4 未到判点（ep9 已越
  43.53 但指定对照口径不达标）；其余门未到判点。
- 预留的无 predictor 分离臂（§2）随终止一并挂起。
