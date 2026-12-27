# Stage B PathC readout / prior_logstd 修复审计（2026-12-23）

- **目的**：在正式开新 Stage B 前，用完整 Stage A v5d-AB `epoch_3` checkpoint 验证
  `prior_readout` LeakyReLU 修复、`prior_logstd` 直接监督、state-only 泄漏、branch-off
  和真实训练 batch 的梯度/显存。
- **配置**：`configs/r4det/TJ4D-R4Det_rssmpretrain_stageB_pathC_v5c_18e.py`（非 IGDR）
  + AB 匹配开关：`forecast_occ.use_prev_z=False`、`prior_occ.use_logstd=True`、
  `prior_occ.use_prior_sample=True`、`prior_occ.separate_continuous_head=False`、
  `prior_std_weight=0.0`。
- **checkpoint**：`/data/lurui/work_dirs/predpretrain_stageA_v5d_AB_sample_logstd_seed0_gpu5_20261222/epoch_3.pth`
- **设备**：GPU7（`GPU-a29849fe-add2-351c-878e-b6b103bb091e`），只读；无 optimizer 持久化、无 checkpoint 保存。
- **脚本**：`/data/lurui/work_dirs/stageB_readout_fix_audit_20261223/probe_readout_fix_audit.py`
- **结果**：`audit_ab_ep3_bs2.json`（真实 `batch_size=2`，2 个 batch：`[10188, 5281]`、`[3144, 2476]`）；
  `audit_ab_ep3.json`（`batch_size=1` 对照）。

## 1. 加载与结构

| 项 | 结果 |
|---|---|
| 缺失 keys | 11 个，全部为 Stage B 新增模块：`prior_readout`、`history_gate`、`aligned_prior_readout`、`aligned_prior_gate` |
| 非预期缺失 | 0 |
| 非预期多余 key | 1 个：既有 `pts_bbox_head.sgcb_refiner._kpt_units` |
| `prior_occ_head` 输入通道 | 768（`h + mu_p + logstd_p`），权重完整加载 |
| `occ_pred_head` 输入通道 | 256，权重完整加载 |
| `prior_readout` 激活 | `LeakyReLU`；最后一层仍零初始化（`max_abs=0`） |
| `prior_occ_use_logstd` / `use_prior_sample` | True / True |
| `prior_occ_separate_cont` | False（与 AB checkpoint 匹配） |

## 2. 核心梯度（`batch_size=2`，两 batch 范围）

- **`prior_logstd` 直接监督已生效**：
  - `L_prior_recon` → `prior_logstd`：`0.00295 / 0.00137`
  - 同期 `L_KL` → `prior_logstd`：`0.000426 / 0.000308`
  - 即 prior_recon 的 logstd 梯度约是 KL 的 **6.9× / 4.5×**，不再只靠 KL。
  - `L_prior_recon` → `prior_occ_head`：`0.091 / 0.029`，prior 重建头在更新。
- **`prior_readout` 修好后能被检测打开**：
  - step0：`L_det_box` → `prior_readout` 梯度 `4.26 / 6.21`，但到 `prior_mu` 仍为 `0`
    （最后一层零初始化，符合设计）。
  - 对 `prior_readout` 单独做一步 SGD（lr=0.05）后，同一 batch：
    - `L_det_box` → `prior_mu`：`0.389`（激活前为 0）
    - `L_det_box` → `aligned_prior_readout`：`1.08`（激活前为 0）
  - 说明 LeakyReLU 修复解决了“第一层梯度回不来”的问题；零初始化最后一层只需一步更新就会打开。
- **`history_gate`**：
  - 初始化输出/饱和率均为 0（零初始化）；
  - `L_det_box` 对其梯度非零：`1.47 / 1.57`，一步训练后应能打开。
- **`L_forecast`** 能训练 `occ_pred_head`（`0.093 / 0.093`）及状态路径；
  **`L_post_recon`** 训练 `posterior_occ_head`（`0.346 / 0.283`）。
- KL 状态：raw `0.067 / 0.065`，clamped_ratio `0`，prior/posterior std `0.981/0.951`
  和 `0.982/0.954`，没有塌缩。

## 3. 泄漏与 branch-off

- **state-only aligned prior**：把当前帧融合特征替换为全零或随机值时，
  `mu_p` 和 `aligned_prior_output()` evidence 的 `rel_l2` 与 `max_abs` 全为 **0**。
- **strict history residual**：current-feature swap `max_abs=0`；但此时 gate 仍为零，
  所以该次 invariance 是退化态复查，非零 gate 下还需在 smoke/训练后复查。
- **branch-off（step0）**：两个 batch 的 `both_on / both_off / history_off / aligned_off`
  `L_det_box` 完全相同（差值为 0）。这不是坏结果，而是两个新分支在初始化时都是零输出：
  `history_gate` 零初始化、`prior_readout` 最后一层零初始化。**正式训练后必须重测
  branch-off，不能拿 step0 的 0 判断分支无效。**

## 4. 显存

- `batch_size=2` 的完整审计峰值：`19.58 GiB`（24 GiB 卡可容纳）；`batch_size=1` 峰值
  `11.91 GiB`。
- 之前 bs2 审计 OOM 是审计脚本在逐项 backward 时保留了完整 loss dict/旧 graph；
  修正脚本释放引用后通过。正式训练仍需先做一步/短 smoke 确认含 Adam 状态的显存。

## 5. 结论与下一步

1. **AB `epoch_3` + 新 PathC 配置可以直接作为下一轮候选**：权重/配置 shape 对齐，
   `prior_logstd` 与 `prior_readout` 修复在真实全模型上都生效，state-only 无当前帧泄漏。
2. **必须在正式长跑前做短 smoke（建议 100–300 iter）**，重点看：
   - 一步优化后 `prior_readout` / `history_gate` 是否真的打开；
   - 训练后 branch-off 是否非零且不出现 ep18 那种不稳定符号；
   - `history_gate` 饱和率是否开始上升；
   - `prior_logstd` 重建梯度是否保持；
   - 含 optimizer state 的显存是否稳定。
3. **正式 3ep 前优先使用 AB `epoch_3`**；balance8 完成 ep3 后再作为更强 Stage A
   候选做同配置替换，不要在 balance8 未完整时混用。
