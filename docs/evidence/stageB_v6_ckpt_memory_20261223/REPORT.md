# StageB v6 prior_occ 显存修复（2026-12-23，GPU7）

## 问题

StageB v6 需要恢复 `prior_occ.use_logstd=True` 与 `use_prior_sample=True`，但原实现会把
当前帧 prior 采样图和 768 通道 prior occupancy 头的激活图同时留在反向图中，bs2 首次
backward 在 24 GB GPU7 OOM：

- `Tried to allocate 210.00 MiB`
- allocated `21.92 GiB` / reserved `22.97 GiB` / free `77.69 MiB`

此前为绕过 OOM 临时关闭 `use_prior_sample` 改变了 prior 重建语义，该 run 已停止并归档。

## 修复

`mmdet3d/models/fusion_layers/rssm_fusion.py` 新增
`_PriorOccLogitsCheckpoint`（`prior_occ.checkpoint=True`）：

- forward 在 `no_grad` 下运行 prior occupancy 头，只保留输出 logits 与输入引用；
- backward 前恢复 forward 时刻 RNG，使 `use_prior_sample=True` 时重采样得到同一采样张量；
- 反向重算期间把 BN buffers 换成 clones，结束后还原原对象，保证 BN running stats 只更新一次；
- 反向重算后把参数梯度写入 `.grad`，并把 h/mu/logstd 的梯度返回外层 autograd。

`prior_occ.checkpoint` 默认 `False`，只在显式配置时启用；v6 配置同时保持
`use_logstd=True`、`use_prior_sample=True`、`separate_continuous_head=False`、
`prior_std_weight=0.0`。

## 验证

### 1. 小分支等价性（同一权重、同一输入、同一 RNG 种子）

GPU7 上用 `MotionAlignedRSSMFusion` 的 prior occupancy 分支（含 ConvModule+BN）对比
`checkpoint=False` 与 `True`：

- logits `max_abs_diff = 0.0`，loss diff = 0.0
- h / mu / logstd 输入梯度 `max_abs_diff = 0.0`
- head 参数与 BN buffer state diff = 0.0
- forward+backward 后 CPU RNG / CUDA RNG state 均完全相等

### 2. 全模型 bs2 smoke（`tools/smoke_stageB_igdr_20261221.py`）

- 配置：v6 config，`use_prior_sample=True`、`prior_occ.checkpoint=True`
- 初始化：StageA v5d-AB `epoch_3.pth`
- GPU7、bs2、2 batches、`--opt-step`（lr=0，含 AdamW state）
- 结果：`all_iterations_ok=true`，全部 loss finite
- 峰值：
  - iter0：forward `18.67 GiB`，backward `20.42 GiB`
  - iter1：forward `19.36 GiB`，backward `21.08 GiB`
- 梯度：`prior_mu 0.00268/0.00179`、`prior_logstd 0.00295/0.00139`、
  `history_gate 1.58/2.45` 均非零
- 原始输出：`docs/evidence/stageB_v6_ckpt_memory_20261223/smoke_bs2_result.json`

## 结论

在保持 `use_prior_sample=True` 语义的前提下，bs2 峰值降到约 `21.08 GiB`，低于原始
OOM 时 allocated `21.92 GiB / reserved 22.97 GiB` 的贴边状态，且小分支逐位等价。
尚未重新启动正式 3ep；下一步需按新语义重新做 StageB 梯度分配/衰减校准后再发射。
