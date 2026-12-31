# 执行规格：head 是否消费时序输出探针（head-temporal-consumption probe）

> 本文件是**派发给执行 agent 的自包含规格**。执行者冷启动照此即可，无需对话上下文。
> 完成后由主智能体验收（验收标准见 §7）。**这是只读诊断探针，不是正式训练，不需要发射审批。**

## 0. 一句话任务

在一个**已训好的 trunk checkpoint** 上，对比"正常时序融合"与"绕过时序融合（头只吃当前帧特征）"两种 val 前向的 AP，
判定**检测头到底依不依赖 RSSM 时序融合的输出**。这个判定是"要不要给 RSSM 做原生稠密预训练"的**前置闸门**。

## 1. 背景与假设（为什么做）

- 项目所有臂都是：load `pretrained_tj4d.pth` → 扔掉官方训好的可变形 GRU → RSSM 从零 → 直接进检测（稀疏框监督）。
- 官方 GRU 吃过"稠密几何预训练"（无框、BEV 分割+2D mask+depth 稠密监督），RSSM 没吃过 → 起点不公平（§194 悬案根源）。
- 拟议补救：复现官方那套稠密预训练、把 GRU 换成 RSSM（"原生 RSSM 预训练"）。
- **但** §316.4 三轴平（监督形状/梯度深度/recipe 动了机制、AP 平）+ §319（时序内容真、AP 平）提示：**head 可能根本不消费时序输出**。
  若 head 不消费，给 RSSM 再好的预训练也白搭。
- **本探针就是定这个生死**：head 消费时序 → 原生预训练值得做（绿灯）；head 不消费 → 别投（红灯）。

判别假设：
- **H_consumes**：绕过时序后 val AP 显著下降 → head 依赖时序输出。
- **H_ignores**：绕过时序后 val AP 基本不变 → head 忽略时序输出，RSSM 近乎装饰。

## 2. 材料（已核实存在）

- **Checkpoint**：`/data/lurui/work_dirs/trunk_laca_sgcb_dkp_fwn3pkg_18e_seed0_20261209/epoch_13.pth`
  （trunk n3pkg 的 Peak epoch，logged val Overall_3D_moderate = 46.73）。备选 `epoch_18.pth` 同目录。
- **配置**：`configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_fw_n3pkg.py`
  （执行者先确认该文件存在；它是 trunk 的训练配置）。
- **Python**：`/home/lurui/envs/miniforge3/envs/r4det/bin/python`（base python3 无 torch，务必用这个）。
- **主仓**：`/home/lurui/workspace/R4Det`。
- **主指标**：`pts_bbox/KITTI/Overall_3D_moderate`，**bs=1**（项目 R3.2 口径）。

## 3. 方法（反事实时序绕过）

RSSM 融合输出是残差结构：`output = output_proj(z_t) + feat`（见 `mmdet3d/models/fusion_layers/rssm_fusion.py`，
trunk 用的融合类 forward 末尾 `output = self.output_proj(z_t); output = output + feat_in`，sgcb 变体再 `+ canvas_writeback`）。
`feat`/`feat_in` = 当前帧 BEV 特征（时序融合**之前**）。所以"绕过时序"= 让检测头只吃 `feat`，丢掉全部时序贡献（RSSM 残差 + sgcb canvas + fw）。

两个条件，**同一 ckpt、同一树、同一 bs=1、同一 val 集**：
- **条件 A（正常）**：完整时序融合前向 → val AP。
- **条件 B（绕过）**：时序融合输出替换为当前帧 `feat`（即零化时序贡献）→ val AP。

**实现方式（优先 monkeypatch，不改训练源码）**：在探针脚本里包裹 `model.temporal_fusion.forward`：
调用原 forward 拿到返回元组 `(output, reconstruction, latent_loss, h_t, z_t, stats)`，
把 `output` 替换为传入的当前帧 `feat`（forward 的第一个入参），其余返回项原样保留以兼容形状/state 管理。
这样 state 滚动照常、只是头看到的输出变成当前帧。**探针专用，禁止把绕过逻辑 commit 进模型代码。**
（执行者也可选择在 `R4Det.extract_feat` 里 `bev_feats = fusion_out[0]` 处加探针 flag 用融合输入替换；二选一，smoke 验证等价即可。）

**第一问是"时序整体有没有用"**（绕过整个 temporal_fusion）。RSSM vs fw/sgcb 的细分归因是**后续**，不在本探针。

**辅助读数（必出）**：时序残差幅度比 `||output_proj(z_t)||_F / ||feat||_F`（在若干 val 帧上取均值）。
用于区分"head 忽略时序是因为时序贡献数值本来就小"还是"贡献大但 head 仍忽略"。

## 4. 冒烟门（先过再全量，AGENTS.md 规则 8）

全量 val 前必须先 smoke：
1. **CPU 或单 batch GPU**：跑 1–3 帧，确认 A/B 两条件前向都有限、无 NaN/Inf，B 的输出确实等于当前帧 feat（断言 `output_B == feat` 逐位）。
2. **绕过正确性**：确认 monkeypatch 只改 output、不破坏 state 滚动（连续 3 帧 h_t/z_t 正常更新）。
3. ** parity  sanity**：条件 A 在少量帧上的 AP 量级合理（不是 0 或崩到 ~7）。
smoke 不过不得全量。smoke 日志保留。

## 5. 全量运行协议

- **bs=1**，`--deterministic --seed 0` 等价（探针固定种子、关随机增广，val pipeline 本就不增广）。
- 完整 val 集（TJ4D_infos_val.pkl），A/B 各跑一遍。
- 输出：Overall_3D_moderate（A、B、Δ=B−A）、**逐类别**（Pedestrian/Cyclist/Car/Truck 各自 A/B/Δ）、时序残差幅度比。
- **GPU**：GPU4 物理坏卡禁用；GPU5/6/7 当前各有训练 unit 在跑（EMA@GPU6、depthfreeze@GPU5、A1+A4@GPU7）。
  探针是 bs=1 只读前向、显存小、耗时短：**先 nvidia-smi 查哪张卡有显存余量，并 grep 训练记录里的禁触/坏卡标注**；
  有余量再跑，**不得 OOM 扰动在训 unit**；无余量就等空卡。探针可随软件关闭而消失，不影响训练。
- **CPU 线程**：启动设 `OMP_NUM_THREADS=4`（或脚本内 `torch.set_num_threads(4)`），避免超额订阅（AGENTS.md 规则 12）。
- 时间汇报一律 **UTC+8**（日志原始 UTC，+8 后报）。

## 6. 判定门（预注册，执行者不得按结果改）

主读数 = **配对 Δ = B − A**（同口径内部配对，绝对值校准漂移不影响 Δ 的有效性）：

| Δ = B − A | 判定 | 含义 |
|---|---|---|
| ≤ −2.0 | **绿灯** | head 强消费时序 → 原生 RSSM 预训练值得做 |
| −2.0 < Δ ≤ −0.5 | **黄灯** | 部分消费 → 报幅度，条件性推进 |
| \|Δ\| < 0.5 | **红灯** | head 忽略时序 → 原生 RSSM 预训练别投 |

（±2.0 沿用项目显著性带，同配置重跑散布约 1.4。）
辅助：逐类 Δ 看时序对哪类有用；残差幅度比佐证。
**sanity（非判定）**：条件 A 的绝对 AP 应接近 logged 46.73（允许 ±0.3 的树/bs 漂移，参考 R4 桥接 +0.2 系统偏）；
若 A 崩到 ~7 或 0 → 探针无效，先修再读 B。

## 7. 验收标准（主智能体据此验收）

执行者交付后，主智能体核对：
1. **探针有效性**：smoke 日志显示 B 输出逐位等于当前帧 feat、state 滚动正常；条件 A 绝对 AP 在 46.73±0.3（或说明漂移来源）。
2. **配对完整性**：A/B 同 ckpt/同树/同 bs=1/同 val 集，Δ 可信。
3. **读数齐全**：Overall_3D_moderate 的 A/B/Δ + 逐类 A/B/Δ + 残差幅度比。
4. **判定明确**：按 §6 给出绿/黄/红，且与 Δ 一致。
5. **证据可追溯**：探针脚本路径、smoke 日志、A/B 完整 val 输出、所用 ckpt SHA/config、GPU UUID 与 nvidia-smi 快照。
6. **合规**：无正式训练发射、无模型源码 commit 改动、OMP≤4、未扰动在训 unit、git 在执行盘只读。

## 8. 交付物

- 探针脚本（放主仓 `tools/` 或 `docs/evidence/` 下，命名含 `head_temporal_consumption`）。
- smoke 日志 + 全量 A/B val 输出（保留，AGENTS.md：日志是补算口径唯一原始来源）。
- 一份结果小结（A/B/Δ、逐类、残差比、绿/黄/红判定、证据路径）。
- 完成后更新 `docs/training_runs_full.md`（**追加前先查文件尾部最大 § 号**，避免撞号）并在 `docs/todo.md` 标记。

## 9. 禁止 / 止损

- 禁止把绕过逻辑写进模型训练代码并 commit（探针 only）。
- 禁止发射正式训练、禁止占卡 OOM 扰动在训 unit。
- 禁止按结果反向修改 §6 判定门。
- 若 smoke 反复失败或条件 A 无法复现合理 AP → 停下报告根因，不强行全量。
- 执行盘 `/data/lurui/source/r4det_*` 内 git 一律只读；版本操作只在主仓。

## 10. 下游（本探针之后，不在本次执行范围）

- 绿灯 → 立项"原生 RSSM 稠密预训练"（复现 meta 里 SGDet3D 预训练 config、GRU 换 RSSM，从已有 pretrained_tj4d.pth 热启动），需另行发射审批。
- 红灯 → 关闭原生预训练线，资源转向数据侧（A1+A4 增广臂）。
- 黄灯 → 报幅度，由用户裁决。