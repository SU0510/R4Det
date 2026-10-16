# 现役 RSSM 的四点疑问：代码 / 日志 / 探针证据审计（2026-10-16，CPU 只读，无新训练）

> **审计对象**：现役主线 temporal fusion = `MotionAlignedRSSMFusion`。config 链
> `configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr.py`
> → `me_rssm/configs/TJ4D-R4Det_clean_..._snapshot.py`
> → `configs/r4det/TJ4D-R4Det_motion_align_rssm_det3d_N4_2x4_24e_pretrained_v2_head.py:205-228`；
> 现役 arm A（GP-MSF + BPTT1，GPU 5/6/7）只改前段 `RCFusion`，`temporal_fusion` 继承同一条链
> （run 内 config 快照 `...gpmsf_formal24e_dense_bptt1.py:235-244` 复核过）。
>
> **本次新增**：`tools/probe_rssm_claims.py`（CPU-only、只读）+
> `docs/rssm_claims_audit_20261016.json`（主线 B0 seed0 ep14 取证）+
> `docs/rssm_claims_audit_armA_ep2_20261016.json`（现役 arm A ep2 交叉验证）。
>
> **没有**：GPU、新训练、AP 重算、对现役 run 的任何写入。引用的全 val AP 全部来自
> **§104.37 的冻结权重反事实电池**（`fgfull_N4_no2d_igdr_2x4_24e_seed1/epoch_16.pth`，
> canonical 重打分口径，2040 样本/臂），只取**同 run 内配对 Δ**，不与训练日志绝对 AP 混用。
> 引用的训练消融来自 §21–§25、§50、§1.2（`docs/rssm_target_reform_prereg_20261010.md`）。
>
> **统一口径**：本审计无新 val → 区间均值（ep12-16）/ 全轮峰值 / best saved 均为 **N/A**；
> 文内引用的历史 AP 是别人已经记过账的读数，标注了来源与窗口。

---

## 0. 结论一览

| 命题（用户 2026-10-16 提出） | 判定 | 一句话证据 |
|---|---|---|
| C1 「现在的 RSSM 是确定性、没有随机性」 | **半成立**：部署路径确定；训练路径真随机且噪声量级不小 | 训练 `z=μ_q+εσ_q`（`R4Det.py:1017` + `rssm_fusion.py:705`）；ep12-16 实测 `σ_q≈0.119`，约为 z 逐元素 RMS 的 **27%–34%**；部署前向逐位可复现（本审计探针） |
| C2 「无法预测未来潜在特征」 | **成立（对现役主线）** | 主线类内**没有任何未来预测目标**；prior 唯一约束 KL 在 ep2 起 ≥95.8% 元素被 free-bits 钳死（ep12-16 均值 **0.9981**）；全 val `prior_only` **42.2445→33.0085（−9.236）**；唯一一次显式未来任务（低维 future-consistent）是 −6.5 AP 负结果 |
| C3 「使用的是 posterior」 | **成立（硬编码）** | 两处调用点都 `use_posterior=True`（`R4Det.py:1022/1046`）；部署 `z=μ_q`；残差 `output_proj(z_t)` 是 head 输入主项（‖residual‖/‖raw‖=**7.909**），换掉 z 掉 **−13.71** AP |
| C4 「对 prior 没有强监督」 | **成立（稳态几乎零梯度）** | prior 只出现在 KL（`rssm_fusion.py:693/710`），不进入部署路径；`clamp 0.5438→0.9584(ep2)→0.9981(ep12-16)`，raw KL 19.3→**0.60 < free_nats 1.0**；checkpoint 参数取证显示 prior 头只在 ep1-2 动过、之后基本冻结 |
| C5 「重建 decoder 没做出贡献」 | **半成立**：数值上确可忽略；「无贡献」缺直接消融 | recon 0.00362（ep12-16 均值）、0.00263（ep24），占总 loss **0.18%**；但目标本身 56.5% 是样本特异、§50.6 事后归因反而认为它是 z 的观测锚；**没有做过主线 recon-off 的全 val AP 消融** |

---

## 1. C1「确定性、没有随机性」：分层回答

### 1.1 代码事实：训练采样、部署取均值

- `mmdet3d/models/detectors/R4Det.py:1016-1017`：
  `if rssm_deterministic is None: rssm_deterministic = not self.training`
  → 训练时 `deterministic=False`，验证/推理时 `True`。
- 两处 fusion 调用（同文件 `1021-1023` 历史帧、`1045-1047` 当前帧）都传该 flag，且都写死
  `use_posterior=True`。
- `mmdet3d/models/fusion_layers/rssm_fusion.py:705`：
  `z_t = mu_q if deterministic else self.sample(mu_q, logstd_q)`
  → 训练每帧都从后验重参数采样，采样 z 直接进 `output = output_proj(z_t) + feat`（`:716`）。

### 1.2 本审计新增量化：随机性有多大（真实统计）

- 训练日志（`/data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed0/*.log.json`，
  逐 epoch train 均值）：`stat_posterior_std` 在 ep12–24 稳定在 **0.115–0.122**（ep12-16 均值
  **0.1191**，floor `min_std=0.1`），`stat_prior_std≈0.309–0.331`。
  → 可学习后验 std 基本被压到 `min_std` 地板附近（与 §24.5 LearnableStd 的形态一致）。
- 同一 run/checkpoint 的 `zutil_region_ep14_w3_12.json`：z 的 L2 范数 ≈1226–1239
  （`1×256×216×248`）→ 每元素 RMS ≈ **0.33–0.35**；§104.37.5 的 32 序列分解给出
  `z_t RMS = 0.4370`。两个独立口径 ⇒ **σ_noise / rms(z) ≈ 27%–34%**（本审计探针输出 0.3429，n=12）。
- CPU 模块级演示（合成输入，仅证明代码路径）：
  eval + `deterministic=True` 两次前向**逐位相同**；`deterministic=False` 8 次采样
  z 的相对扰动 46.7%（合成输入，不代表真实数据量级，量级以 1.2 前两条为准）。

### 1.3 已有消融证据（随机件到底有没有用）

| 消融（ep12-16 均值，seed0） | 值 | 对照 | 结论 |
|---|---:|---|---|
| 完整 RSSM（含 prior/KL/采样） | **38.3902** | — | 主线 |
| Deterministic（删 prior/logstd/采样/KL，z=μ_q） | 37.0806 | −1.3094（§21.3） | 单 seed 下整包删除掉点 |
| FixedNoise（z=μ_q+0.1·ε） | 36.3474 | −0.7332（§23.3） | 固定噪声不解释收益 |
| LearnableStd（只保留可学习 σ） | 37.0408 | ≈Deterministic（§24.5），σ 塌到 0.10 | 可学习 σ 无独立收益 |
| KL0（保留采样，关 KL 梯度） | 三 seed 均值 −1.05（ep12-16），seed2 −4.03（§25.2） | 不稳定 | 「删 KL」不稳健 |

**判定**：如果「确定性」指的是**部署路径**——成立（`z=μ_q`，无采样，前向可逐位复现）。
如果指「整个模型没有随机性」——**不成立**：训练路径每步都在 z 上注入 σ≈0.1–0.12 的噪声，
量级约为 z 逐元素 RMS 的 1/4–1/3，属于**结构化的特征噪声增强**；但它承担的显然不是「预测」，
而是「后验上的噪声正则」（见 §6）。同时注意：把这套随机件整包删掉在现有证据下**不是稳赚**
（§21/§25），必须做匹配对照。

---

## 2. C2「无法预测未来潜在特征」：成立

### 2.1 主线没有任何未来预测机制（代码）

- `MotionAlignedRSSMFusion.forward`（`rssm_fusion.py:645-727`）中 prior 只进 KL：
  `mu_p = prior_mu(h_t)`（`:693`）、`kl = kl_loss(mu_q,...,mu_p,...)`（`:710`）；
  没有 `z_{t+1}` 预测头、没有 roll-out 损失、没有未来帧目标。
- 训练侧唯一与 RSSM 相关的监督是：当前（与折叠窗口内最后 1 帧历史）重建 MSE
  （`R4Det.py:1054-1055`）与 KL（`R4Det.py:1659-1670` 注册 `loss_rssm_kl`/`loss_rssm_recon`）。
- 对比：仓库里**确实存在**带未来一致性的类（`LowDimFutureConsistentLatentFusion`，
  `rssm_fusion.py:1007-1860`，含 `stat_future_mse`），但它不是主线，且已止损（§50.6）。

### 2.2 prior 的监督在 ep2 就基本消失（日志）

本审计从主线 B0 日志重算（train 均值）：

| epoch | raw KL | clamped 比例 | μ_q−μ_p ² | post std | prior std |
|---:|---:|---:|---:|---:|---:|
| 1 | 19.344 | 0.5438 | 1.52696 | 0.1365 | 0.2012 |
| 2 | 0.995 | 0.9584 | 0.34213 | 0.1456 | 0.3745 |
| 4 | 0.662 | 0.9889 | 0.08934 | 0.1291 | 0.3498 |
| 8 | 0.634 | 0.9960 | 0.02683 | 0.1238 | 0.3404 |
| 12–16（均值） | 0.613 | 0.9981 | 0.01272 | 0.1191 | 0.3237 |
| 24 | 0.597 | 0.9985 | 0.00721 | 0.1155 | 0.3085 |

`free_nats=1.0` 的 per-element clamp（`rssm_fusion.py:355`）意味着 `raw KL < 1.0` 的元素
**梯度恒为 0**；ep12-16 有 **99.81%** 的元素处于该状态。ep1–2 是唯一实质训练 prior 的窗口
（这也解释了 checkpoint 里 prior 头参数只在早期偏离初始化值，见 §4.2）。

### 2.3 预测级证据（全 val，冻结权重反事实）

§104.37.3（seed1 ep16，2040 样本，canonical 口径）：

| 臂 | 3D_mod | Δ vs reference | Ped | 说明 |
|---|---:|---:|---:|---|
| reference | **42.2445** | — | 28.3193 | 正常部署（z=μ_q） |
| **prior_only**（当前帧 z 换成 μ_p） | **33.0085** | **−9.2360** | **8.6961（−19.62）** | 历史仍正常，只换当前帧 z |
| shuffle_z（换别的样本的 μ_q） | 28.5298 | −13.7147 | 18.5189 | z 必须样本特异 |
| zero_z（μ_q 置零） | 2.7108 | −39.5337 | 3.8243 | 残差清零 = 检测器崩 |

**判定**：成立。现役主线既没有「预测未来」的训练目标，其 prior 也**不能替代** posterior 承担
当前帧的观测信息（−9.24 AP，行人 −19.6）。且唯一一次真正训练过的显式未来任务
（低维 bottleneck + future-consistent，`lowdim_z_future_consistent_3x2x2_24e_seed0`）在
ep8-12 窗口 33.3887 vs 基线 39.8979±0.9554（**−6.51**），ep12 止损（§50.6）。
即：**当前模型没有预测能力；而"把预测加上去"在这套数据/架构上已有一次失败记录。**

---

## 3. C3「使用的是 posterior」：成立（硬编码）

- 调用点写死 `use_posterior=True`（`R4Det.py:1022` 历史帧、`:1046` 当前帧）；
  eval 下 `deterministic=True` → `z_t = mu_q`（`rssm_fusion.py:705`）。
- 部署特征 `output = output_proj(z_t) + feat`（`:716`）。§104.37.4 实测
  **‖residual‖/‖raw‖ = 7.909**（2027 个有效样本，p10–p90 = 7.41–8.71）——
  head 输入不是「raw + 小修正」，而是「raw + 7.9× 残差」，而残差的唯一来源就是 `z_t`。
- 干预证据（同 §104.37）：`shuffle_z −13.71`、`zero_z −39.53`、`prior_only −9.24`。
- 结构上 z 也**不是常数**：`shuffle_z` 在 FG 上造成的特征变化 18.9% vs 高能背景 4.4%
  （`zutil_region_ep14_w3_12.json`，12/12 样本同向）→ z 携带样本特异的对象级信息。

**判定**：成立，且 posterior 是当前检测性能的命门通路（不是可有可无的辅助）。
注意：「用 posterior」与「posterior 塌向 prior」（§2.2 的 μ 差收缩）并不矛盾——
塌缩发生在**分布距离**意义上（KL 被 free-bits 吸收），z 仍保有可观的样本特异内容。

---

## 4. C4「对 prior 没有强监督」：成立（稳态零梯度）

### 4.1 机制

- prior 只出现在 KL 一项里，且 KL 在 ep2 起 ≥95.8%（ep12-16 均值 99.81%）的元素被
  free-bits 截断为常数 → 这些元素对 prior 参数**没有梯度**；未截断的残余比例在稳态只有
  ~0.19%。
- KL 调度不改这个结论：`KLScaleSchedulerHook` 只是把 `kl_scale` 从 0 线性升到 1
  （ep0–10，`custom_hooks`，同文件 `451-461`），乘的是一个**常数**——常数不影响梯度方向；
  升到 1.0 后 `loss_rssm_kl≈1.00`。

### 4.2 checkpoint 参数取证（本审计新增，ep14）

| 参数 | 初始化常数 | 训练后（abs 均值） | 漂移 |
|---|---|---:|---:|
| `prior_mu.bias` | 0.0（xavier 置 0） | 0.01352 | 0.01352 |
| `prior_logstd.bias` | log(min_std)=−2.30259 | −2.17499 | **0.12759** |
| `posterior_mu.bias` | 0.0 | 0.00636 | 0.00636 |
| `posterior_logstd.bias` | −2.30259 | −2.41545 | 0.11287 |

读法：prior 头**不是从未训练**——ep1–2（clamp 只有 0.54/0.96）动过一次，之后基本冻结；
它没有被「强监督」是**稳态事实**（99.8% 元素零梯度），而不是初始化巧合。
（现役 arm A ep2 交叉验证：clamp 0.5246→0.9580→0.9819；prior_logstd 漂移 0.029 vs
posterior 0.064，形态一致。）

### 4.3 但「无监督」≠「可直接删」

§25 的三 seed KL0 配对（同 seed 对完整 RSSM）：ep12-16 均值 Δ = **−1.05**（seed0 +0.67 /
seed1 +0.21 / seed2 **−4.03**），last-5 Δ = +0.48；结论是「不能说明 KL/prior 梯度是可删除的
冗余，关闭 KL 会引入跨 seed 不稳定」。因此如果新方案要删 prior/KL，必须用**匹配容量的多 seed
对照**证伪「随机件不可替代」，不能沿用单 seed 的收益故事。

---

## 5. C5「重建 decoder 没做出贡献」：数值可忽略为真；「无贡献」未证

### 5.1 数值

- recon：ep12-16 均值 **0.00362**、ep24 **0.00263**；总 loss 同期 ≈1.47–1.66，其中
  KL 常数项 ≈1.00 → recon 占总 loss **≈0.18%**（§1.2 前登记文档给出一致读数 0.18%）。
- decoder 确实在被训练（BN `num_batches_tracked=106485`，权重范数非零），
  所以「decoder 没跑」不成立；问题是它的**梯度压力/任务影响**。

### 5.2 为什么不能直接下「没贡献」的结论

- 重建目标不是共享模板：实测 **56.5%** 是样本特异能量（§1.2 + §3 修正确认），目标本身有信息。
- §50.6.7 的事后归因反而说：低维 + 排他未来任务的失败，恰恰因为**同时**缺了
  「recon 锚定项」并把 prior 从 `h_t` 上摘走——即小量级的 recon 被认为是 z 的观测锚。
  该归因未被单变量消融检验，属于解释而非实测。
- 真实的因果缺口：**主线从未做过 recon-off / recon 权重 0 的全 val AP 消融**。
  在补上这个实验之前，「decoder 没有贡献」只能算**数值直觉**，不能写进论文结论。

**判定**：半成立。可复核的事实是「recon 项在损失中占比可忽略、且 KL 常数主导数值」；
「删掉它 AP 不变」需要直接实验（见 §8）。

---

## 6. 对「GRU 增强版时序模型 vs 带预测能力的模型」的证据化回答

把五条判断合起来，现有证据支持的结论是分层的：

1. **不要再把现役 RSSM 叙述成"预测模型 / world model"**：C2/C3/C4 全部指向同一方向——
   prior 无有效监督、部署不用 prior、prior 也不能替代 posterior（−9.24 AP）；唯一显式未来
   目标实验是 −6.5 AP 负结果（§50.6）。论文里若保留"预测"措辞，必须补真实的目标与证据。
2. **但"随机件"与"预测件"要分开处置**：训练噪声量级 27%–34%（§1.2）、移除整包掉点
   （§21）且 KL0 跨 seed 不稳（§25）——目前没有任何证据表明可以无代价地删掉随机状态。
   如果新模型保留「后验 z + 噪声注入」而删掉 prior/KL/解码器，它在机制上仍然不是"预测模型"，
   但这正是**需要新训练对照**去验证的假设，而不是既成事实。
3. **当前真正的紧瓶颈可能不在"要不要预测"，而在读出与残差契约**：§104.37/§104.38 给出
   head 输入 = `raw + 7.9×residual`、残差 85.6% 是样本无关公共图、α=0.5 即 −7.87 AP、
   历史价值集中在最近 1–2 帧（k=0→1 值 15.68 AP，k=1→2 值 2.17，k=2→3 值 −0.02）。
   这支持把研究投入放到「观测条件 latent + 新读出/尺度设计 + 1–2 帧高效利用」，
   而不是继续加预测头或拉长窗口。
4. **建议的候选定义（供下一步立项讨论，不代表已批准）**：
   `GRU-Enhanced Temporal Fusion` = 递归 h + 观测条件 latent（posterior-only）+
   显式噪声正则；去掉 prior/KL/重建（或把重建换成**有明确任务目标**的监督）；
   单变量对照三件套：{现役完整 RSSM} × {同容量 posterior+noise} × {同容量 deterministic}，
   全部多 seed、同窗口（ep12-16）。

---

## 7. 复现

```bash
# 主线 B0 seed0：日志 + ep14 冻结权重 + zutil 探针联合取证（CPU，无 GPU）
cd /home/lurui/workspace/R4Det
CUDA_VISIBLE_DEVICES= /home/lurui/envs/miniforge3/envs/r4det/bin/python \
  tools/probe_rssm_claims.py \
  --run-dir /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed0 \
  --checkpoint /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed0/epoch_14.pth \
  --config configs/r4det/TJ4D-R4Det_motion_align_rssm_det3d_N4_2x4_24e_pretrained_v2_head.py \
  --zutil-json /data/lurui/work_dirs/fgfull_N4_no2d_igdr_2x4_24e_seed0/zutil_region_ep14_w3_12.json \
  --out docs/rssm_claims_audit_20261016.json

# 现役 arm A ep2 交叉验证（只读，不触碰 run）
CUDA_VISIBLE_DEVICES= ... tools/probe_rssm_claims.py \
  --run-dir /data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0 \
  --checkpoint /data/lurui/work_dirs/gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_2.pth \
  --out /tmp/rssm_claims_audit_armA_ep2.json
```

产物 JSON 内含：log SHA256、checkpoint SHA256、git HEAD、逐 epoch 统计、ep12-16 窗口均值、
全轮峰值、prior/posterior 参数取证、合成输入采样演示（含 OOD caveat）、噪声/信号比。
**注意**：`--config` 在 CPU 上解析失败时会退回主线默认 fusion 参数（本仓库 `mmdet3d.models`
包级导入会触发 CUDA 断言）；本审计两次运行的 `fusion keys loaded=46 missing=0 unexpected=0`
证明权重与结构完全对齐。

---

## 8. 仍未完成的决定性实验（按优先级）

1. **主线 recon-off / recon 权重单变量全 val AP**（唯一直接回答 C5 的实验；需要 GPU 窗口。
   最小版本：从现有 checkpoint 短续训或训练期关该 loss，保持其余变量不变）。
2. **匹配容量对照训练**：{完整 RSSM} vs {posterior+noise，无 prior/KL/decoder}
   vs {完全 deterministic}，同 seed 多组、同窗口 ep12-16——回答「随机件可否被替换」，
   这是 C1 唯一还没被多 seed 钉死的部分。
3. **若坚持"预测"叙事**：必须训练 prior 的真正预测目标（prior roll-out / 未来 latent 预测）
   并给出 prior_only AP / 未来帧误差的证据；现有 KL 监督已被证明在稳态不工作（§4）。

以上 3 项都不在本次审计范围内；本审计没有新训练、没有触碰 GPU 5/6/7 现役 arm A。

---

## 9. 证据出处索引

- 代码：`mmdet3d/models/detectors/R4Det.py:1016-1055,1659-1670`；
  `mmdet3d/models/fusion_layers/rssm_fusion.py:313-369,645-727`；
  `mmdet3d/core/hook/kl_scale_scheduler.py`；
  `configs/r4det/TJ4D-R4Det_motion_align_rssm_det3d_N4_2x4_24e_pretrained_v2_head.py:205-228,451-461`。
- 训练消融：`docs/training_runs_full.md` §21（Deterministic）、§22–25（KL0 三 seed）、
  §23（FixedNoise）、§24（LearnableStd）、§50.6（低维 future-consistent 负结果）、
  §104.37（10 臂全 val 反事实电池）、§104.38（残差尺度/公共模式）。
- 诊断：`work_dirs/rssm_diagnosis.md`（07-31 KL 死/velocity/recon）、
  `docs/rssm_target_reform_prereg_20261010.md` §1.2（recon/KL/μ差 逐 epoch 表）、
  `docs/rssm_z_ap_gap_diagnosis_20261013.md`、`docs/rssm_next_step_audit_20261010.md`。
- 本审计新增：`tools/probe_rssm_claims.py`、
  `docs/rssm_claims_audit_20261016.json`、
  `docs/rssm_claims_audit_armA_ep2_20261016.json`。
