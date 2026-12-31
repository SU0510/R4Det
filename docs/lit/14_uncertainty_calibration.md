# 14 · 不确定性、概率校准与 3D 定位质量

> 核验日期：2026-11-26。本文区分 classification confidence calibration、predictive uncertainty、3D IoU quality 和 SGCB latent variance。

## 一句话结论

“模型输出一个方差”不等于“模型知道何时错”。SGCB 的 `logvar/gate` 目前是质量残差的条件特征；只有通过 OOD/弱观测分层、calibration 和 error correlation 验证后，才能解释为可靠不确定性。

## 1. 四个不能混淆的对象

| 对象 | 回答的问题 | 常用指标 | R4Det 对应 |
| --- | --- | --- | --- |
| Classification calibration | 置信度 0.8 的样本是否约 80% 正确 | ECE、NLL、reliability diagram | joint cls score、safe-band score |
| Localization quality | 预测框与 GT 的几何重合程度 | rotated 3D IoU、mATE | SGCB-Q soft target、IoU head |
| Aleatoric uncertainty | 观测/标注本身噪声 | heteroscedastic NLL、条件方差 | radar 弱回波、标注误差 |
| Epistemic uncertainty | 模型知识不足/分布外 | MC dropout variance、deep ensemble variance | 新场景/传感器故障/OOD |

Temperature scaling 只校准分类置信度，通常不改变同类别候选排序，也不会直接提升旋转框定位。

## 2. 方法卡

### Kendall & Gal：异方差不确定性（证据 B）

- *What Uncertainties Do We Need in Bayesian Deep Learning for Computer Vision?*，NeurIPS 2017，arXiv `1703.04977`。
- 同时建模 aleatoric 与 epistemic；输入相关噪声用 learned variance 表达。
- 能迁移：SGCB 的 `logvar` 可作为条件方差的候选，但需要与 gate 分离解释。
- 不能自动推出：SGCB logvar 是 Bayesian posterior variance，或已校准。

### MC Dropout（证据 B）

- *Dropout as a Bayesian Approximation*，ICML 2016，arXiv `1506.02142`。
- 训练期 dropout，推理期多次 stochastic forward，用预测均值/方差近似 epistemic uncertainty。
- 对 R4Det：多次 forward 会改变训练/推理成本和时序状态；BPTT0 下也不能假设 dropout 方差与 SGCB logvar 一致。
- 参考实现 `code/uncertainty.py::mc_dropout_predict` 只切换 Dropout，不切换 BatchNorm。

### Deep Ensembles（证据 B）

- *Simple and Scalable Predictive Uncertainty Estimation using Deep Ensembles*，NeurIPS 2017，arXiv `1612.01474`。
- 多个独立初始化模型，用预测分布差异估计不确定性。
- 能迁移：作为 uncertainty oracle/上界，判断单模型质量头是否遗漏了可观信号。
- 成本：N 倍训练和推理；不适合默认部署，只适合离线诊断。

### Evidential Deep Learning（证据 B）

- *Evidential Deep Learning to Quantify Classification Uncertainty*，NeurIPS 2018，arXiv `1806.01768`。
- 用 Dirichlet evidence 参数化类别意见，区分 belief 与 uncertainty。
- 能迁移：研究 joint score 的 epistemic uncertainty，尤其 OOD/传感器失效。
- 风险：evidence 不等于 IoU 质量；需要单独定位质量目标和校准集。

### Temperature Scaling（证据 B）

- *On Calibration of Modern Neural Networks*，ICML 2017，arXiv `1706.04599`。
- 单个正温度参数做 post-hoc calibration；官方实现 `gpleiss/temperature_scaling`，commit `ce1154ec7d5235eee046f28875c3dd8421f11d45`，MIT。
- 对 dense detector： monotonic transform 不改变各类内 ranking，因此通常不改变 NMS 顺序；全局阈值会变。
- R4Det 用法：仅在 held-out calibration split 拟合温度，报告 AP 与 ECE/NLL，不能在同一 val 上既拟合又报提升。

### Focal Calibration（证据 B）

- *Calibrating Deep Neural Networks using Focal Loss*，NeurIPS 2020，arXiv `2002.09437`。
- focal loss 训练出的模型本身更校准，再结合 temperature scaling。
- 官方实现 `torrvision/focal_calibration`，commit `475422a6754e20d25216158a874749c33e826e21`，MIT。
- R4Det 边界：QFL/Varifocal 与普通 focal 不同；不能直接引用其校准结论，需实测 joint score。

### 新近反证：MC Dropout 未必可靠（证据 C）

- *Unreliable Uncertainty Estimates with Monte Carlo Dropout*，arXiv `2512.14851`，Northern Lights Deep Learning 2026。
- 在其实验设置中，MCD 在 extrapolation/interpolation 区域未能像 GP/BNN 一样捕捉真实不确定性。
- 证据级 C：新近 workshop 论文，作为“不要默认 MCD 可靠”的提醒，不作为顶会定论。

## 3. SGCB `logvar/gate` 的正确解释

SGCB 输出 `delta`、`logvar`、`gate`。BASQ 将 clamp 后的 logvar 与 gate 作为 per-anchor 条件输入质量头，并 detach。

当前可以写：

- 质量头使用 SGCB 自身的不确定/置信统计量作为条件；
- 这些统计量与几何残差误差可能存在关联，需分箱验证。

当前不能写：

- logvar 是校准后的 aleatoric uncertainty；
- gate 是 epistemic uncertainty；
- 高质量头自动解决 OOD；
- variance 小就表示 3D IoU 高。

## 4. 必做诊断

1. **误差相关性**：按 `logvar`、gate、cls score、3D IoU 分箱，报告 FP/FN、mATE、AP。
2. **校准**：joint score 的 reliability diagram、ECE/NLL；同时报 AP，避免校准变差但 AP 不变。
3. **弱观测/OOD**：radar point count、距离、遮挡、天气、传感器失效分层。
4. **因果/机制**：shuffle logvar/gate 输入，观察质量头输出和 AP 是否退化；否则条件通道可能只是冗余特征。
5. **成本**：MC dropout/deep ensemble 只用于离线 oracle，不混入正式推理基准。

## 5. 对 BASQ 的结论

- 保留 SGCB uncertainty conditioning，但把它称为 “uncertainty-conditioned quality”，不要过称 Bayesian uncertainty。
- 先做 calibration/error-correlation 探针，再考虑 evidential head 或 ensemble。
- Temperature scaling 可作为最廉价 calibration baseline；它不应被写成 AP 主机制。
- 任何 uncertainty 模块都必须与 SGCB-Q/BASQ 同初始化、同物理卡集合、同训练协议对照。

## 6. 代码入口

- 官方/固定 commit：`CODE_INDEX.md`
- clean-room 参考：`code/uncertainty.py`
- 聚焦测试：`tests/test_lit_reference_code.py`
