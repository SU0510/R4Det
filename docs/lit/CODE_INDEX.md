# 代码参考库索引与溯源

> 核验日期：2026-11-26。机器可读版本为 `code_index.json`。临时 `/tmp/r4det_lit_refs/` 只保存本轮核验 checkout，不是持久依赖；持久、可运行的最小参考在 `code/`。

## 1. 使用规则

1. 先读本表确认 **官方仓库、commit、许可证、关键文件和核验深度**，再读对应论文卡。
2. `verified` 表示论文元数据与关键实现已读；`pinned` 表示仓库/commit/许可证已固定，但未运行完整训练；`incomplete_provenance` 表示不能对外声称官方版本或分发许可。
3. 外部论文的 AP 增益不是 R4Det 结果。代码可复现机制，不等于机制在本项目有效。
4. GPL 代码不逐行复制进主仓库；`code/` 中的 AS-Det 参考是 clean-room 数学实现。
5. 主仓库不包含 SGCB/BASQ 生产实现；其工作树路径与状态见下表，不能当作主仓库可直接 import 的包。

## 2. 外部官方实现

| ID | 官方仓库 | Commit / tag | 许可证 | 关键入口 | 状态 |
| --- | --- | --- | --- | --- | --- |
| `ap-loss` | [cccorn/ap-loss](https://github.com/cccorn/ap-loss) | `10092a1ff261d93aeca9fcf52bfa1ed206442596` | MIT | `lib/model/aploss.py` | verified |
| `gfocal-qfl` | [open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection) | `e9cae2d0787cd5c2fc6165a6061f92fa09e48fb1` (`v2.28.2`) | Apache-2.0 | `mmdet/models/losses/gfocal_loss.py` | verified |
| `seesaw-mmdet` | [open-mmlab/mmdetection](https://github.com/open-mmlab/mmdetection) | `e9cae2d0787cd5c2fc6165a6061f92fa09e48fb1` (`v2.28.2`) | Apache-2.0 | `mmdet/models/losses/seesaw_loss.py` | verified |
| `varifocalnet` | [hyz-xmaster/VarifocalNet](https://github.com/hyz-xmaster/VarifocalNet) | `f459696240b4442b75bcebbbe4f0910ee4e0f66b` | Apache-2.0 | `mmdet/models/losses/{varifocal_loss,gfocal_loss}.py` | verified |
| `tood` | [fcjian/TOOD](https://github.com/fcjian/TOOD) | `1bda27c6f290c5b828c566eb95ea50fed75a53cb` | Apache-2.0 | `mmdet/core/bbox/assigners/task_aligned_assigner.py` | verified |
| `lt3d` | [neeharperi/LT3D](https://github.com/neeharperi/LT3D) | `e33189aa09f282cf555b64dba1654eb0c14464a6` | Apache-2.0 | `mmdet3d/models/dense_heads/centerpoint_head.py` | verified |
| `as-det` | [ZehuanYuan/AS-Det](https://github.com/ZehuanYuan/AS-Det) | `4d6b5a8e9a193bcf43fb0e10c09bcc70e6b6f402` | GPL-3.0 | `asdet/sampling/active_sampling.py`, `asdet/loss/fkl_div.py` | verified |
| `class-balanced-loss` | [richardaecn/class-balanced-loss](https://github.com/richardaecn/class-balanced-loss) | `1d7857208a2abc03d84e35a9d5383af8225d4b4d` | MIT | `src/model_base.py` | verified |
| `disalign` | [Megvii-BaseDetection/DisAlign](https://github.com/Megvii-BaseDetection/DisAlign) | `a2fc3500a108cb83e3942293a5675c97ab3a2c6e` | Apache-2.0 | `instance_seg/lvis0.5/.../roi_heads/fast_rcnn.py` | pinned |
| `temperature-scaling` | [gpleiss/temperature_scaling](https://github.com/gpleiss/temperature_scaling) | `ce1154ec7d5235eee046f28875c3dd8421f11d45` | MIT | `temperature_scaling.py` | pinned |
| `focal-calibration` | [torrvision/focal_calibration](https://github.com/torrvision/focal_calibration) | `475422a6754e20d25216158a874749c33e826e21` | MIT | `temperature_scaling.py`, `Losses/focal_loss_adaptive_gamma.py` | pinned |

### 已核验的关键机制

- **AP-Loss**：`threshold_logit = min(fg_logits) - delta`；正例 custom backward 为 `-(1 - prec)`。`code/ranking_quality.py` 只提供 pairwise surrogate，不冒充官方 backward。
- **QFL**：负例零目标并用 `sigmoid(pred)^beta` 调制；正例用 IoU 软目标和 `|score - sigmoid(pred)|^beta`。
- **Varifocal Loss**：正例权重为 IoU target；负例权重为 `alpha * |sigmoid(pred) - target|^gamma`。
- **TOOD**：alignment metric 为 `class_score^alpha * IoU^beta`。
- **LT3D**：组内 fine-class heatmap 相乘得到 coarse heatmap，用层次结构共享特征。
- **AS-Det**：采样权重为 `hard - soft.detach() + soft`；FKL 权重 detach。
- **Seesaw**：MMDetection 用累计样本比构造 mitigation，用 detached softmax score 比构造 compensation。

## 3. 本地代码库

| ID | 路径 | 结论 | 使用边界 |
| --- | --- | --- | --- |
| `vendored-detr2` | `detr2/` | Detectron2 `0.6` + DDETRS 定制；原始 commit、根 LICENSE、`DDETRS/data/` 均缺失 | 仅本地构建/参考；溯源与许可补齐前不得对外分发。见 `detr2/README.md`、`detr2/NOTICE.md` |
| `sgcb-quality-basq` | `/data/lurui/source/r4det_sgcbq_20261125/` | SGCB-Q/BASQ 生产工作树，不在主仓库 import 路径 | safe-band +2.16 是 post-NMS oracle 上界，不是可部署 AP；外部收益不能回填主仓库结论 |
| `lit-reference` | `docs/lit/code/` | 纯 PyTorch clean-room 最小参考，15 个 CPU 测试 | 用于形状/梯度/公式理解，不替代生产算子或数值一致性验收 |

### 本地 Detectron2 的两个代码入口

- `detr2/detectron2/modeling/matcher.py:106-127`：low-quality match propagation。
- `detr2/projects/DDETRS/ddetrs/models/deformable_detr/deformable_detr.py:261-262`：`USE_IOU_BRANCH` 线性 IoU 头。

## 4. 核验深度与未解决项

- 已运行：`docs/lit/code` 的 15 个聚焦测试，CPU、无网络、无 GPU；命令见 `code/README.md`。
- 未运行：外部仓库完整训练/评测；DisAlign、Temperature Scaling、Focal Calibration 仅完成仓库/commit/许可证固定与入口确认。
- 未解决：`detr2` 的精确上游 commit、DDETRS 原始来源、缺失 `data/` 包、根许可证；不得用推测值补齐。
- 身份纠错：AS-Det 是 AAAI 2025《AS-Det: Active Sampling for Adaptive 3D Object Detection in Point Clouds》，不是 arXiv `2301.09249` 的主动学习论文。
