# C11 探针:ECE 分数校准(ranking 桶 +8.93 的校准假说)(2026-12-05)

**判定:NO-GO(纯校准臂)。** ECE 显著(top-100 部署口径 24.8% / 27.6%,
两臂均 >>5% 门),但失准是**单调欠置信**(所有 bin acc>conf),单调再校准
(温度缩放/isotonic)不改变类内排序 → 不能兑现任何 AP 增益;ranking 桶的
真实机制被本探针重新定位为 **score→IoU 排序信息不足**(quality/re-ranking
线,非校准线),量化证据见 §3。

## 0. Dump 语义问题(重要,已实测)

任务原口径假设 `anchor_cls` 是候选分类打分。实测两个 2026-12-05 scd dump
(`scd_probe_dump_20261205`、`scd_probe_dump_hcur_fwv1_20261205`)的
`anchor_cls` 是 **anchor 的整数类别索引**(`mode_ids // 2`,mmdet3d 4 类 ×
2 旋转布局),不是分数;两个 dump 均不含任何分类 logits/sigmoid。ECE 需要
(score, correctness) 对,故本探针改为 **CPU 侧重算分数**:

- 代码基座:快照 `/data/lurui/source/r4det_laca_sgcb_20261105`(与 scd dump
  同代码;workspace 主仓的 MotionAlignedRSSMFusion kwargs 已分叉,不可用)。
  快照只读(PYTHONDONTWRITEBYTECODE=1,零写入)。
- 快照的 DFA3D 3D 可变形注意力无 CPU 路径 → 按其 CUDA kernel
  (ms_depth_score_sample + wms_deform_attn 的 .cuh)逐行复原了纯 torch
  参考实现(`tools/c11_cpu_dfa3d_ref_20261205.py`,含 corner→depth_score
  的 [lt,rt,rb,lb] 索引映射;对拍过暴力标量参考,Δ≤4e-8);install() 在
  build 后把运行期 cuda guard 改写为 CPU 分支。
- **保真核对**(vs scd dump GPU 前向,帧 0/1):anchors+GT 匹配的
  `iou_anc` 与 dump `iou` **全等(max|Δ|=0.0)**;pre-refine decoded 框
  漂移 p99 ≤0.06、max 0.13 m(yaw ≤0.10 rad),归因 CPU/GPU 数值漂移 +
  DFA3D 参考实现求和顺序。分数与框来自同一前向(内部自洽),该量级对
  ECE(判定门 5%)与 IoU 匹配标签是二阶效应。
- 分数布局按推理语义(`anchor3d_head.get_bboxes_single`):
  `cls_score.permute(1,2,0).reshape(-1, n_cls)`,行序 = (cell, a_local),
  a_local = class*2+rot,与 `_anchor_context` 的 n_loc 序一致;已验证
  高分(>0.5)行 argmax 类 == anchor_cls 一致率 1.000(全量 top-100 内
  分歧率 0.000)。
- 分数含 existence 残差(head.forward_single 返回值),与测试评分一致;
  dump 的是 nms_pre/NMS 之前的全候选 sigmoid(部署候选空间上游)。

## 1. 口径与运行

- 两臂:DKP-det ep18(`dkpdet_seed0_gpu7_18e_20261202/epoch_18.pth`)、
  fwv1 ep14(`future_write_v1_18e_20261129/epoch_14.pth`),各自 config,
  同快照代码,同协议(stride 13 均匀采样 157/2040 帧,seq_len=3 测试语义,
  确定性后验,恒等增广;OMP=8,纯 CPU,每臂 ~8700 s)。
- 校准单元:(anchor, class) 对,p = sigmoid(logit);y = 同类旋转 BEV
  IoU ≥ τ(τ∈{0.1,0.3});15 等宽 bin;主口径 = 每帧 top-100 by max-class
  score(保存行含真 top-300,故 top-100 精确)且 argmax 类==anchor_cls
  (全量分歧率 0),y 用 refined(decoded)框同类 IoU。全候选(428k 锚)
  口径另列(被 0-bin 背景主导,~0.001,只说明背景区校准完美)。
- 证据:`analysis_dkpdet_ep18.json`、`analysis_fwv1_ep14.json`(reliability
  diagram 逐 bin conf/acc/count 均在 json 内)。

## 2. 结果(157 帧/臂;top-100 部署口径)

| 读数 | DKP-det ep18 | fwv1 ep14 |
|---|---|---|
| ECE 15-bin | **0.2475** | **0.2764** |
| MCE | 0.490 | 0.542 |
| mean conf | 0.535 | 0.522 |
| 实际正率(pos_rate) | 0.782 | 0.798 |
| 符号校准误差(conf−acc) | **−0.2475(欠置信)** | **−0.2764(欠置信)** |
| ECE Ped / Cyc / Car / Truck | 0.157 / 0.355 / 0.306 / 0.114 | 0.172 / 0.418 / 0.310 / 0.155 |
| 全候选(428k)ECE | 0.0005–0.0015 | 0.0004–0.0016 |
| top-100 类分歧率 | 0.000 | 0.000 |

reliability 形态(两臂一致):**每一个 bin 都 acc>conf**;gap 在中段
(conf≈0.2–0.5)最大(+0.30~+0.54),顶端收窄(conf≥0.93 时 +0.05)。
长尾类欠置信更重:Cyc 最重(0.36/0.42),Car 次之(0.31),Truck 最轻
(0.11/0.16)。跨臂差(fwv1 比 DKP 再欠 2.9 pp)远小于臂内失准本身
→ 欠置信是该配置家族的系统性性质,不是单臂缺陷。

## 3. 排序分歧(ranking oracle 粗估)

| 读数 | DKP-det ep18 | fwv1 ep14 |
|---|---|---|
| mean IoU@100,按 score 排序 | 0.492 | 0.497 |
| mean IoU@100,按 IoU 排序(oracle) | 0.678 | 0.675 |
| **oracle gap(IoU−score)** | **+0.186** | **+0.178** |
| gap 中位(帧级) | +0.148 | +0.148 |
| score 排序更优的帧数 | **0 / 157** | **0 / 157** |
| spearman(pmax, iou_dec) top-1k | 0.561 | 0.569 |
| spearman(union rows) | 0.177 | 0.221 |

score 排序的 top-100 平均 IoU 比 IoU 排序低 0.18,**157 帧无一帧 score
排序更好** —— score 携带的 IoU 信息在 top 区被压缩(top-100 分数挤在
0.3–0.95 窄带而 IoU 遍布 0.1–0.9),与 ranking 桶 +8.93 的方向和量级相容。

## 4. 判定与机制归因

- **ECE 显著性:满足**(24.8%/27.6% >> 5%)。
- **修正方向可兑现性:不满足。** 失准是逐 bin 单调的(acc−conf 从低分
  到高分单调递减、始终为正):温度缩放/每类 isotonic 等单调再校准可把
  ECE 修到 ~0,但**单调变换不改变类内排序**,而 KITTI AP 只依赖类内排序
  → 纯校准修正的 AP 增益恒为零。类间 ECE 异质也不构成通道:AP 按类独立
  计算,跨类分数不可比性无影响。
- **机制归因(证据支持)**:ranking 桶对应的是 score→IoU **排序信息
  不足**(top-1k spearman 仅 0.56、IoU@100 gap +0.18、0/157 帧),即
  "分数不是 IoU 的充分统计量",这是 quality/re-ranking 机制(IoU 分支、
  quality 头、conf→IoU 学习映射用作排序分)的量化空间,而**不是**校准
  机制的量化空间。注意:conf→IoU 的单调映射同样不重排;能兑现 oracle
  gap 的必须是能利用特征/几何信息预测 IoU 的非常数重排。
- **边界(推测部分)**:(a) top-100 是 nms_pre/NMS 之前的候选空间,
  NMS 存活子集的失准形态未单独测(但排序结论在 pre-NMS 空间成立即足够
  归因 ranking 桶);(b) CPU 前向的数值漂移(§0)对 borderline 候选的
  IoU 标签有二阶影响,不足以改变 0.18 量级的 gap;(c) 若引入 quality
  重排,能兑现多少 oracle gap 受制于 IoU 可预测性,本探针未测(那是新
  探针的问题)。

**结论:纯 ECE 校准臂 NO-GO,不进预登记。** 若主线程认为 ranking 桶
值得继续,应立的是"学习式 IoU/quality 重排"方向(本探针的 spearman +
IoU@100 gap + 两臂一致证据是其立项依据),但该方向此前有 iou 分支尝试
史,立项前建议先做"IoU 可预测性"探针(用现有 scd dump 的特征样本回归
iou,看 R² 上限——零训练成本,纯 CPU)。

## 5. 复现

```
# 分数 dump(每臂 ~2.4h, 157 帧)
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
PYTHONDONTWRITEBYTECODE=1 python -I tools/c11_ece_score_dump_20261205.py \
  --config <snapshot cfg or work_dir copy> --checkpoint <pth> \
  --out-dir /data/lurui/work_dirs/c11_ece_cpu_<arm>_20261205 \
  --stride 13 --verify 3
# 分析
python -I tools/c11_ece_analyze_20261205.py --dump-dir <dir> \
  --out docs/evidence/c11_ece_probe_20261205/analysis_<arm>.json
```

dumps:`/data/lurui/work_dirs/c11_ece_cpu_dkpdet_ep18_20261205/`、
`/data/lurui/work_dirs/c11_ece_cpu_fwv1_ep14_20261205/`(各 157 帧 npz,
保留)。
