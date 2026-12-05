# C11 探针:ECE 分数校准(ranking 桶 +8.93 的校准假说)(2026-12-05)

状态:DRAFT —— DKP-det ep18 全量 CPU 分数 dump 运行中;fwv1 ep14 接力排队。
本文件先固化设计/口径/判定门;数字跑完后更新。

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
  参考实现(`tools/c11_cpu_dfa3d_ref_20261205.py`),install() 在 build 后
  把运行期 cuda guard 改写为 CPU 分支。数学与 kernel 一致(含 corner→
  depth_score 的 [lt,rt,rb,lb] 索引映射),仅求和顺序不同。
- **保真核对**(vs scd dump GPU 前向,帧 0/1):anchors 与 GT 匹配的
  `iou_anc` 与 dump `iou` **全等(max|Δ|=0.0)**;pre-refine decoded 框
  漂移 p99 ≤0.06、max 0.13 m(yaw ≤0.10 rad),归因 CPU/GPU 数值漂移 +
  DFA3D 参考实现求和顺序。分数与框来自同一前向(内部自洽),该量级对
  ECE(判定门 5%)与 IoU 匹配标签是二阶效应。
- 分数布局按推理语义(`anchor3d_head.get_bboxes_single`):
  `cls_score.permute(1,2,0).reshape(-1, n_cls)`,行序 = (cell, a_local),
  a_local = class*2+rot,与 `_anchor_context` 的 n_loc 序一致;已验证
  高分(>0.5)行 argmax 类 == anchor_cls 一致率 1.000。
- 分数含 existence 残差(head.forward_single 返回值),与测试评分一致;
  dump 的是 nms_pre/NMS 之前的全候选 sigmoid(部署候选空间上游)。

## 1. 读数口径

- 校准单元:(anchor, class) 对;p = sigmoid(logit);目标 y = 同类
  (anchor_cls==c) 旋转 BEV IoU ≥ τ。τ∈{0.1, 0.3};scope:all(全候选)与
  pos(仅正例,读"正例过置信")。15 等宽 bin;ECE/MCE/符号校准误差
  (mean conf − mean acc);按类分列(Ped/Cyc/Car/Truck)。
- 部署相关口径:每帧 top-100 by max-class score(保存行含真 top-300,
  故 top-100 精确),argmax 类 == anchor_cls 的行,y = decoded 框同类
  IoU ≥ 0.1,按类分列;另记 top-100 内 argmax≠anchor_cls 比例。
- 排序分歧:spearman(pmax, iou_dec)(union/top-1k);每帧 mean IoU@100
  score 排序 vs IoU 排序(粗估 ranking oracle 方向与幅度)。
- 跨臂:DKP-det ep18 vs fwv1 ep14,同 dump 协议、同 stride=13 采样
  (157 帧/臂),同分析脚本 → 可比。

## 2. 判定门(预登记决策用)

GO = 部署口径(top-100)ECE 显著(>5%)**且**校准修正方向与 ranking
oracle 桶量级相容(修正 top-100 内的 conf→IoU 排序分歧应能解释
ranking 桶 +8.93 的可观部分);否则 NO-GO 并给机制归因。

## 3. 数字(待全量跑完后填充)

- [DKP-det ep18] 全候选 15-bin ECE/分类别:__TBD__
- [DKP-det ep18] top-100 部署口径 ECE/分类别/符号方向:__TBD__
- [DKP-det ep18] spearman / IoU@100 score vs iou:__TBD__
- [fwv1 ep14] 同上四行:__TBD__
- 判定:__TBD__

## 4. 复现命令

```
# 分数 dump(每臂 ~1.6-2.2h, 157 帧)
OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 \
PYTHONDONTWRITEBYTECODE=1 python -I tools/c11_ece_score_dump_20261205.py \
  --config <snapshot cfg or work_dir copy> --checkpoint <pth> \
  --out-dir /data/lurui/work_dirs/c11_ece_cpu_<arm>_20261205 \
  --stride 13 --verify 3
# 分析
python -I tools/c11_ece_analyze_20261205.py --dump-dir <dir> \
  --out docs/evidence/c11_ece_probe_20261205/analysis_<arm>.json
```

证据目录:`docs/evidence/c11_ece_probe_20261205/`。
