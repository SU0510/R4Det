# IoU 可预测性探针 REPORT(2026-12-06)

动机:§280 C11 判定纯校准 NO-GO 后,ranking 桶(+8.93)的唯一活入口 = quality/IoU 重排线。
本探针在立项设计前回答:候选质量(decoded 框对 matched GT 的同类旋转 IoU)能否从部署可得
信号预测,预测排名能捕获多少 score→oracle 排序差。

- 脚本:`tools/iou_pred_probe_20261206.py`(判定门预注册在文件头)
- 数据:part B = c11 CPU dump(157 帧/臂,部署口径池,REFINED iou_dec + pmax);
  part A = scd dump(2040 帧/臂,887,470 行/臂,PRE-refine decoded + bev/h/z 特征)
- 协议:帧不交叉 70/30(seed 0),ridge α=10(SCD 家族同款);置换对照;逐类拆解
- 审查记录:发全量前完成 43 项离线 schema 核验(42 PASS;1 FAIL 为核验脚本自身
  argmax-vs-匹配分配假设,已归因非数据问题);口径链:part B=精修后/部署口径,
  part A=精修前(两口径不得混读)

## 结果

### Part B(c11 部署池,geometry+class only,精修口径)
| 臂 | R² | spearman | top100 pred | score | oracle | capture(score→oracle) |
|----|----|----------|-------------|-------|--------|------------------------|
| DKP-det ep18 | 0.264 | 0.505 | 0.357 | 0.518 | 0.677 | **−1.02** |
| fwv1 ep14 | 0.250 | 0.477 | 0.356 | 0.524 | 0.674 | **−1.12** |

**geometry 单独无法在部署池上重排**(pred 排名 ≈ random 水平,比 score 差)。

### Part A(scd 池,pre-refine 口径,帧不交叉)
| 变体 | DKP R² | DKP capture | fwv1 R² | fwv1 capture |
|------|--------|-------------|---------|--------------|
| geom+class | 0.477 | 0.680 | 0.430 | 0.625 |
| **bev_a3+geom+class** | **0.814** | **0.870** | **0.812** | **0.868** |
| +h_a1+z_a1(状态) | 0.819 | 0.873 | 0.817 | 0.866 |

- capture = (pred−random)/(oracle−random),top-100/帧;oracle 0.656/0.650,random 0.282/0.279
- **BEV 特征是质量信号的主体**:加 bev_a3 后 R² +0.34、capture 0.68→0.87(两臂一致)
- **状态特征零增量**(+0.005 R²)——第 4 次独立复现"状态读出内容通道关闭"定律
- 逐类 R²:Ped 0.65(最难,与历史一致)/ Cyc 0.83 / Car 0.82-0.83 / Truck 0.86-0.87
- 置换对照:R² = −0.0045 / −0.0038 ≈ 0 ✓
- top100 pred 0.607/0.601 vs oracle 0.656/0.650——预测排名把 mean-IoU@100 从
  score 水平拉到 oracle 的 ~93%(part A 池内)

## 判定

**GO(带一个明确的待闭合口径缺口)**——预注册门(R²≥0.30 且 capture≥0.40)双臂双条件通过。

机制结论:
1. 候选质量在 BEV 特征中高度可预测(R²≈0.81,跨帧泛化,spearman 0.84),不是 score 那条信息;
2. score→IoU 排序差(+0.186,§280)理论上可被特征质量头兑现大部分(part A 池 87%);
3. **待闭合缺口**:part B(部署池)只有 geometry 可测(负 capture),part A 的特征
   capture 是 pre-refine 口径 + 池分布不同(pos 54% vs 92%)。"BEV 特征在部署池
   精修口径上的 capture"未直接测量——需要一次有界 GPU dump(部署池候选的
   BEV 特征 + 精修框 + score 同框落盘,~40min 级)作为臂预登记的最终门。

## 对臂设计的含义

- 重排头挂 BEV 特征(geometry 无效、score 不动);输入粒度 a3(3×3 邻域,256 维实际)
  已足够;不需要状态通道;
- Ped 是质量预测最难类(R² 0.65),设计时逐类读数必须单列;
- 训练目标 = 精修后 decoded 框的同类 IoU(部署口径),不是 pre-refine。

## 复现

```
OMP_NUM_THREADS=8 python -I tools/iou_pred_probe_20261206.py   # 全量
OMP_NUM_THREADS=8 python -I tools/iou_pred_probe_20261206.py --smoke 4
```
数据:results.json(本目录);dump 依赖 /data/lurui/work_dirs/{scd_probe_dump_20261205,
scd_probe_dump_hcur_fwv1_20261205,c11_ece_cpu_dkpdet_ep18_20261205,
c11_ece_cpu_fwv1_ep14_20261205}。
