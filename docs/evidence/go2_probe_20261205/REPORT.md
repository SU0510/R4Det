# GO-2 廉价探针报告:未来质量/排序预期写入(标签普查 + 可学性检验)

日期:2026-12-05。执行:规则 8 smoke 先行;GPU 仅两次前向(各 ~20 min,GPU7
UUID a29849fe-add2-351c-878e-b6b103bb091e,跑完即释放,余量核验 1 MiB);
其余纯 CPU(OMP≤8 + taskset)。

## 口径

- **标签**(定稿清单原文):对 t−1 帧每个有效 GT(经 ≤2 m 同类贪心一对一匹配到
  t 帧 GT,规则同 `me_rssm/future_write.py`:最近优先、(src,dst) 索引平局),
  label = 该配对 t 帧 GT 的 achieved max-IoU(该帧全部 428,544 个解码候选 = 单层
  head SGCB-refined decode,`nms_pre=1000` topK/NMS **之前** 的部署同口径候选集;
  dir 翻转对旋转 BEV IoU 无影响,π 旋转保形)是否 ≥ 类 strict 阈
  (Ped/Cyc 0.5、Car/Truck 0.7)。二值类平衡标签。
- **配对**:val 2040 帧按 `image_idx` 差 1 相邻(=数据集采样步长),2029 对
  (11 个场景边界剔除),配对率 94.65%,8305 条边。
- **两个前向**:DKP-det ep18(部署基线候选)与 fwv1 ep14(shaped 臂候选),
  各 2040 帧,逐 GT 标量落盘(各 8.1 MB,KB/帧级,无锚框级张量)。
- **状态特征**(§272-274 协议):t−1 帧 dump 中该 GT 分配行(gt_idx 命中)中
  anchor-IoU 最高的一行;unshaped = DKP dump `h_a1/z_a1`,shaped = fwv1 dump
  `hcur_a1/zcur_a1`,f_cur = fwv1 dump `bev_a1`,另加同态对照 control_hz
  (DKP dump `hcur_a1/zcur_a1`)。logistic(StandardScaler+C=0.05 主口径,
  C=1 敏感性)+ GroupKFold(5)(组 = t−1 帧号)OOF AUC,类 one-hot 拼接。
- **近似性(注明)**:①状态 dump 行来自固定选择协议(pos_iou=0.1/pos_cap=250/
  200 负采样),GT 无行即剔除(覆盖 97.9%,coverage 已记录);②不同模型 dump
  的行选择不同,"每 GT 最高 anchor-IoU 行"为对象状态读数的近似;③unshaped
  读数用 published h/z(历史态)vs shaped 用 h_cur/z_cur(当前态),跨状态型
  比较已由同态 control_hz 单列隔离。

## Smoke 与数值验证(规则 8)

8 帧 smoke(frame 0 对拍):分块 GPU 与不分块单次 GPU `box_iou_rotated`
最大差 **0.0**;50k 候选 CPU 参考与 GPU 截断比对差 **0.0**(3 个 GT 的全局
max 超出 50k 子采样 max,属预期,不构成失配)。IoU 分布合理
(hist [0,.1,.3,.5,.7,.9,1]=[0,0,0,1,2,0])。

## 普查表(fwv1_ep14 为主口径;DKP 同构,见 json)

| 类 | n | 正率 | 歧义带 \|IoU−τ\|<0.1(<40% 门) | r(label,range) | r(label,|disp|)(\|r\|<0.1 门) | 判 |
|---|---|---|---|---|---|---|
| Ped | 943 | 0.589 | **0.506 FAIL** | **+0.424 FAIL** | **+0.461 FAIL** | 双门不过 |
| Cyc | 2007 | **0.991(n_neg=18)** | 0.062 过 | 0.040 过 | −0.037 过 | 负例饥饿 |
| Car | 4061 | 0.835 | 0.350 过(边缘) | **−0.146 FAIL** | **−0.175 FAIL** | shortcut |
| Truck | 1294 | 0.379 | **0.454 FAIL** | **−0.210 FAIL** | **+0.280 FAIL** | 双门不过 |

总门:歧义带 FAIL、shortcut FAIL(两模型一致;DKP 数字见
`census_dkp_ep18.json`:Ped 0.532/Truck 0.486 歧义、Ped r 0.40/0.45)。
n3 教训(负例稀薄要暴露)在 Cyc 上复现:n_neg=18/2007,类平衡 BCE 实际不可开。

## 可学性(§272-275 口径,门:shaped 增量 ≥ +0.02)

| 读出(n=8132,覆盖 97.9%) | fwv1 标签 | DKP 标签 |
|---|---|---|
| f_cur 单独 | **0.9497** | 0.9472 |
| shaped_hz+f_cur 增量 | **+0.0029 FAIL** | +0.0004 FAIL |
| unshaped_hz+f_cur 增量(对照) | +0.0028 FAIL | +0.0017 FAIL |
| control_hz(同态)增量 | −0.0005 | +0.0003 |

逐类(fwv1 标签,`learnability_fwv1_per_class.json`):Ped −0.0002 /
Cyc −0.0016 / Car +0.0021 / Truck −0.0066 —— 无任何类别过门;每类
f_cur 单独 AUC 0.92–0.98。

## 判定表

| 门 | 结果 |
|---|---|
| 歧义带 <40% | **不过**(Ped 50.6%、Truck 45.4%;Car 35.0% 边缘过) |
| shortcut \|r\|<0.1(range/位移) | **不过**(Ped/Car/Truck 全超;仅 Cyc 过) |
| 正例支持类平衡 | **不过**(Cyc n_neg=18,负例饥饿;n3 结构复现) |
| 可学性(shaped 增量 ≥+0.02) | **不过**(+0.0029;unshaped 对照 +0.0028,同态对照 −0.0005) |

## 总判决:**改标签重设(不进预登记);若重设后仍被 f_cur 饱和则枪毙**

机制级归因(三条,均有数字):

1. **achieved-IoU 标签基本被当前帧可读量饱和**:f_cur 单独 AUC 0.95,状态
   (shaped/unshaped/同态对照)增量全部 ≤+0.003。这是 §272-275"状态读出全矩阵
   NO-GO"与"当前帧语义塌缩"失败结构的第三次独立复现;在 f_cur 可解的标签上,
   RSSM 历史态没有可兑现的头寸。
2. **strict 阈切在 IoU 分布的峰上**:Ped/Truck 的 achieved max-IoU 中位数
   (0.53/0.66)分别紧贴 τ=0.5/0.7,50%/45% 样本落入 ±0.1 歧义带(n3 死于
   30%,本标签更差);Cyc 的 IoU 分布(0.74)整体远离 τ=0.5,标签塌缩为近常数。
3. **标签携带几何 shortcut**:Ped 正例随距离/位移强正相关(r≈0.42–0.54),
   Car/Truck 反向(|r| 0.15–0.28)——标签大部分方差是"这个对象当前好不好检"
   的确定性函数,不是可学习的未来预期。

重设方向(供定稿清单修订,非预登记文本):margin/soft 标签替代 strict 二值
(消歧义带);Cyc 需负例重构(子采样正例或换类特异目标)而非类平衡 BCE;
任何重设标签必须先回答"f_cur 不可导出性"(本探针的 f_cur 饱和检验应作为
新标签的第一道门,成本仅一次前向)。

## 覆盖缺口

- 未测:GO-2 的"排序预期"变体(ranking oracle +8.93 前置化)——本探针只检验
  质量(achieved max-IoU)标签;若排序标签与 achieved-IoU 高度相关,上述归因
  大概率迁移,但未直接验证。
- 状态读数为最高 anchor-IoU 单行近似(非 GT 中心 grid 采样);行选择协议
  (pos_cap=250)在密集帧可能截断个别 GT 的最优行,覆盖 97.9%。
- unshaped 读数与 shaped 读数状态型不同(published h/z vs current h/z),
  已用同态 control_hz 隔离:同态下增量同样不过,结论不依赖该近似。
- histvalid 子集与全帧一致(val 帧均 is_prev_frame_valid)。

## 产物

- 脚本:`tools/go2_dump_gtquality_20261205.py`(前向+逐 GT dump+smoke 对拍)、
  `tools/go2_census_20261205.py`(配对+普查)、`tools/go2_learnability_20261205.py`
  (读出协议)。
- 逐 GT dump:/data/lurui/work_dirs/go2_gtquality_{dkp_ep18,fwv1_ep14}_20261205/
  (各 8.1 MB,2040 帧)+ smoke 目录与 log。
- 本目录:census_{dkp_ep18,fwv1_ep14}.json、labels_{...}.npz、
  learnability_{...}.json、learnability_fwv1_per_class.json。
