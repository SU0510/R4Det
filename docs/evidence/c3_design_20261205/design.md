# C3 设计：radar 点—局部区域层级早期编码（todo 方向 6）

- 日期：2026-12-05。
- 执行者：C3 机制臂设计→实现→发射子代理（GPU7 窗口）。
- 对照基座：DKP-det（`configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py`，
  GPU7 同卡 seed 0 18e，work_dir `/data/lurui/work_dirs/dkpdet_seed0_gpu7_18e_20261202`，
  **Peak-3 = 45.0699**（45.3342 / 45.0193 / 44.8563），稳态 ~2.20–2.28 s/iter，~21.1 GB）。
- 预登记：`docs/evidence/c3_prereg_20261205.json`（本文为其 design_locked 的展开）。

## 1. 前提证据（预登记须显式引用；制度：设计未经探针验证不得进预登记——C3 前提由既有探针覆盖）

1. **§215.6（training_runs_full.md）**：漏检 GT 的 radar 回波显著缺失——Ped 77% 漏检
   GT radar=0、中位 0 点，且与远距强共变 ⇒ 弱观测区（远距 / radar=0 邻域）特征质量
   是 recall 桶的成因层。
2. **§214 / probe4**：BEV 中心 headroom 3.6–9.1× ⇒ BEV 中心质量有大幅可回收空间。
3. **lit 07（`docs/lit/07_radar_only.md` @fa78ecc，卡 7/8/9）**：SMURF / RadarNeXt /
   TransRAD 等十卡正证据——radar 点间局部交互 / 多尺度聚合在 BEV 粗特征前显著提升
   弱观测区质量。可移植形态与边界：
   - SMURF（卡 7）：密度/邻域统计作为独立证据通道**必须挂在结构化 pillar 载体上**
     （Table I：去 pillar 只留 KDE 26.97 vs 全模型 50.97，密度场单独用会崩；
     挂上后 TJ4D +3.02 / VoD +2.93 mAP3D）。本设计严格遵守：区域统计以加性
     delta 挂回 pillar 特征，不另立分支。
   - RadarNeXt（卡 8）：对齐/增强算子**单点集中注入优于多点铺开**（Table III：
     单点④ 50.48 vs 多点①②④ 46.96）。本设计单点注入 = pillar 编码出口一处加性
     delta，不在 backbone/neck 多处铺开。
   - TransRAD（卡 9）：局部机制带 radar 物理先验（亮核→边缘衰减）。本设计的
     多半径深度可分离聚合（0.48/1.44/2.72 m）即"近核强、远域弱"的分层实现。
4. **假设（预登记主假设）**：现行 radar 通道对稀疏点的利用是逐点/pillar 直通
   （RadarPillarFeatureNet 逐 pillar 线性 + pillar 内 max 池化，点与点之间、
   pillar 与邻域之间在 scatter 前零交互），弱观测区的 pillar 只能靠自己那 ≤10 个
   点（常为 0 点）。在 BEV 投影之前对 radar 点做局部区域层级编码，可提升弱观测区
   特征质量，吃 recall/BEV 中心桶。
5. **红线自查**：本模块是特征质量模块，只消费 radar 点输入本身，不消费 RSSM
   状态读出（三定律相容）；不改 head、不改 loss、不改训练配方。

## 2. 现行 radar 数据流与注入点

现行路径（`mmdet3d/models/detectors/R4Det.py:1149 extract_pts_feat` →
`voxelize`（0.16 m pillar，max 10 点）→ `pts_voxel_encoder` =
`RadarPillarFeatureNet`（`mmdet3d/models/voxel_encoders/pillar_encoder.py:447`，
点特征装饰 5→12 维 + `PFNLayer_Radar`（`pillar_encoder.py` utils:184）逐 pillar
三分支线性 + pillar 内 max → (M, 64)）→ `PointPillarsScatter`（
`middle_encoders/pillar_scatter.py`，coors=[b,z,y,x]，画布 (64, 496, 432)）→
SECOND backbone（0.32/0.64/1.28 m 三级）→ SECONDFPN（3×128=384）→
`Cross_Modal_Fusion`（rad 384 + img 256 → 256）。

要点：
- scatter **之前**整条 radar 流没有任何跨点/跨 pillar 交互；局部交互完全依赖
  scatter 之后的 SECOND 稠密卷积，而稀疏 radar 画布上大多数 cell 为空，
  5×5 卷积在空邻域上传播的是零——弱观测区（远距/radar=0 邻域）在 pillar 编码时
  已经不可恢复地丢掉了"这个区域周围有回波"的信息。
- 点特征为 5 维 [x, y, z, v_r, SNR]（`LoadPointsFromFile use_dim=[0,1,2,3,5]`），
  全部为已核验通道（SNR/速度；RCS 不可用）。v_r 不做 ego-correct（§77：不假定
  TJ4D 有真实 ego pose；ego 分量为帧级共模，区域间相对结构仍可被 conv 利用；
  作为风险登记，见 §6）。

**注入点**：`pts_voxel_encoder` 出口（pillar 特征 (M, 64) 之后、scatter 之前），
加性零初始化 delta。实现为 `RadarPillarFeatureNet` 的子类
`RadarPillarWithLocalRegion`（`me_rssm/radar_local_region.py`），config 单变量
替换 `pts_voxel_encoder.type`，其余键全部继承。理由：
1. 这是"BEV 投影之前"唯一能同时看到原始点集与 pillar 归属的位置；
2. 加性 delta 不改任何基座权重张量形状 ⇒ `pretrained_tj4d.pth` 全部 key 原样
   命中（mmcv load strict=False，仅新增 key 随机初始化——且零初始化输出使其
   init 前向逐位恒等）；
3. R4Det.py / pillar_encoder.py 零改动，基座代码路径 bit 不动；
4. 单点注入（RadarNeXt Table III 纪律）。

## 3. 模块结构（design_locked，超参冻结）

`RadarLocalRegionEncoder`（`me_rssm/radar_local_region.py`）：

```
输入: raw points (M, 10, 5) [x,y,z,v_r,SNR] + num_points (M,) + coors (M,4) [b,z,y,x]
      （padding 槽位按 num_points 掩掉；range 外/dummy(-1000) 点过滤）

S1 点→局部格子聚合（point→region）:
   0.16 m 格子网格 (B, 4, 496, 432)，与 PointPillarsScatter 输出分辨率一致
   scatter_add 逐 cell 统计 → [count/10, mean_z, mean_vr, mean_snr]
   （count≤10 因 voxelize max_num_points=10 ⇒ count/10∈[0,1]）

S2 多半径局部交互（region→region, 小核 conv）:
   三条并行支路: depthwise 3×3 (dilation 1 / 4 / 8)
     → 有效感受野 span 3/9/17 cells = 0.48 / 1.44 / 2.72 m
     → 1×1 conv 4→64 + ReLU；三支路求和
   交互栈 ×2: depthwise 3×3(64) + ReLU + pointwise 1×1(64→64) + ReLU
   （无 BN/无 dropout：无 running-stats 分布风险、无 RNG 消耗）

S3 再投影（region→point, 零初始化）:
   按 coors gather 回每个 pillar → (M, 64)
   零初始化 Linear(64→64)（weight=0, bias=0）→ delta

输出: pillar_feat_out = base_pillar_feat + delta   （init 时 delta ≡ 0.0）
```

冻结超参：格子 0.16 m（与 pillar/画布同分辨率）；dilations {1,4,8}；隐宽 64；
交互栈深度 2；无 norm、无 dropout；head 零初始化；无 gating（纯加性零初始化
残差，CBM/future_write 的 bit-equality 惯例）。参数量 ~26k（单测实测），
预算 ≤3M **大量富余**（容量刻意轻：区域统计本身低维，SMURF 消融表明价值在
"密度证据挂回结构化载体"而非大容量）。

激活显存：交互栈 (B,64,496,432) fp32 ≈ 110 MB/张；开启
`use_checkpoint=True`（torch.utils.checkpoint 包交互栈；模块内无 RNG ⇒
重计算逐位等价，同 LACA gradient_checkpointing 惯例）后峰值增量 <0.3 GB
（基座 21.1 GB / 24 GB，headroom 3.4 GB）。

repeat 开销估算（设计口径）：新增 ~2.3 GMACs/帧（三支路 pw 4→64 164M +
交互栈 2×(dw 123M + pw 877M) ≈ 2.0G + head 可忽略），对比整迭代 2.20 s 中
SECOND(≈10 GMACs)+相机流+DFA3D 占绝对大头；估算 +3–5%。**发射前实测**：
GPU7 smoke 稳态 s/iter 对比基座 2.20，预算 ≤2.42（+10%）。

## 4. 恒等安全（零初始化/开关等价）

- **init 逐位一致**：head 零初始化 ⇒ delta ≡ 0.0（精确零，非近似）；
  `out = base + 0.0`。smoke 以 torch.equal 全前向对比 DKP-det 基座；若出现
  −0.0→+0.0 符号位差（mask 乘法可产生 −0.0），按 sgcb 先例记录为 eps 级
  bit-equality 并给出 max|diff|=0 证据。
- **开关关闭**：C3-off 即基座 config 原样（不替换 pts_voxel_encoder.type），
  代码路径完全相等；另设 `local_region=None` 的 wrapper 路径单测 =
  RadarPillarFeatureNet 逐位相等。
- **梯度可达**：dL/dW_head = dL/delta · ctx ≠ 0（delta 直通 scatter→backbone→
  head→loss），step 1 即有梯度；单测断言 head.weight.grad 非零且 ctx 非零。
- 模块无 RNG 消耗（无 dropout/无随机采样）⇒ 不扰动基座 RNG 流。

## 5. 协议（冻结）

- GPU7 UUID `a29849fe-add2-351c-878e-b6b103bb091e`（CVD 必须 UUID 形式）；
  det seed 0；18e；`--deterministic`；bs2 × GA6（NaNGuardCumulativeOptimizerHook，
  cumulative_iters=6）；checkpoint interval=1；快照 `/data/lurui/source/r4det_c3_20261205/`。
- 对照 = DKP-det 同卡同协议（Peak-3 45.0699；逐类 Peak-3 见 §5 表）。
- **主门**：Overall_3D_moderate Peak-3 ≥ **46.07**（基座 +1.0）。
- **子门**（靶类）：Ped loose moderate Peak-3 ≥ **32.09**（基座 31.0887 +1.0）；
  Truck loose moderate Peak-3 ≥ **53.14**（基座 52.1435 +1.0）。
- **保护门**：任一类（Ped/Cyc/Car/Truck，loose moderate）Peak-3 降幅 ≤ **0.5**。
- **中期门**：ep6–8 无恶化——每 epoch Overall_3D_moderate ≥ 基座同 epoch −1.0
  （基座 ep6/7/8 = 42.7970 / 44.2428 / 44.8297）。
- 基座逐类 Peak-3（18 epoch 全曲线，log.json 实测）：
  Ped loose 31.0887 / Cyc loose 54.5730 / Car loose 78.4864 / Truck loose 52.1435；
  strict：Ped 0.2400 / Cyc 29.6320 / Car 61.7104 / Truck 35.2687。

## 6. 风险（预登记列全）

1. **radar 点分布 shift**：模块输入与基座同源（同一 voxelize 输出），train/test
   pipeline 无差异；无 BN ⇒ 无 running-stats 分布风险。残余风险为 v_r 的 ego
   共模分量随场景变化——登记为局限（§2），不做 ego-correct（不假定 ego pose）。
2. **显存**：基座 21.1 GB，headroom 3.4 GB；模块 use_checkpoint 后增量 <0.3 GB；
   smoke 实测 memory 峰值，OOM 即止损（不降 batch、不超卖协议）。
3. **repeat 开销**：估算 +3–5%；发射前 GPU7 实测 s/iter（预算 ≤2.42 s/iter），
   超预算 ⇒ 回设计（减交互栈/降隐宽）再 smoke，不带病发射。
4. **弱观测区收益不达**：若中期门 fail，机制归因优先（radar=0 邻域 cell 的
   delta 幅度 / 远距分桶 recall），不做超参搜索续命（AGENTS 纪律）。

## 7. 执行序

设计/预登记落盘 → 主仓实现 + 单测（tests/test_radar_local_region.py：恒等/
开关等价/形状/梯度可达/参数量）→ commit → 快照（cp -a 排除 .git）→ CPU 全量
前向 smoke（逐位等价 + C3-on 有限）→ GPU7 单帧 smoke + s/iter 实测 →
systemd-run 保护性发射（UUID 锁卡/TMPDIR/Restart=on-failure+StartLimit/
receipt+首迭代有限）→ 汇报。训练期 2.9 天口径，发射后立即汇报。
