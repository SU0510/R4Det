# IDEA.md — 方法设想备忘（非预注册，实施前必须单独走 prereg）

> 记录日期：2026-11-08。此处只收集想法与设计要点；任何一条要跑实验前，
> 需按惯例单独写 prereg（变量边界、验收门、停止条件）并冻结，不与本文件混同。

---

## 1. 两阶段训练：先基座+predictor，后冻结只训 SGCB（2026-11-08，来自讨论）

### 动机与代码事实（已核实，`me_rssm/sgcb/sgcb_head.py`）

SGCB 的梯度隔离是**部分的**，不是完全不回传：

- 隔离侧：keypoint 特征采样（L229/L315 no_grad）、h/z/radar_occ 上下文
  detach（L305-308）、采样网格与 gt 目标 no_grad——梯度不进基座**特征**与
  **RSSM 融合**。
- 未隔离侧：`decoded = bbox_coder.decode(anchors, flat)` 可微（L296-297），
  `refined = decoded + gate·Δ`（L344）保留基座图，且主回归损失算在 refined
  上（L445-447 替换 bbox_pred + L481 super().loss_single）、NLL 残差的
  pred_real 未 detach（L537-538）——**基座回归分支被 SGCB 损失共同训练**。

因此 co-training（当前 bufpred run、§207 的 +3.07）里基座学的是「被 refine
包裹的目标」；两阶段是**不同的训练 regime**，结果不可互换。

### 设计

- **Stage 1**：基座（backbone/LACA/RSSM+predictor）正常训练，SGCB 关闭或
  挂载但冻结——**当前 bufpred run 的任意 checkpoint 可直接充当 Stage 1 产物
  （若隔离完全则与关闭 SGCB 等价；实际因加性路径不隔离，co-training 基座
  ≠ 裸基座，这点在归因时要写明）**。
- **Stage 2**：基座参数全部 `requires_grad=False`，只训 SGCB 头
  （Δ/gate/logvar）。现有代码零改动即可跑：主损失照算在 refined 上恰好是
  读出头的训练信号，autograd 自动把 backward 砍到只剩头部（基座 forward
  照常，backward 近似消失），DDP 同步只剩头部梯度，iter 时间显著下降。
- **短训**：读出头拟合修正量收敛快，预估 4-6e 足够（对照 §207 co-training
  16e 的 +3.07 作参考值）。

### 假设与判读

- **H-A（模块化读出）**：两阶段增益 ≈ co-training 增益 ⇒ 「SGCB 是可插拔
  模块化读出」有实证，Method 叙事更干净。
- **H-B（共适应效应）**：两阶段增益显著不同 ⇒ §209 诊断的 gate 窒息/Δ 界
  饱和是共适应动力学的产物，本身是发现。
- 两阶段结果**不替换** co-training 口径：主表对照（vs 主线 44.26）仍以
  三卡 co-training run 为准；两阶段作为归因/消融臂。

### 执行预案（挂靠 4×单卡吞吐策略，见 §3）

- 触发条件：主 run ep8/ep12 §107 探针门通过后再铺。
- 挂载点：当前 run 的 ep12 checkpoint（co-training 基座）+（可选）主线
  mask_v2 checkpoint（裸基座）——两个挂载点可分离「基座分布」与「读出
  拟合」两个变量。
- 资源：单卡 GA6 协议（BN batch=2、有效 batch=12、步数/epoch=475 与三卡
  一致，§180/§207/§211 已有单卡先例）；GPU5/6/7 于主 run 出 ep18 后释放，
  GPU4 待 v2 run 结束（~11-12）加入。

---

## 2. 降低 RSSM 隐状态 h_t/z_t 的空间尺寸与通道维度（2026-11-08，用户提出）

### 现状

h_t/z_t 为全分辨率 BEV 隐状态（256 通道 latent @ 248×216），transition/
prior/align/predictor 全部在原分辨率上做卷积——是 RSSM 路径计算量与显存的
主要构成之一，也使隐状态承载了大量「外观」而非「动力学」信息。

### 设想

- **空间降采样**：隐状态 stride-2（或可学习池化）进循环路径，输出端上采样
  回全分辨率参与融合/对齐；对齐（deform-align）在低分辨率状态上做。
- **通道降维**：latent_dim 256 → 64/128，prior/posterior/predictor 输入
  相应收窄；瓶颈迫使隐状态只保留可预测的粗粒度动力学（创新量），把外观
  留给当帧编码器。

### 预期收益与动机

- RSSM 路径计算/显存成倍下降（状态张量 1/4~1/16）；
- 机制上与残差目标哲学一致：状态 = 动力学摘要，appearance = 当帧;
- 若探针显示公共模态残余仍主导，低维状态可能是切断平滑公共图存储的
  结构性手段。

### 风险与验证点

- 残差预测需要空间精度，状态降采样可能丢失 e_{t+1} 残差的可预测成分
  （§107 探针的 cal_gap 可能反而变差）→ 必须以探针为主判，不以 AP 单判；
- 低分辨率 deform-align 的偏移场精度；
- 与主线 44.26 对照仍需全分辨率口径——降维版本先做机制 run（单卡）。

### 具体化设计：低分辨率动力学画布 + 高分辨率精度锚定（2026-11-09 讨论收敛，实施前单独 prereg）

**核心判断**：与 Dreamer 的本质差异在状态的消费方——Dreamer 状态只喂自身
decoder/actor，我们的 z 直接写回检测流（`output_proj(z)+feat`），双角色是外观
存储的根源。设计围绕「状态与精度解耦」，不围绕「缩小」。

| 件 | 规格 | 每样本量 | vs 现状（256ch@216×248=13.7M） |
|---|---|---|---|
| h_t / z_t 画布 | 128ch @ 54×62（stride-4；先 stride-2 过门再升） | ~0.43M | **32×↓** |
| z/观测压缩比 | ~3% | — | 现 100% |

三个结构性自强制（靠结构保证，不靠损失祈祷）：
1. **容量**：画布装不下全分辨率观测，z 退化为外观副本的通路物理砍断
   （§50 −6.5 的无补偿压缩风险由第 3 条补偿）。
2. **频率**：z 写回 = `gate·lowpass(up(z))`——外观高频结构上进不来，运动低频
   场保留写回价值。
3. **精度锚定当帧**：几何精度不由状态承担。SGCB keypoint 特征 = 当帧高分辨率
   采样 ⊕ 画布上下文（cross-attn）；deform offset 场保持 216×248 预测、内容
   条件于上采样画布。KITTI strict 0.7m 精度靠当帧特征，画布只给「往哪偏」。

KL 侧：只取 DreamerV3 的 per-dim free nats 缩放教训（per-element 形式在新维度
保持不变）；不引入 balancing 双支包（§208 −1.66 教训：形似移植翻车）。

明确不导入：64 步 full BPTT（显存+BPTT1 已负）；categorical/unimix（画布紧凑
化后留给 WM-5 条件臂）；观测重建 decoder（把 z 往外观锚上按，#5 recon-off
消融反向支持）。

验证阶梯：§107 探针主判（persistence 基线同分辨率同式计算）；DL-0 同结构对照
并行；主表保留全分辨率对照臂防增益混淆；ep12 AP 门 ≥ 主线 −1.0。
风险：结构重写（fusion+探针口径+SGCB 采样接线），§50 说明压缩风险真实，
第 1+3 条互补设计是赌注所在。

### 状态

想法阶段。若实施：先 CPU/单卡冒烟 + §107 探针，单独 prereg。

---

## 3. 改变堆叠帧数 N（2026-11-08，用户提出）

### 现状

主链为 N3（3 帧序列：2 burn-in + 1 当前帧）；历史 fgfull 链用过 N4（§180）。
BPTT0 下历史帧 no_grad，N 增大的成本主要是历史帧 forward（无 backward）
与 keep_pred_grad 评分对的分布变化。

### 设想

- **N 扫描**：N2 / N4（N5 视显存）——N↑ 给 h_t 更长有效记忆，predictor
  的跨帧评分对更多；N↓ 更快，检验短记忆是否已饱和。
- 与 §2（降维）正交可组合：低维状态 × 长序列 = 「粗状态长记忆」配置，
  计算量可控地换时间感受野。

### 验证点

- N4 的历史帧 forward 显存增量（bs2 三卡下预算需重算，OOM 梯现状已紧）；
- keep_pred_grad 只在末 burn-in 帧建图，N↑ 不增加图保留量（结构不变）；
- 数据管线 seq_len 支持（VOD 序列长度是否允许 N≥5 需查）；
- 主表口径保持 N3 与主线一致，N 扫描作为机制/消融臂（单卡）。

### 状态

想法阶段。同 §2，实施前单独 prereg。

---

## 关联备忘

- 消融矩阵的执行策略：**归因臂用 4×单卡并行铺开**（单卡 GA6 与三卡
  GA2 在 BN batch/有效 batch/步数上等价，先例 §180/§207/§211；吞吐 2×
  于三卡 DDP，代价是单实验墙钟 67.7h vs 45.5h）。主表口径仍用三卡。
- DDP 税事实（2026-11-08 实测）：SGCB 头的小算子图使 DDP 每 iter 管理
  开销放大 ~1.5s（单进程 ~2.5s vs 三卡 4.39s）；若未来铺多个三卡实验，
  可先做 find_unused_parameters=False + 全参数保底梯度 的优化再铺。
- SGCB 采样 checkpoint 拆分（2026-11-09 用户排定）：no_grad 采样挪出
  checkpoint 段（现状 backward 重算时连无梯度的 grid_sample 也重算，
  采样成本白付两遍），采样结果保留 ~26-100MB/level，梯度逐位等价；
  预估 −0.3s/iter（SGCB 本体 0.9s 中采样占大头）。
  **执行时机：CBM 实现落地后**（同文件 `sgcb_head.py` 冲突规避），
  验收 = 前向数值逐位不变 + 梯度范围不变 双等价测试。

---

# 历史想法挖掘（2026-11-09，代理全库扫描，经用户圈定收录 A/B/D 组）

> 来源：todo.md 全文 + training_runs_full.md §104–§211 + bottleneck 审计 +
> prediction_line_idea_bank（≈45 条，执行/淘汰日志为空，冻结于 10-25）+
> geometry plan / motion proposals / paper reset / SGCB plan / 各 prereg。
> 已剔除：已执行实验、§1–§3 已录条目、C 组（GP-MSF 电池、track-NMS、
> 互补读出移植、零训练探针族、补账探针——暂缓）、E 组（C1-D、被剪臂
> 补训——基本被新结论取代）。单来源条目均已标注。

## 4.1 A 组：主线直接预留臂（与 §209–§211 互证，收录价值最高）

1. **LACA-only / SGCB-only 单变量归因臂 + SGCB v2 纯净版（关蒸馏初始化）**。
   §207 双开关同开 +2.14/+3.07 不能归因单组件（§209.6 已排除候选 c，a/b
   待拆）；v2 蒸馏表含 v1 习得信息，论文主表若用需纯净版重训。
   来源：§207.4/§209.6/§211.3、sgcb_readout_topconf_plan §6。状态：预留臂。
   触发：v2 run 结算后；§207.5 保护门（Car strict −3.16）解释。
   风险：单卡 GA6 口径不与三卡横比；Car 回吐未解释前不得投稿。
2. **bufpred 归因臂：SGCB+LACA 无 predictor 分离臂**。prereg 明文：正/负
   结果均不能单变量归因；为正需补此臂分离 predictor 贡献。
   来源：bufpred prereg §2、§210 归因声明。状态：预留臂。
   触发：§210 ep12 结果后。风险：探针 PRIOR_BELOW_PERSISTENCE 复发即止损。
3. **DL-0：deterministic latent 同结构对照 + 随机件三臂**。用现成
   `DeterministicMotionAlignedLatentFusion` 冻结同结构对照（移除
   prior/std/sampling/KL），后续 {RSSM}×{posterior+noise}×{deterministic}
   三臂 matched——「为什么用 RSSM 不是 GRU」的论文必答行，草案+启动硬门
   已写（DRAFT/NOT LAUNCHED）。
   来源：rssm_paper_research_reset §6、BN-10、todo 论文主线。
   触发：论文主线第一优先；seed0 健康筛→≥3 seed 配对；通过后才拆
   sample→mean、KL→0。风险：类移除层改变二次初始化/RNG；禁止单变量归因；
   deterministic−RSSM ≥ +0.30 ⇒ 停概率包调参。
4. **读出重设计双案：臂 R（RMS 去耦合残差）+ G3（逐位置门控注入）**。
   `output=feat+res_scale·(r/rms(r))`、output_proj 保持 Xavier 非零初始化、
   res_scale≈0.05；G3 为 `feat+g(h,z)·r`。§104.38 head 绑定残差绝对幅度的
   正面解，设计已冻结从未实现。
   来源：todo「readout 重设计双臂」、BN-01/EXP-06/07、geometry G3。
   触发：§104.38 gating「先 readout 后降维」；验收=α 平台+β=1 不崩+
   specific_frac↑。风险：机制门过≠AP 升；res_scale 被推回大量级=head
   确需强时序项的负证据；与 SGCB 路线需先做边界声明。
5. **recon-off 消融（recon_loss_weight=0 单变量全 val AP）**。recon 占总
   loss ≈0.18% 但「数值可忽略≠无贡献」未证；decoder 是否是 z 的观测锚
   从未被消融，最便宜的决定性实验之一。
   来源：BN-11、todo §105-①、§104.40。触发：GPU4 空隙 12e 单卡；
   机制门=specific_frac/shuffle_z 敏感度。风险：若无差 ⇒ 候选裁支但
   「删支路属未证机制变更」（§25 KL0 三 seed −1.05 先例）。
6. **align_z 通道混合不变检验（reduced-rank/CCA 探针）**。§107.4 遗留
   疑点：z_aligned 对 mu_q 逐通道 cal_r2 仅 0.099 vs 未对齐 z 0.557；
   逐元素 R² 系统性低估混合通道，需秩缩减回归/CCA/线性 readout 定裁。
   §107 机制拼图最后一块。
   来源：todo §107.4、BN-16 V-1。状态：探针级，零训练，独立可做。
   风险：只能记疑点，不得写成「对齐毁掉信息」；口径假象则关闭。
7. **ObjectBEV 三根因证伪 + ep12 normal/clear/shuffle 三 mode 完整 val
   对照**。三假设各配最小证伪：①writer residual 梯度会计（分组 grad
   norm）②KL 尺度/方向项占比 ③query 生命周期/匹配致历史语义不稳。
   来源：§206.7/§206.8（§206.9 只做了 prior-anchor 梯度隔离一小步）。
   触发：「不直接续训 ep13–16」的门。风险：修复短跑失败即关闭该实现
   而非续 ep16；ep12 窗口 n=0 非正式。

## 4.2 B 组：WM/预测线条件臂（启动门多被负结果挡住，记「挂起」勿当「待办」）

8. **WM-3 prior-only 多步 rollout（h=1/2/3）**。从 mu_p 连续生成多步，
   报逐 horizon R²/win、塌缩率与 AP 保护门。来源：idea bank §15.2、
   todo L2115。**挂起**：启动门（单步过 persistence）已被 §191/§209
   inline 探针负结果挡住；单步未过时不许靠降 pred loss/加权重救。
9. **WM-4 prior 实际消费者（缺失观测/遮挡/延迟/未来帧/候选运动场景）**。
   定义至少一个真实使用场景做任务级验收；普通全观测 AP 只作保护门。
   来源：idea bank §15.2、todo L2116。**挂起**：依赖 WM-1/2 有正信号
   （当前无）；禁止把 PPR readout 的 AP/same-frame R² 当预测能力。
10. **WM-5 Dreamer-faithful carrier bundle**（categorical+unimix+action+
    8-16 帧窗口+full BPTT 完整语义包一次测试，不拆孤立超参网格）。
    来源：idea bank §15.2、todo L2117。**高成本条件挂起**：仅 WM-2/WM-3
    有 PASS/PARTIAL⁺ 才启动；categorical/unimix 后置（仅低维 z 多峰
    表达不足时引入）；登记为负结果的风险。
14. **预测目标变体族：T-2 下帧前景 mask 预测 / T-3 未来框辅助检测 /
    T-4 CPC 对比 / T-6 多步 overshoot**。mask 目标免疫「回归到均值」
    （82% 公共模态）；T-3 让 prior-rolled 特征直接过检测头对 t+1 GT 算
    检测损失（最强任务对齐）；T-4 InfoNCE 判别式抗多解。
    来源：idea bank §4、prediction_line_plan M9/M15。状态：未执行
    （bank 日志为空）。注意：bank 冻结于 10-25，早于 §209；T 类被
    「prior=当前帧再编码器」证据削弱但未逐条证伪；T-3 显存 +~15%、
    辅助梯度压垮主损失；禁止只换单步绝对 future 目标（§15.4）。
15. **压力变体族：P-1 连续段丢弃 / P-2 空间 patch 丢 / P-4 反课程 /
    P-5 软丢弃**。段丢弃 forcing h≥2 rollout 逼真多步动力学；patch 遮挡
    =空间预测；p 0.5→0.15 反课程。已执行的只有逐帧 Bernoulli drop
    （§160 FAIL），该族整体降权。来源：idea bank §3。
    触发：two_step 轴显著大于 next_frame 轴为 P-1 验证。
    风险：P-2/P-3 需上游分模态 BEV，实现重。
16. **prior 结构/优化族：X-1 prior 组独立 lr（config-only）/ X-2 检测
    梯度隔离 / S-1 冻结-蒸馏两阶段 / S-3 预测门控混合 / S-7 EMA 靶后验**。
    paramwise_cfg 对 prior/transition/predictor 加 3×/0.3× lr；stop-grad
    检测损失回答「检测梯度对 prior 是老师还是噪声」；S-1 与本文 §1
    两阶段想法同族（合并看待，S-1 是对 prior 侧的版本）。
    来源：idea bank §5/§6（X-2=主队列 M14）。触发：X-1 零成本 config；
    S-1 kill=BN 漂移毁 AP；S-3 kill=g 全饱和。
    风险：§208.8 教训——跨 BPTT 移植辅助支路必先验梯度活跃性。
17. **时序信用分配阶梯：BPTT2/3 → 流式 TBPTT（状态跨 step 携带）→
    4 帧全监督（+EXP-68）**。BPTT 曲线只有 0/1 两点，2 是未测第三点
    （预期负但消融表需要）；真流式 TBPTT 与 4 帧全监督从未立项；
    EXP-68=h 状态跨 iteration 携带的最小安全子集。
    来源：todo §104.32、BN-14 EXP-52/68、idea bank S-10。
    触发：仅当 SGCB 阶段 1 显示「信息在但梯度到不了」时启用。
    风险：BPTT1 已负（§151）；改时序语义须 100-iter 冒烟+val reset
    口径两写；显存爆。

## 4.3 D 组：结构/数据/协议级（大工程，条件触发）

12. **G2 速度辅助头 + 运动补偿精修（+G5 时序特征给尺寸头）**。头加 2 维
    (vx,vy)，GT 用序列相邻帧同目标位移（免费监督）；推理时 −v·Δt 补偿或
    作回归输入。G5：尺寸 embedding 里采 h_t 特征。「时序信息有用」最硬的
    可检验形式；G1 已被 SGCB 路线实质实现（勿重复）。
    来源：geometry plan §1 G 簇。风险：TJ4D 无 ego pose，须审核误配率；
    对象未来监督须可靠对应。
18. **输入/模态鲁棒族：EXP-57 radar 点丢弃 p=0.2 / EXP-58 相机历史帧丢
    p=0.25 / EXP-59 非对称模态窗口 / EXP-60 BEV 通道 dropout / D-1
    stride 1/2 混采**。输入级 drop 与 drop-pred 正交，打低雷达支持
    strata；模态冗余从未测（相机历史只取 1/3 省 ~40% 前向）；通道
    dropout 对症 85.6% 公共模。来源：BN-14 §12.8.5、idea bank §7。
    触发：EXP-66 载体×stride-2 交叉臂为「最激进载体」，双正才启动。
    风险：改数据层须防与 §107 探针口径冲突。
20. **EMA hook（EXP-43/H1）+ BN-recal 收尾（BN-13 C-1）**。训练内 EMA
    （0.999）治逐轮 ±1-2 波动，与事后 SWA 不同相问题免疫；SWA 裸平均
    已负（§161），SWA×BN-recal 组合未跑。
    来源：BN-13、geometry H1。触发：并入下一个全新 run 挂 hook。
    风险：EMA 预期不涨 AP 只降方差；跨 epoch 相位问题（§157 峰值搬家）。
22. **corrected 家族结构复测：EXP-51 hidden_dim 128→64（+EXP-70
    Truck×3 anchor 复测）**。legacy 硬规律「N3 配 hdim64」从未在新代码
    验证，而 corrected 基线恰是 N3+hdim128——若迁移成立主线基线本身
    还有 ~1 点空间。来源：BN-14 §12.8.3。
    触发：24e 单变量；与 §151「Truck 对结构改动最敏感 +5.05」呼应。
    风险：单点超参卡须单独预注册；每周同类 ≤1 张。
23. **工程提速族：workers 2→4 / evaluation.interval 1→2 / burn-in 帧跳
    decoder/output_proj/KL（2.4%）/ 同样本 4→1 backbone 合并（3-8%）/
    7 帧 clip 复用（2.29× 上限）**。全部已核账未执行；burn-in 跳过
    零风险；backbone 合并是「唯一未否掉的结构性收益」。
    来源：todo 训练效率 1/2/3、BN-14 T-1/T-2/T-3。
    风险：合并/复用改 BN 数值须逐位或 AP 等价验收；7 帧 clip 属协议变更。
24. **全文近邻与独立确认协议（五篇近邻全文 + scene-disjoint dev/confirm
    划分 + VoD 第二数据集）**。CRT-Fusion/RCBEVDet++/CVFusion/
    Sparse4D-Radar/SGDet3D++ 仅摘要级核验；同一 val 上百次自适应选择
    有选择偏差，需冻结设计后整段 scene 隔离确认集。
    来源：paper_reset §3/§4/§8、todo。触发：DL-0 之前/并行。
    风险：「待验证假设，不是已证明的新颖性」；历史帧不得跨分区。
25. **条件立项：对象几何 belief（reset §7 证据契约）**。先在 train 内
    scene-disjoint 分层量化 raw/final coverage 与 z/h/yaw 残差；概率
    必要性=控制常量方差/温度校准/fixed-noise 后 held-out 仍降 NLL；
    最小实现=对象级 state/update/consumer。
    来源：paper_reset §7、todo。触发：仅当 DL-0/独立任务 probe 显示
    概率条件增益。风险：机制与 AP 双门不过不叠新模块；
    不重复失败 ridge carrier（§200）。
26. **结构方向 3/6/7 + 方向 5 对象中心 RSSM（完整版）**。方向3 联合
    depth-height/局部 sparse 3D 表示；方向6 雷达点-局部区域层级编码
    重写早期聚合；方向7 对象/几何蒸馏（需强 teacher，条件后置）；
    方向5 对象 birth/关联/局部 posterior/直接读出（有工程验证但被
    §203 B2 安全门阻断/§206 无对照）。来源：todo 结构级候选池、
    rssm_architecture_options_20261013（老文档，注意时效）。
    风险：不一次堆七项；方向 7 严禁 val/test 泄漏；无 ego pose 假定。
27. **运动注入方案二/三/四：光流引导可学习运动场 / 双尺度对齐残差
    信号 / 多帧 BEV 差分+方向分解**。三套完整设计（架构改动+检查清单）
    已写；只有方案一（Doppler action）被执行且判负（§176/§178）。
    来源：motion_injection_proposals_20261028。风险：训练初期 feat
    差分无意义（encoder 未收敛）；方案四与 §70.6 已否的差分重建前提
    有类比风险，注意。

---

# 5. Ped 弱类路线：anchor 几何之后改什么（2026-11-09 讨论收敛）

> 目标口径修正（用户定调）：**不管 Ped strict，主攻 Ped loose**。量级依据：
> Overall_3D_moderate 里 Ped strict +1 仅贡献 ~+0.1（当前 ≈0 无杠杆），
> Ped loose +5 贡献 ~+0.6——loose 是 Ped 唯一有 Overall 杠杆的口径。
> ⚠️ 与 bufpred run 的弱类黄旗（ep6-7 Ped loose 25.7→15.9）联动：任何
> Ped 臂等 ep8/ep12 判定后再立项。

## 5.1 先立墓碑：直接改 anchor 几何已四种全败

| 方案 | 结果 |
|---|---|
| Ped×3 anchor（head-v2 Run 10） | loose +0.67，strict 噪声带 0.08-0.42 |
| Ped 7D refine（§29.8，detach+零初始化） | 失败 |
| Ped CenterHead + 0.16m 高分辨率 BEV（§31-39） | 失败 |
| 尺寸先验 / 有界残差 / IoU bug 修复 | 失败 |

head-v2 主线 Overall +2.66 的归因是 Car/Cyc/Truck loose（共享头标定），
**Ped×3 本身贡献 ≈0**——head-v2 的成功不背书「给 Ped 动 anchor」。

## 5.2 双假设与阶梯（顺序执行，1 的结果决定 2/3 做不做）

- **A（信息上限）**：4 波束雷达 ~15 点/行人、0.32m 格 2×2.5 格/行人——数据里
  没有 0.25m 精度的 w 信息；strict 随 GT 尺寸单调（§29.6）是佐证；SGCB NLL
  精修下 Ped strict 仍 0.08 是弱证据。
- **B（表征上限）**：信息在，编码丢——yaw bin+残差、w 裸 SmoothL1 读不出
  亚格细节。

1. **零训练核查（先行，~1 天）**：现成 checkpoint，Ped 样本按雷达点数/BEV
   支持度分桶 × w/yaw 误差分布。强相关 → A 坐实，Ped strict 降权、论文如实
   报告；不相关 → B 有戏，进 2/3。
2. **表征改造（B 的最小实现，代码量小，Ped-only 单变量）**：yaw bin+残差 →
   sin/cos 连续回归（对症 33% >0.9rad）；w/l 裸 delta → log-size 编码
   （行人/Truck 尺寸方差同治）。
3. **2D→3D 证据注入（唯一未碰信息源，loose 主攻形态）**：Ped loose 的门是
   **打分/召回**不是框质量（center 74% 已 ≤0.35m；§131 raw→topK 丢 1551 GT
   但 topK 预算 ±0.03 ⇒ 候选在、分不够）。图像 2D 分支 Ped 2D 43-56，把
   2D 框宽度/长宽比/2D 证据作为 Ped cls score 的辅助监督或 ROI 特征注入
   ——这同时是「输入图像分辨率臂（480×640→960×1280）」通向 3D 指标的
   传导路径。工程量中等；与 2 正交可叠。

## 5.3 head-v2 整包臂 vs 孤立 anchor 操作（2026-11-09 补，两层效应必须分开）

- **整包 +2.7~2.9**（旧栈实测）：Ped×3 + anchor_class_mapping + IoU-proxy
  标定信号三件同上；Run 10 三 seed best 40.88 vs Run 9 37.94 = +2.94
  （峰值口径 +2.66）。逐类拆解：增益走 Car/Cyc/Truck loose（共享头标定
  机制），Ped anchor 部分自身 ≈0。
- **孤立 anchor 操作（末期扫描唯一能做的）**：Ped×3 单独 loose +0.67 /
  Truck×3 单独 −1.2 净损——先验 ~0，且低于单 seed 可判定阈值。
- **结论**：head-v2 的 +2.9 属于标定捆绑，不背书孤立 anchor 调整；但它
  给了**整包臂**真实期望值——把「多 anchor + mapping + IoU-proxy 标定」
  作为当前官方 parity 线的单变量 bundle 臂（config-only 为主）排入
  ep12 后矩阵。成本：4→6 slots 预训练头失配（头重训）+ SGCB mode
  table/refiner 通道 28→42 接线冒烟（新组合从未同跑）。风险：旧线增益
  换栈缩水（Q-only 先例）；IoU-proxy 组件在当前线需先确认与 use_iou_branch
  的对应关系（该分支现配置禁用、且 §171 完整 integration 有 NOT RETAINED
  前科——标定组件的形态须按 detached/受控口径重审，不得直接端到端开）。

## 5.4 状态

想法阶段。1 为零训练只读核查，可先行；2/3 与 5.3 整包臂实施前单独 prereg。
