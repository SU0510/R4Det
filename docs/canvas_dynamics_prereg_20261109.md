# 预注册：CanvasDynamics 附加画布（v1 SGCB 栈，三卡 18e）（2026-11-09）

> 本文档在启动前冻结。跑前不改动任何验收门。M3-M6 条款（用户 2026-11-09 定稿）
> 已合入，含评审修正 4 处（本文件 §3 标注）。

## 1. 问题与假设

predictor 线三次 AP 不兑现（§208 死梯度 / §180 平衡包 / §210 bufpred −3.2~−3.6
vs 指定对照）。诊断链：z 与观测 100% 同形状、82% 公共模态、密集全分辨率状态
承载外观。**H1**：把 predictor 的载体从全分辨率密集图搬到 stride-2 低分辨率
画布（128ch@108×124，观测 1/4），配固定低通写回 + 精度锚定当帧的 ctx 注入，
predictor 的机制与 AP 可以在不动 SGCB v1 增益的前提下重新立足。**H2**：附加
式（画布零初始化、初始恒等于 SGCB v1 栈）保证下界不劣化。

## 2. 变量边界（多变量声明，非单变量消融）

- 相对主线 mask_v2（44.2573/45.0920@ep13，三卡）：变① SGCB(v1) 加入
  ② 画布模块加入。
- 相对 SGCB 单卡观测（46.3990/47.5247@ep9）：变① 协议单卡→三卡 ② 画布加入。
- **run 内自分离**（本预注册的主归因仪器）：画布是零初始化附加模块——
  同 checkpoint **canvas-off eval**（g 置零 + canvas_ctx 置零，画布路径
  恒等关闭）给出「SGCB-v1 三卡」对照数，无需额外 run；canvas-on/off 配对
  + ctx shuffle 配对（§104.37 仪器）在 ep8/ep12 执行。
- 正/负结果均不能单变量归因；归因顺序：先画布内探针，再 on/off 配对，
  最后跨 run。

## 3. 设计冻结（含 M1-M6 全部条款与评审修正）

**载体**：画布 h_c/z_c = 128ch @ 108×124（stride-2；54×62 stride-4 留作后续臂）。
**附加式**：现役 MotionAligned dense 路径（主写回 output_proj(z)+feat、SGCB
ctx h/z、主线 KL）一位不动；画布并行其上。

1. **观测摘要**：obs_summary = ConvStride2(e_t.detach())（256→128）；梯度止于
   conv 输入，encoder/backbone 从画布侧收到梯度恒 0。
2. **状态演化（obs-blind）**：h_c^pre = CanvasCell(align_canvas(z_c^{t-1}),
   h_c^{t-1})；align offset 仅来自历史画布状态，**禁止 feat_t 条件**。
3. **同化**：z_c^t ~ posterior(cat[h_c^pre, obs_summary])（主线 KL 形式原样
   搬到画布维度：per-element free_nats=1.0、kl_scale ramp 共享、min/init_std
   同主线）；h_c^post = CanvasCell(obs_summary, h_c^pre)（复用 ConvGRUCell，
   观测摘要作输入）。
4. **predictor（M3 + 修正）**：输入 = cat[h_c^pre, mu_p(h_c^pre)]（256ch→128ch
   输出）；**目标 = 当帧画布残差** r_c^t = obs_summary_t − align_canvas
   (obs_summary_t)（detach）。索引钉死：预测对象 = **即将到来的评分帧**，
   输入不得含该帧观测（可含其之前全部）→ 同帧评分，无跨帧 buffer。
   keep_pred_grad 沿用 checkpoint 机制（末 burn-in 帧，复用 e_aligned 槽位
   惯例）。泄漏清单入 prereg 附页；**硬单测** test_predictor_blind_to_
   current_obs：扰动 feat_t → predictor 输出不变 ≤1e-6（BN 冻结 eval）。
   状态演化路径的 obs-blind 单列断言（offset 场不含 feat_t 条件）。
5. **写回（M4 + 修正）**：out = feat + g ⊙ up_bilinear(lowpass_fixed
   (z_c^post))；固定 depthwise 高斯核 ~9×9 register_buffer（先低通后上采，
   保证 band-limited——措辞修正：这是频带保证，非"防混叠"）；可学习仅
   g∈R^128 零初始化（初始恒零 = 初始对主输出零贡献，恒等先例：align 零
   初始化）。修正：g 为标量门，结构上**不可能**注入高频，频谱监测降为
   文档性；梯度条款修正：加法节点向 feat 传检测梯度是主路径本身，
   **禁止 detach feat**；写回计算内部不含 feat 输入，天然不回传；z/g
   不得 detach。
6. **SGCB 注入（M5）**：set_sgcb_ctx 增加 canvas_ctx = h_c^post.detach()；
   v1 头 trunk in_dim 769→897（=256+256+256+1+128，L124 公式核验）；
   no_grad 采样纪律、Δ_bias⊕Δ_cand 等 v1 约定零改动；canvas_ctx 缺席时
   头行为与现役**逐位一致**（单测 T8）。
7. **invalid 语义（M6 + 修正）**：invalid 帧画布状态不更新；**全 invalid
   序列显式跳过写回**（修正：z 由带 bias 的 prior_mu 采样，h₀=0 ⇒ z≠0，
   "零内容恒零"论证不成立——已核验 prior_mu 为默认 bias Conv2d）；单测
   断言全 invalid 时输出恒等 feat 且有限。
8. **速度包（语义不变项逐条声明）**：LACA gc（已启）anomaly off、numba
   eval（已启）、workers=4（已启）、**find_unused_parameters=False**（冒烟
   验证全参数每 iter 有梯度；失败则回退 True 并记录 DDP 税增量）、
   evaluation.interval=2 + checkpoint interval=2 + max_keep_ckpts=8
   （奇数 epoch 无 val/权重——Run 10 ep11 坑的已知代价，写进结算口径）。
   不做：burn-in 跳过、backbone 合并、7 帧 clip、任何 BN 动语义。
9. **协议**：bs2×GA2×3GPU（有效 batch 12）、18e cosine、seed0、
   deterministic、keep_pred_grad 机制沿用；显存门 22100 MiB（回归检测）。

## 4. 运行验收门（冻结）

1. **KL 稳态门（画布）**：kl_raw 平台带、clamped ≥90%、std 不饱和。
2. **权重活性门**：ep2 vs ep4 画布侧（predictor/prior/transition/写回 g）
   非逐位变化；dense 侧同查（应同步移动）。
3. **机制门（主判）**：画布版 §107 冻结探针 ep8/ep12——next-frame canvas
   残差 cal_gap > 0 且 win > 0.5（persistence = 上一帧画布残差，同分辨率
   同式）。探针可独立于训练进度在 ep8 先跑。
4. **AP 门**：ep12 Overall_3D_moderate ≥ 43.53（主线 −1.0 floor）；
   **canvas-off eval 同点单列**（SGCB-v1 三卡首测数，填补 §207 只剩单卡
   口径的空白）。
5. **机制-AP 关联门**：ep12 canvas-on/off 配对差与 ctx shuffle 配对差
   ——on−off 显著 >0 且 shuffle 掉幅显著 = 画布有实活；on−off ≈0 =
   free-rider，如实记档（M5 修正：shuffle 为纯信息主仪器，on/off 只作
   OOD 辅助）。
6. **pred 收敛形态**：canvas 残差 pred_loss 单调下降至平台；残差目标幅值
   小于全分辨率绝对目标，预期终值显著低于 bufpred 的 0.052，判读以门 3
   探针为准不以 loss 单判。

## 5. 统一口径与对照

- 主窗口 ep12-16（n=5）区间均值 + 全轮峰值(+epoch) + best saved；奇数
  epoch 无 val（速度包），窗口内全为偶数 epoch，口径自洽。
- 对照：主线 mask_v2（协议同、无 SGCB/画布）；SGCB 单卡观测（46.3990/
  47.5247@ep9，协议不同单列）；bufpred（判负）；**canvas-off（同 ckpt，
  SGCB-v1 三卡首测）**。
- 单 seed 观测 run。

## 6. 停止条件

- ep12 AP floor（43.53）击穿 → STOP + 门 3 探针归因；
- std 饱和 / kl_raw 趋零 / clamped<90% 持续 → 形态病归因；
- OOM 超出冒烟门 22100 + 升级梯（画布输入 detach → stride-4 → bs 调整）
  不可解 → STOP；
- 门 3 探针两次（ep8/ep12）PRIOR_BELOW_PERSISTENCE → prediction 载体假设
  判负，如实归档（不影响 SGCB 增益，画布可作 ctx-only 保留评估）。

## 7. 启动前硬门

- [ ] CPU 全套单测通过（T1 blind / T2 零 g 恒等 / T3 频带 / T4 梯度范围
      encoder=0 / T5 invalid 跳写回 / T6 KL 形式 / T7 eval 有限 / T8 ctx
      缺席逐位一致）。
- [ ] DDP 3 卡 2-iter 冒烟：stat_pred_loss 非零、无 NaN/OOM、显存 ≤22100、
      find_unused=False 可行性结论。
- [ ] 契约检查：CanvasDynamicsRSSMFusion / canvas 128@108×124 / free_nats
      1.0 / pred_weight 1.0 / publish canvas_ctx / SGCBAnchor3DHead(v1) /
      N3 BPTT0 / 18e / bs2×GA2 / interval=2 / 无 beta_dyn。

---

## 8. 启动前修订 1（2026-11-09 实现验收裁决，不改动任何验收门）

实现代理交付后主线程裁决三事（CPU 8/8 复验通过后冻结）：

1. **写回源改为 `h_c^post`**（§3.5 修正）：M4 公式字面的 `z_canvas` 与
   M3 的消费者声明（"供**写回**和 SGCB 上下文消费"）矛盾，按 M3 取
   h^post。依据：(a) 否则 BPTT0 下 `cell_assim` 无任何图内消费者、
   **永久冻结在随机初始化**，ctx 注入退化为随机投影，M5 目的落空；
   (b) 全部画布参数获得图内梯度，`find_unused_parameters=False` 恢复
   可行（冒烟最终确认）；(c) 冻结量不变（g∈R^128 零初始化恒等、固定核、
   band-limited）。`z_c^post` 保留 KL 支路——T4 在 kl_scale=0 隔离下
   posterior 路径梯度恰为 0 是本裁决的预期后果，真实 run 由 kl ramp
   训练。通道映射沿用实现的通道组共享 shim（k → k, k+128，零新增参数）。
2. **当前帧图内评分接受**（§3.4 澄清）：keep_pred_grad 帧 checkpoint
   评分 + 当前帧 in-graph 评分 + 无图 burn-in 帧评分恒 0。BPTT0 丢弃
   burn-in 帧损失、冒烟门要求 stat_pred_loss 非零、门 2/6 要求活性，
   三者共同推出当前帧必须图内评分——与 M3 同帧语义一致，非偏离。
3. **T4 结构断言更新**：cell_assim 必须有梯度（>0）；posterior 路径在
   kl_scale=0 隔离下 ==0（记录性）。

另记：worktree 在实现中途出现外部分支操作（`codex/cbm-20261109` 自
4436b85 分出，reflog 可查），主线程已核实两分支现同指 c251b51、无改写
无删除，canvas 提交完整落在两分支上；发射前保持同步。
