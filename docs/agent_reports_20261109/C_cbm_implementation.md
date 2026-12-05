# C 报告：CandidateBeliefMemory（CBM）实现（2026-11-09）

分支 `codex/cbm-20261109`（基于 codex/official-parity-20261105）。工作区
`/data/lurui/source/r4det_laca_sgcb_20261105/`。文档交付：
`/home/lurui/workspace/R4Det/docs/cbm_prereg_20261109_DRAFT.md`（体例照
canvas prereg）+ 本报告。未跑任何 GPU 任务，未删除文件，未 commit。

## 1. 交付物与落点

| 文件 | 内容 |
|---|---|
| `me_rssm/cbm/cbm_memory.py` | `CandidateBeliefMemory`：K=256 槽位、predict→associate→correct→newborn→soft-death、detach 写入、稀疏卡片消费、`last_step_stats` 机制统计量（探针门 1 仪器） |
| `me_rssm/cbm/__init__.py` | 包导出 |
| `me_rssm/sgcb/sgcb_head.py` | 纯增量集成：`SGCBRefiner(cbm_ctx_channels=0)`、trunk 列拼接、`_anchor_chunk(cbm, cbm_proj)`、head 侧 `cbm=` 配置键 / `cbm_observe`（历史帧探针执行体）/ `_cbm_level`（评分帧更新+收集）/ `set_cbm_active`（cbm-off eval 仪器）/ `cbm_probe_frames`（'last'\|'all'） |
| `mmdet3d/models/detectors/R4Det.py` | 6 处 use_cbm 门控钩子：extract_feat(feat_or_dict=0) 数据暂存、`_cbm_observe_history_frame`（探针调度 helper）、forward_train/simple_test 样本边界 reset、3 处 reset_for_samples 配对 reset_samples、2 处历史循环探针调用 |
| `configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_cbm.py` | _base_=laca_sgcb，仅加 `pts_bbox_head.cbm` 键 + 协议/契约断言 |
| `me_rssm/cbm/test_cbm.py` | T1–T10 CPU 单测（10/10 PASS） |
| `/home/lurui/workspace/R4Det/docs/cbm_prereg_20261109_DRAFT.md` | prereg 草案 |

## 2. 对任务书/纠偏案的执行与偏差

1. **burn-in 探针（主线程纠偏案，已按此实现）**：原任务书的「每帧
   Predict→Associate→Correct」不可直接实现——检测头只在评分帧运行（R4Det.py
   事实核验）。落点：extract_feat(feat_or_dict=0) 暂存融合特征+对齐态，历史
   循环调用 `_cbm_observe_history_frame` 做 no_grad 探针 pass（父级头卷积，
   跳过 refiner/NLL/assignment/loss）。`probe_frames` 默认 **'last'**（仅帧
   N-2，记忆寿命=一次 predict→correct），'all' 为后备臂（任务书原案逐帧演
   化，每多一历史帧 +1 次头卷积）。**注意：评分帧的更新+消费在头 forward 内
   完成，探针与消费构成完整记忆闭环；「评分帧记忆必空」的死代码路径已被
   T10 集成单测钉死。**
2. **emb(128) 的实现解释**：槽位存 detach 池化源（h+z+radar_occ = 513 维），
   `emb(128)` = 消费期 `emb_proj` 活图投影。理由：写期编码器的输出只进
   detach buffer，梯度恒 0（§208 死梯度陷阱）；存源 + 消费期投影使 emb_proj
   可训练且输入恒 detach，同时满足卡片 133 维与 Linear(133→128) 冻结口径。
3. **消费范围**：卡片只写给「关联候选 anchor」（score>0.3 top-K 内被匹配
   者）；其余 anchor 卡片为全零向量（投影后 = bias，初始恒零）。依据：任务
   书「逐 anchor gather 匹配槽的……无匹配槽 → 全零向量」，匹配由 Associate
   步定义；v1 不动 cls/匹配/损失。
4. **FIFO 释义**：逐出按条件（conf<0.3 或 age>5）执行，FIFO 仅记账顺序；
   新生只入空闲槽，不做强制 FIFO 驱逐（任务书顺序：新生(4)→软死亡(5)，被
   逐槽位下一帧腾出；K=256 + age≤5 下槽位饥饿罕见）。
5. **中位数用 `torch.quantile(·, 0.5)`**（标准中位数）：torch.median 对偶
   数取下中位，会放宽新生门（T4 实测抓到）。
6. **候选恒按分数降序排序**：关联认领序与新生门提前退出都依赖分数序；仅在
   候选数 >K 时排序会留下 ≤K 时的索引序漏洞（T4 抓到）。
7. **梯度链两处修复（T2/T10 抓到，均为 §208.8 类死代码）**：① refiner
   chunk 内 cards→rows 散射必须在 no_grad 之外（值拷贝要携带 autograd 边）；
   ② `_cbm_level` 的 step_and_gather 必须在 no_grad 之外（消费收集里的
   emb_proj 是活图；包进 no_grad 则 emb_proj 永久死代码）。记忆**更新**保持
   no_grad（P2）。
8. **DDP 垫片**：`project_ctx` 附加精确零的 emb_proj 参与项（0.0×有限输出
   再 +0.0，IEEE754 恒等），空匹配 iter 也保证全部 CBM 参数在图内。
9. **ctx 按样本切片**：pool_ctx 的 grid batch 必须与 ctx map batch 一致
   （_update_sample 按样本切片后池化）；ctx=None（模块级测试）走零源兜底。
10. **池化宽度契约守卫**：池化宽 > 2·ctx_channels+1 时 raise（真实 config
    latent_dim=256=out_channels 满足；发布态更宽是配置错误，不静默截断）。
11. **config 协议修正（主线程指令）**：显式覆盖 `cumulative_iters=2`
    （laca_sgcb 的 GA6 是单卡遗产，继承即有效 batch 36 偏离）；config 内契
    约断言：SGCBAnchor3DHead + sgcb/cbm 键、rssm_bptt_steps==0 显式、
    seq_len==3、publish_aligned_states==True、samples_per_gpu==2、
    cumulative_iters==2、base 链无 cbm 键漂移。
12. **LACA 已知近似（冻结）**：评分帧头输入是 backward-projection 精炼特
    征，历史探针只见到融合特征（backward projection 仅当前帧运行）；候选分
    布偏移由 1.5m 关联门吸收，prereg §3 已声明。
13. **T9/T10（主线程补充条款）**：T9 = 零初始化下 CBM-on 头与 CBM-off 逐位
    一致（活槽非零卡片走完整投影路径）；T10 = 走真实
    `R4Det._cbm_observe_history_frame` 调度（'last' 跳帧/清暂存、N-2 探针、
    评分帧记忆非空、卡片非空、模拟训练权重下 cbm-on/off 发散）+ R4Det 钩子
    源码布线契约（探针调用 ×3、reset ×2、reset_samples 与
    reset_for_samples 逐点配对、暂存块位于 feat_or_dict==0 分支内）。

## 3. 测试输出

运行方式（与既有 probe 相同；hydra egg 坏需 `-p no:hydra_pytest`）：

```
cd /data/lurui/source/r4det_laca_sgcb_20261105
PYTHONPATH=$PWD python -m pytest me_rssm/cbm/test_cbm.py -v -p no:hydra_pytest
```

```
me_rssm/cbm/test_cbm.py::test_t1_cbm_off_is_v1 PASSED                    [ 10%]
me_rssm/cbm/test_cbm.py::test_t2_gradient_discipline PASSED              [ 20%]
me_rssm/cbm/test_cbm.py::test_t3_predict_correct_math PASSED             [ 30%]
me_rssm/cbm/test_cbm.py::test_t4_death_and_newborn_paths PASSED          [ 40%]
me_rssm/cbm/test_cbm.py::test_t5_sample_reset PASSED                     [ 50%]
me_rssm/cbm/test_cbm.py::test_t6_all_invalid_batch_identity PASSED       [ 60%]
me_rssm/cbm/test_cbm.py::test_t7_ddp_friendly_params PASSED              [ 70%]
me_rssm/cbm/test_cbm.py::test_t8_param_budget PASSED                     [ 80%]
me_rssm/cbm/test_cbm.py::test_t9_identity_at_init_with_live_slot PASSED  [ 90%]
me_rssm/cbm/test_cbm.py::test_t10_detector_frame_sequence PASSED         [100%]
======================= 10 passed, 24 warnings in 10.84s =======================
```

v1 回归（集成纯增量证明）：

```
PYTHONPATH=$PWD python -m pytest tests/test_sgcb_head.py -p no:hydra_pytest
======================= 12 passed, 25 warnings in 10.25s =======================
```

生产 dims 构建验证（config 链 → build_head）：memory 参数 82,944；trunk
in_dim 897（256+512+1+128）；card_dim 133；probe_frames='last'。

T2 附加发现（已写进 prereg）：零初始化下 emb_proj 的梯度被零 ctx_proj **权
重**在反向链中阻断（结构性一步延迟）：iter1 ctx_proj 经卡片标量列获得真实
梯度，iter2 起 emb 链解封（T2 phase-2 断言）。这不是死代码，但权重活性门
（ep2 vs ep4）会看到 emb_proj 从 ep2 后才移动——归因时注意。

## 4. 显存/速度静态估算（含探针 pass，诚实计入）

- **参数**：memory 82,944 + trunk 加宽 256×128 = 32,768 → 新增 115,712
  （≈0.44 MiB fp32 权重 + 同量级 AdamW 状态 ≈1.3 MiB）。总 <1M 断言在 T8。
- **槽位状态**（普通张量）：B×256×(7+2+513+2+1+1+1+1)×4B ≈ B×1.05 MB →
  B=2 时 ≈2.1 MB 常驻；样本边界 reset 后惰性重分配。
- **探针 pass（每历史帧，no_grad）**：父级头 = conv_cls(256→32ch@248×216)
  + conv_reg(256→56ch) + decode。估算 FLOPs ≈ 2×(256×88×248×216) ≈
  2.4 GFLOPs/帧 → 按实测 SGCB 头单次 <10 ms 量级；'last' 模式每 iter 恰 1
  次（t=N-2），'all' 模式每 iter 2 次。相对 backbone+LACA 主路径（百 ms
  级）可忽略；**真实开销待 GPU 冒烟实测**（prereg 启动门含此项）。
- **消费路径（评分帧）**：每 chunk (2×4096×133) 卡片散射 + ctx_proj
  (133→128) ≈ 2×4096×133×128 ≈ 139 MFLOPs/chunk × 53 chunk ≈ 7.4 GFLOPs
  （<评分帧头卷积量级）；emb_proj 每帧一次 256×513×128 ≈ 16.8 MFLOPs +
  DDP 垫片单行 65k MFLOPs 可忽略。
- **关联/更新（CPU 侧 python 循环）**：每样本 ≤256 候选 × (256 槽 argmin)
  ≈ 65k 距离 + 新生循环 ≤256 步；B=2 每帧 <5 ms 量级（CPU 实测 10 测试共
  10.8 s，含大量头构建）。GPU 上可忽略。
- **激活增量**：trunk 输入 769→897（+16.7%宽）× 全锚点 chunk 暂存
  （2×4096×897×4B ≈ 29 MB/chunk，与现役 769 宽的差 ≈ +5 MB/chunk 峰值）；
  卡片 rows 每 chunk 2×4096×133×4B ≈ 4.4 MB 瞬态。总体相对 bufpred 22.5 GB
  稳态可忽略。

## 5. find_unused_parameters 结论（T7 正式结论）

- **CBM 全部新增参数在每个训练 iter 都有前向参与**：ctx_proj 每 chunk 必跑
  （空匹配 iter 吃全零行）；emb_proj 经消费收集 + `project_ctx` 精确零 DDP
  垫片每 chunk 在图内（T7 空记忆场景断言 grad not None）。
- **结论：find_unused_parameters=False 对 CBM 可行**。但 base config 继承
  历史 `find_unused_parameters=True`（official parity 原值），本次不改——
  CBM 不引入任何额外 DDP 税；是否关闭 True 留给主线程在冒烟期统一决定
  （canvas prereg 速度包先例）。

## 6. 未决风险

1. **探针 pass 的真实耗时**：静态估算可忽略，但未实测；GPU 冒烟计入
   （prereg 启动门）。
2. **候选分布偏移（LACA 近似）**：历史探针特征 vs 评分帧 LACA 精炼特征的
   系统性差异未量化；关联门 1.5m 的吸收能力由 prereg 门 1 探针检验。
3. **零初始化一步延迟**：emb_proj 梯度从 iter2 起非零（T2 发现）；若
   ctx_proj 学习过慢，emb_proj 长期准死——门 2 权重活性检查需分别看两个投
   影层。
4. **新生门与早期训练**：conv_cls bias 初始化 −4.59 → 早期 score>0.3 候选
   极少 → 记忆常空 → 消费列≈bias（恒零贡献）；机制自然晚启动，但归因时
   要区分「晚启动」与「死代码」（冒烟期发散断言 + 门 1 探针双保险）。
5. **门 1 探针脚本与 'dvc' 臂未实现**：prereg 已冻结口径/定义，实现入启动
   前硬门（本任务只写代码与文档，未越界实现）。
6. **槽位状态不进 checkpoint**：评估续跑时记忆从零重建（每样本本就 reset，
   无跨样本状态），无实际影响；记录在此防误读。

## 7. 未做/留给主线程

- DDP 3 卡 2-iter 冒烟（GPU）、启动门两项实现（探针脚本 + dvc 臂）、prereg
  定稿冻结、commit。
