# R4Det 项目核心目标（全局提醒）

## 项目定位

把 **RSSM**（Dreamer 风格的确定性 + 随机隐状态时序模型）融入车载
radar-camera 3D 感知模型 **R4Det**，在 baseline 之上做真实的机制级研究。

## 两个核心目标（缺一不可）

1. **学术创新点足够**：形成可写进论文的机制级贡献，Method / Ablation / Analysis
   三处都有实打实的内容；不靠堆模块、不靠单纯调参凑工作量。
2. **3D moderate 准确率大幅提升**：主指标
   `pts_bbox/KITTI/Overall_3D_moderate`，对照当前 mainline 基线。

最终交付：一篇质量足够好的论文。

## 实验与结论规范（2026-11-25）

1. **统一评价口径**：主指标为 `pts_bbox/KITTI/Overall_3D_moderate`。
   - **Peak-3 Mean 是唯一主判据**：全部 val epoch 中取 top-3 等权均值，同值取 epoch 靠后者；必须同时写均值和 3 个 epoch 号。臂间排名、机制归因以它为准。
   - **Best Val 是论文数字**：写最大单点值 + epoch。
   - **ep12–16 均值/中位数只作稳定性体检**，不参与排名；窗口不完整时写实际跨度和样本数，mean/median 明显分叉时归因离群 epoch。
   - 不再使用 `best saved` 作为记录或排名口径；权重复现以用户多次运行取最好为准；预登记决策门仍按发射前规则执行。
2. **可比性先于结论**：只有**同物理卡集合且同训练协议**的 run 才能形成干净单变量结论。同协议至少核对 world、有效 batch、`seq_len`、BPTT、epoch horizon、lr/scheduler、初始化/resume lineage 和 deterministic。目录 `gpu1*` 是三卡槽位名，不是物理卡号，归属查 §239/launch。跨卡或跨协议只能作混杂参照并就地标注（格式见 §239），不能归因模块效果；归属未知时不作严格对比，同卡同协议无需标注。
3. **证据可追溯**：每个性能结论同时保留配置与唯一变量、运行事实、完整逐 epoch 曲线、窗口逐项均值、逐类别拆解、动力学/误差诊断、机制归因、结论与下一步。关键证据必须回查原始日志/receipt；`docs/training_runs_full.md` 数据基本准确，但旧结论不保证正确。
4. **机制研究纪律**：网络改动先说明对应创新点、hypothesis 和 ablation；负结果必须做机制级归因，优先用只读探针定位根因。涉及训练目标、模块收益或 AP 因果归因时，探针只能诊断且须先验证探针本身有效，最终判据必须同协议匹配训练。机制未验证前不叠加超参搜索。
5. **记录与归档**：训练、探针、验证、归因等实际实验完成后更新 `docs/training_runs_full.md`，并同步标记 `docs/todo.md`。清理只允许删除 `*.pth/*.ckpt`，且先写 manifest；训练日志、`launch*.log`、nohup、runtime_receipts、逐 epoch 曲线和 `docs/evidence/` 一律保留，日志是补算口径的唯一原始来源。

## 训练启动与续跑规范（2026-11-26）

1. **所有正式训练必须使用保护性启动**：使用 systemd user service（持久化 unit 或 `systemd-run --user` 等效方式）托管，禁止把 Bash `&`、`nohup`、`setsid` 或 Qoder 等AGENT软件的 remote-worker 直接作为正式训练的唯一启动方式。`nohup`/`setsid` 只能隔离终端信号，不能隔离 Qoder 的 cgroup 与临时目录清理。
2. **训练进程必须脱离交互会话和 Agent cgroup**：启动前确认 `loginctl show-user lurui -p Linger` 为 `yes`；若为 `no`，先执行 `loginctl enable-linger lurui`。启动后 `/proc/<MainPID>/cgroup` 必须位于 `user@1001.service/app.slice/` 或等效的 user-service cgroup，不能位于 Qoder worker cgroup。
3. **unit 必须显式固化运行环境**：至少包含绝对路径 `WorkingDirectory`、配置、`work-dir`、resume checkpoint、日志路径；用物理 GPU UUID 设置 `CUDA_VISIBLE_DEVICES`；设置稳定的 `TMPDIR`（如 `/tmp` 或 `/data/lurui/tmp`），禁止依赖 Qoder remote-worker 临时目录作为 DataLoader IPC 资源目录。
4. **必须配置有界自动续跑**：`Restart=on-failure`、`RestartSec=30`，并设置 `StartLimitIntervalSec` 与 `StartLimitBurst`，避免无限重启掩盖持续性错误。正常完成的训练不得被自动重复拉起。
5. **启动后必须验收**：核对 unit 的 `ActiveState/SubState` 与 `MainPID`、runtime receipt 为 `running`、物理 GPU UUID 正确、日志出现首个有限训练迭代；保留 `systemctl --user status <unit>`、`/proc/<MainPID>/cgroup` 和 receipt 证据。验收通过后才能报告“保护性启动成功”。
6. **训练期不得因关闭软件而中断**：Qoder/Zcode/Codex/OMP/ClaudeCode/SSH 等只负责观察和读取证据，不是训练进程的父生命周期。监控可以随 Qoder 关闭而消失，但训练 unit 必须继续运行。
7. **所有正式训练必须带 `--deterministic --seed 0`**。
8. **一次性探针/脚本必须先 smoke（单 batch 或 CPU 侧）验证，再全量执行**（2026-11-30 成文）。
9. **源码快照目录必须处理 `.git` 后才能使用**（2026-11-30 成文，背景见 §261.4）：为开新训练复制既有源码目录时，拷贝产生的 `.git` 指针文件必须立即处理——要么用 `git worktree add` 正规注册独立元数据，要么删除/改名该指针使其脱离版本控制。禁止原样保留指向其它目录 worktree 元数据的指针：那会使多个磁盘共享同一 index/HEAD，任何 git 操作都会把别的执行盘卷进来（已发生：laca/sgcbq/officialized_bundle 三盘共一 index）。
10. **源码快照/执行目录内 git 一律只读**（2026-11-30 成文）：`/data/lurui/source/r4det_*` 等快照目录是训练执行盘，禁止在其中执行 `git add/commit/checkout/stash/reset` 等写操作；版本控制只在 workspace 主仓进行。需快照执行盘真态时，用临时索引 plumbing（`GIT_INDEX_FILE` + `write-tree`/`commit-tree`，挂到 `snapshot/*` 分支）或把文件拷回主仓后再 commit。执行树真态以 `snapshot/*` 分支为准（laca=`4a30e03`、sgcbq=`c12d0e4`）；提交后必须用 `git diff HEAD` 验空确认提交内容与磁盘一致。
11. **新训练用"主仓定稿 → 纯拷贝快照 → 快照无 git"流程，禁用 `git worktree`**（2026-12-01 成文，§264.8 清理后）：① 代码在主仓改完并 commit（必要则打 tag）；② `cp -a`（排除 `.git`）生成 `/data/lurui/source/r4det_<标签>_<日期>/` 纯目录快照，训练记录写明"快照 = 主仓 commit `<SHA>` 拷贝"；③ 保护性 unit 的 `WorkingDirectory` 指向快照盘。历史快照树原地冻结、树内 git 命令失效属预期（取证走主仓 plumbing）。训练中途改代码：主仓 commit → 同步文件到快照盘 → 训练记录记一行同步内容，重启/resume 后生效。④（2026-12-11 增补，背景：快照落后主线坑三犯，最近一次 = 46370a4 守卫修复未进 fwnats01 快照）**切割快照的最后一步必须写 `git rev-parse HEAD > <快照>/SNAPSHOT_BASE`**；⑤ **发射脚本必须调用 `tools/require_snapshot_fresh.sh <快照>`**：快照基之后主线在 `me_rssm/ mmdet3d/` 有新 commit 即 abort——重切快照或逐条 `--allow-stale <sha>` 豁免（豁免须记入训练记录），git 报错同样 abort 不许当 fresh 放行；fw 家族修复 commit 后应立即同步到所有活跃快照盘并记录（resume 后生效）。
12. **探针/批量 dump 脚本必须限制 CPU 线程，多进程并行前先算核账**（2026-12-01 成文，背景见 §259 探针追补）：① 启动时设 `OMP_NUM_THREADS≤4`（或代码内 `torch.set_num_threads(4)`）——PyTorch 默认让每进程抢一半机器核做 CPU 线程池，多进程叠加即超额订阅；② 已在跑的进程不能改 OMP 环境变量，但可用 `taskset -pc <核段> <pid>` 热限核（主进程+全部 dataloader workers 一起钉，可逆、无状态损伤）——2026-12-01 实测：7 探针进程把 128 核打到 load 351、吞吐互相踩踏"越加越慢"，`taskset` 钉 32 核后吞吐 +80~150%；③ 判据：GPU 利用率低而 load 高、加进程反而整体变慢 = CPU 超额订阅信号，先查线程账再谈加卡。
13. **部署忠实复现三则**（2026-12-01 成文，背景：DPx 缓存 dump 4080 帧崩溃返工 ~1.9h）：① **凡复现部署内部量（候选/NMS 输入/评分），必须在同设备同算子下逐位复现**——跨设备（如搬 CPU）重算只许用于诊断，不得进入逐位契约；本类坑已三犯（cuDNN kernel 口径、eval kernel 敏感性、CPU 重算 topk ULP 翻边界）；② 多阶段 launcher 必须 FailFast（`set -e`/`&&`），上游失败不得静默进下游；自动链/等待器的完成条件必须锚**整条流水线的 launcher pid**，不得锚单阶段进程；③ 卡位指派前先 grep 记录中的禁触/坏卡标注（nvidia-smi 只能证明空闲，不能证明可用）——folklore 不核对即使用，返工成本自负。
14. **Git 单一推送出口**（2026-12-05 成文，背景：多会话双 checkout 并行推送致 97/307 分叉，已 merge 收口）：① 所有会话只在 workspace 主仓提交并推送；其它 checkout/克隆一律只读，禁止向远端推分支；② 每次推送前必须 `git fetch`——分叉当场解，不攒；合并只允许 merge，**禁止 force-push/历史重写**；③ 向 `docs/training_runs_full.md` 追加新节前先查文件尾部最大 § 号（多会话并发追加有撞号前科：两条线各写了一套 §264.6）；④ 工作分支统一，不为单次任务新开长期分支。

15. **显存/OOM 修复优先速度：先用 activation checkpointing，不用分配器三项**（2026-12-24 成文，背景见 §392）：
   - 24GB 卡出现 OOM 或显存余量不足时，速度优先的默认修复是给占激活的大模块加 activation checkpointing（例如 mask head、BEVFormer encoder 逐层 checkpoint；必须保持 RNG/BN running stats 语义不变，不改变参数或 state_dict 兼容性），从根源降低激活峰值。
   - 速度优先时禁止用 `PYTORCH_CUDA_ALLOC_CONF` 的 `garbage_collection_threshold`、`max_split_size_mb`，也不要启用 `RSSM_EMPTY_CACHE_EVERY` 作为修复手段；这三项有速度代价，且只处理分配器碎片/缓存，不降低激活峰值。仅当 activation checkpointing 已评估仍无法容纳时，先报告并取得用户明确同意，才可记录显存/速度对照和原因后作为兜底。
   - GPU 选择必须用物理 UUID（`CUDA_VISIBLE_DEVICES=GPU-...`），禁止用 index。

## 关键入口

- 完整训练记录与统一记录口径：`docs/training_runs_full.md`
- 待办与方法探索主线：`docs/todo.md`
- 文献库/代码库（`docs/lit/`）：仅在用户明确要求使用这两个库时读取并加载到上下文。

## 汇报时区规范（2026-11-10）

- 服务器时区为 UTC（`timedatectl` 确认），但**所有面向用户的汇报（时间点、ETA、val 出数时间）一律按 UTC+8 换算后汇报**。查日志得到的原始时间戳是 UTC，报告前 +8 小时，避免用户误读。

## 子智能体调度规则（2026-11-04）

- **大任务派发后结束当前主线程回合**：交给子智能体的较大任务，一次性派发清楚后简短告知用户，立即结束当前回复，等待子智能体完成通知或用户要求审阅后再继续；不调用 `wait_agent` 轮询（包括反复长等待），不查询状态或日志维持会话，不在等待期间重复派发、催问或制造无必要调用。这里结束的是当前回合，不是关闭、取消子智能体或终止其后台任务。

- **先规划，后派发**：主智能体先确定目标、方案、边界、依赖、文件归属和验收标准；负责核心推理、架构决策和最终验收。读文件、资料整理、实现、测试等耗时工作交给子智能体。
- **默认一个代理完成一块完整任务**：一次性提供上下文、约束、交付物、测试要求和停止条件；不把连续工作拆成大量零碎调用，不在方案未定时先开多个代理。
- **并发上限不是目标**：只有独立任务确需并行才增加代理。全任务（含嵌套代理）同时最多两个 `deepseek-flash-ustc`、两个 `deepseek-flash-ustc-lhy`，总计最多四个；不得通过额外同型号代理补足另一型号配额。型号不可用时如实说明，不虚构调用或擅自换成高成本模型。
- **耐心等待，禁止频繁轮询**：DeepSeek 偶尔较慢不代表卡死。优先等待完成通知；确实阻塞主线时才使用长等待，不反复查询状态、日志或催问进度，不因响应慢重复派发同一任务。
- **执行中保持任务稳定**：不频繁补发指令、改方向、打断或重复搜索。只有用户变更需求、关键新证据推翻方案，或安全/正确性阻塞时才调整；问题与修改要求合并一次发送。
- **验收集中一次完成**：子智能体返回修改文件、关键证据、测试结果和未解决风险；主智能体集中检查关键逻辑与验收条件，不重做代理已完成的全量阅读和测试。发现明确问题后一次反馈，修复后仅复验受影响范围。
- **控制请求与 token**：等待期间只做不重叠的必要工作；没有必要工作就等待，不为保持忙碌制造调用。结束后及时关闭不再需要的代理，避免占用并发名额。
