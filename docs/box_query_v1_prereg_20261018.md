# Box-query v1：实施预登记与训练前运行手册（2026-10-18）

## 0. 边界、假设与不能宣称的内容

承接 `box_query_geometry_design_20261018.md` 与训练记录 §114。
本次交付是**显式对象几何观测器的完整实现、可执行预登记和训练前检查**，不自动开启正式训练。
CPU 检查不冒充真实 CUDA 冒烟；没有新 val 时，不能给本方案填写任何 AP。
运行事实/检查报告统一见训练记录 §115 与 `box_query_v1_checks_20261018.json`。

- **H1（核心）**：Car/Truck 的部分 BEV→3D 缺口来自被高度压缩的观测路径；用显式框重读 lifting 前图像与原始 radar，能学到可泛化的中心高度/尺寸修正。
- **H2（必要对照）**：若效果只来自框先验或 BEV，BEV-only 应能解释主要收益；原始模态的贡献必须在四臂对照中体现，不能凭 attention 图证明。
- **H3（可部署性）**：固定输出 slot、xy/yaw、class/score，仅改 Car/Truck 的 z/w/l/h，能在不牺牲 Ped/Cyc 的条件下获得明显净 AP。
- **非目标**：不改 prior/KL、RSSM/BPTT/N4、时序关联、一级检测分类/NMS；不用 OCGR-trained coarse，不恢复旧 2D RPN，不新增 ego pose/timestamp 假设。
- **创新边界**：这是几何观测/AP 验证阶段，不是已完成对象级 RSSM 创新。复用 RSSM-BEV 不自动构成新的 RSSM Method；后续仍须验证预测/观测更新的独立机制。

## 1. 不可静默漂移的参考

机器协议：`me_rssm/box_query/experiment_v1.json`。输入与关键实现 SHA256 封存于该文件；
改变被封存文件会使旧 evidence/cache/gate/resume 失效，需新协议与新目录，不能偷偷复用旧门禁。
这保护关键实现，不等于完整操作系统/所有第三方依赖的环境快照。本次未改依赖。

| 项目 | 固定值 |
|---|---|
| Source | `gpmsf_formal24e_armA_dense_bptt1_seed0/epoch_16.pth`，配置用同目录实际保存的 resolved snapshot |
| 历史 source 主指标 | 静态 D_ep16 = **42.1124**；完整 val 回放需误差 ≤0.0002 |
| 历史 source 摘要 | D_ep12–16 五轮均值 **41.2327**；全轮峰值 **42.1124 @D_ep16**；best saved 同点 |
| source tensor digest | `f270d086cd363ae663cb9a9740353d6f0d82243038b93b5ef85b2a7e650a7225` |
| 类别顺序 | Pedestrian=0、Cyclist=1、Car=2、Truck=3 |
| Source 候选 | 原检测器 post-NMS 的全部原 slot，最多300；不按 GT 筛选、不额外阈值、不重排 |
| 主部署方式 | `geometry`，固定 score；`quality` 原框/新框选择只作次级分析，不成为隐蔽主榜 |
| 随机种子 | reader/split seed=20261018；不是 detector seed0 的新独立复现 |
| 运行环境 | 现有 Python3.8.20、Torch2.0.1+cu118、MMCV1.7.1；不升级 |

Source 参数与所有 source 子模块始终冻结/eval，包括 BN。观察源数据时 root `self.training=False` 且 `no_grad`，
不是仅 detach 某个 tensor。不会向 proposal 生成传 GT。当前帧监督仅来自 `[B][-1]`，历史 GT 不进入 reader loss。

CLI 必须在导入 Box3D/dataset 之前启用 `training_old_version.use_old_version()`，并检查实际导入类的常量。
正式配置名为 **`me_rssm/configs/TJ4D-box_query_v1.py`**：文件名前缀使 `train_vod.py` 正确选择 TJ4D eval/dataset 文件，
不能随手改名为不含 TJ4D 的配置而跳过初始化。两个 eval 文件与两个 TJ4D/Kitti dataset 文件均按 SHA 锁定；eval 保持 numba-jit 版。
原 checkpoint 中3个不再 persistent 的几何常量，只有与当前 configured buffer **逐位相等**才允许剔除；其它 source mismatch 全部拒绝。

## 2. 数据与时间历史契约

固定索引：`docs/box_query_v1_split_20261018.json`。

- 原 train **5706**，原 val **2040**，image_idx 无交集。
- 按排序后 image_idx 的最大连续段分组，共 **34** 组；这是邻接组 proxy，**未核验物理 scene identity**。
- SHA256(seed:first:last) 对组排序后固定27组 fit=**4340**、7组 calibration=**1366**；calibration 不进 optimizer。
- 快速筛选每组等距取16帧，固定 **screen-fit=432 / screen-calibration=112**，不按 GT/AP 挑选。
  类别覆盖计数只作诊断，不能据此反复改 split。
- `BoxQuerySequenceSubset` 包装完整 parent dataset 后选**原索引**；绝不先裁剪 `data_infos` 再拼 N4。
  原 dataset 仍保留5706帧和原邻接有效性语义，跨组不拼历史。
- train annotations 上使用 source 的 deterministic val pipeline、`test_mode=True`；无 RepeatDataset、无 GT proposal、无随机 BDA。
  图像增强后的投影矩阵由 source 显式导出；每个导出/验证样本检查当前 pipeline GT 与原 annotation 坐标一致。
- radar 原始 load_dim8 / use_dim `[0,1,2,3,5]`，实际5列。取当前帧经过既有 range filter 的原始点，不用 pillar 均值代替 z。

## 3. 已固定的模型/目标/优化

新 reader **645,086参数**，dim128，4头，3层 decoder，FFN2×。四臂是同一初始化副本、同主干/解码器；
关闭模态分支会减少生效参数和计算量，因此不是严格 FLOPs 相等的模态因果实验，不夸称“完全同有效容量”。

1. 每个 query 携带 bottom-centre 7D box、score、类别；使用显式 bottom↔centre z codec。
2. 每层按当前框重新取证：9点 RSSM-BEV、27点三高度/三尺度 image FPN（P2/P3/P4），
   image 采样点有 ±0.15 框尺度的可学习 offset；固定网格范围为 ±0.6。
3. 原始 radar 采用框相关 XY 范围1.5×，最近最多32点；**不按初始框 z 裁点**，保留相对 XYZ、原始其它属性的 sign-log1p 和密度。
   无点/不可见图像允许 null 回退，不把 radar 支持当作候选存在前提。
4. 每层零初始化4D residual；总更新是 `tanh(sum(delta))*[1,.7,.7,.7]`，
   分别对应归一化中心 dz（以原 h 为单位）与 log(w/l/h)；边界约束作用于**总量**，不是每层可累计突破。
   xy/yaw 固定，改变 h 时保持所预测中心 z 的含义，不混用 bottom-z。
5. 几何匹配：同类 BEV IoU≥0.15；decoded centre/logdims SmoothL1，3层等权监督，当前存在的 Car/Truck 类均值等权。
   没有匹配 GT 的候选不强行回归到背景；这仍可能泛化出有害修正，必须看净 AP，不能假定无损。
6. quality 是**真实 rotated 3D IoU**，不是旧 xy-centerness；original/refined 用同一个质量观测器、相同深度。
   背景 target=0；两者 BCE 均值×0.5。质量观测器读取 detached refined geometry，防直接迎合质量预测器改框。
   共享编码器仍受 quality 训练影响，不把 detach 说成两个头完全解耦。
7. 主模式直接几何更新；次模式仅在 `q_new > q_old + 0` 时选新框，保留原 score。
   Ped/Cyc boxes/scores/labels、目标类 xy/yaw、所有 slot/order/count 保持不变；**不再执行 NMS、全局 topK 或 max_num 裁剪**。
8. AdamW lr3e-4、weight_decay0.01、grad clip10、16 reader epoch、cosine min_lr_ratio0.1、无 warmup/AMP、每轮保存。
   正式在线配置 batch=1/GPU、workers=2，唯一可训练部分为 reader；KL scheduler 不再调 source。

几何 CPU IoU 已与独立 Shapely polygon/垂直交集核对；真实 GPU 冒烟还必须核对 CPU/CUDA IoU。
投影使用增强后一致矩阵、pixel-centre/align_corners=False，检查 behind-camera/out-of-view mask；BEV H=y、W=x。

## 4. 分阶段流程与停止条件

### G0：固定 source 的真实效应空间（未运行不能填通过）

完整 val2040 source prediction dump → 原候选/原 score 的 z、z+h、z+h+dims、**bounded z+h+dims** 属性 oracle。
后者使用与 reader 完全一致的总更新边界。GT匹配为同类 BEV 贪心近邻，只有 paired 3D IoU 不变差才替换。
完整 source AP 回放须复现42.1124；**bounded oracle 的 Overall 增益须≥2.0**，否则不放行当前 recipe。

Oracle 用 GT，不可部署；这个贪心构造也不是严格 AP 数学上界。G0 是预算筛选规则：失败不证明所有 box-query 路线永远无效，
通过也不证明图像/radar 能学到这些修正。`oracle --cpu-only` 只能产生诊断框，不能满足 AP gate。

### G1：低存储、四臂可学习性 screen

- 四臂固定 `bev / image / radar / both`；同一批原 proposals、同一初始化、同一 shuffle、同一优化步数。
- 仅导出544帧完整网格/points；每次仍按更新框重采样，**不缓存固定位置的 pooled token**。
- fit432、calibration112，16个 **S_ep**；每轮保存两类 loss，calibration 不反传。
- 只在 **S_ep12–16** 跑完整 val：每帧 source 只前向一次，供四臂/两种读出共用。
  前11轮 AP 是未测/null，不补0、不虚构全程 val。baseline 固定 score/slot，逐轮检查 source AP 和 source digest。
- features 缓存 FP16，geometry/points/projection FP32；online val 对 BEV/FPN 作同样 half→float roundtrip。
  因而 screen/cache 与正式全在线 FP32 是不同 precision/data regime，不能拼曲线。
- 每轮记录完整 official81项指标（测过的轮次）、全部四类、geometry/quality 两种模式，
  以及 GT-best-IoU proxy 的净修复/损失、near-fail、radar pts0/1–9/10+、距离分层。
  proxy不是官方按 score 一对一匹配的 TP/FN，不拿 proxy 数量代替 AP。
- 主要继续标准：`both/geometry` 的 S_ep12–16 等权均值比固定 source **≥+2.0 Overall**，Car/Truck 均不降、Ped/Cyc 不变；
  即 Car+Truck 净增合计至少8AP（Overall四类等权）。若只出现类别互补或 quality 临时救场，不宣告主目标通过。
- 同时看相对 BEV-only 的模态贡献、fit/calibration gap 和真实 val 的净损失；不能用训练 loss 降/内部 IoU 升替代部署收益。
- 这是固定小样本筛选，并且看过 val 来做方向判断；**不是正式全数据结果、独立测试或多 seed 证明**。
  若不达效应目标，先分析信息/匹配/学习性/候选限制，不在 val 上重复搜 margin/层数/阈值，不直接开长训赌峰值。

### G2：有正证据后才进入正式全数据 reader 阶段

`TJ4D-box_query_v1.py` 提供完整 fit4340、source 冻结的在线 FP32 路线，16个 **R_ep**，每轮完整 val/保存。
保留框架原始逐 epoch JSON/log/全部类和 BEV/3D指标；不能只提交两个摘要。
缓存全 train+val 的 `fit-cache` 路线也实现，但当前磁盘不适合它；不能为了缓存删已有实验。
正式在线配置主要记录 geometry 部署，quality/分层诊断属于单独固定 checkpoint 的分析，不能顶替主曲线。

**G0+真实 smoke 只是“技术可启动门”，不是 G1 成功证据。** 此次不自动进入 G1/G2；
正式阶段还需要人工核对 screen 原始证据，不能因为有 launch_gate.json 就默认准许长训。
第二 source checkpoint/独立实验的迁移与新 RSSM 创新验证仍是后续任务，不在本次冒充完成。

## 5. 资源与失败/恢复契约

- 限物理 GPU5/6/7；入口要求 memory≤1024MiB 且 util≤5%。占用即退出，无排队、无抢占、无 kill。
- 全量7746帧 FPN/BEV 预计约310GB，当前 /data 约59GiB，不能全缓存。
  544帧预计约22GB，另保留12GiB磁盘余量。精确估计由首帧 shard 决定；超过请求预算/运行中碰保留线就失败退出。
- cache 每 shard 和 manifest 均 SHA 校验；不允许 pilot 伪装 full，核对原始 index/sample_id/顺序；不把整个 val特征加载进 RAM。
- 已存在 export/fit 目录默认拒绝覆盖。fit 只允许显式 `--resume`；cache/screen 恢复校验 plan/source/manifest/arm，
  保存 reader/optimizer/epoch/RNG；在线正式 checkpoint 用 runner.meta 封存 plan hash并逐位核对恢复 reader、source digest。
- resume 若回退到尚未保存的 val 之前，会归档原始 curve，而不是删掉已经记录的峰值；
  横向均值仍按一个 epoch一份规范曲线，全轮峰值包含归档的所有已测 val，best saved 只取当前实际权重对应项。
- CLI 在本次创建/显式续训的目录失败时写 FAILED/非ready receipt，不产新的成功 FINISHED；拒绝覆盖的旧 cache不被写入失败文件。旧状态在显式续训时归档；FINISHED 的 `exit_ok` 与 `effect_gate_passed` 分开，完成16轮不等于效应通过。
- G0/real smoke evidence 绑定同一 plan哈希与文件SHA，缺 evidence、CPU冒充GPU、source漂移、anomaly ON、窗口空间不足均拒绝 gate。
  正式 hook 另核对 source架构/读出/训练split/optimizer/seed等，允许合法 reader resume，拒绝换源或缺失 reader状态。

### CPU回归的线程口径

CLI显式使用4个Torch CPU线程；CPU生产形状检查会记录实际线程数。现有 GP-MSF 的 strict `torch.equal` chunk测试
在2线程可出现约1e-7–1e-6差异，1线程通过（详见§115只读复核）。本次不改 GP-MSF、chunk或旧断言；
新增测试会恢复自己的CPU线程/RNG状态，完整旧回归以 `OMP_NUM_THREADS=1 MKL_NUM_THREADS=1` 独立/合跑。
不能拿这项CPU数值敏感性证明AP一定不受影响；真实source GPU AP回放门仍不可省。

## 6. 可执行命令（本节不是已执行日志）

命令均在仓库根目录运行；下面用既有 r4det 环境。GPU命令只在5/6/7确实空闲后执行。

```bash
# 纯CPU检查；CUDA可见性只是旧registry构造要求，全部模型/张量仍在CPU。
rtk proxy env CUDA_VISIBLE_DEVICES=5 PYTHONWARNINGS=ignore OMP_NUM_THREADS=2 \
  /home/lurui/envs/miniforge3/envs/r4det/bin/python tools/box_query.py \
  preflight --build-source --production-shapes --out /data/lurui/work_dirs/box_query_v1_preflight/source_cpu.json

# 准备流程：guard -> CPU -> real-data 3步 smoke -> full val prediction -> oracle -> gate。
# 不启动 screen 或正式训练。OUT必须新建；busy卡连输出目录也不创建。
rtk proxy bash tools/prepare_box_query_v1.sh 5 /data/lurui/work_dirs/box_query_v1_prepare

# G0通过后，才手动准备小规模完整网格缓存。
rtk proxy /home/lurui/envs/miniforge3/envs/r4det/bin/python tools/box_query.py \
  export --gpu 5 --split train --kind features --screen-sample \
  --out /data/lurui/work_dirs/box_query_v1_screen_cache

# 手动开启四臂筛选（本次不执行）。
rtk proxy /home/lurui/envs/miniforge3/envs/r4det/bin/python tools/box_query.py \
  fit-screen --gpu 5 --screen-cache /data/lurui/work_dirs/box_query_v1_screen_cache \
  --gate /data/lurui/work_dirs/box_query_v1_prepare/launch_gate.json \
  --out /data/lurui/work_dirs/box_query_v1_screen
# 续训只加 --resume <同目录/screen_epoch_N.pth>；不能 load_from 冒充 resume。
```

正式配置默认查 `/data/lurui/work_dirs/box_query_v1/launch_gate.json`。G1证据人工通过后，才可复制技术门并启动。
**以下命令也是将来用的运行说明，本次不执行**；不要省 `--seed 20261018 --deterministic`，训练入口的默认 seed 是0。
启动前再次检查空闲卡；实际长期训练仍需监控有限loss/grad和完整val/落盘。

```bash
rtk proxy mkdir -p /data/lurui/work_dirs/box_query_v1
rtk proxy cp /data/lurui/work_dirs/box_query_v1_prepare/launch_gate.json /data/lurui/work_dirs/box_query_v1/launch_gate.json
rtk proxy /home/lurui/envs/miniforge3/envs/r4det/bin/python -c "import runpy; runpy.run_path(tools/box_query.py)[gpu_guard](5)"
rtk proxy env CUDA_VISIBLE_DEVICES=5 NUMBA_CUDA_FORCE_PTX_VERSION=82 WANDB_MODE=disabled \
  OMP_NUM_THREADS=2 /home/lurui/envs/miniforge3/envs/r4det/bin/python tools/train_vod_runtime.py \
  --config me_rssm/configs/TJ4D-box_query_v1.py --gpus 1 --seed 20261018 --deterministic \
  --detect-anomaly off --work-dir /data/lurui/work_dirs/box_query_v1
```

先用单卡明确 reader 路径；若改为多卡，需另记 world_size/每轮 optimizer更新数/耗时，不能混为同预算结果。
不能使用 autoscale-lr 绕过冻结优化配方。不得占用正在训练的GPU，或把这个手册当自动队列。

## 7. 统一结果记录

本实现任务无训练/新 val，**区间均值：不适用；全轮峰值：不适用；best saved：不适用**。
未来任何阶段都同时报告：

1. 默认12–16五轮**等权**均值，写 `S_ep` 或 `R_ep`、实际跨度、n；不完整不能写n=5。
2. 所有实际有 val 的轮次的最高单点，写 **值+epoch**；screen只测12–16，应明确没有前11轮val。
3. best saved单列，权重缺失不删除全轮峰值。
4. 保留完整逐轮/逐类曲线、全部窗口逐项均值、运行配置/事实/中断恢复、几何及空点/距离归因。

固定 D_ep16 是**一份静态成对参考**，不能复制五次冒充五个独立观测；R/S窗口也不能当作原detector D窗口的同龄、同训练预算对照。
显著涨点目标不是已经验证的结果；通过实现和CPU检查不能承诺+2AP。


## 8. GT过滤兼容修订与准备阶段并行（2026-10-18；非研究配方变更）

§118发现原始ann保留Other/-1，而既有LoadAnnotations3D合法过滤-1。
本修订只调整新增导出/验证检查：按loader的`labels != -1`得到预期boxes/labels，
保留原atol2e-6/rtol0、顺序/类别/数量约束；record内仍存未过滤原ann，官方eval完整GT/ignore语义不变。
不得删掉含Other的整帧，也不得通过放宽容差放行真实坐标错误。
新增CPU `audit-gt --split all`：逐一执行train5706/val2040的真实当前帧pipeline，
不构造source、不做GPU计算，不裁剪N4父dataset；在昂贵source导出前通过全量数据契约检查。
审计不是AP，单独记录CPU-only/full coverage/非目标框统计。

新增封存既有`mmdet3d/datasets/pipelines/loading.py`（23个实现文件），
确保依赖的合法过滤语义不可静默漂移。新plan哈希由实际文件计算；
旧plan/smoke/cache/gate均不可跨版本复用，旧失败目录保留。
不变更source权重、reader、split、seed、loss、optimizer、修正边界或G0/G1阈值。

准备脚本现在先CPU preflight+全量GT audit，然后可将真实smoke与val导出分别放在GPU6/GPU5并行；
两个进程均成功后才继续oracle/gate；任一失败不接缓存或screen。
`tools/run_box_query_v1_screen.sh 5 <新目录> 6` 启用该调度；省略第三参数仍单卡顺序执行。
GPU7可空闲保留，不为了填满三卡增加实验臂/改变DDP或优化更新数。
其余anomaly-off、numba-jit、544帧缓存与共享source验证提速不变。
本修订记录不是已经完成的GPU/AP证据，实际通过状态以新目录回执为准。
