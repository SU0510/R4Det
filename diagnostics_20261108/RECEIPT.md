# R4Det LACA+SGCB run 只读归因探针 — 运行 receipt

- 日期：2026-11-08（UTC 时间戳见下）
- 快照：`/data/lurui/source/r4det_laca_sgcb_20261105`（git 基线 2a90473，零改动；本诊断全部新增文件位于 `diagnostics_20261108/`）
- checkpoint：`/data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth`（只读）
- GPU 约束：仅 GPU4。`nvidia-smi --query-gpu=index,memory.used` 记录：
  - 开始前（08:33Z 前后）：`4, 7 MiB`（GPU0-3 ≈ 22945 MiB 占用，GPU5/6/7 ≈ 23.5GB inline_pred 训练中，均未触碰）
  - on/off 臂 eval 运行中：`4, 3726 MiB` / `4, 4118 MiB`
  - probe2 运行中：`4, 4894 MiB`
  - 结束后：见文末补记
- eval 协议：`tools/test_vod.py --eval bbox --gpu-id 0 --launcher none`（项目标准协议，`CUDA_VISIBLE_DEVICES=4`）。
  - `--detect-anomaly off`：`tools/test_vod.py` 无该参数（那是 `train_vod_runtime.py` 的训练协议参数）；eval 路径从不调用 `torch.autograd.set_detect_anomaly(True)`（已 grep 验证），PyTorch 默认 anomaly=off，等价于 `--detect-anomaly off`。
  - 两臂日志均含且仅含 1 行 `USING EVAL TOOLS OF TJ4D DATASET`（探针 1 验收标记）。
  - PYTHONPATH 注记：直接 `python tools/test_vod.py` 时 `import mmdet3d` 解析到 workspace 安装版（无 `kl_hook`），必须 `PYTHONPATH=<snapshot>` 使快照 mmdet3d 优先（与训练环境一致）。

## 命令行（全部在快照根目录执行）

1. 探针 1 on 臂：
```
PYTHONPATH=/data/lurui/source/r4det_laca_sgcb_20261105 CUDA_VISIBLE_DEVICES=4 \
python tools/test_vod.py \
  --config configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py \
  --checkpoint /data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth \
  --eval bbox --gpu-id 0 --launcher none
# 启动 2026-11-08T08:37:xxZ，正常结束 exit=0（约 21 分钟，2040/2040 帧）
```
2. 探针 1 off 臂（诊断 config：max_delta_trans/size/yaw 全 0.0）：
```
SGCB_IDENTITY_CHECK=1 PYTHONPATH=/data/lurui/source/r4det_laca_sgcb_20261105 CUDA_VISIBLE_DEVICES=4 \
python tools/test_vod.py \
  --config diagnostics_20261108/TJ4D-R4Det_diag_sgcb_identity_off_20261108.py \
  --checkpoint /data/lurui/work_dirs/sgcb_laca_sgcb_12e_gpu4_20261105/epoch_16.pth \
  --eval bbox --gpu-id 0 --launcher none
# 正常结束 exit=0（约 21 分钟）。恒等自证（日志原文）：
# "2026-11-08 09:08:10,345 - mmdet - INFO - SGCB identity check (level 0, first forward):
#  max |refined - baseline bbox_pred| = 3.815e-06"
```
3. 探针 2（hook 统计 + 原始数组落盘）：
```
PYTHONPATH=... CUDA_VISIBLE_DEVICES=4 python diagnostics_20261108/probe2_gate_delta_stats.py \
  --config configs/r4det/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb.py \
  --checkpoint .../epoch_16.pth --out-dir diagnostics_20261108 \
  --raw-every 3 --raw-chunk 50
```
4. 探针 2b（keypoint 错位量化，CPU 离线）+ 探针 3（ridge）：见各自 log。

## 恒等性论证（探针 1 off 臂的合法性）

- `me_rssm/sgcb/sgcb_head.py` 核对：`delta = tanh(delta_head(hidden)) * bounds`（L262），bounds 之外**无加性项**；`refined = decoded + gate*delta`（L344）。三界全 0 ⇒ Δ≡0 ⇒ off 臂 = decode→add(0)→encode 恒等回路，gate 值无影响。唯一非严格恒等分支是 `min_refined_size` clamp（L345，仅 decoded size<0.1m 时触发，on/off 两臂共有守卫）。
- 运行时自证：`SGCB_IDENTITY_CHECK=1` 下 off 臂首帧 `max |refined − baseline bbox_pred| = 3.815e-06`（float32 decode→encode 回路噪声级，与该 run 启动冒烟的 3.815e-06 完全一致）。
- 配对对照的两臂 AP 差即 SGCB 的部署期净贡献。

## 异常与排查记录

- 第一次 on 臂启动（08:36Z）失败：`ModuleNotFoundError: mmdet3d.kl_hook`（PYTHONPATH 缺失），补 PYTHONPATH 后成功。
- 第二次尝试误加 `-I`（隔离模式忽略 PYTHONPATH）再次失败，去除后成功。
- probe2 首跑崩溃于 Ped 特征池化 `grid_sampler` 维度错误（smoke 前 8 帧无 Ped 正样本未暴露），修复 `pool_points` reshape 后重跑。
- 全部 eval 日志 `Traceback/RuntimeError/CUDA error/out of memory/AssertionError` 命中数：0。

## 产出文件清单（全部新增于 diagnostics_20261108/）

| 文件 | 说明 |
|---|---|
| `TJ4D-R4Det_diag_sgcb_identity_off_20261108.py` | off 臂诊断 config（纯配置恒等） |
| `probe1_eval_on_arm.log` / `probe1_eval_off_arm.log` | 两臂完整 eval 日志 |
| `probe1_ap_paired.json` | 两臂 81 个 pts_bbox/KITTI 指标逐键对照 |
| `probe2_gate_delta_stats.py` | 探针 2(+3) hook 脚本 |
| `probe2_gate_delta_stats.json` | 探针 2 摘要（全 2040 帧） |
| `raw_meta.npz` + `raw_frames_*.npz` | 逐帧原始数组（1/3 均匀子采样，见注） |
| `ped_probe_features.npz` | 探针 3 特征（Ped 正样本） |
| `probe2b_keypoint_misalign.py` / `probe2b_keypoint_misalign.json` | keypoint 错位量化 |
| `probe3_ped_ridge_probe.py` / `probe3_ped_ridge.json` | Ped ridge 线性探针 |
| `probe1_eval_on_arm_receipt.log` 等 | 运行 log |
| `REPORT.md` | 最终报告 |

**原始数组落盘口径注记**：`/data` 已用 96%（仅剩 26G，且为多任务共享盘）。实测 f16+压缩 ≈15MB/帧，全量 2040 帧 ≈30G 放不下。取 `--raw-every 3` 均匀子采样（每 3 帧落 1 帧 ≈ 680 帧 ≈ 10G，留 16G 余量）；**探针 2 的全部摘要统计（gate/Δ/饱和/覆盖/相关性/符号一致性）仍覆盖全部 2040 帧**，仅原始数组是 1/3 子样本，离线复核时注意。

## 补记（收口时追加）

- 探针 2 正式运行：`2026-11-08T09:52:31Z` 启动（重跑修复 pool_points 后），`2026-11-08T10:23:0xZ` 完成 exit=0，2040/2040 帧，elapsed 1868s。raw 落盘 14 个 chunk、9.4G（680/2040 帧，--raw-every 3）。
- probe2b keypoint 错位量化：CPU 离线，680 帧 × 655,672,320 keypoint/类，exit=0。
- probe2d gate×前景分桶：CPU 离线 240 帧，exit=0。
- probe2c（top-score anchor gate）未完成：eval 路径历史帧分支触发 `keep_pred_grad` 接线 TypeError，时间盒内未追；已用 probe2d 的 GT 距离分桶替代覆盖主要结论。
- 探针 3：ridge 完成（486 Ped 帧 / 5,320 记录），exit=0。
- 结束后 nvidia-smi：`4, 7 MiB`（GPU4 已完全释放；GPU0-3/5-7 未触碰）。
