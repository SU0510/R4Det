# SGDet3D 与 R4Det 官方代码数据流审计（2026-11-04）

## 0. 审计口径

本次比较分成两个完全不同的口径：

1. **官方 main 对官方 main**
   - SGDet3D：`SU0510/SGDet3D@6afaf45ffc51b6b6d8b6d42682c81122e0284b77`
     （2026-09-19，远端 main）。
   - R4Det：`SU0510/R4Det@9418d11949f41e802b583d99e69c825387082094`
     （2026-05-30，远端 main）。
2. **当前研究分支相对 R4Det 官方 main**
   - 当前分支：`codex/q-quality-screen@4915113a0c1eaa4b6bf09bc2922068141e943442`
   - 相对 `origin/main`：**0 behind / 904 ahead**。

因此，不能把当前分支的 AP 直接写成“SGDet3D 与其共用代码的公平对照”。当前分支不仅加入了 RSSM、object-BEV 等研究内容，也修过多处数据流和评估器实现。

审计方法：

- 对关键文件做去掉 docstring、注释和格式后的 Python AST/方法级比较；
- 对配置逐项读值，而不是只比较文件文本；
- 对真实 TJ4D 点云文件检查元素数和 8 维布局；
- 只把“两边都有、且语义不同”的内容列为官方差异；
- 把当前分支后来修复的内容单列，避免归因错误。

---

## 1. “大分辨率”在本项目中的含义

仓库中没有正式变量叫“大分辨率”。项目文档主要使用“高分辨率”，且至少有三个容易混淆的分辨率轴。

### 1.1 最主要的历史含义：Ped-only 高分辨率 BEV

这是本项目里最常说的“高分辨率”：

- 全局 BEV：`voxel_size=[0.32, 0.32, 6.0]`；
- 全局范围：`[0, -39.68, -4, 69.12, 39.68, 2]`；
- 全局网格：x=216，y=248（约 `0.32 m`）；
- Ped 高分辨率支线：
  - `voxel_size` 的 BEV 两维为 `0.16 m`；
  - 横向裁剪为 `y in [-20, 20]`；
  - 网格为 `432 x 250`；
  - 约 108,000 个 cell，是原 `216 x 248 = 53,568` 的约 2 倍面积。

证据：

- `docs/training_runs_full.md:3798-3806`
- `docs/training_runs_full.md:4146-4160`
- `configs/r4det/TJ4D-R4Det_ped_highres_centerhead_3x2x2_3e_raw.py:15-22`
- 同配置 `:94-96`，以及 `:127-135` 的 `PedHighresBranch`

这不是“把输入图片变大”，也不是当前主线。第 38 节的 Ped-only `0.16 m` 高分辨率支线已经过门控并未通过，不能把它说成当前 RSSM 主线的有效模块。

### 1.2 图像分辨率

当前检测和预训练配置不是同一个图像尺寸：

- 检测：`480 x 640`；
- 预训练：`768 x 1024`；
- 某些注释里出现的 `960 x 1280` 只是可选值，不是当前生效配置。

证据：

- SG 检测：`projects/SGDet3D/configs/TJ4D-SGDet3D_det3d_2x4_12e.py:53-60`
- R4 检测：`configs/r4det/TJ4D-R4Det_det3d_2x4_12e.py:53-60`
- SG 预训练：`projects/SGDet3D/configs/TJ4D-SGDet3D_pretrain_2x4_12e.py:53-60`
- R4 预训练：`configs/r4det/TJ4D-R4Det_pretrain_2x4_12e.py:53-60`

### 1.3 RSSM 的高分辨率读出

另一个严格不同的概念是 latent spatial readout：当前有实验的 `z_proj` 是 `16 x 16`，再上采样到 `216 x 248`；文档中所谓“更高分辨率读出”是后续假设，不是已经生效的输入/BEV 分辨率。

证据：`docs/todo.md:1218`。

**结论：**如果上下文是在讲 Ped 支线，“大分辨率”应展开为 **0.16 m Ped-only 高分辨率 BEV**；如果是在讲输入图像，则应明确写 **检测 480x640 / 预训练 768x1024**；两者不能混用。

---

## 2. 官方仓库中高度一致的共用部分

以下比较均为两个官方 main：

| 数据流环节 | 结论 | 证据 |
|---|---|---|
| ResNet-50 + FPN | 两边检测配置相同 | 两边 `TJ4D-*_det3d_2x4_12e.py` 的 `img_backbone/img_neck` |
| RadarPillarFeatureNet | 生效的 `__init__/forward` 语义相同 | 两边 pillar encoder |
| SECOND / SECONDFPN | 方法级一致 | `mmdet3d/models/backbones/second.py`、`necks/second_fpn.py` |
| PointPillarsScatter 主 batch 路径 | `forward_batch` 实现一致 | 两边 `middle_encoders/pillar_scatter.py` |
| FRPN | 5/5 共用方法一致 | 两边 `BEV_FRPN.py` |
| ViewTransformerLSS | 7/7 方法一致 | 两边 `ViewTransformerLSS.py` |
| Cross_Modal_Fusion | 14/14 方法一致 | 两边 `BEVCross_modal_attention.py` |
| GeometryDepth 核心 forward / depth target / KL / BCE | 共用路径一致 | 两边 `GeometryDepth_Net.py` |
| Anchor3DHead 基础编码/解码主路径 | 大部分相同，详见 §3.4 | 两边 `anchor3d_head.py` |
| TJ4D 点云字段 | 都是 8 维，配置均使用 `load_dim=8, use_dim=[0,1,2,3,5]` | 两边检测配置 `:364` / `:503` |
| 检测图像尺寸 | 都是 `480x640` | 两边检测配置 `:53-60` |
| TJ4D AP evaluator | 官方两边 19/19 共用函数完全一致 | 两边 `TJ4D-eval.py` |
| 坐标转换与 KITTI 导出主体 | 相同，包括旧的导出 yaw hack | 两边 `TJ4DDataset.convert_valid_bboxes` |
| TJ4D difficulty converter | 官方两边语义相同，未满足 hard 时都赋 `2` | 两边 `kitti_data_utils_TJ4D.py:468-510` |

**判断：共享主体不是被重写了。**真正需要警惕的是 R4 的时序/2D/额外监督包装，以及几个官方差异和两边共同继承的旧缺陷。

---

## 3. 官方共用内容中的真实差异

### 3.1 LiDAR depth 的 TJ4D 维度：高优先级

SG 官方：

- `projects/SGDet3D/mmdet3d_plugin/datasets/pipelines/lidar2depth.py:48-67`
- TJ4D 分支仍写 `reshape(-1, 4)`。

R4 官方：

- `mmdet3d/datasets/pipelines/lidar2depth.py:48-67`
- TJ4D 分支写 `reshape(-1, 8)`。

真实数据检查：

```text
/data/TJ4D/training/velodyne_reduced/000040.bin: 76960 bytes = 19240 float32 = 2405 x 8
/data/TJ4D/training/velodyne_reduced/030151.bin: 22432 bytes = 5608 float32 = 701 x 8
/data/TJ4D/training/velodyne_reduced/070051.bin: 52928 bytes = 13232 float32 = 1654 x 8
```

将 `000040.bin` 按 8 列读取，前三行如下：

```text
[[  5.6163,  -4.4365,  -1.1781,  -9.1774,   7.2535,  16.25,  38.3062,  11.8465],
 [  7.4307,  -3.9624,   1.3673, -10.3061,   8.5314,   7.27,  28.0691, -10.4260],
 [  8.2327,  -4.2991,  -1.8322, -10.3588,   9.4666,   4.44,  27.5738,  12.5465]]
```

配置本身也明确按 8 维读取。SG 的 `.reshape(-1, 4)` 会把一条 8 维点拆成两条伪 4 维点，后续 `[:, :3]` 取到的第 2 条伪点并不是原始点的 xyz。这不是格式偏好，而是会直接污染 `CreateDepthFromLiDAR` 的实际数据错误。

R4 官方在这一项是正确的；SG 官方这一项与其自身 `load_dim=8` 配置不一致。

### 3.2 radar depth 的额外文件写入：中优先级

R4 官方 `mmdet3d/datasets/pipelines/radar2depth.py:34-35` 每个样本执行：

```python
np.save('lidar2img.npy', lidar2img)
np.save('pts_hom.npy', pts_hom)
```

SG 官方没有这两个副作用。它们不改变深度算法，但会：

- 每样本产生额外磁盘 I/O；
- 多 worker 时写同一个 cwd 文件，存在竞争；
- 污染工作目录或造成不可预测的残留。

同一差异里还有 `depth`、`pts_hom_T` 等未使用局部量；只有 `np.save` 是有实际副作用的。

### 3.3 无效类别 `-1` 的过滤语义

SG：

- `mmdet3d/datasets/pipelines/loading.py:624-652`
- `LoadAnnotations3D.__call__` 在加载 3D label 后直接结束，不删除 `-1`。

R4 官方：

- `mmdet3d/datasets/pipelines/loading.py:1079-1092`
- 删除 `gt_labels_3d == -1` 的对象，但当时只同步过滤
  `gt_labels_3d/gt_bboxes_3d/gt_bboxes/gt_labels`；
- 过滤发生在 `with_mask_3d` / semantic seg 加载之前，后续字段仍有对齐风险。

当前研究分支把过滤移到所有 per-object 字段加载完之后，并覆盖 `gt_masks`、`attr_labels`、`centers_2d/centers2d`、`depths`：

- `mmdet3d/datasets/pipelines/loading.py:1182-1199`

这不是“官方 R4 已经完整修好”的问题，而是当前分支的后续修复。

### 3.4 Anchor3DHead 的可观察差异

官方 main 的主检测配置都使用四类模板：

```text
Ped: [0.6, 0.8, 1.69]
Cyc: [0.78, 1.77, 1.60]
Car: [1.84, 4.56, 1.70]
Truck: [2.66, 10.76, 3.47]
rotations: [0, 1.57]
```

证据：SG 官方检测配置 `:294-302`，R4 官方检测配置 `:376-384`（两边模板实际相同）。

但官方 R4 和 SG 的 `Anchor3DHead.__init__` 默认值有一个低影响差异：

- SG 默认 size 是 `[[1.6, 3.9, 1.56]]`；
- R4 默认 size 是 `[[3.9, 1.6, 1.56]]`。

主配置显式传入四类 size，所以主训练不使用这个默认值；如果另写一个没有显式 `sizes` 的配置，默认值会产生不同的 xy 语义。

R4 官方 `loss()` 还多了一个可选的 `bev_semantic_mask` 通道，并把 `gt_bboxes` 显式搬到目标 device；无 mask 时，常规四类 anchor 的核心分配/编码逻辑仍沿用同一套函数。当前分支则进一步改成六类 anchor（三个 Ped size + Cyc/Car/Truck），见 §4.2。

还有一个官方 R4 的潜在潜伏 bug：

- `mmdet3d/models/dense_heads/train_mixins.py:234-250`
- `anchor_target_3d_single` 的 else 分支把 `bev_semantic_mask` 作为位置参数传给了 `anchor_target_single_assigner`；
- 但该函数签名没有 `bev_semantic_mask`。
- 主配置使用 `assigner_per_size=True`，通常走列表分支，因此主线未触发；但换成单 assigner 配置会 TypeError。
- 当前分支已改为 keyword 参数并补上签名：`mmdet3d/models/dense_heads/train_mixins.py:242-246,289-296`。

### 3.5 image augmentation：共享几何有旧缺陷，R4 额外支持 depth/mask

SG 使用旧 `ImageAug3D`，R4 使用 `ImageAug3D2`，R4 的额外功能是：

- `my_gt_depth` 的 nearest 重采样；
- `gt_masks` 的 nearest 变换；
- `scale_factor` 输出。

两个官方实现共同的几何逻辑仍然相同：

```python
resize_dims = (int(W * resize), int(H * resize))
...
post_rot *= resize
```

证据：

- SG `ImageAug3D.py:55,68,90`
- R4 `ImageAug3D.py:55,68,90`
- R4 `ImageAug3D2.py` 的 `img_transform` 同样使用标量 `resize`

当 `int(W*r)/W` 与 `int(H*r)/H` 不相同时，真实像素缩放是两个不同的 x/y 比例，但 `post_rot` 使用同一个标量，可能造成亚像素标定误差。

当前分支的主检测和预训练配置都使用 `ImageAug3D2`；当前 `ImageAug3D2.py:100-109` 已改为使用实际 `resize_dims[0]/source_w` 和 `resize_dims[1]/source_h`。旧 `ImageAug3D.py` 仍保留旧写法，但当前主配置不再使用它。

### 3.6 BEV augmentation：官方两边相同，且共同继承矩阵转置缺陷

SG 和 R4 官方都在 `GlobalRotScaleTransFlipAll.__call__` 中写：

```python
lidar_augs[:3, :3] = results['pcd_flip_xy'][:3,:3] @ (
    results['pcd_rotation'][:3,:3] * results['pcd_scale_factor'])
```

证据：

- SG `BEVAug3D.py:64-70`
- R4 `BEVAug3D.py:65-71`

两边变换顺序有一个无关紧要的 `transformation_3d_flow` 初始化位置差异，但点、框、矩阵的实际变换语义相同；共同缺少 `pcd_rotation` 转置。

当前分支已改为：

```python
results['pcd_rotation'][:3,:3].T
```

见 `mmdet3d/datasets/pipelines/BEVAug3D.py:66-74`。这条测试由 `tests/test_dataflow_contracts.py::test_bev_aug_points_boxes_and_projection_share_one_transform` 覆盖。

### 3.7 LSS voxel pooling：官方两边相同，共同继承负边界截断

SG 和 R4 官方 `ViewTransformerLSS.voxel_pooling` 都是：

```python
geom_feats = ((geom_feats - (bx - dx / 2.)) / dx).long()
```

证据：

- SG `ViewTransformerLSS.py:64`
- R4 `ViewTransformerLSS.py:64`

`.long()` 是向零截断；负跨边界的坐标可能被截成 0，被误认为合法 voxel。R4 官方没有修，当前分支在 `mmdet3d/models/img2bev/forward_projection/ViewTransformerLSS.py:71-78` 改为先 `torch.floor(...)` 再 `.long()`。

### 3.8 GeometryDepth target：官方两边相同，共同丢第一个 depth bin

两边共同的 `get_downsampled_gt_depth` 为：

```python
F.one_hot(gt_depths.long(), num_classes=self.D + 1).view(
    -1, self.D + 1)[:, 1:]
```

证据：

- SG `GeometryDepth_Net.py:168-175`
- R4 `GeometryDepth_Net.py:277-285`

先构造 `D+1` 类再切掉第一个 bin，和 Gaussian/深度 bin 的边界定义并不完全一致。当前分支 `mmdet3d/models/img2bev/forward_projection/GeometryDepth_Net.py:328-352` 已改为按 bin support 做 one-hot；测试为 `tests/test_dataflow_contracts.py::test_depth_bin_support_matches_gaussian_and_one_hot_boundaries`。

### 3.9 导出 yaw：官方两边相同，且共同有旧 hack

两边 `TJ4DDataset.convert_valid_bboxes` 都执行：

```python
box_preds.tensor[:, -1] -= np.pi
```

证据：

- SG `TJ4DDataset.py:647-649`
- R4 官方 `TJ4DDataset.py:765-767`

这会把已经包含 direction-classifier 结果的 yaw 再整体旋转 180°。当前分支删除该减法，只保留 `limit_yaw`，见 `mmdet3d/datasets/TJ4DDataset.py:810-814`。

这也是当前 AP 不能直接与官方 AP 数字混用的原因之一。

### 3.10 训练协议与 NMS 完全不同，不能直接比 AP

SG 官方 TJ4D detection：

- `samples_per_gpu=2`
- `lr=1e-4`
- `max_epochs=12`
- 3D NMS：`score_thr=0.1`、`nms_pre=100`、`max_num=50`、`nms_thr=0.01`

R4 官方 TJ4D detection：

- `samples_per_gpu=4`
- `lr=2e-4`
- `max_epochs=18`
- 3D NMS：`score_thr=0.0`、`nms_pre=1000`、`max_num=300`、`nms_thr=0.5`

证据：

- SG `projects/SGDet3D/configs/TJ4D-SGDet3D_det3d_2x4_12e.py:352-360,398-442`
- R4 `configs/r4det/TJ4D-R4Det_det3d_2x4_12e.py:488-498,558-611`

这些差异直接影响 pre-topK 覆盖、重复框保留和最终 AP。即使 backbone/融合相同，也不能把两边官方 AP 当成“同协议模型消融”。

### 3.11 dataset 类名 fallback 与数据包装

- SG `TJ4DDataset.CLASSES = ('car','pedestrian','cyclist','truck')`；R4 改为 `('Pedestrian','Cyclist','Car','Truck')`。
- 两边主配置都显式传 `classes=class_names=['Pedestrian','Cyclist','Car','Truck']`，所以主训练不受 fallback 影响；但省略 `classes` 时行为不同。
- R4 官方 `get_data_info` 无论 `test_mode` 与否都读取 annos；SG 只在非 test mode 读取。
- R4 的 `__getitem__/_pack_final_data/_create_empty_prev_data` 是时序帧组织，属 R4 的 RSSM/时序研究包装，不应算成两边共有检测头逻辑。

### 3.12 官方 evaluator 与当前 evaluator 的区别

两个官方 main 的 `TJ4D-eval.py` 是 19/19 共用函数完全一致（AST 语义比较）。当前研究分支的差异要分两层看：

1. `tools/eval_tools/TJ4D-eval.py:9-126` 确实新增了一套 CPU rotated-IoU 辅助实现，但**当前 active path 并没有调用它**。当前 `bev_box_overlap` 仍然调用 `.rotate_iou.rotate_iou_gpu_eval`（`:282-284`），`rotate_iou_cpu` 目前是未使用代码。
2. 真正的 evaluator backend 差异在
   `mmdet3d/core/evaluation/kitti_utils/rotate_iou.py`：
   - 两个官方 main 使用 Numba CUDA 自写 kernel；
   - 当前分支 `bc06162`（“IoU on CUDA”）改为调用
     `mmdet3d.ops.iou3d.boxes_iou_bev/boxes_overlap_bev`；
   - `TJ4D-eval.py` 中其余差异主要是 `d3_box_overlap_kernel` 的并行装饰、
     `get_thresholds` 的 jit、`calculate_iou_partly` 的进度/批处理，属于执行路径和性能差异。

这不是改 AP 的类别、难度或匹配定义，但仍是数值实现替换。用 GPU4 做了 512×512 随机框的微对拍：

```text
criterion=-1 (IoU):   max |current - CPU reference| = 7.93e-6
criterion= 2 (area):  max |current - CPU reference| = 9.35e-5
```

数值非常接近，但没有做全量 2040 帧“旧 Numba CUDA vs 新 iou3d”AP 翻转审计。直接加载官方旧 Numba CUDA evaluator 在当前环境实测发生 signal 11（segfault），因此当前环境不一定能原样运行旧 backend。

这意味着：

1. 官方 SG 对官方 R4 的 evaluator 合同相同；
2. 当前分支 AP 不是“官方 evaluator 原样 + RSSM”，但差异首先是一个 CUDA backend/性能替换；
3. 若要把当前分支和官方 checkpoint 做严格 AP 对照，必须固定一个 evaluator，并用同一份导出结果复算两边。

---

## 4. 当前研究分支相对官方 main 的主要修复

这些不是两个官方仓库的差异，而是当前 AP 所处的实际代码状态。

| 项目 | 当前分支行为 | 位置 |
|---|---|---|
| BEV aug 矩阵 | 补 `pcd_rotation.T` | `mmdet3d/datasets/pipelines/BEVAug3D.py:66-74` |
| 图像 resize 标定 | 使用实际 x/y 像素比例 | `mmdet3d/datasets/pipelines/ImageAug3D2.py:100-109` |
| LSS voxel index | `floor()` 后再转 long | `mmdet3d/models/img2bev/forward_projection/ViewTransformerLSS.py:71-78` |
| depth one-hot | 与 Gaussian/bin support 对齐 | `mmdet3d/models/img2bev/forward_projection/GeometryDepth_Net.py:328-352` |
| invalid 3D labels | 等全部字段加载完后再统一过滤 | `mmdet3d/datasets/pipelines/loading.py:1182-1199` |
| KITTI 导出 yaw | 不再整体减 pi | `mmdet3d/datasets/TJ4DDataset.py:810-814` |
| LiDAR/radar depth | 最近像素、有效深度、重复像素取最近、边界检查 | `mmdet3d/datasets/pipelines/lidar2depth.py:80-105`、`radar2depth.py:28-55` |
| radar depth 写文件副作用 | 已移除 | 同上 |
| anchor head 单 assigner 分支 | 修复 keyword 参数接口 | `mmdet3d/models/dense_heads/train_mixins.py:242-246,289-296` |
| anchor grid | 已有 `AlignedAnchor3DRangeGenerator` 实验配置，cell centre 与 `216x248` 对齐 | `configs/r4det/TJ4D-R4Det_fgfull_N4_2x4_12e_pretrained_v2_head_no2d_igdr_balanced_pred_v2_anchor_aligned.py:11-43` |
| 当前主线 anchor 数 | 官方 4 个，当前主线改为 6 个（3 个 Ped size + Cyc/Car/Truck） | `configs/r4det/TJ4D-R4Det_motion_align_rssm_det3d_N4_2x4_24e_pretrained_v2_head.py:248-266` |
| evaluator backend | 官方 Numba CUDA 自写 kernel；当前分支用 `iou3d` CUDA extension | `mmdet3d/core/evaluation/kitti_utils/rotate_iou.py:1-80` |

### 4.1 关于 difficulty 的纠正

官方两边 `add_difficulty_to_annos` 在不满足 hard 时都 append `2`，并不是“R4 官方改成 -1”。当前研究分支才是 `-1`：

- 当前 `tools/data_converter/kitti_data_utils_TJ4D.py:500-509`。

因此，hard AP 与 ignore 语义的对照也必须区分官方/当前分支。

### 4.2 当前主线 anchor 仍需注意

当前主线配置使用：

```text
x range: 0 ... 70.4
y range: -40 ... 40
```

而真实 BEV feature cell centres 是：

```text
x: 0.16 ... 68.96
y: -39.52 ... 39.52
```

`AlignedAnchor3DRangeGenerator` 已在实验配置中实现并测试，但当前主线 6-anchor 配置仍使用旧范围（`configs/r4det/TJ4D-R4Det_motion_align_rssm_det3d_N4_2x4_24e_pretrained_v2_head.py:249-266`）。因此“已经实现对齐类”不等于“当前主线已经采用对齐 anchor”。

---

## 5. 风险排序与结论

### P0：会改变数据或 AP 定义的差异

1. SG LiDAR depth `.reshape(-1,4)` 与真实 8D TJ4D 文件不匹配。
2. 两边官方共同继承的 BEV 矩阵转置、resize 标定、LSS 负边界、depth first-bin、导出 yaw -pi 缺陷。
3. 两边官方 NMS/训练协议不同，不能直接比较官方 AP。
4. 当前研究分支又改了 evaluator 和 6-anchor head，不能把当前 AP标签为官方共用代码结果。

### P1：会在特定配置或评估中改变行为

1. R4 官方 invalid-label 过滤只覆盖部分字段。
2. R4 官方 radar depth 的逐样本 `np.save` 副作用。
3. R4 官方单 assigner 分支的 `bev_semantic_mask` 参数不一致（主线列表分支通常不触发）。
4. class fallback 与 test-mode annos 加载差异。

### P2：不致主线行为改变，但会造成误读

1. `Anchor3DHead` 默认四类 size 的 xy 顺序不同；主配置显式覆盖，主线不受影响。
2. `PointPillarsScatter.forward_single` 在两边的 `coors` 索引/返回容器不同；主 detector 走 `batch_size` 的 `forward_batch` 路径，主线不受影响。
3. 各种未使用局部变量、docstring、路径包装差异。

### 最终判断

> **有差异，但不能概括为“SGDet3D 与 R4Det 的共用检测代码是两套不同实现”。** 共享的 LSS、Cross-Modal Fusion、FRPN、SECOND/FPN、GeometryDepth 核心和官方 TJ4D evaluator 基本一致；真正的差异集中在 R4 的时序/2D/额外监督包装、训练与 NMS 协议、SG 的 LiDAR depth 维度错误，以及少量官方和当前分支共同/分别继承的数据流缺陷。

当前研究分支相对官方 main 已 ahead 904 个提交，且修改了 evaluator、anchor 数、anchor 范围、图像/BEV 标定和投影路径。因此：

- **“官方 SG 对官方 R4”**：必须固定同一检测/评估协议才可讲 AP 因果；
- **“当前 R4 分支对官方 R4”**：只能作为研究分支对比，不能声称共用原版数据流；
- 若要论文里给出跨仓库公平对照，优先做统一 evaluator、统一 NMS、统一 checkpoint/输入导出后的 paired replay，而不是直接拿两边现有 AP 数字相减。

---

## 6. 本次机器验证记录

真实点云：

- 3 个 TJ4D `velodyne_reduced` 文件均可被 `8` 整除，且按 8 列读取得到合理的前三维坐标/强度/速度字段；
- 这支持 R4 `reshape(-1,8)`，反驳 SG TJ4D LiDAR depth 的 `reshape(-1,4)`。

CPU 数据流测试：

```text
PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 pytest tests/test_dataflow_contracts.py -q -p no:hydra_pytest
115 passed, 1 failed
```

唯一失败为：

```text
test_r4det_training_branches_use_current_frame_metas
TypeError: _capture_pts() got an unexpected keyword argument 'reg_feats'
```

这是测试 mock 的签名没有跟上 `forward_pts_train(..., reg_feats=...)`，不是本次审计发现的 projection/augmentation/AP-contract 回归；清理该测试时应补 mock 参数，而不是回退数据流修复。其余 115 条数据流契约测试通过。
