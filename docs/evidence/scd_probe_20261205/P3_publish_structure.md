# P3 — publish 路径定性结论（纯代码阅读，2026-12-05）

代码基线：`/data/lurui/source/r4det_laca_sgcb_20261105`（只读快照）+ DKP-det run 的 dump config
`/data/lurui/work_dirs/dkpdet_seed0_gpu7_18e_20261202/TJ4D-R4Det_official_parity_N3_18e_rssm_bptt0_laca_sgcb_decodedkp_18e.py`。

## 1. 发布的到底是什么

**发布的是「上一帧状态经运动对齐后的版本」，不是当前帧转移后的 h_t/z_t。**

`MotionAlignedRSSMFusion.forward`（本 run 使用的 fusion 类，config L263-280）：

- L850-857：状态容器 `self.h_state/z_state`（形状 (B, h_dim, H, W)，h_dim 默认
  = out_channels = 256，z = latent_dim = 256；BEV 图 216×248）。
- L859-868：`h_aligned = self._deform_align(self.h_state, feat, ...)`，
  z 同理（align_z_state=True）。对齐输入是**上一帧末存下的
  h_{t-1}/z_{t-1}**（BPTT0：detach_state=True，L909-911 存 detach 后的状态），
  用**当前帧 feat** 预测 offset/mask 做调制可变形对齐。
- L869-872（publish 主体）：
  ```python
  # SGCB publish hook: detached aligned states for the detector's box head.
  # Pure side channel; the RSSM computation below is unchanged.
  if self.publish_aligned_states:
      self._sgcb_aligned = (h_aligned.detach(), z_aligned.detach())
  ```
  即 publish 发生在 **transition 之前**：发布的是 transition 的输入
  （对齐后的 h_{t-1}/z_{t-1}），而不是转移输出 h_t/z_t。
- L874-905：transition→prior→posterior→z_t 选择（eval 时
  `rssm_deterministic = not training` ⇒ `z_t = mu_q`，L894，无采样噪声）。
- L908-914：状态存储，`detach_state=True` ⇒ 下一帧输入无图（BPTT0）。

其它 publish 位点（本 run 不会触发）：`_forward_future_write` L997-998（training-only）；
`BufferedPredictiveRSSMFusion._forward_impl` L1234-1235（本 run 用
MotionAligned，不是 BufferedPredictive）。

## 2. 哪几帧、单帧还是多帧

- `seq_len=3`（detector L595 附近 + dataset `TJ4DDataset.__getitem__`）：
  当前帧 + 2 帧历史，old→new 依次过 fusion。**每次 fusion forward 都会覆盖
  `_sgcb_aligned`**；头侧取 ctx 发生在当前帧 extract_feat 尾部，因此头拿到的
  是**最后一次（当前帧）publish** = align(h_{t-1}→t)/align(z_{t-1}→t) 单帧快照。
  多帧历史只通过递归状态（h/z 隐式聚合）进入，没有多帧显式融合给头。

## 3. 检测器侧注入（R4Det.py）

- L1532-1563：`feat_or_dict != 0`（当前帧）分支，`use_sgcb=True` 时组装
  `_sgcb_ctx = dict(h=_sgcb_aligned[0].detach(), z=_sgcb_aligned[1].detach(),
  h_cur=fusion_out[3], z_cur=fusion_out[4], radar_occ=pts_bev_feats...detach())`
  → `pts_bbox_head.set_sgcb_ctx(_sgcb_ctx)`。
- `h_cur/z_cur` = **当前帧转移后的 h_t/z_t**（fusion_out[3]/[4]，带图传入），
  但在本 run 里只供 optional existence head 使用；config 无 `existence` 键 ⇒
  **h_cur/z_cur 实际未被消费**。主回归/主分类分支可见的状态只有对齐历史态 h/z。

## 4. 头侧拿到什么、怎么采样（me_rssm/sgcb/sgcb_head.py）

- `SGCBAnchor3DHead.forward_single` L868-900：parent Anchor3DHead 输出
  cls/bbox/dir 后调 `sgcb_refiner(self, x, level_index, bbox_pred)`。
  `x` = 头侧 BEV 特征（单层，B×256×248×216）。
- Refiner L471-598：
  - 锚框：`_anchor_context` → `grid_anchors`，n_loc = H×W×8 = 248×216×8
    = 428,544/帧（4 类 × 2 旋转；flatten 顺序：rot-major → (y_idx, x_idx)，
    mmdet3d `multi_cls_grid_anchors` L415-435：dim0(248)↔y，dim1(216)↔x）。
  - `flat = bbox_pred.permute(0,2,3,1).reshape(B, n_loc, 7)`；
    `decoded = bbox_coder.decode(anchors, flat)`（父头解码框，可微）。
  - ctx 消费 L484-502：`detach_ctx=True`（config L421-428 片段）⇒ h/z/radar_occ
    全部再 detach 一次。**detach 链共三道**：publish 处 L872、detector 注入处
    R4Det.py L1550-1551、refiner 处 L497-499。Arm B 的“梯度贯通”需要拆的
    就是这条链（头梯度→align_h/align_z 卷积→h_{t-1} 图；BPTT0 使其止于单帧）。
  - 采样网格 L504-518 + L514-532：`pos = (u,v)`，u/v 由**解码后中心**对锚框
    range 归一化；v2 keypoints=`decoded_4corners_4mids`：9 键点 = 中心 + 4 角
    + 4 边中点，offset 由解码后 (w,l,yaw)（clamp 到 ±max_delta_size/
    ±max_delta_yaw）生成。
  - 网格约定 L339-343：`gy = (2u-1, 2v-1)`（u=x_n），`gxy = gy.flip(-1)`；
    level_feat/radar_occ 用 gy，**published h/z 用 gxy（翻转）**。
  - 池化 L346-406：每锚点 9 键点 grid_sample(bilinear, align_corners=False)
    后取均值 → 拼接 [level_feat(256), h(256), z(256), radar_occ(1)] =
    769 维 trunk 输入（hidden 256，config sgcb.hidden_dims=256）。
  - 输出 L586-598：`delta = tanh(...)*bounds`（±2.0m/±1.0m/±0.5rad），
    `refined = decoded + gate * delta`，再 encode 回 code 空间（L598）。

## 5. 坐标布局定谳（探针采样约定）

- **level_feat（头帧）**：dim0=248↔y，dim1=216↔x。R4Det L1599
  `bev_feats_refined = ...permute(0,1,3,2)` 把 fusion 帧转置后交给头；
  头用 gy（x 在宽）采样自洽。
- **published h/z（fusion 帧）**：dim0=216，dim1=248，与 fusion 输入 feat 同
  布局（状态由 zeros(feat 形状) 初始化 + deform_align 保形）。头用 gxy（y 在宽）
  采样——**代码内自洽的前提是 h/z 与 level_feat 互为转置**。
- 该推导在 smoke 8 帧 + 全量 dump 上做了经验验证：BEV 侧“头约定”胜出；
  h/z 侧两种约定的 R² 判定见 REPORT.md（convention_1pt），探针主分析同时
  报告两套约定的 1pt 结果。

## 6. 对采样设计资格的结论

1. 头侧可拿到：256 维 h + 256 维 z 的锚框位置采样值（1pt/3×3avg/9kp 均值），
   加 256 维 BEV 当前特征 + 1 维 radar 占用；锚框 428,544/帧、8 slot 有明确
   class/rotation 身份（mode_ids//2）。
2. 发布态语义 = **单帧、上一帧、运动对齐后、transition 输入前、三重 detach**。
   SCD 设计里“主回归分支状态直连”若想要当前帧 h_t/z_t，需要改用
   ctx 里现成的 `h_cur/z_cur`（目前无人消费）——这是一个设计选择点，探针
   dump 的是与现设计同源的 published h/z（外推到 h_cur 需注明）。
3. Arm B 的梯度通路存在且单向：拆 detach 链后头梯度只达单帧 align/transition
   卷积与（经 z_t→posterior/encoder 的）同帧子图，不会经 BPTT 穿多帧。
