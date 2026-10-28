# RSSM 运动信息注入方案设计（无 ego pose 约束）

**日期**: 2026-10-28

**背景**: 当前 `MotionAlignedRSSMFusion` 使用 deformable convolution 进行帧间对齐存在两个核心问题:
1. 对齐偏移量从 `concat(feat_t, h_{t-1})` 纯视觉预测，没有显式运动先验
2. TJ4D 数据集无 ego pose，无法使用自车运动补偿

**目标**: 通过 RSSM 的 action 分支 (a_t) 注入帧间运动/速度/方向信息，替代或增强当前的纯视觉对齐。

---

## 当前状态（2026-10-28）

- **方案一已实现并通过模块级检查**：`MotionAlignedRSSMFusion` 新增 `use_doppler_action=False`、`doppler_channels=7`；仅当 `use_doppler_action=True` 且 `action_dim>0` 时创建 `doppler_encoder`。
- **空间映射已修复**：原始 scatter canvas 为 `(B,7,2*W_y,2*H_x)`（当前实测 `(B,7,496,432)`），RSSM 特征网格为 `(B,7,H_x,W_y)`（当前 `(B,7,216,248)`）；实现先 `avg_pool2d(2)`，再做 dim2/dim3 transpose，不能直接把 raw canvas 送入 encoder。
- **初始化与 checkpoint 兼容**：encoder 最后一层零初始化，使 step 0 的 action 严格为零；`_load_from_state_dict()` 把无 action 的 ConvGRU 输入核扩展到 `action_dim`，保留原 z/h 权重并零填充新 action span。
- **注入单测已通过**：网格映射、严格零初始化、末层解冻后的完整梯度链、缺失/畸形输入零回退、action-free checkpoint 扩展共 5 组检查全部 PASS；encoder `1,090` 参数，小模型总增量 `1,522`。
- **真实 eval forward 已通过**：`test_entry.py` 在非空 `sample-index 3` 与含空点云的 `sample-index 0` 上均为 `5/5` green；后者也生成有限检测和 `(1,7,496,432)` canvas，空帧 dummy fallback 未导致崩溃或旧 canvas 误发布。
- **RSSM 回归已通过**：`TestMotionAlignedRSSMFusion` 与父类 RNG 流测试共 `8 passed`。
- **真实数据探针已完成**：40 个 val sequence、160 帧；结论见 `docs/evidence/doppler_action_data_probe_20261028.json` 与本文件下方“数据质量判定”。
- **门控 config 已准备但未启动**：`configs/r4det/TJ4D-R4Det_motion_doppler_action_N3_bptt0_6e_gate_20261028.py`，保持继承的 24e cosine 日程，只在 ep6 后手动停训。
- **未启动训练**：当前 seed2 baseline 仍占用 GPU5/6/7，必须等其结算后按队列门启动。

---

## 方案对比总览

| 方案 | 运动源 | 注入点 | 创新性 | 稳定性 | 兼容性 | 实现复杂度 |
|------|--------|--------|--------|--------|--------|------------|
| **P1: Radar Doppler BEV 直接注入** | 雷达速度 canvas | `a_t` 直连 | ★★☆ | ★★★ | ★★★ | 低 |
| **P2: 光流引导的可学习运动场** | 稀疏光流 + 学习 | `a_t` 学习编码 | ★★★ | ★★☆ | ★★☆ | 中 |
| **P3: 双尺度对齐残差运动信号** | 对齐偏移统计 | `a_t` 从 offset 提取 | ★★☆ | ★★★ | ★★★ | 低 |
| **P4: 多帧 BEV 差分 + 方向分解** | BEV feature 差分 | `a_t` 编码时空差 | ★★★ | ★★☆ | ★★☆ | 中高 |

---

## 方案一: Radar Doppler BEV 直接注入

### 核心机制
利用已有的 `RadarPillarFeatureNetMotion` 输出的 7 维运动统计 canvas (`velocity_bev`)，经轻量卷积编码为 RSSM 的 action 输入。

### 实现状态与信息流
```python
# __init__: 必须在 super().__init__() 之前放占位，避免父类 init_weights()
# 读到未定义属性；super() 之后创建实际 encoder。
self.use_doppler_action = use_doppler_action
self.doppler_channels = doppler_channels
self.doppler_encoder = None
super().__init__(...)
if use_doppler_action and self.use_action:
    self.doppler_encoder = nn.Sequential(
        nn.Conv2d(doppler_channels, 16, kernel_size=3, padding=1),
        nn.BatchNorm2d(16),
        nn.ReLU(inplace=True),
        nn.Conv2d(16, action_dim, kernel_size=1),
    )
    # xavier for the first conv; final 1x1 zero weight/bias
    nn.init.constant_(self.doppler_encoder[-1].weight, 0)
    nn.init.constant_(self.doppler_encoder[-1].bias, 0)

# forward: raw scatter canvas -> feature-grid action map
velocity_bev = ModalityContext.get('velocity_bev')
# raw (B,7,496,432) -> avg_pool2d(2) -> (B,7,248,216)
# then permute -> (B,7,216,248) == feat grid
velocity_map = self.doppler_encoder(
    self._prepare_doppler_action(velocity_bev, feat))
# transition input is concat([z_prev, velocity_map], dim=1);
# parent ConvGRU adds h_prev internally.
```

`_prepare_doppler_action()` 还会处理缺失/通道数不符/non-finite 输入并回退为零 action；当前实现不把 `velocity_bev` 当可训练测量，只有 encoder 参数接收检测梯度。

### 7 维运动统计内容（以 `radar_motion_chain.py` 为准）
- `[0]`: `vx = v_mean * x/r`，伪纵向速度
- `[1]`: `vy = v_mean * y/r`，伪横向速度
- `[2]`: `v_mean`，signed mean radial velocity
- `[3]`: `|v_mean|`，速度幅值
- `[4]`: within-pillar `v_std`，动态/混目标证据（极稀疏，见下）
- `[5]`: mean SNR
- `[6]`: normalized pillar occupancy/count

**不是** xy 速度均值/标准差、RCS、z 或“7 维车辆速度”；也没有 RCS 通道。数据管线实际只使用 radar selected dims `[x,y,z,radial_velocity,SNR]`。

### 优势
- **零额外数据依赖**: radar 速度已在 pillar encoding 阶段提取
- **物理先验强**: Doppler 是真实测量，不是纯视觉估计
- **实现简单**: encoder 参数量 1,090；小模型总增量 1,522
- **向后兼容**: `velocity_bev` 缺失/形状不符时严格回退为零 action

### 风险与缓解
- **风险**: Radar 稀疏性导致 BEV canvas 大面积空洞
  **缓解**:
  1. 使用 `mean-scatter`（已实现）而非 max-scatter
  2. encoder 首层 3x3 卷积扩散空洞邻域
  3. 训练日志记录 `stat_doppler_measured_frac` / `stat_doppler_dynamic_frac`；不要把 `v_std` 当密集动态掩码

- **风险**: 原始 canvas 经 2x2 average pooling 时，空的 0.16 m subcell 会把速度稀释
  **缓解**: 7 通道包含 occupancy/count；encoder 可学习 occupancy-aware 加权。若 6e gate 显示 action 信号被过度稀释，再另立项做 measured-only pooling/inpainting 消融，不能在同一门控里偷换变量。

### 实现检查清单
- [x] 确认 `ModalityContext.get('velocity_bev')` 在 RSSM forward 时可访问（真实 eval forward T4a PASS）
- [x] 验证 raw canvas `(7,496,432)` 到 feature grid `(7,216,248)` 的映射（单测 + 真实前向）
- [x] 添加零初始化、缺失输入降级、梯度流与 checkpoint 扩展单测
- [x] 真实 val 数据诊断：非零占比、速度分布、原始点 ego 拟合、GT 轨迹相关性
- [ ] 6e gate 实跑（等待 seed2 baseline 结束）
- [ ] 训练后 action 数值范围、RSSM 分支梯度/状态诊断

---

## 数据质量判定（2026-10-28）

### 探针口径与证据

- **数据范围**：按 val 序列等间隔抽取 40 个 sequence，共 160 帧；其中 6 帧原始点云为空。覆盖率与速度统计只在非空且至少有一个 measured feature cell 的帧上计算；raw-point ego fit 成功覆盖 154 帧。
- **链路**：真实 TJ4D val pipeline → `RadarPillarFeatureNetMotion` → `PointPillarsScatterMotion`，不加载 checkpoint、不训练、不计算 AP。探针 config 为 `me_rssm/configs/TJ4D-R4Det_fgfull_N4_2x4_24e_pretrained_v2_head_no2d_igdr_dcrssm1.py`；已核对与 6e gate 的 `pts_voxel_layer`、voxel/middle encoder 类型及 val data contract 相同。
- **ego 校正**：主审计使用 raw radar points、剔除全部 GT box 后拟合 stationary radial-flow surface，并做一次 3σ trim；这是无 ego pose 条件下的参数化估计，不是真值。对 2×2 avg-pooled 且零填充的 canvas 再做一次拟合，仅作为 **negative control**，不能当作物体速度读数。
- **GT 对齐**：同类别 greedy track，门限 `|Δxy|≤5 m`、尺寸比 `≤0.35`，只保留 `|Δxy|>0.05 m` 的 `322` 个 box pair；另用每帧 matched GT displacement 的中位数作为参数无关 ego-shift proxy。
- **证据**：`docs/evidence/doppler_action_data_probe_20261028.json`；生成脚本 `me_rssm/sanity/probe_doppler_action_data.py`。

### 覆盖率与动态稀疏性

| 指标 | 读数 |
|---|---:|
| measured-cell fraction mean | `0.0088489` |
| measured-cell fraction q10 / q50 / q90 | `0.004430 / 0.009110 / 0.012515` |
| foreground measured fraction | `0.16130` |
| background measured fraction | `0.0076006` |
| `v_std>0` among measured cells | `0.16851` |
| `v_std>0.1` among measured cells | `0.00034793` |
| `v_std>0.2` among measured cells | `0.00016682` |
| `v_std>0.5` among measured cells | `0.000023180` |

- feature grid 只有约 `0.885%` 的 cell 有测量，前景覆盖 `16.13%`、背景 `0.760%`，雷达证据高度稀疏。
- `v_std` 虽然 16.85% 的 measured cell 非零，但超过 `0.1` 的仅 `0.0348%`；它**不能**被解释成密集动态掩码。
- 当前 action 路径消费的是零填充 2×2 average-pooled canvas，单热点会被稀释；第 6 通道 occupancy/count 是可学习的补偿入口，但这条机制风险仍需由 gate 实跑回答。

### Ego 混淆与 GT 运动关联

| 拟合/关联读数 | q25 / q50 / q75 或单值 |
|---|---:|
| raw-point ego fit R²（154 帧） | `0.04439 / 0.21340 / 0.70810` |
| raw-point ego fit solved speed | `6.213 / 7.344 / 9.481 m/s` |
| pooled-grid negative-control R² | `−0.003789 / 0.003402 / 0.020666` |
| pooled-grid negative-control speed | `1.498 / 1.704 / 2.291 m/s` |
| raw-ego-corrected residual vs radial GT displacement | `r=0.83349` |
| same residual vs absolute GT displacement | `r=0.03224` |
| residual sign agreement | `0.55901` |
| after median-displacement ego proxy: radial correlation | `r=0.52246` |
| after ego proxy: sign agreement | `0.65157` |
| after ego proxy: absolute-displacement correlation | `r=0.30993` |
| raw residual vs pooled-grid-fit residual | `r=0.77677` |

逐类 raw-ego-corrected radial correlation：Car `0.88777`（n=170）、Truck `0.81111`（n=62）、Cyclist `0.80759`（n=74）、Pedestrian `0.75650`（n=16）。减去逐帧 GT median displacement 后分别为 Car `0.52575`、Cyclist `0.51535`、Truck `0.48703`、Pedestrian `0.07095`；Ped 样本太小，不能单独下结论。

- **正向证据**：校正后 residual 与径向位移的方向关联强，且在扣除帧级公共位移后仍保持中等相关；不是只与位移幅值相关（raw `r=0.03224`），更符合 signed radial motion 而非单纯“运动越大响应越大”。
- **边界**：raw-point ego fit 的 median R² 只有 `0.2134`，说明自车运动没有被完全解释；median GT displacement 也只是 proxy。这里可支持“存在可用方向性/径向运动证据”，不能支持校准后的物体速度。
- **negative-control 解释**：pooled-grid 拟合失败与速度低估是零填充 2×2 平均造成的稀释，不应反推 raw velocity 通道无效；反之也不能用 raw-point 结果宣称 pooled canvas 已经保留同等信息。

### 判定

**条件性数据信号 PASS，但不是 dense dynamic evidence PASS。**

1. 雷达 `v_mean` 在 raw-point ego 校正后与 GT 径向运动存在稳定关联，足以支持启动一次机制 gate。
2. `v_std` 极稀疏，不能作为密集动态 mask；encoder 必须依赖 count/occupancy 与局部速度，而不是假定动态通道铺满前景。
3. 当前平均池化路径仍有稀释风险；6e gate 是检验该路径能否把稀疏方向证据转成 RSSM 收益的最小实验，不应在开跑前再叠加 measured-only pooling 或其他模块。
4. 本探针不产生 AP，也不证明 Doppler action 会提升 `Overall_3D_moderate`；该结论只能由 matched 6e gate 给出。

---

## 方案二: 光流引导的可学习运动场

### 核心机制
在 BEV 特征上计算稀疏光流 (或使用成本体积)，作为初始运动估计，再通过可学习网络细化为密集运动场，注入 `a_t`。

### 架构改动
```python
# 新增模块:
class OpticalFlowMotionEncoder(nn.Module):
    def __init__(self, in_channels, action_dim):
        super().__init__()
        # 相关性卷积 (cost volume)
        self.corr = SpatialCorrelationSampler(
            kernel_size=1, patch_size=9, stride=1, padding=4, dilation=1
        )
        # 从 cost volume 解码运动
        self.flow_decoder = nn.Sequential(
            nn.Conv2d(81, 64, 3, padding=1),  # 9x9=81 相关图
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, action_dim, 1),
        )

    def forward(self, feat_t, feat_t_minus_1):
        # feat_t, feat_t_minus_1: (B, C, H, W)
        corr = self.corr(feat_t, feat_t_minus_1)  # (B, 81, H, W)
        a_t = self.flow_decoder(corr)             # (B, action_dim, H, W)
        return a_t

# 集成到 MotionAlignedRSSMFusion:
self.motion_encoder = OpticalFlowMotionEncoder(out_channels, action_dim)

# forward 时:
a_t = self.motion_encoder(feat_encoded_t, feat_encoded_t_minus_1)
```

### 优势
- **密集监督**: 光流是全图密集信号，无 radar 稀疏问题
- **纯视觉**: 不依赖传感器特定信号，泛化性强
- **可学习**: 网络自适应提取任务相关的运动模式

### 风险与缓解
- **风险**: BEV 光流不如图像光流成熟，成本体积计算昂贵
  **缓解**:
  1. 使用 `patch_size=5` 或 `7` 降低计算量
  2. 在低分辨率 feature 上计算 (如 encoder 输出的 1/4 尺度)
  3. 可选: 替换为 PWC-Net 风格的 coarse-to-fine 金字塔

- **风险**: 训练初期光流不准确，可能误导 transition
  **缓解**:
  1. 预训练 motion encoder (冻结 RSSM，用重建损失单独训练光流)
  2. 添加 gate 机制: `a_t = gate * a_t_flow + (1 - gate) * 0`，gate 从 0 逐渐开启
  3. 使用较小的 action_dim (如 2) 限制自由度

### 实现检查清单
- [ ] 确认环境中 `spatial-correlation-sampler` 可用 (或用 PyTorch 原生实现)
- [ ] 离线测试: 在 val set 上可视化 cost volume 峰值位置，验证与 GT 轨迹的对应
- [ ] 添加光流幅度正则化 (`|a_t|` 不应过大)
- [ ] 对比实验: 是否在 RSSM 内直接复用当前 deformable offset 作为 motion proxy

---

## 方案三: 双尺度对齐残差运动信号

### 核心机制
**利用现有的 deformable alignment offset**，将其统计特征 (均值、方差、方向分布) 编码为 `a_t`，形成"对齐-运动"解耦架构。

### 架构改动
```python
# 在 MotionAlignedRSSMFusion 的 _deform_align 中捕获 offset:
def _deform_align(self, state, feat, offset_mask_conv, deform_conv):
    concat_input = torch.cat([feat, state], dim=1)
    offset_and_mask = offset_mask_conv(concat_input)
    # ... 现有 offset/mask 分离逻辑 ...

    # 新增: 提取运动统计
    motion_stats = self._extract_motion_from_offset(offset)  # (B, 4, H, W)
    return aligned_state, motion_stats

def _extract_motion_from_offset(self, offset):
    # offset: (B, 2*G*K^2, H, W)，每个空间位置有 G*K^2 个 2D 偏移
    B, _, H, W = offset.shape
    offset = offset.view(B, -1, 2, H, W)  # (B, G*K^2, 2, H, W)

    # 统计特征:
    mean_flow = offset.mean(dim=1)        # (B, 2, H, W) - 主方向
    std_flow = offset.std(dim=1)          # (B, 2, H, W) - 离散度
    return torch.cat([mean_flow, std_flow], dim=1)  # (B, 4, H, W)

# forward 时融合到 action:
aligned_h, motion_h = self._deform_align(h_prev, feat, ...)
aligned_z, motion_z = self._deform_align(z_prev, feat, ...)
a_t = self.motion_projector(motion_h + motion_z)  # (B, action_dim, H, W)
```

### 优势
- **零新增模块**: 复用现有 deformable alignment 的中间输出
- **隐式运动建模**: offset 已包含帧间位移信息，只是未显式利用
- **架构一致性**: 不改变现有训练流程，只添加信息流

### 风险与缓解
- **风险**: offset 初始化为零 (identity warp)，训练初期 motion 信号为零
  **缓解**:
  1. 与方案一结合: `a_t = alpha * motion_from_offset + (1-alpha) * velocity_bev`，alpha 由 0→1 warm-up
  2. 添加 offset 幅度监控 (确保训练中期 offset 已偏离零初始化)

- **风险**: offset 统计可能不是最优运动表征 (如旋转物体)
  **缓解**:
  1. 扩展统计: 添加 `max(|offset|)`、方向直方图等
  2. 使用小型 MLP 而非简单求和: `motion_projector(concat([motion_h, motion_z]))`

### 实现检查清单
- [ ] 修改 `_deform_align` 返回签名 (需同步所有调用点)
- [ ] 离线诊断: 在 ep6/ep12/ep18 checkpoint 上统计 offset 均值/std/峰值
- [ ] 验证 offset 空间模式是否与 GT 运动方向相关 (可视化工具)
- [ ] Ablation: 单独用 motion_h vs motion_z vs 两者组合

---

## 方案四: 多帧 BEV 差分 + 方向分解

### 核心机制
显式计算 `feat_t - feat_{t-1}` 的 BEV 特征差分，经过时空卷积分解为运动方向/幅度分量，注入 `a_t`。

### 架构改动
```python
# 新增模块:
class TemporalDifferenceMotionEncoder(nn.Module):
    def __init__(self, in_channels, action_dim):
        super().__init__()
        # 时空卷积: 同时编码空间局部性和时间变化
        self.encoder = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
        )
        # 方向分解: 预测主运动方向 + 幅度
        self.direction_head = nn.Conv2d(32, 2, kernel_size=1)  # (dx, dy)
        self.magnitude_head = nn.Conv2d(32, 1, kernel_size=1)  # |v|

        # 投影到 action space
        self.to_action = nn.Conv2d(3, action_dim, kernel_size=1)

    def forward(self, feat_t, feat_t_minus_1):
        delta = feat_t - feat_t_minus_1  # (B, C, H, W)
        x = self.encoder(delta)

        direction = self.direction_head(x)  # (B, 2, H, W)
        direction = F.normalize(direction, dim=1, p=2)  # 单位化
        magnitude = self.magnitude_head(x).abs()        # (B, 1, H, W)

        motion = torch.cat([direction, magnitude], dim=1)  # (B, 3, H, W)
        a_t = self.to_action(motion)
        return a_t

# 集成:
self.motion_from_diff = TemporalDifferenceMotionEncoder(latent_dim, action_dim)
```

### 优势
- **显式时间建模**: 差分是最直接的时间变化表征
- **方向-幅度解耦**: 符合运动学物理直觉 (方向+速率)
- **可解释性强**: magnitude 可直接监控 (应在动态物体区域高响应)

### 风险与缓解
- **风险**: 特征差分对噪声敏感，静态背景也会产生伪运动
  **缓解**:
  1. 在 z_t (stochastic latent) 而非原始 feat 上做差分 (更鲁棒)
  2. 添加置信度 gate: 学习预测 `confidence_map`，低置信度区域的 a_t 衰减
  3. 使用 temporal smoothing: `delta = 0.7 * (feat_t - feat_{t-1}) + 0.3 * (feat_{t-1} - feat_{t-2})`

- **风险**: 训练初期 feat 差分无意义 (encoder 未收敛)
  **缓解**:
  1. warm-up schedule: 前 3 epoch a_t 权重为 0，逐步升至 1.0
  2. 添加辅助损失: magnitude 应与 GT box 速度相关 (需 GT 轨迹监督)

### 实现检查清单
- [ ] 选择差分层级: encoder 输出 vs h_t vs z_t (需对比实验)
- [ ] 添加差分幅度正则化 (防止数值爆炸)
- [ ] 可视化: magnitude map 叠加到 BEV，验证与动态物体位置的对应
- [ ] Ablation: 是否需要方向单位化? 是否需要幅度 abs()?

---

## 推荐实施路线

### 阶段一: 快速验证 (3-5 天)
1. **先实现方案一 (Radar Doppler)**
   - 理由: 实现最简单，信号现成可用，物理先验最强
   - 目标: 在 N3/BPTT0 baseline 上训练 6 epoch，检查:
     - `a_t` 是否为零 (调试信号流)
     - KL/reconstruction loss 是否下降更快
     - ep6 Overall 是否 >38.5 (机制门)

2. **并行实现方案三 (Offset 统计)**
   - 理由: 代码改动小，可与方案一对照
   - 目标: 同样 6 epoch gate，对比两者的 motion 信号质量

### 阶段二: 深度优化 (1-2 周)
3. **根据阶段一结果选择方案二或方案四**
   - 若方案一/三均失败: 可能是 action 注入点设计有问题，需重审架构
   - 若其一成功: 尝试方案二 (光流) 或方案四 (差分) 作为上限探索

4. **混合方案**
   - `a_t = w1 * doppler + w2 * offset_stats + w3 * flow`
   - w1/w2/w3 可固定 (如 0.5/0.3/0.2) 或可学习 (attention 加权)

### 阶段三: 论文级机制诊断 (1 周)
5. **Ablation 与归因**
   - 去掉 deformable alignment，只保留 motion action (测试 action 充分性)
   - 冻结 motion encoder，只训练 RSSM (测试 motion 必要性)
   - 可视化: action map 叠加 GT 轨迹，计算相关系数

6. **与现有机制集成**
   - 在最优 motion 方案基础上叠加 Q-only (§154-156，当前最强 +0.45)
   - 形成最终 submission 配置

---

## 关键决策点

### Q1: action 注入点与 transition 通道（已确认并接线）

当前 `MotionAlignedRSSMFusion.forward()` 的实际信息流是：
```python
# velocity_map: (B, action_dim, H, W)
x = torch.cat([z_aligned, velocity_map], dim=1)
h_t = self.transition(x, h_aligned)

# ConvGRUCell.forward(x, h):
combined = torch.cat([x, h], dim=1)
```

**确认**:
- [x] `action_dim=2` 的 action 在 `use_action=True` 时确实进入 ConvGRU；baseline 使用 legacy scalar `velocity`，Doppler 开启时优先读取 `ModalityContext['velocity_bev']`。
- [x] ConvGRU 输入通道从 `latent_dim + hidden_dim` 变为 `latent_dim + action_dim + hidden_dim`；`_load_from_state_dict()` 会扩展 3 个 ConvGRU 输入核并保持旧 z/h 权重。
- [x] `use_doppler_action=True` 且 `action_dim<=0` 会直接 raise；`velocity_bev` 缺失、通道数不符或非有限值不会污染 action。
- [x] 真实 eval forward 已确认 producer 发布 `velocity_bev`，且 RSSM reset/state 语义不变。

### Q2: 训练稳定性保障
- **当前 P1**：末层零初始化已提供严格 identity start；本 gate 不再加显式 action warm-up，以免在首个机制实验里混入第二个变量。依赖全局梯度裁剪与逐 epoch stats 观察是否失稳。
- **后续方案**：若新 motion encoder 不是零初始化，或 gate 出现初期梯度/ loss 异常，才另立单变量预注册加入 `0→1` warm-up；不能热改现役 gate。
- **共同诊断**：记录 `|a_t|` 的 mean/max、可用率、KL/reconstruction 与 NaN/OOM；不能只看总 loss。

### Q3: 论文贡献点定位
- **方案一**: "Physical Prior from Radar Doppler Velocity" (稳健，但创新性偏工程)
- **方案二**: "Self-Supervised Motion Learning via BEV Optical Flow" (创新，但需证明优于方案一)
- **方案三**: "Alignment-Motion Decoupling in Deformable RSSM" (架构贡献，但需 strong baseline)
- **方案四**: "Temporal Difference Motion Decomposition" (理论优雅，但训练难度高)

**建议**: 先单独跑 P1 的 6e gate，回答“motion action 是否有效”这一基础假设；其结论出来前不并行上 P3，也不投入 P2/P4。若 P1 有机制信号，再另立 matched 单变量对照决定下一方案。

---

## 附录: 代码插桩点速查

| 修改点 | 文件 | 符号/位置 | 说明 |
|--------|------|----------|------|
| velocity encoder | `mmdet3d/models/fusion_layers/rssm_fusion.py` | `MotionAlignedRSSMFusion.__init__` / `doppler_encoder` | 方案一（已实现） |
| 输入映射与降级 | `mmdet3d/models/fusion_layers/rssm_fusion.py` | `_prepare_doppler_action` / `forward` | 方案一（已实现） |
| checkpoint 通道扩展 | `mmdet3d/models/fusion_layers/rssm_fusion.py` | `_load_from_state_dict` | 方案一（已实现） |
| action 与 h 拼接 | `mmdet3d/models/fusion_layers/rssm_fusion.py` | `ConvGRUCell.forward(x, h)` | 所有方案 |
| bus 发布与消费 | `me_rssm/radar_motion_chain.py` + `mmdet3d/models/fusion_layers/rssm_fusion.py` | `PointPillarsScatterMotion.forward` → `ModalityContext.get('velocity_bev')` | 方案一（已接线） |
| `_deform_align` 返回值 | `mmdet3d/models/fusion_layers/rssm_fusion.py` | `MotionAlignedRSSMFusion._deform_align` | 方案三（未实现） |
| velocity canvas 生成 | `me_rssm/radar_motion_chain.py` | `RadarPillarFeatureNetMotion._motion_stats` / `PointPillarsScatterMotion` | 方案一（已实现） |

---

## 下一步行动（队列冻结）

当前状态不是“继续实现”，而是等待 GPU 队列门：

1. **等待 seed2 baseline 结束**：GPU5/6/7 当前由 `fgfull_N3_no2d_igdr_bptt0_postfix_matched24e_seed2_20261028` 占用；seed2 结算前不启动 Doppler gate。
2. **启动 6e observation gate**：config 为 `configs/r4det/TJ4D-R4Det_motion_doppler_action_N3_bptt0_6e_gate_20261028.py`，预期 run 名 `motion_doppler_action_6e_gate_20261028`。保持继承的 24e cosine 日程，在 ep6 完成后手动停；不得把 `max_epochs` 改成 6。
3. **主读数**：ep4–6 的 `pts_bbox/KITTI/Overall_3D_moderate` 区间均值（实际跨度 ep4–6，`n=3`）与 matched baseline 同窗口对照；同时写全轮峰值（ep1–6 内最高值 + epoch）和 best saved。6e gate 不存在默认 ep12–16 窗口，不得伪造该口径。
4. **机制读数**：逐 epoch 记录 `stat_doppler_available`、`stat_doppler_action_abs_mean/max`、`stat_doppler_measured_frac`、`stat_doppler_dynamic_frac`；确认训练后 action 不只是恒零，并检查 RSSM KL/reconstruction 与梯度是否出现异常。
5. **停止条件**：出现 NaN/OOM、`velocity_bev` 持续不可用、action 始终为零或 AP 训练动力学明显失稳时立即停；6e 读数只用于 gate，不能包装成 24e 正式结果。

**当前结论**：实现、单元/回归检查、真实前向预检与数据质量探针均已完成；唯一未执行项是受 GPU 队列约束的 6e gate。
