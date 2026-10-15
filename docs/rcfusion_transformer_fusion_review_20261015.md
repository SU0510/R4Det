# RCFusion/IAM 与 GP-MSF、Transformer 融合辨析（2026-10-15）

## 结论

用户指出GP-MSF最终仍用concat+conv是对的；但“仍是简单concat+conv”和“必须换Transformer才能构成机制贡献”均不成立。当前GP-MSF已有多头query-key打分、多尺度/高度取样、softmax加权、跨模态兼容性与null候选；它不是完整Transformer block，也不只是乘一个空间权重。是否增加Transformer应按“缺少哪种交互能力”决定，不按最后一个算子的名称决定。

建议：保留当前实验的证据边界，不热改现役训练；下一版优先评估**预算受控、几何约束的稀疏/局部deformable cross-attention**。先用普通deformable cross-attention建立强对照，再判断GP-MSF几何配对是否有增量。不直接上53,568个BEV token全局self/cross-attention，不为去掉concat而更换head/RSSM。

## 一手来源与核验范围

1. RCFusion，IEEE TIM 2023，DOI `10.1109/TIM.2023.3280525`。出版商摘要明确：camera backbone/FPN、多尺度OFT、shared attention encoder；radar PillarNet；融合端IAM。注意shared attention encoder属于camera分支，不能自动等同融合端Transformer。
   - https://doi.org/10.1109/TIM.2023.3280525
2. 作者所在TJRadarLab的OmniHD-Scenes仓库，RCFusion/LSS baseline中的`Cross_Modal_Fusion`。这是作者团队后续公开实现，不声称其camera路径与2023年原论文逐项相同。
   - 固定代码commit `1496a5911220e0cdcf5299a78d1560fe5a90f379`
   - https://github.com/TJRadarLab/OmniHD-Scenes/blob/1496a5911220e0cdcf5299a78d1560fe5a90f379/projects/mmdet3d_plugin/rcfusion/detectors/BEVCross_modal_attention.py
   - 文件sha256 `4fb07b1edb717f31d34d38c5f528a17916c7ca9deb4a2068edf047123c2b2841`
   - https://github.com/TJRadarLab/OmniHD-Scenes （README列出RCFusion/LSS baseline）
3. RCBEVDet，CVPR 2024，第3.2节CAMF：deformable cross-attention后仍concat，再做卷积通道/空间融合。其attention不是为替代所有卷积，而是解决跨模态位置错配。
   - https://openaccess.thecvf.com/content/CVPR2024/papers/Lin_RCBEVDet_Radar-camera_Fusion_in_Birds_Eye_View_for_3D_Object_CVPR_2024_paper.pdf
4. RCBEVDet++，arXiv `2409.04979`：将CAMF扩展到sparse/object-query fusion；对齐后的稀疏多模态特征最后仍用简单linear层融合（图7标为1×1卷积）。不能把其query-based分支直接移植到本项目dense anchor head而忽略接口变化。
   - https://arxiv.org/abs/2409.04979

## RCFusion融合到底是什么

公开IAM实现对每个模态做channel-mean和channel-max，得到两张H×W图，拼成2-channel后经k×k conv与sigmoid生成空间门：

`A_C = sigmoid(conv_k([mean_ch(C), max_ch(C)]))`

`A_R = sigmoid(conv_k([mean_ch(R), max_ch(R)]))`

`C_g = C * A_R; R_g = R * A_C`

`F = Conv3x3-Norm-ReLU(concat(C_g, R_g))`

因此是**交叉空间门控**，不是QKV token cross-attention：无成对token匹配、无候选轴softmax、无attention+FFN Transformer block。空间门可看邻域，但最终乘法仍重加权当前位置，不是显式从别处读取另一个模态的value。

本地`mmdet3d/models/necks/BEVCross_modal_attention.py:13–50`就是同一forward逻辑。对固定外部文件与本地类做AST比较：`forward`函数AST完全相同；整个类不完全相同——注册器、本地可配置channel与输出256、BN设置不同，外部公开版输出384且norm_cfg由构造传入。不能宣称整文件/整类逐位一致。

由sigmoid门在0到1之间可推得：该实现只直接衰减各位置特征，缺少显式identity残差；这不证明它必然损害AP，只提示稀疏/低置信模态的门可能误抑制另一分支，需实测。项目配置键`RCFusion`只是命名，不能据此判断正在用论文IAM还是ConcatConv/GP-MSF。

## GP-MSF已经具备什么、仍缺什么

本地证据：`geometry_multiscale_fusion.py:_chunk/forward`。

- query分别来自camera/radar BEV；有多head的key映射和scaled dot-product。
- 原生radar三尺度与image P2/P3/P4；共享米制地址、学习offset、三高度、深度描述和兼容性偏置。
- 在尺度/候选/高度轴做masked softmax；有null候选和camera-only可用性。
- 消息加回两分支，最后`fusion_conv(cat([c_new,r_new]))`。

写成结构式：

`C_new = C + valid_R * W_RtoC(M_R)`

`R_new = R + valid_I * W_ItoR(M_I)`

`F = Conv3x3-Norm-ReLU(concat(C_new,R_new))`

这支持“基线保持的几何多尺度注意力残差”这个命名，不支持把它叫完整Transformer。零初始化是起始点的函数保持，不限制训练后只能做微小校正。相反，是否始终像小修补，应测更新后残差能量比、zero-message干预、预测/AP变化，而不是仅看模块图。

缺少的能力可能包括：对固定/可变形邻域的充分跨位置交互、联合query的attention+FFN更新、上下文关系建模；但未证明当前AP受其限制。几何mask/候选覆盖不足也可能是瓶颈，Transformer若沿用同一错误支持域，并不会自动补回证据。

特别注意：早期全图null权重高不能直接当失败。背景本来占多数；应分别统计GT框内、匹配positive anchor附近、背景、远距/遮挡/类别等子集的支持率、null权重与预测变化。GT只用于离线诊断，不做训练/推理路由。

### 强对照的实际增益不能夸大

RCBEVDet原文表6（nuScenes val）给出：BEVFusion式fusion为55.7 NDS/45.3 mAP；加deformable cross-attention为56.1/45.5，再加channel/spatial fusion为56.4/45.6。该消融中attention单项为+0.4 NDS/+0.2 mAP，不是论文整个系统对旧方法的全部增益。表5直接加Transformer radar backbone也仅+0.1 NDS/+0.3 mAP。证据支持“为错配引入匹配机制”，不支持“只要上Transformer就大幅涨点”。不同数据集/指标不外推为本项目AP承诺。

## Transformer应该怎么接，才适合当前项目

以下为**待验证设计建议**，不是已实现、不是论文原文方案，也不宣称已证明更优。

1. **界定职责**：新前端负责单帧空间对齐和互补信息读出；RSSM继续负责时间状态。先不把时序Transformer一起加进来，避免无法区分时空贡献。
2. **保留接口**：输出仍为B×256×248×216，交给既有RSSM/head。以concat+conv生成基础dense query是可接受的；创新不必来自删除concat。
3. **小预算注意力**：先一层pre-norm deformable cross-attention+轻量FFN；query为融合BEV，value读native radar/image levels。位置受几何投影/有界offset约束，不是全局两两匹配。Transformer只是候选实现，是否需要FFN也应单独检验。
4. **覆盖优先于“雷达非空”**：不能只为有雷达回波的格分配query；需保留camera-only路径。稀疏query应是输入可计算的有效域/相机候选与雷达支持的并集，并验证漏召回。无camera-only保障时宁可先做低分辨率dense query，不引入隐蔽的雷达触发检测器。
5. **工程预算**：先统计实际训练N4调用次数和前后向kernel/耗时；避免在Python中head×level×chunk嵌套大量小算子。仍以完整同协议DDP训练计时验证资源门，不能拿单块微基准或论文FPS背书。
6. **不立刻引入RSSM h/z引导query**：它可能形成空间前端与时间状态耦合/循环依赖，并改变论文假说；留作独立后续变量，不混进第一版空间融合对照。

容量估算（不含QKV/FFN/反向）：N=248×216=53,568，N²=2,869,530,624；显式FP16全局attention logits约5.34GiB/样本/head，四head约21.38GiB，尚未乘batch4。高效attention可避免显式存储N²，但不能消除对应全局两两匹配计算；因此该估算只否定naive显式矩阵实现，不宣称所有全局attention实现都必须用同样显存。

## 如何证明“值得上”，而不是再堆一个模块

固定同一健康入口、pretrained起点、seed、BPTT、microbatch/GA、N4与eval版本，单独登记：

- B0：ConcatConv。
- G：现有GP-MSF。
- T：普通局部/可变形cross-attention强基线，匹配输出和预算。
- GT：T加共享米制地址、跨模态配对兼容性/缺证据null处理，尽量分别消融，不一口气叠多层。

要有代价控制：参数/FLOPs不是充分条件，必须看真实step、kernel launch、显存与完整epoch时间。先验证函数/梯度/缺模态与camera-only安全，再做短更新和AP健康门；健康才开成熟窗口。不能用450iter纯资源门声称AP有效。

机制诊断至少包括目标区域候选覆盖/位移、支持与null条件分布、残差/attention消息能量、消息置零/打乱地址的输出及预测级干预。只有T优于B0才支持“局部匹配能力不足”；只有GT在T上进一步提升且消融成立，才支持几何配对的独立贡献。单seed方向性结果不直接写稳定大幅增益。

## 本次工作边界与统一口径

仅文献/作者实现/本地代码核对与设计判断。未改模型、训练配置、队列或现役进程；未启动新GPU训练/验证。

本次新增实验：区间均值ep12–16 **暂无，n=0**；全轮峰值 **暂无，epoch不适用**；best saved **暂无**。没有新val曲线/逐类别成绩可记录。现役run已有曲线继续属于训练记录原节，不在此冒充新实验。
