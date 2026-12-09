# Future DP＋独立 Release Outcome MLP

2026-11-10：落实两项已确认修改：**观测缓存与完整未来轨迹解耦**，以及**释放分支不再经过动作 Transformer**。代码放在本目录，原版 `placement_contact_ssl_orientation`、其他副本和已有权重保持不变。已提供独立训练／数据入口和[部署入口](DEPLOYMENT.md)；用户已完成本机训练，代理验证采用离线测试，未连接真实机器人。

## 新架构

默认训练配置使用 **8×8 视觉和触觉空间池化**，并用最新触觉 GRU 特征查询视觉历史。门控使用 257 维触觉条件。下方架构图和 Mermaid 图对应当前默认训练配置。

![新模型架构图](architecture/future_dp_mlp_architecture.png)

[SVG放大查看](architecture/future_dp_mlp_architecture.svg) · [PDF](architecture/future_dp_mlp_architecture.pdf) · [图解与复现](architecture/future_dp_mlp_architecture.md)

```mermaid
flowchart TD
    RGB[截至决策时刻的 RGB 历史：模型使用约5Hz] --> VE[ResNet18：每帧8×8空间Tokens]
    VE --> VT[加入相对帧龄时间编码]
    T[截至决策时刻的双指 shear_x/shear_y] --> CNN[2×2 平均降采样，双指共享 CNN，末端 8×8 池化]
    CNN --> GRU[单向 GRU：每个配对时刻一个128维 token]
    CNN --> TD[最新CNN特征减200ms前特征：256→128]
    S[最新实测 TCP/夹爪状态：约15Hz] --> O[轻量 Orientation Head]
    VT --> O
    GRU --> O
    O --> ORI[当前剩余 TCP 局部旋转：3维弧度]
    GRU --> C[Contact Head：当前接触 logit/概率]
    VT -->|K/V| VA[逐层视觉 Cross-Attention]
    GRU -->|最新 h_t 作 Q| TA[逐层触觉引导视觉 Cross-Attention]
    VT -->|K/V| TA
    GRU --> G[逐层门控：128＋128＋1＝257维]
    TD --> G
    C --> G
    N[完整16步带噪动作＋扩散步＋未来时间位置] --> Q[动作 token 的 Self-Attention]
    S --> Q
    ORI --> OP[零初始化末层的姿态条件投影]
    OP --> Q
    Q -->|Q| VA
    VA --> VN[视觉分支独立LayerNorm]
    TA --> TN[触觉引导视觉响应加触觉差分，随后 LayerNorm]
    TD --> TN
    VN --> F[门控加权＋拼接投影＋FFN/残差：4层]
    TN --> F
    G --> F
    F --> AH[动作头：预测扩散噪声]
    AH --> DDIM[10轮 DDIM：每次输出完整16步]
    DDIM --> A[16×6：相对同一实测 TCP 锚点的未来目标]
    VT --> VP[释放分支专用加权池化：128维]
    VP --> R[独立融合 MLP：266→128→1]
    GRU --> R
    S --> R
    ORI --> R
    R --> P[Sigmoid：执行固定渐进释放流程的成功概率]
```

图中两路 Cross-Attention、门控和 FFN 为动作 decoder 服务。姿态条件、接触／释放输出、门控权重和逐层触觉引导视觉响应均来自当前观测，每次采样计算一次。每轮去噪更新动作查询、动作对视觉的注意力及随后的融合和 FFN。释放概率由部署侧释放控制器转换成夹爪开口命令。

## 与原版的具体区别

| 项目 | 原版带姿态头的 SSL | 此副本 |
| --- | --- | --- |
| 动作查询语义 | 视觉块内逐次增长的因果查询前缀 | 当前快照下完整未来动作轨迹 |
| `horizon=16` | 上限；原配置实际训练 `A=2` | 每次必须为16步，与视觉频率比无关 |
| 视觉模型使用频率 | 原配置10Hz | 默认5Hz；不改变相机采集设置 |
| 状态／动作时间网格 | 原配置15Hz | 默认15Hz |
| 触觉 | 50Hz，CNN＋因果GRU | 保留；当前快照之前的有界历史 |
| 动作标签 | 查询时刻相邻步的局部增量 | 相对同一决策 TCP 锚点的未来累计目标 |
| 释放路径 | 观测查询单独前向，但共享动作 Transformer 参数 | 专用视觉池化＋融合 MLP |
| 姿态纠正头、双路 Cross-Attention、接触门控 | 有 | 保留 |

**5Hz视觉不意味着只能生成3步。** 当前决策时刻为 `t`，相机内容可以来自 `t-0.1s`；触觉和状态读取不晚于 `t` 的最新窗口。动作目标时间总是 `t+[1,...,16]/15`，最后一步约1.067秒。下一次决策可复用同一视觉内容，同时更新触觉、本体和决策快照，重新生成全部16步。执行端通常只执行最前面的目标，再滚动规划；本包不实现调度器，`control_hz` 不保证实测推理吞吐达到15Hz，也不设置机器人发送线程频率。

**动作候选的 self-attention 允许16个未来 token 相互注意。** 这是完整轨迹 DP 的联合去噪，不沿用 SSL 查询前缀的上三角因果掩码。观测仍严格因果：视觉、触觉、本体时间戳均不能超过 `snapshot_time`；不能用真实未来触觉／本体条件化本次未来动作。未来动作只是训练标签。

## 输入输出与坐标系

训练配置默认隐藏维 128、4 层、4 头、`horizon=16`、扩散训练时间步 100、DDIM 采样 10 轮。128×128 RGB 经步幅 16 的 ResNet-18 保留 8×8 原生特征图。每指的剪切场先通过 2×2 平均池化从 240×320 降到 120×160，再经共享 CNN 得到 8×10 特征图，最后池化到 8×8 并投影。两指特征拼接后送入 GRU。构造器 `visual_weights` 可显式传入本地 ResNet-18 权重路径。

| 输入 | 形状与含义 |
| --- | --- |
| `rgb` | `[B,Nv,3,Hv,Wv]`，RGB顺序、ImageNet标准化；帧数由调用方选取 |
| `shear` | `[B,Nt,2,2,Ht,Wt]`，两个手指及其 shear_x/shear_y。使用训练集统计量标准化，模型入口接收录制尺寸，编码器负责降采样。 |
| `state` | `[B,Ns,7]`，标准化TCP六维位姿＋夹爪状态；网络使用快照前最新一条 |
| `vision_times/tactile_times/state_times` | `[B,Nv/Nt/Ns]`，同一时钟相对秒，严格递增，均不晚于快照 |
| `snapshot_time` | `[B]`，当前决策时间，与最后相机帧时间分开 |
| 可选 `action_times` | `[B,16]`，必须等于快照加1至16个动作周期 |

编码接口返回 `ObservationTokens`，默认训练配置的视觉 Token 为 `[B,Nv×64,128]`，触觉 Token 为 `[B,Nt,128]`。直接构造已编码输入时，调用方须保证每个 Token 只使用时间戳处及之前的数据。

`sample_actions` 返回：`action [B,16,6]`、`action_times [B,16]`、`orientation_delta [B,3]`、`contact_probability [B]`、`ready_probability [B]`，以及对应 logits 和 `gate_weights [层数,B,16,2,128]`。`forward` 的 `epsilon` 是扩散噪声预测，不是控制目标。

动作的前3维为**当前实测TCP坐标系**下的平移；后3维为 `Log(R_anchorᵀ R_future)` 旋转向量。物理单位分别为米和弧度；训练／采样的动作需使用训练集统计量归一化／反归一化。第1至16步均相对**同一个**当前实测锚点，禁止逐步累加这些累计目标。`geometry.py` 提供 `tcp_delta_between` 和 `apply_tcp_delta` 互逆转换，SDK姿态采用 `Rz(yaw) Ry(pitch) Rx(roll)`。

`orientation_delta` 是示范中的剩余TCP姿态修正量，不是物体真实倾角。它始终使用自身预测来条件化动作和释放；真实姿态标签只参与损失。释放 MLP 的266维输入为：专用视觉池化128＋最新触觉128＋状态7＋预测姿态3。旧门控保留接触logit和概率；新动态门控只使用接触logit，sigmoid概率仍作为模型输出用于显示和接触分类。

### 200ms首尾差分、简化门控与动作注意力

默认训练配置 `config.json` 现在显式设置：

```json
{
  "temporal_gating": true,
  "difference_window_s": 0.2,
  "normalize_modality_features": true,
  "tactile_only_gating": true,
  "tactile_difference_token": true,
  "tactile_queries_vision": true
}
```

门控权重继续由动作训练学习。当前两路权重分别对应动作查询得到的视觉响应，以及触觉查询得到的视觉响应与剪切差分的组合。

双指每帧CNN输出拼为256维。设最新可用触觉帧时间为`t_last`，从当前因果历史中选择不晚于`t_last-0.2s`的最新帧`t_old`：

`delta_tactile = CNN_pair(t_last) - CNN_pair(t_old)`。

实际跨度可能略大于200ms，使用时间戳查找，不固定按十帧回退，不做未来插值、不计算GRU输出差分、不汇总均值/绝对值/峰值。浮点时间边界只允许一个可表示数值的舍入修正。若历史不足，返回零差分和`valid=false`；真实恒定信号则为零差分但`valid=true`。

触觉差分经无偏置的 `256→128→128` 小 MLP 投影，每次规划计算一次。投影既供门控使用，也加到每层触觉引导视觉响应上。历史不足时，差分向量为零。

`tactile_queries_vision=true` 时，触觉分支每层用最近有效的 GRU 输出 `h_t` 作为唯一 Q，视觉历史 Token 作为 K/V。每层结果沿 16 个动作位置广播，并在 10 轮 DDIM 中复用。没有有效触觉时，触觉分支的贡献为零。旧权重沿用动作 Q 和触觉历史 K/V。启用了差分的旧权重还会把差分附加为一个触觉 Token。

视觉分支继续用动作 Token 作 Q，带空间和时间编码的视觉历史作 K/V。姿态与释放头也使用完整视觉 Token。本体状态进入动作查询、姿态头和释放头。

每次观测的门控上下文为：

| 条件 | 默认维度 |
|---|---:|
| 最新GRU历史摘要 | 128 |
| 触觉CNN首尾差分的投影 | 128 |
| 当前接触logit | 1 |
| **合计** | **257** |

每层 `257→128→256` 门控生成 `[B,2,128]` 逐通道权重，通过分支维 Softmax 归一化，再广播到 16 个动作查询。各层门控每次规划计算一次，在 10 轮 DDIM 中复用。

两路Cross-Attention输出各自沿128维特征轴进行`LayerNorm(elementwise_affine=False)`，然后门控加权、拼接、线性投影。归一化不跨时间/模态/样本，没有可学习gain/bias，也不改变原始shear及GRU输入。无触觉时加权贡献仍严格为零。它减少幅值尺度干扰，但门控权重仍不能直接视为模态的因果贡献；后续投影与残差也会影响实际行为。

`gate_features`及各层门控属于动作分支：在`action/joint`训练，在`perception/release`冻结。差分投影现在可同时通过门控路径和动作注意力路径接收动作梯度；即使固定门控权重，差分仍能影响动作。接触、姿态和释放头不读取新增差分Token或动作门控，第二阶段的依赖冻结原则不变。

### 旧权重与重新训练

`FutureDPConfig()` 默认沿用历史结构，新的训练 JSON 打开触觉查询和 8×8 池化。旧权重完全缺少 `tactile_queries_vision`、`tactile_grid`、`vision_feature_stride` 时，加载器补为 `false`、`4`、`32`，按原结构加载。更早的门控配置也有对应的迁移规则。

触觉池化改为 8×8 后，CNN 到逐帧特征的投影层形状发生变化。输入降采样比例由 `tactile_downsample` 控制，新训练配置取 `2`。旧权重缺少该字段时按 `1` 处理，沿用全分辨率触觉。使用新配置应重新训练，部署入口按权重包里的配置选择结构。

现有采集、标注和原生历史缓存格式可以继续使用。差分在模型中由过去的CNN特征计算，不需要重建训练数据缓存；重新训练应使用新的输出目录，例如`--output outputs/future_dp_mlp_tactile_change_v1`。本次仅修改代码，没有启动正式训练。

## 缓存与异步数据

视觉使用 `visual.encode_frames(rgb)` 得到无时间编码的缓存内容 `[B,Nv,vision_grid²,128]`，在每次决策调用 `visual.position_tokens(content, vision_times, snapshot_time)` 加入当前帧龄，再作为 `encode_observations(..., vision_tokens=tokens)` 输入。动态门控模式还须同时传入 `vision_content=content` 及实际 `vision_times`。已有 RGB 帧可复用编码特征，当前决策的帧龄编码仍会更新。

触觉可用 `tactile.encode_frames(shear)` 缓存逐帧CNN特征；`encode_observations(..., frame_features=...)` 会在给定窗口上从零隐状态运行GRU。窗口长度独立于16步未来长度；不把未来16个触觉帧拼进当前窗口。缓存仅适合推理或冻结编码器的训练；编码器权重变化后必须重建特征，不能跨优化步骤复用旧特征。

模型只验证时间戳顺序和因果性。训练数据适配器默认使用4帧RGB、32对触觉、4条状态事件的过去窗口，视觉按5Hz选帧，动作查询网格15Hz，最新源数据最大帧龄0.25秒。两指触觉按因果的 `advance_both_v1` 规则配对，双方均有新帧才生成一对，保留原生采样而不强制重采样为50Hz。部署复用匹配的原生历史窗口；不能用未来一指帧补齐当前另一指。

## LeRobot 放置数据

在 `touchsensor` 环境运行 `python -m placement_future_dp_mlp.capture_lerobot`。放置入口保留 5 Hz 独立 RGB 源帧，双指原生触觉按 50 Hz 独立写盘，机械臂和夹爪反馈为 15 Hz。RealSense 驱动流和 LeRobot 回放帧表均为 30 FPS。未接触和首次接触分别按 U、T，按住 G 渐进开爪，观察结果后按 1（成功）或 2（失败）。保存后可继续下一条，按 Q 完成数据集写盘。 [采集键位与续录](../lerobot_capture/README.md)

在 `lerobot_rm65` 环境运行预处理。`--episodes` 使用从 0 开始的 episode 编号，省略时读取全部示范。

```bash
python -m placement_future_dp_mlp.train --source-format lerobot \
  --source datasets/lerobot/stable_placement_5_50_15_v1 \
  --cache datasets/future_dp_mlp_placement_5_50_15_v3 \
  --prepare-only
```

预处理使用独立保存的原生触觉流，与 5 Hz 视觉和本体历史按源时间戳对齐。以 15 Hz 查询生成相对同一 TCP 锚点的 16 步 6D 动作。接触由 U/T 标签提供。`G` 渐进开爪与 `O` 全开都可提供释放监督。开爪前明确未接触的时刻标为 `0`。成功示范的开爪前最后五张独立相机帧窗口里，已接触的时刻标为 `1`。失败示范的同一窗口标为 `0`。其余时刻保留 `-1`。未接触标签表达当前应继续夹持。成功示范的开爪前 TCP 用于姿态和目标对齐监督。归一化统计仅使用训练集，按完整 episode 分组划分。实际双指配对率以源时间戳为准。

旧 6D LeRobot 缓存须用新目录重建，以应用新的释放标签规则。训练沿用新预处理的源目录、缓存目录和 `--episodes` 参数，去掉 `--prepare-only` 即可。原始数据目录包含原生触觉文件。

### 无门控消融

使用 `--model-config placement_future_dp_mlp/config_no_gate.json` 和独立的 `--output`。配置只关闭 `contact_gating`。两路注意力响应各自归一化后直接拼接，仍由原来的线性层投影到模型维度。触觉差分、接触头、姿态头和释放头仍参与各自的计算。对照实验可复用相同的预处理缓存、episode 筛选、随机种子和训练步数。

部署脚本从 checkpoint 识别消融配置。无门控版的曲线区显示接触概率和释放成功预测概率。 [部署说明](DEPLOYMENT.md)

`config_contact_switch.json` 是无可学习门控的接触开关实验配置。动作查询视觉的分支始终参与融合。预测接触概率大于 0.5 时，第二路用最新 GRU 输出查询视觉，响应加上触觉差分后参与拼接。其余时候第二路填零。训练和部署都使用预测概率判断开关，接触损失继续直接监督接触头。

`config_contact_switch_ht.json` 用于仅比较最新 GRU 输出的版本。开启时第二路用 `h_t` 查询视觉历史，融合时直接使用注意力响应。该配置关闭 200 ms 触觉差分，并沿用接触阈值 0.5。

### 7D 夹爪动作版

`config_no_release_7d.json` 在无门控版上移除释放头。每次预测 `[B,16,7]`，前六维是相对当前 TCP 锚点的平移和旋转目标，第七维是绝对夹爪开口 `0–1`。LeRobot 预处理在每个未来动作时间取最近已记录的确认开口目标 `observation.gripper_target`；未知开口对应的动作步跳过。成功示范仍用于动作和姿态监督，接触标签继续训练接触头。

感知阶段训练接触和姿态，联合阶段再训练 7D 扩散和 TCP 姿态对齐。使用独立的 7D 缓存和输出目录。

```bash
python -m placement_future_dp_mlp.train --source-format lerobot \
  --source datasets/lerobot/stable_placement_5_50_15_v1 --episodes 19-41 \
  --cache datasets/future_dp_mlp_placement_afternoon23_no_release_7d_v1 \
  --model-config placement_future_dp_mlp/config_no_release_7d.json \
  --output outputs/future_dp_mlp_placement_afternoon23_no_release_7d_v1 \
  --two-stage-steps 1000 5000 --device cuda
```

部署时运行同一启动脚本并指定 7D 权重。模型的第七维反归一化后直接成为夹爪目标。`O` 示范会提供全开命令的阶跃标签，录制渐进开爪才有相应的渐进轨迹可学。

## 损失及可选训练模式

`training.stage_loss(model, batch, stage)` 和 `model.compute_loss(batch)` 提供可微分接口；`train.py` 提供完整训练循环。默认联合目标为：

`L = L_diffusion + 0.2 L_contact + 1.0 L_outcome + 1.0 L_orientation + 1.0 L_alignment`。

- `action [B,16,6]` 配 `action_mask bool [B,16]`；只学习有效成功示范动作。失败示范应全false。无效标签先置零再加噪，避免其通过未来token间注意力污染有效标签。
- `contact_label [B]`：1接触、0未接触、-1未知。
- `ready_label [B]`：1表示成功示范中已接触且临近开爪的窗口，0表示开爪前明确未接触或示范开爪后失败所对应的窗口，-1表示未标注。BCE 只用已知标签。
- `orientation_target [B,3]` 配 `orientation_mask bool [B]`。只监督可靠成功示范的剩余TCP局部旋转。默认绕桌面法向的twist权重0.1，需提供当前TCP局部坐标系中的单位桌面法向 `orientation_axis [B,3]`，避免无关Yaw主导。未知位置可含NaN；有效位置须有限。
- `alignment_mask bool [B,16]`：选择**生成动作应当达到对齐参考姿态**的未来时刻。必须是有效 `action_mask` 的子集，且对应样本 `orientation_mask=true`。不将16步全部拉向最终TCP，不对失败示范施加错误终点监督。
- `action_offset [6]`、`action_scale [6]`：明确的动作反归一化参数，满足 `物理动作=归一化动作×scale+offset`。scale必须有限且大于零；物理单位的旋转标签和桌面法向不随动作归一化。动作已经是物理量时也要显式传offset=0、scale=1，避免误把标准化值当弧度。

### 姿态头损失与生成动作对齐损失

`L_orientation`比较**姿态头预测的剩余旋转**与示范标签，训练姿态头／共享表示。新增的`L_alignment`比较**生成动作还原出的未来姿态**与可靠的示范对齐目标，直接反向传播到动作Transformer。即使姿态头判断正确，若生成动作没有完成纠偏，后者仍为正；没有新增损失要求姿态头把预测误差直接输出成零。

每个训练样本随机抽取扩散步k，用已有epsilon预测恢复干净动作：

`a0_hat = (a_k - sqrt(1-alpha_bar[k]) * epsilon_hat) / sqrt(alpha_bar[k])`。

再显式反归一化，取预测的局部旋转向量`r_hat_j`。所有量均在**当前实测TCP锚点坐标系**下：令`Q_j=Exp(r_hat_j)`、`Q_goal=Exp(orientation_target)`、`n=orientation_axis`，推定刚性夹持物体的底面法向为`b=Q_goal^T n`。动作执行后的预测法向为`n_hat_j=Q_j b`，单步对齐误差为：

`ell_align_j = 0.5 * ||n_hat_j - n||²`。

这等于两个单位法向夹角的`1-cos(theta)`，用平滑的向量距离避免零角处arccos的数值问题。它仅约束两个倾斜自由度，绕**桌面法向**的旋转不会产生对齐损失；没有把TCP局部Z错误地当作桌面Yaw删除。姿态头仍输出3维，保留其已有接口和弱化twist的回归损失。

高噪声步的干净动作估计较不可靠，因此实际损失为`mean_valid(alpha_bar[k] * ell_align_j)`，分母是有效未来步数，不是权重和。该权重只影响训练，不改变部署频率。`alignment_weight`默认为1.0，设为0可关闭新增项。数值和权重的有效性仍需后续训练验证，不保证真机纠偏效果。

几何损失使用**示范标签**而非姿态头自身预测作为目标；标签、桌面法向和归一化统计均停止梯度。网络前向／部署仍只读取自己的姿态预测，没有将未来目标输入模型。动作位置、夹爪输出、Diffusion Loss、接触门控和释放任务保持原有定义。

日志新增`alignment`与`alignment_count`。没有`alignment_mask`时保持旧批次兼容并返回零计数；**这代表没有启用该批次的动作对齐监督，不能当作训练效果很好**。有有效mask却缺少可靠姿态标签、法向或动作反归一化参数，会明确报错。未知标签在算术之前用掩码排除。

`configure_stage` 明确冻结依赖：`perception`训练编码器／接触／姿态／释放，冻结动作；`action`仅训练动作Transformer及条件投影，冻结全部编码器、接触、姿态和释放模块；`release`仅训练释放专用MLP及其池化；`joint`全部联合训练。模型接口不限制训练步数；训练入口默认采用下文的三阶段计划。**解耦动作融合层不等于释放分数永远不变**：联合训练中共享编码器或姿态头更新仍会改变释放分数；action模式才冻结这些依赖。

新增动作对齐项只在`action/joint`阶段计算；`perception/release`没有生成动作，不计算该项。即使action阶段冻结姿态头，动作Transformer仍直接获得对齐梯度。

使用阶段模式时，先 `configure_stage(model, stage)`，再按当前 `requires_grad` 参数创建优化器，最后调用 `stage_loss(model, batch, stage)`；阶段不匹配会报错。切换阶段后重新创建优化器，切回联合损失前先 `configure_stage(model, 'joint')`。新建模型默认可直接使用 `compute_loss` 联合目标。

`targets.future_tcp_targets` 仅提供离线共同锚点目标计算：未来时刻用不晚于目标时间且未过期的实测反馈，尾部缺失目标用mask忽略；不会修改采集数据或生成接触／释放标签。原SSL的 `[B,2,6]` 缓存不能直接输入本模型，须按完整未来网格重建标签和归一化统计量。

### 对齐标签的离线构建

`targets.future_alignment_targets(times, poses, snapshot_time, release_time, ...)`在上述未来动作基础上，增加`orientation_target`、`orientation_mask`、`orientation_axis`、`alignment_mask`和诊断字段`alignment_target_time`。输入时间为同一时钟的相对秒，TCP位姿为实测米／SDK欧拉角弧度，`release_time`为已知的开始释放时刻，`success`是整条示范的可靠结果。

只对成功示范选择**释放前最后一个新鲜TCP反馈**作为对齐参考。姿态头可在释放前学习剩余修正；动作对齐mask则只选择“该未来步的因果TCP反馈已经达到这个参考、且仍在释放前”的时刻。如果目标尚未进入16步窗口，该样本没有动作对齐项，仍可学习扩散轨迹和姿态头。稀疏反馈可能使mask全false，需要检查计数；本函数不会为了增加监督而把更早时刻强行标成已对齐。

该参考不是实际物体倾角真值。它假设物体与TCP相对姿态固定、成功示范在参考时刻底面已平行桌面，默认桌面法向为机器人记录坐标系的+Z；倾斜桌面应在训练数据配置中显式设置`table_normal_world`。没有修改采集程序或已有标注。新预处理器按同一规则构建完整未来目标和有效mask；旧缓存不会自动产生新mask。

最小批次填充示例（`batch`已包含因果观测，`offset/scale`由训练集统计得到）：

```python
import torch
from placement_future_dp_mlp.targets import future_alignment_targets

labels = future_alignment_targets(
    robot_times, robot_poses, snapshot_time, release_time,
    horizon=model.config.horizon, action_hz=model.config.control_hz,
    success=episode_success,
)
device = next(model.parameters()).device
offset = torch.as_tensor(offset, dtype=torch.float32, device=device)  # [6]
scale = torch.as_tensor(scale, dtype=torch.float32, device=device)    # [6]
physical = torch.as_tensor(labels['action'], dtype=torch.float32, device=device)
batch['action'] = ((physical - offset) / scale)[None]  # 示例B=1
batch['action_mask'] = torch.as_tensor(labels['action_mask'], device=device)[None]
batch['orientation_target'] = torch.as_tensor(labels['orientation_target'], device=device)[None]
batch['orientation_mask'] = torch.as_tensor([bool(labels['orientation_mask'])], device=device)
batch['orientation_axis'] = torch.as_tensor(labels['orientation_axis'], device=device)[None]
batch['alignment_mask'] = torch.as_tensor(labels['alignment_mask'], device=device)[None]
batch['action_offset'], batch['action_scale'] = offset, scale
losses = model.compute_loss(batch)
# 查看losses['alignment_count']，不能只看alignment的数值。
```

## 离线检查

```bash
cd /home/mingda/GBU_work/place_project
conda activate lerobot_rm65
python -m placement_future_dp_mlp
python -m unittest discover -s tests -p 'test_future_dp_mlp.py'
python -m unittest discover -s tests -p 'test_future_dp_alignment.py'
```

示例使用小型随机网络、2轮DDIM和原生触觉分辨率，仅验证前向与张量接口；默认正式配置在 `config.json`。模块入口不会启动训练或设备。可用 `FutureDPConfig(**json.load(...))` 加载配置，构建 `FutureDiffusionPolicy(config)`，调用 `encode_observations`、`sample_actions` 或 `compute_loss`。

## 两阶段训练：感知预训练后全网络联合训练

新增入口[`train_future_dp_mlp_two_stage.sh`](train_future_dp_mlp_two_stage.sh)，默认计划为
`perception → joint`，使用当前257维门控和触觉差分动作Token模型：

```bash
cd /home/mingda/GBU_work/place_project
bash placement_future_dp_mlp/train_future_dp_mlp_two_stage.sh --device cuda
```

| 阶段 | 更新次数 | 学习率 | 训练对象与损失 |
| --- | --- | --- | --- |
| perception | 3000 | 1e-4 | 视觉/触觉编码器、接触头、姿态头、独立释放头；`0.2 Contact + Outcome + Orientation` |
| joint | 10000 | 1e-4 | 全部模型参数，包括编码器、预测头、门控、差分投影、动作Transformer/输出层；现有五项损失联合优化 |

第二阶段直接解冻全部参数，继承第一阶段的感知权重；动作分支从其初始参数开始训练。
视觉编码器的BatchNorm运行统计保持原有固定规则。模型结构、五项损失、数据采样和部署接口不变。
两个阶段分别使用本阶段的验证目标选权重，不跨阶段比较总val大小。

脚本自动使用`lerobot_rm65`，默认选取明确名单
`placement_future_dp_mlp/future_dp_recordings_61_20261028.json`中的61条记录（训练43/验证9/测试9），
复用`datasets/future_dp_mlp_61_alignment_v1`，并保存到独立目录
`outputs/future_dp_mlp_tactile_change_two_stage_v1`。默认是一次新的训练，使用本地
ResNet18预训练参数；不会加载已有三阶段完整策略。现有三阶段入口及权重保留。

改变两个阶段步数时，使用新的两参数选项；以下例子共6000次更新：

```bash
bash placement_future_dp_mlp/train_future_dp_mlp_two_stage.sh \
  --device cuda \
  --two-stage-steps 1000 5000 \
  --output outputs/future_dp_mlp_tactile_change_two_stage_short_v1
```

学习率和默认步数可在[`train_two_stage_config.json`](train_two_stage_config.json)修改。
`--two-stage-steps P J`使用两阶段默认学习率1e-4/1e-4；若自定义学习率，修改配置中的
`stages`且不传步数覆盖参数。`--stage-steps P A J`仍表示原三阶段覆盖，与
`--two-stage-steps`、`--steps`互斥。

只读检查、断点恢复及导出文件：

```bash
bash placement_future_dp_mlp/train_future_dp_mlp_two_stage.sh --device cpu --inspect-only
# 恢复默认两阶段训练；路径、步数、学习率等应与中断前一致：
bash placement_future_dp_mlp/train_future_dp_mlp_two_stage.sh --device cuda \
  --resume outputs/future_dp_mlp_tactile_change_two_stage_v1/last.pt
```

阶段结束保存`stage1_perception.pt`和`stage2_joint.pt`。部署文件为
`final_bundle.pt`（最后更新）或`best_joint_bundle.pt`（第二阶段验证集最优），均使用现有
`placement_future_dp_mlp/deploy_future_dp_mlp.sh --checkpoint 权重路径 --device cuda --execute`入口。
已完成训练的目录不能通过resume开始另一轮实验；新实验需新的输出目录。

## 使用 recordings 开始训练（三阶段对照）

2026-11-10只读检查：`recordings` 中原有的61条2026-10-28记录，45条释放成功、16条失败，接触及释放标注均为COMPLETE。检查过程中该目录又新增了未标注／未结束的采集记录，因此本轮使用明确名单`placement_future_dp_mlp/future_dp_recordings_61_20261028.json`，只选这61条，不改动新增记录。按整条示范、固定种子42分层划分：训练43条、验证9条、测试9条；同一条示范不会跨集合。均值／标准差仅使用训练集，动作统计与模仿损失仅使用成功示范；失败示范参与分类监督。测试集不参与验证选权重。

```bash
cd /home/mingda/GBU_work/place_project
bash placement_future_dp_mlp/train_future_dp_mlp.sh \
  --source recordings \
  --trials-file placement_future_dp_mlp/future_dp_recordings_61_20261028.json \
  --device cuda \
  --cache datasets/future_dp_mlp_61_alignment_v1 \
  --output outputs/future_dp_mlp_61_alignment_v1 \
  --stage-steps 3000 10000 2000
```

启动脚本自动使用并激活现有`lerobot_rm65`环境，无需在当前终端切换环境。可用`POLICY_PYTHON`指定其他已安装依赖的Python。初次运行先解码数据并生成**原生分辨率float32 shear缓存**，会占用额外磁盘，之后再打印阶段训练进度；不修改原始数据。默认从本机`~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth`加载ResNet18预训练参数，不联网下载。

| 阶段 | 更新次数 | 学习率 | 损失及参数 |
| --- | --- | --- | --- |
| perception | 3000 | 1e-4 | Contact＋Outcome＋Orientation；训练共享编码器及三个预测头／释放池化 |
| action | 10000 | 1e-4 | Diffusion＋Alignment；冻结完整感知与释放依赖，训练动作Transformer和条件投影 |
| joint | 2000 | 1e-5 | 五项损失联合优化全部参数 |

`--stage-steps P A J`可修改三个阶段次数，不设10000步总上限；若需要联合训练对照，使用`--steps N`代替`--stage-steps`，以1e-4学习率仅做N次joint更新。配置文件为`train_config.json`，模型及损失权重为`config.json`。当前单样本更新保留原生双指触觉，优先保证数据接口和显存可运行性。

新缓存额外记录物理姿态标签、姿态mask、对齐mask和反归一化信息。动作对齐窗口较稀疏：action阶段50%优先抽取有效对齐窗口；joint阶段25%对齐窗口、25%已知释放结果窗口、其余均匀抽样；perception阶段一半优先抽取已知释放结果窗口。释放类别在优先抽样中均衡。验证窗口也预留分类与对齐监督，按固定噪声计算各项损失。查看`orientation_count/alignment_count/ready_count`，不要将没有标签时的零损失当作收敛。

本次时间戳级只读审计发现：训练集15条示范提供240个有效对齐窗口，验证集1条提供16个，测试集6条提供96个。其他成功示范仍参与动作模仿和姿态头训练。验证集的对齐来源较少，第一轮可用于验证流程，不能据此确认纠偏泛化能力。详情见`experiments/future_dp_training_checks/20261110/window_audit.json`；此审计没有解码全部原始数据，正式预处理仍会逐帧检查。

预处理缓存完成后可复用；源文件、标签、数据配置变化必须使用新缓存路径。损坏或未完成的缓存会拒绝复用，输出非空且未指定resume也会拒绝覆盖。只检查数据而不准备缓存／训练：

```bash
bash placement_future_dp_mlp/train_future_dp_mlp.sh --source recordings \
  --trials-file placement_future_dp_mlp/future_dp_recordings_61_20261028.json --inspect-only
# 单独完成预处理：
bash placement_future_dp_mlp/train_future_dp_mlp.sh --device cuda \
  --trials-file placement_future_dp_mlp/future_dp_recordings_61_20261028.json --prepare-only
# 恢复默认计划（须保持原来的配置、路径和步数）：
bash placement_future_dp_mlp/train_future_dp_mlp.sh --device cuda \
  --trials-file placement_future_dp_mlp/future_dp_recordings_61_20261028.json \
  --resume outputs/future_dp_mlp_61_alignment_v1/last.pt
```

产物：`metrics.jsonl`记录训练／验证五项损失及有效计数；`training_config.json`记录实际配置；`last.pt`保存优化器和随机数状态；`stage*.pt`为阶段结束断点。`best_*_bundle.pt`为各阶段按验证目标选出的模型，`final_bundle.pt`为最后一次更新的模型。最佳权重另有不可变的带步数版本，断点恢复会校验并恢复其别名，避免回退断点后误用后续权重。不同阶段损失组成不同，不横向比较阶段总val大小。

**旧模型权重不直接兼容。** 原SSL动作语义及释放融合结构已变化，不能用非严格加载隐藏差异后当作训练完成的策略。新包标识为`model_type=future_dp_mlp`，`checkpoint.load_bundle`严格加载。现已验证本机新训练的`outputs/future_dp_mlp_61_alignment_v1/final_bundle.pt`（实际训练2000／6000／2000步）。现有 `deploy_contact_ssl*.sh` 继续运行原模型，新权重使用独立入口：

```bash
bash placement_future_dp_mlp/deploy_future_dp_mlp.sh \
  --checkpoint outputs/future_dp_mlp_61_alignment_v1/final_bundle.pt \
  --device cuda --execute --record-inputs
```

完整操作流程、频率、释放规则和日志见[DEPLOYMENT.md](DEPLOYMENT.md)。本机仅完成离线接口、真实权重预检和合成联调；真机表现需实际测试。

文件：`config.py/config.json` 配置，`encoders.py` 感知，`model.py` 模型，`training.py` 损失／冻结模式，`alignment.py` 干净动作重建与可微对齐几何，`targets.py/geometry.py` 未来目标与坐标变换，`data_prepare.py/data.py` 新缓存／因果窗口，`train.py/train_config.json` 训练入口／计划，`checkpoint.py` 权重包，`__main__.py` 离线示例。`source_manifest.json` 记录最初复制／改编来源的SHA-256，不代表本副本此后未修改。
