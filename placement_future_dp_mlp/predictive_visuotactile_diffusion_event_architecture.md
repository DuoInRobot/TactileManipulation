# 预测式视触觉条件化 Diffusion Transformer Policy + Event

## 模型架构与 Agent 复现任务书

> **采用方案 A：Visual Tokens 与 Predicted Tactile Tokens 直接作为
> Diffusion Transformer 的 Cross-Attention Condition。**
>
> 本方案不实现 PACE 原始 Phase，也不实现 PACE 原始 Pred（从动作 Decoder
> 隐藏状态预测触觉、仅作辅助训练且推理时可移除的头）。本文的 Future
> Tactile Predictor
> 是独立的条件构建模块：训练时由未来真实触觉监督，推理时仍然运行，其输出直接参与动作生成。

------------------------------------------------------------------------

## 1. 研究目标与模块分工

实现一个面向接触丰富操作的预测式视触觉条件化扩散策略：

**Predictive Visuo-Tactile Conditioned Diffusion Transformer Policy with
Event-Driven Action Refinement**

系统包含三条主要推理通路：

1.  **预测式条件构建**：RGB + 当前本体状态 → Vision Encoder → Visual
    Tokens；同时由 Future Tactile Predictor 预测未来触觉 Tokens。两类
    Tokens 与本体状态 Token 融合为 Condition Tokens。
2.  **基础动作生成**：带噪动作序列 + 扩散步嵌入 + Condition Tokens →
    Diffusion Transformer → 基础动作序列 `A_base`。
3.  **真实触觉修正**：真实双指剪切力历史 → Tactile Encoder → Event
    Gate + Residual → 动作修正 `ΔA`，仅修正动作序列前缀，得到
    `A_final`。

核心定义：

\[ A\_{`\mathrm{final}`{=tex}} =
A\_{`\mathrm{base}`{=tex}}(Z_V,`\hat `{=tex}Z_T,Z_S)
+`\Delta `{=tex}A\_{`\mathrm{event}`{=tex}}(T\_{`\mathrm{actual}`{=tex}})
\]

其中预测触觉负责生成条件，真实触觉负责反馈修正。两条触觉通路不可混淆。

### 1.1 明确不实现

-   不实现 PACE 原始 Phase（EMA + MLP + FiLM）。
-   不实现 PACE 原始 Pred 辅助头。
-   不允许未来真实触觉进入推理模型输入。
-   不允许未来专家动作或未来本体状态进入触觉预测器。
-   不将 Event 写成"检测到 Event 就回缩"的人工规则。
-   不把 Event 设计成第二个完整动作生成器。
-   不根据张量维度猜测动作的物理含义；必须读取数据适配器和 metadata。

------------------------------------------------------------------------

## 2. 总体架构图

``` mermaid
flowchart TD
    RGB[RGB 历史图像] --> VE[Vision Encoder]
    STATE[当前/历史本体状态] --> PE[Proprioception Encoder]
    VE --> VT[Visual Tokens]
    VE --> FTP[Future Tactile Predictor]
    PE --> FTP
    FTP --> PTT[Predicted Future Tactile Tokens]
    VT --> FUSION[Condition Token Fusion]
    PTT --> FUSION
    PE --> FUSION
    FUSION --> CT[Condition Tokens]

    NOISE[带噪动作序列 A_k] --> DTP[Diffusion Transformer Policy]
    STEP[Diffusion Step Embedding k] --> DTP
    CT -->|每层 Cross-Attention| DTP
    DTP --> BASE[基础动作序列 A_base]

    TH[真实双指剪切力图历史] --> TE[Tactile Encoder]
    TE --> HIST[触觉历史特征]
    TE --> DIFF[触觉首尾差分特征]
    HIST --> EVENT[Event Module: Gate + Residual]
    DIFF --> EVENT
    EVENT --> DELTA[动作修正 ΔA]
    BASE --> ADD((+))
    DELTA --> ADD
    ADD --> FINAL[最终动作序列 A_final]

    FUTURE[真实未来触觉图] -. 仅训练监督 .-> FTP
    EXPERT[专家动作序列] -. 扩散训练监督 .-> DTP
    EXPERT -. Event 最终动作监督 .-> FINAL
```

### 2.1 推理与训练信息流

  信息                        训练阶段         推理阶段
  --------------------------- ---------------- ------------------
  当前及历史 RGB              输入             输入
  当前本体状态                输入             输入
  当前及历史真实触觉          Event 输入       Event 输入
  未来真实触觉                仅作预测目标     不可用、不可输入
  专家动作                    仅作动作监督     不可用、不可输入
  预测未来触觉 Tokens         Condition 输入   Condition 输入
  `A_base`、`ΔA`、`A_final`   计算损失         生成并输出

------------------------------------------------------------------------

## 3. 数据接口与时间对齐

### 3.1 输入张量

建议的数据接口：

  ------------------------------------------------------------------------------
  字段                    推荐形状                说明
  ----------------------- ----------------------- ------------------------------
  `rgb`                   `[B,Nv,3,Hv,Wv]`        RGB 历史图像

  `state`                 `[B,Ns,Ds]`             本体状态历史，`Ds` 由数据定义

  `tactile_history`       `[B,Nt,2,2,Ht,Wt]`      双指、shear-x/y 的真实触觉历史

  `future_tactile`        `[B,Np,2,2,Ht,Wt]`      未来触觉监督标签，仅训练使用

  `expert_action`         `[B,Ha,Da]`             专家动作序列，仅训练使用

  时间戳                  对应各模态              必须可转换到统一时钟
  ------------------------------------------------------------------------------

触觉维度中的两个 `2` 分别代表左右手指，以及
shear-x/shear-y。保留左右指身份、剪切分量符号和时间顺序，不要把左右指简单平均。

### 3.2 时间因果性

对当前决策时刻 `t`：

-   RGB、本体状态和 Event 触觉历史的时间戳必须 `<= t`。
-   Future Tactile Predictor 只接收当前及过去的视觉、本体状态。
-   `future_tactile` 只允许进入预测损失。
-   `expert_action` 只允许进入扩散损失和 Event 最终动作损失。
-   禁止按数组索引直接配对不同频率的数据，必须按时间戳对齐。
-   缺失或超出最大允许年龄的未来触觉标签必须通过 mask 屏蔽。

### 3.3 预测时间网格

预测器输出未来多个时间点：

``` text
predicted_tactile_tokens: [B, Np, Dt]
```

`Np` 不必等于动作 horizon。建议在配置文件中显式定义未来偏移，例如：

``` yaml
tactile_prediction_offsets_s: [0.1, 0.2, 0.3, 0.4]
```

此处只是起始实验配置，必须根据真实触觉采样频率、动作频率和任务时域确定。每个预测目标必须通过时间戳找到对应的真实未来触觉帧或时间窗口特征。

------------------------------------------------------------------------

## 4. Vision Encoder

### 输入

-   当前及历史 RGB 图像。
-   相机数量、顺序、图像尺寸和预处理配置必须来自数据集配置。

### 功能

提取物体、目标区域、接触几何、末端与物体相对关系等场景信息。不要将
Vision Encoder 描述为直接测量真实力；物理接触特征由 Future Tactile
Predictor 学习预测。

### 输出

``` text
visual_tokens: [B, Nv_tokens, D]
```

多帧输入应保留时间位置编码；多相机输入应保留相机身份编码。`D`
是模型隐藏维度，由配置统一管理。

------------------------------------------------------------------------

## 5. Proprioception Encoder

输入由实际数据决定，可以包括 TCP
位姿、关节位置、夹爪开口及可靠的速度信息。连续变量使用训练集统计量归一化。

输出：

``` text
proprio_token: [B, 1, D]
```

使用 MLP 将本体状态映射到隐藏维度 `D`。本体状态同时用于未来触觉预测和
Diffusion Transformer 条件。Agent 必须明确状态字段究竟是
TCP、关节还是两者，不能仅凭 `state_dim` 推断语义。

------------------------------------------------------------------------

## 6. Future Tactile Predictor（关键条件模块）

### 6.1 模块定位

它不是 PACE 原始 Pred。它的输出在训练和推理阶段都存在，并直接进入
Diffusion Transformer 的 Condition Tokens。

-   训练：根据当前视觉和本体状态预测未来触觉特征，未来真实剪切力图提供监督。
-   推理：仅根据当前及过去视觉和本体状态预测未来触觉特征；不使用未来真实触觉。

本轮确定的输入是 **Vision + 当前
Proprioception**。不要擅自将未来专家动作加入预测器输入，否则会改变当前方案。

### 6.2 输入与输出

输入：

``` text
visual_tokens: [B, Nv_tokens, D]
proprio_token:  [B, 1, D]
```

输出：

``` text
predicted_tactile_tokens: [B, Np, Dt]
```

建议先对视觉 Tokens 做 Attention Pooling
或学习型池化，得到全局视觉上下文；再与本体 Token
融合，并加入未来时间偏移 Embedding。使用 MLP 或轻量 Transformer
预测每个未来时间点的触觉 Token。

``` text
Visual Tokens -> Visual Pooling ----┐
                                    ├-> Context Fusion
Proprio Token -> Proprio MLP -------┘
                                           +
                                  Future Time Embedding
                                           |
                                  Tactile Predictor
                                           |
                           Predicted Tactile Tokens
```

### 6.3 未来触觉目标编码

未来真实剪切力图经过 Tactile Target Encoder：

``` text
future_tactile_maps
    -> Tactile Target Encoder
    -> target_tactile_tokens [B,Np,Dt]
```

预测 Token 与目标 Token 必须处于同一特征空间。

第一版优先使用冻结的 Target Encoder，或使用 EMA Teacher
Encoder，避免预测头与目标编码器同时自由变化导致表征塌缩。若复用 Event
Tactile Encoder，必须明确其冻结/更新策略、预处理和 checkpoint 版本。

### 6.4 预测损失

建议使用带 mask 的 Smooth L1 / Huber：

\[ `\mathcal `{=tex}L\_{`\mathrm{tactile}`{=tex}}=
`\frac{\sum_{b,k}m_{b,k}
\operatorname{Huber}(\hat z^T_{b,k},z^{T,target}_{b,k})}`{=tex}
{`\sum`{=tex}*{b,k}m*{b,k}+`\epsilon`{=tex}} \]

必须按未来时间偏移分别记录预测误差。无效标签不能参与损失。

------------------------------------------------------------------------

## 7. Condition Token Fusion

输入：

``` text
visual_tokens:             [B,Nv_tokens,D]
predicted_tactile_tokens:  [B,Np,Dt]
proprio_token:             [B,1,D]
```

将预测触觉投影到 `D` 维，再加入 modality/type embedding 和必要的时间
embedding。第一版使用 Token 拼接：

\[ C=`\operatorname{Concat}`{=tex}(Z_V,`\hat `{=tex}Z_T,Z_S) \]

输出：

``` text
condition_tokens: [B,Nc,D]
```

其中 `Nc = Nv_tokens + Np + 1`（采用一个本体 Token 时）。

Condition Tokens 必须在 Diffusion Transformer **每个去噪 Block** 中通过
Cross-Attention 使用，而不是只在模型输入端拼接一次。

------------------------------------------------------------------------

## 8. Diffusion Transformer Policy

### 8.1 职责

替代 ACT，生成完整基础动作序列 `A_base`。不使用 ACT CVAE latent、KL loss
或 ACT Decoder。采用条件扩散训练和多步去噪采样。

### 8.2 动作定义

动作维度与物理语义必须从所选数据集和 action metadata 中确认。

如果使用 `placement_future_dp_mlp` 的既有动作约定，则默认：

-   horizon = 16；
-   action_dim = 6；
-   每一步是相对于同一个当前实测 TCP 锚点的位姿增量；
-   前 3 维是当前 TCP 局部坐标系下的平移增量，单位 m；
-   后 3 维是 SO(3) 相对旋转向量，单位 rad；
-   16 步均相对同一个锚点，不可把前一步预测目标当作下一步增量。

如果使用其他数据集，必须读取其 action convention，不能直接套用以上约定。

### 8.3 扩散训练

专家动作序列标准化后记为：

\[
A_0`\in`{=tex}`\mathbb `{=tex}R\^{B`\times `{=tex}H_a`\times `{=tex}D_a}
\]

采样高斯噪声和扩散步：

\[ `\epsilon`{=tex}`\sim`{=tex}`\mathcal `{=tex}N(0,I) \]

\[ A_k=`\sqrt{\bar\alpha_k}`{=tex}A_0+
`\sqrt{1-\bar\alpha_k}`{=tex}`\epsilon`{=tex} \]

模型输入： - noisy action tokens `A_k`； - diffusion step embedding
`k`； - condition tokens `C`。

噪声预测：

\[
`\hat`{=tex}`\epsilon`{=tex}=`\epsilon`{=tex}\_`\theta`{=tex}(A_k,k,C)
\]

扩散损失：

\[ `\mathcal `{=tex}L\_{`\mathrm{diff}`{=tex}}=
`\mathbb `{=tex}E`\left[\|\epsilon-\epsilon_\theta(A_k,k,C)\|_2^2\right]`{=tex}\]

对没有有效未来动作标签的时间步使用 mask。动作归一化统计只由训练集拟合。

### 8.4 Denoising Transformer Block

每个 Block 至少包括：

1.  Action Self-Attention：未来动作 Token 之间交互；
2.  Condition Cross-Attention：动作 Token 作为 Query，Condition Tokens
    作为 Key/Value；
3.  MLP / Feed Forward；
4.  残差连接和 LayerNorm（可采用 Pre-LN）。

扩散步嵌入通过明确的条件方式进入每层，例如 AdaLN
或加法投影。所有维度由配置统一控制。

### 8.5 采样

推理时初始化高斯噪声 `A_K`，固定当前 Condition Tokens，按 DDPM 或 DDIM
scheduler 迭代去噪，输出 `A_base`。配置必须保存
scheduler、训练步数、推理步数、噪声
schedule、预测目标类型和动作归一化统计。

扩散去噪步数不是机器人控制频率。

------------------------------------------------------------------------

## 9. 真实触觉 Tactile Encoder

输入：

``` text
tactile_history: [B,Nt,2,2,Ht,Wt]
```

使用 CNN 对双指剪切力图编码。可以共享左右指 CNN
权重，但必须保留左右指身份、shear-x/y 分量和时间顺序。

输出：

``` text
tactile_history_features: [B,Nt,De]
```

此分支使用真实触觉历史，服务于 Event。不要用预测触觉替代 Event
的真实反馈输入。

------------------------------------------------------------------------

## 10. Event Gate + Residual

### 10.1 Gate

从触觉历史特征计算首尾差分：

\[ `\Delta `{=tex}z_T=z\_{last}-z\_{first} \]

以及差分幅值：

\[ r_T=\|`\Delta `{=tex}z_T\|\_2 \]

拼接后输入 Gate MLP：

\[
g=`\sigma`{=tex}(MLP\_{gate}(\[`\Delta `{=tex}z_T`\parallel `{=tex}r_T\]))
\]

推荐输出：

``` text
gate: [B, Da]
```

Gate 表示各动作维度的连续修正强度，不是事件类别分类器。

### 10.2 Residual

Residual 分支读取完整触觉历史：

\[ R=MLP\_{residual}(Z\_{hist}) \]

输出：

``` text
residual: [B,K_event,Da]
```

`K_event` 是修正前缀长度，第一版建议默认 5，必须可配置。

### 10.3 修正公式

\[ `\Delta `{=tex}A=g\[:,None,:\]`\odot `{=tex}R \]

\[ A\^{final}*{0:K}=A\^{base}*{0:K}+`\Delta `{=tex}A \]

\[ A\^{final}*{K:H}=A\^{base}*{K:H} \]

无效或缺失触觉时：

\[ `\Delta `{=tex}A=0,`\qquad `{=tex}A^{final}=A^{base} \]

### 10.4 动作空间一致性

`A_base` 与 `ΔA`
必须处于同一动作表示和归一化空间。推荐先在标准化动作空间中进行残差相加，最后统一反归一化。

若动作是 TCP 6D 相对位姿，旋转三维是 SO(3)
旋转向量。逐分量相加只适合作为局部小修正近似，必须限制修正范围并做数值检查；大幅姿态修正应考虑严格的
SE(3) 变换组合。

------------------------------------------------------------------------

## 11. 分阶段训练

为避免 Diffusion 与 Event
仅依赖最终动作误差而产生动作分解不可辨识问题，第一版必须分阶段训练。

### Stage 1：预测式条件化 Diffusion Policy

训练： - Vision Encoder； - Proprioception Encoder； - Future Tactile
Predictor； - Condition Fusion； - Diffusion Transformer。

损失：

\[ `\mathcal `{=tex}L\_{stage1}=
`\mathcal `{=tex}L\_{`\mathrm{diff}`{=tex}}+
`\lambda`{=tex}*T`\mathcal `{=tex}L*{`\mathrm{tactile}`{=tex}} \]

未来真实触觉只用于 `L_tactile`，推理时预测器仍然保留并生成 Condition
Tokens。

### Stage 2：冻结基础策略，训练 Event

加载 Stage 1 checkpoint，冻结视觉、本体、预测器、Condition Fusion 和
Diffusion Transformer。训练 Event Tactile Encoder（若独立）、Gate 和
Residual。

\[ A^{final}=A^{base}+`\Delta `{=tex}A \]

\[ `\mathcal `{=tex}L\_{final}= \|A^{final}-A^{expert}\|\_{1,valid} \]

可增加修正量正则：

\[ `\mathcal `{=tex}L\_{res}=\|`\Delta `{=tex}A\|\_1 \]

以及无明显触觉变化时的安静约束：

\[ `\mathcal `{=tex}L\_{quiet}=(1-q_t)\|`\Delta `{=tex}A\|\_1 \]

`q_t` 应由训练集触觉变化统计构造连续事件强度或有效事件
mask，阈值需验证集调参，不可随意硬编码。

\[ `\mathcal `{=tex}L\_{stage2}= `\mathcal `{=tex}L\_{final}+
`\lambda`{=tex}*R`\mathcal `{=tex}L*{res}+
`\lambda`{=tex}*Q`\mathcal `{=tex}L*{quiet} \]

Stage 2 中基础策略已冻结，因此 `A_base`
的动作误差只作为诊断指标，不应误当作能更新基础策略的损失。

### Stage 3：可选联合微调

仅在前两阶段稳定后执行。使用较小学习率，保留扩散损失、触觉预测损失和最终动作损失；比较微调前后的基础动作与最终动作质量。第一版不是必须完成。

------------------------------------------------------------------------

## 12. 推理流程

每个决策时刻：

1.  收集当前及过去 RGB、本体状态和真实触觉历史。
2.  Vision Encoder 输出 Visual Tokens。
3.  Proprioception Encoder 输出 Proprio Token。
4.  Future Tactile Predictor 预测未来触觉 Tokens。
5.  Condition Fusion 构建 Condition Tokens。
6.  Diffusion Transformer 多步去噪生成 `A_base`。
7.  Tactile Encoder 编码真实触觉历史。
8.  Event Gate + Residual 生成 `ΔA`。
9.  仅修正前缀，得到 `A_final`。
10. 反归一化并交给机器人控制/桥接层。

参考伪代码：

``` python
def predict_action(batch):
    visual_tokens = vision_encoder(batch.rgb)
    proprio_token = proprio_encoder(batch.state)

    predicted_tactile_tokens = tactile_predictor(
        visual_tokens, proprio_token
    )

    condition_tokens = condition_fusion(
        visual_tokens,
        predicted_tactile_tokens,
        proprio_token,
    )

    base_action = diffusion_policy.sample(condition_tokens)

    tactile_features = tactile_encoder(batch.tactile_history)
    gate = event_gate(tactile_features)
    residual = event_residual(tactile_features)

    delta_action = gate[:, None, :] * residual
    final_action = apply_prefix_correction(
        base_action, delta_action, prefix_length=event_prefix
    )
    return final_action
```

正式实现必须补齐 mask、时间戳、归一化、设备、checkpoint 和异常输入处理。

------------------------------------------------------------------------

## 13. 数据划分与防止泄漏

-   按完整 Episode 划分 train/validation/test，禁止把同一 Episode
    的相邻窗口拆到不同集合。
-   未来触觉监督按真实时间戳对齐，不按数组下标配对。
-   Predictor 的输入函数不得接收未来触觉、未来状态或未来专家动作。
-   将模型输入与训练目标分开存放：

``` python
model_inputs = {
    "rgb": ...,
    "state": ...,
    "tactile_history": ...,
}

training_targets = {
    "future_tactile": ...,
    "expert_action": ...,
}
```

推理接口不得出现 `future_tactile` 和 `expert_action` 参数。

------------------------------------------------------------------------

## 14. 必须实现的消融实验

  实验                         Visual Condition   预测触觉 Condition   Event
  ---------------------------- ------------------ -------------------- -------
  A：Diffusion Baseline        有                 无                   无
  B：Diffusion + Event         有                 无                   有
  C：Predictive VT Diffusion   有                 有                   无
  D：完整模型                  有                 有                   有

至少报告： - 扩散噪声预测验证损失； -
按未来时间偏移拆分的触觉预测误差； - `A_base` 动作误差； - `A_final`
动作误差； - Event 修正量的均值、方差和峰值； - Event
修正方向与专家动作残差的关系； - 完整 Episode 的任务成功率； -
有可靠标签时，分别统计碰撞、卡滞、滑动阶段的表现。

重点比较 B vs A、C vs A、D vs C、D vs B。

------------------------------------------------------------------------

## 15. Agent 实施顺序

### Phase 0：仓库和数据审查

-   阅读现有模型、数据适配器、动作定义、归一化、训练和推理代码。
-   明确各模态真实形状、单位、时间戳和坐标系。
-   明确当前选用哪个 action convention。
-   先输出 `IMPLEMENTATION_AUDIT.md`，列出可复用模块、缺失组件和风险。
-   不覆盖已有 checkpoint，不删除旧实现。

### Phase 1：未来触觉预测

-   实现目标触觉编码器和预测器。
-   实现时间戳对齐、预测偏移和 mask。
-   单独训练并验证预测效果。
-   测试未来信息没有泄漏。

### Phase 2：Diffusion Transformer

-   实现动作扩散训练和采样。
-   实现每层 Cross-Attention Condition。
-   接入 Visual、Predicted Tactile 和 Proprio Tokens。
-   完成预测触觉 Condition 的消融。

### Phase 3：Event

-   实现双指触觉 CNN Encoder。
-   实现首尾差分 Gate 和完整历史 Residual。
-   实现前缀修正与无效触觉回退。
-   冻结基础策略训练 Event。
-   检查 Event 是否学到数据驱动的局部修正，而不是固定回缩。

### Phase 4：集成与验证

-   统一 checkpoint、配置和归一化统计。
-   实现逐 Episode 离线 replay。
-   记录 `A_base`、`ΔA`、`A_final` 和预测触觉。
-   检查推理不依赖未来触觉。
-   检查输出动作与机器人桥接接口的物理语义一致。

建议目录（可按现有仓库调整）：

``` text
models/
  vision_encoder.py
  proprio_encoder.py
  tactile_encoder.py
  future_tactile_predictor.py
  condition_fusion.py
  diffusion_transformer.py
  event_module.py
data/
  dataset.py
  alignment.py
  normalization.py
training/
  train_tactile_predictor.py
  train_diffusion.py
  train_event.py
  finetune_joint.py
inference/
  policy.py
  replay.py
configs/
tests/
IMPLEMENTATION_AUDIT.md
README.md
```

------------------------------------------------------------------------

## 16. 验收清单

-   [ ] Vision Encoder 输出视觉 Tokens。
-   [ ] Future Tactile Predictor
    仅使用当前视觉和本体状态预测未来触觉特征。
-   [ ] 未来真实触觉只作为训练监督。
-   [ ] 预测触觉 Tokens 在推理时直接进入 Diffusion Transformer 每层
    Cross-Attention。
-   [ ] Diffusion Transformer 支持噪声预测训练和多步去噪采样。
-   [ ] 输出基础动作序列 `A_base`。
-   [ ] Event 使用真实双指剪切力历史。
-   [ ] Gate 使用触觉变化特征，Residual 使用完整触觉历史。
-   [ ] Event 只修改指定前缀，其余动作保持不变。
-   [ ] 无效触觉安全回退到 `A_base`。
-   [ ] `A_base`、`ΔA`、`A_final` 的动作定义和归一化约定一致。
-   [ ] Episode 级数据隔离。
-   [ ] 通过未来信息泄漏、张量形状、动作 convention、前缀修正和
    checkpoint 测试。
-   [ ] 不包含 PACE 原始 Phase 和 PACE 原始 Pred。
-   [ ] 不存在硬编码的 Event 回缩动作。

------------------------------------------------------------------------

## 17. 必须向用户确认、不得自行猜测的事项

若现有数据不能确定以下信息，Agent 必须在 `IMPLEMENTATION_AUDIT.md`
中列出并询问用户：

1.  RGB 相机数量、分辨率、帧率和相机顺序。
2.  双指触觉图尺寸、shear-x/y 顺序、单位、符号约定和采样率。
3.  本体状态具体字段、单位、坐标系。
4.  专家动作维度、物理语义、单位、时间语义和参考锚点。
5.  未来触觉预测时间偏移和最大允许时间对齐误差。
6.  目标 Tactile Encoder 是否有可复用权重。
7.  Event 前缀长度是否固定为 5。
8.  机器人桥接层接收 TCP 绝对目标、TCP 增量还是关节命令。

**不得根据图片、变量名或张量维度自行推断物理语义。**

------------------------------------------------------------------------

## 18. 方法总结

本方法建立两条职责不同的触觉信息通路：

\[ `\text{Visual + Proprioception}`{=tex} `\rightarrow`{=tex}
`\text{Predicted Future Tactile}`{=tex} `\rightarrow`{=tex}
`\text{Diffusion Condition}`{=tex} \]

\[ `\text{Actual Tactile History}`{=tex} `\rightarrow`{=tex}
`\text{Event Gate + Residual}`{=tex} `\rightarrow`{=tex}
`\Delta `{=tex}A \]

最终：

\[ `\boxed{
A_{\mathrm{final}}=
A_{\mathrm{base}}(Z_V,\hat Z_T,Z_S)
+\Delta A_{\mathrm{event}}(T_{\mathrm{actual\ history}})
}`{=tex} \]

视觉预测潜在接触并为动作生成提供条件；扩散策略生成基础动作；真实触觉反馈通过
Event 对短时动作进行局部修正。这就是 Agent
需要复现的模型结构和方法边界。
