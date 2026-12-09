# 多模态未来轨迹 DP 模型架构

## 总体框架与解码器细节

以下两图对应 [仅使用最新触觉表示的接触开关配置](../config_contact_switch_ht.json)。

![图 1，机器人放置的总体框架](future_dp_overview.png)

**图 1　总体框架。** 双指剪切历史经共享 CNN 和单向 GRU 得到最新触觉表示 $h_t$。模型结合视觉、触觉和本体状态规划未来 16 个 TCP 目标。独立释放头估计从当前状态开始渐进释放后，物体最终稳定放置的概率。[可编辑 SVG](future_dp_overview.svg) · [矢量 PDF](future_dp_overview.pdf)

![图 2，动作和触觉查询共享视觉记忆](future_dp_decoder.png)

**图 2　动作解码器。** 动作查询始终读取视觉历史。有触觉样本且接触概率大于 0.5 时，第二路用 $h_t$ 查询同一组视觉 token，得到的响应沿 16 个动作位置广播。两路分别归一化后直接拼接、投影。开关关闭时，触觉引导支路在拼接处填零。[可编辑 SVG](future_dp_decoder.svg) · [矢量 PDF](future_dp_decoder.pdf)

## 默认训练配置的原版全量架构图

本图对应 `placement_future_dp_mlp/config.json` 的默认训练架构，更新于 2026-11-20。部署时由权重包选择模型结构。 [部署说明](../DEPLOYMENT.md)

![多模态未来轨迹DP模型架构](future_dp_mlp_architecture.png)

[SVG：放大查看、编辑文字](future_dp_mlp_architecture.svg) · [PDF：打印、插入报告](future_dp_mlp_architecture.pdf) · [PNG：高清预览](future_dp_mlp_architecture.png)

## 主要信息流

1. **视觉编码**。128×128 RGB 经总步幅为 16 的 ResNet-18 得到 8×8 特征图，每帧生成 64 个 128 维 Token，并加入空间位置和帧龄编码。默认 4 帧共 256 个视觉 Token。已有图像的内容特征可缓存复用。
2. **触觉编码**。每指的有符号剪切场先用 2×2 平均池化从 240×320 降到 120×160，再经四层步幅为 2 的共享 CNN 得到 8×10 空间特征。末端池化至 8×8 并投影至每指 128 维，双指拼接为 256 维。单向 GRU 沿时间处理，取最新时刻投影后的 128 维特征 $h_t$。约 200 ms 的首尾差分 $Delta f_t$ 从 GRU 前的逐帧 CNN 特征计算。
3. **接触与姿态**。接触头从 $h_t$ 得到 logit $ell_t$，经 Sigmoid 得到接触概率。姿态头从视觉、触觉和本体状态预测 TCP 局部 3 维剩余旋转修正量，作为动作与释放分支的条件。
4. **动作规划**。16 个候选动作在 Self-Attention 中相互可见。视觉 Cross-Attention 用动作作 Q、视觉历史作 K/V。触觉分支用 $h_t$ 作 Q、视觉历史作 K/V，再把 $Delta f_t$ 加到该响应上。每层门控从 $[h_t,\Delta f_t,\ell_t]$ 得到逐通道权重。两路响应独立归一化后加权、拼接、投影，再经 FFN 更新动作 Token。触觉引导响应和门控每次规划计算一次，供 DDIM 各轮复用。最终输出 16 个相对同一实测 TCP 锚点的 6 维目标。
5. **独立释放**。专用视觉池化、最新触觉、状态和预测姿态拼成 266 维，由独立 MLP 预测执行渐进释放后的成功概率。部署侧的渐进释放控制器根据该概率生成夹爪开口目标。

图中的 5 Hz 视觉、50 Hz 触觉和 15 Hz 动作网格为默认模型配置。LeRobot 放置流程保留 5 Hz 独立视觉帧与标称 50 Hz 原生触觉。部署默认以 15 Hz 发送 TCP 目标，实际吞吐以运行日志为准。

姿态头损失监督剩余旋转修正量，动作对齐损失直接监督从噪声预测还原的动作轨迹。两项都使用可靠示范参考。 [接口与损失](../README.md)

## 复现与核对

```bash
cd /home/mingda/GBU_work/place_project
conda activate lerobot_rm65
python placement_future_dp_mlp/architecture/draw_future_dp_mlp.py
```

生成器输出 SVG、PNG、PDF 及附有配置、源码 SHA-256 和连线清单的 JSON。导出前会自动检查文字边界。 [核对清单](future_dp_mlp_architecture.json)
