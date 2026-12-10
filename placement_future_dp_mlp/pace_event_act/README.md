# 双指剪切力图 + ACT + Event

![模型架构](architecture.svg)

[高清架构图 PNG](architecture.png) · [可编辑 SVG](architecture.svg)

一个独立的 PyTorch 策略包。当前仓库的放置策略使用扩散解码器，本目录依据任务书实现 ACT 风格的 CVAE–Transformer 与双指 Event。RGB 和本体状态决定基础动作，剪切反馈只修改动作段的前缀。

## 模型接口

| 输入或输出 | 默认形状 | 含义 |
|---|---|---|
| `rgb`、`state` | `[B,2,3,Hv,Wv]`、`[B,7]` | 当前多相机 RGB，经 ImageNet 均值和标准差归一化；本体状态按训练集统计量归一化 |
| `shear` | `[B,4,2,2,Hs,Ws]` | 旧到新、左到右、每指两个有符号的剪切分量。每指每通道独立归一化 |
| `expert`、`valid` | `[B,20,Da]`、`[B,20]` | 从当前步开始的专家命令。布尔掩码 True 表示有标签 |
| `base`、`corrected` | `[B,20,Da]` | 同一归一化空间中的基础动作和修正动作 |
| `gate`、`correction` | `[B,Da]`、`[B,5,Da]` | 每个动作维的连续门控、实际加到前五步的修正量 |

默认使用共享 ResNet-18 空间特征、二维位置编码和相机标识。后验编码器从本体和有效专家动作估计 32 维高斯潜变量，推理用零向量。观测编码器和后验编码器各 4 层，动作解码器 7 层，隐藏维 512，8 头，前馈维 3200。视觉骨干从随机权重训练。所有参数和可覆盖的维度见 [model.py](model.py)。

双指各帧共享三层 CNN 和 2×2 池化，每指输出 64 维。门控只读取编码后的首尾差及其模长，残差头读取完整四帧。联合损失为有效位置上的动作 L1 加 10 倍 KL。使用 `model.eval()` 并省略 `expert` 即走部署先验。传入 `use_event=False` 可对同一模型关闭 Event。`shear=None` 或批内 `shear_valid=False` 的样本回退到基础动作。

## 数据交接

将完整 episode 分到 `episodes/train/`、`episodes/val/`，可另设 `episodes/test/`。每条轨迹保存成一个独立 NPZ，文件名作为 episode ID。下面是本包的数据接口。

| NPZ 键 | 内容 |
|---|---|
| `time` | `[N]`，同一 episode 内的控制时刻，单位秒。建议使用相对时间和 float64 |
| `rgb` | uint8 `[N,V,3,Hv,Wv]`，固定相机顺序，导出时对每个控制时刻选截至此时的最近图像 |
| `state`、`action` | `[N,Dq]`、`[N,Da]`。前者是截至此时的最近实测状态，后者是该控制步实际发出的命令，采用跨查询可直接集成的共同坐标系 |
| `left_time`、`right_time` | 各指的采集时间，单位秒，与控制时刻同一时钟 |
| `left`、`right` | 分别为 `[N指,Cs,Hs,Ws]`，默认通道顺序为剪切 x、y；支持两指独立时间轴 |

两指分别按目标时刻向过去取样。20 Hz 时取最近 150 ms 的四个控制时刻。某指已有首帧但历史不足时向左重复首帧；某指截至当前仍无样本时，训练排除此窗口，回放记录回退。回放 CSV 含两指最近样本年龄。数据适配器只用训练集拟合归一化统计，验证和回放复用检查点中的统计量。当前 NPZ 入口将所选 split 载入内存。

现有放置代码中，`packet['shear']` 由 H×W×2 转为通道优先布局；已有的 `action` 缓存由实测未来位姿生成，使用当前 TCP 作为锚点。见 [现有数据准备](../placement_future_dp_mlp/data_prepare.py)。真实 ACT 数据导出前需核对专家命令字段、命令时间、左右指坐标和测量单位。默认 7 维为可配置接口；输入位移场时保留原单位。有符号剪切无需首帧清零。本包默认 20 Hz，若示教实际为 15 Hz，在配置中写入 `{"control_hz":15}`，四帧首尾间隔将变为 200 ms。

## 运行

从工作区根目录运行。CPU 验证环境为 Python 3.11.18、PyTorch 2.15.0+cpu、torchvision 0.29.2+cpu、NumPy 2.4.6。

```bash
python -m pace_event_act.smoke
python -m pace_event_act.run train episodes runs/event --steps 1000
python -m pace_event_act.run train episodes runs/act --steps 1000 --base-only
python -m pace_event_act.run replay runs/event/best.pt episodes/val runs/event/replay.csv
python -m pace_event_act.run replay runs/event/best.pt episodes/val runs/event/event_off.csv --base-only
```

`train` 默认 AdamW、学习率 1e-5、batch 32。可通过 `--config path.json` 覆盖模型字段，并用 `--batch-size` 调整显存占用。每轮及最后一步在部署先验下计算按有效动作元素汇总的前缀和整段归一化 MAE。根据整段 MAE 选择 `best.pt`，内含模型、配置、统计量、数据划分、步数与随机种子。训练记录写入 `metrics.jsonl`。训练输出目录和回放 CSV 使用新路径。

`replay` 对每条轨迹重置缓存，逐步推理，按绝对控制步对齐各次查询的修正动作段。采用 ACT 的指数权重，最早覆盖当前时刻的预测权重最大。集成后反归一化，每步写入命令、Event 是否启用、观测年龄和实际修正的平均绝对值。此入口用于无硬件回放。

`smoke` 生成合成 episode，独立短训纯 ACT 与 ACT+Event，检查形状、时间与手指顺序、因果性、梯度、掩码、缺指回退、不同动作维及检查点重载。输出目录由终端打印，也可用 `--output 新目录` 指定。其中 `event/best.pt` 和 `act/best.pt` 为合成检查点，`event.csv`、`event_off.csv`、`act.csv` 为逐步回放，`correction.svg` 为实际修正量随时间的曲线。

## 本次验证结果

完整默认模型有 84,039,377 个参数。CPU 上用双相机 128×128 RGB、四对 240×320 双通道剪切图完成一次前向，输出有限的 `[1,20,7]` 动作段。

短训使用缩小的 Transformer（宽 32，编码、解码各 1 层），2 条合成训练轨迹和 1 条独立合成验证轨迹，每条 24 个控制步。两组都用 seed 42、AdamW、学习率 1e-4、batch 4、24 次更新。表中为第 24 次更新的部署先验验证结果，误差以归一化动作为单位。

| 合成验证 | 前 5 步 MAE | 全段 MAE |
|---|---:|---:|
| ACT + Event | 0.9012 | 0.8797 |
| 独立训练的 ACT | 0.8746 | 0.8599 |

合成专家命令按本体状态生成，剪切图为随机样本。这组数据用于验证训练与执行接口。重载同一检查点得到逐行相同的整条回放结果。真实示教训练、机器人放置成功率与目标硬件上的闭环延迟仍待测量。[合成回放中的修正量曲线](synthetic_correction.svg)
