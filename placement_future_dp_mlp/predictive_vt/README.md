# Predictive VT Diffusion + Event

**当前在线版本：异步 DP + 多步动作缓存 + 20 Hz Event + 限速 SAC（v2）。** Stage 1 离线训练仍使用 20 Hz 数据。在线训练与部署共用 `rl/planner.py` 和 `rl/runtime.py`；默认 DP 请求 5 Hz、每段通常执行 4 步、SAC 限速 8 次/秒，均可在 `configs/runtime.json` 配置。完整命令与兼容说明见 [RL_GUIDE.md](RL_GUIDE.md)，图文见 [架构与指南](architecture/使用指南.md)。纯部署假设备入口为 `python -m predictive_vt.deploy_rl`。所有 CLI 均不连接机器人。

v2 Actor/Critic 新增剩余计划和时序状态；旧 v1 RL checkpoint 需从原 Stage 1 权重重新训练。下面的早期说明保留作背景，在线调度以当前 RL_GUIDE 为准。

**2026-12-10 更新：默认后训练方案为单步 Event 残差 SAC。** 保留 DP 基础策略，新增 `rl/` 和 `train_rl.py`。Actor 读取真实触觉历史、当前本体、基础动作和冻结条件上下文，每周期仅输出一步 6D 修正。新路径直接调用 DP，不叠加旧 Event。训练、恢复、硬件接口与配置详见 [RL_GUIDE.md](RL_GUIDE.md)。

```powershell
# 仅使用假设备：随机小型 DP + 真实 SAC 更新，不连接机器人
python -m predictive_vt.train_rl --smoke --steps 40 --output runs/event_rl_smoke
python -m predictive_vt.train_rl --resume runs/event_rl_smoke/event_rl.pt --offline-updates 20 --output runs/event_rl_resume
python -m pytest predictive_vt/tests -q
```

下文的 Gate + 前缀 Residual 为原监督学习对照实现，继续用于旧 checkpoint 兼容。其训练入口已明确改为 `--stage event_imitation`；`--stage event` 会提示使用 `train_rl`，不会把模仿训练冒充 RL。原有 Stage 1 DP、缓存格式和基础 checkpoint 保持兼容。

按上级目录 `predictive_visuotactile_diffusion_event_architecture.md` 的方案 A 实现。该包可独立运行，不依赖旧 ACT/Phase/Pred、机器人 SDK 或 torchvision；旧模型与 checkpoint 保持原样。

**统一采集与控制频率为 20 Hz（50 ms）**：RGB、Daimon 双指 shear force、本体采集及动作时间网格均使用这一频率。16 步对应未来 0.8 s；Event 默认仅修正前 5 步（0.25 s）。DDIM 默认 10 次去噪，去噪次数不表示控制频率。20 Hz 是配置目标，需在实际部署设备验证端到端延迟。

## 结构

```text
RGB -> Vision CNN + 空间/相机/时间编码 -> Visual Tokens ─────┐
当前本体 -> MLP -> Proprio Token ───────────────────────────┤
Visual + Proprio -> Attention Pool + 时间偏移 -> 预测触觉 ───┤
                                                        v
Gaussian Action -> 每层 Self-Attn + Cross-Attn + FFN -> DDIM -> A_base
真实双指 shear 历史 -> 共享 CNN，左右拼接 -> 首尾差分 Gate ──┐
                                     -> 全历史 Residual ─┴-> ΔA 前缀
                                                 A_final = A_base + ΔA
```

`encoders.py` 的真实触觉 CNN 参考旧包：四级 stride-2 Conv、GroupNorm、SiLU，保留双指身份和剪切分量符号；先按配置做空间平均降采样。Event Gate 接收逐帧 CNN 特征的首尾差分与范数；Residual 读取有序完整历史及相对时间。无效、缺失、非有限、不完整、非因果或过期的触觉使对应样本退回零修正。

未来触觉监督使用固定双指有符号空间网格 `TactileTargetEncoder`，默认 4×4，共 `Dt=2×2×4×4=64` 维。预测与目标在同一特征空间，不存在随机冻结 CNN 或两侧共同训练造成的目标塌缩。这是无预训练权重时的明确基线。它与可学习的 Event CNN 独立；未来换为预训练 CNN teacher 时，需要更换目标编码版本并重新训练，不能直接混用 checkpoint。

## 文件

| 文件 | 功能 |
|---|---|
| `config.py` | 时间网格、模型维度、损失权重、物理修正上限 |
| `encoders.py` / `conditioning.py` | 视觉/本体/双指触觉编码、未来触觉预测、条件融合 |
| `diffusion.py` | 每层条件交叉注意力、epsilon 训练、确定性 DDIM |
| `event.py` / `policy.py` | Gate/Residual、观测验证、损失、统一推理接口 |
| `alignment.py` / `data.py` | 纳秒时间戳对齐、原生缓存、mask、episode 划分验证 |
| `train.py` / `checkpoint.py` | predictor / diffusion / event 分阶段训练与保存 |
| `replay.py` | 按 episode 导出预测及离线指标、TCP 几何转换 |
| `smoke.py` / `tests/` | 前向反向、耗时及回归测试 |

## 运行

在 `C:\GBU_work\placement_future_dp_mlp` 下运行，Python 3.10+：

```powershell
python -m pip install -r predictive_vt/requirements.txt
python -m predictive_vt.smoke
python -m predictive_vt.smoke --full-size --device cpu
python -m predictive_vt.smoke --config predictive_vt/configs/lightweight.json --full-size
python -m pytest predictive_vt/tests -q
```

GPU 训练需按设备安装匹配的 PyTorch。完整模型 smoke 仅测合成数据和本机算力，不代表真实任务精度或机器人控制吞吐。

`configs/lightweight.json` 保持同一架构与 20 Hz 时间网格，将隐藏维设为 64、去噪层数设为 2、DDIM 设为 5 步，并增加触觉空间降采样。它用于较紧的计算预算，需要独立训练和精度验证，不能与默认配置直接互换权重。此次 CPU 单线程、完整输入尺寸测试中，轻量配置 10 次推理中位数约 36.3 ms、最大约 40.6 ms；默认配置约 97.6/175.1 ms。以上不含采集、预处理、机器人通信和调度开销，不能据此承诺完整系统达到 20 Hz。

## 数据与时间

`NativeCacheDataset` 读取旧包原生缓存布局：根目录 `manifest.json`，每个 episode 下 `starts.npy`、`query_ns.npy`、`rgb/rgb_ns.npy`、`shear/tactile_ns.npy`、`state/state_ns.npy`、`action/action_valid.npy`。时间戳必须为严格递增 int64 ns，并已转换到同一时钟。缓存准备仍需原工程的完整采集/预处理依赖；本包不伪造这些缺失模块。

manifest 必须包含唯一 episode ID 和 train/validation/test 划分、`stats.source_split="train"`、state/action center/scale、shear mean/std、data_config 和 deployment。校验 `action_convention=tcp_anchor_cumulative_future_pose_v1`、`tactile_pairing=advance_both_v1`、`state_fusion=causal_event_hold_v1`。默认 data_config 的 horizon=16、tactile_steps=5、vision_hz=tactile_hz=action_hz=20；本体需按实际采集 metadata 确认 20 Hz。**旧 5/50/15 Hz 数据不能只改 metadata 充当新数据。** `configs/acquisition_20hz.json` 明确记录待接入采集系统的约定，不直接控制硬件。

视觉 4 帧历史覆盖 0.15 s；5 帧触觉历史覆盖 0.20 s，与旧实现的 200 ms 变化窗口一致，并减少逐周期重复编码成本。历史长度独立于动作 horizon 和 Event 前缀，可在实验前同步修改模型与缓存配置。未来标签按各预测偏移查询最新且不晚于目标时间的真实触觉；必须严格晚于当前决策，标签年龄不超过显式阈值，超出 episode 末尾也会被屏蔽。RGB/本体过期拒绝输入；触觉过期关闭 Event。

模型入口接受已归一化数据：RGB 使用 ImageNet 统计；本体/剪切使用训练集统计。未来触觉与历史触觉使用同一 shear 统计。支持单相机 `[B,Nv,3,H,W]` 和共享时间网格多相机 `[B,Nv,C,3,H,W]`，多相机顺序由 `camera_names` 固定；旧缓存适配器为单相机版本。

## 训练

```powershell
# 可选：只训练视觉、本体及未来触觉预测器
python -m predictive_vt.train --cache datasets/placement_20hz --config predictive_vt/configs/default.json --stage predictor --output runs/predictor_v1

# Stage 1：可直接训练，也可用 --checkpoint 接续 predictor 权重
python -m predictive_vt.train --cache datasets/placement_20hz --config predictive_vt/configs/default.json --stage diffusion --ablation D --output runs/diffusion_D_v1 --device cuda

# Stage 2：必须加载已训练的 Stage 1；基础模块冻结并始终处于 eval
python -m predictive_vt.train --cache datasets/placement_20hz --stage event_imitation --checkpoint runs/diffusion_D_v1/diffusion_010000.pt --output runs/event_D_v1 --device cuda

python -m predictive_vt.replay --cache datasets/placement_20hz --checkpoint runs/event_D_v1/event_010000.pt --output runs/replay_D_v1 --device cuda
```

每次运行使用新输出目录；已有 checkpoint 不覆盖。`--checkpoint` 表示加载权重开始新阶段/新优化器，并非逐位恢复中断的随机数与数据加载状态。保存的 optimizer 供进一步扩展恢复流程使用。CLI 每个 checkpoint 周期进行验证，逐 batch 输出 JSONL，保留有效标签计数，不能不加权地将不同有效计数的 batch 均值当作全数据集指标。

A/B/C/D 通过 `--ablation` 选择：A=视觉+本体扩散；B=A+Event；C=预测触觉条件扩散；D=C+Event。B、D 分别使用自己的 Stage 1 再训练 Event。`quiet_loss_weight` 默认 0；没有经过训练统计/验证集标定的事件强度时不启用安静约束。自定义适配器可通过 `TrainingTargets.event_strength` 提供连续 [0,1] 值。

Stage 1 损失为 masked epsilon MSE + masked 未来触觉 Smooth L1；逐预测偏移记录误差和有效计数。Stage 2 用独立噪声多步采样生成基础动作，再用专家动作监督最终动作，另加有效前缀修正量正则；不从专家动作构造 Stage 2 的基础轨迹。无有效标签时相应损失为零。可选 Stage 3 联合微调不在第一版范围。

## 推理与动作语义

```python
from predictive_vt.checkpoint import load_checkpoint
from predictive_vt import Observation

model, saved = load_checkpoint("runs/event_D_v1/event_010000.pt", "cuda")
# obs 是 Observation，包含归一化的因果观测及同一时钟时间戳
result = model.predict_action(obs.to("cuda"))
base = result["base_action"]
delta = result["delta_action"]
final = result["final_action"]
```

`predict_action` 不接受未来标签或专家动作。`base_action/final_action` 是反归一化的物理动作 `[B,16,6]`；`delta_action` 仅乘 action scale，不加 center。前三维 m，后三维 SO(3) 旋转向量 rad，所有 16 步均相对同一个当前实测 TCP 锚点。`*_normalized` 用于损失与诊断。

Event 在标准化空间相加，先按物理平移/旋转范数分别限制其修正幅度，再换回标准化残差；默认 5 mm / 0.05 rad 是待验证的实验配置。它不限制基础轨迹的物理范围。旋转向量相加仅适合局部小修正；机器人侧仍需既有轨迹和工作空间检查。`replay.absolute_tcp_targets(anchor, final[0])` 复用原包纯几何函数转换为绝对 TCP 目标，不把前一预测目标作为下一步锚点。

Replay 输出每个快照的 `A_base/ΔA/A_final`、gate、预测触觉及时间网格；指标包含平移/旋转分别的基础和最终误差、逐维修正均值/方差/峰值、与专家残差的方向余弦、逐偏移触觉误差。完整 episode 任务成功率和碰撞/卡滞/滑动表现需真实任务标签与在线评估；离线动作误差不能代替这些结果。

实际传感器标识、安装坐标轴、shear 单位/符号、本体坐标系、预测偏移及对齐阈值的确认状态见 `IMPLEMENTATION_AUDIT.md`。
