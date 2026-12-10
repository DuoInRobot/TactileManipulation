# 异步 DP + 20 Hz Event + 限速 SAC 使用指南

当前版本将在线训练和部署统一为：冻结 DP 在后台生成多步计划，控制侧消费动作缓存并用最新触觉计算单步残差，SAC 按独立墙钟频率更新。所有已执行验证使用 CPU、合成输入或假设备；没有连接机器人，也没有完成 4060 Ti 性能验收。

## 架构图

![在线执行架构](architecture/01_inference_architecture.png)

![训练与部署调度](architecture/02_training_architecture.png)

矢量图与 PDF 指南位于 `architecture/`。图中网络尺寸对应默认配置，视觉历史以 4 帧单相机为例；`--smoke` 使用缩小的测试网络。

## 频率与数据定义

| 项目 | 默认配置 | 含义 |
|---|---|---|
| 离线数据采集 / 动作时间网格 | `default.json`：20 Hz | 相邻动作相隔 50 ms，DP 输出 16 步 |
| 在线控制 / Event 反馈 | `runtime.json`：`control_hz=20` | 每周期使用最新触觉与当前实测本体 |
| DP 规划请求 | `planner_hz=5` | 每约 200 ms 提交新观测；保留一个最新待处理请求 |
| 正常计划切换 | `execute_steps=4` | 当前计划通常使用至少 4 个周期，再切换已完成的新计划 |
| 切换平滑 | `switch_blend_steps=2` | 对齐相同时刻的旧/新绝对目标，前 2 点渐变 |
| 计划最长年龄 | `max_plan_age_s=0.6` | 新计划晚到时可用旧计划有效尾部；到期/耗尽即停止 |
| SAC 更新限速 | `learner_hz=8` | 每秒最多约 8 次梯度更新；可配置为 5 或 10 |
| Actor 参数发布 | `event_rl.json`：`sync_every_updates=10` | 每 10 次完整更新发布一次快照 |

20 Hz 描述数据时间分辨率和执行频率，不要求离线训练每秒仅做 20 次梯度更新。修改在线控制频率时必须与 Stage 1 checkpoint 的动作时间网格一致；不能仅改为 30 Hz 就把已训练的 20 Hz 动作当作 30 Hz 使用。

`planner_hz` 是请求频率上限，实际完成速度受算力影响。`execute_steps` 不是强制队列到第 4 步清空，也不是把未来 4 步残差锁定。新计划迟到时继续使用旧计划未过期的尾部，每一步仍有 Event 反馈。过期、跨 episode 或耗尽时不会重复最后一条目标，也不会在控制线程同步补跑 DP。

## 环境准备

从项目根目录运行。可使用已有 PyTorch 环境；下例要求已安装 uv，可能需要下载解释器与依赖。

```powershell
Set-Location 'C:\GBU_work\placement_future_dp_mlp'
uv venv --python 3.11 .venv
$py = '.\.venv\Scripts\python.exe'
uv pip install --python $py -r predictive_vt\requirements.txt
& $py -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
```

4060 Ti 上运行前，需要安装与驱动匹配的 CUDA 版 PyTorch，并确认上面的 `cuda.is_available()` 为 True。CPU 版 PyTorch 不会因为传入 `--device cuda` 自动获得 GPU 支持。

## 先运行无数据集离线闭环

```powershell
$stamp = Get-Date -Format 'yyyyMMdd_HHmmss'
$run = "runs/async_rl_$stamp"
& $py -m predictive_vt.train_rl --smoke --steps 80 `
  --runtime-config predictive_vt/configs/runtime.json --output $run
& $py -m pytest predictive_vt/tests -q
```

输出为 `backend=mock`、`robot_connected=false`。正常产生 `event_rl.pt`、`rl_config.json`、`runtime_config.json`、`metrics.jsonl`。每次使用新输出目录，checkpoint 拒绝覆盖。

假设备循环也按 20 Hz 节拍运行，但没有传感器和 SDK I/O。`--smoke` 使用随机小型 DP，仅验证协议、调度和梯度更新，不模拟接触物理，不代表任务成功率。在线 SAC 始终异步；旧 `--async-learner` 参数保留为兼容选项，不再决定是否异步。

## Stage 1：保持 20 Hz 的 DP 离线训练

```powershell
& $py -m predictive_vt.train --cache datasets/placement_20hz `
  --config predictive_vt/configs/default.json --stage diffusion `
  --steps 10000 --device cuda --output runs/dp_stage1
```

缓存路径需替换为实际路径。要求按完整 episode 划分训练/验证/测试；归一化仅用训练集统计；默认 `horizon=16`、`tactile_steps=5`，视觉/触觉/动作均为 20 Hz。旧数据不能只修改 metadata 冒充 20 Hz 采集。原生缓存读取器为 `data.py`，原始日志采集与缓存生成仍依赖原项目链路。

Stage 1 不使用动作队列，也不改动扩散监督目标：Vision + Proprio 预测未来触觉条件，DiT 学习整段动作。真实未来触觉仅用于预测损失，不是推理输入。默认触觉偏移 0.1/0.2/0.3/0.4 s，标签最大年龄 0.03 s。

## Stage 2：异步基础计划与残差 RL

```powershell
# 已训练 DP + 假设备；GPU 运行需可用的 CUDA PyTorch。
& $py -m predictive_vt.train_rl `
  --base-checkpoint runs/dp_stage1/diffusion_010000.pt `
  --rl-config predictive_vt/configs/event_rl.json `
  --runtime-config predictive_vt/configs/runtime.json `
  --device cuda --actor-device cpu --steps 400 --output runs/rl_from_dp
```

CPU 验证将 `--device cuda` 改为 `cpu`。`--device` 指 DP 与 Learner 的计算设备，`--actor-device` 指控制侧 Actor，默认 CPU；快反馈路径不传输整段 RGB 到 GPU。

当 DP 与 Learner 共用同一张 GPU 时，由共享仲裁器串行提交完整规划/更新任务，等待中的 DP 优先。已经开始的 SAC 更新不能被硬抢占；因此 `learner_hz` 限速并不保证任意更新耗时都能满足规划期限。Actor 也放在 GPU 时仍可能发生资源竞争，建议首先验证默认 CPU Actor 分工。

每个控制周期保存一条经验。每次 SAC 更新随机采样 `batch_size=64` 条经验，更新双 Q、Actor 和温度。达到 `learning_starts=128` 条可训练经验后启动更新。慢更新不会积累逐动作欠账，也不会在停止后补做一串训练。SAC 频率改变不改变 `gamma` 的含义：折扣仍按一条控制 transition 计算。

## 缓存、状态与动作语义

1. DP 在线路径冻结全部基础参数，以固定噪声生成 16 步物理 TCP 增量。
2. 规划线程将整段增量与**源观测的实测 TCP 锚点**组合为绝对目标，并保存时间、episode、序号及冻结上下文。
3. 控制线程按新观测时间选择当前索引，跳过计算期间已经过去的步。执行前再将剩余绝对目标转换到**当前实测 TCP 坐标**，不累加过去预测增量。
4. Actor 输入：有符号双指 shear 历史、帧龄、首尾差分及范数、当前本体、当前基础动作、冻结上下文，以及剩余计划、mask、计划年龄/步号/距下次请求时间。默认融合输入为 455 维。
5. Actor 每周期生成一个 `[B,6]` 残差；确定性均值头零初始化。缺失、过期、不完整或非有限触觉产生零修正；过期或非因果本体直接拒绝执行。
6. 最终当前动作 = 重定位后的基础动作 + 有界残差。平移默认范数上限 5 mm，旋转 0.05 rad；仅为实验参数。

Actor 与 Critic 各自拥有独立触觉 CNN。回放保存固定池化到 16×16 的 shear，而不是会随训练变化的 CNN 特征。新加入的计划字段也随经验保存。当前状态使用的基础动作、剩余队列及上下文，与上一条经验的下一状态逐元素一致；不会在执行前偷偷替换下一状态对应的计划。

Critic 使用 `(accepted_action - base_action) / physical_limits` 对应的实际有效残差。控制器确认接受的命令不是随后测得的 TCP 位移。越出残差空间的接管记录保留，但 `eligible=false`，不能夹回边界冒充实际执行。任务终止不 bootstrap；正常超时使用有效末状态，不能使用 reset 后的新状态。

新旧计划切换的两点渐变只改善目标衔接，不等于已验证机器人速度、加速度或碰撞约束；连续运动仍需要底层插值/伺服接口。

## 恢复与静态回放更新

```powershell
& $py -m predictive_vt.train_rl --resume "$run/event_rl.pt" `
  --steps 80 --output "runs/rl_continue_$stamp"

& $py -m predictive_vt.train_rl --resume "$run/event_rl.pt" `
  --offline-updates 20 --output "runs/rl_replay_$stamp"
```

在线恢复保留 DP、Actor、双 Q、目标 Q、优化器、温度、Replay、随机数、归一化和调度配置。复位后重新规划，**不恢复旧动作队列、旧 TCP 锚点或正在执行的动作**。显式传入不同 RL/runtime 配置会被拒绝，避免改变已训练状态的含义。

`--offline-updates` 不采集数据，也不受在线 `learner_hz` 限速；这是静态回放更新入口，不是专门的保守离线 RL 算法。

**checkpoint 格式升级为 `predictive_vt_event_sac_v2`。**由于 Actor/Critic 新增计划状态，旧 v1 RL checkpoint 明确拒绝加载。请从原 Stage 1 diffusion checkpoint 重新开始残差 RL；Stage 1 权重与数据格式仍然兼容。

## 部署路径离线测试

```powershell
& $py -m predictive_vt.deploy_rl --checkpoint "$run/event_rl.pt" `
  --steps 80 --device cpu --actor-device cpu --output "runs/deploy_mock_$stamp"
```

该入口仍然只使用假设备，运行相同的异步 DP、动作缓存和 Event 路径，但不构建 Critic/Replay，也不启动 Learner。输出 `training_enabled=false`。使用 GPU 时将 `--device` 改为 `cuda`。单次 `policy.predict_action(observation)` 继续用于离线诊断，会同步运行 DP，不能当作新的连续控制入口。

## 真机接口与接入范围

本版本没有 `--robot` 参数，不安装或连接 SDK。`hardware_template.json` 默认禁用，硬件地址、坐标、shear 单位与符号、归一化 ID、任务判据、复位、接管、工作空间、时限及已验证运动幅度仍要求显式配置。

部署方实现 `RobotBackend.reset / execute_tcp_target / observe / stop`；命令确认必须返回实际接受的绝对目标及关联序号。使用者注入 `RealRobotEnv`，然后构造 `Collector(policy, env, replay)` 并调用 `train_online`；纯部署使用 `Collector(policy, env, None)` 和 `run_control`。两者复用同一控制链。初始规划后会通过 `env.refresh()` 再获取新观测；稳态控制不等待 DP。

真机 Collector 拒绝随机/假设备训练策略，要求从已训练 Stage 1 创建的策略或真实训练 v2 checkpoint，并校验归一化、频率与残差限制。硬件端必须独立保障连续轨迹跟踪、速度/关节/碰撞限制及可及时返回的 SDK 超时。Python 后台线程不能强行中断失去响应的 SDK 或 CUDA 调用。

成功/失败由外部任务定义或人工标签提供，不由 shear 降低推断。默认奖励成功 +1、失败 -1、时间惩罚 0.02/s。只学习 TCP 6D；夹爪释放、复位和人工接管由 backend 管理。

## 如何判断控制是否达标

查看 `metrics.jsonl` 的 `cycle_ms`、`deadline_missed`、`plan_compute_ms`、`plan_age_s`、`plan_index`、`cached_steps`、`policy_version` 和 `learner_*` 字段。`wall_cycle_ms` 记录整个步骤耗时；`observation_wait_ms` 单独记录等待下一传感帧的时间；`cycle_ms` 扣除该等待，不含节拍睡眠和初始规划。真机的 `command_latency_ms` 记录源观测采集到控制器确认的延迟（假设备为 null）。

硬件命令 deadline 按源观测采集时间 + 控制周期计算，不能因线程晚启动而延后。硬件循环由新传感帧推进节拍；下一帧的状态处理和日志回调不得耗尽它的动作期限。这样不会把正常的 20 Hz 传感等待误算成模型超时。假设备没有采集等待，使用显式节拍睡眠。

应在实际设备上同时运行采集、DP、Event、SAC 和通信，检查 P95/P99、超时次数及队列余量。CPU 合成测试和配置中的 20 Hz 不构成真机实时性证明。GPU 更新快也不等于任务收敛快。

## 代码位置

| 文件 | 职责 |
|---|---|
| `train.py` | 原 20 Hz 数据上的 DP 离线训练 |
| `train_rl.py` / `deploy_rl.py` | 假设备在线 RL / 无学习的部署路径测试 |
| `rl/planner.py` | 单槽后台规划、计划缓存、时间对齐、坐标转换与 GPU 仲裁 |
| `rl/runtime.py` | 统一控制循环、经验采集、墙钟限速 Learner |
| `rl/policy.py` | 冻结 DP 生成计划与独立快反馈状态构造 |
| `rl/state.py` / `networks.py` | 新增计划状态、Actor 与双 Q |
| `rl/checkpoint.py` | v2 保存、恢复及只加载执行模型 |
| `configs/runtime.json` | 控制/规划/学习频率与缓存期限 |

旧监督 Event 仅作为 `--stage event_imitation` 对照，当前在线 RL 不调用旧 Gate 或多步模仿残差。
