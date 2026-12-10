# Future DP MLP 部署

入口是 [deploy_future_dp_mlp.sh](deploy_future_dp_mlp.sh)，对应`placement_future_dp_mlp`，不使用旧版`deploy_contact_ssl*.sh`。已严格加载检查`outputs/future_dp_mlp_61_alignment_v1/final_bundle.pt`，其中记录实际训练为perception2000／action6000／joint2000，共10000步。

## 启动

```bash
cd /home/mingda/GBU_work/place_project
bash placement_future_dp_mlp/deploy_future_dp_mlp.sh \
  --checkpoint outputs/future_dp_mlp_61_alignment_v1/final_bundle.pt \
  --device cuda \
  --execute \
  --record-inputs
```

脚本自动在`lerobot_rm65`中运行模型、在`touchsensor`中运行传感器及机器人桥接，并分别执行对应conda环境的激活钩子。默认不需要手动切换环境。它会先严格校验权重；通过后才启动设备进程。退出正在占用设备的`capture_demo.py`或其他部署程序，再运行此命令。不会在启动时自动开闭夹爪或移动机械臂。

操作顺序：

1. 保持触觉空载启动，等待SDK零点初始化稳定，并在本次操作中保持触觉连接。
2. 预览窗口获得焦点后，必要时按`I`初始化AG95、`O`开爪；放入物体后按`C`闭合夹持。这里不会重新初始化触觉SDK。
3. 用已有外部方式移至示范起始位姿。准备操作完成后，等待`history_ready=True`及新预测到达。
4. 按`A`授权，再按`R`连续执行。`N`只执行一次未来目标；`S`停止并解除授权；`Q`退出。连续执行没有固定5秒结束逻辑。

终端也接受`i`、`o`、`c`、`arm`、`run`、`step`、`stop`、`quit`，输入后回车。

去掉`--execute`是只读预测预览；这种模式不会执行夹爪准备或策略运动。只校验权重和运行配置、不打开设备：

```bash
bash placement_future_dp_mlp/deploy_future_dp_mlp.sh \
  --checkpoint outputs/future_dp_mlp_61_alignment_v1/final_bundle.pt \
  --device cuda --check-only
```

## 预测和控制时序

| 项目 | 默认行为 |
| --- | --- |
| 相机硬件采集 | 保持`capture_demo_config.json`的30fps；模型按5Hz选取4帧历史 |
| 触觉 | 保持配置的50Hz采集；两指因果配对，使用最近32对原生shear帧 |
| 机器人反馈 | 保持采集配置15Hz；与夹爪反馈做事件融合，使用最近4条状态 |
| 模型观测／重新规划 | 目标15Hz；按实际处理速度运行，不并行堆积推理请求 |
| 每次动作预测 | 完整16步，每步间隔1/15秒，最后一步约1.067秒 |
| TCP发送 | 目标15 Hz，按发送时刻选取计划中的下一个目标点 |
| 夹爪 | 独立释放MLP概率→现有渐进释放控制器→AG95开口指令 |

每个未来目标均相对**同一个当前实测TCP锚点**反归一化并转换为绝对位姿；16个累计目标绝不逐项累加。新视觉帧到达与否，不决定预测长度。每份观测只计算一次接触／姿态／释放条件和门控；10轮DDIM只重复动作去噪。推理缓存已编码的逐帧特征，GRU仍在训练规定的32对窗口上从零隐状态运行。

可显式设置 `--plan-hz 15 --send-hz 15`。这两个值是调度目标，实际速率可用日志时间戳计算，`inference_ms` 记录推理耗时。降低 `plan_hz` 时保留原计划时间及锚点，在中间观测点更新分类分数。发送频率高于动作网格时，发送端按原计划时间插值。

## 释放和姿态头

6D Future DP 使用权重包中的释放阈值和确认次数。释放触发前保持夹持目标。触发时取最新实测开口，向下取整到 10 个 AG95 位置单位，并将其作为渐进起点，起点至少为当前已下发的目标开口。例如实测 296、夹持目标 0 时，从 290 开始按每秒 200 个单位打开。未进入 RUN／STEP 时保持原目标。停止后取消旧执行上下文。`policy_metadata.json` 的 `effective_release` 记录实际部署参数。

姿态预测显示为当前TCP局部坐标系下的三维旋转向量，同时显示弧度与对应分量的角度换算。它是示范剩余TCP修正量，不是物体倾角或欧拉角；仅作为网络条件，不另行叠加到机器人控制量。接触概率与释放成功概率是两个不同任务，接触升高不会直接触发松爪。

预览保留腕部相机、SDK剪切场、底部触觉幅值曲线，显示姿态修正量；视觉权重、触觉权重与接触概率在同一坐标轴绘制。权重曲线是动作Transformer各层／未来位置／特征通道的均值，不能当作模态因果贡献。

加载无门控消融权重时，曲线区显示 `gate off`，并绘制接触概率和释放成功预测概率。夹爪仍由释放头和渐进控制器控制。

加载接触开关配置训练出的权重后，曲线标题显示当前动作计划的 `tactile query ON/OFF`。部署日志的 `tactile_branch_active` 记录这一状态。重新规划时按最新的接触概率更新开关。

加载 `config_no_release_7d.json` 训练出的权重时，界面显示 `Gripper target from DP (7D)`、接触概率和预测／执行开口。第七维反归一化、裁到 `0–1` 后随对应 TCP 目标发送。此模式由 DP 决定开闭时机与开口，包含夹爪手动准备和执行状态管理。

## 日志和已有停止条件

默认日志目录为`outputs/future_dp_mlp_live_日期时间_随机后缀/`：

- `policy_metadata.json`：新模型标识、权重路径、实际模型／部署／训练配置、请求的部署频率。
- `policy.jsonl`：推理耗时、16步绝对目标、锚点、观测来源、姿态／释放／门控诊断。
- `bridge.jsonl`：设备状态、接受的计划、执行和停止事件。
- `inputs/`：加`--record-inputs`才保存模型输入。

沿用现有设备状态、坐标系匹配、数据新鲜度、预测超时、发送线程看门狗及显式A/R操作；没有新增工作空间、速度或预测跳变阈值。现有`dp_deploy_config.json`的最大预测帧龄为0.25秒、发送看门狗0.2秒。如果出现`Prediction timeout`，表示未及时收到可用的新预测；日志可区分推理耗时、观测失效和通信时延，不能仅看目标设置频率推断实际频率。

## 离线验证范围

新增部署测试验证了共同锚点、完整时序、缓存与直接编码一致、姿态显示数据、确认命令式释放、停止撤销、严格权重校验、桥接身份以及硬件模块不依赖torch。已用明确`--simulate`的合成传感器／随机测试模型完成双进程预览联调，并通过真实训练权重的CPU预检。没有为验证启动真实设备或执行机器人运动。

## 2026-11-11 数据整理与调度优化

无需重新训练，使用相同启动命令即可。CPU侧按真实时间戳缓存标准化后的RGB／触觉帧，只重算新帧，输出仍为完整训练窗口；约增加40MB有界缓存。同一录制输入的60次CPU单项基准中，batch构建约从15ms降到5ms。客户端现在先处理取数期间到达的命令和完成结果，再提交下一次推理，避免旧busy标志让当前grid被跳过。准备操作改变历史起点时，旧窗口会被清空，不会用于新执行上下文。

新日志`diagnostics.timing_ms`区分：`observation_rpc`（取数IPC）、`history_append`、`batch_build`、`runtime_validation`、`runtime_total`、`worker_service`、`result_queue_wait`。`delivery_rpc_ms`在PREDICTION日志顶层，`observation_pages/observation_bytes`在diagnostics中；`INFERENCE_BUSY`记录忙碌而跳过的决策时刻。旧`inference_ms`仍不包含输入检查／复制及全部结果尾部成本，不能把它当完整周期。不同时间范围存在包含与重叠关系，不能直接全部相加。

测吞吐时可暂不加`--record-inputs`，以排除诊断数据后台压缩的资源竞争；策略和常规性能日志仍保留。实际是否稳定达到15Hz要依据重新部署的日志确认。详见[离线报告](../experiments/future_dp_latency_checks/20261111/report.md)。
## 2026-11-11 触觉门控与差分动作记忆兼容说明

最新训练配置使用257维门控（GRU特征128＋200ms触觉CNN差分投影128＋接触logit1），并在原有32帧GRU动作记忆后追加一个差分Token。投影只计算一次、两路复用；历史不足200ms时差分Token被屏蔽。视觉动作记忆、辅助头、释放控制及调度频率不变。

部署仍使用`placement_future_dp_mlp/deploy_future_dp_mlp.sh --checkpoint 新输出目录/final_bundle.pt ...`，读取bundle中的`temporal_gating`、`normalize_modality_features`、`tactile_only_gating`和`tactile_difference_token`；无需额外部署开关。原先137维与526维模型缺少本次两个新字段时，均按false加载，保持原门控和动作记忆。**代码修改不会让已有权重自动获得新结构**；必须重新训练后指定新bundle，不要手动篡改旧checkpoint的开关。

最新模式不计算门控用的视觉差分。触觉差分基于时间戳缓存的CNN内容，不经过GRU；没有新帧时不会为差分重跑CNN。输入格式、采集和标注程序不变；新增计算的真机耗时需在新模型训练后重新测量，不能沿用此前13.59Hz的测量结果作为性能保证。重新训练请使用新的输出目录，如`outputs/future_dp_mlp_tactile_change_v1`。
