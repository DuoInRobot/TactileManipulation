# Predictive Visuotactile DP + Asynchronous Event SAC

本目录保存完整的 `placement_future_dp_mlp` 项目快照。当前实现位于 [`predictive_vt/`](predictive_vt/)，配套基础模块位于 `placement_future_dp_mlp/`；`pace_event_act/` 保留早期参考实现。

默认配置：DP 离线数据与 Event 控制保持 **20 Hz**，后台 DP 请求 **5 Hz**，正常每 **4 个控制周期**切换缓存计划，SAC 默认最多约 **8 次更新/秒**。在线训练与部署使用相同的异步 DP、动作缓存和单步残差控制链。

- [完整使用指南](predictive_vt/RL_GUIDE.md)
- [图文 PDF 指南](predictive_vt/architecture/模型架构与使用指南.pdf)
- [推理架构图](predictive_vt/architecture/01_inference_architecture.png)
- [训练架构图](predictive_vt/architecture/02_training_architecture.png)
- [运行频率配置](predictive_vt/configs/runtime.json)

从仓库根目录进入本目录，再使用已安装 PyTorch 的 Python 环境运行：

```bash
cd placement_future_dp_mlp
python -m pip install -r predictive_vt/requirements.txt
python -m predictive_vt.train_rl --smoke --steps 80 --runtime-config predictive_vt/configs/runtime.json --output runs/async_rl_smoke
python -m predictive_vt.deploy_rl --checkpoint runs/async_rl_smoke/event_rl.pt --steps 80 --output runs/deploy_mock
python -m pytest predictive_vt/tests -q
```

输出目录必须是新的；GPU 使用需要可用的 CUDA 版 PyTorch。当前 CLI 仅运行假设备，不自动连接机器人。硬件参数保持显式配置。

本次本地完整回归为 **86 项通过**，Ruff 检查通过。默认模型 CPU 合成并发测试的控制路径 P95 约 28.8 ms，未包含真实采集、shear 计算及机器人通信，也不是 4060 Ti 实测。

RL checkpoint 已升级为 v2，旧 v1 RL checkpoint 需从原 Stage 1 DP 重新开始残差训练；Stage 1 数据与权重格式保持兼容。详细边界见使用指南。
