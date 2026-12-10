"""依赖注入的真机接口，不含 SDK、网络连接或自动连接入口。"""

import math
import time
from dataclasses import dataclass
from typing import Protocol

import numpy as np

from ..policy import Observation
from .config import HardwareConfig


@dataclass
class SensorFrame:
    observation: Observation  # batch=1，适配器完成归一化和统一时钟转换
    tcp_anchor: np.ndarray  # 当前实测 TCP，m / SDK XYZ Euler rad
    sequence: int
    captured_monotonic_s: float
    normalization_id: str
    episode_id: str
    success: bool = False
    failure: bool = False
    timed_out: bool = False


@dataclass
class ExecutionReceipt:
    accepted_tcp_target: np.ndarray  # 控制器确认接受的绝对目标，不是下一帧测量位姿
    observation_sequence: int
    acknowledged_monotonic_s: float
    intervention: bool = False
    safety_modified: bool = False


@dataclass
class StepResult:
    frame: SensorFrame
    executed_action: np.ndarray  # 相对发送前同一实测锚点的已接受命令
    reward: float
    terminated: bool
    truncated: bool
    bootstrap: bool
    intervention: bool = False
    safety_modified: bool = False
    observation_wait_s: float = 0.0  # 等待下一传感帧，不计为模型计算时间
    command_latency_s: float | None = None  # 源观测采集到控制器确认的实际延迟


@dataclass(frozen=True)
class RewardConfig:
    success_reward: float = 1.0
    failure_reward: float = -1.0
    time_penalty_per_second: float = 0.02

    def __post_init__(self):
        if not all(
            math.isfinite(x)
            for x in (self.success_reward, self.failure_reward, self.time_penalty_per_second)
        ):
            raise ValueError("Rewards must be finite")
        if self.time_penalty_per_second < 0:
            raise ValueError("Time penalty must be nonnegative")

    def evaluate(self, frame: SensorFrame, dt: float) -> float:
        if not math.isfinite(dt) or dt <= 0:
            raise ValueError("Reward interval must be finite and positive")
        if frame.success and frame.failure:
            raise ValueError("A frame cannot be both success and failure")
        return (
            self.success_reward * frame.success
            + self.failure_reward * frame.failure
            - self.time_penalty_per_second * dt
        )


class RobotBackend(Protocol):
    """由部署方实现；execute 内部必须遵守 deadline 和底层运动限制。"""

    def reset(self) -> SensorFrame: ...
    def execute_tcp_target(
        self, target: np.ndarray, *, observation_sequence: int, deadline_monotonic_s: float
    ) -> ExecutionReceipt: ...
    def observe(self) -> SensorFrame: ...
    def stop(self, reason: str) -> None: ...


class TrainingEnvironment(Protocol):
    is_hardware: bool
    control_hz: float

    def reset(self) -> SensorFrame: ...
    def refresh(self) -> SensorFrame: ...
    def step(
        self, action: np.ndarray, *, deadline_monotonic_s: float | None = None
    ) -> StepResult: ...
    def stop(self, reason: str) -> None: ...


def six_vector(value, name: str) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float64)
    if vector.shape != (6,) or not np.isfinite(vector).all():
        raise ValueError(f"{name} must be a finite six-vector")
    return vector


class RealRobotEnv:
    """将已有 backend 包装为 RL 环境；本类不会创建或连接 backend。"""

    is_hardware = True

    def __init__(
        self,
        backend: RobotBackend,
        config: HardwareConfig,
        *,
        normalization_id: str,
        reward: RewardConfig = RewardConfig(),
        clock=time.monotonic,
    ):
        config.validate_for_use()
        if config.normalization_id != normalization_id:
            raise ValueError("Hardware normalization does not match the DP checkpoint")
        self.backend, self.config, self.reward, self.clock = backend, config, reward, clock
        self.control_hz = config.control_hz
        self.current: SensorFrame | None = None
        self.needs_reset = True

    def _check_frame(self, frame: SensorFrame):
        six_vector(frame.tcp_anchor, "Measured TCP anchor")
        if (
            frame.observation.rgb.shape[0] != 1
            or not isinstance(frame.sequence, int)
            or not isinstance(frame.episode_id, str)
            or not frame.episode_id
            or frame.normalization_id != self.config.normalization_id
        ):
            raise ValueError("Invalid sensor frame schema or normalization")
        age = self.clock() - frame.captured_monotonic_s
        if not math.isfinite(age) or age < 0 or age > self.config.max_observation_age_s:
            raise TimeoutError("Sensor frame is stale or in the future")
        if any(
            type(value) is not bool for value in (frame.success, frame.failure, frame.timed_out)
        ):
            raise ValueError("Reward outcome flags must be boolean")
        if frame.success and frame.failure:
            raise ValueError("Conflicting reward labels")

    def stop(self, reason: str):
        self.needs_reset = True
        self.backend.stop(reason)

    def reset(self) -> SensorFrame:
        try:
            self.current = self.backend.reset()
            self._check_frame(self.current)
            if self.current.success or self.current.failure or self.current.timed_out:
                raise ValueError("Reset returned a terminal frame")
            self.needs_reset = False
            return self.current
        except Exception:
            self.stop("reset failed")
            raise

    def refresh(self) -> SensorFrame:
        """初始 DP 规划完成后重新读取实测位姿，避免使用启动前的旧观测。"""
        try:
            frame = self.backend.observe()
            self._check_frame(frame)
            if (
                frame.episode_id != self.current.episode_id
                or frame.sequence <= self.current.sequence
                or frame.captured_monotonic_s <= self.current.captured_monotonic_s
            ):
                raise ValueError("Refresh must advance the same episode")
            self.current = frame
            return frame
        except Exception:
            self.stop("refresh failed")
            raise

    def step(self, action: np.ndarray, *, deadline_monotonic_s: float | None = None) -> StepResult:
        if self.needs_reset or self.current is None:
            raise RuntimeError("reset() is required before step()")
        try:
            from placement_future_dp_mlp.geometry import apply_tcp_delta, tcp_delta_between

            self._check_frame(self.current)
            action = six_vector(action, "Physical TCP action")
            c = self.config
            if (
                np.linalg.norm(action[:3]) > c.max_command_translation_m
                or np.linalg.norm(action[3:]) > c.max_command_rotation_rad
            ):
                raise ValueError("Total command exceeds configured bounds")
            target = apply_tcp_delta(self.current.tcp_anchor, action)
            if np.any(target[:3] < c.workspace_min_m) or np.any(target[:3] > c.workspace_max_m):
                raise ValueError("Target leaves configured Cartesian workspace")
            started = self.clock()
            deadline = (
                started + 1 / self.control_hz
                if deadline_monotonic_s is None
                else deadline_monotonic_s
            )
            if not math.isfinite(deadline) or started >= deadline:
                raise TimeoutError("Control deadline missed before command submission")
            receipt = self.backend.execute_tcp_target(
                target,
                observation_sequence=self.current.sequence,
                deadline_monotonic_s=min(deadline, started + c.acknowledgement_timeout_s),
            )
            now = self.clock()
            if (
                receipt.observation_sequence != self.current.sequence
                or not math.isfinite(receipt.acknowledged_monotonic_s)
                or not started <= receipt.acknowledged_monotonic_s <= now
                or now > min(deadline, started + c.acknowledgement_timeout_s)
            ):
                raise TimeoutError("Invalid or late execution acknowledgement")
            accepted = six_vector(receipt.accepted_tcp_target, "Accepted TCP target")
            command_latency_s = receipt.acknowledged_monotonic_s - self.current.captured_monotonic_s
            executed = tcp_delta_between(self.current.tcp_anchor, accepted)
            if (
                np.any(accepted[:3] < c.workspace_min_m)
                or np.any(accepted[:3] > c.workspace_max_m)
                or np.linalg.norm(executed[:3]) > c.max_command_translation_m
                or np.linalg.norm(executed[3:]) > c.max_command_rotation_rad
            ):
                raise ValueError("Backend accepted a command outside validated bounds")
            wait_started = self.clock()
            following = self.backend.observe()
            observation_wait_s = self.clock() - wait_started
            self._check_frame(following)
            if (
                following.sequence <= self.current.sequence
                or following.episode_id != self.current.episode_id
                or following.captured_monotonic_s <= self.current.captured_monotonic_s
                or following.captured_monotonic_s < receipt.acknowledged_monotonic_s
            ):
                raise ValueError("Next observation does not follow the executed command")
            dt = following.captured_monotonic_s - self.current.captured_monotonic_s
            if dt > 1.5 / self.control_hz:
                raise TimeoutError("Observation interval missed the configured control period")
            reward = self.reward.evaluate(following, dt)
            terminated = following.success or following.failure
            truncated = following.timed_out and not terminated
            self.current = following
            if terminated or truncated:
                self.stop("episode finished")
            return StepResult(
                following,
                executed.astype(np.float32),
                reward,
                terminated,
                truncated,
                not terminated,
                receipt.intervention,
                receipt.safety_modified or not np.allclose(accepted, target, atol=1e-8, rtol=0),
                observation_wait_s,
                command_latency_s,
            )
        except Exception:
            self.stop("control or observation fault")
            raise
