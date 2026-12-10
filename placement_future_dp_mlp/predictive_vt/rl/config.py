"""RL 参数与硬件参数分离；未知物理限制不自动填入示例值。"""

import math
from dataclasses import dataclass


@dataclass(frozen=True)
class RLConfig:
    hidden_dim: int = 128
    tactile_size: int = 16
    tactile_features: int = 32
    gamma: float = 0.99
    tau: float = 0.005
    learning_rate: float = 0.0003
    initial_alpha: float = 0.01
    target_entropy: float = -6.0
    log_std_min: float = -5.0
    log_std_max: float = 0.0
    initial_log_std: float = -3.0
    batch_size: int = 64
    replay_capacity: int = 5000
    learning_starts: int = 128
    sync_every_updates: int = 10
    grad_clip: float = 10.0
    # 实验幅度上限，不等同于真机已经验证的允许值。
    max_translation_m: float = 0.005
    max_rotation_rad: float = 0.05
    base_noise_seed: int = 42
    seed: int = 42

    def __post_init__(self):
        for name in (
            "hidden_dim",
            "tactile_size",
            "tactile_features",
            "batch_size",
            "replay_capacity",
            "learning_starts",
            "sync_every_updates",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.tactile_size < 4 or self.replay_capacity < self.learning_starts:
            raise ValueError("Require tactile_size >= 4 and replay_capacity >= learning_starts")
        for name in (
            "learning_rate",
            "initial_alpha",
            "grad_clip",
            "max_translation_m",
            "max_rotation_rad",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if not 0 < self.gamma <= 1 or not 0 < self.tau <= 1:
            raise ValueError("gamma/tau must lie in (0,1]")
        if not all(
            math.isfinite(x)
            for x in (self.log_std_min, self.log_std_max, self.initial_log_std, self.target_entropy)
        ):
            raise ValueError("Entropy and log standard deviation must be finite")
        if not self.log_std_min <= self.initial_log_std <= self.log_std_max:
            raise ValueError("initial_log_std must lie between configured bounds")
        if type(self.seed) is not int or type(self.base_noise_seed) is not int:
            raise ValueError("Seeds must be integers")


@dataclass(frozen=True)
class RuntimeConfig:
    """在线调度频率；不改变离线数据的动作时间网格。"""

    control_hz: float = 20.0
    planner_hz: float = 5.0
    execute_steps: int = 4
    switch_blend_steps: int = 2
    learner_hz: float = 8.0
    max_plan_age_s: float = 0.6
    startup_timeout_s: float = 10.0
    worker_shutdown_timeout_s: float = 10.0

    def __post_init__(self):
        for name in (
            "control_hz",
            "planner_hz",
            "learner_hz",
            "max_plan_age_s",
            "startup_timeout_s",
            "worker_shutdown_timeout_s",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.planner_hz > self.control_hz:
            raise ValueError("planner_hz must not exceed control_hz")
        if type(self.execute_steps) is not int or self.execute_steps < 1:
            raise ValueError("execute_steps must be a positive integer")
        if type(self.switch_blend_steps) is not int or self.switch_blend_steps < 0:
            raise ValueError("switch_blend_steps must be a nonnegative integer")
        if self.max_plan_age_s <= self.execute_steps / self.control_hz:
            raise ValueError("Plan lifetime must exceed the nominal execution chunk")


@dataclass(frozen=True)
class HardwareConfig:
    enabled: bool = False
    backend_name: str | None = None
    endpoint: str | None = None
    control_hz: float = 20.0
    robot_base_frame: str | None = None
    tcp_frame: str | None = None
    shear_units: str | None = None
    shear_axis_convention: str | None = None
    normalization_id: str | None = None
    success_definition: str | None = None
    reset_strategy: str | None = None
    intervention_source: str | None = None
    max_observation_age_s: float | None = None
    acknowledgement_timeout_s: float | None = None
    workspace_min_m: tuple[float, float, float] | None = None
    workspace_max_m: tuple[float, float, float] | None = None
    max_command_translation_m: float | None = None
    max_command_rotation_rad: float | None = None
    validated_residual_translation_m: float | None = None
    validated_residual_rotation_rad: float | None = None

    def validate_for_use(self) -> None:
        if not self.enabled:
            raise ValueError("Hardware is disabled; use the offline mock backend")
        for name in (
            "backend_name",
            "endpoint",
            "robot_base_frame",
            "tcp_frame",
            "shear_units",
            "shear_axis_convention",
            "normalization_id",
            "success_definition",
            "reset_strategy",
            "intervention_source",
        ):
            if not isinstance(getattr(self, name), str) or not getattr(self, name).strip():
                raise ValueError(f"Unresolved hardware parameter: {name}")
        for name in (
            "control_hz",
            "max_observation_age_s",
            "acknowledgement_timeout_s",
            "max_command_translation_m",
            "max_command_rotation_rad",
            "validated_residual_translation_m",
            "validated_residual_rotation_rad",
        ):
            value = getattr(self, name)
            if value is None or not math.isfinite(value) or value <= 0:
                raise ValueError(f"Unresolved/invalid hardware parameter: {name}")
        low, high = self.workspace_min_m, self.workspace_max_m
        if (
            low is None
            or high is None
            or len(low) != 3
            or len(high) != 3
            or not all(math.isfinite(x) for x in (*low, *high))
            or any(a >= b for a, b in zip(low, high))
        ):
            raise ValueError("Explicit validated Cartesian workspace bounds are required")
