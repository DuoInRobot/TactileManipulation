"""模型与时间网格配置，实验参数随 checkpoint 一起保存。"""

import math
from dataclasses import dataclass

ACTION_CONVENTION = "tcp_anchor_cumulative_future_pose_v1"


@dataclass(frozen=True)
class PolicyConfig:
    d_model: int = 128
    heads: int = 4
    layers: int = 4
    ff_multiplier: int = 4
    dropout: float = 0.0
    state_dim: int = 7
    action_dim: int = 6
    horizon: int = 16
    acquisition_hz: float = 20.0
    action_hz: float = 20.0
    camera_names: tuple[str, ...] = ("camera_0",)
    vision_grid: int = 4
    tactile_grid: int = 4
    tactile_downsample: int = 2
    event_features: int = 128
    tactile_history_steps: int = 5
    event_prefix: int = 5
    tactile_prediction_offsets_s: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4)
    future_tactile_max_age_s: float = 0.03
    observation_max_age_s: float = 0.25
    train_diffusion_steps: int = 100
    inference_steps: int = 10
    scheduler: str = "ddim"
    noise_schedule: str = "linear"
    prediction_type: str = "epsilon"
    beta_start: float = 0.0001
    beta_end: float = 0.02
    use_predicted_tactile: bool = True
    use_event: bool = True
    tactile_loss_weight: float = 1.0
    residual_loss_weight: float = 0.01
    quiet_loss_weight: float = 0.0
    # 物理空间范数上限：需按任务验证，并非硬编码的修正方向。
    max_translation_correction_m: float = 0.005
    max_rotation_correction_rad: float = 0.05
    action_convention: str = ACTION_CONVENTION

    def __post_init__(self):
        object.__setattr__(self, "camera_names", tuple(self.camera_names))
        object.__setattr__(
            self, "tactile_prediction_offsets_s", tuple(self.tactile_prediction_offsets_s)
        )
        for name in (
            "d_model",
            "heads",
            "layers",
            "ff_multiplier",
            "state_dim",
            "horizon",
            "vision_grid",
            "tactile_grid",
            "tactile_downsample",
            "event_features",
            "tactile_history_steps",
            "event_prefix",
            "train_diffusion_steps",
            "inference_steps",
        ):
            if type(getattr(self, name)) is not int or getattr(self, name) < 1:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % self.heads or self.d_model < 4:
            raise ValueError("d_model must be >= 4 and divisible by heads")
        if self.action_dim != 6 or self.action_convention != ACTION_CONVENTION:
            raise ValueError("This adapter implements the verified 6D TCP anchor convention only")
        if not 1 <= self.event_prefix <= self.horizon:
            raise ValueError("event_prefix must lie within horizon")
        if not 1 <= self.inference_steps <= self.train_diffusion_steps:
            raise ValueError("inference_steps must lie within training diffusion steps")
        if (self.scheduler, self.noise_schedule, self.prediction_type) != (
            "ddim",
            "linear",
            "epsilon",
        ):
            raise ValueError(
                "Supported scheduler: deterministic DDIM, linear beta, epsilon prediction"
            )
        if not 0 < self.beta_start < self.beta_end < 1:
            raise ValueError("Require 0 < beta_start < beta_end < 1")
        if not 0 <= self.dropout < 1:
            raise ValueError("dropout must be in [0,1)")
        for name in (
            "acquisition_hz",
            "action_hz",
            "future_tactile_max_age_s",
            "observation_max_age_s",
            "max_translation_correction_m",
            "max_rotation_correction_rad",
        ):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) <= 0:
                raise ValueError(f"{name} must be finite and positive")
        if self.acquisition_hz != self.action_hz:
            raise ValueError("RGB/tactile/state acquisition and action frequency must match")
        for name in ("tactile_loss_weight", "residual_loss_weight", "quiet_loss_weight"):
            if not math.isfinite(getattr(self, name)) or getattr(self, name) < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
        offsets = self.tactile_prediction_offsets_s
        if (
            not offsets
            or any(not math.isfinite(x) or x <= 0 for x in offsets)
            or any(b <= a for a, b in zip(offsets, offsets[1:]))
        ):
            raise ValueError("Prediction offsets must be finite, positive and increasing")
        if (
            not self.camera_names
            or len(set(self.camera_names)) != len(self.camera_names)
            or any(not isinstance(x, str) or not x for x in self.camera_names)
        ):
            raise ValueError("camera_names must contain unique nonempty identifiers")

    @property
    def tactile_dim(self) -> int:
        return 4 * self.tactile_grid**2
