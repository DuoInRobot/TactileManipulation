"""协议测试假设备：不模拟接触物理，不能用于证明真机策略性能。"""

from uuid import uuid4

import numpy as np
import torch

from ..config import PolicyConfig
from ..policy import Observation
from .environment import RewardConfig, SensorFrame, StepResult, six_vector


class MockRobotEnv:
    is_hardware = False

    def __init__(self, config: PolicyConfig, *, episode_steps: int = 20, seed: int = 42):
        if episode_steps < 1:
            raise ValueError("episode_steps must be positive")
        self.config, self.control_hz, self.episode_steps = config, config.action_hz, episode_steps
        self.rng = np.random.default_rng(seed)
        self.reward = RewardConfig()
        self.episode, self.sequence, self.steps = 0, 0, 0
        self.error = np.zeros(6, dtype=np.float32)
        self.stopped = True
        self.session_id = uuid4().hex[:12]

    def _frame(self, *, terminal=False) -> SensorFrame:
        c = self.config
        state = torch.zeros(1, 2, c.state_dim)
        state[0, :, : min(6, c.state_dim)] = torch.from_numpy(self.error[: min(6, c.state_dim)])
        rgb = torch.zeros(1, 2, len(c.camera_names), 3, 16, 16)
        rgb[:, :, :, :3] = float(self.error[:3].mean())
        shear = torch.zeros(1, c.tactile_history_steps, 2, 2, 16, 16)
        shear[:, :, 0, 0] = float(self.error[0] * 100)
        shear[:, :, 1, 1] = float(self.error[1] * 100)
        times = torch.tensor([[-1 / self.control_hz, 0.0]])
        obs = Observation(
            rgb,
            state,
            times,
            times.clone(),
            torch.zeros(1),
            shear,
            torch.arange(1 - c.tactile_history_steps, 1)[None].float() / self.control_hz,
        )
        success = terminal and bool(np.linalg.norm(self.error[:3]) < 0.005)
        return SensorFrame(
            obs,
            np.zeros(6),
            self.sequence,
            self.sequence / self.control_hz,
            "mock-only",
            f"{self.session_id}/{self.episode}",
            success=success,
            timed_out=terminal and not success,
        )

    def reset(self) -> SensorFrame:
        self.episode += 1
        self.sequence += 1
        self.steps = 0
        self.error = self.rng.uniform(-0.02, 0.02, 6).astype(np.float32)
        self.stopped = False
        return self._frame()

    def step(self, action: np.ndarray, *, deadline_monotonic_s=None) -> StepResult:
        if self.stopped:
            raise RuntimeError("Mock environment requires reset")
        action = six_vector(action, "mock action").astype(np.float32)
        self.error -= action
        self.steps += 1
        self.sequence += 1
        frame = self._frame(terminal=self.steps >= self.episode_steps)
        terminated, truncated = frame.success or frame.failure, frame.timed_out
        self.stopped = terminated or truncated
        return StepResult(
            frame,
            action,
            self.reward.evaluate(frame, 1 / self.control_hz),
            terminated,
            truncated,
            not terminated,
        )

    def stop(self, reason: str):
        self.stopped = True
