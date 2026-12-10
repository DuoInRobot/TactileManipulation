"""线程安全、有限容量经验池；真实命令归因与 episode 边界显式保存。"""

import math
import threading
from dataclasses import dataclass

import torch
from torch import Tensor

from .state import ResidualState


@dataclass
class Transition:
    state: ResidualState
    next_state: ResidualState
    proposed_unit_action: Tensor  # [1,6]
    executed_unit_action: Tensor  # [1,6]，由最终确认命令减基础动作换算
    base_action: Tensor  # [1,6]，物理空间
    proposed_action: Tensor
    executed_action: Tensor
    reward: float
    terminated: bool
    truncated: bool
    bootstrap: bool  # 正常超时有有效末状态时可 bootstrap；通信故障不可
    intervention: bool = False
    safety_modified: bool = False
    eligible: bool = True  # 超出残差动作空间的数据保留日志，但不用于 SAC
    policy_version: int = 0
    episode_id: str = ""
    observed_at_s: float = 0.0
    next_observed_at_s: float = 0.05
    observation_sequence: int = 0
    next_observation_sequence: int = 1

    def validate(self):
        self.state.validate()
        self.next_state.validate()
        if self.state.base_action.shape[0] != 1 or self.next_state.base_action.shape[0] != 1:
            raise ValueError("Replay accepts individual transitions with batch size 1")
        for key, value in self.state.as_dict().items():
            if value.shape != self.next_state.as_dict()[key].shape:
                raise ValueError("Current/next observation schemas differ")
        for name in (
            "proposed_unit_action",
            "executed_unit_action",
            "base_action",
            "proposed_action",
            "executed_action",
        ):
            value = getattr(self, name)
            if (
                value.shape != (1, 6)
                or value.dtype != torch.float32
                or not torch.isfinite(value).all()
            ):
                raise ValueError(f"{name} must be finite float32 [1,6]")
        if not math.isfinite(self.reward):
            raise ValueError("Reward must be finite")
        if (
            not math.isfinite(self.observed_at_s)
            or not math.isfinite(self.next_observed_at_s)
            or self.next_observed_at_s <= self.observed_at_s
            or self.next_observation_sequence <= self.observation_sequence
        ):
            raise ValueError("Transition must advance the acquisition clock and sequence")
        if any(
            type(getattr(self, key)) is not bool
            for key in (
                "terminated",
                "truncated",
                "bootstrap",
                "intervention",
                "safety_modified",
                "eligible",
            )
        ):
            raise ValueError("Transition flags must be booleans")
        if self.terminated and self.bootstrap:
            raise ValueError("Terminated transitions cannot bootstrap")
        if not self.terminated and not self.truncated and not self.bootstrap:
            raise ValueError("A nonterminal transition must bootstrap")
        if (self.proposed_unit_action.abs() > 1 + 1e-6).any():
            raise ValueError("Proposed residual lies outside [-1,1]")
        if self.eligible and (self.executed_unit_action.abs() > 1 + 1e-5).any():
            raise ValueError("Out-of-domain interventions cannot be SAC training samples")
        if (
            self.eligible
            and not bool(self.state.valid[0])
            and self.executed_unit_action.abs().max() > 1e-6
        ):
            raise ValueError("Invalid tactile state only admits zero residual")

    def payload(self) -> dict:
        return {
            key: value.clone_cpu().as_dict()
            if isinstance(value, ResidualState)
            else value.detach().cpu().clone()
            if isinstance(value, Tensor)
            else value
            for key, value in self.__dict__.items()
        }

    @classmethod
    def from_payload(cls, payload: dict) -> "Transition":
        values = dict(payload)
        for key in ("state", "next_state"):
            values[key] = ResidualState(**values[key])
        result = cls(**values)
        result.validate()
        return result


@dataclass
class ReplayBatch:
    state: ResidualState
    next_state: ResidualState
    action: Tensor
    reward: Tensor
    bootstrap: Tensor

    def to(self, device) -> "ReplayBatch":
        return ReplayBatch(
            self.state.to(device),
            self.next_state.to(device),
            self.action.to(device),
            self.reward.to(device),
            self.bootstrap.to(device),
        )


class ReplayBuffer:
    def __init__(self, capacity: int, seed: int = 42):
        if type(capacity) is not int or capacity < 1:
            raise ValueError("Replay capacity must be positive")
        self.capacity = capacity
        self._items: list[Transition] = []
        self._position = 0
        self.total_added = 0
        self._rng = torch.Generator().manual_seed(seed)
        self._lock = threading.RLock()

    def __len__(self):
        with self._lock:
            return len(self._items)

    @property
    def eligible_count(self):
        with self._lock:
            return sum(item.eligible for item in self._items)

    def append(self, transition: Transition) -> None:
        transition.validate()
        owned = Transition.from_payload(transition.payload())
        with self._lock:
            if self._items:
                first = self._items[0].state.as_dict()
                if any(
                    value.shape != first[key].shape for key, value in owned.state.as_dict().items()
                ):
                    raise ValueError("Replay observation schema changed")
            if len(self._items) < self.capacity:
                self._items.append(owned)
            else:
                self._items[self._position] = owned
            self._position = (self._position + 1) % self.capacity
            self.total_added += 1

    def sample(self, batch_size: int) -> ReplayBatch:
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("batch_size must be positive")
        with self._lock:
            eligible = [item for item in self._items if item.eligible]
            if not eligible:
                raise ValueError("Replay has no trainable transitions")
            indices = torch.randint(len(eligible), (batch_size,), generator=self._rng).tolist()
            selected = [eligible[index] for index in indices]
            return ReplayBatch(
                ResidualState.concatenate([item.state for item in selected]),
                ResidualState.concatenate([item.next_state for item in selected]),
                torch.cat([item.executed_unit_action for item in selected]),
                torch.tensor([item.reward for item in selected], dtype=torch.float32),
                torch.tensor([item.bootstrap for item in selected], dtype=torch.float32),
            )

    def state_dict(self) -> dict:
        with self._lock:
            return {
                "capacity": self.capacity,
                "position": self._position,
                "total_added": self.total_added,
                "rng": self._rng.get_state(),
                "items": [item.payload() for item in self._items],
            }

    def load_state_dict(self, saved: dict):
        items = [Transition.from_payload(item) for item in saved["items"]]
        if (
            saved["capacity"] != self.capacity
            or len(items) > self.capacity
            or not 0 <= saved["position"] < self.capacity
            or saved["total_added"] < len(items)
        ):
            raise ValueError("Invalid replay checkpoint")
        if items:
            shapes = {key: value.shape for key, value in items[0].state.as_dict().items()}
            if any(
                {key: value.shape for key, value in item.state.as_dict().items()} != shapes
                for item in items
            ):
                raise ValueError("Mixed observation schemas in replay checkpoint")
        with self._lock:
            self._items, self._position, self.total_added = (
                items,
                saved["position"],
                saved["total_added"],
            )
            self._rng.set_state(saved["rng"])
