"""RL checkpoint 包含冻结 DP、双 Q、优化器、温度、经验池和独立随机数状态。"""

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

import torch

from ..config import PolicyConfig
from ..data import validate_statistics
from ..policy import PredictiveVTPolicy
from .config import RLConfig, RuntimeConfig
from .learner import SACLearner
from .policy import EventRLPolicy
from .replay_buffer import ReplayBuffer
from .state import ResidualState


def normalization_id(statistics: dict) -> str:
    return hashlib.sha256(
        json.dumps(statistics, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def _cpu(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _cpu(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(_cpu(item) for item in value)
    return value


def save_rl_checkpoint(
    path,
    policy: EventRLPolicy,
    learner: SACLearner,
    replay: ReplayBuffer,
    *,
    statistics: dict,
    metadata: dict,
    collector_rng: torch.Tensor | None = None,
):
    validate_statistics(statistics, policy.base.config)
    if asdict(policy.config) != asdict(learner.config) or asdict(policy.base.config) != asdict(
        learner.policy_config
    ):
        raise ValueError("Actor/learner configuration mismatch")
    for key, actual in (("center", policy.base.action_center), ("scale", policy.base.action_scale)):
        if not torch.equal(
            torch.tensor(statistics["action"][key], dtype=torch.float32), actual.cpu()
        ):
            raise ValueError("DP action statistics mismatch")
    saved = {
        "format": "predictive_vt_event_sac_v2",
        "runtime_config": asdict(policy.runtime_config),
        "policy_config": asdict(policy.base.config),
        "rl_config": asdict(policy.config),
        "base": policy.base.state_dict(),
        "base_noise": policy.base_noise,
        "actor": policy.actor.state_dict(),
        "actor_version": policy.actor_version,
        "learner": learner.state_dict(),
        "replay": replay.state_dict(),
        "statistics": statistics,
        "normalization_id": normalization_id(statistics),
        "metadata": metadata,
        "collector_rng": collector_rng,
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        torch.save(_cpu(saved), stream)


def load_rl_checkpoint(path, device="cpu", *, actor_device="cpu", training=True):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if saved.get("format") != "predictive_vt_event_sac_v2":
        raise ValueError("Expected Event SAC v2 with cached-plan state; restart RL from Stage 1 DP")
    pc, rc = PolicyConfig(**saved["policy_config"]), RLConfig(**saved["rl_config"])
    stats = saved["statistics"]
    validate_statistics(stats, pc)
    if saved["normalization_id"] != normalization_id(stats):
        raise ValueError("Normalization metadata is corrupted")
    base = PredictiveVTPolicy(
        pc, action_center=stats["action"]["center"], action_scale=stats["action"]["scale"]
    )
    if not all(torch.isfinite(value).all() for value in saved["base"].values()):
        raise ValueError("Nonfinite base checkpoint")
    for name, value in (
        ("action_center", stats["action"]["center"]),
        ("action_scale", stats["action"]["scale"]),
    ):
        if not torch.equal(saved["base"][name], torch.tensor(value, dtype=torch.float32)):
            raise ValueError("Base buffers disagree with normalization")
    base.load_state_dict(saved["base"], strict=True)
    policy = EventRLPolicy(base.to(device), rc, actor_device=actor_device)
    policy.runtime_config = RuntimeConfig(**saved["runtime_config"])
    if not torch.equal(policy.base_noise.cpu(), saved["base_noise"]):
        raise ValueError("Frozen DP noise/config mismatch")
    for actor_state in (saved["actor"], saved["learner"]["actor"]):
        if not torch.equal(actor_state["physical_limits"], policy.actor.physical_limits.cpu()):
            raise ValueError("Residual physical limits/config mismatch")
        if not all(torch.isfinite(value).all() for value in actor_state.values()):
            raise ValueError("Nonfinite actor checkpoint")
    policy.actor.load_state_dict(saved["actor"], strict=True)
    policy.actor_version = int(saved["actor_version"])
    learner = replay = None
    if training:
        learner = SACLearner(pc, rc, device=device)
        learner.load_state_dict(saved["learner"])
        replay = ReplayBuffer(rc.replay_capacity, rc.seed)
        replay.load_state_dict(saved["replay"])
    if saved["replay"]["items"]:
        state = ResidualState(**saved["replay"]["items"][0]["state"])
        if (
            state.tactile.shape[1:]
            != (pc.tactile_history_steps, 2, 2, rc.tactile_size, rc.tactile_size)
            or state.proprio.shape[1] != pc.state_dim
            or state.context.shape[1] != pc.d_model
            or state.plan.shape[1:] != (pc.horizon, 6)
        ):
            raise ValueError("Replay schema/config mismatch")
    policy.normalization_id = saved["normalization_id"]
    policy.hardware_ready = bool(saved["metadata"].get("robot_connected")) and not saved[
        "metadata"
    ].get("contains_mock_data", True)
    return policy.eval(), learner, replay, saved
