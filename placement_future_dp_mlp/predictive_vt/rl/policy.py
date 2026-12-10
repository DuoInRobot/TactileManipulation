"""冻结 DP 生成基础动作，Event-RL 只修正当前要执行的第一步。"""

from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..policy import Observation, PredictiveVTPolicy
from .config import RLConfig, RuntimeConfig
from .networks import EventActor
from .state import ResidualState


@dataclass
class PreparedDecision:
    state: ResidualState
    base_plan: Tensor  # 物理空间 [B,H,6]，全部相对同一当前实测锚点
    predicted_tactile: Tensor | None


class EventRLPolicy(nn.Module):
    def __init__(self, base: PredictiveVTPolicy, config: RLConfig, *, actor_device="cpu"):
        super().__init__()
        self.base = base.requires_grad_(False).eval()
        for parameter in self.base.parameters():
            parameter.grad = None
        self.config = config
        self.actor = EventActor(base.config, config).to(actor_device)
        self.runtime_config = RuntimeConfig(control_hz=base.config.action_hz)
        # 控制侧常驻归一化参数，避免每周期从 GPU 读取。
        self.actor_center = base.action_center.detach().to(actor_device).clone()
        self.actor_scale = base.action_scale.detach().to(actor_device).clone()
        self.actor_version = 0
        self.hardware_ready = False
        self.normalization_id = None
        generator = torch.Generator().manual_seed(config.base_noise_seed)
        noise = torch.randn(1, base.config.horizon, 6, generator=generator)
        self.register_buffer("base_noise", noise.to(base.action_center.device))

    @classmethod
    def from_base_checkpoint(cls, path, config: RLConfig, device="cpu"):
        from ..checkpoint import load_checkpoint
        from .checkpoint import normalization_id

        base, saved = load_checkpoint(path, device)
        if saved["stage"] != "diffusion" or saved["step"] < 1:
            raise ValueError("A trained Stage 1 diffusion checkpoint is required")
        policy = cls(base, config)
        policy.hardware_ready = not saved["metadata"].get("synthetic", False)
        policy.normalization_id = normalization_id(saved["statistics"])
        return policy, saved

    def train(self, mode: bool = True):
        super().train(mode)
        self.base.eval()
        return self

    @torch.no_grad()
    def generate_plan(self, obs: Observation):
        """仅规划线程调用；返回物理计划及冻结条件上下文。"""
        self.base.eval()
        obs = obs.to(self.base.action_center.device)
        condition, predicted = self.base.condition(obs)
        batch = obs.rgb.shape[0]
        # 固定去噪初值，避免 DP 采样噪声被错误当成 Event 的控制效果。
        plan = self.base.diffusion.sample(
            condition, initial_noise=self.base_noise.expand(batch, -1, -1)
        )
        return plan * self.base.action_scale + self.base.action_center, condition.mean(1), predicted

    @torch.no_grad()
    def prepare(self, obs: Observation) -> PreparedDecision:
        """单次离线诊断入口；在线循环通过缓存调用 prepare_cached。"""
        plan, context, predicted = self.generate_plan(obs)
        return self.prepare_cached(obs, plan, context, predicted=predicted)

    @torch.no_grad()
    def prepare_cached(
        self, obs, physical_plan, context, *, plan_mask=None, plan_meta=None, predicted=None
    ) -> PreparedDecision:
        device = self.actor.physical_limits.device
        # RGB 不进入快反馈分支，避免整段图像跨设备传输。
        from dataclasses import replace

        obs = replace(
            obs,
            **{
                name: getattr(obs, name).to(device)
                for name in (
                    "state",
                    "state_times",
                    "snapshot_time",
                    "tactile_history",
                    "tactile_times",
                    "tactile_mask",
                )
                if getattr(obs, name) is not None
            },
        )
        physical_plan = physical_plan.to(device)
        plan = (physical_plan - self.actor_center) / self.actor_scale
        context = context.to(device)
        batch, c = plan.shape[0], self.base.config
        if (
            obs.state.ndim != 3
            or obs.state.shape[0] != batch
            or obs.state.shape[1] < 1
            or obs.state.shape[2] != c.state_dim
            or obs.state_times.shape != obs.state.shape[:2]
            or obs.snapshot_time.shape != (batch,)
        ):
            raise ValueError("Invalid feedback proprioception shape")
        if (
            not all(
                torch.isfinite(x).all() for x in (obs.state, obs.state_times, obs.snapshot_time)
            )
            or (obs.state_times[:, 1:] <= obs.state_times[:, :-1]).any()
            or (obs.state_times > obs.snapshot_time[:, None]).any()
            or (obs.snapshot_time - obs.state_times[:, -1] > c.observation_max_age_s).any()
        ):
            raise ValueError("Feedback proprioception must be finite, causal and fresh")
        if plan_mask is None:
            plan_mask = torch.ones(plan.shape[:2], dtype=torch.bool, device=device)
        else:
            plan_mask = plan_mask.to(device)
        if plan_meta is None:
            plan_meta = plan.new_zeros(batch, 3)
        else:
            plan_meta = plan_meta.to(device)
        size = self.config.tactile_size
        tactile = plan.new_zeros(batch, c.tactile_history_steps, 2, 2, size, size)
        ages = plan.new_zeros(batch, c.tactile_history_steps)
        valid = torch.zeros(batch, device=plan.device, dtype=torch.bool)
        history, times = obs.tactile_history, obs.tactile_times
        if history is not None:
            if (
                history.ndim != 6
                or history.shape[:4] != (batch, c.tactile_history_steps, 2, 2)
                or history.dtype != torch.float32
                or history.device != plan.device
                or min(history.shape[-2:]) < 1
            ):
                raise ValueError("Invalid actual tactile history")
            if times is not None:
                if times.shape != history.shape[:2] or times.device != plan.device:
                    raise ValueError("Invalid tactile clock")
                mask = (
                    obs.tactile_mask
                    if obs.tactile_mask is not None
                    else torch.ones_like(times, dtype=torch.bool)
                )
                if (
                    mask.shape != times.shape
                    or mask.dtype != torch.bool
                    or mask.device != plan.device
                ):
                    raise ValueError("Invalid tactile mask")
                valid = (
                    mask.all(1)
                    & torch.isfinite(times).all(1)
                    & torch.isfinite(history).flatten(1).all(1)
                )
                valid &= (times[:, 1:] > times[:, :-1]).all(1) & (
                    times <= obs.snapshot_time[:, None]
                ).all(1)
                valid &= obs.snapshot_time - times[:, -1] <= c.observation_max_age_s
                safe = torch.where(valid[:, None, None, None, None, None], history, 0)
                tactile = F.adaptive_avg_pool2d(safe.flatten(0, 3).unsqueeze(1), size).reshape_as(
                    tactile
                )
                ages = torch.where(valid[:, None], times - obs.snapshot_time[:, None], 0).float()
        state = ResidualState(
            tactile,
            ages,
            obs.state[:, -1].float(),
            plan[:, 0],
            context,
            valid,
            plan,
            plan_mask,
            plan_meta,
        )
        state.validate()
        return PreparedDecision(state, physical_plan, predicted)

    @torch.no_grad()
    def act(
        self,
        prepared: PreparedDecision,
        *,
        deterministic: bool = True,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        self.actor.eval()
        unit, log_prob = self.actor.sample(
            prepared.state, deterministic=deterministic, generator=generator
        )
        delta = unit * self.actor.physical_limits
        final_plan = prepared.base_plan.clone()
        final_plan[:, 0] += delta
        if not torch.isfinite(final_plan).all():
            raise FloatingPointError("Nonfinite residual action")
        return {
            "unit_action": unit,
            "log_prob": log_prob,
            "delta_action": delta,
            "base_action": prepared.base_plan[:, 0],
            "action": final_plan[:, 0],
            "base_plan": prepared.base_plan,
            "final_plan": final_plan,
            "event_valid": prepared.state.valid,
        }

    def predict_action(
        self,
        obs: Observation,
        *,
        deterministic: bool = True,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        return self.act(self.prepare(obs), deterministic=deterministic, generator=generator)

    def synchronize(self, actor_state: dict[str, Tensor], version: int) -> None:
        if version <= self.actor_version:
            return
        if not all(torch.isfinite(value).all() for value in actor_state.values()):
            raise ValueError("Nonfinite actor snapshot")
        if not torch.equal(actor_state["physical_limits"].cpu(), self.actor.physical_limits.cpu()):
            raise ValueError("Actor action limits changed during synchronization")
        self.actor.load_state_dict(actor_state, strict=True)
        self.actor_version = version
