"""单步 tanh-Gaussian Actor 与双 Q；熵在无量纲残差空间中计算。"""

import math
from dataclasses import replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import PolicyConfig
from ..encoders import TactileEncoder, mlp
from .config import RLConfig
from .state import ResidualState


class StateEncoder(nn.Module):
    def __init__(self, policy: PolicyConfig, config: RLConfig):
        super().__init__()
        self.policy, self.config = policy, config
        self.tactile = TactileEncoder(
            replace(
                policy, tactile_grid=2, tactile_downsample=1, event_features=config.tactile_features
            )
        )
        size = policy.tactile_history_steps * (config.tactile_features + 1)
        size += config.tactile_features + 1 + policy.state_dim + 6 + policy.d_model + 1
        size += policy.horizon * 7 + 3
        self.fusion = nn.Sequential(
            mlp(size, config.hidden_dim, config.hidden_dim), nn.LayerNorm(config.hidden_dim)
        )

    def forward(self, state: ResidualState) -> Tensor:
        features = self.tactile(state.tactile)
        features = features * state.valid[:, None, None]
        difference = features[:, -1] - features[:, 0]
        full_history = torch.cat((features, state.ages[..., None]), dim=-1).flatten(1)
        context = torch.cat(
            (
                full_history,
                difference,
                difference.norm(dim=-1, keepdim=True),
                state.proprio,
                state.base_action,
                state.context,
                state.valid[:, None].float(),
                (state.plan * state.plan_mask[..., None]).flatten(1),
                state.plan_mask.float(),
                state.plan_meta,
            ),
            dim=-1,
        )
        return self.fusion(context)


class EventActor(nn.Module):
    def __init__(self, policy: PolicyConfig, config: RLConfig):
        super().__init__()
        self.config = config
        self.encoder = StateEncoder(policy, config)
        self.mean = nn.Linear(config.hidden_dim, 6)
        self.log_std = nn.Linear(config.hidden_dim, 6)
        nn.init.zeros_(self.mean.weight)
        nn.init.zeros_(self.mean.bias)
        nn.init.zeros_(self.log_std.weight)
        nn.init.constant_(self.log_std.bias, config.initial_log_std)
        # 每轴 bound/sqrt(3)，保证平移和旋转三维范数各不超过对应 bound。
        limits = [config.max_translation_m / math.sqrt(3)] * 3 + [
            config.max_rotation_rad / math.sqrt(3)
        ] * 3
        self.register_buffer("physical_limits", torch.tensor(limits, dtype=torch.float32))

    def sample(
        self,
        state: ResidualState,
        *,
        deterministic: bool = False,
        generator: torch.Generator | None = None,
    ) -> tuple[Tensor, Tensor]:
        hidden = self.encoder(state)
        mean = self.mean(hidden)
        log_std = self.log_std(hidden).clamp(self.config.log_std_min, self.config.log_std_max)
        noise = (
            torch.zeros_like(mean)
            if deterministic
            else torch.randn(mean.shape, device=mean.device, generator=generator)
        )
        pre_tanh = mean + log_std.exp() * noise
        action = pre_tanh.tanh()
        gaussian = -0.5 * (noise.square() + 2 * log_std + math.log(2 * math.pi))
        jacobian = 2 * (math.log(2) - pre_tanh - F.softplus(-2 * pre_tanh))
        log_prob = (gaussian - jacobian).sum(dim=-1)
        # 缺失触觉采用确定性的零修正，不对这一退化分布计算探索熵。
        return torch.where(state.valid[:, None], action, 0), torch.where(state.valid, log_prob, 0)


class TwinCritic(nn.Module):
    def __init__(self, policy: PolicyConfig, config: RLConfig):
        super().__init__()
        self.encoder = StateEncoder(policy, config)
        self.q1 = mlp(config.hidden_dim + 6, config.hidden_dim, 1)
        self.q2 = mlp(config.hidden_dim + 6, config.hidden_dim, 1)

    def forward(self, state: ResidualState, unit_action: Tensor) -> tuple[Tensor, Tensor]:
        features = torch.cat((self.encoder(state), unit_action), dim=-1)
        return self.q1(features).squeeze(-1), self.q2(features).squeeze(-1)
