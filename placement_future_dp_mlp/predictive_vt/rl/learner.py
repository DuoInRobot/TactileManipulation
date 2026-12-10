"""SAC：双 Q、目标网络 Polyak 更新及自适应温度。"""

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F

from ..config import PolicyConfig
from .config import RLConfig
from .networks import EventActor, TwinCritic
from .replay_buffer import ReplayBatch


class SACLearner:
    def __init__(
        self,
        policy: PolicyConfig,
        config: RLConfig,
        *,
        actor_state: dict | None = None,
        device="cpu",
    ):
        self.policy_config, self.config = policy, config
        self.device = torch.device(device)
        self.actor = EventActor(policy, config).to(self.device)
        if actor_state is not None:
            self.actor.load_state_dict(actor_state)
        self.critic = TwinCritic(policy, config).to(self.device)
        self.target_critic = copy.deepcopy(self.critic).requires_grad_(False).eval()
        self.log_alpha = nn.Parameter(
            torch.tensor(math.log(config.initial_alpha), device=self.device)
        )
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=config.learning_rate)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=config.learning_rate)
        self.alpha_optimizer = torch.optim.Adam([self.log_alpha], lr=config.learning_rate)
        self.generator = torch.Generator(device=self.device).manual_seed(config.seed)
        self.updates = 0

    @property
    def alpha(self):
        return self.log_alpha.exp()

    @torch.no_grad()
    def td_target(self, batch: ReplayBatch):
        next_action, next_log_prob = self.actor.sample(batch.next_state, generator=self.generator)
        q1, q2 = self.target_critic(batch.next_state, next_action)
        return batch.reward + self.config.gamma * batch.bootstrap * (
            torch.minimum(q1, q2) - self.alpha * next_log_prob
        )

    def _step(self, loss, optimizer, parameters):
        if not torch.isfinite(loss):
            raise FloatingPointError("Nonfinite SAC loss")
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(parameters, self.config.grad_clip, error_if_nonfinite=True)
        optimizer.step()

    def update(self, batch: ReplayBatch) -> dict[str, float]:
        batch = batch.to(self.device)
        batch.state.validate()
        batch.next_state.validate()
        count = batch.state.base_action.shape[0]
        if (
            batch.action.shape != (count, 6)
            or batch.reward.shape != (count,)
            or batch.bootstrap.shape != (count,)
            or not torch.isfinite(batch.action).all()
            or not torch.isfinite(batch.reward).all()
            or (batch.action.abs() > 1 + 1e-5).any()
            or not ((batch.bootstrap == 0) | (batch.bootstrap == 1)).all()
        ):
            raise ValueError("Invalid SAC batch")
        self.actor.train()
        self.critic.train()
        target = self.td_target(batch)
        q1, q2 = self.critic(batch.state, batch.action)
        critic_loss = F.mse_loss(q1, target) + F.mse_loss(q2, target)
        self._step(critic_loss, self.critic_optimizer, self.critic.parameters())
        self.critic_optimizer.zero_grad(set_to_none=True)
        self.critic.requires_grad_(False)
        actor_loss = self.log_alpha.new_zeros(())
        alpha_loss = self.log_alpha.new_zeros(())
        try:
            action, log_prob = self.actor.sample(batch.state, generator=self.generator)
            q1, q2 = self.critic(batch.state, action)
            valid = batch.state.valid
            if valid.any():
                actor_loss = (self.alpha.detach() * log_prob - torch.minimum(q1, q2))[valid].mean()
                self._step(actor_loss, self.actor_optimizer, self.actor.parameters())
                alpha_loss = -(
                    self.log_alpha * (log_prob.detach() + self.config.target_entropy)[valid]
                ).mean()
                self._step(alpha_loss, self.alpha_optimizer, [self.log_alpha])
                with torch.no_grad():
                    self.log_alpha.clamp_(-12, 3)
        finally:
            self.critic.requires_grad_(True)
        with torch.no_grad():
            for target_parameter, source in zip(
                self.target_critic.parameters(), self.critic.parameters()
            ):
                target_parameter.lerp_(source, self.config.tau)
        self.updates += 1
        return {
            "updates": self.updates,
            "critic_loss": float(critic_loss.detach()),
            "actor_loss": float(actor_loss.detach()),
            "alpha_loss": float(alpha_loss.detach()),
            "alpha": float(self.alpha.detach()),
            "target_q_mean": float(target.mean()),
            "valid_fraction": float(batch.state.valid.float().mean()),
        }

    def actor_snapshot(self) -> tuple[int, dict]:
        return self.updates, {
            key: value.detach().cpu().clone() for key, value in self.actor.state_dict().items()
        }

    def state_dict(self):
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "target_critic": self.target_critic.state_dict(),
            "log_alpha": self.log_alpha.detach(),
            "actor_optimizer": self.actor_optimizer.state_dict(),
            "critic_optimizer": self.critic_optimizer.state_dict(),
            "alpha_optimizer": self.alpha_optimizer.state_dict(),
            "generator": self.generator.get_state(),
            "updates": self.updates,
        }

    def load_state_dict(self, saved):
        for name in ("actor", "critic", "target_critic"):
            if not all(torch.isfinite(value).all() for value in saved[name].values()):
                raise ValueError("Nonfinite SAC checkpoint")
            getattr(self, name).load_state_dict(saved[name], strict=True)
        if not torch.isfinite(saved["log_alpha"]).all():
            raise ValueError("Nonfinite SAC temperature")
        with torch.no_grad():
            self.log_alpha.copy_(saved["log_alpha"])
        for name in ("actor_optimizer", "critic_optimizer", "alpha_optimizer"):
            getattr(self, name).load_state_dict(saved[name])
        self.generator.set_state(saved["generator"].cpu())
        self.updates = int(saved["updates"])
