"""逐层条件交叉注意力的 epsilon 扩散模型与确定性 DDIM 采样。"""

import torch
from torch import Tensor, nn

from .config import PolicyConfig
from .encoders import TimeEmbedding, mlp


class DenoisingBlock(nn.Module):
    def __init__(self, config: PolicyConfig):
        super().__init__()
        dimension = config.d_model
        self.norms = nn.ModuleList(nn.LayerNorm(dimension) for _ in range(3))
        self.self_attention = nn.MultiheadAttention(
            dimension, config.heads, dropout=config.dropout, batch_first=True
        )
        self.cross_attention = nn.MultiheadAttention(
            dimension, config.heads, dropout=config.dropout, batch_first=True
        )
        self.step_project = nn.Linear(dimension, dimension)
        self.ff = mlp(dimension, dimension * config.ff_multiplier, dimension)
        self.dropout = nn.Dropout(config.dropout)

    def forward(self, action: Tensor, step: Tensor, condition: Tensor) -> Tensor:
        action = action + self.step_project(step)[:, None]
        query = self.norms[0](action)
        action = action + self.dropout(
            self.self_attention(query, query, query, need_weights=False)[0]
        )
        query = self.norms[1](action)
        action = action + self.dropout(
            self.cross_attention(query, condition, condition, need_weights=False)[0]
        )
        return action + self.dropout(self.ff(self.norms[2](action)))


class DiffusionTransformer(nn.Module):
    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.config = config
        self.action_project = nn.Linear(config.action_dim, config.d_model)
        self.position = nn.Parameter(torch.randn(1, config.horizon, config.d_model) * 0.02)
        self.step = TimeEmbedding(config.d_model)
        self.blocks = nn.ModuleList(DenoisingBlock(config) for _ in range(config.layers))
        self.output = nn.Sequential(
            nn.LayerNorm(config.d_model), nn.Linear(config.d_model, config.action_dim)
        )
        beta = torch.linspace(config.beta_start, config.beta_end, config.train_diffusion_steps)
        self.register_buffer("alpha_bar", torch.cumprod(1 - beta, dim=0))

    def forward(self, noisy_action: Tensor, timestep: Tensor, condition: Tensor) -> Tensor:
        action = self.action_project(noisy_action) + self.position
        step = self.step(timestep)
        for block in self.blocks:
            action = block(action, step, condition)
        return self.output(action)

    def add_noise(self, action: Tensor, noise: Tensor, timestep: Tensor) -> Tensor:
        alpha = self.alpha_bar[timestep, None, None]
        return alpha.sqrt() * action + (1 - alpha).sqrt() * noise

    @torch.no_grad()
    def sample(
        self,
        condition: Tensor,
        *,
        generator: torch.Generator | None = None,
        initial_noise: Tensor | None = None,
    ) -> Tensor:
        c = self.config
        shape = (condition.shape[0], c.horizon, c.action_dim)
        if initial_noise is None:
            action = torch.randn(
                shape, device=condition.device, dtype=condition.dtype, generator=generator
            )
        else:
            if (
                initial_noise.shape != shape
                or initial_noise.device != condition.device
                or initial_noise.dtype != condition.dtype
                or not torch.isfinite(initial_noise).all()
            ):
                raise ValueError("initial_noise must be finite and match action shape/device/dtype")
            action = initial_noise.clone()
        steps = (
            torch.linspace(
                c.train_diffusion_steps - 1, 0, c.inference_steps, device=condition.device
            )
            .round()
            .long()
        )
        for index, current in enumerate(steps):
            epsilon = self(action, current.expand(shape[0]), condition)
            alpha = self.alpha_bar[current]
            clean = (action - (1 - alpha).sqrt() * epsilon) / alpha.sqrt()
            # 最后一轮 alpha_previous=1；DDIM eta=0，不额外注入噪声。
            previous = (
                self.alpha_bar[steps[index + 1]] if index + 1 < len(steps) else alpha.new_ones(())
            )
            action = previous.sqrt() * clean + (1 - previous).sqrt() * epsilon
        if not torch.isfinite(action).all():
            raise FloatingPointError("Nonfinite diffusion output")
        return action
