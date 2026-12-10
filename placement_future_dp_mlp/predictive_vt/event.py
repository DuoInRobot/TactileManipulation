"""v1 监督学习前缀修正，仅用于旧权重/对照；单步 RL 分支见 rl.networks.EventActor。"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import PolicyConfig
from .encoders import TactileEncoder, mlp


class EventModule(nn.Module):
    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.config = config
        self.encoder = TactileEncoder(config)
        self.gate = mlp(config.event_features + 1, config.event_features, config.action_dim)
        self.residual = mlp(
            config.tactile_history_steps * (config.event_features + 1),
            config.d_model,
            config.event_prefix * config.action_dim,
        )
        # 初始为零修正；最后一层更新后，梯度继续进入 Gate 和 Encoder。
        nn.init.zeros_(self.residual[-1].weight)
        nn.init.zeros_(self.residual[-1].bias)

    def forward(
        self, history: Tensor, times: Tensor, snapshot: Tensor, valid: Tensor, action_scale: Tensor
    ) -> dict[str, Tensor]:
        c = self.config
        safe = torch.where(valid[:, None, None, None, None, None], history, 0)
        features = self.encoder(safe)
        difference = features[:, -1] - features[:, 0]
        magnitude = torch.linalg.vector_norm(difference, dim=-1, keepdim=True)
        gate = torch.sigmoid(self.gate(torch.cat((difference, magnitude), dim=-1)))
        age = torch.where(valid[:, None], times - snapshot[:, None], 0).to(features.dtype)
        context = torch.cat((features, age.unsqueeze(-1)), dim=-1).flatten(1)
        raw = self.residual(context).reshape(-1, c.event_prefix, c.action_dim)
        # 先在物理空间限制范数，再转回标准化残差，center 不参与差量转换。
        translation, rotation = raw[..., :3].tanh(), raw[..., 3:].tanh()
        translation = translation / torch.linalg.vector_norm(
            translation, dim=-1, keepdim=True
        ).clamp_min(1)
        rotation = rotation / torch.linalg.vector_norm(rotation, dim=-1, keepdim=True).clamp_min(1)
        residual = (
            torch.cat(
                (
                    translation * c.max_translation_correction_m,
                    rotation * c.max_rotation_correction_rad,
                ),
                dim=-1,
            )
            / action_scale
        )
        gate = torch.where(valid[:, None], gate, 0)
        prefix = gate[:, None] * residual
        delta = F.pad(prefix, (0, 0, 0, c.horizon - c.event_prefix))
        return {"delta_normalized": delta, "gate": gate, "residual_normalized": residual}
