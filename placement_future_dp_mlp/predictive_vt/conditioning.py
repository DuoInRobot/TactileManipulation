"""未来触觉预测器只接受视觉与当前本体；无真实未来输入路径。"""

import torch
from torch import Tensor, nn

from .config import PolicyConfig
from .encoders import TimeEmbedding, mlp


class FutureTactilePredictor(nn.Module):
    def __init__(self, config: PolicyConfig):
        super().__init__()
        dimension = config.d_model
        self.query = nn.Parameter(torch.randn(1, 1, dimension) * 0.02)
        self.pool = nn.MultiheadAttention(dimension, config.heads, batch_first=True)
        self.context = mlp(2 * dimension, dimension, dimension)
        self.time = TimeEmbedding(dimension)
        self.predictor = nn.Sequential(
            nn.LayerNorm(dimension), mlp(dimension, 2 * dimension, config.tactile_dim)
        )
        self.register_buffer("offsets", torch.tensor(config.tactile_prediction_offsets_s))

    def forward(self, visual_tokens: Tensor, proprio_token: Tensor) -> Tensor:
        query = self.query.expand(visual_tokens.shape[0], -1, -1)
        pooled = self.pool(query, visual_tokens, visual_tokens, need_weights=False)[0]
        context = self.context(torch.cat((pooled, proprio_token), dim=-1))
        return self.predictor(context + self.time(self.offsets)[None])


class ConditionFusion(nn.Module):
    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.tactile_project = nn.Linear(config.tactile_dim, config.d_model)
        self.modality = nn.Parameter(torch.randn(3, config.d_model) * 0.02)
        self.time = TimeEmbedding(config.d_model)
        self.register_buffer("offsets", torch.tensor(config.tactile_prediction_offsets_s))

    def forward(self, visual: Tensor, proprio: Tensor, predicted: Tensor | None) -> Tensor:
        tokens = [visual + self.modality[0]]
        if predicted is not None:
            tokens.append(
                self.tactile_project(predicted) + self.modality[1] + self.time(self.offsets)[None]
            )
        tokens.append(proprio + self.modality[2])
        return torch.cat(tokens, dim=1)
