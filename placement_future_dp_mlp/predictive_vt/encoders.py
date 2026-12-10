"""视觉时空 token、当前本体及双指有符号剪切场编码。"""

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .config import PolicyConfig


def mlp(input_dim: int, hidden_dim: int, output_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, output_dim)
    )


class TimeEmbedding(nn.Module):
    def __init__(self, dimension: int):
        super().__init__()
        frequency = torch.exp(
            -math.log(10000) * torch.arange(dimension // 2) / max(dimension // 2 - 1, 1)
        )
        self.register_buffer("frequency", frequency)
        self.project = mlp(2 * len(frequency), dimension, dimension)

    def forward(self, times: Tensor) -> Tensor:
        phase = times.to(self.frequency.dtype).unsqueeze(-1) * self.frequency
        return self.project(torch.cat((phase.sin(), phase.cos()), dim=-1))


def spatial_cnn(input_channels: int) -> nn.Sequential:
    layers = []
    # 沿用旧触觉 CNN 的四级结构；GroupNorm 不混合样本或时间。
    for source, target in zip((input_channels, 16, 32, 64), (16, 32, 64, 64)):
        layers.extend(
            (nn.Conv2d(source, target, 3, stride=2, padding=1), nn.GroupNorm(4, target), nn.SiLU())
        )
    return nn.Sequential(*layers)


class VisionEncoder(nn.Module):
    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.grid = config.vision_grid
        self.cnn = spatial_cnn(3)
        self.project = nn.Linear(64, config.d_model)
        self.spatial = nn.Parameter(torch.randn(1, 1, 1, self.grid**2, config.d_model) * 0.02)
        self.camera = nn.Embedding(len(config.camera_names), config.d_model)
        self.time = TimeEmbedding(config.d_model)

    def forward(self, rgb: Tensor, times: Tensor, snapshot: Tensor) -> Tensor:
        # 单相机 [B,N,3,H,W]；多相机 [B,N,C,3,H,W]，同帧时间网格。
        if rgb.ndim == 5:
            rgb = rgb.unsqueeze(2)
        batch, frames, cameras, channels, height, width = rgb.shape
        features = self.cnn(rgb.reshape(-1, channels, height, width))
        features = F.adaptive_avg_pool2d(features, self.grid).flatten(2).transpose(1, 2)
        tokens = self.project(features).reshape(batch, frames, cameras, self.grid**2, -1)
        tokens = tokens + self.spatial
        tokens = tokens + self.camera.weight[None, None, :, None, :]
        tokens = tokens + self.time(times - snapshot[:, None])[:, :, None, None, :]
        return tokens.flatten(1, 3)


class ProprioceptionEncoder(nn.Module):
    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.network = mlp(config.state_dim, config.d_model, config.d_model)

    def forward(self, state: Tensor) -> Tensor:
        return self.network(state[:, -1:])


class TactileEncoder(nn.Module):
    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.downsample = config.tactile_downsample
        self.grid = config.tactile_grid
        self.cnn = spatial_cnn(2)
        self.finger_project = nn.Sequential(
            nn.Flatten(), nn.Linear(64 * self.grid**2, config.event_features), nn.SiLU()
        )
        self.pair_project = nn.Linear(2 * config.event_features, config.event_features)

    def forward(self, maps: Tensor) -> Tensor:
        batch, steps, fingers, channels, height, width = maps.shape
        x = maps.reshape(batch * steps * fingers, channels, height, width)
        if self.downsample > 1:
            x = F.avg_pool2d(x, self.downsample, ceil_mode=True)
        x = F.adaptive_avg_pool2d(self.cnn(x), self.grid)
        # 左、右特征按固定顺序拼接；不能平均掉手指身份。
        x = self.finger_project(x).reshape(batch, steps, -1)
        return self.pair_project(x)


class TactileTargetEncoder(nn.Module):
    """固定空间网格目标，保留左右指、剪切符号和幅值，无可训练参数。"""

    def __init__(self, config: PolicyConfig):
        super().__init__()
        self.grid = config.tactile_grid

    def forward(self, maps: Tensor) -> Tensor:
        batch, steps, _, _, height, width = maps.shape
        pooled = F.adaptive_avg_pool2d(maps.reshape(-1, 2, height, width), self.grid)
        return pooled.reshape(batch, steps, -1)
