"""Native signed-shear history and spatial RGB token encoders."""
import math
from pathlib import Path
from typing import Optional, Union

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from torchvision.models import resnet18

from .config import FutureDPConfig


class ShearHistoryEncoder(nn.Module):
    """Encode each finger with shared spatial weights, then a one-way GRU.

    The input is standardized signed shear in its recorded shape. Spatial
    averaging, when configured, runs separately per finger, frame and channel.
    Group normalization is independent for every finger/frame, including when
    the encoder is in training mode, so future frames cannot affect a prefix.
    """

    def __init__(self, config: FutureDPConfig):
        super().__init__()
        self.config = config
        self.downsample = getattr(config, 'tactile_downsample', 1)
        layers = []
        channels = (2, 16, 32, 64, 64)
        for input_channels, output_channels in zip(channels[:-1], channels[1:]):
            layers.extend((nn.Conv2d(input_channels, output_channels, 3,
                                     stride=2, padding=1),
                           nn.GroupNorm(4, output_channels), nn.SiLU()))
        grid = getattr(config, 'tactile_grid', 4)
        layers.extend((nn.AdaptiveAvgPool2d((grid, grid)), nn.Flatten(),
                       nn.Linear(channels[-1] * grid**2, config.tactile_features), nn.SiLU()))
        self.cnn = nn.Sequential(*layers)
        self.gru = nn.GRU(2 * config.tactile_features, config.tactile_hidden,
                          num_layers=1, batch_first=True, bidirectional=False)
        self.projection = nn.Linear(config.tactile_hidden, config.d_model)

    def encode_frames(self, shear: Tensor) -> Tensor:
        """Encode native frames independently, suitable for a per-frame cache."""
        if (not isinstance(shear, Tensor) or shear.ndim != 6
                or tuple(shear.shape[2:4]) != (2, 2)
                or shear.shape[0] <= 0 or min(shear.shape[-2:]) <= 0
                or not shear.is_floating_point() or not bool(torch.isfinite(shear).all())):
            raise ValueError("shear must be finite floating [B,T,2,2,H,W]")
        batch, steps, _, _, height, width = shear.shape
        if not steps:
            return shear.new_empty((batch, 0, 2*self.config.tactile_features))
        frames = shear.reshape(batch*steps*2, 2, height, width)
        if self.downsample > 1:
            # 对有符号的 shear_x、shear_y 分别做空间平均。
            frames = F.avg_pool2d(frames, kernel_size=self.downsample, ceil_mode=True)
        return self.cnn(frames).reshape(batch, steps, 2*self.config.tactile_features)

    def encode_history(self, frame_features: Tensor):
        """Run the caller's exact window from zero; never carry hidden history."""
        if (not isinstance(frame_features, Tensor) or frame_features.ndim != 3
                or frame_features.shape[0] <= 0
                or frame_features.shape[-1] != 2*self.config.tactile_features
                or not frame_features.is_floating_point()
                or not bool(torch.isfinite(frame_features).all())):
            raise ValueError("frame_features must be finite floating [B,T,2*tactile_features]")
        if not frame_features.shape[1]:
            return (frame_features.new_empty((frame_features.shape[0],0,self.config.d_model)),
                    frame_features.new_zeros((1,frame_features.shape[0],self.config.tactile_hidden)))
        history, hidden = self.gru(frame_features)
        return self.projection(history), hidden

    def forward(self, shear: Tensor):
        return self.encode_history(self.encode_frames(shear))


def _sinusoidal_positions(length: int, dimension: int) -> Tensor:
    """Deterministic positions supporting any positive model dimension."""
    coordinate = torch.arange(length, dtype=torch.float32).unsqueeze(1)
    channel = torch.arange(dimension, dtype=torch.float32)
    frequency = torch.exp(-math.log(10000.0) * 2 * torch.floor(channel / 2)
                          / max(dimension, 1))
    angle = coordinate * frequency
    return torch.where((channel.long() % 2).bool(), angle.cos(), angle.sin())


class VisionTokenEncoder(nn.Module):
    """ResNet18 spatial tokens from already ImageNet-normalized RGB frames.

    ``weights`` may name an explicit local torchvision ResNet18 state dict.
    The default uses ``weights=None`` and never fetches pretrained weights.
    BatchNorm running statistics stay frozen while backbone/projection weights
    remain differentiable. Each frame contributes ``vision_grid ** 2`` tokens.
    Every spatial token also receives a deterministic frame-time embedding.
    Existing one-argument calls retain their shape/API, including a single
    frame, but their values now include this temporal embedding.
    """

    def __init__(self, config: FutureDPConfig,
                 weights: Optional[Union[str, Path]] = None):
        super().__init__()
        self.config = config
        weights_path = None
        if weights is not None:
            if not isinstance(weights, (str, Path)):
                raise ValueError("weights must be an explicit local file path")
            weights_path = Path(weights)
            if not weights_path.is_file():
                raise FileNotFoundError(f"Local weights file does not exist: {weights_path}")
        resnet = resnet18(weights=None)
        if weights_path is not None:
            state_dict = torch.load(weights_path, map_location="cpu", weights_only=True)
            resnet.load_state_dict(state_dict, strict=True)
        self.backbone = nn.Sequential(*list(resnet.children())[:-2])
        if getattr(config, 'vision_feature_stride', 32) == 16:
            # 128×128 输入保留 8×8 原生空间位置，沿用末级卷积权重。
            layer = self.backbone[-1][0]
            layer.conv1.stride = (1, 1)
            layer.downsample[0].stride = (1, 1)
        self.pool = nn.AdaptiveAvgPool2d((config.vision_grid, config.vision_grid))
        self.projection = nn.Linear(512, config.d_model)
        row_channels = config.d_model // 2
        rows = _sinusoidal_positions(config.vision_grid, row_channels)
        columns = _sinusoidal_positions(config.vision_grid, config.d_model - row_channels)
        positions = torch.cat((rows[:, None].expand(-1, config.vision_grid, -1),
                               columns[None].expand(config.vision_grid, -1, -1)), dim=-1)
        self.register_buffer("spatial_positions", positions.reshape(
            1, config.vision_grid ** 2, config.d_model), persistent=False)
        self.train(self.training)

    def train(self, mode: bool = True):
        """Keep pretrained-style normalization statistics fixed in every mode."""
        super().train(mode)
        for layer in self.backbone.modules():
            if isinstance(layer, nn.BatchNorm2d):
                layer.eval()
        return self

    def encode_frames(self, rgb: Tensor) -> Tensor:
        """Return cacheable [B,N,G,d] spatial content, without time embeddings."""
        if (not isinstance(rgb, Tensor) or rgb.ndim != 5 or rgb.shape[2] != 3
                or min(rgb.shape[0],rgb.shape[1],*rgb.shape[-2:]) <= 0
                or not rgb.is_floating_point() or not bool(torch.isfinite(rgb).all())):
            raise ValueError("rgb must be finite floating [B,N,3,H,W]")
        batch, frames, _, height, width = rgb.shape
        features = self.backbone(rgb.reshape(batch*frames,3,height,width))
        spatial = self.pool(features).flatten(2).transpose(1,2)
        tokens = self.projection(spatial) + self.spatial_positions
        return tokens.reshape(batch,frames,self.config.vision_grid**2,self.config.d_model)

    def position_tokens(self, content: Tensor, vision_times: Optional[Tensor] = None,
                        reference_time: Optional[Tensor] = None) -> Tensor:
        """Reposition cached spatial content for this decision snapshot."""
        if (not isinstance(content, Tensor) or content.ndim != 4
                or min(content.shape[:2]) <= 0
                or tuple(content.shape[2:]) != (self.config.vision_grid**2,self.config.d_model)
                or not content.is_floating_point() or not bool(torch.isfinite(content).all())):
            raise ValueError("content must be finite floating [B,N,G,d_model]")
        batch, frames = content.shape[:2]
        if vision_times is None:
            if reference_time is not None:
                raise ValueError("reference_time requires vision_times")
            relative = torch.arange(1-frames,1,device=content.device,
                                    dtype=torch.float32).expand(batch,-1)
        else:
            if (not isinstance(vision_times, Tensor)
                    or tuple(vision_times.shape) != (batch,frames)
                    or vision_times.dtype not in (torch.float32,torch.float64)
                    or vision_times.device != content.device
                    or not bool(torch.isfinite(vision_times).all())):
                raise ValueError("vision_times must be finite float32/float64 [B,N] on content device")
            if not bool((vision_times[:,1:] > vision_times[:,:-1]).all()):
                raise ValueError("vision_times must be strictly increasing")
            if reference_time is None:
                reference_time = vision_times[:,-1]
            if (not isinstance(reference_time, Tensor) or tuple(reference_time.shape) != (batch,)
                    or reference_time.dtype not in (torch.float32,torch.float64)
                    or reference_time.device != content.device
                    or not bool(torch.isfinite(reference_time).all())):
                raise ValueError("reference_time must be finite float32/float64 [B] on content device")
            if bool((vision_times[:,-1] > reference_time).any()):
                raise ValueError("vision_times contain future frames after reference_time")
            relative = (vision_times-reference_time[:,None])*self.config.vision_hz
            if not bool(torch.isfinite(relative).all()):
                raise ValueError("vision_times relative to reference_time must be finite")
        channel = torch.arange(self.config.d_model,device=content.device)
        frequency = torch.exp(-math.log(10000.)*2*torch.floor(channel.to(relative.dtype)/2)
                              /self.config.d_model)
        angle = relative[:,:,None]*frequency
        temporal = torch.where((channel%2).bool(),angle.cos(),angle.sin())
        return (content+temporal[:,:,None].to(content.dtype)).flatten(1,2)

    def forward(self, rgb: Tensor, vision_times: Optional[Tensor] = None,
                reference_time: Optional[Tensor] = None) -> Tensor:
        return self.position_tokens(self.encode_frames(rgb),vision_times,reference_time)
