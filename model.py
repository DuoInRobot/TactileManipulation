"""ACT-style CVAE with a tactile correction in normalized action space."""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torchvision.models import resnet18
from torchvision.ops.misc import FrozenBatchNorm2d


@dataclass(frozen=True)
class ACTConfig:
    state_dim: int = 7
    action_dim: int = 7
    cameras: int = 2
    shear_channels: int = 2
    history: int = 4
    horizon: int = 20
    prefix: int = 5
    width: int = 512
    heads: int = 8
    encoder_layers: int = 4
    decoder_layers: int = 7
    feedforward: int = 3200
    latent_dim: int = 32
    dropout: float = 0.1
    kl_weight: float = 10.
    control_hz: float = 20.
    event: bool = True

    def __post_init__(self):
        dims = (self.state_dim, self.action_dim, self.cameras, self.shear_channels,
                self.history, self.horizon, self.prefix, self.width, self.heads,
                self.encoder_layers, self.decoder_layers, self.feedforward, self.latent_dim)
        if any(type(d) is not int or d < 1 for d in dims):
            raise ValueError("All dimensions must be positive integers")
        if self.prefix > self.horizon or self.width % self.heads or self.width % 4:
            raise ValueError("Require prefix <= horizon and width divisible by heads and 4")
        if not 0 <= self.dropout < 1 or not 0 < self.control_hz < math.inf or not 0 <= self.kl_weight < math.inf:
            raise ValueError("Invalid dropout, control rate or KL weight")


class DualFingerShearEvent(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.config = c
        self.encoder = nn.Sequential(
            nn.Conv2d(c.shear_channels, 32, 3, padding=1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, stride=2, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool2d((2, 2)), nn.Flatten(), nn.Linear(256, 64))
        self.gate = nn.Sequential(nn.Linear(129, 64), nn.ReLU(), nn.Linear(64, 64),
                                  nn.ReLU(), nn.Linear(64, c.action_dim), nn.Sigmoid())
        self.residual = nn.Sequential(nn.Linear(c.history * 128, 128), nn.ReLU(),
                                      nn.Linear(128, 128), nn.ReLU(),
                                      nn.Linear(128, c.prefix * c.action_dim))
        nn.init.normal_(self.residual[-1].weight, std=1e-3)
        nn.init.zeros_(self.residual[-1].bias)

    def encode(self, shear):
        c = self.config
        if shear.ndim != 6 or shear.shape[1:4] != (c.history, 2, c.shear_channels):
            raise ValueError("Expected shear [B,T,2,Cs,Hs,Ws] in left/right order")
        return self.encoder(shear.flatten(0, 2)).reshape(len(shear), c.history, 128)

    def forward(self, shear):
        z = self.encode(shear)
        delta = z[:, -1] - z[:, 0]
        gate = self.gate(torch.cat((delta, delta.norm(dim=-1, keepdim=True)), -1))
        residual = self.residual(z.flatten(1)).reshape(len(z), self.config.prefix, self.config.action_dim)
        return gate, gate[:, None] * residual


def _positions(count, width, ref):
    freq = torch.exp(torch.arange(0, width, 2, device=ref.device) * (-math.log(10000.) / width))
    phase = torch.arange(count, device=ref.device)[:, None] * freq
    return torch.stack((phase.sin(), phase.cos()), -1).flatten(1).to(ref.dtype)


class ACTEventPolicy(nn.Module):
    """RGB/state produce the base chunk. Only the posterior sees expert actions."""
    def __init__(self, config=None):
        super().__init__()
        c = self.config = config or ACTConfig()
        d = c.width
        backbone = resnet18(weights=None, norm_layer=FrozenBatchNorm2d)
        self.vision = nn.Sequential(*list(backbone.children())[:-2], nn.Conv2d(512, d, 1))
        self.camera_id = nn.Embedding(c.cameras, d)
        self.state = nn.Linear(c.state_dim, d)
        self.posterior_state = nn.Linear(c.state_dim, d)
        self.expert_action = nn.Linear(c.action_dim, d)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        args = dict(d_model=d, nhead=c.heads, dim_feedforward=c.feedforward,
                    dropout=c.dropout, batch_first=True)
        self.posterior = nn.TransformerEncoder(nn.TransformerEncoderLayer(**args),
                                               c.encoder_layers, enable_nested_tensor=False)
        self.to_distribution = nn.Linear(d, 2 * c.latent_dim)
        self.latent = nn.Linear(c.latent_dim, d)
        self.observation_encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**args),
                                                         c.encoder_layers, enable_nested_tensor=False)
        self.query = nn.Embedding(c.horizon, d)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**args), c.decoder_layers,
                                             norm=nn.LayerNorm(d))
        self.action = nn.Linear(d, c.action_dim)
        self.event = DualFingerShearEvent(c) if c.event else None
        # Transformer stacks clone layers. Initialize their matrices independently.
        for stack in (self.posterior, self.observation_encoder, self.decoder):
            for parameter in stack.parameters():
                if parameter.ndim > 1:
                    nn.init.xavier_uniform_(parameter)

    def _encode_expert(self, state, expert, valid):
        c = self.config
        if (expert.shape != (len(state), c.horizon, c.action_dim) or valid is None
                or valid.shape != expert.shape[:2] or valid.dtype != torch.bool or not valid.any(1).all()):
            raise ValueError("Expected expert [B,H,Da] and bool valid [B,H] with a valid target per row")
        tokens = torch.cat((self.cls.expand(len(state), -1, -1), self.posterior_state(state)[:, None],
                            self.expert_action(expert.masked_fill(~valid[..., None], 0))), 1)
        padding = torch.cat((valid.new_zeros(len(state), 2), ~valid), 1)
        encoded = self.posterior(tokens + _positions(tokens.size(1), c.width, tokens),
                                 src_key_padding_mask=padding)
        return self.to_distribution(encoded[:, 0]).chunk(2, dim=-1)

    def forward(self, rgb, state, shear=None, *, expert=None, valid=None, use_event=True, shear_valid=None):
        c = self.config
        if rgb.ndim != 5 or rgb.shape[1:3] != (c.cameras, 3) or state.shape != (len(rgb), c.state_dim):
            raise ValueError("Expected normalized rgb [B,V,3,H,W] and state [B,Dq]")
        if expert is None:
            if valid is not None:
                raise ValueError("valid requires expert")
            z = state.new_zeros(len(state), c.latent_dim)
            kl = state.new_zeros(())
        else:
            mu, logvar = self._encode_expert(state, expert, valid)
            z = mu + torch.randn_like(mu) * (0.5 * logvar).exp()
            kl = (mu.square() + logvar.exp() - logvar - 1).sum(-1).mean() * 0.5

        feature = self.vision(rgb.flatten(0, 1))
        h, w = feature.shape[-2:]
        rows = _positions(h, c.width // 2, feature)[:, None].expand(-1, w, -1)
        cols = _positions(w, c.width // 2, feature)[None].expand(h, -1, -1)
        position = torch.cat((rows, cols), -1).reshape(1, 1, h*w, c.width)
        tokens = feature.flatten(2).transpose(1, 2).reshape(len(rgb), c.cameras, h*w, c.width)
        tokens = tokens + position + self.camera_id.weight[None, :, None]
        memory = self.observation_encoder(torch.cat((self.latent(z)[:, None], self.state(state)[:, None],
                                                      tokens.flatten(1, 2)), 1))
        base = self.action(self.decoder(self.query.weight.expand(len(rgb), -1, -1), memory))
        correction = base.new_zeros(len(rgb), c.prefix, c.action_dim)
        gate = base.new_zeros(len(rgb), c.action_dim)
        active = torch.zeros(len(rgb), dtype=torch.bool, device=base.device)
        if use_event and self.event is not None and shear is not None:
            if len(shear) != len(rgb):
                raise ValueError("Shear and RGB batches must match")
            active = torch.ones_like(active) if shear_valid is None else shear_valid
            if active.shape != (len(rgb),) or active.dtype != torch.bool or active.device != base.device:
                raise ValueError("shear_valid must be bool [B] on the input device")
            if active.all():
                gate, correction = self.event(shear)
            elif active.any():
                gate[active], correction[active] = self.event(shear[active])
        corrected = torch.cat((base[:, :c.prefix] + correction, base[:, c.prefix:]), 1)
        return dict(base=base, corrected=corrected, gate=gate, correction=correction, kl=kl,
                    event_active=active)

    def loss(self, rgb, state, shear, expert, valid):
        out = self(rgb, state, shear, expert=expert, valid=valid)
        mae = (out["corrected"] - expert)[valid].abs().mean()
        return dict(**out, mae=mae, loss=mae + self.config.kl_weight * out["kl"])
