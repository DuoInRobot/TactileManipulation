"""模型输入与监督目标分离；统一分阶段训练和推理入口。"""

from dataclasses import dataclass, fields, replace

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .conditioning import ConditionFusion, FutureTactilePredictor
from .config import PolicyConfig
from .diffusion import DiffusionTransformer
from .encoders import ProprioceptionEncoder, TactileTargetEncoder, VisionEncoder
from .event import EventModule


@dataclass
class Observation:
    """归一化后的观测；时间戳为同一时钟的相对秒。"""

    rgb: Tensor
    state: Tensor
    vision_times: Tensor
    state_times: Tensor
    snapshot_time: Tensor
    tactile_history: Tensor | None = None
    tactile_times: Tensor | None = None
    tactile_mask: Tensor | None = None

    def to(self, device: torch.device | str) -> "Observation":
        return replace(
            self,
            **{
                f.name: getattr(self, f.name).to(device)
                for f in fields(self)
                if getattr(self, f.name) is not None
            },
        )


@dataclass
class TrainingTargets:
    """仅供损失函数使用，绝不传给 condition() 或 predict_action()。"""

    expert_action: Tensor
    action_mask: Tensor
    future_tactile: Tensor | None = None
    future_tactile_mask: Tensor | None = None
    event_strength: Tensor | None = None

    def to(self, device: torch.device | str) -> "TrainingTargets":
        return replace(
            self,
            **{
                f.name: getattr(self, f.name).to(device)
                for f in fields(self)
                if getattr(self, f.name) is not None
            },
        )


def masked_mean(values: Tensor, mask: Tensor) -> Tensor:
    if mask.dtype != torch.bool or values.shape != mask.shape:
        raise ValueError("Loss mask must be boolean and match reduced values")
    if not torch.isfinite(values[mask]).all():
        raise ValueError("Nonfinite value at a valid loss position")
    return torch.where(mask, values, 0).sum() / mask.sum().clamp_min(1)


class PredictiveVTPolicy(nn.Module):
    def __init__(self, config: PolicyConfig, *, action_center: Tensor, action_scale: Tensor):
        super().__init__()
        self.config = config
        center = torch.as_tensor(action_center, dtype=torch.float32).detach().clone()
        scale = torch.as_tensor(action_scale, dtype=torch.float32).detach().clone()
        if (
            center.shape != (config.action_dim,)
            or scale.shape != center.shape
            or not torch.isfinite(center).all()
            or not torch.isfinite(scale).all()
            or (scale <= 0).any()
        ):
            raise ValueError("Action statistics must be finite [6], with positive scale")
        self.register_buffer("action_center", center)
        self.register_buffer("action_scale", scale)
        self.vision_encoder = VisionEncoder(config)
        self.proprio_encoder = ProprioceptionEncoder(config)
        self.tactile_predictor = FutureTactilePredictor(config)
        self.condition_fusion = ConditionFusion(config)
        self.diffusion = DiffusionTransformer(config)
        self.target_encoder = TactileTargetEncoder(config)
        self.event = EventModule(config)
        self.stage = "diffusion"
        self.configure_stage("diffusion")

    def configure_stage(self, stage: str) -> None:
        if stage not in ("predictor", "diffusion", "event"):
            raise ValueError("stage must be predictor, diffusion or event")
        if stage == "predictor" and not self.config.use_predicted_tactile:
            raise ValueError("Predictor pretraining requires predicted tactile condition")
        if stage == "event" and not self.config.use_event:
            raise ValueError("Event stage requires use_event=True")
        self.stage = stage
        for parameter in self.parameters():
            parameter.requires_grad_(False)
            parameter.grad = None
        modules = [self.event] if stage == "event" else [self.vision_encoder, self.proprio_encoder]
        if stage != "event" and self.config.use_predicted_tactile:
            modules.append(self.tactile_predictor)
        if stage == "diffusion":
            modules.extend((self.condition_fusion, self.diffusion))
        for module in modules:
            module.requires_grad_(True)
        self.train(self.training)

    def train(self, mode: bool = True) -> "PredictiveVTPolicy":
        super().train(mode)
        # 冻结模块始终 eval，Stage 2 不受 dropout 或外层 model.train() 影响。
        for module in self.children():
            if not any(parameter.requires_grad for parameter in module.parameters()):
                module.eval()
        return self

    def _validate_observation(self, obs: Observation) -> None:
        c = self.config
        batch = obs.rgb.shape[0]
        rgb = obs.rgb.unsqueeze(2) if obs.rgb.ndim == 5 else obs.rgb
        if (
            rgb.ndim != 6
            or batch < 1
            or rgb.shape[1] < 1
            or rgb.shape[2:4] != (len(c.camera_names), 3)
            or min(rgb.shape[-2:]) < 2
        ):
            raise ValueError("RGB must be [B,Nv,Cameras,3,H,W], or single-camera [B,Nv,3,H,W]")
        if (
            obs.state.ndim != 3
            or obs.state.shape[0] != batch
            or obs.state.shape[1] < 1
            or obs.state.shape[2] != c.state_dim
        ):
            raise ValueError("state must be [B,Ns,state_dim]")
        if obs.snapshot_time.shape != (batch,) or not torch.isfinite(obs.snapshot_time).all():
            raise ValueError("snapshot_time must be finite [B]")
        for name in ("rgb", "state", "vision_times", "state_times", "snapshot_time"):
            tensor = getattr(obs, name)
            if (
                not tensor.is_floating_point()
                or tensor.device != self.action_center.device
                or not torch.isfinite(tensor).all()
            ):
                raise ValueError(f"{name} must be finite floating data on model device")
        for times, length in (
            (obs.vision_times, rgb.shape[1]),
            (obs.state_times, obs.state.shape[1]),
        ):
            if (
                times.shape != (batch, length)
                or (times[:, 1:] <= times[:, :-1]).any()
                or (times > obs.snapshot_time[:, None]).any()
                or (obs.snapshot_time - times[:, -1] > c.observation_max_age_s).any()
            ):
                raise ValueError("Observation timestamps must be ordered, causal and fresh")

    def condition(self, observation: Observation) -> tuple[Tensor, Tensor | None]:
        self._validate_observation(observation)
        visual = self.vision_encoder(
            observation.rgb, observation.vision_times, observation.snapshot_time
        )
        proprio = self.proprio_encoder(observation.state)
        predicted = (
            self.tactile_predictor(visual, proprio) if self.config.use_predicted_tactile else None
        )
        return self.condition_fusion(visual, proprio, predicted), predicted

    def event_correction(self, obs: Observation) -> dict[str, Tensor]:
        c = self.config
        batch = obs.rgb.shape[0]
        zeros = obs.rgb.new_zeros(batch, c.horizon, c.action_dim)
        result = {
            "delta_normalized": zeros,
            "gate": zeros[:, 0],
            "residual_normalized": zeros[:, : c.event_prefix],
            "event_valid": torch.zeros(batch, dtype=torch.bool, device=zeros.device),
        }
        if not c.use_event or obs.tactile_history is None:
            return result
        history, times = obs.tactile_history, obs.tactile_times
        if (
            history.ndim != 6
            or history.shape[:4] != (batch, c.tactile_history_steps, 2, 2)
            or min(history.shape[-2:]) < 2
            or not history.is_floating_point()
            or history.device != zeros.device
        ):
            raise ValueError("tactile_history must be floating [B,Nt,2,2,H,W] on model device")
        if times is None:
            return result
        if (
            times.shape != history.shape[:2]
            or times.device != zeros.device
            or not times.is_floating_point()
        ):
            raise ValueError("tactile_times must match [B,Nt] on model device")
        mask = obs.tactile_mask
        if mask is None:
            mask = torch.ones_like(times, dtype=torch.bool)
        if mask.shape != times.shape or mask.dtype != torch.bool or mask.device != zeros.device:
            raise ValueError("tactile_mask must be boolean [B,Nt] on model device")
        valid = mask.all(dim=1) & torch.isfinite(times).all(dim=1)
        valid &= torch.isfinite(history).flatten(1).all(dim=1)
        valid &= (times[:, 1:] > times[:, :-1]).all(dim=1)
        valid &= (times <= obs.snapshot_time[:, None]).all(dim=1)
        valid &= (obs.snapshot_time - times[:, -1]) <= c.observation_max_age_s
        result = self.event(history, times, obs.snapshot_time, valid, self.action_scale)
        result["event_valid"] = valid
        return result

    def _tactile_loss(
        self, predicted: Tensor | None, targets: TrainingTargets
    ) -> dict[str, Tensor]:
        zero = self.action_center.new_zeros(())
        if predicted is None:
            return {"tactile_loss": zero}
        future, mask = targets.future_tactile, targets.future_tactile_mask
        if future is None or mask is None:
            raise ValueError("Predictive training requires future tactile labels and masks")
        if (
            future.ndim != 6
            or future.shape[:2] != predicted.shape[:2]
            or future.shape[2:4] != (2, 2)
            or min(future.shape[-2:]) < 1
            or mask.shape != future.shape[:2]
            or mask.dtype != torch.bool
        ):
            raise ValueError("Invalid future tactile label/mask shape")
        if not torch.isfinite(future[mask]).all():
            raise ValueError("Nonfinite valid future tactile label")
        # 先清理无效标签再编码，避免 NaN * 0 污染损失和梯度。
        safe = torch.where(mask[..., None, None, None, None], future, 0)
        with torch.no_grad():
            target = self.target_encoder(safe)
        error = F.smooth_l1_loss(predicted, target, reduction="none").mean(dim=-1)
        result = {"tactile_loss": masked_mean(error, mask), "tactile_valid_count": mask.sum()}
        for index, offset in enumerate(self.config.tactile_prediction_offsets_s):
            result[f"tactile_error/{offset:g}s"] = masked_mean(error[:, index], mask[:, index])
            result[f"tactile_count/{offset:g}s"] = mask[:, index].sum()
        return result

    def compute_loss(
        self,
        observation: Observation,
        targets: TrainingTargets,
        *,
        generator: torch.Generator | None = None,
    ) -> dict[str, Tensor]:
        c = self.config
        if self.stage == "event":
            with torch.no_grad():
                condition, _ = self.condition(observation)
                base = self.diffusion.sample(condition, generator=generator)
        else:
            condition, predicted = self.condition(observation)
            tactile = self._tactile_loss(predicted, targets)
            if self.stage == "predictor":
                return {**tactile, "loss": tactile["tactile_loss"]}
        expert, mask = targets.expert_action, targets.action_mask
        if (
            expert.shape != (observation.rgb.shape[0], c.horizon, c.action_dim)
            or mask.shape != expert.shape[:2]
            or mask.dtype != torch.bool
            or not torch.isfinite(expert[mask]).all()
        ):
            raise ValueError("Invalid expert action/mask")
        expert = torch.where(mask[..., None], expert, 0)
        if self.stage == "diffusion":
            timestep = torch.randint(
                c.train_diffusion_steps, (len(expert),), device=expert.device, generator=generator
            )
            noise = torch.randn(
                expert.shape, device=expert.device, dtype=expert.dtype, generator=generator
            )
            prediction = self.diffusion(
                self.diffusion.add_noise(expert, noise, timestep), timestep, condition
            )
            diffusion_loss = masked_mean((prediction - noise).square().mean(dim=-1), mask)
            return {
                **tactile,
                "diffusion_loss": diffusion_loss,
                "loss": diffusion_loss + c.tactile_loss_weight * tactile["tactile_loss"],
            }
        event = self.event_correction(observation)
        delta = event["delta_normalized"]
        final_loss = masked_mean((base + delta - expert).abs().mean(dim=-1), mask)
        prefix_mask = mask[:, : c.event_prefix] & event["event_valid"][:, None]
        magnitude = delta[:, : c.event_prefix].abs().mean(dim=-1)
        residual_loss = masked_mean(magnitude, prefix_mask)
        quiet_loss = residual_loss * 0
        if c.quiet_loss_weight:
            strength = targets.event_strength
            if (
                strength is None
                or strength.shape != (len(expert),)
                or not torch.isfinite(strength).all()
                or (strength < 0).any()
                or (strength > 1).any()
            ):
                raise ValueError("Quiet loss requires calibrated event_strength in [0,1]")
            quiet_loss = masked_mean((1 - strength[:, None]) * magnitude, prefix_mask)
        return {
            "loss": final_loss
            + c.residual_loss_weight * residual_loss
            + c.quiet_loss_weight * quiet_loss,
            "final_loss": final_loss,
            "residual_loss": residual_loss,
            "quiet_loss": quiet_loss,
            "base_action_error": masked_mean((base - expert).abs().mean(dim=-1), mask),
            "event_valid_count": event["event_valid"].sum(),
        }

    @torch.no_grad()
    def predict_action(
        self,
        observation: Observation,
        *,
        generator: torch.Generator | None = None,
        initial_noise: Tensor | None = None,
    ) -> dict[str, Tensor]:
        training = self.training
        self.eval()
        try:
            condition, predicted = self.condition(observation)
            base = self.diffusion.sample(
                condition, generator=generator, initial_noise=initial_noise
            )
            event = self.event_correction(observation)
            delta = event["delta_normalized"]
            final = base + delta
            if not torch.isfinite(final).all():
                raise FloatingPointError("Nonfinite final action")
            result = {
                **event,
                "base_action_normalized": base,
                "final_action_normalized": final,
                "base_action": base * self.action_scale + self.action_center,
                "delta_action": delta * self.action_scale,
                "final_action": final * self.action_scale + self.action_center,
                "action_times": observation.snapshot_time[:, None]
                + torch.arange(1, self.config.horizon + 1, device=base.device)[None]
                / self.config.action_hz,
            }
            if predicted is not None:
                result["predicted_tactile_tokens"] = predicted
            return result
        finally:
            self.train(training)
