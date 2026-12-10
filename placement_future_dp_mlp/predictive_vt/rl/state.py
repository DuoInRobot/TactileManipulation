"""回放保存固定池化的原始 shear，不保存会随训练变化的 CNN 特征。"""

from dataclasses import dataclass, fields

import torch
from torch import Tensor


@dataclass
class ResidualState:
    tactile: Tensor  # [B,Nt,2,2,H,W]，训练统计归一化，固定空间池化
    ages: Tensor  # [B,Nt]，相对当前快照的秒数
    proprio: Tensor  # [B,Ds]
    base_action: Tensor  # [B,6]，归一化后的当前基础动作
    context: Tensor  # [B,D]，冻结 DP 条件 token 的池化
    valid: Tensor  # [B]，触觉是否完整有效
    plan: Tensor  # [B,H,6]，相对当前实测锚点的剩余基础计划，已归一化
    plan_mask: Tensor  # [B,H]，尾部补零位置无效
    plan_meta: Tensor  # [B,3]：计划年龄秒、原计划步号/H、距下次请求秒

    def as_dict(self) -> dict[str, Tensor]:
        return {field.name: getattr(self, field.name) for field in fields(self)}

    def to(self, device: str | torch.device) -> "ResidualState":
        return ResidualState(**{k: v.to(device) for k, v in self.as_dict().items()})

    def clone_cpu(self) -> "ResidualState":
        return ResidualState(**{k: v.detach().cpu().clone() for k, v in self.as_dict().items()})

    def validate(self) -> None:
        batch = self.base_action.shape[0]
        if (
            self.base_action.shape != (batch, 6)
            or batch < 1
            or self.tactile.ndim != 6
            or self.tactile.shape[0] != batch
            or self.tactile.shape[2:4] != (2, 2)
            or self.tactile.shape[1] < 1
            or min(self.tactile.shape[-2:]) < 4
            or self.ages.shape != self.tactile.shape[:2]
            or self.valid.shape != (batch,)
            or self.valid.dtype != torch.bool
        ):
            raise ValueError("Invalid residual state shape or validity mask")
        for name in ("proprio", "context"):
            value = getattr(self, name)
            if value.ndim != 2 or value.shape[0] != batch:
                raise ValueError(f"{name} must be [B,D]")
        if (
            self.plan.ndim != 3
            or self.plan.shape[0] != batch
            or self.plan.shape[2] != 6
            or self.plan.shape[1] < 1
            or self.plan_mask.shape != self.plan.shape[:2]
            or self.plan_mask.dtype != torch.bool
            or self.plan_meta.shape != (batch, 3)
            or not self.plan_mask[:, 0].all()
        ):
            raise ValueError("Invalid cached plan state")
        for name, value in self.as_dict().items():
            if value.device != self.base_action.device:
                raise ValueError("Residual state tensors must share one device")
            if name not in ("valid", "plan_mask") and (
                value.dtype != torch.float32 or not torch.isfinite(value).all()
            ):
                raise ValueError(f"{name} must be finite float32")

    @classmethod
    def concatenate(cls, states: list["ResidualState"]) -> "ResidualState":
        return cls(
            **{
                field.name: torch.cat([getattr(s, field.name) for s in states])
                for field in fields(cls)
            }
        )
