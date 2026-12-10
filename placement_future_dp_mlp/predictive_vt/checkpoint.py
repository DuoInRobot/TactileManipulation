"""配置、统计、阶段和目标编码版本统一保存；默认拒绝覆盖已有文件。"""

from dataclasses import asdict
from pathlib import Path

import torch

from .config import PolicyConfig
from .data import validate_statistics
from .policy import PredictiveVTPolicy

FORMAT_VERSION = 1
TARGET_ENCODER_VERSION = "fixed_signed_bifinger_grid_v1"


def save_checkpoint(
    path: str | Path,
    model: PredictiveVTPolicy,
    *,
    statistics: dict,
    metadata: dict,
    step: int,
    optimizer=None,
) -> None:
    validate_statistics(statistics, model.config)
    for key, tensor in (("center", model.action_center), ("scale", model.action_scale)):
        if not torch.equal(
            torch.tensor(statistics["action"][key], dtype=torch.float32), tensor.detach().cpu()
        ):
            raise ValueError("Checkpoint action statistics disagree with model buffers")
    payload = {
        "format_version": FORMAT_VERSION,
        "target_encoder_version": TARGET_ENCODER_VERSION,
        "config": asdict(model.config),
        "statistics": statistics,
        "metadata": metadata,
        "stage": model.stage,
        "step": int(step),
        "model": {
            name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()
        },
    }
    if optimizer is not None:
        payload["optimizer"] = optimizer.state_dict()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 排他创建：不会覆盖旧 checkpoint。
    with path.open("xb") as stream:
        torch.save(payload, stream)


def load_checkpoint(
    path: str | Path, device: str | torch.device = "cpu"
) -> tuple[PredictiveVTPolicy, dict]:
    saved = torch.load(path, map_location="cpu", weights_only=True)
    if (
        saved.get("format_version") != FORMAT_VERSION
        or saved.get("target_encoder_version") != TARGET_ENCODER_VERSION
    ):
        raise ValueError("Incompatible checkpoint or tactile target representation")
    config = PolicyConfig(**saved["config"])
    validate_statistics(saved["statistics"], config)
    stats = saved["statistics"]["action"]
    model = PredictiveVTPolicy(config, action_center=stats["center"], action_scale=stats["scale"])
    for key, tensor in saved["model"].items():
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Nonfinite checkpoint tensor: {key}")
    for key, value in (("action_center", stats["center"]), ("action_scale", stats["scale"])):
        if not torch.equal(saved["model"][key], torch.tensor(value, dtype=torch.float32)):
            raise ValueError("Checkpoint statistics and action buffers disagree")
    model.load_state_dict(saved["model"], strict=True)
    model.configure_stage(saved["stage"])
    return model.to(device).eval(), saved
