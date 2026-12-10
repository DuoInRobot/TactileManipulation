"""逐 episode 离线推理，导出基础动作、修正、最终动作及预测触觉。"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from .checkpoint import load_checkpoint
from .data import NativeCacheDataset, collate_batch


def absolute_tcp_targets(anchor: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """使用同一个当前实测锚点转换全部目标；仅做几何运算，不发送机器人命令。"""
    from placement_future_dp_mlp.geometry import apply_tcp_delta

    actions = np.asarray(actions)
    if actions.ndim != 2 or actions.shape[1] != 6:
        raise ValueError("Expected physical [horizon,6] TCP anchor-relative actions")
    return np.stack([apply_tcp_delta(anchor, delta) for delta in actions])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--cache", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--split", default="test", choices=("train", "validation", "test"))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    model, saved = load_checkpoint(args.checkpoint, args.device)
    dataset = NativeCacheDataset(args.cache, model.config, args.split)
    if dataset.stats != saved["statistics"]:
        raise ValueError("Replay cache statistics differ from checkpoint")
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    generator = torch.Generator(device=args.device).manual_seed(args.seed)
    try:
        with (output / "metrics.jsonl").open("x", encoding="utf-8") as stream:
            for index, (episode, start) in enumerate(dataset.items):
                obs, target = collate_batch([dataset[index]])
                obs, target = obs.to(args.device), target.to(args.device)
                result = model.predict_action(obs, generator=generator)
                directory = output / episode
                directory.mkdir(exist_ok=True)
                np.savez_compressed(
                    directory / f"{start:08d}.npz",
                    **{key: value.cpu().numpy() for key, value in result.items()},
                )
                mask = target.action_mask
                expert_physical = target.expert_action * model.action_scale + model.action_center
                delta = result["delta_action"][:, : model.config.event_prefix]
                residual = expert_physical - result["base_action"]
                prefix_mask = mask[:, : model.config.event_prefix]
                direction = F.cosine_similarity(
                    delta, residual[:, : model.config.event_prefix], dim=-1
                )
                direction_mask = (
                    prefix_mask
                    & (delta.norm(dim=-1) > 0)
                    & (residual[:, : model.config.event_prefix].norm(dim=-1) > 0)
                )
                metrics = {
                    "episode": episode,
                    "index": start,
                    "valid_actions": int(mask.sum()),
                    "event_valid": bool(result["event_valid"][0]),
                    "correction_mean": delta.mean(dim=(0, 1)).tolist(),
                    "correction_variance": delta.var(dim=(0, 1), unbiased=False).tolist(),
                    "correction_peak": delta.abs().amax(dim=(0, 1)).tolist(),
                    "residual_direction_cosine": float(direction[direction_mask].mean())
                    if direction_mask.any()
                    else None,
                }
                # 平移 m 与旋转 rad 分开报告，避免混合单位的误差掩盖问题。
                for name in ("base_action", "final_action"):
                    error = (result[name] - expert_physical).abs()
                    for label, section in (
                        ("translation_mae_m", slice(0, 3)),
                        ("rotation_mae_rad", slice(3, 6)),
                    ):
                        metrics[f"{name}/{label}"] = (
                            float(error[..., section][mask].mean()) if mask.any() else None
                        )
                with torch.no_grad():
                    _, predicted = model.condition(obs)
                    metrics.update(
                        {
                            key: float(value)
                            for key, value in model._tactile_loss(predicted, target).items()
                        }
                    )
                stream.write(json.dumps(metrics, allow_nan=False) + "\n")
    finally:
        dataset.close()


if __name__ == "__main__":
    main()
