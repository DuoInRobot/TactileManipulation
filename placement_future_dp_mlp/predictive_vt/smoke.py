"""无需数据集的前向/反向与本机推理耗时检查。"""

import argparse
import json
import statistics
import time
from dataclasses import replace
from pathlib import Path

import torch

from .config import PolicyConfig
from .policy import Observation, PredictiveVTPolicy, TrainingTargets


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--config", type=Path, help="显式模型 JSON；与 --full-size 合用测试原始输入尺寸"
    )
    parser.add_argument(
        "--full-size", action="store_true", help="使用 128x128 RGB、240x320 触觉和默认模型"
    )
    parser.add_argument("--iterations", type=int, default=5)
    args = parser.parse_args()
    if args.iterations < 1:
        raise ValueError("iterations must be positive")
    torch.manual_seed(42)
    torch.set_num_threads(1)
    config = (
        PolicyConfig(**json.loads(args.config.read_text(encoding="utf-8")))
        if args.config
        else PolicyConfig()
    )
    if not args.full_size and args.config is None:
        config = replace(
            config,
            d_model=32,
            layers=2,
            event_features=16,
            tactile_history_steps=4,
            train_diffusion_steps=10,
            inference_steps=3,
        )
    height, width = (240, 320) if args.full_size else (32, 32)
    rgb_size = 128 if args.full_size else 32
    model = PredictiveVTPolicy(config, action_center=torch.zeros(6), action_scale=torch.ones(6)).to(
        args.device
    )
    obs = Observation(
        rgb=torch.randn(1, 4, 3, rgb_size, rgb_size),
        state=torch.randn(1, 4, 7),
        vision_times=torch.linspace(-0.15, 0, 4)[None],
        state_times=torch.linspace(-0.15, 0, 4)[None],
        snapshot_time=torch.zeros(1),
        tactile_history=torch.randn(1, config.tactile_history_steps, 2, 2, height, width),
        tactile_times=torch.arange(1 - config.tactile_history_steps, 1)[None].float()
        / config.acquisition_hz,
    )
    target = TrainingTargets(
        torch.randn(1, config.horizon, 6),
        torch.ones(1, config.horizon, dtype=torch.bool),
        torch.randn(1, len(config.tactile_prediction_offsets_s), 2, 2, height, width),
        torch.ones(1, len(config.tactile_prediction_offsets_s), dtype=torch.bool),
    )
    obs, target = obs.to(args.device), target.to(args.device)
    loss = model.compute_loss(obs, target)["loss"]
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    model.predict_action(obs)
    durations = []
    for _ in range(args.iterations):
        if str(args.device).startswith("cuda"):
            torch.cuda.synchronize()
        start = time.perf_counter()
        output = model.predict_action(obs)
        if str(args.device).startswith("cuda"):
            torch.cuda.synchronize()
        durations.append(1000 * (time.perf_counter() - start))
    print(
        json.dumps(
            {
                "torch_version": torch.__version__,
                "device": args.device,
                "parameters": sum(p.numel() for p in model.parameters()),
                "loss": float(loss.detach()),
                "action_shape": list(output["final_action"].shape),
                "predicted_tactile_shape": list(output["predicted_tactile_tokens"].shape),
                "inference_median_ms": statistics.median(durations),
                "inference_max_ms": max(durations),
                "control_period_ms": 1000 / config.action_hz,
                "note": "Synthetic local timing only; excludes acquisition, normalization, robot I/O and scheduling.",
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
