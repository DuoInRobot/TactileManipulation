"""部署路径的假设备验收；不创建机器人连接，也不启动 SAC 学习。"""

import argparse
import json
from pathlib import Path

import torch

from .rl.checkpoint import load_rl_checkpoint
from .rl.mock import MockRobotEnv
from .rl.runtime import Collector, run_control


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=100)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--actor-device", default="cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    policy, _, _, saved = load_rl_checkpoint(
        args.checkpoint, args.device, actor_device=args.actor_device, training=False
    )
    updates = saved["learner"]["updates"]
    del saved  # 部署不构建 Critic/Replay，只保留 DP 与执行 Actor。
    env = MockRobotEnv(policy.base.config)
    collector = Collector(policy, env, None)
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "metrics.jsonl").open("x", encoding="utf-8") as stream:

        def record(value):
            stream.write(json.dumps(value, allow_nan=False) + "\n")
            stream.flush()

        records = run_control(collector, args.steps, callback=record)
    print(
        json.dumps(
            {
                "backend": "mock",
                "robot_connected": False,
                "steps": len(records),
                "training_enabled": False,
                "checkpoint_updates": updates,
                "deadline_misses": sum(r["deadline_missed"] for r in records),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
