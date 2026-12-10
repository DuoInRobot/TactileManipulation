"""Event 残差 RL 离线验收入口；本 CLI 不连接机器人。"""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from .checkpoint import load_checkpoint
from .config import PolicyConfig
from .policy import PredictiveVTPolicy
from .rl import EventRLPolicy, ReplayBuffer, RLConfig, RuntimeConfig, SACLearner
from .rl.checkpoint import load_rl_checkpoint, save_rl_checkpoint
from .rl.mock import MockRobotEnv
from .rl.runtime import Collector, train_online


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--base-checkpoint", type=Path)
    source.add_argument("--resume", type=Path)
    source.add_argument(
        "--smoke", action="store_true", help="允许随机小型 DP，仅用于假设备协议测试"
    )
    parser.add_argument("--rl-config", type=Path)
    parser.add_argument("--runtime-config", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--episode-steps", type=int, default=20)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--actor-device", default="cpu")
    parser.add_argument("--async-learner", action="store_true", help="兼容选项；在线训练始终异步")
    parser.add_argument(
        "--offline-updates", type=int, default=0, help="仅用 --resume 的回放池更新，不采集新数据"
    )
    args = parser.parse_args()
    if args.steps < 1 or args.offline_updates < 0 or args.episode_steps < 1:
        raise ValueError("Invalid training counts")
    if args.offline_updates and not args.resume:
        raise ValueError("Offline replay updates require an RL checkpoint")
    torch.set_num_threads(1)
    config = (
        RLConfig(**json.loads(args.rl_config.read_text(encoding="utf-8")))
        if args.rl_config
        else RLConfig()
    )
    torch.manual_seed(config.seed)
    runtime = (
        RuntimeConfig(**json.loads(args.runtime_config.read_text(encoding="utf-8")))
        if args.runtime_config
        else RuntimeConfig()
    )
    collector_rng = None
    if args.resume:
        policy, learner, replay, saved = load_rl_checkpoint(
            args.resume, args.device, actor_device=args.actor_device
        )
        if args.rl_config and asdict(config) != saved["rl_config"]:
            raise ValueError("Resume configuration differs from checkpoint")
        config, stats, metadata = policy.config, saved["statistics"], dict(saved["metadata"])
        if args.runtime_config and asdict(runtime) != saved["runtime_config"]:
            raise ValueError("Resume runtime configuration differs from checkpoint")
        runtime = policy.runtime_config
        collector_rng = saved["collector_rng"]
    else:
        if args.smoke:
            pc = PolicyConfig(
                d_model=16,
                heads=2,
                layers=1,
                event_features=8,
                vision_grid=2,
                train_diffusion_steps=4,
                inference_steps=2,
            )
            if args.rl_config is None:
                config = replace(
                    config,
                    hidden_dim=32,
                    tactile_features=8,
                    tactile_size=8,
                    batch_size=4,
                    learning_starts=4,
                    replay_capacity=128,
                    sync_every_updates=2,
                )
            stats = {
                "source_split": "train",
                "state": {"center": [0.0] * 7, "scale": [1.0] * 7},
                "action": {"center": [0.0] * 6, "scale": [0.01] * 6},
                "shear": {"mean": [[0.0, 0.0], [0.0, 0.0]], "std": [[1.0, 1.0], [1.0, 1.0]]},
            }
            base = PredictiveVTPolicy(
                pc, action_center=stats["action"]["center"], action_scale=stats["action"]["scale"]
            )
            metadata = {"synthetic": True, "base_trained": False}
        else:
            base, saved = load_checkpoint(args.base_checkpoint, args.device)
            if saved["stage"] != "diffusion" or saved["step"] < 1:
                raise ValueError("RL requires a trained Stage 1 diffusion checkpoint")
            stats = saved["statistics"]
            metadata = {
                "synthetic": False,
                "base_trained": True,
                "source": str(args.base_checkpoint),
            }
        policy = EventRLPolicy(base.to(args.device), config, actor_device=args.actor_device)
        policy.runtime_config = runtime
        learner = SACLearner(
            base.config, config, actor_state=policy.actor.state_dict(), device=args.device
        )
        replay = ReplayBuffer(config.replay_capacity, config.seed)
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / "rl_config.json").write_text(
        json.dumps(asdict(config), indent=2), encoding="utf-8"
    )
    (args.output / "runtime_config.json").write_text(
        json.dumps(asdict(runtime), indent=2), encoding="utf-8"
    )
    records = []
    with (args.output / "metrics.jsonl").open("x", encoding="utf-8") as stream:

        def record(value):
            stream.write(json.dumps(value, allow_nan=False) + "\n")
            stream.flush()

        if args.offline_updates:
            if replay.eligible_count == 0:
                raise ValueError("No trainable transitions for offline updates")
            for _ in range(args.offline_updates):
                record(learner.update(replay.sample(config.batch_size)))
            version, snapshot = learner.actor_snapshot()
            policy.synchronize(snapshot, version)
        else:
            environment = MockRobotEnv(
                policy.base.config, episode_steps=args.episode_steps, seed=config.seed
            )
            collector = Collector(policy, environment, replay)
            if collector_rng is not None:
                collector.generator.set_state(collector_rng)
            records = train_online(collector, learner, args.steps, callback=record)
            collector_rng = collector.generator.get_state()
        metadata.update(
            contains_mock_data=True,
            last_backend="mock" if not args.offline_updates else "offline_replay",
            robot_connected=False,
            environment_state_restored=False,
        )
        save_rl_checkpoint(
            args.output / "event_rl.pt",
            policy,
            learner,
            replay,
            statistics=stats,
            metadata=metadata,
            collector_rng=collector_rng,
        )
    print(
        json.dumps(
            {
                "backend": metadata["last_backend"],
                "robot_connected": False,
                "transitions": len(replay),
                "eligible_transitions": replay.eligible_count,
                "learner_updates": learner.updates,
                "actor_version": policy.actor_version,
                "rollout_steps": len(records),
                "runtime_config": asdict(runtime),
                "checkpoint": str(args.output / "event_rl.pt"),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
