"""DP 监督训练；旧 Event 模仿对照显式命名 event_imitation，RL 使用 train_rl。"""

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .checkpoint import load_checkpoint, save_checkpoint
from .config import PolicyConfig
from .data import NativeCacheDataset, collate_batch
from .policy import PredictiveVTPolicy


def parser() -> argparse.ArgumentParser:
    result = argparse.ArgumentParser(description=__doc__)
    result.add_argument("--cache", required=True)
    result.add_argument("--output", required=True, help="必须是新的实验目录")
    result.add_argument("--config", type=Path)
    result.add_argument(
        "--stage",
        choices=("predictor", "diffusion", "event", "event_imitation"),
        default="diffusion",
    )
    result.add_argument("--checkpoint", type=Path)
    result.add_argument("--ablation", choices=("A", "B", "C", "D"))
    result.add_argument("--steps", type=int, default=10000)
    result.add_argument("--batch-size", type=int, default=8)
    result.add_argument("--lr", type=float, default=1e-4)
    result.add_argument("--device", default="cpu")
    result.add_argument("--seed", type=int, default=42)
    result.add_argument("--validate-every", type=int, default=250)
    result.add_argument("--validation-batches", type=int, default=16)
    return result


def main() -> None:
    args = parser().parse_args()
    if args.stage == "event":
        raise ValueError(
            "Event RL uses python -m predictive_vt.train_rl; legacy supervised control uses --stage event_imitation"
        )
    if args.stage == "event_imitation":
        args.stage = "event"  # 仅保持旧 checkpoint 命名和加载兼容。
    if (
        min(args.steps, args.batch_size, args.validate_every, args.validation_batches) < 1
        or args.lr <= 0
    ):
        raise ValueError("Training counts and learning rate must be positive")
    if args.stage == "event" and args.checkpoint is None:
        raise ValueError("Stage 2 requires a completed Stage 1 checkpoint")
    torch.manual_seed(args.seed)
    config = (
        PolicyConfig(**json.loads(args.config.read_text(encoding="utf-8")))
        if args.config
        else PolicyConfig()
    )
    if args.ablation:
        config = replace(
            config, use_predicted_tactile=args.ablation in "CD", use_event=args.ablation in "BD"
        )
    saved = None
    if args.checkpoint:
        model, saved = load_checkpoint(args.checkpoint, args.device)
        if (args.config or args.ablation) and asdict(config) != asdict(model.config):
            raise ValueError("Checkpoint config differs; use a separate run for each ablation")
        config = model.config
        if args.stage == "event" and (saved["stage"] != "diffusion" or saved["step"] <= 0):
            raise ValueError("Stage 2 requires a trained diffusion checkpoint")
    train = NativeCacheDataset(args.cache, config, "train")
    validation = NativeCacheDataset(args.cache, config, "validation")
    if saved is None:
        model = PredictiveVTPolicy(
            config,
            action_center=train.stats["action"]["center"],
            action_scale=train.stats["action"]["scale"],
        ).to(args.device)
    elif saved["statistics"] != train.stats:
        raise ValueError("Checkpoint statistics differ from this cache")
    if config.quiet_loss_weight:
        raise ValueError(
            "Native cache has no calibrated event_strength; keep quiet_loss_weight=0 or supply a custom adapter"
        )
    model.configure_stage(args.stage)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.lr)
    loader = DataLoader(train, batch_size=args.batch_size, shuffle=True, collate_fn=collate_batch)
    valid_loader = DataLoader(validation, batch_size=args.batch_size, collate_fn=collate_batch)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    (output / "config.json").write_text(json.dumps(asdict(config), indent=2), encoding="utf-8")
    metadata = {
        "deployment": train.manifest["deployment"],
        "robot_frames": train.manifest.get("robot_frames"),
        "sensor": "Daimon visuotactile shear force",
        "episodes": train.manifest["episodes"],
        "seed": args.seed,
        "source_checkpoint": str(args.checkpoint) if args.checkpoint else None,
    }
    iterator = iter(loader)
    try:
        with (output / "metrics.jsonl").open("x", encoding="utf-8") as log:
            for step in range(1, args.steps + 1):
                try:
                    observations, targets = next(iterator)
                except StopIteration:
                    iterator = iter(loader)
                    observations, targets = next(iterator)
                model.train()
                optimizer.zero_grad(set_to_none=True)
                metrics = model.compute_loss(observations.to(args.device), targets.to(args.device))
                if not torch.isfinite(metrics["loss"]):
                    raise FloatingPointError("Nonfinite training loss")
                if metrics["loss"].requires_grad:
                    metrics["loss"].backward()
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_norm=1.0, error_if_nonfinite=True
                    )
                    optimizer.step()
                record = {
                    "step": step,
                    "split": "train",
                    **{k: float(v.detach()) for k, v in metrics.items()},
                }
                log.write(json.dumps(record, allow_nan=False) + "\n")
                if step % args.validate_every == 0 or step == args.steps:
                    model.eval()
                    generator = torch.Generator(device=args.device).manual_seed(args.seed + 1)
                    with torch.no_grad():
                        for batch_id, (obs, target) in enumerate(valid_loader):
                            if batch_id >= args.validation_batches:
                                break
                            values = model.compute_loss(
                                obs.to(args.device), target.to(args.device), generator=generator
                            )
                            log.write(
                                json.dumps(
                                    {
                                        "step": step,
                                        "split": "validation",
                                        "batch": batch_id,
                                        **{k: float(v) for k, v in values.items()},
                                    },
                                    allow_nan=False,
                                )
                                + "\n"
                            )
                    log.flush()
                    save_checkpoint(
                        output / f"{args.stage}_{step:06d}.pt",
                        model,
                        statistics=train.stats,
                        metadata=metadata,
                        step=step,
                        optimizer=optimizer,
                    )
                    print(f"step={step} stage={args.stage} loss={record['loss']:.6g}", flush=True)
    finally:
        train.close()
        validation.close()


if __name__ == "__main__":
    main()
