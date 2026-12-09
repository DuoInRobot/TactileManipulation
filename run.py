"""Train on episode NPZs or replay a checkpoint without robot hardware."""
import argparse
import csv
from dataclasses import asdict
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from .data import ActionChunks, fit_stats, load_episodes, observation
from .model import ACTConfig, ACTEventPolicy
from .runtime import ChunkEnsemble, predict_step


@torch.inference_mode()
def validate(model, loader, device):
    model.eval()
    totals = torch.zeros(2, dtype=torch.float64)
    counts = torch.zeros(2, dtype=torch.long)
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        pred = model(batch["rgb"], batch["state"], batch["shear"])["corrected"]
        error = (pred - batch["expert"]).abs()
        for j, end in enumerate((model.config.prefix, model.config.horizon)):
            values = error[:, :end][batch["valid"][:, :end]]
            totals[j] += values.double().sum().cpu()
            counts[j] += values.numel()
    return dict(zip(("prefix_mae", "chunk_mae"), (totals / counts).tolist()))


def train(args):
    if min(args.steps, args.batch_size) < 1 or args.lr <= 0:
        raise ValueError("steps, batch-size and lr must be positive")
    torch.manual_seed(args.seed)
    values = json.loads(args.config.read_text(encoding="utf-8")) if args.config else {}
    if args.base_only:
        values["event"] = False
    c = ACTConfig(**values)
    train_eps = load_episodes(args.data / "train", c)
    val_eps = load_episodes(args.data / "val", c)
    if train_eps.keys() & val_eps.keys():
        raise ValueError("Episode IDs overlap across train and val")
    stats = fit_stats(train_eps)
    # Keep the same paired-sensor rows for independently trained ACT and ACT+Event.
    train_set = ActionChunks(train_eps, c, stats)
    val_set = ActionChunks(val_eps, c, stats)
    loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True,
                        generator=torch.Generator().manual_seed(args.seed))
    val_loader = DataLoader(val_set, batch_size=args.batch_size)
    device = torch.device(args.device)
    model = ACTEventPolicy(c).to(device)
    optim = torch.optim.AdamW(model.parameters(), lr=args.lr)
    args.output.mkdir(parents=True, exist_ok=False)
    best = float("inf")
    step = 0
    with (args.output / "metrics.jsonl").open("w", encoding="utf-8") as log:
        while step < args.steps:
            model.train()
            for batch in loader:
                optim.zero_grad(set_to_none=True)
                loss = model.loss(**{k: v.to(device) for k, v in batch.items()})["loss"]
                loss.backward()
                optim.step()
                step += 1
                if step == args.steps:
                    break
            metrics = validate(model, val_loader, device)
            record = dict(step=step, loss=float(loss.detach()), **metrics)
            print(json.dumps(record), flush=True)
            log.write(json.dumps(record) + "\n")
            log.flush()
            if metrics["chunk_mae"] < best:
                best = metrics["chunk_mae"]
                checkpoint = dict(config=asdict(c), model=model.state_dict(), stats=stats,
                                  seed=args.seed, lr=args.lr, batch_size=args.batch_size,
                                  train_ids=list(train_eps), val_ids=list(val_eps), **record)
                tmp = args.output / "best.tmp"
                torch.save(checkpoint, tmp)
                tmp.replace(args.output / "best.pt")


def replay(args):
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    c = ACTConfig(**ckpt["config"])
    model = ACTEventPolicy(c).to(args.device).eval()
    model.load_state_dict(ckpt["model"])
    stats = ckpt["stats"]
    episodes = load_episodes(args.episodes, c)
    with args.csv.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["episode", "step", "time_s", "event_active", "prefix_mean_abs_correction",
                         *[f"{f}_age_s" for f in ("left", "right")],
                         *[f"command_{j}" for j in range(c.action_dim)]])
        for key, ep in episodes.items():
            ensemble = ChunkEnsemble()
            for i, t in enumerate(ep["time"]):
                obs = observation(ep, i, c, stats)
                command, out = predict_step(model, obs, ensemble, stats, not args.base_only)
                ages = []
                for finger in ("left", "right"):
                    stamps = ep[finger + "_time"]
                    idx = stamps.searchsorted(t, side="right") - 1
                    ages.append(t-stamps[idx] if idx >= 0 else None)
                writer.writerow([key, i, t, bool(out["event_active"].item()),
                                 out["correction"].abs().mean().item(), *ages, *command.tolist()])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    training = commands.add_parser("train")
    training.add_argument("data", type=Path)
    training.add_argument("output", type=Path)
    training.add_argument("--config", type=Path)
    training.add_argument("--steps", type=int, required=True)
    training.add_argument("--lr", type=float, default=1e-5)
    training.add_argument("--batch-size", type=int, default=32)
    training.add_argument("--seed", type=int, default=42)
    playback = commands.add_parser("replay")
    playback.add_argument("checkpoint", type=Path)
    playback.add_argument("episodes", type=Path)
    playback.add_argument("csv", type=Path)
    for p in (training, playback):
        p.add_argument("--base-only", action="store_true")
        p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    (train if args.command == "train" else replay)(args)


if __name__ == "__main__":
    main()
