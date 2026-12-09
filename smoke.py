"""Deterministic architecture checks and a small episode-level CPU train/replay example."""
import argparse
import csv
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace

import numpy as np
import torch

from .data import ActionChunks, fit_stats, history_indices, load_episodes, observation
from .model import ACTConfig, ACTEventPolicy
from .run import replay, train
from .runtime import ChunkEnsemble


def tiny_config():
    return ACTConfig(width=32, heads=4, feedforward=64, encoder_layers=1,
                     decoder_layers=1, latent_dim=8, dropout=0.)


def check_model(c):
    torch.manual_seed(18)
    model = ACTEventPolicy(c)
    rgb = torch.randn(2, c.cameras, 3, 32, 32)
    state = torch.randn(2, c.state_dim)
    shear = torch.randn(2, 4, 2, 2, 12, 16)
    expert = torch.randn(2, 20, c.action_dim)
    valid = torch.ones(2, 20, dtype=torch.bool)
    valid[1, 7:] = False
    with torch.no_grad():
        model.eval()
        out = model(rgb, state, shear)
        assert out["gate"].shape == (2, c.action_dim)
        assert out["correction"].shape == (2, 5, c.action_dim)
        assert out["corrected"].shape == (2, 20, c.action_dim)
        assert torch.equal(out["corrected"][:, 5:], out["base"][:, 5:])
        changed = model(rgb, state, -shear)
        assert torch.equal(out["base"], changed["base"])
        assert not torch.equal(out["correction"], changed["correction"])
        fallback = model(rgb, state, shear, shear_valid=torch.tensor([False, True]))
        assert torch.equal(fallback["corrected"][0], out["base"][0])
        assert torch.equal(model(rgb, state)["corrected"], out["base"])
        z = model.event.encode(shear)
        for t in range(4):
            for f in range(2):
                expected = model.event.encoder(shear[:, t, f])
                torch.testing.assert_close(z[:, t, f*64:(f+1)*64], expected)
        noisy_tail = expert.clone()
        noisy_tail[~valid] = 300.
        torch.manual_seed(2)
        a = model.loss(rgb, state, shear, expert, valid)
        torch.manual_seed(2)
        b = model.loss(rgb, state, shear, noisy_tail, valid)
        for name in ("loss", "kl", "corrected"):
            assert torch.equal(a[name], b[name])

    model.train()
    optim = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0)
    tracked = [model.decoder.layers[0].linear1.weight, model.event.encoder[0].weight,
               model.event.gate[0].weight, model.event.residual[0].weight]
    before = [p.detach().clone() for p in tracked]
    model.loss(rgb, state, shear, expert, valid)["loss"].backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().max() > 0
               for p in tracked)
    optim.step()
    assert all(not torch.equal(old, new) for old, new in zip(before, tracked))
    with torch.no_grad():
        model.action.weight.zero_()
        model.action.bias.fill_(.3)
        model.event.gate[-2].weight.zero_()
        model.event.gate[-2].bias.fill_(math.log(4))
        model.event.residual[-1].weight.zero_()
        model.event.residual[-1].bias.fill_(-.05)
        fixed = model.eval()(rgb, state, shear)["corrected"]
        torch.testing.assert_close(fixed[:, :5], torch.full_like(fixed[:, :5], .26))
        torch.testing.assert_close(fixed[:, 5:], torch.full_like(fixed[:, 5:], .3))


def examples(root, c):
    rng = np.random.default_rng(27)
    for k, split in enumerate(("train", "train", "val")):
        directory = root / split
        directory.mkdir(exist_ok=True, parents=True)
        n = 24
        time = np.arange(n) / c.control_hz
        state = rng.normal(size=(n, c.state_dim)).astype("f")
        arrays = dict(time=time, state=state, action=state * .3 + .2,
                      rgb=rng.integers(0, 256, (n, c.cameras, 3, 32, 32), dtype="uint8"))
        for f in ("left", "right"):
            arrays[f+"_time"] = time + (.007 if f == "right" else 0)
            arrays[f] = rng.normal(size=(n, 2, 12, 16)).astype("f")
        np.savez(directory / f"ep{k}.npz", **arrays)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="New directory for synthetic checkpoints and CSVs")
    args = parser.parse_args()
    root = args.output or Path(mkdtemp(prefix="pace_event_act_"))
    if args.output:
        root.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    c = tiny_config()
    check_model(c)
    check_model(replace(c, action_dim=3))
    ensemble = ChunkEnsemble()
    zero = torch.zeros(2, 1)
    ensemble.update(zero)
    torch.testing.assert_close(ensemble.update(zero + 1), torch.tensor([1/(1+math.exp(.01))]))
    ensemble.reset()
    assert ensemble.update(zero + 1).item() == 1.
    examples(root / "episodes", c)
    training = load_episodes(root / "episodes/train", c)
    stats = fit_stats(training)
    ep = next(iter(training.values()))
    assert history_indices(ep["right_time"], 0., 4, 20) is None
    assert history_indices(ep["right_time"], .05, 4, 20).tolist() == [0]*4
    history = observation(ep, 3, c, stats)["shear"]
    ep["left"][ep["left_time"] > ep["time"][3]] += 1000
    assert torch.equal(history, observation(ep, 3, c, stats)["shear"])
    sample = ActionChunks(training, c, stats)[-1]
    assert sample["valid"].sum() == 1
    config_path = root / "small_config.json"
    config_path.write_text(json.dumps(asdict(c)), encoding="utf-8")
    for name in ("event", "act"):
        train(SimpleNamespace(config=config_path, base_only=name=="act", data=root/"episodes",
                              output=root/name, seed=42, steps=24, batch_size=4, lr=1e-4, device="cpu"))
    for name, base_only in (("event", False), ("event_off", True), ("act", True)):
        model_dir = root / ("act" if name == "act" else "event")
        csv_path = root / (name + ".csv")
        replay(SimpleNamespace(checkpoint=model_dir/"best.pt", episodes=root/"episodes/val",
                               device="cpu", base_only=base_only, csv=csv_path))
        with csv_path.open() as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == 24 and rows[0]["event_active"] == "False"
        assert rows[-1]["event_active"] == str(not base_only)
    again = root / "repeat.csv"
    replay(SimpleNamespace(checkpoint=root/"event/best.pt", episodes=root/"episodes/val",
                           device="cpu", base_only=False, csv=again))
    assert again.read_bytes() == (root/"event.csv").read_bytes()
    with again.open() as stream:
        measured = list(csv.DictReader(stream))
    trace = [float(row["prefix_mean_abs_correction"]) for row in measured]
    peak = max(trace) or 1.
    points = " ".join(f"{70+510*i/(len(trace)-1):.2f},{180-125*y/peak:.2f}"
                      for i, y in enumerate(trace))
    (root/"correction.svg").write_text(
        '<svg xmlns="http://www.w3.org/2000/svg" width="620" height="235">'
        '<rect width="620" height="235" fill="white"/><g font-family="sans-serif" fill="#183341">'
        '<text x="18" y="26">Synthetic replay | mean absolute prefix correction (normalized)</text>'
        '<path d="M70 50V180H580" stroke="#89999f" fill="none"/>'
        f'<polyline points="{points}" fill="none" stroke="#147d70" stroke-width="2"/>'
        f'<text x="5" y="60">{peak:.4f}</text><text x="48" y="184">0</text>'
        f'<text x="64" y="205">0 s</text><text x="538" y="205">{measured[-1]["time_s"]} s</text>'
        '</g></svg>', encoding="utf-8")
    print(f"PASS | synthetic only | artifacts: {root}")


if __name__ == "__main__":
    main()
