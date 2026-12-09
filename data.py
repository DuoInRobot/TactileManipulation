"""One NPZ per episode. RGB/state have already been sampled causally on the control clock."""
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


FINGERS = ("left", "right")


def history_indices(times, t, steps, hz):
    """Latest source <= each query. Left-pad an episode start only once a frame exists by t."""
    if not len(times) or t < times[0]:
        return None
    queries = t - np.arange(steps - 1, -1, -1) / hz
    return (np.searchsorted(times, queries, side="right") - 1).clip(min=0)


def load_episodes(folder, c):
    episodes = {}
    for path in sorted(Path(folder).glob("*.npz")):
        with np.load(path, allow_pickle=False) as data:
            ep = {key: data[key] for key in ("time", "rgb", "state", "action", "left_time",
                                             "right_time", "left", "right")}
        times = ep["time"]
        if (times.ndim != 1 or not len(times) or not np.isfinite(times).all()
                or not np.allclose(np.diff(times), 1 / c.control_hz, rtol=0.02, atol=1e-6)):
            raise ValueError(f"{path}: expected regular control times in seconds; check control_hz")
        n = len(times)
        if (ep["rgb"].ndim != 5 or ep["rgb"].shape[:3] != (n, c.cameras, 3)
                or ep["rgb"].dtype != np.uint8 or ep["state"].shape != (n, c.state_dim)
                or ep["action"].shape != (n, c.action_dim)):
            raise ValueError(f"{path}: incompatible RGB/state/command arrays")
        for key in ("state", "action", *FINGERS):
            if not np.isfinite(ep[key]).all():
                raise ValueError(f"{path}: nonfinite {key}")
        for finger in FINGERS:
            stamps = ep[finger + "_time"]
            if (stamps.ndim != 1 or not np.isfinite(stamps).all() or not (np.diff(stamps) > 0).all()
                    or ep[finger].ndim != 4 or ep[finger].shape[:2] != (len(stamps), c.shear_channels)):
                raise ValueError(f"{path}: invalid {finger} maps or acquisition times")
        if ep["left"].shape[1:] != ep["right"].shape[1:]:
            raise ValueError(f"{path}: left and right grids must match")
        episodes[path.stem] = ep
    if not episodes:
        raise ValueError(f"No episode NPZ files in {folder}")
    return episodes


def fit_stats(episodes):
    """Merge population moments from training episodes in float64, separately per finger/channel."""
    stats = {}
    for key in ("state", "action", *FINGERS):
        count = 0
        mean = m2 = 0.
        for ep in episodes.values():
            data = ep[key]
            axes = (0, 2, 3) if key in FINGERS else (0,)
            n = int(np.prod([data.shape[axis] for axis in axes]))
            if not n:
                continue
            local_mean = data.mean(axis=axes, dtype=np.float64)
            local_var = data.var(axis=axes, dtype=np.float64)
            delta = local_mean - mean
            m2 = m2 + n * local_var + delta**2 * (count * n / (count + n))
            mean = mean + delta * (n / (count + n))
            count += n
        if not count:
            raise ValueError(f"Missing training observations for {key}")
        stats[key] = {"mean": mean.tolist(), "std": np.sqrt(m2 / count).clip(min=1e-6).tolist()}
    return stats


def normalize(data, stats, key):
    mean = np.asarray(stats[key]["mean"], np.float32)
    std = np.asarray(stats[key]["std"], np.float32)
    if key in FINGERS:
        mean, std = mean[:, None, None], std[:, None, None]
    return torch.from_numpy((data.astype(np.float32) - mean) / std)


def observation(ep, index, c, stats):
    t = ep["time"][index]
    rgb = torch.from_numpy(ep["rgb"][index]).float() / 255
    mean = rgb.new_tensor([.485, .456, .406])[:, None, None]
    std = rgb.new_tensor([.229, .224, .225])[:, None, None]
    shear = []
    for finger in FINGERS:
        ids = history_indices(ep[finger + "_time"], t, c.history, c.control_hz)
        if ids is None:
            break
        shear.append(normalize(ep[finger][ids], stats, finger))
    return dict(rgb=(rgb - mean) / std, state=normalize(ep["state"][index], stats, "state"),
                shear=torch.stack(shear, dim=1) if len(shear) == 2 else None)


class ActionChunks(Dataset):
    def __init__(self, episodes, config, stats, require_shear=True):
        self.episodes, self.config, self.stats = episodes, config, stats
        self.indices = [(key, i) for key, ep in episodes.items() for i, t in enumerate(ep["time"])
                        if not require_shear or all(len(ep[f+"_time"]) and ep[f+"_time"][0] <= t
                                                    for f in FINGERS)]
        if not self.indices:
            raise ValueError("No usable control steps in this split")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, item):
        key, i = self.indices[item]
        c = self.config
        ep = self.episodes[key]
        batch = observation(ep, i, c, self.stats)
        if batch["shear"] is None:
            batch["shear"] = torch.zeros(c.history, 2, *ep["left"].shape[1:])
        actions = ep["action"][i:i+c.horizon]
        target = torch.zeros(c.horizon, c.action_dim)
        target[:len(actions)] = normalize(actions, self.stats, "action")
        return dict(**batch, expert=target, valid=torch.arange(c.horizon) < len(actions))
