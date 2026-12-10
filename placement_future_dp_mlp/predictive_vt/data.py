"""直接读取旧 Future DP 原生缓存，不依赖旧采集/机器人模块。"""

import json
from collections import OrderedDict
from dataclasses import fields
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset

from .alignment import align_future_tactile, validate_clock
from .config import ACTION_CONVENTION, PolicyConfig
from .policy import Observation, TrainingTargets


def validate_statistics(stats: dict, config: PolicyConfig) -> None:
    if stats.get("source_split") != "train":
        raise ValueError("Normalization statistics must explicitly originate from train episodes")
    for key, shape, center_key, scale_key in (
        ("state", (config.state_dim,), "center", "scale"),
        ("action", (config.action_dim,), "center", "scale"),
        ("shear", (2, 2), "mean", "std"),
    ):
        center = np.asarray(stats[key][center_key])
        scale = np.asarray(stats[key][scale_key])
        if (
            center.shape != shape
            or scale.shape != shape
            or not np.isfinite(center).all()
            or not np.isfinite(scale).all()
            or (scale <= 0).any()
        ):
            raise ValueError(f"Invalid {key} normalization statistics")


class NativeCacheDataset(Dataset):
    """固定历史窗口；未来标签在独立 TrainingTargets 中返回。

    原始缓存已按 episode 划分，沿用该划分。每个进程最多持有两个 episode
    的 mmap；不会在 Dataset 构造时把所有剪切图加载到内存。
    """

    def __init__(self, cache: str | Path, config: PolicyConfig, split: str = "train"):
        self.root, self.config, self.split = Path(cache), config, split
        if split not in ("train", "validation", "test"):
            raise ValueError("Unknown dataset split")
        if (self.root / "PREPARING.json").exists():
            raise ValueError("Cache preparation is incomplete")
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        self.stats = self.manifest["stats"]
        validate_statistics(self.stats, config)
        deployment, data_config = self.manifest["deployment"], self.manifest["data_config"]
        if deployment.get("action_convention") != ACTION_CONVENTION:
            raise ValueError("Cache action convention is incompatible")
        if (
            data_config["horizon"] != config.horizon
            or data_config["action_hz"] != config.action_hz
            or data_config["tactile_steps"] != config.tactile_history_steps
        ):
            raise ValueError(
                "Cache horizon/action frequency/tactile history disagrees with model config"
            )
        if (
            data_config.get("vision_hz") != config.acquisition_hz
            or data_config.get("tactile_hz") != config.acquisition_hz
        ):
            raise ValueError(
                "Cache must explicitly declare unified RGB/tactile acquisition_hz; do not relabel old 5Hz RGB"
            )
        if deployment.get("tactile_pairing") != "advance_both_v1":
            raise ValueError("Expected causal native left/right advance_both_v1 pairing")
        if deployment.get("state_fusion") != "causal_event_hold_v1":
            raise ValueError("Expected causal_event_hold_v1 state history")
        if len(config.camera_names) != 1:
            raise ValueError(
                "This legacy cache adapter supports one camera; model supports multiple cameras"
            )
        self.rgb_frames = int(data_config["rgb_frames"])
        self.state_steps = int(data_config["state_steps"])
        if min(self.rgb_frames, self.state_steps) < 1:
            raise ValueError("Cache history lengths must be positive")
        self.episodes = {}
        self.items = []
        self._arrays = OrderedDict()
        for episode in self.manifest["episodes"]:
            name = episode["id"]
            if (
                not isinstance(name, str)
                or not name
                or name in (".", "..")
                or any(character in name for character in ("/", "\\", ":"))
                or name in self.episodes
            ):
                raise ValueError("Episode IDs must be unique directory basenames across all splits")
            if episode["split"] not in ("train", "validation", "test"):
                raise ValueError("Every episode must have exactly one recognized split")
            self.episodes[name] = episode
            if episode["split"] == split:
                starts = np.load(self.root / name / "starts.npy", allow_pickle=False)
                self.items.extend((name, int(index)) for index in starts)
        if not self.items:
            raise ValueError(f"No examples in split {split}")

    def __len__(self) -> int:
        return len(self.items)

    def _episode(self, name: str) -> dict[str, np.ndarray]:
        if name not in self._arrays:
            if len(self._arrays) >= 2:
                self._arrays.popitem(last=False)
            directory = self.root / name
            keys = (
                "rgb",
                "rgb_ns",
                "shear",
                "tactile_ns",
                "state",
                "state_ns",
                "action",
                "action_valid",
                "query_ns",
            )
            arrays = {
                key: np.load(directory / f"{key}.npy", mmap_mode="r", allow_pickle=False)
                for key in keys
            }
            for key in ("rgb_ns", "tactile_ns", "state_ns", "query_ns"):
                if arrays[key].dtype != np.int64:
                    raise ValueError(f"{key} must contain int64 nanoseconds")
                validate_clock(arrays[key], key)
            for values, stamps in (
                ("rgb", "rgb_ns"),
                ("shear", "tactile_ns"),
                ("state", "state_ns"),
            ):
                if len(arrays[values]) != len(arrays[stamps]):
                    raise ValueError(f"{values} stream length disagrees with its clock")
            if arrays["shear"].ndim != 5 or arrays["shear"].shape[1:3] != (2, 2):
                raise ValueError("Cache shear must preserve [time,left/right,x/y,H,W]")
            if arrays["state"].shape[1:] != (self.config.state_dim,):
                raise ValueError("Cache state fields disagree with state_dim")
            if arrays["action"].shape != (len(arrays["query_ns"]), self.config.horizon, 6):
                raise ValueError("Cache action labels disagree with verified 6D convention")
            self._arrays[name] = arrays
        self._arrays.move_to_end(name)
        return self._arrays[name]

    def close(self) -> None:
        self._arrays.clear()

    def __getstate__(self) -> dict:
        return {**self.__dict__, "_arrays": OrderedDict()}

    def _normalize(self, value: np.ndarray, key: str) -> torch.Tensor:
        center_key, scale_key = ("mean", "std") if key == "shear" else ("center", "scale")
        center = np.asarray(self.stats[key][center_key], dtype=np.float32)
        scale = np.asarray(self.stats[key][scale_key], dtype=np.float32)
        if key == "shear":
            center, scale = center[..., None, None], scale[..., None, None]
        return torch.from_numpy((np.array(value, dtype=np.float32) - center) / scale)

    def __getitem__(self, index: int) -> tuple[Observation, TrainingTargets]:
        name, start = self.items[index]
        data, c = self._episode(name), self.config
        cutoff = int(data["query_ns"][start])

        def history(key: str, count: int) -> slice:
            end = int(np.searchsorted(data[key], cutoff, side="right"))
            if end < count:
                raise ValueError(f"Incomplete causal {key} history in {name}")
            return slice(end - count, end)

        def times(stamps: np.ndarray) -> torch.Tensor:
            # 先做 int64 差，再转浮点，避免绝对纳秒时间的精度损失。
            return torch.from_numpy(((np.asarray(stamps) - cutoff) / 1e9).astype(np.float32))

        visual = history("rgb_ns", self.rgb_frames)
        states = history("state_ns", self.state_steps)
        rgb = torch.from_numpy(np.array(data["rgb"][visual], dtype=np.float32) / 255)
        rgb = (rgb - rgb.new_tensor([0.485, 0.456, 0.406])[None, :, None, None]) / rgb.new_tensor(
            [0.229, 0.224, 0.225]
        )[None, :, None, None]
        end = int(np.searchsorted(data["tactile_ns"], cutoff, side="right"))
        tactile = slice(max(0, end - c.tactile_history_steps), end)
        count = end - tactile.start
        shear = torch.zeros(c.tactile_history_steps, *data["shear"].shape[1:])
        tactile_times = torch.zeros(c.tactile_history_steps)
        tactile_mask = torch.zeros(c.tactile_history_steps, dtype=torch.bool)
        if count:
            shear[-count:] = self._normalize(data["shear"][tactile], "shear")
            tactile_times[-count:] = times(data["tactile_ns"][tactile])
            tactile_mask[-count:] = True
        obs = Observation(
            rgb=rgb,
            state=self._normalize(data["state"][states], "state"),
            vision_times=times(data["rgb_ns"][visual]),
            state_times=times(data["state_ns"][states]),
            snapshot_time=torch.tensor(0.0),
            tactile_history=shear,
            tactile_times=tactile_times,
            tactile_mask=tactile_mask,
        )
        offsets = np.rint(np.asarray(c.tactile_prediction_offsets_s) * 1e9).astype(np.int64)
        ids, valid = align_future_tactile(
            data["tactile_ns"], cutoff, offsets, int(round(c.future_tactile_max_age_s * 1e9))
        )
        future = torch.zeros(len(offsets), *data["shear"].shape[1:])
        if len(data["shear"]):
            future = self._normalize(data["shear"][ids], "shear")
        future[~torch.from_numpy(valid)] = 0
        episode = self.episodes[name]
        action_mask = torch.from_numpy(np.array(data["action_valid"][start], dtype=bool))
        action_mask &= bool(episode.get("action_supervision", episode.get("outcome") == 1))
        action = self._normalize(data["action"][start], "action")
        action[~action_mask] = 0
        targets = TrainingTargets(action, action_mask, future, torch.from_numpy(valid))
        return obs, targets


def collate_batch(
    samples: list[tuple[Observation, TrainingTargets]],
) -> tuple[Observation, TrainingTargets]:
    def stack(objects, cls):
        values = {}
        for field in fields(cls):
            column = [getattr(obj, field.name) for obj in objects]
            if all(value is None for value in column):
                values[field.name] = None
            elif any(value is None for value in column):
                raise ValueError(f"Inconsistent optional field {field.name} in batch")
            else:
                values[field.name] = torch.stack(column)
        return cls(**values)

    observations, targets = zip(*samples)
    return stack(observations, Observation), stack(targets, TrainingTargets)
