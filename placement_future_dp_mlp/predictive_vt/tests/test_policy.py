"""覆盖信息因果性、梯度边界、扩散公式、触觉回退和动作空间约定。"""

import inspect
import json
import subprocess
import sys
from dataclasses import asdict, replace

import numpy as np
import pytest
import torch
from predictive_vt import Observation, PolicyConfig, PredictiveVTPolicy, TrainingTargets
from predictive_vt.alignment import align_future_tactile
from predictive_vt.checkpoint import load_checkpoint, save_checkpoint
from predictive_vt.data import NativeCacheDataset, collate_batch

torch.set_num_threads(1)


@pytest.fixture
def config():
    return PolicyConfig(
        d_model=16,
        heads=2,
        layers=2,
        event_features=8,
        vision_grid=2,
        tactile_grid=2,
        tactile_history_steps=4,
        horizon=6,
        event_prefix=2,
        train_diffusion_steps=8,
        inference_steps=3,
        tactile_prediction_offsets_s=(0.1, 0.2),
    )


def statistics(config):
    return {
        "source_split": "train",
        "state": {"center": [0.0] * 7, "scale": [1.0] * 7},
        "action": {"center": [0.2] * 6, "scale": [0.1] * 6},
        "shear": {"mean": [[0.0, 0.0], [0.0, 0.0]], "std": [[1.0, 1.0], [1.0, 1.0]]},
    }


def make_model(config):
    stats = statistics(config)["action"]
    return PredictiveVTPolicy(config, action_center=stats["center"], action_scale=stats["scale"])


def make_batch(config, batch=2):
    torch.manual_seed(4)
    obs = Observation(
        rgb=torch.randn(batch, 2, 3, 16, 16),
        state=torch.randn(batch, 2, 7),
        vision_times=torch.tensor([[-0.05, 0.0]]).expand(batch, -1),
        state_times=torch.tensor([[-0.05, 0.0]]).expand(batch, -1),
        snapshot_time=torch.zeros(batch),
        tactile_history=torch.randn(batch, config.tactile_history_steps, 2, 2, 16, 16),
        tactile_times=torch.linspace(
            -(config.tactile_history_steps - 1) / 20, 0, config.tactile_history_steps
        )[None].expand(batch, -1),
        tactile_mask=torch.ones(batch, config.tactile_history_steps, dtype=torch.bool),
    )
    target = TrainingTargets(
        torch.randn(batch, config.horizon, 6),
        torch.ones(batch, config.horizon, dtype=torch.bool),
        torch.randn(batch, len(config.tactile_prediction_offsets_s), 2, 2, 16, 16),
        torch.ones(batch, len(config.tactile_prediction_offsets_s), dtype=torch.bool),
    )
    return obs, target


def test_shapes_gradients_and_no_future_arguments(config):
    model = make_model(config)
    obs, targets = make_batch(config)
    metrics = model.compute_loss(obs, targets)
    metrics["loss"].backward()
    assert model.tactile_predictor.predictor[-1][-1].weight.grad.abs().sum() > 0
    assert model.vision_encoder.project.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.event.parameters())
    output = model.predict_action(obs)
    assert output["final_action"].shape == (2, 6, 6)
    assert output["predicted_tactile_tokens"].shape == (2, 2, 16)
    assert torch.allclose(output["action_times"][0], torch.arange(1, 7) / 20)
    for function in (model.predict_action, model.condition, model.tactile_predictor.forward):
        assert not {"expert_action", "future_tactile"} & set(inspect.signature(function).parameters)
    assert list(model.target_encoder.parameters()) == []


def test_no_target_or_actual_tactile_leakage_into_base(config):
    model = make_model(config).eval()
    obs, target = make_batch(config)
    noise = torch.randn(2, 6, 6)
    first = model.predict_action(obs, initial_noise=noise)
    target.future_tactile.fill_(999)
    target.expert_action.fill_(-999)
    second = model.predict_action(
        replace(obs, tactile_history=obs.tactile_history * 10), initial_noise=noise
    )
    assert torch.equal(first["base_action"], second["base_action"])
    assert torch.equal(first["predicted_tactile_tokens"], second["predicted_tactile_tokens"])


def test_every_block_receives_predicted_condition(config):
    model = make_model(config).eval()
    obs, _ = make_batch(config)
    condition, predicted = model.condition(obs)
    seen = []
    handles = [
        block.cross_attention.register_forward_pre_hook(
            lambda module, inputs: seen.append(inputs[1])
        )
        for block in model.diffusion.blocks
    ]
    try:
        model.diffusion(torch.zeros(2, 6, 6), torch.zeros(2, dtype=torch.long), condition)
    finally:
        for handle in handles:
            handle.remove()
    assert len(seen) == config.layers
    assert all(value is condition for value in seen)
    visual = model.vision_encoder(obs.rgb, obs.vision_times, obs.snapshot_time)
    proprio = model.proprio_encoder(obs.state)
    changed = model.condition_fusion(visual, proprio, predicted + 1)
    assert not torch.equal(changed, condition)
    noise = torch.randn(2, 6, 6)
    assert not torch.equal(
        model.diffusion.sample(condition, initial_noise=noise),
        model.diffusion.sample(changed, initial_noise=noise),
    )


def test_event_prefix_units_bounds_and_frozen_base(config):
    model = make_model(config)
    model.configure_stage("event")
    obs, targets = make_batch(config)
    with torch.no_grad():
        model.event.residual[-1].bias.fill_(0.5)
    model.train()
    assert (
        model.event.training and not model.diffusion.training and not model.vision_encoder.training
    )
    metrics = model.compute_loss(obs, targets)
    metrics["loss"].backward()
    assert model.event.residual[-1].weight.grad.abs().sum() > 0
    assert model.event.gate[-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.diffusion.parameters())
    assert all(p.grad is None for p in model.tactile_predictor.parameters())
    output = model.predict_action(obs)
    assert torch.equal(output["final_action"][:, 2:], output["base_action"][:, 2:])
    assert output["delta_action"][:, :2].abs().sum() > 0
    assert output["delta_action"][..., :3].norm(dim=-1).max() <= config.max_translation_correction_m
    assert output["delta_action"][..., 3:].norm(dim=-1).max() <= config.max_rotation_correction_rad
    assert torch.allclose(output["delta_action"], output["delta_normalized"] * model.action_scale)
    assert torch.allclose(
        output["final_action"], output["base_action"] + output["delta_action"], atol=1e-7
    )


@pytest.mark.parametrize(
    "failure", ["missing", "nan", "mask", "future", "stale", "unordered", "no_time"]
)
def test_invalid_tactile_falls_back(config, failure):
    model = make_model(config)
    obs, _ = make_batch(config)
    with torch.no_grad():
        model.event.residual[-1].bias.fill_(1)
    if failure == "missing":
        obs.tactile_history = None
    elif failure == "nan":
        obs.tactile_history.fill_(float("nan"))
    elif failure == "mask":
        obs.tactile_mask[:, 0] = False
    elif failure == "no_time":
        obs.tactile_times = None
    else:
        obs.tactile_times = obs.tactile_times.clone()
        if failure == "future":
            obs.tactile_times[:, -1] = 0.1
        elif failure == "stale":
            obs.tactile_times -= 1
        else:
            obs.tactile_times[:, 0] = 0
    output = model.predict_action(obs)
    assert not output["event_valid"].any()
    assert torch.equal(output["final_action"], output["base_action"])
    assert torch.isfinite(output["final_action"]).all()


def test_invalid_tactile_is_per_sample(config):
    model = make_model(config)
    obs, _ = make_batch(config)
    obs.tactile_history[0] = float("nan")
    with torch.no_grad():
        model.event.residual[-1].bias.fill_(1)
    output = model.predict_action(obs)
    assert torch.equal(output["event_valid"], torch.tensor([False, True]))
    assert output["delta_action"][0].abs().sum() == 0
    assert output["delta_action"][1].abs().sum() > 0


def test_future_rgb_is_rejected(config):
    obs, _ = make_batch(config)
    obs.vision_times = obs.vision_times + 0.1
    with pytest.raises(ValueError, match="causal"):
        make_model(config).predict_action(obs)


def test_nan_padding_has_zero_loss_and_finite_gradients(config):
    model = make_model(config)
    obs, targets = make_batch(config)
    targets.future_tactile_mask[:] = False
    targets.future_tactile[:] = float("nan")
    targets.action_mask[:] = False
    targets.expert_action[:] = float("nan")
    metrics = model.compute_loss(obs, targets)
    assert metrics["loss"].item() == 0
    metrics["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    assert metrics["tactile_count/0.1s"] == 0


def test_masked_future_labels_do_not_change_training(config):
    model = make_model(config).eval()
    obs, targets = make_batch(config)
    targets.future_tactile_mask[:, 1] = False
    first = model.compute_loss(obs, targets, generator=torch.Generator().manual_seed(7))["loss"]
    targets.future_tactile[:, 1] = float("nan")
    second = model.compute_loss(obs, targets, generator=torch.Generator().manual_seed(7))["loss"]
    assert torch.equal(first, second)


def test_predictor_pretraining_and_event_zero_initialization(config):
    model = make_model(config)
    obs, target = make_batch(config)
    assert model.event_correction(obs)["delta_normalized"].count_nonzero() == 0
    model.configure_stage("predictor")
    loss = model.compute_loss(obs, target)["loss"]
    loss.backward()
    assert model.tactile_predictor.predictor[-1][-1].weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in model.diffusion.parameters())


def test_target_loss_reaches_predictor_without_diffusion_loss(config):
    model = make_model(config)
    obs, target = make_batch(config)
    target.action_mask[:] = False
    values = model.compute_loss(obs, target)
    values["loss"].backward()
    assert values["diffusion_loss"] == 0
    assert model.tactile_predictor.predictor[-1][-1].weight.grad.abs().sum() > 0


def test_fixed_anchor_bridge():
    from placement_future_dp_mlp.geometry import tcp_delta_between
    from predictive_vt.replay import absolute_tcp_targets

    anchor = np.array([0.2, -0.1, 0.3, 0.2, -0.4, 0.7])
    actions = np.array([[0.01, 0, 0, 0.01, 0.02, 0], [0.02, 0, 0, 0.02, 0.01, 0]])
    absolute = absolute_tcp_targets(anchor, actions)
    recovered = np.stack([tcp_delta_between(anchor, pose) for pose in absolute])
    np.testing.assert_allclose(recovered, actions, atol=1e-10)


@pytest.mark.parametrize("ablation", ["A", "B", "C", "D"])
def test_ablation(config, ablation):
    config = replace(config, use_predicted_tactile=ablation in "CD", use_event=ablation in "BD")
    model = make_model(config)
    obs, targets = make_batch(config)
    output = model.predict_action(obs)
    assert ("predicted_tactile_tokens" in output) == (ablation in "CD")
    condition, _ = model.condition(obs)
    assert condition.shape[1] == 2 * config.vision_grid**2 + 1 + (2 if ablation in "CD" else 0)
    assert torch.isfinite(model.compute_loss(obs, targets)["loss"])


def test_ddim_matches_oracle_clean_action(config):
    model = make_model(config)
    condition = torch.randn(2, 3, config.d_model)
    clean = torch.randn(2, 6, 6)

    def oracle(noisy, timestep, condition):
        alpha = model.diffusion.alpha_bar[timestep, None, None]
        return (noisy - alpha.sqrt() * clean) / (1 - alpha).sqrt()

    model.diffusion.forward = oracle
    assert torch.allclose(model.diffusion.sample(condition), clean, atol=1e-5)


def test_fixed_target_preserves_finger_and_sign(config):
    model = make_model(config)
    maps = torch.zeros(1, 1, 2, 2, 8, 8)
    maps[:, :, 0, 0] = -2
    maps[:, :, 1, 1] = 3
    tokens = model.target_encoder(maps).reshape(1, 1, 2, 2, 2, 2)
    assert (tokens[:, :, 0, 0] == -2).all()
    assert (tokens[:, :, 1, 1] == 3).all()


def test_multicamera_identity(config):
    config = replace(config, camera_names=("front", "side"))
    model = make_model(config)
    obs, _ = make_batch(config)
    obs.rgb = torch.randn(2, 2, 2, 3, 16, 16)
    condition, _ = model.condition(obs)
    assert condition.shape == (2, 2 * 2 * 4 + 2 + 1, 16)


def test_alignment_ns_and_episode_boundary():
    base = 1_700_000_000_000_000_000
    times = base + np.array([0, 49, 99, 149, 199], dtype=np.int64) * 1_000_000
    ids, mask = align_future_tactile(times, base, np.array([50, 100, 200]) * 1_000_000, 2_000_000)
    assert ids.tolist() == [1, 2, 4]
    assert mask.tolist() == [True, True, False]
    _, mask = align_future_tactile(times, base, np.array([1, 10]) * 1_000_000, 20_000_000)
    assert not mask.any()  # 当前时刻的触觉不能充当未来标签。


def test_checkpoint_roundtrip_and_nonoverwrite(config, tmp_path):
    model = make_model(config).eval()
    obs, _ = make_batch(config)
    noise = torch.randn(2, 6, 6)
    path = tmp_path / "model.pt"
    save_checkpoint(
        path, model, statistics=statistics(config), metadata={"sensor": "Daimon"}, step=1
    )
    loaded, saved = load_checkpoint(path)
    assert saved["config"]["action_hz"] == 20
    assert torch.equal(
        model.predict_action(obs, initial_noise=noise)["final_action"],
        loaded.predict_action(obs, initial_noise=noise)["final_action"],
    )
    with pytest.raises(FileExistsError):
        save_checkpoint(path, model, statistics=statistics(config), metadata={}, step=2)


def make_cache(path, config):
    path.mkdir()
    episodes = [
        {"id": split, "split": split, "outcome": 1} for split in ("train", "validation", "test")
    ]
    manifest = {
        "stats": statistics(config),
        "data_config": {
            "rgb_frames": 2,
            "state_steps": 2,
            "tactile_steps": config.tactile_history_steps,
            "horizon": config.horizon,
            "action_hz": 20.0,
            "vision_hz": 20.0,
            "tactile_hz": 20.0,
        },
        "deployment": {
            "action_convention": config.action_convention,
            "tactile_pairing": "advance_both_v1",
            "state_fusion": "causal_event_hold_v1",
        },
        "episodes": episodes,
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    rng = np.random.default_rng(3)
    times = np.arange(41, dtype=np.int64) * 50_000_000
    for episode in episodes:
        directory = path / episode["id"]
        directory.mkdir()
        arrays = {
            "rgb": rng.integers(0, 255, (41, 3, 16, 16), dtype=np.uint8),
            "shear": rng.normal(size=(41, 2, 2, 16, 16)).astype(np.float32),
            "state": rng.normal(size=(41, 7)).astype(np.float32),
            "action": rng.normal(size=(41, config.horizon, 6)).astype(np.float32),
            "action_valid": np.ones((41, config.horizon), dtype=bool),
            "starts": np.array([10, 11]),
            **{name: times for name in ("rgb_ns", "tactile_ns", "state_ns", "query_ns")},
        }
        for name, value in arrays.items():
            np.save(directory / f"{name}.npy", value)
    return path


def test_cache_timestamp_labels_and_episode_split(config, tmp_path):
    path = make_cache(tmp_path / "cache", config)
    dataset = NativeCacheDataset(path, config)
    obs, targets = dataset[0]
    assert targets.future_tactile_mask.all()
    raw = np.load(path / "train" / "shear.npy")
    assert torch.equal(targets.future_tactile[0], torch.from_numpy(raw[12]))
    assert torch.equal(obs.tactile_history[-1], torch.from_numpy(raw[10]))
    assert all(name == "train" for name, _ in dataset.items)
    obs, targets = collate_batch([dataset[0], dataset[1]])
    assert torch.isfinite(make_model(config).compute_loss(obs, targets)["loss"])
    dataset.close()
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["episodes"].append({"id": "train", "split": "test"})
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="unique"):
        NativeCacheDataset(path, config)


def test_reject_old_frequency_and_wrong_action_convention(config, tmp_path):
    path = make_cache(tmp_path / "cache", config)
    manifest = json.loads((path / "manifest.json").read_text())
    manifest["data_config"]["vision_hz"] = 5
    (path / "manifest.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="acquisition"):
        NativeCacheDataset(path, config)
    with pytest.raises(ValueError, match="convention"):
        replace(config, action_convention="joint_positions")
    with pytest.raises(ValueError, match="must match"):
        replace(config, action_hz=30)


def test_training_and_replay_cli(config, tmp_path):
    cache = make_cache(tmp_path / "cache", config)
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(asdict(config)))
    common = ["--cache", str(cache), "--steps", "2", "--batch-size", "2", "--validate-every", "2"]
    stage1, stage2 = tmp_path / "stage1", tmp_path / "stage2"

    def run(module, arguments):
        result = subprocess.run(
            [sys.executable, "-m", module, *arguments], capture_output=True, text=True, timeout=90
        )
        assert result.returncode == 0, result.stdout + result.stderr

    run("predictive_vt.train", [*common, "--config", str(config_path), "--output", str(stage1)])
    checkpoint = stage1 / "diffusion_000002.pt"
    run(
        "predictive_vt.train",
        [
            *common,
            "--stage",
            "event_imitation",
            "--checkpoint",
            str(checkpoint),
            "--output",
            str(stage2),
        ],
    )
    replay = tmp_path / "replay"
    run(
        "predictive_vt.replay",
        [
            "--checkpoint",
            str(stage2 / "event_000002.pt"),
            "--cache",
            str(cache),
            "--output",
            str(replay),
        ],
    )
    assert len(list((replay / "test").glob("*.npz"))) == 2
    model1, _ = load_checkpoint(checkpoint)
    model2, _ = load_checkpoint(stage2 / "event_000002.pt")
    assert all(
        torch.equal(value, model2.state_dict()[key])
        for key, value in model1.state_dict().items()
        if not key.startswith("event.")
    )
