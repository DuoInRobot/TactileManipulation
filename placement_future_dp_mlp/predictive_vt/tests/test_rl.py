"""RL 数学、冻结边界、执行归因及真机协议的离线测试。"""

import json
import subprocess
import sys
import time
from dataclasses import replace

import numpy as np
import pytest
import torch
from predictive_vt import PolicyConfig, PredictiveVTPolicy
from predictive_vt.checkpoint import save_checkpoint
from predictive_vt.rl import EventRLPolicy, HardwareConfig, ReplayBuffer, RLConfig, SACLearner
from predictive_vt.rl.checkpoint import load_rl_checkpoint, save_rl_checkpoint
from predictive_vt.rl.environment import ExecutionReceipt, RealRobotEnv, RewardConfig
from predictive_vt.rl.mock import MockRobotEnv
from predictive_vt.rl.runtime import Collector, train_online

torch.set_num_threads(1)


@pytest.fixture
def setup():
    torch.manual_seed(7)
    pc = PolicyConfig(
        d_model=16,
        heads=2,
        layers=1,
        tactile_history_steps=3,
        vision_grid=2,
        horizon=6,
        event_prefix=2,
        train_diffusion_steps=4,
        inference_steps=2,
    )
    rc = RLConfig(
        hidden_dim=16,
        tactile_features=4,
        tactile_size=4,
        batch_size=3,
        learning_starts=3,
        replay_capacity=16,
        sync_every_updates=2,
    )
    base = PredictiveVTPolicy(
        pc, action_center=torch.ones(6) * 0.001, action_scale=torch.ones(6) * 0.01
    )
    policy = EventRLPolicy(base, rc)
    env = MockRobotEnv(pc, episode_steps=4)
    replay = ReplayBuffer(rc.replay_capacity)
    learner = SACLearner(pc, rc, actor_state=policy.actor.state_dict())
    yield policy, env, replay, learner
    if hasattr(policy, "_controller"):
        policy._controller.close()


def fill(policy, env, replay, count=4):
    collector = Collector(policy, env, replay)
    for _ in range(count):
        collector.step()
    return collector


def statistics(policy):
    return {
        "source_split": "train",
        "state": {"center": [0.0] * 7, "scale": [1.0] * 7},
        "action": {
            "center": policy.base.action_center.tolist(),
            "scale": policy.base.action_scale.tolist(),
        },
        "shear": {"mean": [[0.0, 0.0], [0.0, 0.0]], "std": [[1.0, 1.0], [1.0, 1.0]]},
    }


def test_single_step_zero_initialization_and_legacy_not_called(setup, monkeypatch):
    policy, env, _, _ = setup
    monkeypatch.setattr(
        policy.base.event, "forward", lambda *a, **kw: pytest.fail("Legacy Event called")
    )
    obs = env.reset().observation
    result = policy.predict_action(obs)
    assert result["delta_action"].shape == (1, 6)
    assert result["delta_action"].count_nonzero() == 0
    assert torch.equal(result["base_plan"], result["final_plan"])
    with torch.no_grad():
        policy.actor.mean.bias.fill_(20)
    result = policy.predict_action(obs)
    assert torch.equal(result["base_plan"][:, 1:], result["final_plan"][:, 1:])
    assert result["delta_action"][..., :3].norm() <= policy.config.max_translation_m + 1e-8
    assert result["delta_action"][..., 3:].norm() <= policy.config.max_rotation_rad + 1e-8
    assert torch.allclose(
        result["action"] - result["base_action"], result["delta_action"], atol=1e-8
    )


@pytest.mark.parametrize("problem", ["missing", "nan", "future", "stale", "mask", "unordered"])
def test_bad_tactile_zero_residual_and_entropy(setup, problem):
    policy, env, _, _ = setup
    obs = env.reset().observation
    if problem == "missing":
        obs.tactile_history = None
    elif problem == "nan":
        obs.tactile_history.fill_(float("nan"))
    elif problem == "future":
        obs.tactile_times[:, -1] = 0.1
    elif problem == "stale":
        obs.tactile_times -= 1
    elif problem == "mask":
        obs.tactile_mask = torch.zeros_like(obs.tactile_times, dtype=torch.bool)
    else:
        obs.tactile_times[:, 0] = 0
    with torch.no_grad():
        policy.actor.mean.bias.fill_(1)
    result = policy.predict_action(obs, deterministic=False)
    assert result["delta_action"].count_nonzero() == 0
    assert result["log_prob"].count_nonzero() == 0
    assert torch.equal(result["base_plan"], result["final_plan"])


def test_actor_reads_base_state_and_tactile(setup):
    policy, env, _, _ = setup
    state = policy.prepare(env.reset().observation).state
    state.base_action.requires_grad_()
    state.proprio.requires_grad_()
    state.tactile.requires_grad_()
    with torch.no_grad():
        policy.actor.mean.weight.normal_(0, 0.2)
    action, log_prob = policy.actor.sample(state, generator=torch.Generator().manual_seed(2))
    (action.sum() + 0.01 * log_prob.sum()).backward()
    for value in (state.base_action, state.proprio, state.tactile):
        assert (
            value.grad is not None
            and torch.isfinite(value.grad).all()
            and value.grad.abs().sum() > 0
        )


def test_tanh_log_probability_is_finite_at_saturation(setup):
    policy, env, _, _ = setup
    state = policy.prepare(env.reset().observation).state
    with torch.no_grad():
        policy.actor.mean.bias.fill_(100)
    action, log_prob = policy.actor.sample(state)
    assert torch.isfinite(log_prob).all()
    assert (action.abs() <= 1).all()
    log_prob.sum().backward()
    assert torch.isfinite(policy.actor.mean.bias.grad).all()


def test_sac_updates_actor_critic_temperature_target_but_not_dp(setup):
    policy, env, replay, learner = setup
    fill(policy, env, replay)
    base_before = {k: v.clone() for k, v in policy.base.state_dict().items()}
    actor_before = {k: v.clone() for k, v in learner.actor.state_dict().items()}
    target_before = {k: v.clone() for k, v in learner.target_critic.state_dict().items()}
    alpha_before = learner.log_alpha.detach().clone()
    metrics = learner.update(replay.sample(3))
    assert all(np.isfinite(value) for value in metrics.values())
    assert any(not torch.equal(v, learner.actor.state_dict()[k]) for k, v in actor_before.items())
    assert not torch.equal(alpha_before, learner.log_alpha)
    for key, old in target_before.items():
        expected = old.lerp(learner.critic.state_dict()[key], learner.config.tau)
        assert torch.allclose(learner.target_critic.state_dict()[key], expected)
    policy.train()
    assert not policy.base.training
    assert all(not p.requires_grad and p.grad is None for p in policy.base.parameters())
    assert all(
        torch.equal(value, policy.base.state_dict()[key]) for key, value in base_before.items()
    )
    assert all(not p.requires_grad and p.grad is None for p in learner.target_critic.parameters())


def test_bellman_target_terminal_and_timeout(setup, monkeypatch):
    policy, env, replay, learner = setup
    fill(policy, env, replay)
    batch = replay.sample(3)
    batch.reward = torch.tensor([1.0, 2.0, 3.0])
    batch.bootstrap = torch.tensor([0.0, 1.0, 1.0])
    monkeypatch.setattr(
        learner.actor, "sample", lambda state, **kwargs: (torch.zeros(3, 6), torch.ones(3) * 2)
    )
    monkeypatch.setattr(
        learner.target_critic,
        "forward",
        lambda state, action: (torch.ones(3) * 4, torch.ones(3) * 5),
    )
    expected = batch.reward + learner.config.gamma * batch.bootstrap * (
        4 - learner.alpha.detach() * 2
    )
    assert torch.allclose(learner.td_target(batch), expected)
    assert learner.td_target(batch)[0] == 1


def test_replay_owns_data_and_samples_executed_action(setup):
    policy, env, replay, _ = setup
    fill(policy, env, replay, 1)
    from predictive_vt.rl.replay_buffer import Transition

    item = Transition.from_payload(replay.state_dict()["items"][0])
    item.executed_unit_action.fill_(0.3)
    item.proposed_unit_action.fill_(0.1)
    buffer = ReplayBuffer(2)
    buffer.append(item)
    item.executed_unit_action.fill_(0.9)
    assert torch.allclose(buffer.sample(4).action, torch.full((4, 6), 0.3))
    for reward in (1.0, 2.0, 3.0):
        item.reward = reward
        buffer.append(item)
    assert len(buffer) == 2 and buffer.total_added == 4
    assert set(buffer.sample(100).reward.tolist()) == {2.0, 3.0}
    saved = buffer.state_dict()
    other = ReplayBuffer(2)
    other.load_state_dict(saved)
    assert torch.equal(buffer.sample(8).reward, other.sample(8).reward)


def test_intervention_relabel_and_out_of_domain_exclusion(setup, monkeypatch):
    policy, env, replay, _ = setup
    original = env.step

    def intervene(action, **kwargs):
        result = original(action, **kwargs)
        result.executed_action = result.executed_action + 1  # 明显超出 residual envelope
        result.intervention = True
        return result

    monkeypatch.setattr(env, "step", intervene)
    collector = fill(policy, env, replay, 1)
    assert len(replay) == 1 and replay.eligible_count == 0
    item = replay.state_dict()["items"][0]
    expected = (item["executed_action"] - item["base_action"]) / policy.actor.physical_limits.cpu()
    assert torch.allclose(item["executed_unit_action"], expected)
    assert item["intervention"] and not item["eligible"]
    with pytest.raises(ValueError, match="trainable"):
        replay.sample(1)
    assert collector.steps == 1


def test_next_nominal_action_is_reused_and_timeout_not_reset_state(setup):
    policy, env, replay, _ = setup
    collector = fill(policy, env, replay, 4)
    items = replay.state_dict()["items"]
    for previous, following in zip(items, items[1:]):
        assert torch.equal(previous["next_state"]["base_action"], following["state"]["base_action"])
    assert items[-1]["terminated"] or items[-1]["truncated"]
    if items[-1]["truncated"]:
        assert items[-1]["bootstrap"]
    old_episode = items[-1]["episode_id"]
    collector.step()
    assert replay.state_dict()["items"][-1]["episode_id"] != old_episode


def test_online_loop_and_frozen_dp(setup):
    policy, env, replay, learner = setup
    before = {k: v.clone() for k, v in policy.base.state_dict().items()}
    records = train_online(Collector(policy, env, replay), learner, 7)
    assert len(records) == len(replay) == 7
    assert 1 <= learner.updates <= 5
    assert policy.actor_version == learner.updates
    assert env.stopped
    assert all(torch.equal(value, policy.base.state_dict()[key]) for key, value in before.items())


def test_collector_stops_on_environment_exception(setup, monkeypatch):
    policy, env, replay, learner = setup

    def fail(*args, **kwargs):
        raise TimeoutError("fake communication timeout")

    monkeypatch.setattr(env, "step", fail)
    with pytest.raises(TimeoutError):
        train_online(Collector(policy, env, replay), learner, 1)
    assert env.stopped and len(replay) == 0


def test_resume_reproduces_next_update_and_replay_rng(setup, tmp_path):
    policy, env, replay, learner = setup
    collector = fill(policy, env, replay)
    learner.update(replay.sample(3))
    path = tmp_path / "rl.pt"
    save_rl_checkpoint(
        path,
        policy,
        learner,
        replay,
        statistics=statistics(policy),
        metadata={"robot_connected": False},
        collector_rng=collector.generator.get_state(),
    )
    restored, learner2, replay2, saved = load_rl_checkpoint(path)
    first, second = replay.sample(3), replay2.sample(3)
    assert torch.equal(first.action, second.action)
    metrics1, metrics2 = learner.update(first), learner2.update(second)
    assert metrics1 == metrics2
    assert all(
        torch.equal(value, learner2.actor.state_dict()[key])
        for key, value in learner.actor.state_dict().items()
    )
    assert torch.equal(saved["collector_rng"], collector.generator.get_state())
    assert not restored.hardware_ready
    deployed, no_learner, no_replay, _ = load_rl_checkpoint(path, training=False)
    assert no_learner is None and no_replay is None
    assert deployed.runtime_config == policy.runtime_config
    with pytest.raises(FileExistsError):
        save_rl_checkpoint(
            path, policy, learner, replay, statistics=statistics(policy), metadata={}
        )


def test_checkpoint_can_preserve_only_excluded_transitions(setup, tmp_path):
    from predictive_vt.rl.replay_buffer import Transition

    policy, env, replay, learner = setup
    fill(policy, env, replay, 1)
    data = replay.state_dict()
    item = Transition.from_payload(data["items"][0])
    item.eligible = False
    empty = ReplayBuffer(policy.config.replay_capacity)
    empty.append(item)
    path = tmp_path / "excluded.pt"
    save_rl_checkpoint(path, policy, learner, empty, statistics=statistics(policy), metadata={})
    _, _, loaded, _ = load_rl_checkpoint(path)
    assert len(loaded) == 1 and loaded.eligible_count == 0


def test_pretrained_factory_accepts_diffusion_only(setup, tmp_path):
    policy, _, _, _ = setup
    path = tmp_path / "base.pt"
    save_checkpoint(path, policy.base, statistics=statistics(policy), metadata={}, step=1)
    loaded, _ = EventRLPolicy.from_base_checkpoint(path, policy.config)
    assert loaded.hardware_ready and loaded.normalization_id


class FakeClock:
    def __init__(self):
        self.time = 100.0

    def __call__(self):
        return self.time


class FakeBackend:
    """只在内存中确认目标；不存在设备/网络调用。"""

    def __init__(self, pc, clock):
        self.mock, self.clock = MockRobotEnv(pc), clock
        self.stops, self.sends = [], []
        self.receipt_offset = np.zeros(6)
        self.late = False
        self.bad_sequence = False
        self.success = False
        self.timeout = False

    def reset(self):
        self.frame = self.mock.reset()
        self.frame.tcp_anchor = np.array([0.0, 0.0, 0.0, 0.0, 0.0, np.pi / 2])
        self.frame.captured_monotonic_s = self.clock()
        self.frame.normalization_id = "test-normalization"
        return self.frame

    def execute_tcp_target(self, target, *, observation_sequence, deadline_monotonic_s):
        self.sends.append(target.copy())
        self.clock.time += 0.1 if self.late else 0.005
        return ExecutionReceipt(
            target + self.receipt_offset,
            observation_sequence + int(self.bad_sequence),
            self.clock(),
            intervention=bool(np.any(self.receipt_offset)),
        )

    def observe(self):
        self.clock.time += 0.045
        self.frame = replace(
            self.frame,
            sequence=self.frame.sequence + 1,
            captured_monotonic_s=self.clock(),
            success=self.success,
            timed_out=self.timeout,
        )
        return self.frame

    def stop(self, reason):
        self.stops.append(reason)


def hardware_config(**changes):
    return replace(
        HardwareConfig(
            enabled=True,
            backend_name="in-memory-test",
            endpoint="none",
            robot_base_frame="test-base",
            tcp_frame="test-tcp",
            shear_units="test",
            shear_axis_convention="test",
            normalization_id="test-normalization",
            success_definition="manual-test",
            reset_strategy="manual-test",
            intervention_source="test",
            max_observation_age_s=0.1,
            acknowledgement_timeout_s=0.04,
            workspace_min_m=(-1.0, -1.0, -1.0),
            workspace_max_m=(1.0, 1.0, 1.0),
            max_command_translation_m=0.1,
            max_command_rotation_rad=0.2,
            validated_residual_translation_m=0.005,
            validated_residual_rotation_rad=0.05,
        ),
        **changes,
    )


def real_interface(setup, **changes):
    policy = setup[0]
    clock = FakeClock()
    backend = FakeBackend(policy.base.config, clock)
    env = RealRobotEnv(
        backend, hardware_config(**changes), normalization_id="test-normalization", clock=clock
    )
    return env, backend, clock


def test_hardware_disabled_and_unknown_fields_rejected(setup):
    with pytest.raises(ValueError, match="disabled"):
        RealRobotEnv(None, HardwareConfig(), normalization_id="unknown")
    with pytest.raises(ValueError, match="Unresolved"):
        RealRobotEnv(None, HardwareConfig(enabled=True), normalization_id="unknown")
    env, _, _ = real_interface(setup)
    with pytest.raises(ValueError, match="Random/mock"):
        Collector(setup[0], env, setup[2])


def test_hardware_interface_anchor_and_acknowledged_intervention(setup):
    env, backend, _ = real_interface(setup)
    env.reset()
    backend.receipt_offset[0] = 0.002
    result = env.step(np.array([0.001, 0, 0, 0, 0, 0]))
    np.testing.assert_allclose(backend.sends[0][:3], [0, 0.001, 0], atol=1e-8)
    np.testing.assert_allclose(result.executed_action[:3], [0.001, -0.002, 0], atol=1e-8)
    assert result.intervention and result.safety_modified and result.bootstrap
    assert result.observation_wait_s == pytest.approx(0.045)
    assert result.command_latency_s == pytest.approx(0.005)


@pytest.mark.parametrize(
    "fault", ["stale", "command_bound", "workspace", "late", "sequence", "deadline"]
)
def test_hardware_faults_stop_and_do_not_fabricate_transitions(setup, fault):
    env, backend, clock = real_interface(setup)
    env.reset()
    action = np.array([0.001, 0.0, 0.0, 0.0, 0.0, 0.0])
    kwargs = {}
    if fault == "stale":
        clock.time += 1
    elif fault == "command_bound":
        action[0] = 1
    elif fault == "workspace":
        env.current.tcp_anchor[0] = 2
    elif fault == "late":
        backend.late = True
    elif fault == "sequence":
        backend.bad_sequence = True
    else:
        kwargs["deadline_monotonic_s"] = clock() - 1
    with pytest.raises((ValueError, TimeoutError)):
        env.step(action, **kwargs)
    assert backend.stops and env.needs_reset
    if fault in ("stale", "command_bound", "workspace", "deadline"):
        assert not backend.sends


@pytest.mark.parametrize("terminal", [True, False])
def test_hardware_terminal_and_timeout(setup, terminal):
    env, backend, _ = real_interface(setup)
    env.reset()
    backend.success, backend.timeout = terminal, not terminal
    result = env.step(np.zeros(6))
    assert result.terminated == terminal and result.truncated != terminal
    assert result.bootstrap != terminal
    assert env.needs_reset and backend.stops


def test_reward_rejects_conflicting_labels(setup):
    frame = setup[1].reset()
    frame.success = frame.failure = True
    with pytest.raises(ValueError):
        RewardConfig().evaluate(frame, 0.05)


def test_hardware_protocol_paces_on_sensor_frames_without_connecting_robot(setup):
    from predictive_vt.rl.runtime import run_control

    policy = setup[0]

    class Backend:
        def reset(self):
            self.frame = MockRobotEnv(policy.base.config).reset()
            self.frame.captured_monotonic_s = time.monotonic()
            self.frame.normalization_id = "test-normalization"
            self.target = np.zeros(6)
            return self.frame

        def observe(self):
            time.sleep(max(0.0, self.frame.captured_monotonic_s + 0.05 - time.monotonic()))
            self.frame = replace(
                self.frame,
                sequence=self.frame.sequence + 1,
                captured_monotonic_s=time.monotonic(),
                tcp_anchor=self.target.copy(),
            )
            return self.frame

        def execute_tcp_target(self, target, *, observation_sequence, deadline_monotonic_s):
            assert time.monotonic() < deadline_monotonic_s
            self.target = target
            return ExecutionReceipt(target, observation_sequence, time.monotonic())

        def stop(self, reason):
            pass

    policy.hardware_ready = True
    policy.normalization_id = "test-normalization"
    env = RealRobotEnv(Backend(), hardware_config(), normalization_id="test-normalization")
    records = run_control(Collector(policy, env, None), 3)
    assert len(records) == 3 and all(r["command_latency_ms"] < 50 for r in records)
    assert all(r["observation_wait_ms"] > 0 and not r["deadline_missed"] for r in records)
    assert env.needs_reset


def test_rl_cli_smoke_resume_and_offline_updates(tmp_path):
    def run(arguments):
        result = subprocess.run(
            [sys.executable, "-m", "predictive_vt.train_rl", *arguments],
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(result.stdout)

    first = tmp_path / "first"
    report = run(["--smoke", "--steps", "6", "--episode-steps", "3", "--output", str(first)])
    initial_updates = report["learner_updates"]
    assert initial_updates >= 1 and not report["robot_connected"]
    second = tmp_path / "second"
    report = run(
        ["--resume", str(first / "event_rl.pt"), "--offline-updates", "2", "--output", str(second)]
    )
    assert report["learner_updates"] == initial_updates + 2 and report["transitions"] == 6
    third = tmp_path / "third"
    report = run(
        [
            "--resume",
            str(second / "event_rl.pt"),
            "--steps",
            "2",
            "--async-learner",
            "--output",
            str(third),
        ]
    )
    assert report["learner_updates"] >= initial_updates + 2 and report["transitions"] == 8
