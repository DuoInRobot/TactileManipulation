"""验证异步时序、锚点重定位、缓存失效、后台限速和部署复用。"""

import json
import subprocess
import sys
import threading
import time
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from placement_future_dp_mlp.geometry import apply_tcp_delta
from predictive_vt import PolicyConfig, PredictiveVTPolicy
from predictive_vt.rl import EventRLPolicy, ReplayBuffer, RLConfig, RuntimeConfig, SACLearner
from predictive_vt.rl.mock import MockRobotEnv
from predictive_vt.rl.planner import (
    AsyncController,
    AsyncPlanner,
    CachedPlan,
    ComputeGate,
    PlanQueue,
)
from predictive_vt.rl.runtime import AsyncLearner, Collector, run_control, train_online

torch.set_num_threads(1)


def make_policy():
    pc = PolicyConfig(
        d_model=16, heads=2, layers=1, vision_grid=2, train_diffusion_steps=4, inference_steps=2
    )
    rc = RLConfig(
        hidden_dim=16,
        tactile_features=4,
        tactile_size=4,
        batch_size=4,
        learning_starts=4,
        replay_capacity=64,
        sync_every_updates=2,
    )
    return EventRLPolicy(
        PredictiveVTPolicy(pc, action_center=torch.zeros(6), action_scale=torch.ones(6) * 0.01), rc
    )


def make_frame():
    return MockRobotEnv(PolicyConfig()).reset()


def make_plan(frame, version=1, shift=0):
    targets = np.zeros((16, 6))
    targets[:, 0] = np.arange(16) * 0.01 + shift
    return CachedPlan(
        targets,
        torch.zeros(1, 128),
        frame.captured_monotonic_s,
        frame.episode_id,
        frame.sequence,
        version,
    )


def test_queue_skips_elapsed_slots_and_rebases_rotated_current_anchor():
    source = make_frame()
    plan = make_plan(source)
    frame = replace(
        source,
        sequence=source.sequence + 2,
        captured_monotonic_s=source.captured_monotonic_s + 0.1,
        tcp_anchor=np.array([0.005, 0, 0, 0, 0, np.pi / 2]),
    )
    queue = PlanQueue(RuntimeConfig(), 16)
    physical, mask, index = queue.select(frame, plan)
    assert index == 2 and mask.sum() == 14
    np.testing.assert_allclose(
        apply_tcp_delta(frame.tcp_anchor, physical[0, 0].numpy()), plan.targets[2], atol=1e-7
    )
    # 下一步使用原绝对目标，不累计上一条预测增量。
    following = replace(
        frame, sequence=frame.sequence + 1, captured_monotonic_s=frame.captured_monotonic_s + 0.05
    )
    physical2, _, index2 = queue.select(following, None)
    assert index2 == 3
    np.testing.assert_allclose(
        apply_tcp_delta(following.tcp_anchor, physical2[0, 0].numpy()), plan.targets[3], atol=1e-7
    )


@pytest.mark.parametrize("fault", ["expired", "episode", "future", "exhausted"])
def test_invalid_cache_never_repeats_last_command(fault):
    frame = make_frame()
    plan = make_plan(frame)
    if fault == "expired":
        frame = replace(frame, captured_monotonic_s=frame.captured_monotonic_s + 0.65)
    elif fault == "episode":
        frame = replace(frame, episode_id="another")
    elif fault == "future":
        plan = replace(plan, source_time=plan.source_time + 0.05)
    else:
        frame = replace(frame, captured_monotonic_s=frame.captured_monotonic_s + 0.85)
    with pytest.raises(TimeoutError, match="cache"):
        PlanQueue(RuntimeConfig(), 16).select(frame, plan)


def test_switch_blends_aligned_absolute_targets_and_keeps_four_step_chunk():
    frame = make_frame()
    queue = PlanQueue(RuntimeConfig(), 16)
    old, new = make_plan(frame), make_plan(frame, 2, 0.03)
    for _ in range(4):
        queue.select(frame, old if queue.active is None else new)
        assert queue.active.version == 1
    physical, _, _ = queue.select(frame, new)
    assert queue.active.version == 2
    assert physical[0, 0, 0] == pytest.approx(0.01)
    assert physical[0, 1, 0] == pytest.approx(0.03)
    assert physical[0, 2, 0] == pytest.approx(0.05)


def test_slow_planner_does_not_block_feedback_and_latest_tactile_is_used(monkeypatch):
    policy = make_policy()
    frame = MockRobotEnv(policy.base.config).reset()
    controller = AsyncController(policy, RuntimeConfig())
    blocked, release = threading.Event(), threading.Event()
    original = policy.generate_plan
    try:
        controller.reset(frame)
        first = controller.prepare(frame)

        def slow(obs):
            blocked.set()
            assert release.wait(3)
            return original(obs)

        monkeypatch.setattr(policy, "generate_plan", slow)
        frame = replace(
            frame,
            sequence=frame.sequence + 4,
            captured_monotonic_s=frame.captured_monotonic_s + 0.2,
        )
        frame.observation.tactile_history = torch.ones_like(frame.observation.tactile_history)
        decision = controller.prepare(frame)
        assert blocked.wait(1)
        assert decision.state.plan_meta[0, 0] == pytest.approx(0.2)
        assert decision.state.tactile.mean() == 1
        assert not torch.equal(first.state.tactile, decision.state.tactile)
        assert controller.queue.active.version == 1
    finally:
        release.set()
        controller.close()


def test_planner_owns_input_and_discards_inflight_previous_episode(monkeypatch):
    policy = make_policy()
    first = MockRobotEnv(policy.base.config).reset()
    second = replace(first, episode_id="new-episode")
    entered, release = threading.Event(), threading.Event()
    seen = []
    original = policy.generate_plan

    def delayed(obs):
        if not seen:
            seen.append(obs)
            entered.set()
            assert release.wait(3)
        return original(obs)

    monkeypatch.setattr(policy, "generate_plan", delayed)
    worker = AsyncPlanner(policy, RuntimeConfig())
    try:
        worker.request(first, reset=True)
        assert entered.wait(1)
        expected = seen[0].rgb.clone()
        first.observation.rgb.fill_(17)
        assert torch.equal(seen[0].rgb, expected)
        worker.request(second, reset=True)
        release.set()
        assert worker.wait_initial().episode_id == "new-episode"
        assert worker.completed == 2
    finally:
        release.set()
        worker.close()


def test_worker_failure_is_propagated(monkeypatch):
    policy = make_policy()

    def fail(obs):
        raise ValueError("injected")

    monkeypatch.setattr(policy, "generate_plan", fail)
    worker = AsyncPlanner(policy, RuntimeConfig())
    worker.request(MockRobotEnv(policy.base.config).reset(), reset=True)
    with pytest.raises(RuntimeError, match="planner failed"):
        worker.wait_initial()
    with pytest.raises(RuntimeError, match="planner failed"):
        worker.close()


@pytest.mark.parametrize("rate", [5.0, 10.0])
def test_learner_wall_clock_rate_has_no_per_step_credit_backlog(rate):
    class Learner:
        config = SimpleNamespace(learning_starts=1, batch_size=1, sync_every_updates=1)
        device = torch.device("cpu")
        updates = 0
        starts = []

        def actor_snapshot(self):
            return self.updates, {}

        def update(self, batch):
            self.starts.append(time.monotonic())
            self.updates += 1
            return {"updates": self.updates}

    learner = Learner()
    replay = SimpleNamespace(eligible_count=1, sample=lambda n: None)
    worker = AsyncLearner(learner, replay, RuntimeConfig(learner_hz=rate))
    worker.start()
    started = time.monotonic()
    for _ in range(1000):
        worker.request_updates()
    time.sleep(0.46)
    worker.close()
    assert 2 <= learner.updates <= int((time.monotonic() - started) * rate) + 1
    assert all(b - a >= 1 / rate - 0.005 for a, b in zip(learner.starts, learner.starts[1:]))
    assert worker.latest()[0] == learner.updates


def test_full_online_loop_reuses_next_state_and_freezes_dp():
    policy = make_policy()
    base = {k: v.clone() for k, v in policy.base.state_dict().items()}
    replay = ReplayBuffer(64)
    learner = SACLearner(policy.base.config, policy.config, actor_state=policy.actor.state_dict())
    collector = Collector(policy, MockRobotEnv(policy.base.config, episode_steps=40), replay)
    records = train_online(collector, learner, 20)
    assert len(records) == len(replay) == 20
    assert 1 <= learner.updates <= 10
    assert len({r["plan_version"] for r in records}) < 10
    items = replay.state_dict()["items"]
    for before, after in zip(items, items[1:]):
        for key in before["next_state"]:
            assert torch.equal(before["next_state"][key], after["state"][key])
    assert any(item["state"]["plan_meta"][0, 0] > 0 for item in items)
    assert all(torch.equal(v, policy.base.state_dict()[k]) for k, v in base.items())
    assert not policy._controller.planner.thread.is_alive()


def test_deployment_uses_same_cache_without_learning():
    policy = make_policy()
    collector = Collector(policy, MockRobotEnv(policy.base.config), None)
    before = {k: v.clone() for k, v in policy.actor.state_dict().items()}
    records = run_control(collector, 8)
    assert len(records) == 8 and all(r["policy_version"] == 0 for r in records)
    assert all(torch.equal(v, policy.actor.state_dict()[k]) for k, v in before.items())
    assert max(r["plan_index"] for r in records) > 0


def test_runtime_frequency_validation():
    with pytest.raises(ValueError):
        RuntimeConfig(learner_hz=0)
    policy = make_policy()
    with pytest.raises(ValueError, match="time grid"):
        AsyncController(policy, RuntimeConfig(control_hz=30))


def test_actor_reads_remaining_plan_and_timing():
    policy = make_policy()
    state = policy.prepare(MockRobotEnv(policy.base.config).reset().observation).state
    state.plan.requires_grad_()
    state.plan_meta.requires_grad_()
    with torch.no_grad():
        policy.actor.mean.weight.normal_(0, 0.1)
    action, _ = policy.actor.sample(state, deterministic=True)
    action.sum().backward()
    assert state.plan.grad.abs().sum() > 0
    assert state.plan_meta.grad.abs().sum() > 0


def test_compute_gate_prefers_waiting_planner():
    gate, order = ComputeGate(), []

    def work(name, planner):
        with gate.use(planner=planner):
            order.append(name)

    with gate.use():
        learner = threading.Thread(target=work, args=("learner", False))
        planner = threading.Thread(target=work, args=("planner", True))
        learner.start()
        planner.start()
        deadline = time.monotonic() + 2
        while gate.planners == 0 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert gate.planners == 1
    learner.join(2)
    planner.join(2)
    assert order == ["planner", "learner"]


@pytest.mark.parametrize("fault", ["stale", "future", "nan"])
def test_feedback_validates_proprio_without_running_dp(fault):
    policy = make_policy()
    obs = MockRobotEnv(policy.base.config).reset().observation
    prepared = policy.prepare(obs)
    if fault == "stale":
        obs.state_times -= 1
    elif fault == "future":
        obs.state_times += 1
    else:
        obs.state.fill_(float("nan"))
    with pytest.raises(ValueError, match="Feedback proprioception"):
        policy.prepare_cached(obs, prepared.base_plan, prepared.state.context)


def test_cache_fault_stops_environment_and_both_workers(monkeypatch):
    policy = make_policy()
    env = MockRobotEnv(policy.base.config)
    collector = Collector(policy, env, None)
    collector.reset()
    controller = collector.controller

    def expired(frame):
        raise TimeoutError("Action cache exhausted")

    monkeypatch.setattr(controller, "prepare", expired)
    with pytest.raises(TimeoutError, match="cache"):
        run_control(collector, 1)
    assert env.stopped and not controller.planner.thread.is_alive()


def test_sensor_wait_is_not_counted_as_feedback_computation():
    class CollectorStub:
        runtime = RuntimeConfig()
        environment = SimpleNamespace(is_hardware=True, stop=lambda reason: None)
        needs_reset = False
        frame = SimpleNamespace(captured_monotonic_s=time.monotonic())
        closed = False

        def step(self, **kwargs):
            # 等待下一帧略长于 50 ms，但动作确认应由环境在旧帧 deadline 前检查。
            started = time.monotonic()
            time.sleep(0.055)
            self.frame.captured_monotonic_s = time.monotonic()
            return {"observation_wait_ms": (time.monotonic() - started) * 1000}

        def close(self):
            self.closed = True

    collector = CollectorStub()
    records = run_control(collector, 1)
    assert records[0]["wall_cycle_ms"] >= 50
    assert records[0]["cycle_ms"] < 50 and not records[0]["deadline_missed"]
    assert collector.closed


def test_stop_exception_still_closes_planner(monkeypatch):
    policy = make_policy()
    env = MockRobotEnv(policy.base.config)
    collector = Collector(policy, env, None)

    def fail(reason):
        raise RuntimeError("stop failed")

    monkeypatch.setattr(env, "stop", fail)
    with pytest.raises(RuntimeError, match="stop failed"):
        run_control(collector, 1)
    assert not policy._controller.planner.thread.is_alive()


def test_v1_checkpoint_explicitly_rejected(tmp_path):
    from predictive_vt.rl.checkpoint import load_rl_checkpoint

    path = tmp_path / "old.pt"
    torch.save({"format": "predictive_vt_event_sac_v1"}, path)
    with pytest.raises(ValueError, match="restart RL from Stage 1"):
        load_rl_checkpoint(path)


def test_deploy_cli(tmp_path):
    def run(module, args):
        result = subprocess.run(
            [sys.executable, "-m", module, *args], capture_output=True, text=True, timeout=60
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return json.loads(result.stdout)

    train = tmp_path / "train"
    run("predictive_vt.train_rl", ["--smoke", "--steps", "8", "--output", str(train)])
    report = run(
        "predictive_vt.deploy_rl",
        [
            "--checkpoint",
            str(train / "event_rl.pt"),
            "--steps",
            "8",
            "--output",
            str(tmp_path / "deploy"),
        ],
    )
    assert not report["robot_connected"] and not report["training_enabled"]
