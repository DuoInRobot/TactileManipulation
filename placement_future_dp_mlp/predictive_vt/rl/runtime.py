"""真机/假设备共用的采集闭环与可选异步 Learner。"""

import math
import threading
import time
from contextlib import nullcontext

import torch

from .config import RuntimeConfig
from .environment import TrainingEnvironment
from .planner import AsyncController, ComputeGate
from .policy import EventRLPolicy
from .replay_buffer import ReplayBuffer, Transition


class Collector:
    def __init__(
        self,
        policy: EventRLPolicy,
        environment: TrainingEnvironment,
        replay: ReplayBuffer | None,
        *,
        generator: torch.Generator | None = None,
        runtime: RuntimeConfig | None = None,
    ):
        if environment.control_hz != policy.base.config.action_hz:
            raise ValueError("Environment and policy control rates differ")
        if environment.is_hardware:
            if not policy.hardware_ready:
                raise ValueError("Random/mock-trained policy cannot enter a hardware collector")
            limits = environment.config
            if policy.normalization_id != limits.normalization_id:
                raise ValueError("Policy and robot normalization metadata differ")
            if (
                policy.config.max_translation_m > limits.validated_residual_translation_m
                or policy.config.max_rotation_rad > limits.validated_residual_rotation_rad
            ):
                raise ValueError("Residual bounds exceed validated hardware limits")
        else:
            policy.hardware_ready = False
        self.policy, self.environment, self.replay = policy, environment, replay
        self.runtime = runtime or policy.runtime_config
        if self.runtime.control_hz != environment.control_hz:
            raise ValueError("Runtime/environment control frequency mismatch")
        policy.runtime_config = self.runtime
        self.device = policy.actor.physical_limits.device
        self.gate = ComputeGate()
        self.controller = None
        self.generator = generator or torch.Generator(device=self.device).manual_seed(
            policy.config.seed + 1
        )
        self.frame = self.prepared = None
        self.needs_reset = True
        self.steps = 0

    def reset(self):
        self.frame = self.environment.reset()
        if self.controller is None:
            self.controller = AsyncController(self.policy, self.runtime, self.gate)
            self.policy._controller = self.controller
        self.controller.reset(self.frame)
        if self.environment.is_hardware:
            self.frame = self.environment.refresh()
        self.prepared = self.controller.prepare(self.frame)
        self.needs_reset = False

    def close(self):
        if self.controller is not None:
            self.controller.close()
            self.controller = None

    def step(self, *, deterministic: bool = False, deadline: float | None = None) -> dict:
        if self.needs_reset:
            self.reset()
        action = self.policy.act(
            self.prepared, deterministic=deterministic, generator=self.generator
        )
        plan_metrics = dict(self.controller.metrics)
        result = self.environment.step(
            action["action"][0].cpu().numpy(), deadline_monotonic_s=deadline
        )
        if not math.isfinite(result.observation_wait_s) or result.observation_wait_s < 0:
            raise ValueError("Invalid observation wait duration")
        if result.terminated and result.bootstrap:
            raise ValueError("Environment returned inconsistent terminal/bootstrap flags")
        if (
            result.frame.episode_id != self.frame.episode_id
            or result.frame.sequence <= self.frame.sequence
            or result.frame.captured_monotonic_s <= self.frame.captured_monotonic_s
        ):
            raise ValueError("Environment silently reset or reused an observation")
        # 保存末状态对应的真实 DP 样本，并复用于下一次决策，避免重新采样改变状态。
        following = self.controller.prepare(result.frame)
        executed = torch.as_tensor(
            result.executed_action, dtype=torch.float32, device=self.device
        ).reshape(1, 6)
        effective_unit = (executed - action["base_action"]) / self.policy.actor.physical_limits
        eligible = bool((effective_unit.abs() <= 1 + 1e-5).all())
        eligible &= bool(self.prepared.state.valid[0]) or bool(effective_unit.abs().max() <= 1e-6)
        transition = Transition(
            self.prepared.state,
            following.state,
            action["unit_action"],
            effective_unit,
            action["base_action"],
            action["action"],
            executed,
            float(result.reward),
            result.terminated,
            result.truncated,
            result.bootstrap,
            result.intervention,
            result.safety_modified,
            eligible,
            self.policy.actor_version,
            self.frame.episode_id,
            observed_at_s=self.frame.captured_monotonic_s,
            next_observed_at_s=result.frame.captured_monotonic_s,
            observation_sequence=self.frame.sequence,
            next_observation_sequence=result.frame.sequence,
        )
        if self.replay is not None:
            self.replay.append(transition)
        self.frame, self.prepared = result.frame, following
        self.needs_reset = result.terminated or result.truncated
        self.steps += 1
        return {
            **plan_metrics,
            "observation_wait_ms": result.observation_wait_s * 1000,
            "command_latency_ms": (
                None if result.command_latency_s is None else result.command_latency_s * 1000
            ),
            "step": self.steps,
            "reward": result.reward,
            "terminated": result.terminated,
            "truncated": result.truncated,
            "intervention": result.intervention,
            "safety_modified": result.safety_modified,
            "trainable": eligible,
            "event_valid": bool(transition.state.valid[0]),
            "policy_version": self.policy.actor_version,
            "episode_id": transition.episode_id,
            "proposed_delta_norm": float(action["delta_action"].norm()),
            "executed_unit_peak": float(effective_unit.abs().max()),
        }


class AsyncLearner:
    """按墙钟限速，无逐动作欠账；Actor 快照只在完整更新后发布。"""

    def __init__(self, learner, replay, runtime=None, gate=None):
        self.learner, self.replay = learner, replay
        self.runtime = runtime or RuntimeConfig()
        self.gate = gate
        self._condition = threading.Condition()
        self._enabled = self._closing = False
        self._error = None
        self._snapshot = learner.actor_snapshot()
        self.metrics = {}
        self._thread = threading.Thread(target=self._run, name="event-rl-learner", daemon=True)

    def start(self):
        self._thread.start()

    def request_updates(self):
        self.raise_if_failed()
        with self._condition:
            self._enabled = self.replay.eligible_count >= self.learner.config.learning_starts
            self._condition.notify_all()

    def latest(self):
        self.raise_if_failed()
        with self._condition:
            return self._snapshot

    def raise_if_failed(self):
        if self._error is not None:
            raise RuntimeError("Background SAC learner failed") from self._error

    def _run(self):
        next_due = 0.0
        try:
            while True:
                with self._condition:
                    while not self._closing:
                        remaining = next_due - time.monotonic()
                        if self._enabled and remaining <= 0:
                            break
                        self._condition.wait(remaining if self._enabled else None)
                    if self._closing:
                        break
                with self.gate.use() if self.gate else nullcontext():
                    # 等待 GPU 仲裁后才计本次起点；慢更新不产生追赶突发。
                    with self._condition:
                        if self._closing:
                            break
                    started = time.monotonic()
                    metrics = self.learner.update(
                        self.replay.sample(self.learner.config.batch_size)
                    )
                    if self.learner.device.type == "cuda":
                        torch.cuda.synchronize(self.learner.device)
                    metrics.update(
                        update_started_monotonic_s=started,
                        update_ms=(time.monotonic() - started) * 1000,
                    )
                    snapshot = (
                        self.learner.actor_snapshot()
                        if self.learner.updates % self.learner.config.sync_every_updates == 0
                        else None
                    )
                next_due = max(started + 1 / self.runtime.learner_hz, time.monotonic())
                with self._condition:
                    self.metrics = metrics
                    if snapshot is not None:
                        self._snapshot = snapshot
            with self._condition:
                self._snapshot = self.learner.actor_snapshot()
        except BaseException as exc:
            self._error = exc

    def close(self, *, drain=False):
        # 无待补的更新次数；仅等待已经开始的一次更新完成。
        with self._condition:
            self._closing = True
            self._condition.notify_all()
        self._thread.join(self.runtime.worker_shutdown_timeout_s)
        if self._thread.is_alive():
            raise TimeoutError("Learner did not stop within configured timeout")
        self.raise_if_failed()


def run_control(collector, steps, *, learner=None, callback=None, deterministic=True):
    """同一路径用于在线 RL 和部署；假设备也按控制周期运行。"""
    if steps < 1:
        raise ValueError("steps must be positive")
    if learner is not None and collector.replay is None:
        raise ValueError("Online learning requires a replay buffer")
    same_gpu = (
        learner is not None
        and learner.device.type == "cuda"
        and collector.policy.base.action_center.device == learner.log_alpha.device
    )
    worker = (
        AsyncLearner(
            learner, collector.replay, collector.runtime, collector.gate if same_gpu else None
        )
        if learner is not None
        else None
    )
    records = []
    try:
        if worker:
            worker.start()
        for _ in range(steps):
            if collector.needs_reset:
                collector.reset()
            started = time.monotonic()
            measured = time.perf_counter()
            deadline = (
                collector.frame.captured_monotonic_s
                if collector.environment.is_hardware
                else started
            ) + 1 / collector.runtime.control_hz
            if collector.environment.is_hardware and started >= deadline:
                raise TimeoutError("Current observation missed its action deadline")
            if worker:
                version, snapshot = worker.latest()
                collector.policy.synchronize(snapshot, version)
            record = collector.step(
                deterministic=deterministic,
                deadline=deadline if collector.environment.is_hardware else None,
            )
            if worker:
                worker.request_updates()
                with worker._condition:
                    record.update(
                        {f"learner_{key}": value for key, value in worker.metrics.items()}
                    )
            record["wall_cycle_ms"] = (time.perf_counter() - measured) * 1000
            record["cycle_ms"] = max(0.0, record["wall_cycle_ms"] - record["observation_wait_ms"])
            record["deadline_missed"] = record["cycle_ms"] > 1000 / collector.runtime.control_hz
            if record["deadline_missed"] and collector.environment.is_hardware:
                raise TimeoutError("Control/Event cycle exceeded the control period")
            records.append(record)
            if callback:
                callback(record)
            if collector.environment.is_hardware:
                # observe 已推进到下一帧；后处理/回调必须给该帧的动作留出时间。
                if (
                    time.monotonic()
                    >= collector.frame.captured_monotonic_s + 1 / collector.runtime.control_hz
                ):
                    raise TimeoutError("Next observation expired during feedback processing")
            else:
                time.sleep(max(0.0, deadline - time.monotonic()))
    finally:
        collector.needs_reset = True
        try:
            collector.environment.stop("control stopped")
        finally:
            try:
                if worker:
                    worker.close()
            finally:
                collector.close()
    if worker:
        version, snapshot = worker.latest()
        collector.policy.synchronize(snapshot, version)
    return records


def train_online(collector, learner, steps, *, asynchronous=True, callback=None):
    if not asynchronous:
        raise ValueError("Online SAC is asynchronous; use learner.update for offline replay")
    return run_control(collector, steps, learner=learner, callback=callback, deterministic=False)
