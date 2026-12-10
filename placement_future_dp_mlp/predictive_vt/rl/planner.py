"""单槽异步 DP 与带时间戳的动作缓存；控制线程不等待重规划。"""

import math
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, fields, replace

import numpy as np
import torch
from placement_future_dp_mlp.geometry import apply_tcp_delta, tcp_delta_between

from .config import RuntimeConfig


class ComputeGate:
    """同卡规划/学习串行仲裁，等待中的规划优先；不声称 CUDA 硬抢占。"""

    def __init__(self):
        self.condition = threading.Condition()
        self.busy = False
        self.planners = 0

    @contextmanager
    def use(self, *, planner=False):
        with self.condition:
            self.planners += int(planner)
            self.condition.wait_for(lambda: not self.busy and (planner or not self.planners))
            self.planners -= int(planner)
            self.busy = True
        try:
            yield
        finally:
            with self.condition:
                self.busy = False
                self.condition.notify_all()


@dataclass(frozen=True)
class CachedPlan:
    targets: np.ndarray  # [H,6]，由源实测锚点转换的绝对 TCP 目标
    context: torch.Tensor
    source_time: float
    episode_id: str
    sequence: int
    version: int
    compute_ms: float = 0.0


def copy_planning_frame(frame):
    # 规划只用 RGB、本体；复制输入，避免采集方原地复用缓冲区。
    obs = frame.observation
    obs = replace(
        obs,
        **{
            f.name: (
                None
                if f.name.startswith("tactile")
                else getattr(obs, f.name).detach().cpu().clone()
            )
            for f in fields(obs)
        },
    )
    return replace(frame, observation=obs, tcp_anchor=np.array(frame.tcp_anchor, copy=True))


class AsyncPlanner:
    def __init__(self, policy, config: RuntimeConfig, gate=None):
        self.policy, self.config, self.gate = policy, config, gate or ComputeGate()
        self.condition = threading.Condition()
        self.pending = self.result = self.error = None
        self.closed = False
        self.generation = self.requests = self.completed = 0
        self.thread = threading.Thread(target=self._run, name="dp-planner", daemon=True)
        self.thread.start()

    def request(self, frame, *, reset=False):
        snapshot = copy_planning_frame(frame)
        with self.condition:
            self.raise_if_failed()
            if self.closed:
                raise RuntimeError("Planner is closed")
            if reset:
                self.generation += 1
                self.result = None
            self.requests += 1
            # 只保留最新待处理请求，不积累过时规划任务。
            self.pending = (self.generation, self.requests, snapshot)
            self.condition.notify_all()

    def raise_if_failed(self):
        if self.error is not None:
            raise RuntimeError("Background DP planner failed") from self.error

    def latest(self):
        with self.condition:
            self.raise_if_failed()
            return self.result

    def wait_initial(self):
        with self.condition:
            ready = self.condition.wait_for(
                lambda: self.result is not None or self.error is not None,
                timeout=self.config.startup_timeout_s,
            )
            self.raise_if_failed()
            if not ready:
                raise TimeoutError("Initial DP plan timed out")
            return self.result

    def _run(self):
        try:
            while True:
                with self.condition:
                    self.condition.wait_for(lambda: self.closed or self.pending is not None)
                    if self.closed:
                        return
                    generation, version, frame = self.pending
                    self.pending = None
                started = time.perf_counter()
                with self.gate.use(planner=True), torch.no_grad():
                    plan, context, _ = self.policy.generate_plan(frame.observation)
                    plan, context = plan.detach().cpu(), context.detach().cpu()
                if plan.shape != (1, self.policy.base.config.horizon, 6):
                    raise ValueError("Online DP requires a batch-one plan")
                if not torch.isfinite(plan).all() or not torch.isfinite(context).all():
                    raise FloatingPointError("Nonfinite DP plan")
                targets = np.stack([apply_tcp_delta(frame.tcp_anchor, x) for x in plan[0].numpy()])
                result = CachedPlan(
                    targets,
                    context,
                    frame.captured_monotonic_s,
                    frame.episode_id,
                    frame.sequence,
                    version,
                    (time.perf_counter() - started) * 1000,
                )
                with self.condition:
                    self.completed += 1
                    if generation == self.generation and not self.closed:
                        self.result = result
                    self.condition.notify_all()
        except BaseException as exc:
            with self.condition:
                self.error = exc
                self.condition.notify_all()

    def close(self):
        with self.condition:
            self.closed = True
            self.pending = None
            self.condition.notify_all()
        self.thread.join(self.config.worker_shutdown_timeout_s)
        if self.thread.is_alive():
            raise TimeoutError("DP worker did not stop; underlying inference must return")
        self.raise_if_failed()


class PlanQueue:
    def __init__(self, config: RuntimeConfig, horizon: int):
        if config.execute_steps >= horizon:
            raise ValueError("execute_steps must leave a future tail within DP horizon")
        self.config, self.horizon = config, horizon
        self.active = None
        self.used = 0
        self.switches = self.discarded = 0

    def index(self, plan, frame):
        age = frame.captured_monotonic_s - plan.source_time
        index = math.floor(age * self.config.control_hz + 1e-6)
        valid = (
            plan.episode_id == frame.episode_id
            and plan.sequence <= frame.sequence
            and 0 <= age <= self.config.max_plan_age_s
            and 0 <= index < self.horizon
        )
        return index if valid else None

    def select(self, frame, candidate):
        old_index = None if self.active is None else self.index(self.active, frame)
        if candidate is not None and (
            self.active is None or candidate.version > self.active.version
        ):
            new_index = self.index(candidate, frame)
            if new_index is None:
                self.discarded += 1
            elif self.active is None or self.used >= self.config.execute_steps or old_index is None:
                # 在同一绝对时刻对齐两段轨迹，前两个点渐变，避免直接拼接跳变。
                if old_index is not None:
                    targets = candidate.targets.copy()
                    count = min(
                        self.config.switch_blend_steps,
                        self.horizon - new_index,
                        self.horizon - old_index,
                    )
                    for j in range(count):
                        old = self.active.targets[old_index + j]
                        delta = tcp_delta_between(old, targets[new_index + j])
                        targets[new_index + j] = apply_tcp_delta(old, delta * (j + 1) / (count + 1))
                    candidate = replace(candidate, targets=targets)
                self.active, self.used = candidate, 0
                self.switches += 1
        index = None if self.active is None else self.index(self.active, frame)
        if index is None:
            raise TimeoutError(
                "Action cache exhausted or stale; stop instead of replaying old targets"
            )
        self.used += 1
        remaining = self.active.targets[index:]
        local = np.stack([tcp_delta_between(frame.tcp_anchor, target) for target in remaining])
        physical = torch.zeros(1, self.horizon, 6)
        physical[0, : len(local)] = torch.as_tensor(local, dtype=torch.float32)
        mask = torch.zeros(1, self.horizon, dtype=torch.bool)
        mask[0, : len(local)] = True
        return physical, mask, index


class AsyncController:
    """训练和部署共用；每帧只消费缓存和运行 Event，不同步调用 DP。"""

    def __init__(self, policy, config: RuntimeConfig, gate=None):
        if config.control_hz != policy.base.config.action_hz:
            raise ValueError("Control frequency must match the trained DP action time grid")
        self.policy, self.config = policy, config
        self.queue = PlanQueue(config, policy.base.config.horizon)
        self.planner = AsyncPlanner(policy, config, gate)
        self.next_request = 0.0
        self.metrics = {}

    def reset(self, frame):
        self.queue = PlanQueue(self.config, self.policy.base.config.horizon)
        self.planner.request(frame, reset=True)
        self.planner.wait_initial()  # 只在启动/复位时等待，不属于稳态控制周期。
        self.next_request = frame.captured_monotonic_s + 1 / self.config.planner_hz

    def prepare(self, frame):
        if not math.isfinite(frame.captured_monotonic_s):
            raise ValueError("Invalid observation clock")
        if frame.captured_monotonic_s + 1e-9 >= self.next_request:
            self.planner.request(frame)
            self.next_request = frame.captured_monotonic_s + 1 / self.config.planner_hz
        physical, mask, index = self.queue.select(frame, self.planner.latest())
        plan = self.queue.active
        age = frame.captured_monotonic_s - plan.source_time
        meta = torch.tensor(
            [
                [
                    age,
                    index / self.queue.horizon,
                    max(0.0, self.next_request - frame.captured_monotonic_s),
                ]
            ]
        )
        self.metrics = {
            "plan_version": plan.version,
            "plan_index": index,
            "plan_age_s": age,
            "plan_compute_ms": plan.compute_ms,
            "cached_steps": int(mask.sum()),
            "plan_switches": self.queue.switches,
        }
        return self.policy.prepare_cached(
            frame.observation, physical, plan.context, plan_mask=mask, plan_meta=meta
        )

    def close(self):
        self.planner.close()
