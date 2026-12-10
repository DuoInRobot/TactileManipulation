"""按真实时间戳匹配标签；不以数组下标代替跨模态时间对齐。"""

import numpy as np


def validate_clock(times: np.ndarray, name: str) -> None:
    if (
        times.ndim != 1
        or not np.isfinite(times).all()
        or (len(times) > 1 and not (times[1:] > times[:-1]).all())
    ):
        raise ValueError(f"{name} must contain finite strictly increasing timestamps")


def align_future_tactile(
    times: np.ndarray, decision: float | int, offsets: np.ndarray, max_age: float | int
) -> tuple[np.ndarray, np.ndarray]:
    """At each future query choose the latest real frame <= query, strictly > decision.

    All arguments share the same units. The cache adapter passes int64 ns to
    avoid losing clock precision. Queries beyond the episode are invalid.
    """
    times, offsets = np.asarray(times), np.asarray(offsets)
    validate_clock(times, "tactile clock")
    if (
        offsets.ndim != 1
        or not len(offsets)
        or not np.isfinite(offsets).all()
        or (offsets <= 0).any()
        or not (offsets[1:] > offsets[:-1]).all()
        or not np.isfinite(decision)
        or not np.isfinite(max_age)
        or max_age <= 0
    ):
        raise ValueError("Invalid decision time, prediction offsets or maximum label age")
    if not len(times):
        return np.zeros(len(offsets), dtype=np.int64), np.zeros(len(offsets), dtype=bool)
    queries = decision + offsets
    indices = np.searchsorted(times, queries, side="right") - 1
    safe = indices.clip(0, len(times) - 1)
    valid = (indices >= 0) & (queries <= times[-1]) & (times[safe] > decision)
    valid &= queries - times[safe] <= max_age
    return safe, valid
