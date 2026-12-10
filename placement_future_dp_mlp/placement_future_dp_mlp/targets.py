"""Pure offline target construction; never edits recordings or annotations."""
import math
from numbers import Integral, Real
import numpy as np
from .geometry import tcp_delta_between, ACTION_CONVENTION, _rotation


def future_tcp_targets(times, poses, snapshot_time, *, horizon=16, action_hz=15.,
                       max_age_s=None, success=True):
    """Build all future TCP deltas relative to ONE measured current anchor.

    Times are shared-clock relative seconds; pose columns are m and SDK XYZ
    Euler radians (Rz Ry Rx). At each grid time choose the most recent feedback
    at or before it, with age <= max_age_s (default 1.5 action periods).
    Queries outside the recording never hold the terminal pose indefinitely.
    Future feedback is LABEL material only, never an observation-model input.
    Failed episodes retain an anchor/time grid but have all-false action masks.
    """
    t = np.asarray(times, dtype=np.float64); p = np.asarray(poses, dtype=np.float64)
    if (t.ndim != 1 or len(t) == 0 or p.shape != (len(t), 6)
            or not np.isfinite(t).all() or not np.isfinite(p).all() or not (np.diff(t) > 0).all()):
        raise ValueError('times/poses must be finite increasing [N] and [N,6]')
    if isinstance(horizon, bool) or not isinstance(horizon, Integral) or horizon < 1:
        raise ValueError('horizon must be a positive integer')
    for name, value in (('snapshot_time', snapshot_time), ('action_hz', action_hz)):
        if isinstance(value, bool) or not isinstance(value, Real) or not math.isfinite(value):
            raise ValueError(f'{name} must be finite seconds/frequency')
    if action_hz <= 0:
        raise ValueError('action_hz must be positive')
    age = 1.5/action_hz if max_age_s is None else max_age_s
    if isinstance(age, bool) or not isinstance(age, Real) or not math.isfinite(age) or age <= 0:
        raise ValueError('max_age_s must be finite and positive')
    if not isinstance(success, (bool, np.bool_)):
        raise ValueError('success must be bool; unresolved outcomes must be resolved by caller')
    index = np.searchsorted(t, snapshot_time, side='right')-1
    if index < 0 or snapshot_time-t[index] > age or snapshot_time > t[-1]:
        raise ValueError('a fresh measured TCP anchor at or before snapshot_time is required')
    anchor = p[index].copy()
    query = snapshot_time+np.arange(1, horizon+1)/action_hz
    indices = np.searchsorted(t, query+1e-12, side='right')-1
    valid = (query <= t[-1]+1e-12) & (indices > index)
    valid &= query-t[indices.clip(min=0)] <= age
    valid &= success
    action = np.zeros((horizon, 6), dtype=np.float64)
    for k in np.flatnonzero(valid):
        action[k] = tcp_delta_between(anchor, p[indices[k]])
    return dict(action=action, action_mask=valid, action_times=query,
                base_pose=anchor, action_convention=ACTION_CONVENTION)


def future_alignment_targets(times, poses, snapshot_time, release_time, *, horizon=16,
                             action_hz=15., max_age_s=None, success=True,
                             table_normal_world=(0., 0., 1.)):
    """Future actions + head/actor alignment labels from successful pre-release TCP.

    Pure offline helper. release_time must be the START of the prescribed
    release, on the same clock as feedback. Use the last fresh measured pose
    STRICTLY before release, not a later retreat pose. Its TCP-local remaining
    rotation supervises the head; only future steps whose causal feedback has
    reached that reference, before release, receive an actor alignment mask.

    Consequently a goal beyond the horizon never forces an early endpoint.
    Sparse/missing pre-release frames may give no alignment steps; callers must
    inspect the counts rather than invent positive supervision. The endpoint
    is a weak successful-demonstration proxy, not measured object-bottom tilt.
    Rigid object-to-TCP grasp and bottom alignment at the reference are assumed.
    Returned actions and rotation labels are physical (m/rad), NOT normalized.
    This function does not modify recordings, annotations, sampling or control.
    """
    if (isinstance(release_time, bool) or not isinstance(release_time, Real)
            or not math.isfinite(release_time)):
        raise ValueError('release_time must be finite relative seconds')
    normal = np.asarray(table_normal_world, dtype=np.float64)
    if normal.shape != (3,) or not np.isfinite(normal).all() or np.linalg.norm(normal) < 1e-12:
        raise ValueError('table_normal_world must be a finite nonzero three-vector')
    normal = normal/np.linalg.norm(normal)
    result = future_tcp_targets(times, poses, snapshot_time, horizon=horizon,
        action_hz=action_hz, max_age_s=max_age_s, success=success)
    t = np.asarray(times, dtype=np.float64); p = np.asarray(poses, dtype=np.float64)
    target_index = np.searchsorted(t, release_time, side='left')-1
    age = 1.5/action_hz if max_age_s is None else max_age_s
    reliable = bool(success and snapshot_time < release_time and target_index >= 0
                    and 0 <= release_time-t[max(target_index, 0)] <= age)
    orientation = np.zeros(3, dtype=np.float32)
    aligned = np.zeros(horizon, dtype=bool)
    if reliable:
        orientation = tcp_delta_between(result['base_pose'], p[target_index])[3:].astype(np.float32)
        query = result['action_times']
        indices = np.searchsorted(t, query+1e-12, side='right')-1
        aligned = (result['action_mask'] & (query < release_time) & (indices == target_index))
    result.update(orientation_target=orientation, orientation_mask=np.bool_(reliable),
        orientation_axis=(_rotation(result['base_pose'][3:]).T @ normal).astype(np.float32),
        alignment_mask=aligned,
        alignment_target_time=float(t[target_index]) if reliable else None)
    return result
