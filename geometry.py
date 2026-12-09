"""SDK-free composition of a measured physical TCP and one local action.

Positions are metres. SDK pose angles are XYZ Euler radians with rotation
``Rz(yaw) Ry(pitch) Rx(roll)``; action angles are an SO(3) rotation vector.
"""
import math

import numpy as np


ACTION_CONVENTION = 'tcp_anchor_cumulative_future_pose_v1'
GRIPPER_ACTION_CONVENTION = 'absolute_confirmed_opening_0_1_v1'


def _six(value, name):
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in 'iuf':
            raise ValueError('non-real coordinates')
        result = raw.astype(np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f'{name} must contain six finite real values') from exc
    if result.shape != (6,) or not np.isfinite(result).all():
        raise ValueError(f'{name} must contain six finite real values')
    return result


def _rotation(rpy):
    roll, pitch, yaw = rpy
    cr, sr, cp, sp, cy, sy = (math.cos(roll), math.sin(roll), math.cos(pitch),
                              math.sin(pitch), math.cos(yaw), math.sin(yaw))
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]], dtype=np.float64)


def _skew(vector):
    x, y, z = vector
    return np.array([[0., -z, y], [z, 0., -x], [-y, x, 0.]], dtype=np.float64)


def _exp_rotation(vector):
    theta = math.hypot(*vector)
    if theta < 1e-6:
        # These series preserve first-order motion without division by zero or
        # cancellation in (1-cos(theta)) for very small physical increments.
        squared = theta * theta
        a = 1. - squared / 6. + squared * squared / 120.
        b = .5 - squared / 24. + squared * squared / 720.
        skew = _skew(vector)
        return np.eye(3) + a * skew + b * (skew @ skew)
    if not math.isfinite(theta):
        raise ValueError('delta rotation magnitude must be finite')
    skew = _skew(vector / theta)
    return np.eye(3) + math.sin(theta) * skew + (1. - math.cos(theta)) * (skew @ skew)


def _near(angles, reference):
    return angles + 2. * math.pi * np.rint((reference - angles) / (2. * math.pi))


def _closest_rpy(matrix, reference):
    cosine_pitch = math.hypot(matrix[0, 0], matrix[1, 0])
    pitch = math.atan2(-matrix[2, 0], cosine_pitch)
    if cosine_pitch < 1e-12:
        # At gimbal lock only roll - sign(pitch)*yaw is observable. Choose the
        # member of that family closest to the measured unwrapped SDK angles.
        sign = 1. if pitch >= 0. else -1.
        relation = math.atan2(-matrix[1, 2], matrix[1, 1])
        measured_relation = reference[0] - sign * reference[2]
        relation += 2. * math.pi * round((measured_relation - relation) / (2. * math.pi))
        correction = .5 * (relation - measured_relation)
        return np.array([reference[0] + correction,
                         _near(np.array(pitch), reference[1]).item(),
                         reference[2] - sign * correction])
    principal = np.array([math.atan2(matrix[2, 1], matrix[2, 2]), pitch,
                          math.atan2(matrix[1, 0], matrix[0, 0])])
    alternate = np.array([principal[0] + math.pi, math.pi - pitch,
                          principal[2] + math.pi])
    candidates = [_near(principal, reference), _near(alternate, reference)]
    return min(candidates, key=lambda value: float(np.linalg.norm(value - reference)))


def apply_tcp_delta(pose, delta):
    """Return one absolute physical target anchored to this measured ``pose``.

    ``p_target = p + R @ delta[:3]`` and
    ``R_target = R @ Exp(delta[3:])``. Repeated hardware sends must reuse this
    returned target; calling again with the same observation never integrates
    previously generated targets. Inputs are not modified.
    """
    anchor, local = _six(pose, 'pose'), _six(delta, 'delta')
    rotation = _rotation(anchor[3:])
    position = anchor[:3] + rotation @ local[:3]
    angles = _closest_rpy(rotation @ _exp_rotation(local[3:]), anchor[3:])
    result = np.concatenate((position, angles)).astype(np.float64, copy=False)
    if not np.isfinite(result).all():
        raise ValueError('composed physical TCP target must be finite')
    return result


def tcp_delta_between(pose, following_pose):
    """Invert ``apply_tcp_delta`` for a measured current/next TCP pose pair.

    Translation is expressed in the current TCP frame. Rotation uses the
    principal SO(3) logarithm (a rotation vector), including near-pi rotations;
    subtracting SDK Euler angles would be incompatible with deployment.
    """
    current, following = _six(pose, 'pose'), _six(following_pose, 'following_pose')
    rotation = _rotation(current[3:])
    relative = rotation.T @ _rotation(following[3:])
    # Matrix -> unit quaternion using its largest, well-conditioned component.
    quaternion = np.empty(4, np.float64)  # scalar first
    trace = float(np.trace(relative))
    if trace > 0:
        scale = 2.*math.sqrt(max(0., 1.+trace))
        quaternion[:] = [scale/4., (relative[2, 1]-relative[1, 2])/scale,
                         (relative[0, 2]-relative[2, 0])/scale,
                         (relative[1, 0]-relative[0, 1])/scale]
    else:
        axis = int(np.argmax(np.diag(relative)))
        j, k = (axis+1)%3, (axis+2)%3
        scale = 2.*math.sqrt(max(0., 1.+relative[axis, axis]-relative[j, j]-relative[k, k]))
        quaternion[0] = (relative[k, j]-relative[j, k])/scale
        quaternion[axis+1] = scale/4.
        quaternion[j+1] = (relative[axis, j]+relative[j, axis])/scale
        quaternion[k+1] = (relative[axis, k]+relative[k, axis])/scale
    quaternion /= np.linalg.norm(quaternion)
    if quaternion[0] < 0:
        quaternion = -quaternion
    sine = float(np.linalg.norm(quaternion[1:]))
    angle = 2.*math.atan2(sine, float(quaternion[0]))
    vector = quaternion[1:] * (angle/sine if sine > 1e-12 else 2.)
    return np.concatenate((rotation.T @ (following[:3]-current[:3]), vector))


__all__ = ['ACTION_CONVENTION', 'apply_tcp_delta', 'tcp_delta_between']
