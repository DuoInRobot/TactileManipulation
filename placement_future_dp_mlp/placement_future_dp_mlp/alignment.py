"""Differentiable alignment of generated actions, separate from head regression.

All rotations are in the decision's measured TCP anchor frame. Labels stay
outside the forward observation graph. No actuator, model or device startup.
"""
import torch


def diffusion_alpha(timestep, action, scheduler):
    """Cumulative DDPM alpha [B], with strict epsilon-schedule step validation."""
    step = torch.as_tensor(timestep, device=action.device)
    if step.ndim == 0:
        step = step.expand(action.shape[0])
    if (step.shape != (action.shape[0],) or step.dtype not in (torch.int32, torch.int64)
            or not bool(((step >= 0) & (step < len(scheduler.alphas_cumprod))).all())):
        raise ValueError('timestep must be integer scalar or [B] within the diffusion schedule')
    dtype = torch.float64 if action.dtype == torch.float64 else torch.float32
    alpha = scheduler.alphas_cumprod.to(device=action.device, dtype=dtype)[step.long()]
    if not bool(((alpha > 0) & (alpha <= 1) & torch.isfinite(alpha)).all()):
        raise ValueError('Cumulative diffusion alpha must be finite in (0,1]')
    return alpha.detach()


def recover_clean_action(noisy, epsilon, timestep, scheduler):
    """Recover x0=(xk-sqrt(1-alpha)*epsilon)/sqrt(alpha), retaining gradients.

    Reconstruction is in NORMALIZED action coordinates. It is not a physical
    rotation until the caller applies its explicit affine inverse. Only the
    scheduler's epsilon prediction convention is accepted; no clipping occurs.
    Float16/bfloat16 arithmetic is promoted to float32.
    """
    if (not torch.is_tensor(noisy) or noisy.ndim != 3 or noisy.shape[-1] != 6
            or min(noisy.shape[:2]) < 1 or not noisy.is_floating_point()
            or not bool(torch.isfinite(noisy).all()) or not torch.is_tensor(epsilon)
            or epsilon.shape != noisy.shape or epsilon.device != noisy.device
            or epsilon.dtype != noisy.dtype or not bool(torch.isfinite(epsilon).all())):
        raise ValueError('noisy/epsilon must be matching finite floating [B,H,6] tensors')
    if scheduler.config.prediction_type != 'epsilon':
        raise ValueError('Clean-action reconstruction requires epsilon prediction')
    alpha = diffusion_alpha(timestep, noisy, scheduler)[:, None, None]
    return (noisy.to(alpha.dtype) - (1-alpha).sqrt()*epsilon.to(alpha.dtype))/alpha.sqrt()


def _rotation(rotvec):
    """SO(3) exponential via matrix_exp; finite derivatives at zero and near pi."""
    x, y, z = rotvec.unbind(-1)
    zero = torch.zeros_like(x)
    skew = torch.stack((zero, -z, y, z, zero, -x, -y, x, zero), -1).unflatten(-1, (3, 3))
    return torch.linalg.matrix_exp(skew)


def goal_alignment_loss(normalized_action, target, mask, axis, offset, scale, *, timestep_weight=None):
    """Masked tilt-alignment loss for generated future rotations; returns loss/count.

    action: [B,H,6] normalized CLEAN cumulative targets relative to one TCP.
    target: [B,3] successful demonstrated remaining TCP rotation, physical rad.
    mask: bool [B,H], only future times at which the target should be attained.
    axis: [B,3] unit table normal expressed in CURRENT TCP, not local z by fiat.
    physical_action = normalized_action * scale[6] + offset[6]. Explicit inverse
    statistics must be fitted on the training split; no assumed identity map.

    b_tcp = Exp(target)^T n_table is a weak inferred object-bottom normal for
    a rigid grasp whose successful reference bottom was aligned to the table.
    n_pred = Exp(predicted_rotation) b_tcp. Half squared normal distance ignores
    rotation about n_table, supervising two tilt DOFs with stable derivatives.
    No claim is made that this measures the true object normal or simulates
    contact. Target, normal and inverse-normalization statistics are detached.

    Optional weights [B] (normally cumulative alpha) attenuate high-noise x0
    estimates. Denominator remains the NUMBER of valid steps, not weight sum.
    Unknown target/axis rows may contain NaNs and are excluded before arithmetic.
    """
    if (not torch.is_tensor(normalized_action) or normalized_action.ndim != 3
            or normalized_action.shape[-1] != 6 or min(normalized_action.shape[:2]) < 1
            or not normalized_action.is_floating_point()):
        raise ValueError('normalized_action must be floating [B,H,6]')
    b = normalized_action.shape[0]; device = normalized_action.device
    if (not torch.is_tensor(mask) or mask.shape != normalized_action.shape[:2]
            or mask.dtype != torch.bool or mask.device != device):
        raise ValueError('alignment mask must be bool [B,H] on the action device')
    count = mask.sum()
    if not bool(count):
        return normalized_action[mask].sum()*0., count
    for name, value in (('target', target), ('axis', axis)):
        if (not torch.is_tensor(value) or value.shape != (b, 3)
                or value.device != device or not value.is_floating_point()):
            raise ValueError(f'{name} must be floating [B,3] on the action device')
    for name, value in (('offset', offset), ('scale', scale)):
        if (not torch.is_tensor(value) or value.shape != (6,) or value.device != device
                or not value.is_floating_point() or not bool(torch.isfinite(value).all())):
            raise ValueError(f'action_{name} must be finite floating [6] on the action device')
    if not bool((scale > 0).all()):
        raise ValueError('action_scale must be strictly positive')
    if timestep_weight is not None:
        if (not torch.is_tensor(timestep_weight) or timestep_weight.shape != (b,)
                or timestep_weight.device != device or not timestep_weight.is_floating_point()
                or not bool((torch.isfinite(timestep_weight) & (timestep_weight >= 0)
                             & (timestep_weight <= 1)).all())):
            raise ValueError('timestep_weight must be finite floating [B] in [0,1]')
    rows = mask.nonzero(as_tuple=True)[0]
    dtype = torch.float64 if normalized_action.dtype == torch.float64 else torch.float32
    selected = normalized_action[mask][:, 3:].to(dtype)
    goal = target[rows].detach().to(dtype)
    normal = axis[rows].detach().to(dtype)
    if not bool(torch.isfinite(selected).all() & torch.isfinite(goal).all() & torch.isfinite(normal).all()):
        raise ValueError('Valid rotations, targets and table normals must be finite')
    length = normal.norm(dim=-1, keepdim=True)
    if not bool(torch.isclose(length, torch.ones_like(length), atol=1e-4, rtol=1e-4).all()):
        raise ValueError('Valid orientation_axis rows must be unit vectors')
    normal = normal/length
    rotation = selected*scale[3:].detach().to(dtype) + offset[3:].detach().to(dtype)
    goal_matrix = _rotation(goal)
    bottom = (goal_matrix.transpose(-1, -2) @ normal[..., None])
    predicted_normal = (_rotation(rotation) @ bottom).squeeze(-1)
    per_step = .5*(predicted_normal-normal).square().sum(-1)
    if timestep_weight is not None:
        per_step = per_step*timestep_weight[rows].detach().to(dtype)
    return per_step.mean(), count
