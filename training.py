"""Offline masked losses and optional stage isolation. Never starts training."""
import torch
from torch.nn import functional as F
from .alignment import diffusion_alpha, recover_clean_action, goal_alignment_loss

STAGES = ('perception', 'action', 'release', 'joint')


def configure_stage(model, stage):
    """Select trainable dependencies, rather than just freezing output heads.

    action: freeze encoders/contact/orientation/release, train actor only.
    perception: train shared perception and outcome, freeze actor.
    release: train private release MLP only, freeze its entire upstream graph.
    joint: train all parameters. Shared-feature updates may change the scores.
    """
    if stage not in STAGES:
        raise ValueError(f'stage must be one of {STAGES}')
    if stage == 'release' and model.config.predicts_gripper:
        raise ValueError('Direct gripper policies have no release training stage')
    prefixes = (model.ACTION_MODULES if stage == 'action' else
                model.SHARED_MODULES + model.RELEASE_MODULES if stage == 'perception' else
                model.RELEASE_MODULES if stage == 'release' else
                model.SHARED_MODULES + model.RELEASE_MODULES + model.ACTION_MODULES)
    names = []
    for name, parameter in model.named_parameters():
        trainable = name.startswith(tuple(prefix+'.' for prefix in prefixes))
        if name == 'null_tactile':
            trainable = stage in ('action', 'joint')
        parameter.requires_grad_(trainable)
        parameter.grad = None
        if trainable:
            names.append(name)
    model._training_stage = stage
    model.train()
    return dict(stage=stage, trainable_names=names,
                trainable_numel=sum(p.numel() for p in model.parameters() if p.requires_grad))


def _alignment_objective(model, batch, action_mask, noisy, epsilon, timestep):
    """Only explicitly reliable future goal times activate physical alignment."""
    zero = epsilon.sum()*0.
    empty = action_mask.new_zeros((), dtype=torch.long)
    alignment_mask = batch.get('alignment_mask')
    if alignment_mask is None or model.config.alignment_weight == 0:
        return zero, empty
    if (not torch.is_tensor(alignment_mask) or alignment_mask.shape != action_mask.shape
            or alignment_mask.dtype != torch.bool or alignment_mask.device != action_mask.device):
        raise ValueError('alignment_mask must be bool [B,H] on the action device')
    if not bool((~alignment_mask | action_mask).all()):
        raise ValueError('alignment_mask must be a subset of valid action_mask')
    if not bool(alignment_mask.any()):
        return zero, empty
    reliable = batch.get('orientation_mask')
    if (not torch.is_tensor(reliable) or reliable.shape != (len(noisy),)
            or reliable.dtype != torch.bool or reliable.device != noisy.device
            or not bool((~alignment_mask.any(-1) | reliable).all())):
        raise ValueError('Active alignment supervision requires valid orientation_mask [B]')
    offset, scale = batch.get('action_offset'), batch.get('action_scale')
    if any(not torch.is_tensor(x) or x.shape != (model.config.action_dim,) for x in (offset, scale)):
        raise ValueError(f'Active alignment requires explicit action_offset and action_scale [{model.config.action_dim}]')
    # 姿态对齐只作用于 TCP，不约束第七维夹爪目标。
    clean = recover_clean_action(noisy[..., :6], epsilon[..., :6], timestep, model.noise_scheduler)
    return goal_alignment_loss(clean, batch.get('orientation_target'), alignment_mask,
        batch.get('orientation_axis'), offset[:6], scale[:6],
        timestep_weight=diffusion_alpha(timestep, noisy, model.noise_scheduler))


def stage_loss(model, batch, stage='joint', generator=None, *, observations=None):
    """Joint diffusion, classification, orientation-head and actor alignment losses.

    Current labels are [B], orientation is [B,3]/bool [B]. Full future action
    masks are bool [B,H]. Failed demonstrations must set all action masks false.
    Classification and orientation labels never enter the observation graph.
    Target normalization must be fitted on the training split outside this API.
    Optional alignment_mask [B,H] selects aligned future targets, reusing the
    physical orientation_target/axis. It requires explicit action_offset/scale.
    Labels never replace predicted orientation conditions. Only action/joint
    stages include the generated-action alignment objective.
    """
    if stage not in STAGES:
        raise ValueError(f'stage must be one of {STAGES}')
    configured = getattr(model, '_training_stage', 'joint')
    if configured != stage:
        raise ValueError(f'Call configure_stage(model, {stage!r}) before computing this stage loss')
    obs = observations
    if obs is None:
        obs = model.encode_observations(batch['rgb'], batch['shear'], batch['tactile_times'],
            batch['state'], batch['state_times'], batch['snapshot_time'],
            vision_times=batch.get('vision_times'), frame_features=batch.get('frame_features'))
    if stage in ('perception', 'release'):
        result = model.predict_scores(obs)
        diffusion = result.get('ready_logits', result['contact_logits']).sum()*0.
        action_count = diffusion.new_zeros((), dtype=torch.long)
        alignment, alignment_count = diffusion*0., action_count.clone()
    else:
        action = batch['action']
        mask = batch.get('action_mask')
        if (not torch.is_tensor(action) or action.shape != (len(obs.vision), model.config.horizon, model.config.action_dim)
                or action.device != obs.vision.device or action.dtype != obs.vision.dtype):
            raise ValueError(f'action must match full [B,horizon,{model.config.action_dim}] observation dtype/device')
        if mask is None:
            mask = torch.ones(action.shape[:2], device=action.device, dtype=torch.bool)
        if (not torch.is_tensor(mask) or mask.shape != action.shape[:2]
                or mask.dtype != torch.bool or mask.device != action.device):
            raise ValueError('action_mask must be bool [B,H] on the action device')
        # Eliminate invalid clean targets BEFORE jointly denoising candidates.
        clean = torch.where(mask[..., None], action, torch.zeros_like(action))
        model._validate_actions(clean, obs)
        noise = torch.randn(clean.shape, device=clean.device, dtype=clean.dtype, generator=generator)
        step = torch.randint(model.config.num_train_timesteps, (len(clean),),
                             device=clean.device, generator=generator)
        noisy = model.noise_scheduler.add_noise(clean, noise, step)
        result = model(noisy, step, obs, batch.get('action_times'))
        action_count = mask.sum()
        diffusion = (F.mse_loss(result['epsilon'][mask], noise[mask])
                     if bool(action_count) else result['epsilon'].sum()*0.)
        alignment, alignment_count = _alignment_objective(model, batch, mask, noisy, result['epsilon'], step)
    zero = diffusion*0.
    empty = action_count.new_zeros(())
    contact, contact_count = ((zero, empty) if stage in ('action', 'release') else
        model._classification(result['contact_logits'], batch.get('contact_label'), 'contact_label'))
    ready, ready_count = ((zero, empty) if stage == 'action' or model.config.predicts_gripper else
        model._classification(result['ready_logits'], batch.get('ready_label'), 'ready_label'))
    orientation, orientation_count = ((zero, empty) if stage in ('action', 'release') else
        model.orientation_loss(result['orientation_delta'], batch.get('orientation_target'),
                               batch.get('orientation_mask'), batch.get('orientation_axis')))
    c = model.config
    return dict(loss=diffusion+c.contact_weight*contact+c.ready_weight*ready+c.orientation_weight*orientation
                    +c.alignment_weight*alignment,
        diffusion=diffusion, contact=contact, ready=ready, orientation=orientation, alignment=alignment,
        action_count=action_count, contact_count=contact_count, ready_count=ready_count,
        orientation_count=orientation_count, alignment_count=alignment_count)
