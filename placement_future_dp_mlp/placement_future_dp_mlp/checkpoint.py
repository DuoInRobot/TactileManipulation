"""Strict deployment bundles with explicit normalization and label provenance.

Loading never falls back to random weights, downloads a backbone, or supplies
missing training statistics. The sole random fixture is the explicitly called
in-memory :func:`demo_bundle`, which is marked for simulation only.
"""
import copy
from collections.abc import Mapping
from dataclasses import asdict, fields
import math
from numbers import Integral, Real

import numpy as np
import torch

from .config import FutureDPConfig
from .geometry import ACTION_CONVENTION, GRIPPER_ACTION_CONVENTION


MODEL_TYPE = 'future_dp_mlp'
SCHEMA_VERSION = 1
LABEL_SEMANTICS = dict(contact='object_table_contact',
                       ready='fixed_progressive_release_final_stable_placement',
    orientation='current_tcp_local_remaining_successful_pre_release_rotation_rad',
    alignment='masked_generated_future_tilt_normal_alignment_v1')
DIRECT_LABEL_SEMANTICS = {key: value for key, value in LABEL_SEMANTICS.items() if key != 'ready'} | {
    'gripper_action': GRIPPER_ACTION_CONVENTION}
TACTILE_PAIRING = 'advance_both_v1'
STATE_FUSION = 'causal_event_hold_v1'


def _mapping(value, name, required=()):
    if not isinstance(value, Mapping):
        raise ValueError(f'{name} must be a mapping')
    missing = set(required) - value.keys()
    if missing:
        raise ValueError(f'{name} missing required fields: {", ".join(sorted(missing))}')
    return value


def _integer(value, name, minimum, maximum=None):
    if (isinstance(value, bool) or not isinstance(value, Integral) or value < minimum
            or (maximum is not None and value > maximum)):
        suffix = f'..{maximum}' if maximum is not None else ' or greater'
        raise ValueError(f'{name} must be an integer {minimum}{suffix}')
    return int(value)


def _real(value, name, minimum=None, maximum=None, positive=False):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not math.isfinite(value) or (positive and value <= 0)
            or (minimum is not None and value < minimum)
            or (maximum is not None and value > maximum)):
        raise ValueError(f'{name} must be a finite real value in its valid range')
    return float(value)


def _array(value, shape, name, positive=False):
    try:
        if torch.is_tensor(value):
            value = value.detach().cpu().numpy()
        array = np.asarray(value)
        valid = (array.shape == shape and array.dtype.kind in 'iuf'
                 and np.isfinite(array).all() and (not positive or (array > 0).all()))
    except (TypeError, ValueError):
        valid = False
    if not valid:
        kind = 'finite positive' if positive else 'finite'
        raise ValueError(f'{name} must have shape {shape} and {kind} real values')
    return array.astype(np.float64).tolist()


def validate_bundle(saved, allow_synthetic=False):
    """Validate the entire deployment schema before any model construction.

    Return an independent copy with ordinary Python numeric metadata. State
    tensor names/shapes/dtypes are additionally checked against the configured
    architecture by :func:`load_bundle`, then loaded with ``strict=True``.
    """
    required = ('schema_version', 'model_type', 'artifact_kind', 'model_config', 'model',
                'stats', 'deployment', 'robot_frames', 'label_semantics', 'training_metadata')
    _mapping(saved, 'bundle', required)
    if type(saved['schema_version']) is not int or saved['schema_version'] != SCHEMA_VERSION:
        raise ValueError(f'schema_version must be {SCHEMA_VERSION}')
    if saved['model_type'] != MODEL_TYPE:
        raise ValueError(f'model_type must be {MODEL_TYPE!r}')
    kind = saved['artifact_kind']
    if kind not in ('trained_policy', 'synthetic_test'):
        raise ValueError('artifact_kind must be trained_policy or synthetic_test')
    if kind == 'synthetic_test' and not allow_synthetic:
        raise ValueError('synthetic_test artifacts require explicit simulation mode')
    metadata = _mapping(saved['training_metadata'], 'training_metadata', ('steps',))
    steps = _integer(metadata['steps'], 'training_metadata.steps', 0)
    if (kind == 'trained_policy' and steps <= 0) or (kind == 'synthetic_test' and steps < 0):
        raise ValueError('trained_policy requires positive training_metadata.steps; synthetic_test requires nonnegative steps')

    config_fields = {field.name for field in fields(FutureDPConfig)}
    config_values = dict(_mapping(saved['model_config'], 'model_config'))
    config_values.setdefault('contact_gating', True)
    config_values.setdefault('action_dim', 6)
    config_values.setdefault('tactile_activation_threshold', None)
    config_values.setdefault('tactile_downsample', 1)
    spatial_revision = dict(tactile_queries_vision=False, tactile_grid=4, vision_feature_stride=32)
    if not spatial_revision.keys() & config_values.keys():
        config_values.update(spatial_revision)
    tactile_revision = {'tactile_only_gating', 'tactile_difference_token'}
    # Both previous generations lack this entire pair. A partial pair is an
    # incomplete new schema, never permission to guess an architecture.
    if tactile_revision.isdisjoint(config_values):
        config_values.update(tactile_only_gating=False, tactile_difference_token=False)
    additions = {'temporal_gating', 'difference_window_s', 'normalize_modality_features'}
    # Only the completely historical schema is migrated. A partially specified
    # new architecture must not silently acquire defaults or random parameters.
    if additions.isdisjoint(config_values):
        _mapping(config_values, 'model_config', config_fields-additions)
        config_values = dict(config_values, temporal_gating=False,
                             difference_window_s=.2, normalize_modality_features=False)
    else:
        _mapping(config_values, 'model_config', config_fields)
    if set(config_values) != config_fields:
        raise ValueError('model_config contains unsupported fields')
    config = FutureDPConfig(**config_values)
    if config.state_dim != 7:
        raise ValueError('live model_config.state_dim must be 7')

    stats = _mapping(saved['stats'], 'stats', ('state', 'action', 'shear'))
    normalized_stats = {}
    for name, shape, center, scale in [('state', (7,), 'center', 'scale'),
                                        ('action', (config.action_dim,), 'center', 'scale'),
                                        ('shear', (2, 2), 'mean', 'std')]:
        group = _mapping(stats[name], f'stats.{name}', (center, scale))
        normalized_stats[name] = {
            center: _array(group[center], shape, f'stats.{name}.{center}'),
            scale: _array(group[scale], shape, f'stats.{name}.{scale}', positive=True)}

    deployment_fields = ('rgb_size', 'rgb_frames', 'tactile_steps', 'shear_shape',
                         'orientation_reference', 'action_convention', 'tactile_pairing',
                         'state_fusion', 'state_steps')
    deployment = _mapping(saved['deployment'], 'deployment', deployment_fields)
    normalized_deployment = dict(deployment)
    for name, low, high in [('rgb_size', 32, 512), ('rgb_frames', 1, 16), ('tactile_steps', 1, 128), ('state_steps', 4, 4)]:
        normalized_deployment[name] = _integer(deployment[name], f'deployment.{name}', low, high)
    shape = deployment['shear_shape']
    if not isinstance(shape, (list, tuple, np.ndarray)) or np.shape(shape) != (2,):
        raise ValueError('deployment.shear_shape must be [H,W]')
    normalized_deployment['shear_shape'] = [
        _integer(value, 'deployment.shear_shape', 1) for value in shape]
    normalized_deployment['orientation_reference'] = _array(
        deployment['orientation_reference'], (3,), 'deployment.orientation_reference')
    for name, expected in [('action_convention', ACTION_CONVENTION),
                           ('tactile_pairing', TACTILE_PAIRING), ('state_fusion', STATE_FUSION)]:
        if deployment[name] != expected:
            raise ValueError(f'deployment.{name} must be {expected!r}')
    if config.predicts_gripper:
        if (deployment.get('gripper_action') != GRIPPER_ACTION_CONVENTION or 'release' in deployment
                or metadata.get('release_supervised', False)):
            raise ValueError('7D deployment requires direct gripper action semantics')
    else:
        release = _mapping(deployment.get('release'), 'deployment.release',
                           ('threshold', 'confirm_steps', 'opening_rate'))
        normalized_deployment['release'] = dict(
            threshold=_real(release['threshold'], 'deployment.release.threshold', 0., 1.),
            confirm_steps=_integer(release['confirm_steps'], 'deployment.release.confirm_steps', 1),
            opening_rate=_real(release['opening_rate'], 'deployment.release.opening_rate', positive=True))

    robot_frames = _mapping(saved['robot_frames'], 'robot_frames', ('tool_frame', 'work_frame'))
    normalized_frames = {}
    for name in ('tool_frame', 'work_frame'):
        frame = _mapping(robot_frames[name], f'robot_frames.{name}', ('name', 'pose', 'payload', 'x', 'y', 'z'))
        if not isinstance(frame['name'], str) or not frame['name'].strip():
            raise ValueError(f'robot_frames.{name}.name must be nonempty')
        normalized_frames[name] = dict(frame)
        normalized_frames[name]['pose'] = _array(frame['pose'], (6,), f'robot_frames.{name}.pose')
        for key in ('payload', 'x', 'y', 'z'):
            normalized_frames[name][key] = _real(frame[key], f'robot_frames.{name}.{key}')

    expected_semantics = DIRECT_LABEL_SEMANTICS if config.predicts_gripper else LABEL_SEMANTICS
    semantics = _mapping(saved['label_semantics'], 'label_semantics', expected_semantics)
    for name, expected in expected_semantics.items():
        if semantics[name] != expected:
            raise ValueError(f'label_semantics.{name} must be {expected!r}')
    state = _mapping(saved['model'], 'model')
    if not state:
        raise ValueError('model state_dict must be nonempty')
    for name, tensor in state.items():
        if (not isinstance(name, str) or not torch.is_tensor(tensor)
                or tensor.layout != torch.strided or tensor.is_complex()
                or not bool(torch.isfinite(tensor).all())):
            raise ValueError(f'model state_dict tensor {name!r} must be finite and real')

    result = copy.deepcopy(dict(saved))
    result['model_config'] = {field.name: (getattr(config, field.name))
                              for field in fields(FutureDPConfig)}
    result['stats'] = normalized_stats
    result['deployment'] = copy.deepcopy(normalized_deployment)
    result['robot_frames'] = copy.deepcopy(normalized_frames)
    result['training_metadata']['steps'] = steps
    return result


def load_bundle(path, device='cpu', allow_synthetic=False):
    """Load a complete local bundle and return ``(eval_policy, saved_dict)``."""
    saved = validate_bundle(torch.load(path, map_location='cpu', weights_only=True),
                            allow_synthetic=allow_synthetic)
    from .model import FutureDiffusionPolicy
    model = FutureDiffusionPolicy(FutureDPConfig(**saved['model_config']), visual_weights=None)
    expected = model.state_dict()
    state = saved['model']
    if set(state) != set(expected):
        missing, extra = sorted(set(expected) - set(state)), sorted(set(state) - set(expected))
        raise ValueError(f'model state_dict keys differ: missing={missing}, unexpected={extra}')
    for name, tensor in expected.items():
        if state[name].shape != tensor.shape or state[name].dtype != tensor.dtype:
            raise ValueError(f'model state_dict shape or dtype differs for {name}')
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), saved


def build_bundle(model, stats, deployment, robot_frames, training_metadata,
                 artifact_kind='trained_policy'):
    """Construct a complete serializable bundle without writing any file."""
    if not isinstance(getattr(model, 'config', None), FutureDPConfig):
        raise TypeError('model must provide a FutureDPConfig')
    semantics = DIRECT_LABEL_SEMANTICS if model.config.predicts_gripper else LABEL_SEMANTICS
    bundle = dict(schema_version=SCHEMA_VERSION, model_type=MODEL_TYPE,
                  artifact_kind=artifact_kind, model_config=asdict(model.config),
                  model={name: tensor.detach().cpu().clone() for name, tensor in model.state_dict().items()},
                  stats=copy.deepcopy(stats), deployment=copy.deepcopy(deployment),
                  robot_frames=copy.deepcopy(robot_frames), label_semantics=dict(semantics),
                  training_metadata=copy.deepcopy(training_metadata))
    return validate_bundle(bundle, allow_synthetic=artifact_kind == 'synthetic_test')


def demo_bundle():
    """Create an in-memory random fixture for explicit offline simulation only."""
    from .model import FutureDiffusionPolicy
    config = FutureDPConfig(d_model=16, n_heads=2, n_layers=1, horizon=16,
        tactile_features=8, tactile_hidden=16, vision_grid=1,
        num_train_timesteps=8, num_inference_steps=2,
        control_hz=15., tactile_hz=50., vision_hz=5.)
    model = FutureDiffusionPolicy(config, visual_weights=None).eval()
    stats = dict(state=dict(center=[0.] * 7, scale=[1.] * 7),
                 action=dict(center=[0.] * 6, scale=[1.] * 6),
                 shear=dict(mean=[[0., 0.], [0., 0.]], std=[[1., 1.], [1., 1.]]))
    deployment = dict(rgb_size=32, rgb_frames=2, tactile_steps=32, state_steps=4,
        shear_shape=[120, 160], orientation_reference=[3.05, .01, -.67],
        action_convention=ACTION_CONVENTION, tactile_pairing=TACTILE_PAIRING,
        state_fusion=STATE_FUSION, release=dict(threshold=.8, confirm_steps=3, opening_rate=.5))
    frames = {key: dict(name=name, pose=[0.] * 6, payload=0., x=0., y=0., z=0.)
              for key, name in [('tool_frame', 'Arm_Tip'), ('work_frame', 'World')]}
    return build_bundle(model, stats, deployment, frames,
                        dict(steps=0, provenance='random in-memory offline simulation fixture'),
                        artifact_kind='synthetic_test')


__all__ = ['ACTION_CONVENTION', 'MODEL_TYPE', 'SCHEMA_VERSION', 'LABEL_SEMANTICS',
           'load_bundle', 'validate_bundle', 'build_bundle', 'demo_bundle']
