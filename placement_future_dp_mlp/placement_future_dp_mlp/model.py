"""Timestamp-causal diffusion Transformer with optional contact gating.

Full-horizon DP with an independent release MLP. ``ready_head`` predicts: from the
current causal observations, predict whether starting the prescribed fixed
progressive release procedure will ultimately yield a successful stable
placement. Its score does not describe instantaneous placement stability.

No data loading, optimizer, checkpoint writes, downloads, or actuator commands.
Times are relative seconds on a common clock, not Unix/nanosecond integers.
"""
from dataclasses import dataclass
import math

import torch
from torch import nn
from torch.nn import functional as F
from diffusers import DDIMScheduler, DDPMScheduler

from .config import FutureDPConfig
from .encoders import ShearHistoryEncoder, VisionTokenEncoder
from .gating import TemporalGateFeatures


@dataclass
class ObservationTokens:
    """Encoded current snapshot; all history timestamps must be <= snapshot_time.

    Shapes: vision [B,V,d], tactile [B,T,d], tactile_times [B,T],
    state [B,S,state_dim], state_times [B,S], snapshot_time [B], optional
    vision_times [B,N_frames]. Vision tokens already contain time encodings.
    Temporal gating additionally requires pre-time-encoding vision_content
    [B,N_frames,G,d] and tactile_frame_features [B,T,2*tactile_features].
    snapshot_time is the decision snapshot, independent of the last camera time.
    Every future action is conditioned on this same bounded observation window.
    """
    vision: torch.Tensor
    tactile: torch.Tensor
    tactile_times: torch.Tensor
    state: torch.Tensor
    state_times: torch.Tensor
    snapshot_time: torch.Tensor
    vision_times: torch.Tensor | None = None
    # Content before temporal encoding is required only by temporal gating.
    # The fixed spatial positions from encode_frames are retained.
    # These tensors share the same history/source timestamps as the tokens.
    vision_content: torch.Tensor | None = None
    tactile_frame_features: torch.Tensor | None = None


@dataclass
class _PreparedQueries:
    """Observation-dependent work scoped to one forward/sampling call only."""
    vision: torch.Tensor
    tactile: torch.Tensor | None
    common: torch.Tensor
    self_mask: torch.Tensor
    tactile_mask: torch.Tensor | None
    has_tactile: torch.Tensor
    weights: tuple[torch.Tensor, ...] | None
    contact_logits: torch.Tensor
    latest_tactile: torch.Tensor
    state: torch.Tensor
    position: torch.Tensor
    orientation_delta: torch.Tensor
    ready_logits: torch.Tensor | None
    tactile_visual: tuple[torch.Tensor, ...] | None
    tactile_branch_active: torch.Tensor | None


def _times(value, shape, device, name):
    if (not torch.is_tensor(value) or value.shape != shape or value.device != device
            or value.dtype not in (torch.float32, torch.float64)
            or not bool(torch.isfinite(value).all())):
        raise ValueError(f'{name} must be finite relative seconds {shape} on {device}')
    if value.ndim == 2 and value.shape[1] > 1 and not bool((value[:, 1:] > value[:, :-1]).all()):
        raise ValueError(f'{name} must be strictly increasing')


def _embedding(value, width, dtype):
    """Sinusoidal embedding of scalar steps or relative wall-clock positions."""
    half = width // 2
    frequency = torch.exp(-math.log(10000.) * torch.arange(
        half, device=value.device, dtype=torch.float32) / max(half-1, 1))
    angles = value.float().unsqueeze(-1)*frequency
    return F.pad(torch.cat((angles.sin(), angles.cos()), -1), (0, width-2*half)).to(dtype)


def _latest(features, times, queries, allow_missing):
    """Right-sided causal sample-and-hold; never interpolate using future data."""
    b, a = queries.shape
    if features.shape[1] == 0:
        if not allow_missing:
            raise ValueError('At least one causal state sample is required per action query')
        return features.new_zeros(b, a, features.shape[-1]), queries.new_zeros((b, a), dtype=torch.bool)
    visible = times[:, None, :] <= queries[:, :, None]
    count = visible.sum(-1)
    has_value = count > 0
    if not allow_missing and not bool(has_value.all()):
        raise ValueError('At least one causal state sample is required per action query')
    index = (count-1).clamp_min(0).unsqueeze(-1).expand(-1, -1, features.shape[-1])
    selected = features.gather(1, index)
    return torch.where(has_value.unsqueeze(-1), selected, torch.zeros_like(selected)), has_value


class ContactGatedDecoderLayer(nn.Module):
    """Two attention responses with optional contact-conditioned weighting."""
    def __init__(self, config):
        super().__init__()
        d, heads, dropout = config.d_model, config.n_heads, config.dropout
        self.self_attention = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.visual_attention = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.tactile_attention = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.self_norm = nn.LayerNorm(d)
        self.cross_norm = nn.LayerNorm(d)
        self.ffn_norm = nn.LayerNorm(d)
        self.temporal_gating = config.temporal_gating
        self.gate = None
        if config.contact_gating:
            gate_width = (2*d+1 if config.tactile_only_gating else
                          4*d+config.state_dim+7 if self.temporal_gating else d+config.state_dim+2)
            self.gate = nn.Sequential(nn.Linear(gate_width, d), nn.SiLU(), nn.Linear(d, 2*d))
        self.modality_norm = (nn.LayerNorm(d, elementwise_affine=False)
                              if config.normalize_modality_features else nn.Identity())
        self.fusion = nn.Linear(2*d, d)
        self.ffn = nn.Sequential(nn.Linear(d, 4*d), nn.GELU(), nn.Dropout(dropout), nn.Linear(4*d, d))
        self.dropout = nn.Dropout(dropout)

    def modality_weights(self, h, state, contact_logits, gate_context=None):
        if self.temporal_gating:
            if gate_context is None:
                raise ValueError('Temporal gating requires an observation gate_context')
            inputs = gate_context
        else:
            inputs = torch.cat((h, state, contact_logits.unsqueeze(-1),
                                contact_logits.sigmoid().unsqueeze(-1)), -1)
        return self.gate(inputs).unflatten(-1, (2, h.shape[-1])).softmax(-2)

    def forward(self, query, vision, tactile, self_mask, tactile_mask, has_tactile, weights,
                tactile_visual=None):
        normalized = self.self_norm(query)
        attended, _ = self.self_attention(normalized, normalized, normalized,
                                          attn_mask=self_mask, need_weights=False)
        query = query + self.dropout(attended)
        normalized = self.cross_norm(query)
        visual, _ = self.visual_attention(normalized, vision, vision, need_weights=False)
        if tactile_visual is None:
            touch, _ = self.tactile_attention(normalized, tactile, tactile,
                                             attn_mask=tactile_mask, need_weights=False)
        else:
            touch = tactile_visual.expand_as(visual)
        # Independently normalize each modality over d, never over time or the
        # modality axis. Parameter-free LN cannot learn a compensating gain.
        if not isinstance(self.modality_norm, nn.Identity):
            visual, touch = self.modality_norm(torch.stack((visual, touch), -2)).unbind(-2)
        # The null token prevents an all-masked softmax; remove its entire
        # projected residual, including biases, when there is no tactile sample.
        touch = touch * has_tactile.unsqueeze(-1)
        if weights is not None:
            visual, touch = weights[..., 0, :]*visual, weights[..., 1, :]*touch
        fused = self.fusion(torch.cat((visual, touch), -1))
        query = query + self.dropout(fused)
        return query + self.dropout(self.ffn(self.ffn_norm(query)))


class OrientationCorrectionHead(nn.Module):
    """Current remaining TCP-local rotation in radians, from observations only."""
    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.visual_pool = nn.Linear(d, 1)
        self.mlp = nn.Sequential(nn.Linear(2*d+config.state_dim, d), nn.SiLU(), nn.Linear(d, 3))

    def forward(self, vision, tactile, state):
        pooled = (self.visual_pool(vision).softmax(1)*vision).sum(1)
        return self.mlp(torch.cat((pooled, tactile, state), -1))


class ReleaseOutcomeMLP(nn.Module):
    """Private observation fusion. No action Transformer, gates or noisy inputs."""
    def __init__(self, config):
        super().__init__()
        d = config.d_model
        self.visual_pool = nn.Linear(d, 1)
        self.mlp = nn.Sequential(nn.Linear(2*d+config.state_dim+3, d), nn.SiLU(), nn.Linear(d, 1))

    def forward(self, vision, tactile, state, orientation):
        pooled = (self.visual_pool(vision).softmax(1)*vision).sum(1)
        return self.mlp(torch.cat((pooled, tactile, state, orientation), -1)).squeeze(-1)


class FutureDiffusionPolicy(nn.Module):
    """One causal snapshot -> full common-anchor future plan + current scores.

    Future candidate action tokens can attend to each other; sensor inputs end
    at snapshot_time. The actor and release MLP share encoders and the predicted
    orientation condition, but no Transformer, gate or actor normalization.
    Outputs are normalized full-horizon targets, with an optional gripper axis.
    """
    ACTION_MODULES = ('action_projection', 'state_projection', 'diffusion_embedding',
                      'action_orientation_projection', 'blocks', 'final_norm', 'action_head', 'gate_features')
    RELEASE_MODULES = ('ready_head',)
    SHARED_MODULES = ('visual', 'tactile', 'contact_head', 'orientation_head')

    def __init__(self, config=None, visual_weights=None):
        super().__init__()
        self.config = config if config is not None else FutureDPConfig()
        if not isinstance(self.config, FutureDPConfig):
            raise TypeError('config must be FutureDPConfig')
        c = self.config; d = c.d_model
        self.visual = VisionTokenEncoder(c, weights=visual_weights)
        self.tactile = ShearHistoryEncoder(c)
        self.contact_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, 1))
        self.orientation_head = OrientationCorrectionHead(c)
        self.ready_head = None if c.predicts_gripper else ReleaseOutcomeMLP(c)
        if c.predicts_gripper:
            self.RELEASE_MODULES = ()
        self.action_projection = nn.Linear(c.action_dim, d)
        self.state_projection = nn.Linear(c.state_dim, d)
        self.action_orientation_projection = nn.Sequential(nn.Linear(3, d), nn.SiLU(), nn.Linear(d, d))
        nn.init.zeros_(self.action_orientation_projection[-1].weight)
        nn.init.zeros_(self.action_orientation_projection[-1].bias)
        self.diffusion_embedding = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))
        self.null_tactile = nn.Parameter(torch.zeros(1, 1, d))
        self.blocks = nn.ModuleList(ContactGatedDecoderLayer(c) for _ in range(c.n_layers))
        self.final_norm = nn.LayerNorm(d)
        self.action_head = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, c.action_dim))
        use_temporal_features = c.temporal_gating and (c.contact_gating or c.tactile_difference_token)
        self.gate_features = TemporalGateFeatures(c) if use_temporal_features else nn.Identity()
        self.noise_scheduler = DDPMScheduler(num_train_timesteps=c.num_train_timesteps,
            beta_schedule='squaredcos_cap_v2', prediction_type='epsilon', clip_sample=False)

    def train(self, mode=True):
        super().train(mode)
        if mode:
            stage = getattr(self, '_training_stage', 'joint')
            frozen = (self.SHARED_MODULES + self.RELEASE_MODULES if stage == 'action'
                      else self.SHARED_MODULES + self.ACTION_MODULES if stage == 'release'
                      else self.ACTION_MODULES if stage == 'perception' else ())
            for name in frozen:
                getattr(self, name).eval()
        return self

    def encode_observations(self, rgb, shear, tactile_times, state, state_times,
                            snapshot_time, *, vision_tokens=None, vision_times=None,
                            frame_features=None, vision_content=None):
        """Encode one bounded history window; cached independent CNNs optional.

        vision_tokens must already include spatial and frame-time encodings for
        this snapshot. Cache spatial features separately if their age changes.
        The supplied tactile window runs from zero GRU state every call.
        Temporal gating also requires actual vision_times and the matching
        vision_content when cached tokens are supplied; the cached CNN feature
        sequence is reused for both the GRU and the 200ms endpoint difference.
        """
        if self.config.temporal_gating:
            if vision_times is None:
                raise ValueError('Temporal gating requires actual vision_times')
            if vision_content is None:
                if vision_tokens is not None:
                    raise ValueError('Temporal gating requires pre-time-encoding vision_content for cached tokens')
                vision_content = self.visual.encode_frames(rgb)
            vision = (vision_tokens if vision_tokens is not None else
                      self.visual.position_tokens(vision_content, vision_times, snapshot_time))
            if frame_features is None:
                frame_features = self.tactile.encode_frames(shear)
            tactile, _ = self.tactile.encode_history(frame_features)
        else:
            vision = (vision_tokens if vision_tokens is not None else
                      self.visual(rgb, vision_times=vision_times,
                                  reference_time=snapshot_time if vision_times is not None else None))
            tactile, _ = (self.tactile(shear) if frame_features is None
                          else self.tactile.encode_history(frame_features))
        result = ObservationTokens(vision, tactile, tactile_times, state, state_times,
            snapshot_time, vision_times, vision_content if self.config.temporal_gating else None,
            frame_features if self.config.temporal_gating else None)
        self._validate_observations(result)
        return result

    def _validate_observations(self, obs):
        if not isinstance(obs, ObservationTokens):
            raise TypeError('observations must be ObservationTokens')
        if not torch.is_tensor(obs.vision) or obs.vision.ndim != 3:
            raise ValueError('vision must be [B,V,d_model]')
        b = obs.vision.shape[0]; device = obs.vision.device
        if b < 1:
            raise ValueError('batch must be positive')
        for name, features, width, minimum in (
                ('vision', obs.vision, self.config.d_model, 1),
                ('tactile', obs.tactile, self.config.d_model, 0),
                ('state', obs.state, self.config.state_dim, 1)):
            if (not torch.is_tensor(features) or features.ndim != 3 or features.shape[0] != b
                    or features.shape[1] < minimum or features.shape[2] != width
                    or features.device != device or features.dtype != obs.vision.dtype
                    or not features.is_floating_point() or not bool(torch.isfinite(features).all())):
                raise ValueError(f'Invalid {name} feature shape, dtype, device or values')
        _times(obs.tactile_times, obs.tactile.shape[:2], device, 'tactile_times')
        _times(obs.state_times, obs.state.shape[:2], device, 'state_times')
        _times(obs.snapshot_time, (b,), device, 'snapshot_time')
        for times in (obs.tactile_times, obs.state_times):
            if not bool((times <= obs.snapshot_time[:, None]).all()):
                raise ValueError('Sensor observations must precede or equal snapshot_time')
        if obs.vision_times is not None:
            grid = self.config.vision_grid**2
            if obs.vision.shape[1] % grid:
                raise ValueError('vision must contain complete spatial frame grids')
            _times(obs.vision_times, (b, obs.vision.shape[1]//grid), device, 'vision_times')
            if not bool((obs.vision_times <= obs.snapshot_time[:, None]).all()):
                raise ValueError('vision_times must precede or equal snapshot_time')
        if self.config.temporal_gating:
            if obs.vision_times is None:
                raise ValueError('Temporal gating requires vision_times')
            for name, value, shape in (
                    ('vision_content', obs.vision_content,
                     (b, obs.vision_times.shape[1], self.config.vision_grid**2, self.config.d_model)),
                    ('tactile_frame_features', obs.tactile_frame_features,
                     (b, obs.tactile_times.shape[1], 2*self.config.tactile_features))):
                if (not torch.is_tensor(value) or value.shape != shape or value.device != device
                        or value.dtype != obs.vision.dtype or not bool(torch.isfinite(value).all())):
                    raise ValueError(f'Temporal gating requires finite {name} with shape {shape}')

    def _steps(self, step, b, device):
        step = torch.as_tensor(step, device=device)
        if step.ndim == 0:
            step = step.expand(b)
        if (step.shape != (b,) or step.dtype not in (torch.int32, torch.int64)
                or not bool(((step >= 0) & (step < self.config.num_train_timesteps)).all())):
            raise ValueError('diffusion_step must be integer scalar or [B] within schedule')
        return step

    def _validate_actions(self, action, obs):
        if (not torch.is_tensor(action) or action.shape != (len(obs.vision), self.config.horizon, self.config.action_dim)
                or action.device != obs.vision.device or action.dtype != obs.vision.dtype
                or not action.is_floating_point() or not bool(torch.isfinite(action).all())):
            raise ValueError(f'action must be finite floating [B,horizon,{self.config.action_dim}] on observation dtype/device')

    def _future_times(self, obs, action_times=None):
        expected = obs.snapshot_time[:, None] + torch.arange(1, self.config.horizon+1,
            device=obs.vision.device, dtype=obs.snapshot_time.dtype)[None]/self.config.control_hz
        if action_times is not None:
            _times(action_times, expected.shape, expected.device, 'action_times')
            if not torch.allclose(action_times.to(expected.dtype), expected, atol=1e-6, rtol=1e-6):
                raise ValueError('action_times must equal the full future grid after snapshot')
        return expected

    def _score_context(self, obs):
        self._validate_observations(obs)
        h, has_touch = _latest(obs.tactile, obs.tactile_times, obs.snapshot_time[:, None], True)
        h = h[:, 0]; state = obs.state[:, -1]
        contact = self.contact_head(h).squeeze(-1)
        orientation = self.orientation_head(obs.vision, h, state)
        ready = None if self.ready_head is None else self.ready_head(obs.vision, h, state, orientation)
        return h, has_touch, state, contact, orientation, ready

    def _extra_tactile_context(self, obs):
        """Optional additional K/V tokens and validity, owned by a subclass."""
        return None

    def _legacy_tactile_memory(self, obs, has_touch, actions, difference, valid):
        b, a = len(obs.vision), actions
        tactile_parts = [obs.tactile]
        mask_parts = [has_touch.new_zeros(b, a, obs.tactile.shape[1])]
        extra = self._extra_tactile_context(obs)
        if extra is not None:
            tokens, extra_valid = extra
            tactile_parts.append(tokens)
            mask_parts.append((~extra_valid)[:, None].expand(-1, a, -1))
            has_touch = has_touch | extra_valid.any(-1, keepdim=True)
        if difference is not None:
            tactile_parts.append(difference[:, None])
            mask_parts.append((~valid)[:, None, None].expand(-1, a, 1))
        tactile_parts.append(self.null_tactile.expand(b, -1, -1))
        mask_parts.append(has_touch.unsqueeze(-1))
        blocked = torch.cat(mask_parts, -1)
        heads = self.config.n_heads
        tactile_mask = blocked[:, None].expand(-1, heads, -1, -1).reshape(b*heads, a, -1)
        return torch.cat(tactile_parts, 1), tactile_mask, has_touch

    def _tactile_visual_responses(self, h, vision, difference, valid, active_rows):
        """逐层查询一次视觉，关闭的样本在拼接位置填零。"""
        query = h[:, None]
        if active_rows is not None:
            if not active_rows.numel():
                return (torch.zeros_like(query),)*len(self.blocks)
            query, vision = query[active_rows], vision[active_rows]
        responses = tuple(layer.tactile_attention(query, vision, vision, need_weights=False)[0]
                          for layer in self.blocks)
        if difference is not None:
            # 差分加在注意力响应上，Q 仍然只来自 GRU。
            delta = (difference * valid[:, None])[:, None]
            if active_rows is not None:
                delta = delta[active_rows]
            responses = tuple(response + delta for response in responses)
        if active_rows is not None:
            responses = tuple(response.new_zeros((len(h),1,h.shape[-1])).index_copy(0,active_rows,response)
                              for response in responses)
        return responses

    def _prepare_queries(self, obs, action_times, dtype):
        h, has_touch, state, contact, orientation, ready = self._score_context(obs)
        times = self._future_times(obs, action_times)
        a = times.shape[1]; c = self.config
        position = _embedding((times-obs.snapshot_time[:, None])*c.control_hz, c.d_model, dtype)
        common = (self.state_projection(state) + self.action_orientation_projection(orientation))[:, None] + position
        # Future action candidates jointly denoise; only past sensor memory is visible.
        self_mask = torch.zeros(a, a, dtype=torch.bool, device=times.device)
        tactile_branch_active = active_rows = None
        if c.tactile_activation_threshold is not None:
            # 开关由接触头的预测决定，训练和部署使用同一条规则。
            tactile_branch_active = has_touch[:,0] & (contact.sigmoid() > c.tactile_activation_threshold)
            active_rows = tactile_branch_active.nonzero(as_tuple=True)[0]
        has_touch = has_touch.expand(-1, a)
        difference = valid = None
        weights = None
        if c.contact_gating and c.temporal_gating:
            if c.tactile_difference_token:
                gate_context, difference, valid = self.gate_features(obs, h, state, contact, return_difference=True)
            else:
                gate_context = self.gate_features(obs, h, state, contact)
            weights = tuple(layer.modality_weights(h, state, contact, gate_context)
                [:, None].expand(-1, a, -1, -1) for layer in self.blocks)
        elif c.contact_gating:
            weights = tuple(layer.modality_weights(h[:, None].expand(-1, a, -1),
                state[:, None].expand(-1, a, -1), contact[:, None].expand(-1, a)) for layer in self.blocks)
        elif c.tactile_difference_token and (active_rows is None or active_rows.numel()):
            difference, valid = self.gate_features.projected_difference(obs)
        tactile_visual = None
        if c.tactile_queries_vision:
            tactile_visual = self._tactile_visual_responses(h, obs.vision, difference, valid, active_rows)
            tactile = tactile_mask = None
        else:
            tactile, tactile_mask, has_touch = self._legacy_tactile_memory(obs, has_touch, a, difference, valid)
        h = h[:, None].expand(-1, a, -1); state = state[:, None].expand(-1, a, -1)
        return _PreparedQueries(obs.vision, tactile, common, self_mask, tactile_mask,
            has_touch, weights, contact, h, state, position, orientation, ready, tactile_visual, tactile_branch_active)

    def _predict_epsilon(self, noisy_action, step, context):
        steps = self._steps(step, len(noisy_action), noisy_action.device)
        query = (self.action_projection(noisy_action) + context.common +
            self.diffusion_embedding(_embedding(steps, self.config.d_model, noisy_action.dtype))[:, None])
        responses = context.tactile_visual or (None,)*len(self.blocks)
        weights_by_layer = context.weights or (None,)*len(self.blocks)
        for layer, weights, response in zip(self.blocks, weights_by_layer, responses):
            query = layer(query, context.vision, context.tactile, context.self_mask,
                          context.tactile_mask, context.has_tactile, weights, response)
        return self.action_head(self.final_norm(query))

    @staticmethod
    def _predictions(epsilon, context):
        predictions = dict(epsilon=epsilon, contact_logits=context.contact_logits,
            contact_probability=context.contact_logits.sigmoid(), orientation_delta=context.orientation_delta)
        if context.ready_logits is not None:
            predictions.update(ready_logits=context.ready_logits, ready_probability=context.ready_logits.sigmoid())
        if context.weights is not None:
            predictions['gate_weights'] = torch.stack(context.weights)
        if context.tactile_branch_active is not None:
            predictions['tactile_branch_active'] = context.tactile_branch_active
        return predictions

    def forward(self, noisy_action, diffusion_step, observations, action_times=None):
        self._validate_observations(observations)
        self._validate_actions(noisy_action, observations)
        context = self._prepare_queries(observations, action_times, noisy_action.dtype)
        return self._predictions(self._predict_epsilon(noisy_action, diffusion_step, context), context)

    def predict_scores(self, observations):
        """One observation-only contact/orientation/outcome evaluation, no actor."""
        _, _, _, contact, orientation, ready = self._score_context(observations)
        predictions = dict(contact_logits=contact, contact_probability=contact.sigmoid(), orientation_delta=orientation)
        if ready is not None:
            predictions.update(ready_logits=ready, ready_probability=ready.sigmoid())
        return predictions

    def compute_loss(self, batch, generator=None):
        """Joint denoising, contact/outcome, orientation-head and action alignment.

        alignment_mask [B,H] explicitly selects reliable future aligned times.
        It reuses physical orientation_target/axis labels, never the head's own
        prediction as a target, and requires an explicit affine action inverse.
        Missing alignment labels return alignment_count=0. Forward and sampling
        interfaces are unchanged; the new geometry is a training objective only.
        """
        from .training import stage_loss
        return stage_loss(self, batch, 'joint', generator=generator)

    @torch.no_grad()
    def sample_actions(self, observations, action_times=None, initial_noise=None, generator=None):
        """Full H-step eta=0 DDIM. Scores/gates/orientation once per snapshot.

        No prefix extension, visual-block reset, fixed block noise or actuator
        loop. The caller rolls forward using fresh observations on its schedule.
        """
        if self.training:
            raise ValueError('sample_actions requires model.eval()')
        self._validate_observations(observations)
        times = self._future_times(observations, action_times)
        if initial_noise is None:
            value = torch.randn((len(observations.vision), self.config.horizon, self.config.action_dim),
                device=observations.vision.device, dtype=observations.vision.dtype, generator=generator)
        else:
            value = initial_noise.clone()
        self._validate_actions(value, observations)
        context = self._prepare_queries(observations, times, value.dtype)
        scheduler = DDIMScheduler.from_config(self.noise_scheduler.config)
        scheduler.set_timesteps(self.config.num_inference_steps, device=value.device)
        for step in scheduler.timesteps:
            epsilon = self._predict_epsilon(value, step, context)
            value = scheduler.step(epsilon, step, value, eta=0.).prev_sample
        return dict(action=value, action_times=times,
                    epsilon_timestep=scheduler.timesteps[-1].clone(), **self._predictions(epsilon, context))


    @staticmethod
    def _classification(logits, labels, name):
        if labels is None:
            return logits.sum()*0., logits.new_zeros((), dtype=torch.long)
        if (not torch.is_tensor(labels) or labels.shape != logits.shape or labels.device != logits.device
                or labels.dtype == torch.bool or labels.is_complex()
                or not bool(((labels == -1) | (labels == 0) | (labels == 1)).all())):
            raise ValueError(f'{name} must match logits with values -1, 0, 1')
        valid = labels != -1
        loss = (F.binary_cross_entropy_with_logits(logits[valid], labels[valid].to(logits.dtype))
                if bool(valid.any()) else logits.sum()*0.)
        return loss, valid.sum()


    def orientation_loss(self, prediction, target=None, mask=None, axis=None):
        """Masked Smooth L1 on a TCP-local remaining rotation vector in radians.

        ``target`` is [B,3], ``mask`` is bool [B]. Unknown rows may contain
        NaNs because they are selected out *before* arithmetic. When twist is
        weighted differently, ``axis`` must contain the unit table normal in
        the current TCP frame for every valid query. This avoids interpreting
        the local z coordinate as world yaw. Labels never condition a forward
        prediction; both policy branches always receive the head's own output.
        """
        if (not torch.is_tensor(prediction) or prediction.ndim != 2
                or prediction.shape[-1] != 3 or not prediction.is_floating_point()
                or not bool(torch.isfinite(prediction).all())):
            raise ValueError('orientation prediction must be finite floating [B,3]')
        zero = prediction.sum()*0.
        empty_count = prediction.new_zeros((), dtype=torch.long)
        if target is None and mask is None:
            return zero, empty_count
        if (not torch.is_tensor(target) or target.shape != prediction.shape
                or target.device != prediction.device or not target.is_floating_point()):
            raise ValueError('orientation_target must be floating [B,3] on prediction device')
        if (not torch.is_tensor(mask) or mask.shape != prediction.shape[:1]
                or mask.device != prediction.device or mask.dtype != torch.bool):
            raise ValueError('orientation_mask must be bool [B] on prediction device')
        count = mask.sum()
        if not bool(torch.isfinite(target[mask]).all()):
            raise ValueError('Valid orientation_target rows must be finite')
        if axis is not None:
            if (not torch.is_tensor(axis) or axis.shape != prediction.shape
                    or axis.device != prediction.device or not axis.is_floating_point()):
                raise ValueError('orientation_axis must be floating [B,3] on prediction device')
            valid_axis = axis[mask]
            if (not bool(torch.isfinite(valid_axis).all())
                    or not bool(torch.isclose(valid_axis.norm(dim=-1),
                        torch.ones_like(valid_axis[..., 0]), atol=1e-4, rtol=1e-4).all())):
                raise ValueError('Valid orientation_axis rows must be finite unit vectors')
        if not bool(count):
            return zero, count
        twist_weight = self.config.orientation_twist_weight
        if axis is None and twist_weight != 1.:
            raise ValueError('orientation_axis is required for tilt/twist weighting')
        error = prediction[mask]-target[mask]
        # Unit weighting means the ordinary three-coordinate objective. For
        # errors beyond the Huber transition, splitting into perpendicular and
        # parallel parts first would change this loss even when both weigh 1.
        if twist_weight == 1.:
            return F.smooth_l1_loss(error, torch.zeros_like(error)), count
        parallel = (error*valid_axis).sum(dim=-1, keepdim=True)*valid_axis
        perpendicular = error-parallel
        component_loss = (F.smooth_l1_loss(perpendicular, torch.zeros_like(perpendicular), reduction='none')
            + twist_weight*F.smooth_l1_loss(parallel, torch.zeros_like(parallel), reduction='none'))
        return component_loss.sum()/(3*count), count
