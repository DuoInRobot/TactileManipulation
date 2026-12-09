"""Past-only feature differences for modality gating and action memory.

No contact-stage weight targets, future predictions, GRU differences or window
statistics. Differences retain their signed CNN/content-feature magnitudes.
"""
import math
from numbers import Real

import torch
from torch import nn


def endpoint_difference(features, times, window_s):
    """Return latest-minus-past CNN features, actual interval and validity.

    Inputs are [B,T,C] and increasing relative seconds [B,T]. The reference is
    the latest available frame; select the last frame <= reference-window_s.
    This sample-and-hold rule does not interpolate a future endpoint or assume
    that 200ms always equals ten recorded frames. Insufficient history returns
    zero difference/interval and valid=False. The endpoint selection is discrete;
    gradients still flow to both selected feature vectors.
    """
    if (isinstance(window_s, bool) or not isinstance(window_s, Real)
            or not math.isfinite(window_s) or window_s <= 0):
        raise ValueError('difference_window_s must be finite and positive')
    if (not torch.is_tensor(features) or features.ndim != 3 or features.shape[0] < 1
            or not features.is_floating_point() or not bool(torch.isfinite(features).all())
            or not torch.is_tensor(times) or times.shape != features.shape[:2]
            or times.device != features.device or times.dtype not in (torch.float32, torch.float64)
            or not bool(torch.isfinite(times).all())
            or not bool((times[:, 1:] > times[:, :-1]).all())):
        raise ValueError('endpoint features/times must be finite [B,T,C]/increasing [B,T]')
    b, count, width = features.shape
    zero = features.new_zeros(b, width)
    if count < 2:
        return zero, times.new_zeros(b), torch.zeros(b, device=features.device, dtype=torch.bool)
    boundary = times[:, -1]-window_s
    # Subtraction such as -0.01-0.2 can lie one representable value below an
    # independently recorded -0.21. Include that same mathematical endpoint,
    # without a frame-sized tolerance or interpolation from later samples.
    boundary = torch.nextafter(boundary, torch.full_like(boundary, float('inf')))[:, None].contiguous()
    index = torch.searchsorted(times.contiguous(), boundary, right=True)[:, 0]-1
    valid = index >= 0
    index = index.clamp_min(0)
    rows = torch.arange(b, device=features.device)
    delta = torch.where(valid[:, None], features[:, -1]-features[rows, index], zero)
    interval = torch.where(valid, times[:, -1]-times[rows, index], times.new_zeros(b))
    return delta, interval, valid


class TemporalGateFeatures(nn.Module):
    """Tactile history/change/logit, or the historical four-summary gate.

    A bias-free projection of the paired raw CNN difference (256 -> d -> d)
    is shared by gating and the optional extra action-memory token. An absent
    or exactly zero difference stays zero. Historical mode retains its visual,
    state and timing summaries for strict checkpoint compatibility.
    """
    def __init__(self, config):
        super().__init__()
        self.window_s = config.difference_window_s
        self.tactile_only = config.tactile_only_gating
        self.tactile_projection = nn.Sequential(
            nn.Linear(2*config.tactile_features, config.d_model, bias=False), nn.SiLU(),
            nn.Linear(config.d_model, config.d_model, bias=False))

    def summaries(self, obs):
        """Use raw CNN/content features, never time-encoded tokens or GRU deltas."""
        tactile_delta, tactile_interval, tactile_valid = self._tactile_difference(obs)
        if self.tactile_only:
            return dict(tactile_delta=tactile_delta, tactile_valid=tactile_valid)
        content = obs.vision_content.mean(-2)
        visual = content[:, -1]
        visual_delta = torch.zeros_like(visual)
        visual_interval = obs.snapshot_time.new_zeros(len(visual))
        visual_valid = torch.zeros(len(visual), device=visual.device, dtype=torch.bool)
        if content.shape[1] > 1:
            visual_delta = content[:, -1]-content[:, -2]
            visual_interval = obs.vision_times[:, -1]-obs.vision_times[:, -2]
            visual_valid = torch.ones_like(visual_valid)
        visual_age = obs.snapshot_time-obs.vision_times[:, -1]
        tactile_age = (obs.snapshot_time-obs.tactile_times[:, -1] if obs.tactile_times.shape[1]
                       else obs.snapshot_time.new_zeros(len(visual)))
        # Duration/age scalars are dimensionless after division by the window.
        # Validity is explicit: no history is different from observed zero motion.
        timing = torch.stack((visual_age/self.window_s, tactile_age/self.window_s,
            visual_interval/self.window_s, tactile_interval/self.window_s,
            visual_valid.to(visual_age.dtype), tactile_valid.to(visual_age.dtype)), -1).to(visual.dtype)
        return dict(visual=visual, vision_delta=visual_delta,
                    tactile_delta=tactile_delta, tactile_valid=tactile_valid, timing=timing)

    def _tactile_difference(self, obs):
        return endpoint_difference(obs.tactile_frame_features, obs.tactile_times, self.window_s)

    def projected_difference(self, obs):
        """保留动作分支的触觉差分，无需构建门控输入。"""
        delta, _, valid = self._tactile_difference(obs)
        return self.tactile_projection(delta), valid

    def forward(self, obs, h, state, contact_logits, *, return_difference=False):
        """Return context, optionally with the same projected delta and validity.

        The validity flag masks unavailable action memory; it is deliberately
        not a learned gate input in tactile-only mode. No visual/state/timing
        summaries are even evaluated in that mode.
        """
        features = self.summaries(obs)
        difference = self.tactile_projection(features['tactile_delta'])
        context = (torch.cat((h, difference, contact_logits[:, None]), -1)
            if self.tactile_only else torch.cat((features['visual'], features['vision_delta'], h,
                difference, state, contact_logits[:, None], features['timing']), -1))
        if return_difference:
            return context, difference, features['tactile_valid']
        return context
