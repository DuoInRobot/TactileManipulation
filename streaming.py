"""Reuse timestamp-keyed frame caches with the matching snapshot encoder API.

Time embeddings are rebuilt relative to the current snapshot; CNN content is
cached by source timestamp. GRU always consumes exactly the trained past window
from zero hidden state, matching this package's offline dataset.
"""
import numpy as np
import torch
from placement_multimodal_dp.streaming import SnapshotFeatureCache as _SharedFeatureCache


class SnapshotFeatureCache(_SharedFeatureCache):
    """Pass cached pre-GRU and pre-time-encoding features to temporal gating."""

    @torch.inference_mode()
    def observations(self, stamp, batch):
        if not getattr(self.policy.config, 'temporal_gating', False):
            return super().observations(stamp, batch)
        visual, nv = self._frames(self.visual, batch['rgb_ns'], batch['rgb'], self.policy.visual.encode_frames)
        tactile, nt = self._frames(self.tactile, batch['tactile_ns'], batch['shear'], self.policy.tactile.encode_frames)
        self.visual_encoded += nv
        self.tactile_encoded += nt

        def times(stamps):
            return self._tensor((np.asarray(stamps, np.int64)-int(stamp)).astype(np.float64)/1e9)[None]

        reference = self._tensor(np.zeros(1, np.float64))
        vt = times(batch['rgb_ns'])
        positioned = self.policy.visual.position_tokens(visual, vt, reference)
        obs = self.policy.encode_observations(None, None, times(batch['tactile_ns']),
            self._tensor(batch['state']), times(batch['state_ns']), reference,
            vision_tokens=positioned, vision_times=vt, vision_content=visual, frame_features=tactile)
        return obs, dict(new_rgb_features=nv, new_tactile_features=nt,
            total_rgb_features=self.visual_encoded, total_tactile_features=self.tactile_encoded)

__all__=['SnapshotFeatureCache']
