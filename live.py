"""Native snapshots with timestamp-keyed, bounded CPU normalization caches."""
import numpy as np

from placement_multimodal_dp.live import SSLLiveHistory as _SharedHistory


class SSLLiveHistory(_SharedHistory):
    """Reuse immutable frame content while keeping each returned batch owned.

    The shared history owns all validation, pairing, event fusion and clocks.
    Float32 normalization keeps the training operation order, but only new
    source timestamps repeat that work. Stacking still creates an independent
    full trained window for the inference worker and optional input recorder.
    """

    def reset(self):
        super().reset()
        self._rgb_normalized = {}
        self._tactile_normalized = {}

    def append(self, meta, arrays):
        changed = super().append(meta, arrays)
        for cache, stamps in (
                (self._rgb_normalized, {row[0] for row in self.rgb}),
                (self._tactile_normalized,
                 {row[0] for row in list(self.tactile)[-self.tactile_steps:]})):
            for stamp in list(cache):
                if stamp not in stamps:
                    del cache[stamp]
        return changed

    @staticmethod
    def _normalize_rgb(frame):
        frame = frame.astype(np.float32)/255
        return (frame-np.array([.485, .456, .406], np.float32)[:, None, None])/np.array(
            [.229, .224, .225], np.float32)[:, None, None]

    def _normalize_tactile(self, frame):
        mean = np.asarray(self.stats['shear']['mean'], np.float32)[:, :, None, None]
        std = np.asarray(self.stats['shear']['std'], np.float32)[:, :, None, None]
        return (frame-mean)/std

    @staticmethod
    def _cached_stack(cache, rows, normalize):
        for stamp, frame in rows:
            if stamp not in cache:
                value = normalize(frame)
                value.setflags(write=False)
                cache[stamp] = value
        return np.stack([cache[stamp] for stamp, _ in rows])

    def batch(self):
        """Return exactly the shared history's complete, independently owned batch."""
        if not self.ready:
            raise ValueError(self.reason)
        tactile = list(self.tactile)[-self.tactile_steps:]
        states_history = list(self.states)[-self.state_steps:]
        rgb = self._cached_stack(self._rgb_normalized, list(self.rgb), self._normalize_rgb)
        shear = self._cached_stack(self._tactile_normalized,
            [(stamp, value) for stamp, _, value in tactile], self._normalize_tactile)
        states = np.stack([value for _, _, value in states_history]).astype(np.float32)
        states = (states-np.asarray(self.stats['state']['center'], np.float32))/np.asarray(
            self.stats['state']['scale'], np.float32)
        gripper_ns, gripper_opening = self._feedback[1]
        return dict(rgb=rgb[None], rgb_ns=np.array([stamp for stamp, _ in self.rgb], np.int64),
                    shear=shear[None],
                    tactile_ns=np.array([stamp for stamp, _, _ in tactile], np.int64),
                    tactile_source_ns=np.stack([sources for _, sources, _ in tactile]),
                    state=states[None], state_ns=np.array([stamp for stamp, _, _ in states_history], np.int64),
                    state_source_ns=np.stack([sources for _, sources, _ in states_history]),
                    base_pose=self._base_pose.copy(),
                    actual_opening_units=np.int64(round(float(gripper_opening)*1000)),
                    actual_opening_ns=np.int64(gripper_ns))


__all__ = ['SSLLiveHistory']
