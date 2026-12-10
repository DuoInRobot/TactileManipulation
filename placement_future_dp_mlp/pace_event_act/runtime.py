"""ACT exponential temporal ensemble in normalized action space."""
from collections import deque
import math

import torch


class ChunkEnsemble:
    def __init__(self, decay=.01):
        if not 0 <= decay < math.inf:
            raise ValueError("decay must be finite and nonnegative")
        self.decay = decay
        self.reset()

    def reset(self):
        self.chunks = deque()
        self.step = 0

    def update(self, chunk):
        if chunk.ndim != 2 or not len(chunk):
            raise ValueError("Expected one corrected chunk [H,Da] per control step")
        self.chunks.append((self.step, chunk.detach()))
        while self.step - self.chunks[0][0] >= len(self.chunks[0][1]):
            self.chunks.popleft()
        candidates = torch.stack([value[self.step-start] for start, value in self.chunks
                                  if self.step-start < len(value)])
        # Original ACT convention: first (oldest) overlapping prediction has rank 0.
        rank = torch.arange(len(candidates), device=chunk.device, dtype=chunk.dtype)
        self.step += 1
        return ((-self.decay * rank).softmax(0)[:, None] * candidates).sum(0)


@torch.inference_mode()
def predict_step(model, obs, ensemble, stats, use_event=True):
    if model.training:
        raise ValueError("Deployment requires model.eval()")
    device = next(model.parameters()).device
    inputs = {k: None if v is None else v.unsqueeze(0).to(device) for k, v in obs.items()}
    out = model(**inputs, use_event=use_event)
    value = ensemble.update(out["corrected"][0])
    physical = value * value.new_tensor(stats["action"]["std"]) + value.new_tensor(stats["action"]["mean"])
    return physical, out
