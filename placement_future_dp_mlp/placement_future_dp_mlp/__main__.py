"""Synthetic CPU forward/sampling example; no cameras, robot or training."""
import json
import torch
from . import FutureDPConfig, FutureDiffusionPolicy


def main():
    torch.set_num_threads(2)
    torch.manual_seed(7)
    config = FutureDPConfig(d_model=32, n_heads=4, n_layers=2, tactile_features=16,
        tactile_hidden=32, num_train_timesteps=20, num_inference_steps=2)
    model = FutureDiffusionPolicy(config).eval()
    with torch.inference_mode():
        obs = model.encode_observations(torch.randn(1, 2, 3, 64, 80),
            torch.randn(1, 8, 2, 2, 240, 320),
            torch.arange(-7, 1).float()[None]/50,
            torch.randn(1, 4, 7), torch.arange(-3, 1).float()[None]/15,
            torch.zeros(1), vision_times=torch.tensor([[-.2, 0.]]))
        result = model.sample_actions(obs)
    print(json.dumps(dict(model='future_dp_mlp_v1', trained=False,
        action_shape=list(result['action'].shape),
        future_last_time_s=result['action_times'][0, -1].item(),
        orientation_shape=list(result['orientation_delta'].shape),
        release_probability_shape=list(result['ready_probability'].shape),
        vision_hz=config.vision_hz, action_hz=config.control_hz, tactile_hz=config.tactile_hz), indent=2))


if __name__ == '__main__':
    main()
