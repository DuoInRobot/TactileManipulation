"""Independent future DP dimensions and nominal asynchronous input rates."""
from dataclasses import dataclass
import math
from numbers import Integral, Real


@dataclass
class FutureDPConfig:
    """Model dimensions, loss weights, and nominal sensor rates.

    Inputs carry explicit timestamps; the nominal rates do not resample them.
    Vision weights are an explicit encoder/policy constructor argument so that
    serializing this configuration never creates a dependency on a local file.
    """

    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    horizon: int = 16
    state_dim: int = 7
    tactile_features: int = 128
    tactile_hidden: int = 256
    vision_grid: int = 4
    vision_feature_stride: int = 32
    tactile_grid: int = 4
    tactile_downsample: int = 1
    tactile_queries_vision: bool = False
    dropout: float = 0.0
    num_train_timesteps: int = 100
    num_inference_steps: int = 10
    contact_weight: float = 0.2
    ready_weight: float = 1.0
    orientation_weight: float = 1.0
    orientation_twist_weight: float = 0.1
    alignment_weight: float = 1.0
    vision_hz: float = 5.0
    tactile_hz: float = 50.0
    control_hz: float = 15.0
    # Compatibility defaults for already trained bundles. config.json opts new
    # training into the independently selectable temporal gate and fusion norm.
    temporal_gating: bool = False
    difference_window_s: float = 0.2
    normalize_modality_features: bool = False
    # Opt-in revision: old temporal bundles keep their 526D gate and GRU-only
    # action memory. New training explicitly enables both changes in config.json.
    tactile_only_gating: bool = False
    tactile_difference_token: bool = False
    contact_gating: bool = True
    action_dim: int = 6
    tactile_activation_threshold: float | None = None

    @property
    def predicts_gripper(self):
        return self.action_dim == 7

    def __post_init__(self):
        if type(self.action_dim) is not int or self.action_dim not in (6, 7):
            raise ValueError('action_dim must be 6 (TCP) or 7 (TCP + gripper opening)')
        for name in ("d_model", "n_heads", "n_layers", "horizon", "state_dim",
                     "tactile_features", "tactile_hidden", "vision_grid", "vision_feature_stride",
                     "tactile_grid", "tactile_downsample",
                     "num_train_timesteps", "num_inference_steps"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
                raise ValueError(f"{name} must be a positive integer")
        if self.d_model % self.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        if self.vision_feature_stride not in (16, 32):
            raise ValueError('vision_feature_stride must be 16 or 32')
        if self.num_inference_steps > self.num_train_timesteps:
            raise ValueError("num_inference_steps must not exceed num_train_timesteps")
        for name in ('temporal_gating', 'normalize_modality_features',
                     'tactile_only_gating', 'tactile_difference_token', 'tactile_queries_vision', 'contact_gating'):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f'{name} must be bool')
        threshold = self.tactile_activation_threshold
        if threshold is not None:
            if isinstance(threshold, bool) or not isinstance(threshold, Real) or not 0. < threshold < 1.:
                raise ValueError('tactile_activation_threshold must be a probability in (0,1)')
            if not self.tactile_queries_vision or self.contact_gating:
                raise ValueError('Contact switch requires tactile_queries_vision and disabled contact_gating')
        if (self.tactile_only_gating or self.tactile_difference_token) and not self.temporal_gating:
            raise ValueError('Tactile-only gating and difference tokens require temporal_gating=True')
        if (isinstance(self.difference_window_s, bool) or not isinstance(self.difference_window_s, Real)
                or not math.isfinite(self.difference_window_s) or self.difference_window_s <= 0):
            raise ValueError('difference_window_s must be finite and positive')
        for name in ("dropout", "contact_weight", "ready_weight", "orientation_weight",
                     "orientation_twist_weight", "alignment_weight", "vision_hz",
                     "tactile_hz", "control_hz"):
            value = getattr(self, name)
            if (isinstance(value, bool) or not isinstance(value, Real)
                    or not math.isfinite(value)):
                raise ValueError(f"{name} must be a finite real number")
            if name == "dropout" and not 0 <= value < 1:
                raise ValueError("dropout must be in [0, 1)")
            if name.endswith("_weight") and value < 0:
                raise ValueError(f"{name} must be nonnegative")
            if name.endswith("_hz") and value <= 0:
                raise ValueError(f"{name} must be positive")
