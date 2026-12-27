"""Policy-side transforms. Legacy imports remain valid for existing checkpoints."""
import torch
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from neuroflight.envs.reference import (
    ABLATION_DIMENSIONS, SUPPORTED, DEFAULT_LOOKAHEAD_S, ReferenceAblationEnv,
    LOOKAHEAD_S, WIDTHS, YAW_DIMENSIONS, YAW_LOOKAHEAD_S, make_position_yaw_environment,
)
from .precision_policy import HeadingFeatures
from .unified_policy import UnifiedPolicy


class ReferenceAblationFeatures(HeadingFeatures):
    """Use the production heading frame for both existing and appended inputs."""

    def __init__(self, observation_space):
        if observation_space.shape not in tuple((n,) for n in SUPPORTED):
            raise ValueError("预判特征提取器仅支持 23、26、27、30 或 32 维观测。")
        BaseFeaturesExtractor.__init__(self, observation_space, observation_space.shape[0])

    def forward(self, obs):
        base = super().forward(obs[:, :23])
        if self.features_dim == 23:
            return base

        x, y, z, w = obs[:, 3:7].unbind(1)
        heading = torch.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
        c, s = heading.cos(), heading.sin()

        def rotate(start):
            a, b, height = obs[:, start:start + 3].unbind(1)
            return torch.stack((c * a + s * b, c * b - s * a, height), dim=1)

        parts = [base, rotate(23)]
        if self.features_dim >= 27:
            parts.append(obs[:, 26:27])
        if self.features_dim >= 30:
            parts.append(rotate(27))
        if self.features_dim == YAW_DIMENSIONS:
            parts.append(obs[:, 30:32])
        return torch.cat(parts, dim=1)


class ReferenceAblationPolicy(UnifiedPolicy):
    """The unified policy with a wider observation and an unchanged action distribution."""

    _heading_features_class = ReferenceAblationFeatures
    _allowed_dimensions = SUPPORTED
