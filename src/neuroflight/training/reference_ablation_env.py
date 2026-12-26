"""Observation variants for the isolated reference-preview PPO comparison."""

from math import isclose, isfinite, remainder, tau

import numpy as np
import torch
from gymnasium import spaces
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from neuroflight.envs.goal_v2 import PositionYawEnv

from .precision_policy import HeadingFeatures
from .reference_contract import LOOKAHEAD_S, WIDTHS, YAW_DIMENSIONS, YAW_LOOKAHEAD_S
from .unified_policy import UnifiedPolicy


ABLATION_DIMENSIONS = (23, 26, 27, 30)
SUPPORTED = (*ABLATION_DIMENSIONS, YAW_DIMENSIONS)
DEFAULT_LOOKAHEAD_S = LOOKAHEAD_S


def make_position_yaw_environment(*, configuration, task, config):
    """Share the frozen observation contract between training and evaluation."""
    version = config.get("reference_observation_version")
    if version is not None:
        if version not in WIDTHS:
            raise ValueError("未知的参考预判观测契约。")
        return ReferenceAblationEnv(configuration=configuration, task=task, dimensions=WIDTHS[version])
    return PositionYawEnv(configuration=configuration, task=task)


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


class ReferenceAblationEnv(PositionYawEnv):
    """Append derivatives of the scheduled reference and one future offset in SI units.

    Entries 0–22 match the production unified Actor. The appended XYZ terms
    use world Z-up before any neural feature transform. The final offset is
    future reference position minus current reference position, so a stationary
    reference adds no duplicate position error.
    """

    def __init__(self, *, configuration, task, dimensions, lookahead_s=DEFAULT_LOOKAHEAD_S):
        route = task.get("trajectory", {})
        if (not task.get("unified") and
                not (route.get("motion") and route.get("variant") == "velocity"
                     and not route.get("guidance", {}).get("enabled"))):
            raise ValueError("预判观测需要带参考速度和航向角速度的轨迹，且补偿须关闭。")
        if type(dimensions) is not int or dimensions not in SUPPORTED:
            raise ValueError("预判对照实验仅支持 23、26、27、30 或 32 维观测。")
        if not isfinite(lookahead_s) or lookahead_s <= 0:
            raise ValueError("前视时间必须为有限正数。")
        super().__init__(configuration=configuration, task=task)
        self.dimensions = dimensions
        self.yaw_steps = round(YAW_LOOKAHEAD_S / self.control_dt_s)
        self.lookahead_steps = round(lookahead_s / self.control_dt_s)
        if (dimensions == YAW_DIMENSIONS and not isclose(
                self.yaw_steps * self.control_dt_s, YAW_LOOKAHEAD_S, abs_tol=1e-12)):
            self.close()
            raise ValueError("航向前视时间须为控制周期的正整数倍。")
        if (self.lookahead_steps < 1 or
                not isclose(self.lookahead_steps * self.control_dt_s, lookahead_s, abs_tol=1e-12)):
            self.close()
            raise ValueError("前视时间必须是控制周期的正整数倍。")
        if dimensions > 23:
            extra = dimensions - 23
            self.observation_space = spaces.Box(
                np.pad(self.observation_space.low, (0, extra), constant_values=-np.inf),
                np.pad(self.observation_space.high, (0, extra), constant_values=np.inf),
                dtype=np.float32,
            )

    def _observation(self, state):
        base = super()._observation(state)
        if self.dimensions == 23:
            return base

        route = self.tracking.route
        step = self._decision
        inverse_interval = 0.5 / self.control_dt_s
        # The route clamps samples to its start and end. Computing the derivative
        # of yaw rate avoids a discontinuity at the wrap between ±π.
        before_velocity = route.at(step - 1)[1]
        after_velocity = route.at(step + 1)[1]
        extra = [(after - before) * inverse_interval
                 for before, after in zip(before_velocity, after_velocity, strict=True)]
        if self.dimensions >= 27:
            before_rate = route.yaw_at(step - 1)[1]
            after_rate = route.yaw_at(step + 1)[1]
            extra.append((after_rate - before_rate) * inverse_interval)
        if self.dimensions >= 30:
            present = route.at(step)[0]
            future = route.at(step + self.lookahead_steps)[0]
            extra.extend(b - a for a, b in zip(present, future, strict=True))

        if self.dimensions == YAW_DIMENSIONS:
            # Planned references only. Constant-rate turns have zero innovation.
            yaw, rate = route.yaw_at(step)
            ahead, future_rate = route.yaw_at(step + self.yaw_steps)
            extra.extend((remainder(ahead - yaw, tau) - YAW_LOOKAHEAD_S * rate, future_rate - rate))

        extension = np.asarray(extra, dtype=np.float32)
        if not np.isfinite(extension).all():
            raise ValueError("预判对照实验的参考导数和前视位移必须有限。")
        return np.concatenate((base, extension))
