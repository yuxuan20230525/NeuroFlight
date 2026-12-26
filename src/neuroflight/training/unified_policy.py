"""A single trainable policy for stationary and time-varying references."""
from copy import deepcopy

import torch
from torch import nn

from .precision_policy import PrecisionPolicy


def _centered_mean(net, head, trim, features):
    # Same latent function, evaluated at the requested state and the physical trim.
    # Center before the bias-free head so no learned output bias can cancel itself.
    latent = net(torch.cat((features, trim)))
    return head(latent[:-1] - latent[-1:])


def _validate(obs, dimensions=23):
    if obs.ndim != 2 or obs.shape[-1] != dimensions or not torch.isfinite(obs).all():
        raise ValueError(f"统一 Actor 需要完整的 {dimensions} 维有限状态和参考指令。")
    if (torch.any((obs[:, 3:7].square().sum(1) - 1).abs() > 1e-4)
            or torch.any((obs[:, 17:19].square().sum(1) - 1).abs() > 1e-4)
            or torch.any((obs[:, 13:17] < 0) | (obs[:, 13:17] > 1.00001))):
        raise ValueError("四元数、航向编码或旋翼转速比无效。")


class FlightActor(nn.Module):
    """Standalone deterministic inference. Contains no value model or teacher."""
    def __init__(self, policy):
        super().__init__()
        self.features = deepcopy(policy.features_extractor)
        self.net = deepcopy(policy.mlp_extractor.policy_net)
        self.head = deepcopy(policy.action_net)
        self.register_buffer("trim", policy.trim.detach().clone())

    def forward(self, obs):
        _validate(obs, self.features.features_dim)
        return _centered_mean(self.net, self.head, self.trim, self.features(obs)).clamp(-1., 1.)


class UnifiedPolicy(PrecisionPolicy):
    """SB3 uses this same distribution for sampling, log-probabilities and predict."""
    _allowed_dimensions = (23,)

    def __init__(self, *args, motion, **kwargs):
        if not motion or any(k in motion for k in ("hold_anchor", "blend_speed_m_s", "blend_rate_rad_s")):
            raise ValueError("统一 Actor 不接受冻结分支或控制权混合参数。")
        super().__init__(*args, motion=motion, **kwargs)
        if self.features_dim not in self._allowed_dimensions or self.action_space.shape != (4,):
            dimensions = " / ".join(map(str, self._allowed_dimensions))
            raise ValueError(f"统一 Actor 需要 {dimensions} 维输入和四路推力。")

    def _build(self, lr_schedule):
        super()._build(lr_schedule)
        self.action_net.register_parameter("bias", None)
        self.optimizer = self.optimizer_class(self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs)

    def _distribution(self, features, obs):
        _validate(obs, self.features_dim)
        mean = _centered_mean(self.mlp_extractor.policy_net, self.action_net, self.trim, features)
        return self.action_dist.proba_distribution(mean, self.state_std(obs).log())

    def export_actor(self) -> FlightActor:
        return FlightActor(self).eval()
