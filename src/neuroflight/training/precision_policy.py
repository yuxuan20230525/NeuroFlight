"""SB3 diagonal Gaussian with identical state conditioning for rollouts and PPO updates."""
from copy import deepcopy
from math import log, radians

import torch
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class HeadingFeatures(BaseFeaturesExtractor):
    """World telemetry stays unchanged. Only neural inputs use the current level heading."""
    def __init__(self, observation_space):
        if observation_space.shape not in ((19,), (22,), (23,)):
            raise ValueError("精度 PPO 仅支持 19、22 或 23 维观测。")
        super().__init__(observation_space, observation_space.shape[0])

    def forward(self, obs):
        x, y, z, w = obs[:, 3:7].unbind(1)
        heading = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
        c, s = heading.cos(), heading.sin()
        u, v = (heading/2).cos(), (heading/2).sin()
        def rotate(i):
            a, b = obs[:, i], obs[:, i+1]
            return c*a+s*b, c*b-s*a, obs[:, i+2]
        q = torch.stack((u*x+v*y, u*y-v*x, u*z-v*w, u*w+v*z), 1)
        q = torch.where(q[:, 3:] < 0, -q, q)
        base = torch.cat((torch.stack(rotate(0), 1), q, torch.stack(rotate(7), 1), obs[:, 10:19]), 1)
        if self.features_dim == 19:
            return base
        return torch.cat((base, torch.stack(rotate(19), 1), obs[:, 22:]), 1)


class PrecisionPolicy(ActorCriticPolicy):
    """Anchor the mean at trim. The learned far-field std smoothly contracts near the goal."""
    _heading_features_class = HeadingFeatures

    def __init__(self, *args, trim_ratios, criteria, noise, motion=None, **kwargs):
        super().__init__(*args, **kwargs, features_extractor_class=self._heading_features_class,
                         log_std_init=log(noise["initial_std"]))
        self.motion = motion
        if motion and motion.get("hold_anchor", False):
            # These parameters live in the checkpoint but outside the PPO optimizer.
            self.hold_actor = deepcopy(self.mlp_extractor.policy_net).requires_grad_(False)
            self.hold_head = deepcopy(self.action_net).requires_grad_(False)
        self.noise = noise
        self.criteria = criteria
        self.trim_ratios = trim_ratios
        limits = [criteria["position_m"], criteria["linear_speed_m_s"], radians(criteria["tilt_deg"]),
                  radians(criteria["yaw_error_deg"]), criteria["angular_speed_rad_s"]]
        self.register_buffer("limits", torch.tensor(limits, dtype=torch.float32), persistent=False)
        self.register_buffer("widths", torch.tensor(noise["widths"]), persistent=False)
        self.register_buffer("trim", torch.tensor([[0.]*6+[1.]+[0.]*6+list(trim_ratios)+[0.,1.]+[0.]*(self.features_dim-19)],
                                                   dtype=torch.float32), persistent=False)

    def _get_constructor_parameters(self):
        data = super()._get_constructor_parameters()
        data.pop("features_extractor_class", None)
        data.pop("log_std_init", None)
        return dict(data, trim_ratios=self.trim_ratios, criteria=self.criteria, noise=self.noise, motion=self.motion)

    def state_std(self, obs):
        norm = torch.linalg.vector_norm
        tilt = 2*torch.asin(norm(obs[:, 3:5], dim=1).clamp_max(1))
        yaw = torch.atan2(obs[:, 17], obs[:, 18]).abs()
        omega = obs[:, 10:13]
        if self.motion:
            x,y,z,w = obs[:,3:7].unbind(1)
            up = torch.stack((2*(x*z-w*y),2*(y*z+w*x),1-2*(x*x+y*y)),1)
            omega = omega - obs[:,22:23]*up
        velocity = obs[:,7:10] - (obs[:,19:22] if obs.shape[1] >= 22 else 0.)
        errors = torch.stack((norm(obs[:, :3], dim=1), norm(velocity,dim=1),
                              tilt, yaw, norm(omega, dim=1)), 1)
        distance = ((errors-self.limits)/self.widths).amax(1, keepdim=True).clamp(0, 1)
        near = self.noise["near_std"]
        far = self.log_std.clamp(log(near), log(self.noise["max_std"])).exp()
        return near + (far-near)*distance.square()

    def _distribution(self, features, obs):
        # One shared function for sampling, log-probability replay and predict().
        latent = self.mlp_extractor.forward_actor(torch.cat((features, self.trim)))
        raw = self.action_net(latent)
        mean = raw[:-1]-raw[-1:]
        if self.motion and self.motion["hold_anchor"]:
            # Blend only in the deceleration zone. At a stationary command the
            # distribution mean is exactly the frozen controller, even after resume.
            frozen = self.hold_head(self.hold_actor(torch.cat((features,self.trim))))
            speed = torch.linalg.vector_norm(obs[:,19:22],dim=1,keepdim=True)
            fraction = torch.maximum(speed/self.motion["blend_speed_m_s"],
                                     obs[:,22:23].abs()/self.motion["blend_rate_rad_s"]).clamp_max(1)
            mean = torch.lerp(frozen[:-1]-frozen[-1:],mean,fraction.square()*(3-2*fraction))
        return self.action_dist.proba_distribution(mean, self.state_std(obs).log())

    def get_distribution(self, obs):
        return self._distribution(self.extract_features(obs), obs)

    def _both(self, obs):
        features = self.extract_features(obs)
        return self._distribution(features, obs), self.value_net(self.mlp_extractor.forward_critic(features))

    def forward(self, obs, deterministic=False):
        dist, values = self._both(obs)
        actions = dist.get_actions(deterministic=deterministic)
        return actions, values, dist.log_prob(actions)

    def evaluate_actions(self, obs, actions):
        dist, values = self._both(obs)
        return values, dist.log_prob(actions), dist.entropy()
