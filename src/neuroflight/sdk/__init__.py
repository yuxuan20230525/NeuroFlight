"""Public extension points for trusted local Python code and PyBullet DIRECT."""

from .simulation import Transition, make_env, run_episode
from neuroflight.envs.reference import VERSION as POSITION_PREVIEW
from neuroflight.envs.reference import YAW_VERSION as YAW_PREVIEW

__all__ = ["POSITION_PREVIEW", "YAW_PREVIEW", "PPOExperiments", "Transition", "make_env", "run_episode"]


def __getattr__(name):
    if name == "PPOExperiments":
        from .training import PPOExperiments
        return PPOExperiments
    raise AttributeError(name)
