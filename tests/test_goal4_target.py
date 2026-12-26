from math import dist, exp

import numpy as np
import pytest

from neuroflight.configuration import builtin_scene, builtin_vehicle
from neuroflight.envs.hover import HOVER_TARGET_M, HoverEnv
from neuroflight.training.managed_config import (
    CONFIG_VERSION, LEGACY_CONFIG_VERSION, effective_target_position, freeze_config, resolve_frozen_configuration,
)


def test_custom_target_controls_observation_reward_and_error_without_moving_spawn():
    target = [0.0, 0.0, 1.4]
    config = freeze_config(algo="ppo", steps=256, seed=42, target_position_m=target)
    target[2] = 2.0
    assert config["format_version"] == CONFIG_VERSION
    assert config["target_position_m"] == [0.0, 0.0, 1.4]
    assert config["scene"]["initial_position_m"] == [0.0, 0.0, 1.0]
    resolved = resolve_frozen_configuration(config)
    effective_target = effective_target_position(config)

    with HoverEnv(configuration=resolved, target_position_m=effective_target) as env:
        observation, info = env.reset(seed=42)
        assert info["position_world"][2] == pytest.approx(1.0, abs=0.05)
        assert info["position_error_m"] == pytest.approx(dist(info["position_world"], effective_target))
        assert observation[:3] == pytest.approx(np.subtract(info["position_world"], effective_target))

        observation, info = env.reset(options={"nominal": True})
        assert info["position_world"] == pytest.approx((0, 0, 1))
        assert observation[:3] == pytest.approx([0.0, 0.0, -0.4])
        assert info["position_error_m"] == pytest.approx(0.4)
        observation, reward, terminated, truncated, info = env.step(np.zeros(4))
        assert not terminated and not truncated
        assert observation[:3] == pytest.approx([0.0, 0.0, -0.4])
        assert info["position_error_m"] == pytest.approx(0.4)
        assert reward == pytest.approx(exp(-0.4**2))


@pytest.mark.parametrize(("target", "message"), [
    ((0, 0), "三个有限数值"),
    ((0, 0, "1.4"), "三个有限数值"),
    ((True, 0, 1.4), "三个有限数值"),
    ((0, float("nan"), 1), "三个有限数值"),
    ((0, 0, float("inf")), "三个有限数值"),
    ((3.01, 0, 1), "仿真边界"),
    ((0, -3.01, 1), "仿真边界"),
    ((0, 0, -0.01), "仿真边界"),
    ((0, 0, 3.01), "仿真边界"),
    ((0, 0, 0.01), "水平离地"),
])
def test_invalid_target_is_rejected_in_frozen_config(target, message):
    with pytest.raises(ValueError, match=message):
        freeze_config(algo="ppo", steps=256, seed=42, target_position_m=target)


def test_legacy_snapshot_preserves_its_previous_default_and_validates_its_raw_schema():
    vehicle = builtin_vehicle()
    vehicle["center_of_mass_m"][2] = 1.5
    scene = builtin_scene()
    scene["initial_position_m"][2] = 2.5
    config = freeze_config(algo="sac", steps=256, seed=42, vehicle=vehicle, scene=scene,
                           target_position_m=[0, 0, 2.5])
    legacy = {**config, "format_version": LEGACY_CONFIG_VERSION}
    del legacy["target_position_m"]

    assert effective_target_position(legacy) == HOVER_TARGET_M
    resolved = resolve_frozen_configuration(legacy)
    with HoverEnv(configuration=resolved) as env:
        observation, info = env.reset(options={"nominal": True})
        assert info["position_world"][2] == pytest.approx(2.5)
        assert observation[2] == pytest.approx(1.5)
    assert "target_position_m" not in legacy
    with pytest.raises(ValueError, match="悬停目标字段"):
        resolve_frozen_configuration({**legacy, "format_version": CONFIG_VERSION})
    with pytest.raises(ValueError, match="水平离地"):
        freeze_config(algo="sac", steps=256, seed=42, vehicle=vehicle, scene=scene)
    continued = {**legacy, "format_version": CONFIG_VERSION, "steps": 512,
                 "target_position_m": list(HOVER_TARGET_M)}
    assert resolve_frozen_configuration(continued).airframe == resolved.airframe
