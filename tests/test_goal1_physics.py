from dataclasses import FrozenInstanceError, replace
import json
import os
import subprocess
import sys

import numpy as np
import pybullet as bullet
import pytest

from neuroflight.sim.pybullet.airframe import load_airframe
from neuroflight.sim.pybullet.diagnostics import check_physics
from neuroflight.sim.pybullet.world import QuadrotorSimulation, rotation


@pytest.mark.parametrize("profile", ["x500", "generic"])
def test_physics_diagnostics(profile):
    result = check_physics(load_airframe(profile))
    assert result["profile"] == profile
    assert result["fixed_step_s"] == 0.004
    assert result["hover_substeps"] == 1250
    assert result["hover_error_m"] <= 1e-4
    assert result["collective_climb_m"] > 0.05
    assert 0 < result["ground_contact_s"] < 2
    assert len(result["checks"]) == 6


def test_fixed_step_free_fall_and_read_only_snapshot():
    airframe = load_airframe("x500")
    with QuadrotorSimulation(airframe) as sim:
        start = sim.reset(rotor_speeds=(0, 0, 0, 0))
        state = sim.step((0, 0, 0, 0), substeps=10)
        assert state.step == 10
        assert state.time_s == pytest.approx(0.04)
        assert state.linear_velocity_world == pytest.approx((0, 0, -0.392))
        assert state.position_world == pytest.approx((0, 0, 1 - 9.8 * 0.004**2 * 55))
        assert start.step == 0 and start.position_world == (0, 0, 1)
        with pytest.raises(FrozenInstanceError):
            state.step = 4


@pytest.mark.parametrize("targets", [(0, 0, 0), (0, 0, 0, np.nan), (0, 0, 0, np.inf),
                                     (0, 0, 0, -1), (0, 0, 0, 50), ("0", "0", "0", "0")])
def test_invalid_thrust_does_not_advance(targets):
    with QuadrotorSimulation(load_airframe()) as sim:
        before = sim.snapshot()
        with pytest.raises(ValueError):
            sim.step(targets)
        assert sim.snapshot() == before


def test_reset_validation_and_close_lifecycle():
    sim = QuadrotorSimulation(load_airframe())
    with sim:
        before = sim.snapshot()
        with pytest.raises(ValueError, match="nonzero"):
            sim.reset(orientation=(0, 0, 0, 0))
        with pytest.raises(ValueError, match="speed outside"):
            sim.reset(rotor_speeds=(-1, 0, 0, 0))
        with pytest.raises(ValueError, match="positive integer"):
            sim.step((0, 0, 0, 0), substeps=0)
        assert sim.snapshot() == before
        orientation = np.array([0.0, 0.0, 0.0, 2.0])
        assert sim.reset(orientation=orientation).orientation_xyzw == (0, 0, 0, 1)
        np.testing.assert_array_equal(orientation, [0, 0, 0, 2])
    sim.close()
    assert not sim.is_open
    with pytest.raises(RuntimeError, match="closed"):
        sim.snapshot()


def test_interleaved_clients_replay_same_inputs():
    airframe = load_airframe()
    hover = airframe.hover_thrust
    rng = np.random.default_rng(42)
    with QuadrotorSimulation(airframe) as left, QuadrotorSimulation(airframe) as right:
        for action in rng.uniform(0.95, 1.05, size=(200, 4)) * hover:
            a = left.step(action, substeps=5)
            b = right.step(action, substeps=5)
            assert a == b
        assert a.step == 1000
        right.reset()
        assert left.snapshot() == a


def test_rotated_principal_inertia_returns_body_pose_and_velocity():
    airframe = load_airframe("generic")
    inertia_frame = rotation(bullet.getQuaternionFromEuler((0.23, 0.41, -0.37)))
    inertia = inertia_frame @ np.diag([0.012, 0.014, 0.021]) @ inertia_frame.T
    airframe = replace(airframe, inertia=tuple(map(tuple, inertia)))
    orientation = bullet.getQuaternionFromEuler((0.19, -0.09, 0.20))
    with QuadrotorSimulation(airframe) as sim:
        state = sim.reset(orientation=orientation)
        np.testing.assert_allclose(state.orientation_xyzw, orientation, atol=1e-6)
        hover = airframe.hover_thrust
        target = [hover + 0.2, hover, hover, hover]
        moved = sim.step(target)
        rotor = airframe.rotors[0]
        thrust_delta = rotor.thrust_coefficient * moved.rotor_speeds_rad_s[0] ** 2 - hover
        x, y, _ = np.subtract(rotor.position, airframe.com)
        torque = thrust_delta * np.array([y, -x, rotor.yaw_sign * rotor.yaw_moment_per_thrust])
        expected = np.linalg.solve(inertia, torque) * airframe.physics_dt
        np.testing.assert_allclose(moved.angular_velocity_body, expected, atol=1e-7)


def test_installed_cli_works_away_from_checkout(tmp_path):
    env = dict(os.environ)
    env.pop("DISPLAY", None)
    result = subprocess.run(
        [sys.executable, "-m", "neuroflight", "smoke-physics", "--profile", "generic"],
        cwd=tmp_path, env=env, text=True, capture_output=True, check=True,
    )
    assert json.loads(result.stdout)["profile"] == "generic"

    missing_display = subprocess.run(
        [sys.executable, "-m", "neuroflight", "view-env", "--seconds", "1"],
        cwd=tmp_path, env=env, text=True, capture_output=True,
    )
    assert missing_display.returncode == 1
    assert "DISPLAY" in missing_display.stderr
