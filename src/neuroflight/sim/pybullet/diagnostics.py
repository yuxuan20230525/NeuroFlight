"""Repeatable physics checks for the Goal 1 command line."""

from math import ceil, exp

import numpy as np

from .airframe import Airframe
from .world import QuadrotorSimulation


def require(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def check_physics(airframe: Airframe) -> dict:
    hover = np.full(4, airframe.hover_thrust)
    with QuadrotorSimulation(airframe) as sim:
        initial = sim.snapshot()
        maximum = np.array(sim.max_thrusts)
        boosted = hover + 0.25 * (maximum - hover)
        hover_steps = ceil(5 / airframe.physics_dt)
        stationary = sim.step(hover, substeps=hover_steps)
        hover_error = float(np.linalg.norm(np.subtract(stationary.position_world, initial.position_world)))
        require(hover_error <= 1e-4, "nominal hover position drift exceeded 0.1 mm")
        require(np.allclose(stationary.angular_velocity_body, (0, 0, 0), atol=1e-6),
                "nominal hover produced unbalanced body torque")

        sim.reset()
        climbed = sim.step(boosted, substeps=ceil(0.5 / airframe.physics_dt))
        climb_m = climbed.position_world[2] - initial.position_world[2]
        require(climb_m > 0.05, "collective thrust did not produce climb")

        sim.reset()
        for _ in range(ceil(2 / airframe.physics_dt)):
            falling = sim.step((0, 0, 0, 0))
            if falling.ground_contact:
                break
        require(falling.ground_contact, "zero thrust did not produce ground contact")

        for index, rotor in enumerate(airframe.rotors):
            sim.reset()
            targets = hover.copy()
            targets[index] = boosted[index]
            turned = sim.step(targets)
            x, y, _ = np.subtract(rotor.position, airframe.com)
            signs = np.sign([y, -x, rotor.yaw_sign])
            require(np.array_equal(np.sign(turned.angular_velocity_body), signs),
                    f"unexpected body angular response for virtual rotor {index}")

        sim.reset()
        accelerating = sim.step(maximum)
        slowing = sim.step((0, 0, 0, 0))
        for index, rotor in enumerate(airframe.rotors):
            before = initial.rotor_speeds_rad_s[index]
            a = exp(-airframe.physics_dt / rotor.time_constant_up)
            b = exp(-airframe.physics_dt / rotor.time_constant_down)
            expected_up = a * before + (1 - a) * rotor.max_speed
            require(abs(accelerating.rotor_speeds_rad_s[index] - expected_up) < 1e-6,
                    f"acceleration time constant mismatch for virtual rotor {index}")
            require(abs(slowing.rotor_speeds_rad_s[index] - b * expected_up) < 1e-6,
                    f"deceleration time constant mismatch for virtual rotor {index}")

        with QuadrotorSimulation(airframe) as peer:
            before = peer.snapshot()
            sim.reset(position=(1, 0, 1))
            sim.step(boosted)
            require(peer.snapshot() == before, "stepping one Bullet world changed a second world")
            sim.close()
            sim.close()
            require(peer.step(hover).step == before.step + 1, "closing one Bullet client closed its peer")

    return {
        "profile": airframe.name,
        "fixed_step_s": airframe.physics_dt,
        "hover_substeps": hover_steps,
        "hover_error_m": hover_error,
        "collective_climb_m": climb_m,
        "ground_contact_s": falling.time_s,
        "checks": ["hover", "climb", "ground_contact", "rotor_torque", "motor_response", "client_isolation"],
    }
