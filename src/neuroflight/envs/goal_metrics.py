"""Online hold detection and per-episode metrics shared by training and evaluation."""

from math import acos, ceil, degrees

import numpy as np


class PositionEpisode:
    def __init__(self, start, target, arrival: dict, horizon: int, control_dt_s: float, trim_thrust, actual_thrust):
        self.start = tuple(start)
        self.target = tuple(target)
        distance = np.subtract(target, start)
        length = np.linalg.norm(distance)
        self.direction = distance / length if length > 1e-12 else None
        self.overshoot_m = 0.0 if self.direction is not None else None
        self.arrival = arrival
        self.hold_steps = ceil(self.arrival["hold_s"] / control_dt_s - 1e-12)
        self.horizon = horizon
        self.previous_action = np.zeros(4)
        self.previous_thrust_command = np.asarray(trim_thrust)
        self.previous_actual_thrust = np.asarray(actual_thrust)
        self.stable_steps = 0
        self.arrival_time_s = None
        self.samples = []

    def record(self, state, up_component, action, commands, thrusts, position_error_m, elapsed):
        tilt_deg = degrees(acos(up_component))
        linear_speed = np.linalg.norm(state.linear_velocity_world)
        angular_speed = np.linalg.norm(state.angular_velocity_body)
        delta_action = action - self.previous_action
        delta_command = commands - self.previous_thrust_command
        delta_actual = thrusts - self.previous_actual_thrust
        self.samples.append((
            position_error_m, tilt_deg, linear_speed, angular_speed,
            np.mean((delta_command / elapsed) ** 2), np.mean((delta_actual / elapsed) ** 2),
            np.mean((delta_action / elapsed) ** 2),
        ))
        if self.direction is not None:
            across_goal = np.dot(np.subtract(state.position_world, self.target), self.direction)
            self.overshoot_m = max(self.overshoot_m, float(across_goal))
        stable = (
            position_error_m <= self.arrival["position_m"] and linear_speed <= self.arrival["linear_speed_m_s"]
            and tilt_deg <= self.arrival["tilt_deg"] and angular_speed <= self.arrival["angular_speed_rad_s"]
        )
        self.stable_steps = self.stable_steps + 1 if stable else 0
        arrival_event = self.arrival_time_s is None and self.stable_steps >= self.hold_steps
        if arrival_event:
            self.arrival_time_s = state.time_s
        self.previous_action = action
        self.previous_thrust_command = commands
        self.previous_actual_thrust = thrusts
        return float(np.mean(delta_action**2)), arrival_event

    def summarize(self, *, completed_horizon: bool, stage: int):
        errors, tilts, linear, angular, command_rate2, thrust_rate2, action_rate2 = np.asarray(self.samples).T

        def rms(values):
            return float(np.sqrt(np.mean(values**2))) if values.size else None

        # The middle window is located by the configured horizon, even for an early failure.
        middle = max(0, (self.horizon - 100) // 2)
        steady = float(np.mean(errors[-100:]))
        hover_success = completed_horizon and self.stable_steps >= self.hold_steps
        task_success = hover_success and self.arrival_time_s is not None
        return {
            "position_rmse_m": rms(errors),
            "first_100_position_rmse_m": rms(errors[:100]),
            "middle_100_position_rmse_m": rms(errors[middle:middle + 100]),
            "last_100_position_rmse_m": rms(errors[-100:]),
            "steady_state_error_m": steady,
            "tilt_rms_deg": rms(tilts),
            "linear_speed_rms_m_s": rms(linear),
            "angular_speed_rms_rad_s": rms(angular),
            "thrust_command_rate_rms_n_s": float(np.sqrt(np.mean(command_rate2))),
            "thrust_rate_rms_n_s": float(np.sqrt(np.mean(thrust_rate2))),
            "action_rate_rms_per_s": float(np.sqrt(np.mean(action_rate2))),
            "arrival_time_s": self.arrival_time_s,
            "overshoot_m": self.overshoot_m,
            "hover_success": hover_success,
            "task_success": task_success,
            "position_precision_success": completed_horizon and steady <= self.arrival["position_m"],
            "completed_horizon": completed_horizon,
            "full_500_step_success": task_success and len(errors) == 500,
            "curriculum_stage": stage,
            "target_position_m": list(self.target),
            "initial_position_m": list(self.start),
        }
