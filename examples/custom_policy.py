"""Use a local policy with two diagnostics on identical simulated transitions."""

import numpy as np

from neuroflight.sdk import Transition, run_episode


def altitude_policy(observation: np.ndarray) -> np.ndarray:
    # Only for level, vertical motion. A zero command means nominal hover thrust.
    height_error, vertical_speed = observation[2], observation[9]
    command = np.clip(0.4 * height_error - 0.25 * vertical_speed, -1.0, 1.0)
    return np.full(4, command, dtype=np.float32)


def alternative_reward(step: Transition) -> float:
    # Compare locally against the built-in score without touching training.
    return step.reward - 0.1 * step.info["position_error_m"]


if __name__ == "__main__":
    result = run_episode(
        altitude_policy, seed=42, reward=alternative_reward,
        metrics={"height_mae_m": lambda step: abs(step.next_observation[2])},
        options={"initial_position_m": [0, 0, 1], "target_position_m": [0, 0, 1.4]},
    )
    print(f"seed={result['seed']} steps={result['steps']} end={result['end_reason']}")
    print(f"return={result['episode_return']:.6f} custom={result['custom_return']:.6f}")
    print(f"height_mae_m={result['metric_means']['height_mae_m']:.6f}")
