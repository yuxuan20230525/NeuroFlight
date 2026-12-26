"""Schedule built-in PPO experiments through the standard per-user training slot."""

from pathlib import Path
from typing import Literal

from neuroflight.training.manager import control_experiment, experiment_registry, start_experiment


class PPOExperiments:
    """Manage persistent PPO runs. No user callback crosses the worker boundary."""

    def __init__(self, data_dir: str | Path | None = None):
        self._registry = experiment_registry(None if data_dir is None else Path(data_dir))

    def start(self, *, steps: int, seed: int, goal_task: dict | None = None,
              goal_task_v2: dict | None = None, cpu_threads: int | None = None,
              name: str | None = None) -> dict:
        """Submit a fresh goal-conditioned PPO experiment and return its initial state."""
        if goal_task is None and goal_task_v2 is None:
            goal_task = {}
        return start_experiment(
            self._registry, algo="ppo", steps=steps, seed=seed, cpu_threads=cpu_threads,
            goal_task=goal_task, goal_task_v2=goal_task_v2,
            metadata={"display_name": name} if name is not None else None,
        )

    def status(self, run_id: str) -> dict:
        """Return the persisted details in the same format as the workbench."""
        result = self._registry.detail(run_id)
        if result["algo"] != "ppo":
            raise ValueError("此接口只支持 PPO 实验。")
        return result

    def control(self, run_id: str, action: Literal["pause", "resume", "stop"]) -> dict:
        """Request a safe state transition. Poll status() for completion."""
        self.status(run_id)
        return control_experiment(self._registry, run_id, action)
