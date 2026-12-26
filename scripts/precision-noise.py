"""Isolate one second of virtual trim-action noise from all learned policy outputs."""
from argparse import ArgumentParser
from contextlib import closing
from pathlib import Path
import json

import numpy as np

from neuroflight.envs.goal_v2 import PositionYawEnv
from neuroflight.training.artifacts import training_data_directory, write_json
from neuroflight.training.checkpoints import config_sha256
from neuroflight.training.managed_config import freeze_config, resolve_frozen_configuration


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--output", default="precision-validation/noise.json")
    args = parser.parse_args()
    root = training_data_directory()
    path = root / args.output
    if root not in path.resolve().parents or path.exists():
        parser.error("请选择实验盘内未使用的输出文件。")
    task = json.loads((Path(__file__).resolve().parents[1] / "configs/precision-ppo.json").read_text())
    # Use exactly the configured hold period. No earlier approach or feedback.
    config = freeze_config(algo="ppo", steps=256, seed=42, goal_task_v2={**task, "max_episode_steps": 50})
    frozen = config["goal_task_v2"]
    sample = dict(initial_position_m=[0., 0., 1.], target_position_m=[0., 0., 1.],
                  initial_linear_velocity_world_m_s=[0., 0., 0.], target_yaw_rad=config["scene"]["initial_rpy_rad"][2])
    results = dict(config_sha256=config_sha256(config), config=config, sample=sample, trials=[])
    with closing(PositionYawEnv(configuration=resolve_frozen_configuration(config), task=frozen)) as env:
        for sigma in (0.00004, frozen["precision"]["noise"]["near_std"]):
            rows = []
            for seed in range(591101, 591201):
                env.reset(seed=seed, options=sample)
                rng = np.random.default_rng(seed)
                peak = 0.
                for _ in range(env.max_episode_steps):
                    obs, _, ended, cutoff, info = env.step(rng.normal(0., sigma, 4))
                    peak = max(peak, float(np.linalg.norm(obs[10:13])))
                    if ended or cutoff:
                        break
                metrics = info["episode_metrics"]
                rows.append(dict(seed=seed, success=metrics["task_success"],
                                 angular_success=metrics["angular_speed_success"], peak_rad_s=peak))
            summary = dict(std=sigma, successes=sum(row["success"] for row in rows),
                           max_peak_rad_s=max(row["peak_rad_s"] for row in rows))
            print(summary)
            results["trials"].append({**summary, "rows": rows})
    path.parent.mkdir(exist_ok=True)
    write_json(path, results)


if __name__ == "__main__":
    main()
