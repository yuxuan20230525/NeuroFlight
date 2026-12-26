"""Small paired capacity sanity checks, sequential, no production experiment registration."""
from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory
from io import BytesIO
from zipfile import ZipFile
from statistics import fmean
import json

import torch

from neuroflight.training.artifacts import training_data_directory, write_json
from neuroflight.training.managed import train_managed
from neuroflight.training.managed_config import freeze_config, freeze_fork_config
from neuroflight.training.precision_review import review_course
from neuroflight.training.slots import training_slot


def weights(folder):
    with ZipFile(folder / "model.zip") as archive:
        return torch.load(BytesIO(archive.read("policy.pth")), weights_only=True)


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--steps", type=int, default=8192)
    p.add_argument("--output", default="precision-capacity.json")
    args = p.parse_args()
    root = training_data_directory()
    output = root / args.output
    if root not in output.resolve().parents or output.exists():
        p.error("需要实验盘上未使用的结果路径。")
    task = json.loads((Path(__file__).resolve().parents[1] / "configs/precision-ppo.json").read_text())
    rows = []
    with training_slot():
        for seed in (42, 419, 683):
            initial = freeze_config(algo="ppo", steps=args.steps, seed=seed, cpu_threads=1,
                                    checkpoint_interval=args.steps, goal_task_v2=task)
            for arch in [[64,32], [32,32], [64,64], [32,32,32]]:
                config = freeze_fork_config(initial, seed=seed, steps=args.steps, changes={"net_arch":arch})
                with TemporaryDirectory(dir=root) as name:
                    events=[]
                    path=Path(name)
                    train_managed(path,config,attempt_id=1,resume=False,emit=events.append,
                                  stop_requested=lambda:False, reward_logging="review")
                    start,end=sorted((path/"checkpoints").iterdir())
                    a,b=weights(start),weights(end)
                    diff={key:sum((b[k]-a[k]).square().sum().item() for k in a if key in k)**.5
                          for key in ("policy_net","value_net")}
                    assert all(0 < v < float("inf") for v in diff.values())
                    stats=review_course(path,config,seeds=list(range(591001,591011)),stages=["A","B"])
                    episodes=[e for event in events for e in event.get("episodes",())]
                    for panel in stats["stages"].values():
                        data=panel.pop("rows")
                        panel["mean_length"]=fmean(r["length"] for r in data)
                    row={"seed":seed,"arch":arch,"steps":args.steps,"weight_delta":diff,
                         "completed_episodes":len(episodes),"panels":stats["stages"],
                         "config_sha256":stats["config_sha256"],"seeds":stats["seeds"]}
                    rows.append(row)
                    write_json(output,rows)
                    print(seed,arch,diff,flush=True)


if __name__=="__main__":
    main()
