"""Opt-in, serialized DIRECT smoke comparison. Never writes to the source experiment."""
from argparse import ArgumentParser
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re

import numpy as np
import torch

from neuroflight.training.artifacts import training_data_directory
from neuroflight.training.checkpoints import verify_fork_checkpoint
from neuroflight.training.managed import train_managed
from neuroflight.training.managed_config import freeze_fork_config, resolve_frozen_configuration
from neuroflight.training.precision_review import load_review_model, review_course
from neuroflight.training.slots import training_slot

parser = ArgumentParser(description=__doc__)
parser.add_argument("run_id")
parser.add_argument("checkpoint")
parser.add_argument("--seeds", nargs="+", type=int, default=[927501, 927502, 927503])
args = parser.parse_args()
if not re.fullmatch(r"[a-zA-Z0-9_-]+", args.run_id):
    parser.error("Invalid source ID")
root = training_data_directory()
source = root / "experiments" / args.run_id
cfg = json.loads((source/"configuration.json").read_text())
resolved = resolve_frozen_configuration(cfg)
if not cfg.get("goal_task_v2", {}).get("precision") or "trajectory" in cfg["goal_task_v2"]:
    parser.error("Expected a frozen 19-D precision PPO source")
configs = Path(__file__).resolve().parents[1]/"configs"
short = json.loads((configs/"trajectory-ppo.json").read_text())
long = json.loads((configs/"trajectory-long.json").read_text())


def save(name, value):
    with (out/name).open("x") as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)


def score(label, folder, config, cp, route=None, stages=("A", "B", "C")):
    data = review_course(folder, config, checkpoint_id=cp, trajectory=route, seeds=args.seeds, stages=stages)
    save(label+".json", data)
    totals[label] = {s: {k: v for k,v in d.items() if k != "rows"} for s,d in data["stages"].items()}
    print(label, [(s,d["successes"],d["mean_tracking_rmse_m"]) for s,d in totals[label].items()], flush=True)


with training_slot():
    torch.set_num_threads(1)
    os.sched_setaffinity(0, {min(os.sched_getaffinity(0))})
    cp = verify_fork_checkpoint(source, cfg, args.checkpoint)
    out = root/"trajectory-validation"/datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out.mkdir(parents=True)
    print(out, flush=True)
    totals = {}
    score("baseline",source,cfg,args.checkpoint,short)
    score("baseline-long",source,cfg,args.checkpoint,long,("C",))
    reference,_,_ = load_review_model(source,cfg,resolved,42,args.checkpoint)
    tests = np.random.default_rng(42).normal(size=(16,19)).astype(np.float32)
    tests[:,3:7] /= np.linalg.norm(tests[:,3:7],axis=1,keepdims=True)
    expected = reference.predict(tests,deterministic=True)[0]
    for label,task in [("position",{**short,"trajectory":{**short["trajectory"],"variant":"position"}}),
                       ("velocity",short),("long",long)]:
        steps = 10240 if label == "long" else 4096
        experiment = freeze_fork_config(cfg,steps=steps,seed=42,changes={
            "goal_task_v2":task,"cpu_threads":1,"checkpoint_interval":2048})
        fork = dict(source_dir=source,source_config=cfg,source_run_id=args.run_id,
                    source_checkpoint_id=args.checkpoint,source_model_sha256=cp["model_sha256"],
                    source_configuration_sha256=cp["configuration_sha256"],
                    inherit_curriculum_stage=False,weight_initialization="weights")
        folder = out/label
        events = []
        def stop():
            return any(e.get("step")==2048 and e["type"]=="progress" for e in events)
        for attempt in (1,2):
            result = train_managed(folder,experiment,attempt_id=attempt,resume=attempt==2,emit=events.append,
                                   fork=fork if attempt==1 else None,
                                   stop_requested=stop if attempt==1 else lambda:False,reward_logging="review")
            assert result["step"] == (2048 if attempt==1 else steps)
        ended = [e for event in events for e in event.get("episodes", [])]
        assert ended and any(e["length"] == task["max_episode_steps"] for e in ended)
        save(label+"/configuration.json",experiment)
        save(label+"/events.json",events)
        init,_,_ = load_review_model(folder,experiment,resolved,42,"00000001-000000000000")
        trained,_,_ = load_review_model(folder,experiment,resolved,42,result["checkpoint"]["checkpoint_id"])
        obs = tests if label=="position" else np.column_stack((tests,tests[:,:3]))
        np.testing.assert_allclose(init.predict(obs,deterministic=True)[0],expected,atol=1e-6)
        assert trained.num_timesteps==steps and trained.policy.optimizer.state
        delta={}
        for key in ("policy_net","value_net"):
            name=f"mlp_extractor.{key}.0.weight"
            change=trained.policy.state_dict()[name]-init.policy.state_dict()[name]
            assert torch.isfinite(change).all() and torch.count_nonzero(change)
            delta[key]=float(change.norm())
            if label!="position":
                delta[key+"_velocity"]=float(change[:,19:].norm())
                assert delta[key+"_velocity"]>0
        save(label+"/checks.json",dict(step=steps,first_layer_delta=delta,
                                       source_model_sha256=cp["model_sha256"],updates=trained._n_updates))
        score(label,folder,experiment,result["checkpoint"]["checkpoint_id"])
        if label == "long":
            score("long-on-short",folder,experiment,result["checkpoint"]["checkpoint_id"],short,("C",))
    assert verify_fork_checkpoint(source,cfg,args.checkpoint)["model_sha256"] == cp["model_sha256"]
    save("summary.json",totals)
