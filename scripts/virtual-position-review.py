"""Replay a synthetic position-mode stick sequence on a 23-D checkpoint in DIRECT."""
import argparse
from contextlib import closing
from hashlib import sha256
import json
from math import degrees, dist, hypot
from pathlib import Path
import re

import numpy as np
import torch

from neuroflight.envs.goal_v2 import _yaw, encode_reference, wrap_to_pi
from neuroflight.envs.hover import HoverEnv, PHYSICS_SUBSTEPS
from neuroflight.envs.motion import OBSERVATION, VirtualPosition
from neuroflight.training.checkpoints import config_sha256
from neuroflight.training.managed_config import resolve_frozen_configuration
from neuroflight.training.precision_review import load_review_model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    parser.add_argument("checkpoint")
    args = parser.parse_args()
    if not re.fullmatch(r"[0-9]{8,}-[0-9]{12,}",args.checkpoint):
        parser.error("无效检查点编号")
    config=json.loads((args.run_dir/"configuration.json").read_text())
    if config["contract"]["observation_contract_version"] != OBSERVATION:
        parser.error("需要带参考航向转率的策略")
    resolved=resolve_frozen_configuration(config)
    neutral=(0.,)*4
    sequence=[("hold",50,neutral),("move",100,(.55,0.,.2,0.)),("brake",150,neutral),
              ("lateral+turn",100,(0.,.45,0.,.5)),("reverse",100,(0.,-.6,0.,0.)),
              ("hold",500,neutral)]
    torch.set_num_threads(1)
    with torch.inference_mode(),closing(HoverEnv(configuration=resolved,
            max_episode_steps=sum(n for _,n,_ in sequence))) as env:
        model,cp,_=load_review_model(args.run_dir,config,resolved,42,args.checkpoint)
        base,_=env.reset(seed=42,options={"nominal":True})
        state=env.snapshot()
        adapter=VirtualPosition(state.position_world,state.linear_velocity_world,_yaw(state.orientation_xyzw))
        dt=resolved.airframe.physics_dt*PHYSICS_SUBSTEPS
        p,v,yaw,rate = state.position_world,state.linear_velocity_world,adapter.yaw,0.
        phases=[]
        for label,steps,command in sequence:
            errors=[]
            for _ in range(steps):
                heading=_yaw(state.orientation_xyzw)
                base[:3]=np.subtract(p,state.position_world)
                obs=encode_reference(base,state,yaw,v,rate)
                base,_,terminated,_,info=env.step(model.predict(obs,deterministic=True)[0])
                state=env.snapshot()
                p,v,yaw,rate=adapter.advance(command,heading,dt)
                errors.append([dist(state.position_world,p),hypot(*state.linear_velocity_world),
                               degrees(abs(wrap_to_pi(yaw-_yaw(state.orientation_xyzw)))),
                               hypot(*state.angular_velocity_body)])
                if terminated:
                    break
            phases.append(dict(label=label,command=command,steps=len(errors),final_reference_m=p,
                               final_position_m=state.position_world,final_errors=errors[-1],
                               tail_max=np.max(errors[-50:],axis=0).tolist()))
            if terminated:
                break
        digest=sha256((args.run_dir/cp["path"]/"model.zip").read_bytes()).hexdigest()
        print(json.dumps(dict(checkpoint=cp["path"],model_sha256=digest,config_sha256=config_sha256(config),
                              simulation="PyBullet DIRECT",end_reason=info["end_reason"],
                              errors=["distance_m","speed_m_s","yaw_deg","angular_speed_rad_s"],phases=phases),
                         allow_nan=False,indent=2))


if __name__ == "__main__":
    main()
