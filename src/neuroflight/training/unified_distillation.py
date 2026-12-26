"""Offline-only recovery of a single Actor from successful simulated demonstrations.

No code in this module is needed by PPO, checkpoint restoration or flight inference.
"""
from collections import Counter
from contextlib import closing
from hashlib import sha256
from time import monotonic

import numpy as np
import pybullet as bullet
import torch

from neuroflight.envs.hover import HoverEnv, PHYSICS_SUBSTEPS
from .managed_config import resolve_frozen_configuration
from .precision_review import panel_environment
from .unified_initial import pack, restore_actor, weights
from .unified_study import action_loss, digest, fixed, mean_action, read, require


def local_dynamics(config, epsilon):
    """Symmetric one-decision sensitivity of the *actual* motor and rigid-body model.

    Coordinates: world displacement, small RPY, velocity, body rates, speed ratios.
    The motor time constants and action mapping are piecewise. This is a local
    diagnostic only, never an alternative simulation or proof of global stability.
    """
    resolved = resolve_frozen_configuration(config)
    with closing(HoverEnv(configuration=resolved)) as env:
        trim = env._hover_thrust
        speeds = env._sim._default_speeds
        dt = resolved.airframe.physics_dt * PHYSICS_SUBSTEPS

        def advance(x):
            env._sim.reset(position=x[:3]+[0,0,1], orientation=bullet.getQuaternionFromEuler(x[3:6]),
                           linear_velocity_world=x[6:9], angular_velocity_body=x[9:12],
                           rotor_speeds=speeds+x[12:16]*env._max_rotor_speed)
            action = x[16:]
            thrust = trim + action*np.where(action < 0, trim, env._max_thrust-trim)
            st = env._sim.step(thrust, substeps=PHYSICS_SUBSTEPS)
            return np.r_[np.asarray(st.position_world)-[0,0,1],
                         bullet.getEulerFromQuaternion(st.orientation_xyzw),
                         st.linear_velocity_world, st.angular_velocity_body,
                         (st.rotor_speeds_rad_s-speeds)/env._max_rotor_speed]

        changes = [(advance(v)-advance(-v))/(2*epsilon) for v in epsilon*np.eye(20)]
    # Derivative of HeadingFeatures at level trim, with a fixed world reference.
    encode = np.zeros((23,16))
    encode[:3,:3] = -np.eye(3)
    encode[3:5,3:5] = .5*np.eye(2)
    encode[7:17,6:16] = np.eye(10)
    encode[17,5] = -1
    matrix = np.asarray(changes).T
    require(np.isfinite(matrix).all(), "局部动力学响应非有限")
    return (torch.tensor(matrix[:,:16]),torch.tensor(matrix[:,16:]),torch.tensor(encode)), dt


@torch.no_grad()
def trim_response(policy):
    """Derivative of the four pre-clip means w.r.t. heading-aligned features."""
    first, act1, second, act2 = policy.mlp_extractor.policy_net
    require(isinstance(act1,torch.nn.Tanh) and isinstance(act2,torch.nn.Tanh)
            and policy.action_net.bias is None and policy.trim.shape == (1,23), "蒸馏网络结构不匹配")
    z1 = first(policy.trim).tanh()
    z2 = second(z1).tanh()
    hidden = ((policy.action_net.weight*(1-z2.square()))@second.weight)*(1-z1.square())
    return hidden@first.weight, hidden


def radius(response, dynamics):
    f, g, encode = dynamics
    return float(torch.linalg.eigvals(f+g@response.double()@encode).abs().max())


@torch.no_grad()
def seed_student(policy, teacher):
    """One-time copy. No teacher modules, switches or frozen weights in the student."""
    require(hasattr(teacher,"hold_actor") and not hasattr(policy,"hold_actor")
            and type(policy.features_extractor) is type(teacher.features_extractor)
            and torch.equal(policy.trim,teacher.trim), "悬停示范与学生输入不兼容")
    src = dict(teacher.named_parameters())
    dest = weights(policy)
    names = {k:k.replace("mlp_extractor.policy_net.","hold_actor.").replace("action_net.","hold_head.")
             for k in dest}
    for key, w in dest.items():
        v = src[names[key]]
        require(w.requires_grad and w.shape==v.shape and w.dtype==v.dtype and torch.isfinite(v).all(),
                f"教师权重不兼容 {key}")
    for key, w in dest.items():
        w.copy_(src[names[key]])
    # A prior on the four *learnable* input columns, in the existing heading frame.
    w = policy.mlp_extractor.policy_net[0].weight
    w[:,19:22] = -w[:,7:10]
    w[:,22] = -w[:,12]


def damp_response(start, dynamics, dt, spec):
    """Fit a local derivative prior offline. No added reward or runtime correction."""
    f,g,encode = dynamics
    reference = start.double()
    delta = torch.zeros_like(reference,requires_grad=True)
    optimizer = torch.optim.Adam([delta],lr=spec["response_lr"])
    sigma = torch.tensor(spec["perturbation_scale"],dtype=torch.double)
    cost = torch.tensor(spec["response_weight"],dtype=torch.double)
    best, chosen = float("inf"), None
    for _ in range(spec["response_iterations"]):
        response = reference+delta
        k = response@encode
        loop = f+g@k
        poles = torch.linalg.eigvals(loop).abs()
        # Doubling sums the covariance over 2**n steps, including the initial impulse.
        power = loop
        cov = sigma.square().diag()
        for _ in range(spec["doublings"]):
            cov = cov+power@cov@power.T
            power = power@power
        integral = torch.linalg.solve(torch.eye(len(f))-loop,sigma.diag())*dt
        error = (cost*cov.diagonal()).sum()+spec["lag"]*(cost[:,None]*integral.square()).sum()
        penalty = (poles-spec["pole_target"]).clamp_min(0).square().sum()
        loss = (error+spec["effort_regularizer"]*(k@cov@k.T).trace()
                +spec["deviation"]*delta.square().sum()+spec["pole_penalty"]*penalty)
        require(torch.isfinite(loss).item(),"悬停响应校准非有限")
        if loss.item()<best:
            best, chosen = loss.item(), response.detach().float()
        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_([delta],spec["max_grad"],error_if_nonfinite=True)
        optimizer.step()
    # Zero response to common velocity/rate shifts at level trim. Fold into weights once.
    chosen[:,19:22] = -chosen[:,7:10]
    chosen[:,22] = -chosen[:,12]
    require(radius(chosen,dynamics)<1., "校准后的局部扰动仍在放大")
    return chosen


@torch.no_grad()
def install_response(policy, target):
    """Minimum-norm edit preserving hidden activations at trim. Return null projector."""
    current, hidden = trim_response(policy)
    first = policy.mlp_extractor.policy_net[0]
    gram = hidden@hidden.T
    change = hidden.T@torch.linalg.solve(gram,target-current)
    first.weight.add_(change)
    first.bias.sub_((change@policy.trim.T)[:,0])
    response, hidden = trim_response(policy)
    torch.testing.assert_close(response,target,atol=2e-5,rtol=1e-5)
    return torch.eye(hidden.shape[1])-hidden.T@torch.linalg.solve(hidden@hidden.T,hidden)


def load_demonstrations(source, expected):
    """Use the already verified, disjoint successful flights only."""
    ledger = read(source/"demonstrations-repaired.json")["episodes"]
    seeds = [r["seed"] for r in ledger]
    require(len(seeds)==len(set(seeds)), "示范种子重复")
    data = {}
    for fold in ("fit","dev"):
        path = source/f"{fold}.npz"
        require(not path.is_symlink() and digest(path)==expected[fold], "示范哈希不一致")
        with np.load(path,allow_pickle=False) as archive:
            obs, act, raw, ids = (archive[k] for k in ("obs","action","raw","seed"))
        accepted = {r["seed"] for r in ledger if r["fold"]==fold and r["accepted"]}
        require(accepted and set(ids.tolist())==accepted and obs.shape==(len(ids),23)
                and act.shape==raw.shape==(len(ids),4) and np.array_equal(raw.clip(-1,1),act)
                and all(np.isfinite(x).all() for x in (obs,act,raw)), "示范帧、裁剪或合格分组不一致")
        _,index,count = np.unique(ids,return_inverse=True,return_counts=True)
        freq = 1./count[index]
        data[fold] = torch.from_numpy(obs),torch.from_numpy(act),freq/freq.sum()
    return data


def fit_student(policy, data, projector, plan):
    """Offline projected fit. Optimize only changes preserving trim feedback.

    The projection is discarded after fitting. All Actor parameters are updated
    normally by the original PPO optimizer in a separate experiment.
    """
    spec = plan["stability"]
    rng = np.random.default_rng(plan["seed"])
    x,y,prob = data["fit"]
    dx,dy,dev_prob = data["dev"]
    first,_,second,_ = policy.mlp_extractor.policy_net
    with torch.no_grad():
        features = policy.extract_features(x)-policy.trim
        initial = first.weight.detach().clone()
        center = first(policy.trim)
        latent_trim = second(center.tanh()).tanh()
    delta = torch.zeros_like(initial,requires_grad=True)
    optimizer = torch.optim.Adam([delta],lr=plan["distill_lr"])
    history, best, payload = [],float("inf"),None
    for epoch in range(plan["distill_epochs"]+1):
        train_loss = 0.
        if epoch:
            ids = rng.choice(len(x),len(x),p=prob)
            for idx in np.array_split(ids,max(1,len(x)//spec["batch"])):
                w = initial+projector@delta
                z = torch.nn.functional.linear(features[idx],w)+center
                out = policy.action_net(second(z.tanh()).tanh()-latent_trim)
                mse = action_loss(out,y[idx]).mean()
                loss = mse+spec["delta_penalty"]*delta.square().sum()
                require(torch.isfinite(loss).item(),"蒸馏损失非有限")
                train_loss += mse.item()*len(idx)/len(x)
                optimizer.zero_grad(set_to_none=True)
                loss.backward(inputs=[delta])
                optimizer.step()
            with torch.no_grad():
                first.weight.copy_(initial+projector@delta)
                first.bias.copy_((center-policy.trim@first.weight.T)[0])
        with torch.no_grad():
            score = float(action_loss(mean_action(policy,dx),dy).numpy()@dev_prob)
            history.append(dict(epoch=epoch,dev_action_mse=score,train_mse=train_loss if epoch else None))
            if score<best:
                best,payload = score,pack(policy)
    require(best<history[0]["dev_action_mse"], "蒸馏未改善独立开发集动作误差")
    restore_actor(policy,payload,sha256(payload).hexdigest())
    return payload,history,best


def distill_stable(policy, teacher, config, source, root, plan):
    spec = plan["stability"]
    data = load_demonstrations(source,spec["data"])
    start = monotonic()
    dynamics,dt = local_dynamics(config,spec["epsilon"])
    seed_student(policy,teacher)
    initial,_ = trim_response(policy)
    target = damp_response(initial,dynamics,dt,spec)
    projector = install_response(policy,target)
    payload,history,best = fit_student(policy,data,projector,plan)
    final,_ = trim_response(policy)
    drift = float((final-target).abs().max())
    fixed(root/"distillation.json",dict(history=history,dev_best_mse=best,
          best_epoch=min(history,key=lambda x:x["dev_action_mse"])["epoch"],data=spec["data"],
          objective="clipped actions, equal weight per successful flight, local response preserved",
          actor_sha256=sha256(payload).hexdigest(),seconds=monotonic()-start,
          local_response=dict(dt_s=dt,start_radius=radius(initial,dynamics),target_radius=radius(target,dynamics),
                              final_radius=radius(final,dynamics),max_abs_drift=drift)))
    require(drift<1e-4 and radius(final,dynamics)<1 and not policy.optimizer.state,
            "蒸馏改变局部反馈或引入旧优化器状态")
    return payload


def check_closed_loop(policy, config, old, root, plan):
    """Independent development gate. Never replace the equal-budget or protected panels."""
    first = plan["stability"]["screen_seed"]
    missions = ([("hover","fixed",0)]*6+[("transfer","fixed",0)]*3+
                [("track",mode,0) for mode in ("fixed","tangent","independent")]+[None]*3)
    resolved = resolve_frozen_configuration(config)
    rows = []
    with torch.inference_mode():
        for i,mission in enumerate(missions):
            task = (config if mission else old)["goal_task_v2"]
            with closing(panel_environment(resolved,task,"A")) as env:
                obs,_ = env.reset(seed=first+i,evaluation_yaw_deg=task["precision"]["yaw_levels_deg"]["A"][-1],
                                  mission=mission)
                for step in range(1,env.max_episode_steps+1):
                    command = mean_action(policy,torch.as_tensor(obs[None]))[0].clip(-1,1).numpy()
                    obs,_,done,timeout,result = env.step(command)
                    if done or timeout:
                        break
                m = result["episode_metrics"]
                rows.append(dict(task=mission[0] if mission else "legacy",mission=mission,seed=first+i,
                                 steps=step,completed=timeout,success=m["task_success"],reason=result["end_reason"],
                                 hover=m["hover_success"],gates=m.get("tracking_gate_results"),
                                 tracking_rmse_m=m.get("tracking_rmse_m"),tracking_yaw_rmse_rad=m.get("tracking_yaw_rmse_rad")))
    passed = screen_passes(rows)
    fixed(root/"closed-loop.json",dict(actor_sha256=sha256(pack(policy)).hexdigest(),rows=rows,passed=passed))
    require(passed,"开发集闭环稳定性检查失败，未提交短训")


def screen_passes(rows):
    # Detect immediate catastrophic loss before any managed run. Main gates are stricter.
    return (Counter(r["task"] for r in rows)=={"hover":6,"transfer":3,"track":3,"legacy":3}
            and len({r["seed"] for r in rows})==len(rows)
            and all(r["completed"] for r in rows)
            and all(sum(r["success"] for r in rows if r["task"]==t)>=n
                    for t,n in {"hover":6,"transfer":2,"track":2,"legacy":2}.items()))
