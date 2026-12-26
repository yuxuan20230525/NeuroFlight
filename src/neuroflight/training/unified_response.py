"""Offline-only initialization and demonstration fit for the existing dense UnifiedPolicy."""

from hashlib import sha256
from time import monotonic

import torch

from .unified_distillation import (
    fit_student, install_response, load_demonstrations, local_dynamics, radius, trim_response,
)
from .unified_initial import pack, weights
from .unified_study import fixed, require


@torch.no_grad()
def initialize_response(policy, dynamics, prior, seed):
    """Initialize two dense tanh layers in the heading frame. No forward hook or custom runtime."""
    first, _, second, _ = policy.mlp_extractor.policy_net
    head = policy.action_net
    require(first.weight.shape == (64, 23) and second.weight.shape == (32, 64)
            and head.weight.shape == (4, 32) and head.bias is None and not hasattr(policy, "hold_actor")
            and not policy.optimizer.state, "要求全新单一 Actor 和空优化器")
    # Recover collective, roll, pitch and yaw directions from the actual simulated
    # motor ordering. Only the archived symmetric X frame is eligible for this study.
    axes = dynamics[1][8:12].sign().float()
    require(torch.equal(axes @ axes.T, 4 * torch.eye(4)) and (axes[0] == 1).all(),
            "旋翼方向不符合本次对称机型的初始化条件")
    basis = torch.eye(first.in_features)
    hidden = torch.eye(first.out_features)
    rows, combinations, heads = [], [], []

    def unit(row):
        rows.append(row)
        return hidden[len(rows)-1]

    for axis in range(4):
        unit(axes[axis] @ basis[13:17])
        if axis == 0:
            scale = prior["vertical_scale"]
            response = scale * unit((prior["height"] * basis[2]
                                     + prior["climb"] * (basis[21]-basis[9])) / scale)
        elif axis in (1, 2):
            i = 2-axis
            scale = prior["horizontal_scale"]
            displacement = scale * unit((prior["position"]*basis[i]
                                          + prior["velocity"]*(basis[19+i]-basis[7+i])) / scale)
            tilt = unit(basis[2+axis]*2)
            rate = unit(basis[9+axis]*.1)*10
            response = (1 if axis == 2 else -1)*displacement - prior["tilt"]*tilt - prior["rate"]*rate
        else:
            fraction = prior["wide_fraction"]
            yaw = prior["yaw"]*((1-fraction)*unit(prior["narrow"]*basis[17])
                                + fraction*unit(prior["wide"]*basis[17]))
            scale = prior["turn_scale"]
            rate = unit((basis[22]-basis[12])/scale)*scale
            response = prior["turn"]*(yaw+rate)
        width = prior["widths"][axis]
        combinations.append(response/width)
        heads.append(axes[axis]*width)

    # Spread features over the original width, then break symmetry on every
    # parameter. Neither the axis basis nor these coefficients survive as modules.
    for i in range(first.out_features):
        first.weight[i].copy_(rows[i % len(rows)])
    first.bias.copy_(-(first.weight@policy.trim.T).flatten())
    second.bias.zero_()
    for j in range(second.out_features):
        k = j % len(combinations)
        for i in range(len(rows)):
            group = second.weight[j, i::len(rows)]
            group.fill_(combinations[k][i]/group.numel())
        head.weight[:, j].copy_(heads[k]/len(range(k, second.out_features, len(heads))))
    gen = torch.Generator().manual_seed(seed)
    for w in weights(policy).values():
        require(w.requires_grad, "学生策略参数不可冻结")
        w.add_(torch.randn(w.shape, generator=gen)*prior["jitter"])


def distill_response(policy, config, source, root, plan):
    """Keep corrective derivatives local to trim while fitting successful teacher flights."""
    start = monotonic()
    spec = plan["response"]
    training = dict(plan, distill_epochs=spec["epochs"],
                    stability=dict(plan["stability"], delta_penalty=spec["delta_penalty"]))
    data = load_demonstrations(source, training["stability"]["data"])
    dynamics, dt = local_dynamics(config, training["stability"]["epsilon"])
    initialize_response(policy, dynamics, spec["initialization"], plan["seed"])
    target, _ = trim_response(policy)
    projector = install_response(policy, target)
    initial = sha256(pack(policy)).hexdigest()
    payload, history, best = fit_student(policy, data, projector, training)
    final, _ = trim_response(policy)
    drift = float((final-target).abs().max())
    final_radius = radius(final, dynamics)
    key = sha256(payload).hexdigest()
    fixed(root/"distillation.json", dict(
        objective="equal successful flights, executed action MSE, projected first layer",
        teacher_data=training["stability"]["data"], history=history, dev_best_mse=best,
        best_epoch=min(history, key=lambda x:x["dev_action_mse"])["epoch"],
        prior_sha256=initial, actor_sha256=key, seconds=monotonic()-start,
        local_response=dict(dt_s=dt, start_radius=radius(target, dynamics),
                            final_radius=final_radius, max_abs_drift=drift)))
    require(key == spec["development_actor"] and key != initial and drift < 1e-4 and final_radius < 1
            and not policy.optimizer.state, "候选权重或局部响应复现不一致，禁止提交短训")
    return payload
