"""Export only deterministic policy tensors, never serialize Python objects."""
from pathlib import Path
import shutil
import numpy as np
from torch import nn

from neuroflight.training.artifacts import write_json
from neuroflight.training.precision_policy import PrecisionPolicy
from neuroflight.training.unified_policy import UnifiedPolicy

FIELDS = (
    (0, 3, "target_minus_position_world_m"), (3, 7, "quaternion_xyzw"),
    (7, 10, "linear_velocity_world_m_s"), (10, 13, "angular_velocity_body_rad_s"),
    (13, 17, "rotor_speed_divided_by_max"), (17, 19, "sin_cos_target_minus_yaw"),
    (19, 22, "reference_velocity_world_m_s"), (22, 23, "reference_yaw_rate_rad_s"),
    (23, 26, "reference_acceleration_world_m_s2"), (26, 27, "reference_yaw_acceleration_rad_s2"),
    (27, 30, "future_minus_current_reference_world_m"),
    (30, 31, "wrapped_future_minus_current_yaw_minus_current_rate_times_lookahead_rad"),
    (31, 32, "future_minus_current_reference_yaw_rate_rad_s"),
)
ROTATIONS = (0, 7, 19, 23, 27)


def _array(value):
    a = value.detach().cpu().numpy()
    if a.dtype != np.float32 or not np.isfinite(a).all():
        raise ValueError("Actor 参数须为有限 float32。")
    return a.copy()


def _number(value):
    # Numeric literals only. Never interpolate run titles, scripts or object reprs into C++.
    if not np.isfinite(value):
        raise ValueError("C++ 参数超出有效范围。")
    return format(float(value), ".9e") + "f"


def _parameters(policy, widths):
    arrays, declarations = {}, []

    def tensor(name, value):
        if value is None:
            return "nullptr"
        a = arrays[name] = _array(value)
        flat = a.ravel()
        values = ",\n".join(", ".join(map(_number, flat[i:i+8])) for i in range(0, len(flat), 8))
        declarations.append(f"static constexpr float {name}[] = {{\n{values}\n}};")
        return name

    def network(prefix, layers, head):
        if len(layers) != 2*(len(widths)-2) or any(not isinstance(x, nn.Tanh) for x in layers[1::2]):
            raise ValueError("仅支持 Tanh 全连接 PPO 网络。")
        rows = []
        for i, layer in enumerate([*layers[::2], head]):
            if not isinstance(layer, nn.Linear) or layer.weight.shape != (widths[i+1], widths[i]):
                raise ValueError("Actor 层尺寸与实验快照不一致。")
            weight = tensor(f"{prefix}_{i}_weight", layer.weight)
            bias = tensor(f"{prefix}_{i}_bias", layer.bias)
            rows.append(f"{{{layer.out_features}, {layer.in_features}, {weight}, {bias}}}")
        declarations.append("static constexpr Layer " + prefix + "[] = {" + ", ".join(rows) + "};")

    network("actor", policy.mlp_extractor.policy_net, policy.action_net)
    if isinstance(policy, PrecisionPolicy):
        tensor("trim", policy.trim[0])
    else:
        declarations.append("static constexpr float trim[input_size] = {};")
    if hasattr(policy, "hold_actor"):
        network("hold_actor", policy.hold_actor, policy.hold_head)
    else:
        declarations.append("static constexpr const Layer *hold_actor = nullptr;")
    return arrays, "\n".join(declarations)


def export_actor(folder: Path, config, policy, *, cpp):
    width = int(policy.observation_space.shape[0])
    if width not in (17, 19, 22, 23, 26, 27, 30, 32) or width != config["contract"].get("observation_dimensions", 17):
        raise ValueError("模型输入与观测契约不兼容。")
    hidden = config["net_arch"]
    widths = [width, *hidden, 4]
    centered, unified = isinstance(policy, PrecisionPolicy), isinstance(policy, UnifiedPolicy)
    blend = hasattr(policy, "hold_actor")
    arrays, declarations = _parameters(policy, widths)
    np.savez(folder / "actor_weights.npz", **arrays)
    motion = policy.motion if blend else {}
    write_json(folder / "architecture.json", {
        "policy": config["policy"], "widths": widths, "activation": "tanh", "dtype": "float32",
        "matrix_layout": "[output,input]", "arrays": {k: list(a.shape) for k, a in arrays.items()},
        "centering": "latent" if unified else "output" if centered else "none",
        "legacy_hold_blend": {k: motion[k] for k in ("blend_speed_m_s", "blend_rate_rad_s")} if blend else None,
    })
    fields = [{"start": a, "stop": b, "name": name} for a, b, name in FIELDS if b <= width]
    if not ("goal_task" in config or "goal_task_v2" in config):
        fields[0]["name"] = "position_minus_target_world_m"
    contract = config["contract"]
    rotors = config["vehicle"]["rotors"]
    write_json(folder / "observation_schema.json", {
        "version": contract["observation_contract_version"], "dimension": width, "fields": fields,
        "world": "Z-up", "body": "FLU", "control_hz": config.get("episode_timing", {}).get("control_hz"),
        "rotor_max_rad_s": [r["max_speed_rad_s"] for r in rotors],
        "heading_frame": centered,
        "reference_lookahead_s": contract.get("reference_lookahead_s"),
        "yaw_lookahead_s": contract.get("yaw_lookahead_s"),
    })
    write_json(folder / "action_schema.json", {
        "version": contract["action_contract_version"], "range": [-1, 1], "dimension": 4,
        "rotors": [r["name"] for r in rotors], "mapping": "piecewise-linear [-1,0,1] -> [0,trim,max]",
        "trim_thrust_n": config["resolved_physics"]["trim_thrust_n"],
        "max_thrust_n": [r["thrust_coefficient"]*r["max_speed_rad_s"]**2 for r in rotors],
    })
    if cpp:
        source = Path(__file__).parent
        target = folder / "cpp"
        shutil.copytree(source / "cpp", target)
        sitl = source.parent / "sitl" / "templates" / "src"
        if sitl.is_dir():
            shutil.copytree(sitl, folder / "sitl/src")
        (target / "neuroflight_actor.hpp").write_text(f"""#pragma once
namespace neuroflight {{
constexpr unsigned input_size = {width};
constexpr unsigned output_size = 4;
// Both arrays must have the stated length. Invalid input returns false without touching actions.
bool predict(const float *observation, float *actions);
}}
""")
        (target / "model_parameters.hpp").write_text(f"""#pragma once
#include "neuroflight_actor.hpp"
namespace neuroflight {{ namespace parameters {{
struct Layer {{ unsigned rows, cols; const float *weights, *bias; }};
constexpr unsigned depth = {len(hidden)};
constexpr unsigned max_width = {max(hidden)};
constexpr unsigned rotation_offsets[] = {{{", ".join(map(str, ROTATIONS))}}};
constexpr bool centered = {int(centered)}, unified = {int(unified)}, blend = {int(blend)};
constexpr float blend_speed = {_number(motion.get("blend_speed_m_s", 1.))};
constexpr float blend_rate = {_number(motion.get("blend_rate_rad_s", 1.))};
{declarations}
}} }}
""")
    return sum(a.nbytes for a in arrays.values())
