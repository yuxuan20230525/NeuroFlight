"""版本化的机型、场景、不可变修订和仿真配置。"""

from dataclasses import dataclass, replace
import fcntl
from hashlib import sha256
import json
from math import cos, isfinite, pi, sin
import os
from pathlib import Path
import re
from stat import S_ISREG
from tempfile import NamedTemporaryFile
from uuid import uuid4

import numpy as np
import yaml

from .sim.pybullet.airframe import Airframe, MassElement, Rotor, _ProfileLoader, load_airframe


SCHEMA_VERSION = 1
MAX_CONFIG_BYTES = 32 * 1024
PROFILES = ("x500", "generic")
KINDS = ("vehicle", "scene")
_IDENTIFIER = re.compile(r"[a-z0-9][a-z0-9_-]{0,63}\Z")
_SAVED_HASH_PREFIX = "# neuroflight-config-sha256: "
_VEHICLE_FIELDS = {
    "schema_version", "type", "name", "source", "units", "body_frame", "mass_kg",
    "center_of_mass_m", "inertia_kg_m2", "collision_template", "rotors",
}
_SCENE_FIELDS = {
    "schema_version", "type", "name", "source", "units", "world_frame",
    "initial_position_m", "initial_rpy_rad", "gravity_m_s2", "ground", "motion",
}
_ROTOR_FIELDS = {
    "name", "position_m", "spin", "thrust_coefficient", "yaw_moment_per_thrust",
    "max_speed_rad_s", "time_constant_up_s", "time_constant_down_s",
}


class ConfigurationError(ValueError):
    """配置校验失败。"""


class RevisionNotFound(FileNotFoundError):
    """指定的已保存配置版本不存在。"""


@dataclass(frozen=True, slots=True)
class ResolvedConfiguration:
    vehicle: dict
    scene: dict
    airframe: Airframe
    trim_thrusts: tuple[float, float, float, float]


def _check_kind(kind: str) -> None:
    if kind not in KINDS:
        raise ConfigurationError("配置类型必须为机型或场景。")


def _mapping(value, fields: set[str], subject: str) -> dict:
    if not isinstance(value, dict) or any(not isinstance(field, str) for field in value):
        raise ConfigurationError(f"{subject}必须是对象。")
    missing = fields - value.keys()
    unknown = value.keys() - fields
    if missing:
        raise ConfigurationError(f"{subject}缺少字段：{'、'.join(sorted(missing))}。")
    if unknown:
        raise ConfigurationError(f"{subject}包含未知字段：{'、'.join(sorted(unknown))}。")
    return value


def _label(value, subject: str) -> str:
    if not isinstance(value, str) or not 1 <= len(value.strip()) <= 80 or not value.isprintable():
        raise ConfigurationError(f"{subject}必须是 1 至 80 个可见字符。")
    return value.strip()


def _number(value, lower: float, upper: float, subject: str) -> float:
    if type(value) not in (int, float) or not lower <= value <= upper or not isfinite(value):
        raise ConfigurationError(f"{subject}必须为 {lower:g} 至 {upper:g} 的有限数值。")
    return float(value) if value else 0.0


def _array(value, size: int, subject: str) -> list:
    if not isinstance(value, list) or len(value) != size:
        raise ConfigurationError(f"{subject}必须有 {size} 项。")
    return value


def _vector(value, lower: float, upper: float, subject: str) -> list[float]:
    return [_number(item, lower, upper, subject) for item in _array(value, 3, subject)]


def _choice(value, choices: tuple[str, ...], subject: str) -> str:
    if value not in choices:
        raise ConfigurationError(f"{subject}必须为 {'、'.join(choices)}。")
    return value


def _normalize_vehicle(doc: dict) -> dict:
    template = _choice(doc["collision_template"], PROFILES, "碰撞外形")
    inertia = [
        _vector(row, -500.0, 500.0, "惯量张量各项")
        for row in _array(doc["inertia_kg_m2"], 3, "惯量张量")
    ]
    matrix = np.asarray(inertia)
    if not np.array_equal(matrix, matrix.T):
        raise ConfigurationError("惯量张量必须对称。")
    moments = np.linalg.eigvalsh(matrix)
    if moments[0] <= 1e-9 or moments[2] > moments[0] + moments[1] + 1e-12:
        raise ConfigurationError("惯量张量必须具有为正且符合三角不等式的主惯量。")

    rotors = []
    for index, raw in enumerate(_array(doc["rotors"], 4, "旋翼"), start=1):
        name = f"旋翼 {index}"
        rotor = _mapping(raw, _ROTOR_FIELDS, name)
        rotors.append({
            "name": _label(rotor["name"], f"{name}名称"),
            "position_m": _vector(rotor["position_m"], -5.0, 5.0, f"{name}安装位置"),
            "spin": _choice(rotor["spin"], ("cw", "ccw"), f"{name}转向"),
            "thrust_coefficient": _number(rotor["thrust_coefficient"], 1e-10, 0.1, f"{name}推力系数"),
            "yaw_moment_per_thrust": _number(rotor["yaw_moment_per_thrust"], 0, 1, f"{name}偏航力矩系数"),
            "max_speed_rad_s": _number(rotor["max_speed_rad_s"], 10, 10000, f"{name}最大转速"),
            "time_constant_up_s": _number(rotor["time_constant_up_s"], 0.001, 5, f"{name}加速时间常数"),
            "time_constant_down_s": _number(rotor["time_constant_down_s"], 0.001, 5, f"{name}减速时间常数"),
        })
    if len({rotor["name"] for rotor in rotors}) != 4:
        raise ConfigurationError("四个旋翼的名称必须各不相同。")
    if len({tuple(rotor["position_m"][:2]) for rotor in rotors}) != 4:
        raise ConfigurationError("四个旋翼的平面安装位置必须各不相同。")

    result = {
        "schema_version": SCHEMA_VERSION, "type": "vehicle",
        "name": _label(doc["name"], "机型名称"), "source": _label(doc["source"], "机型来源"),
        "units": _choice(doc["units"], ("SI",), "机型单位制"),
        "body_frame": _choice(doc["body_frame"], ("FLU",), "机体坐标系"),
        "mass_kg": _number(doc["mass_kg"], 0.01, 50, "机体质量"),
        "center_of_mass_m": _vector(doc["center_of_mass_m"], -5, 5, "机体质心"),
        "inertia_kg_m2": inertia, "collision_template": template, "rotors": rotors,
    }
    _balance_per_unit_gravity(result)
    return result


def _normalize_scene(doc: dict) -> dict:
    position = _array(doc["initial_position_m"], 3, "初始位置")
    return {
        "schema_version": SCHEMA_VERSION, "type": "scene",
        "name": _label(doc["name"], "场景名称"), "source": _label(doc["source"], "场景来源"),
        "units": _choice(doc["units"], ("SI",), "场景单位制"),
        "world_frame": _choice(doc["world_frame"], ("Z-up",), "世界坐标系"),
        "initial_position_m": [
            _number(position[0], -3, 3, "初始横坐标"),
            _number(position[1], -3, 3, "初始纵坐标"),
            _number(position[2], 0, 3, "初始高度"),
        ],
        "initial_rpy_rad": _vector(doc["initial_rpy_rad"], -pi, pi, "初始姿态角"),
        "gravity_m_s2": _number(doc["gravity_m_s2"], 0.1, 30, "重力加速度"),
        "ground": _choice(doc["ground"], ("plane",), "地面类型"),
        "motion": _choice(doc["motion"], ("hover", "demo"), "预览动作"),
    }


def normalize_config(kind: str, doc: dict) -> dict:
    """校验并返回独立、规范化的配置。"""
    _check_kind(kind)
    subject = "机型配置" if kind == "vehicle" else "场景配置"
    table = _mapping(doc, _VEHICLE_FIELDS if kind == "vehicle" else _SCENE_FIELDS, subject)
    if type(table["schema_version"]) is not int or table["schema_version"] != SCHEMA_VERSION:
        raise ConfigurationError(f"{subject}版本不受支持。")
    if table["type"] != kind:
        raise ConfigurationError(f"{subject}类型与所选编辑器不匹配。")
    return _normalize_vehicle(table) if kind == "vehicle" else _normalize_scene(table)


def parse_yaml(kind: str, value: str) -> dict:
    if not isinstance(value, str):
        raise ConfigurationError("YAML 配置必须使用文本。")
    try:
        size = len(value.encode("utf-8"))
    except UnicodeEncodeError as error:
        raise ConfigurationError("YAML 配置必须使用有效的 UTF-8 编码。") from error
    if size > MAX_CONFIG_BYTES:
        raise ConfigurationError("YAML 配置文本不能超过 32 KiB。")
    try:
        if any(isinstance(token, (yaml.tokens.AliasToken, yaml.tokens.AnchorToken)) for token in yaml.scan(value)):
            raise ConfigurationError("配置 YAML 必须直接声明数值，不支持锚点或别名。")
        doc = yaml.load(value, Loader=_ProfileLoader)
    except ConfigurationError:
        raise
    except (yaml.YAMLError, ValueError, RecursionError) as error:
        raise ConfigurationError("YAML 格式无效，请检查缩进、重复字段和字段类型。") from error
    return normalize_config(kind, doc)


def config_sha256(doc: dict) -> str:
    encoded = json.dumps(doc, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return sha256(encoded.encode("utf-8")).hexdigest()


def export_yaml(kind: str, doc: dict) -> str:
    return yaml.safe_dump(normalize_config(kind, doc), allow_unicode=True, sort_keys=False)


def builtin_vehicle(profile: str = "x500") -> dict:
    _choice(profile, PROFILES, "内置机型")
    model = load_airframe(profile)
    return {
        "schema_version": SCHEMA_VERSION, "type": "vehicle", "name": profile,
        "source": f"builtin:{profile}", "units": "SI", "body_frame": "FLU",
        "mass_kg": model.mass, "center_of_mass_m": list(model.com),
        "inertia_kg_m2": [list(row) for row in model.inertia], "collision_template": profile,
        "rotors": [{
            "name": motor.name, "position_m": list(motor.position), "spin": motor.spin,
            "thrust_coefficient": motor.thrust_coefficient,
            "yaw_moment_per_thrust": motor.yaw_moment_per_thrust, "max_speed_rad_s": motor.max_speed,
            "time_constant_up_s": motor.time_constant_up, "time_constant_down_s": motor.time_constant_down,
        } for motor in model.rotors],
    }


def builtin_scene() -> dict:
    return {
        "schema_version": SCHEMA_VERSION, "type": "scene", "name": "默认场景", "source": "builtin:default",
        "units": "SI", "world_frame": "Z-up", "initial_position_m": [0.0, 0.0, 1.0],
        "initial_rpy_rad": [0.0, 0.0, 0.24], "gravity_m_s2": 9.8, "ground": "plane", "motion": "hover",
    }


def _balance_per_unit_gravity(vehicle: dict) -> np.ndarray:
    rotors = vehicle["rotors"]
    arms = np.asarray([rotor["position_m"] for rotor in rotors]) - vehicle["center_of_mass_m"]
    reaction = [rotor["yaw_moment_per_thrust"] * (1 if rotor["spin"] == "cw" else -1) for rotor in rotors]
    mixer = np.asarray([np.ones(4), arms[:, 1], -arms[:, 0], reaction])
    scale = np.max(np.abs(mixer), axis=1)
    if np.any(scale < 1e-9):
        raise ConfigurationError("旋翼布局必须能独立产生升力与三个方向的力矩。")
    normalized = mixer / scale[:, None]
    if np.linalg.cond(normalized) > 1e6:
        raise ConfigurationError("旋翼布局的混控矩阵不可逆或接近奇异。")
    unit_balance = np.linalg.solve(normalized, np.array([vehicle["mass_kg"], 0, 0, 0]))
    if np.any(unit_balance <= 1e-9):
        raise ConfigurationError("机体质心和旋翼布局无法以四路正推力配平。")
    return unit_balance


def _rotation_rpy(angles) -> np.ndarray:
    roll, pitch, yaw = angles
    a, b, c = cos(roll), cos(pitch), cos(yaw)
    d, e, f = sin(roll), sin(pitch), sin(yaw)
    return np.array([
        [c * b, c * e * d - f * a, c * e * a + f * d],
        [f * b, f * e * d + c * a, f * e * a - c * d], [-e, b * d, b * a],
    ])


def ground_clearance(airframe: Airframe, position, rpy) -> float:
    """获取初始碰撞盒最低点相对平面地面的高度。"""
    vertical = _rotation_rpy(rpy)[2]
    clearances = []
    for box in airframe.collisions:
        center = np.subtract(box.position, airframe.com)
        extent = np.abs(vertical @ _rotation_rpy(box.rpy)) @ (np.asarray(box.size) / 2)
        clearances.append(float(position[2] + vertical @ center - extent))
    return min(clearances)


def resolve_pair(vehicle: dict | None = None, scene: dict | None = None) -> ResolvedConfiguration:
    """冻结并校验机型与场景的组合，供独立仿真进程使用。"""
    vehicle = normalize_config("vehicle", builtin_vehicle() if vehicle is None else vehicle)
    scene = normalize_config("scene", builtin_scene() if scene is None else scene)
    template = load_airframe(vehicle["collision_template"])
    inertia = tuple(tuple(row) for row in vehicle["inertia_kg_m2"])
    com = tuple(vehicle["center_of_mass_m"])
    mass = vehicle["mass_kg"]
    rotors = tuple(Rotor(
        item["name"], tuple(item["position_m"]), item["spin"], item["thrust_coefficient"],
        item["max_speed_rad_s"], item["yaw_moment_per_thrust"],
        item["time_constant_up_s"], item["time_constant_down_s"],
    ) for item in vehicle["rotors"])
    airframe = replace(
        template, name=vehicle["name"], mass=mass, com=com, inertia=inertia, rotors=rotors,
        mass_elements=(MassElement(vehicle["name"], mass, com, inertia),), gravity=scene["gravity_m_s2"],
    )
    trim = _balance_per_unit_gravity(vehicle) * airframe.gravity
    if np.any(trim >= [rotor.max_thrust for rotor in rotors]):
        raise ConfigurationError("所选重力和机体质量使至少一个旋翼的悬停推力达到上限。")
    if ground_clearance(airframe, scene["initial_position_m"], scene["initial_rpy_rad"]) <= 0.001:
        raise ConfigurationError("初始姿态或高度使机体与地面接触，请提高初始高度。")
    return ResolvedConfiguration(vehicle, scene, airframe, tuple(trim.tolist()))


def freeze_pair(vehicle: dict | None = None, scene: dict | None = None) -> dict:
    resolved = resolve_pair(vehicle, scene)
    return {
        "vehicle": resolved.vehicle, "scene": resolved.scene,
        "vehicle_sha256": config_sha256(resolved.vehicle), "scene_sha256": config_sha256(resolved.scene),
    }


def _folder(data_dir: Path, kind: str, identity: str | None = None) -> Path:
    _check_kind(kind)
    if identity is not None and (not isinstance(identity, str) or not _IDENTIFIER.fullmatch(identity)):
        raise ConfigurationError("配置标识无效。")
    path = data_dir.resolve()
    for name in ("configurations", kind, *(() if identity is None else (identity,))):
        path = path / name
        if path.is_symlink():
            raise ConfigurationError("配置目录不能使用符号链接。")
    return path


def load_revision(data_dir: Path, kind: str, id: str, revision: int) -> dict:
    if type(revision) is not int or not 1 <= revision <= 1_000_000:
        raise ConfigurationError("配置修订号无效。")
    path = _folder(data_dir, kind, id) / f"{revision}.yaml"
    try:
        with os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK), "rb") as file:
            if not S_ISREG(os.fstat(file.fileno()).st_mode):
                raise ConfigurationError("配置修订必须是普通文件。")
            content = file.read(MAX_CONFIG_BYTES + 1)
    except FileNotFoundError as error:
        raise RevisionNotFound("找不到此配置修订。") from error
    except OSError as error:
        raise ConfigurationError("无法读取此配置修订。") from error
    if len(content) > MAX_CONFIG_BYTES:
        raise ConfigurationError("配置修订文件不能超过 32 KiB。")
    try:
        document = content.decode("utf-8")
    except UnicodeDecodeError as error:
        raise ConfigurationError("配置修订必须使用 UTF-8 编码。") from error
    header, _, _ = document.partition("\n")
    config = parse_yaml(kind, document)
    digest = config_sha256(config)
    if header.startswith(_SAVED_HASH_PREFIX) and header.removeprefix(_SAVED_HASH_PREFIX) != digest:
        raise ConfigurationError("配置修订的 SHA-256 校验失败。")
    return {"id": id, "revision": revision, "sha256": digest, "config": config}


def _revision_numbers(folder: Path) -> list[int]:
    return sorted(int(path.stem) for path in folder.glob("*.yaml") if re.fullmatch(r"[1-9][0-9]{0,6}", path.stem))


def list_revisions(data_dir: Path, kind: str) -> list[dict]:
    entries = []
    for folder in sorted(_folder(data_dir, kind).glob("*")):
        if not _IDENTIFIER.fullmatch(folder.name) or folder.is_symlink() or not folder.is_dir():
            continue
        for version in reversed(_revision_numbers(folder)):
            record = load_revision(data_dir, kind, folder.name, version)
            entries.append({"id": record["id"], "revision": record["revision"],
                            "sha256": record["sha256"], "name": record["config"]["name"]})
    return entries


def save_revision(data_dir: Path, kind: str, config: dict, id: str | None = None) -> dict:
    normalized = normalize_config(kind, config)
    digest = config_sha256(normalized)
    identity = uuid4().hex if id is None else id
    folder = _folder(data_dir, kind, identity)
    if id is not None and not folder.is_dir():
        raise RevisionNotFound("找不到要修订的配置。")
    folder.mkdir(parents=True, exist_ok=True)

    with os.fdopen(os.open(folder / ".lock", os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600), "wb") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        revision = max(_revision_numbers(folder), default=0) + 1
        if revision > 1_000_000:
            raise ConfigurationError("配置修订数已达到上限。")
        content = f"{_SAVED_HASH_PREFIX}{digest}\n{export_yaml(kind, normalized)}".encode("utf-8")
        with NamedTemporaryFile(dir=folder, prefix=".revision-", delete=False) as temporary:
            path = Path(temporary.name)
            try:
                temporary.write(content)
                temporary.flush()
                os.fsync(temporary.fileno())
                os.link(path, folder / f"{revision}.yaml")
            finally:
                path.unlink(missing_ok=True)
        directory = os.open(folder, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory)
        finally:
            os.close(directory)
    return {"id": identity, "revision": revision, "sha256": digest, "config": normalized}
