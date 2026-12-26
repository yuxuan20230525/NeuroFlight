"""训练产物目录与兼容性元数据。"""

from hashlib import sha256
from importlib.metadata import version
from importlib.resources import files
import json
import os
from pathlib import Path
from platform import python_version
from tempfile import NamedTemporaryFile
import tomllib

from neuroflight.envs.hover import ACTION_CONTRACT_VERSION, ENVIRONMENT_VERSION, OBSERVATION_CONTRACT_VERSION


PROFILES = ("x500", "generic")
MODEL_LIMIT_BYTES = 16 * 1024 * 1024
MANIFEST_LIMIT_BYTES = 1024 * 1024


def runtime_versions() -> dict[str, str]:
    distributions = ("neuroflight", "gymnasium", "pybullet", "numpy", "PyYAML", "stable-baselines3", "torch")
    return {"python": python_version(), **{name: version(name) for name in distributions}}


def contract(profile: str) -> dict:
    if profile not in PROFILES:
        raise ValueError("机型必须是 x500 或 generic。")
    resource = files("neuroflight.sim.pybullet").joinpath("profiles", f"{profile}.yaml")
    return {
        "profile": profile,
        "profile_sha256": sha256(resource.read_bytes()).hexdigest(),
        "environment_version": ENVIRONMENT_VERSION,
        "observation_contract_version": OBSERVATION_CONTRACT_VERSION,
        "action_contract_version": ACTION_CONTRACT_VERSION,
    }


def project_directory() -> Path | None:
    source_root = Path(__file__).resolve().parents[3]
    if (source_root / "configs/default.toml").is_file():
        return source_root
    cwd = Path.cwd()
    for path in (cwd, *cwd.parents):
        if (path / "configs/default.toml").is_file() and (path / "pyproject.toml").is_file():
            return path
    return None


def training_data_directory(override: Path | None = None) -> Path:
    project = project_directory()
    settings = {"data_dir": "runs", "require_mount": False}
    if project:
        for name in ("default.toml", "local.toml"):
            path = project / "configs" / name
            if path.is_file():
                try:
                    with path.open("rb") as config:
                        settings.update(tomllib.load(config).get("experiment", {}))
                except (OSError, TypeError, ValueError) as error:
                    raise ValueError(f"无法读取实验目录配置 {name}。") from error
    if not isinstance(settings["data_dir"], str) or not settings["data_dir"].strip():
        raise ValueError("实验数据目录必须是非空路径。")
    if type(settings["require_mount"]) is not bool:
        raise ValueError("实验盘挂载要求必须设为 true 或 false。")
    configured = ((project or Path.cwd()) / Path(settings["data_dir"]).expanduser()).resolve()
    selected = Path(os.environ.get("NEUROFLIGHT_DATA_DIR", configured) if override is None else override)
    selected = selected.expanduser().resolve()
    uses_configured_mount = selected == configured or configured in selected.parents
    if settings["require_mount"] and uses_configured_mount and not configured.is_mount():
        raise RuntimeError(f"实验存储目录 {configured} 尚未挂载。")
    try:
        selected.mkdir(parents=True, exist_ok=True)
    except OSError as error:
        raise RuntimeError(f"无法创建实验数据目录 {selected}。") from error
    return selected


def read_local(path: Path, limit: int) -> bytes:
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"缺少普通文件 {path.name}。")
    try:
        with path.open("rb") as data:
            raw = data.read(limit + 1)
    except OSError as error:
        raise ValueError(f"无法读取产物 {path.name}。") from error
    if len(raw) > limit:
        raise ValueError(f"产物 {path.name} 的大小超出范围。")
    return raw


def write_json(path: Path, result: dict) -> None:
    """先完整写入同目录的临时文件，再发布。"""
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as file:
        temporary = Path(file.name)
        try:
            json.dump(result, file, ensure_ascii=False, allow_nan=False, indent=2)
            file.write("\n")
            file.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
