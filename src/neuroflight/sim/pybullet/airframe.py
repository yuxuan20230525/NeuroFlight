"""Load simulation airframe profiles and combine mass properties."""

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np
import yaml

Vec3 = tuple[float, float, float]
Inertia = tuple[Vec3, Vec3, Vec3]

_BUILTIN_PROFILES = ("x500", "generic")
_PROFILES_DIR = Path(__file__).with_name("profiles")


class _ProfileLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        self.flatten_mapping(node)
        keys = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str):
                raise ValueError(f"YAML mapping keys must be strings at line {key_node.start_mark.line + 1}")
            if key in keys:
                raise ValueError(f"duplicate YAML key {key!r} at line {key_node.start_mark.line + 1}")
            keys.add(key)
        return super().construct_mapping(node, deep=deep)


@dataclass(frozen=True, slots=True)
class MassElement:
    """One rigidly attached mass, with inertia in body axes about its own COM."""

    name: str
    mass: float
    position: Vec3
    inertia: Inertia


@dataclass(frozen=True, slots=True)
class Rotor:
    """One virtual rotor, with its position relative to the base origin."""

    name: str
    position: Vec3
    spin: str
    thrust_coefficient: float
    max_speed: float
    yaw_moment_per_thrust: float
    time_constant_up: float
    time_constant_down: float

    @property
    def yaw_sign(self) -> int:
        """Sign of the body reaction about its positive vertical axis."""
        return 1 if self.spin == "cw" else -1

    @property
    def max_thrust(self) -> float:
        return self.thrust_coefficient * self.max_speed * self.max_speed


@dataclass(frozen=True, slots=True)
class CollisionBox:
    """A collision box in body axes with full side lengths in meters."""

    size: Vec3
    position: Vec3
    rpy: Vec3


@dataclass(frozen=True, slots=True)
class SourceFile:
    path: str
    sha256: str


@dataclass(frozen=True, slots=True)
class AirframeSource:
    description: str
    repository: str | None = None
    revision: str | None = None
    image: str | None = None
    files: tuple[SourceFile, ...] = ()


@dataclass(frozen=True, slots=True)
class Airframe:
    """A quadrotor profile with a full inertia tensor about the assembled COM."""

    name: str
    units: str
    body_frame: str
    world_frame: str
    mass: float
    com: Vec3
    inertia: Inertia
    rotors: tuple[Rotor, ...]
    collisions: tuple[CollisionBox, ...]
    source: AirframeSource
    gravity: float
    physics_dt: float
    control_substeps: int
    mass_elements: tuple[MassElement, ...]

    @property
    def hover_thrust(self) -> float:
        """Nominal equal share of the weight carried by each virtual rotor."""
        return self.mass * self.gravity / len(self.rotors)

    @property
    def principal_inertia(self) -> Vec3:
        """Return the diagonal components when principal and body axes align."""
        tensor = np.asarray(self.inertia)
        diagonal = np.diag(tensor)
        if not np.allclose(tensor, np.diag(diagonal), rtol=0, atol=1e-12):
            raise ValueError("principal inertia axes are not aligned with the body")
        return tuple(diagonal.tolist())


def _table(value, field: str) -> dict:
    if not isinstance(value, dict):
        raise ValueError(f"{field} must be a mapping")
    return value


def _list(value, field: str, length: int | None = None) -> list:
    if not isinstance(value, list) or not value or (length is not None and len(value) != length):
        if length is not None:
            raise ValueError(f"{field} must be a list with {length} entries")
        raise ValueError(f"{field} must be a nonempty list")
    return value


def _string(value, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a nonempty string")
    return value


def _convention(table: dict, field: str, allowed: str) -> str:
    if table.get(field) != allowed:
        raise ValueError(f"{field} must be {allowed!r}")
    return allowed


def _number(value, field: str, *, positive: bool = False) -> float:
    if type(value) not in (int, float) or not isfinite(value) or (positive and value <= 0):
        requirement = "a finite positive number" if positive else "a finite number"
        raise ValueError(f"{field} must be {requirement}")
    return float(value)


def _vec3(value, field: str, *, positive: bool = False) -> Vec3:
    entries = _list(value, field, length=3)
    return tuple(_number(entry, field, positive=positive) for entry in entries)


def _inertia(value, field: str) -> Inertia:
    rows = _list(value, field, length=3)
    tensor = tuple(_vec3(row, field) for row in rows)
    matrix = np.asarray(tensor)
    if not np.array_equal(matrix, matrix.T):
        raise ValueError(f"{field} must be symmetric")

    moments = np.linalg.eigvalsh(matrix)
    if moments[0] <= 0 or moments[2] > moments[0] + moments[1] + 1e-12 * moments[2]:
        raise ValueError(f"{field} must define positive physical principal moments")
    return tensor


def _mass_element(value) -> MassElement:
    table = _table(value, "mass element")
    name = _string(table.get("name"), "mass element name")
    return MassElement(
        name=name,
        mass=_number(table.get("mass"), f"{name} mass", positive=True),
        position=_vec3(table.get("position"), f"{name} position"),
        inertia=_inertia(table.get("inertia"), f"{name} inertia"),
    )


def _rotor(value) -> Rotor:
    table = _table(value, "rotor")
    name = _string(table.get("name"), "rotor name")
    spin = _string(table.get("spin"), f"{name} spin")
    if spin not in ("cw", "ccw"):
        raise ValueError(f"{name} spin must be cw or ccw")
    yaw_moment = _number(table.get("yaw_moment_per_thrust"), f"{name} yaw_moment_per_thrust")
    if yaw_moment < 0:
        raise ValueError(f"{name} yaw_moment_per_thrust must be nonnegative")
    rotor = Rotor(
        name=name,
        position=_vec3(table.get("position"), f"{name} position"),
        spin=spin,
        thrust_coefficient=_number(table.get("thrust_coefficient"), f"{name} thrust_coefficient", positive=True),
        max_speed=_number(table.get("max_speed"), f"{name} max_speed", positive=True),
        yaw_moment_per_thrust=yaw_moment,
        time_constant_up=_number(table.get("time_constant_up"), f"{name} time_constant_up", positive=True),
        time_constant_down=_number(table.get("time_constant_down"), f"{name} time_constant_down", positive=True),
    )
    _number(rotor.max_thrust, f"{name} maximum thrust", positive=True)
    return rotor


def _collision(value) -> CollisionBox:
    table = _table(value, "collision box")
    return CollisionBox(
        size=_vec3(table.get("size"), "collision box size", positive=True),
        position=_vec3(table.get("position"), "collision box position"),
        rpy=_vec3(table.get("rpy"), "collision box rpy"),
    )


def _hex_digest(value, field: str, length: int) -> str:
    digest = _string(value, field)
    if len(digest) != length or any(digit not in "0123456789abcdef" for digit in digest):
        raise ValueError(f"{field} must be a {length}-character lowercase hexadecimal digest")
    return digest


def _source(value) -> AirframeSource:
    table = _table(value, "source")
    entries = table.get("files", [])
    if not isinstance(entries, list):
        raise ValueError("source files must be a list")
    files = []
    for entry in entries:
        file = _table(entry, "source file")
        path = _string(file.get("path"), "source file path")
        sha256 = _hex_digest(file.get("sha256"), f"source file {path} SHA-256", 64)
        files.append(SourceFile(path, sha256))

    repository = _string(table["repository"], "source repository") if "repository" in table else None
    revision = _hex_digest(table["revision"], "source revision", 40) if "revision" in table else None
    image = _string(table["image"], "source image") if "image" in table else None
    if image is not None:
        name, _, digest = image.rpartition("@sha256:")
        if not name:
            raise ValueError("source image must include an immutable SHA-256 digest")
        _hex_digest(digest, "source image SHA-256", 64)
    description = _string(table.get("description"), "source description")
    return AirframeSource(description, repository, revision, image, tuple(files))


def _lump_mass_elements(elements: tuple[MassElement, ...]) -> tuple[float, Vec3, Inertia]:
    masses = np.asarray([element.mass for element in elements])
    positions = np.asarray([element.position for element in elements])
    with np.errstate(over="ignore", invalid="ignore"):
        mass = _number(masses.sum().item(), "assembled mass", positive=True)
        com = np.average(positions, weights=masses, axis=0)
        inertia = np.zeros((3, 3))
        for element in elements:
            offset = np.asarray(element.position) - com
            displacement = (offset @ offset) * np.eye(3) - np.outer(offset, offset)
            inertia += np.asarray(element.inertia) + element.mass * displacement

    center = _vec3(com.tolist(), "assembled COM")
    return mass, center, _inertia(inertia.tolist(), "assembled inertia")


def load_airframe(profile: str | Path = "x500") -> Airframe:
    """Load a built-in profile ID or a YAML file, without starting PyBullet."""
    if isinstance(profile, str) and profile in _BUILTIN_PROFILES:
        path = _PROFILES_DIR / f"{profile}.yaml"
    else:
        path = Path(profile)
        if path.suffix.lower() not in (".yaml", ".yml"):
            raise ValueError(f"Unknown airframe {profile!r}. Use x500, generic, or a YAML file.")

    try:
        table = _table(yaml.load(path.read_text(encoding="utf-8"), Loader=_ProfileLoader), "airframe")
        units = _convention(table, "units", "SI")
        body_frame = _convention(table, "body_frame", "FLU")
        world_frame = _convention(table, "world_frame", "Z-up")
        mass_elements = tuple(_mass_element(value) for value in _list(table.get("mass_elements"), "mass_elements"))
        if len({element.name for element in mass_elements}) != len(mass_elements):
            raise ValueError("mass element names must be unique")
        mass, com, inertia = _lump_mass_elements(mass_elements)
        rotors = tuple(_rotor(value) for value in _list(table.get("rotors"), "rotors", length=4))
        if len({rotor.name for rotor in rotors}) != len(rotors):
            raise ValueError("rotor names must be unique")
        collisions = tuple(_collision(value) for value in _list(table.get("collisions"), "collisions"))
        source = _source(table.get("source", {"description": "User-provided YAML profile"}))

        physics = _table(table.get("physics"), "physics")
        gravity = _number(physics.get("gravity"), "gravity", positive=True)
        physics_dt = _number(physics.get("physics_dt"), "physics_dt", positive=True)
        control_substeps = physics.get("control_substeps")
        if type(control_substeps) is not int or control_substeps < 1:
            raise ValueError("control_substeps must be a positive integer")
        airframe = Airframe(
            name=_string(table.get("name"), "airframe name"),
            units=units,
            body_frame=body_frame,
            world_frame=world_frame,
            mass=mass,
            com=com,
            inertia=inertia,
            rotors=rotors,
            collisions=collisions,
            source=source,
            gravity=gravity,
            physics_dt=physics_dt,
            control_substeps=control_substeps,
            mass_elements=mass_elements,
        )
        if any(rotor.max_thrust <= airframe.hover_thrust for rotor in rotors):
            raise ValueError("each rotor's maximum thrust must exceed its nominal hover thrust")
        return airframe
    except (OSError, OverflowError, ValueError, yaml.YAMLError) as error:
        raise ValueError(f"Invalid airframe profile {path}: {error}") from error
