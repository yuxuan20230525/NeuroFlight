from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import numpy as np
import pytest

from neuroflight.configuration import (
    ConfigurationError, RevisionNotFound, builtin_scene, builtin_vehicle, config_sha256,
    export_yaml, freeze_pair, list_revisions, load_revision, normalize_config, parse_yaml,
    resolve_pair, save_revision,
)
from neuroflight.envs.hover import HoverEnv
from neuroflight.sim.pybullet.world import QuadrotorSimulation


@pytest.mark.parametrize(("kind", "factory"), [("vehicle", builtin_vehicle), ("scene", builtin_scene)])
def test_yaml_roundtrip_and_canonical_fingerprint(kind, factory):
    document = factory()
    exported = export_yaml(kind, document)
    assert parse_yaml(kind, exported) == document
    assert config_sha256(dict(reversed(list(document.items())))) == config_sha256(document)
    with pytest.raises(ConfigurationError, match="YAML 格式无效"):
        parse_yaml(kind, exported + "schema_version: 1\n")
    with pytest.raises(ConfigurationError, match="锚点"):
        parse_yaml(kind, exported + "extra: &alias []\n")


@pytest.mark.parametrize(("key", "value"), [
    ("schema_version", True), ("mass_kg", float("nan")), ("mass_kg", "2"),
    ("center_of_mass_m", [0, 0]), ("body_frame", "FRD"),
    ("inertia_kg_m2", [[-1, 0, 0], [0, 1, 0], [0, 0, 1]]),
    ("inertia_kg_m2", [[1, 0, 0], [0, 1, 0], [0, 0, 3]]),
    ("inertia_kg_m2", [[1, 0, 0], [1, 1, 0], [0, 0, 1]]),
])
def test_vehicle_schema_rejects_invalid_physical_input(key, value):
    vehicle = builtin_vehicle()
    vehicle[key] = value
    with pytest.raises(ConfigurationError):
        normalize_config("vehicle", vehicle)


def test_rejects_uncontrollable_vehicle_and_bad_pair():
    original = builtin_vehicle()
    unbalanced = deepcopy(original)
    unbalanced["center_of_mass_m"][0] = 0.9
    with pytest.raises(ConfigurationError, match="配平"):
        normalize_config("vehicle", unbalanced)
    unbalanced = deepcopy(original)
    for rotor in unbalanced["rotors"]:
        rotor["spin"] = "cw"
    with pytest.raises(ConfigurationError, match="混控矩阵"):
        normalize_config("vehicle", unbalanced)

    strong_gravity = {**builtin_scene(), "gravity_m_s2": 30}
    with pytest.raises(ConfigurationError, match="悬停推力"):
        resolve_pair(original, strong_gravity)
    low = {**builtin_scene(), "initial_position_m": [0, 0, 0.1]}
    with pytest.raises(ConfigurationError, match="与地面接触"):
        resolve_pair(original, low)


def test_asymmetric_trim_and_frozen_scene_drive_real_dynamics():
    vehicle = builtin_vehicle()
    vehicle["center_of_mass_m"][0] = 0.020
    scene = {**builtin_scene(), "initial_position_m": [0.1, -0.2, 1.4], "motion": "hover"}
    frozen = freeze_pair(vehicle, scene)
    vehicle["center_of_mass_m"][0] = 0.030
    scene["initial_position_m"][2] = 0.0
    configuration = resolve_pair(frozen["vehicle"], frozen["scene"])
    assert configuration.airframe.com[0] == 0.020
    assert configuration.trim_thrusts[0] != pytest.approx(configuration.trim_thrusts[1])

    with QuadrotorSimulation(configuration.airframe, trim_thrusts=configuration.trim_thrusts) as sim:
        initial = sim.reset(position=tuple(configuration.scene["initial_position_m"]))
        final = sim.step(configuration.trim_thrusts, substeps=250)
        assert final.position_world == pytest.approx(initial.position_world, abs=1e-6)
        assert final.angular_velocity_body == pytest.approx((0, 0, 0), abs=1e-6)
    with HoverEnv(configuration=configuration) as env:
        _, info = env.reset(options={"nominal": True}, seed=42)
        assert info["position_world"] == pytest.approx((0.1, -0.2, 1.4), abs=1e-6)
        _, _, terminal, _, info = env.step(np.zeros(4, dtype=np.float32))
        assert not terminal
        assert info["position_world"] == pytest.approx((0.1, -0.2, 1.4), abs=1e-6)


def test_saved_revisions_are_immutable_and_concurrent_saves_have_unique_numbers(tmp_path):
    original = builtin_scene()
    first = save_revision(tmp_path, "scene", original)
    updated = {**original, "name": "起点偏置", "initial_position_m": [0.4, 0, 1.2]}
    with ThreadPoolExecutor(max_workers=4) as threads:
        results = list(threads.map(lambda _: save_revision(tmp_path, "scene", updated, first["id"]), range(4)))
    assert sorted(entry["revision"] for entry in results) == [2, 3, 4, 5]
    assert load_revision(tmp_path, "scene", first["id"], 1) == first
    assert [entry["revision"] for entry in list_revisions(tmp_path, "scene")] == [5, 4, 3, 2, 1]
    assert load_revision(tmp_path, "scene", first["id"], 5)["config"] == updated
    with pytest.raises(RevisionNotFound):
        load_revision(tmp_path, "scene", first["id"], 6)
    with pytest.raises(ConfigurationError, match="配置标识"):
        load_revision(tmp_path, "scene", "../外部", 1)
