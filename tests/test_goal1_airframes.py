"""Check airframe configuration independently of the Bullet world."""

from dataclasses import FrozenInstanceError
from importlib.resources import files

import numpy as np
import pytest
import yaml

from neuroflight.sim.pybullet.airframe import load_airframe


def test_x500_profile_uses_pinned_simulation_model():
    profile = load_airframe()

    assert (profile.name, profile.units, profile.body_frame, profile.world_frame) == (
        "x500", "SI", "FLU", "Z-up",
    )
    assert (profile.gravity, profile.physics_dt, profile.control_substeps) == (9.8, 0.004, 5)
    assert profile.source.repository == "https://github.com/PX4/PX4-gazebo-models"
    assert profile.source.revision == "bb0b9cf974acf4f1bcb5f5fcf80b88841562dea9"
    assert profile.source.image == (
        "ghcr.io/px4/px4-sitl-gazebo@sha256:4c08a74fc160a861bf41accb56c5cd212cef72109d178cbad63817842ca4c0bf"
    )
    assert {file.path: file.sha256 for file in profile.source.files} == {
        "models/x500/model.sdf": "cb76a4afd439f253a8c516b1fcd3528f80347619cfa46bebb620557054fbf125",
        "models/x500_base/model.sdf": "e807dca3406f7cd5cb3d545898601c3ec17e0e5242e25cf467a69df1812cf436",
        "worlds/default.sdf": "457a363a22c437b788a4aaf1e2335aa149efce4e5b988cdc108065663cd879b2",
    }
    assert profile.mass_elements[0].mass == 2.0
    assert profile.mass_elements[0].name == "base_link"
    assert [part.mass for part in profile.mass_elements[1:]] == [0.016076923076923075] * 4
    assert [part.position for part in profile.mass_elements[1:]] == [rotor.position for rotor in profile.rotors]
    assert [rotor.name for rotor in profile.rotors] == [f"rotor_{index}" for index in range(4)]
    assert [rotor.position for rotor in profile.rotors] == [
        (0.174, -0.174, 0.06), (-0.174, 0.174, 0.06), (0.174, 0.174, 0.06), (-0.174, -0.174, 0.06),
    ]
    assert [rotor.spin for rotor in profile.rotors] == ["ccw", "ccw", "cw", "cw"]
    assert [rotor.yaw_sign for rotor in profile.rotors] == [-1, -1, 1, 1]
    assert len(profile.collisions) == 5
    for rotor in profile.rotors:
        assert rotor.thrust_coefficient == 8.54858e-6
        assert rotor.max_speed == 1000.0
        assert rotor.max_thrust == pytest.approx(8.54858)
        assert rotor.yaw_moment_per_thrust == 0.016
        assert (rotor.time_constant_up, rotor.time_constant_down) == (0.0125, 0.025)


def test_x500_mass_lumps_body_and_rotor_inertias_about_assembled_com():
    profile = load_airframe("x500")

    assert profile.mass == pytest.approx(2.0643076923076923, abs=1e-15)
    assert profile.com == pytest.approx((0.0, 0.0, 0.0018691310180355), abs=1e-15)
    np.testing.assert_allclose(
        profile.inertia,
        np.diag((0.0238394806775580, 0.0239424054879054, 0.0439999537140039)),
        rtol=0,
        atol=1e-15,
    )
    assert profile.hover_thrust == pytest.approx(5.057553846153846)


@pytest.fixture
def generic_yaml():
    return files("neuroflight.sim.pybullet").joinpath("profiles", "generic.yaml").read_text(encoding="utf-8")


def test_generic_and_custom_airframes_share_the_same_loader(tmp_path, generic_yaml):
    generic = load_airframe("generic")
    assert generic.mass == 1.0
    assert generic.com == (0.0, 0.0, 0.0)
    assert generic.principal_inertia == (0.004, 0.005, 0.006)
    assert [rotor.yaw_sign for rotor in generic.rotors] == [1, -1, 1, -1]
    assert generic.rotors[0].max_thrust == pytest.approx(5.0575)
    with pytest.raises(FrozenInstanceError):
        generic.mass = 3.0

    config = yaml.safe_load(generic_yaml)
    config["name"] = "offset-mass"
    extra = {**config["mass_elements"][0], "name": "extra", "position": [1.0, 2.0, 0.0]}
    config["mass_elements"].append(extra)
    path = tmp_path / "offset-mass.yml"
    path.write_text(yaml.safe_dump(config), encoding="utf-8")

    custom = load_airframe(path)
    assert custom.name == "offset-mass"
    assert custom.mass == 2.0
    assert custom.com == (0.5, 1.0, 0.0)
    np.testing.assert_allclose(custom.inertia, [[2.008, -1.0, 0.0], [-1.0, 0.51, 0.0], [0.0, 0.0, 2.512]])


@pytest.mark.parametrize(
    ("old_value", "new_value", "error"),
    [
        ("units: SI", "units: imperial", "units must be"),
        ("body_frame: FLU", "body_frame: FRD", "body_frame must be"),
        ("world_frame: Z-up", "world_frame: Z-down", "world_frame must be"),
        ("  gravity: 9.8", "  gravity: 9.8\n  gravity: 10.0", "duplicate YAML key 'gravity'"),
        ("gravity: 9.8", "gravity: .inf", "gravity must be a finite positive number"),
        ("mass: 1.0", "mass: -1.0", "body mass must be a finite positive number"),
        ("[0.004, 0.0, 0.0]", "[0.004, 0.001, 0.0]", "inertia must be symmetric"),
        ("[0.0, 0.0, 0.006]", "[0.0, 0.0, 0.02]", "positive physical principal moments"),
        ("spin: cw", "spin: unknown", "spin must be cw or ccw"),
        ("&max_speed 850.0", "&max_speed 200.0", "maximum thrust must exceed"),
        ("    rpy: [0.0, 0.0, 0.0]", "", "collision box rpy must be a list"),
        ("source:\n", "source:\n  image: registry/image:latest\n", "immutable SHA-256 digest"),
    ],
)
def test_malformed_profiles_are_rejected(tmp_path, generic_yaml, old_value, new_value, error):
    path = tmp_path / "invalid.yaml"
    path.write_text(generic_yaml.replace(old_value, new_value, 1), encoding="utf-8")

    with pytest.raises(ValueError, match=error):
        load_airframe(path)
