"""Reject resolved Compose configurations that change the simulator boundary."""

import json
from pathlib import Path
import sys


SITL_IMAGE = (
    "ghcr.io/px4/px4-sitl-gazebo@"
    "sha256:4c08a74fc160a861bf41accb56c5cd212cef72109d178cbad63817842ca4c0bf"
)
SMOKE_IMAGE = "neuroflight-sitl-smoke:px4-1.18.0-jazzy"
SITL_ENVIRONMENT = {
    "HEADLESS": "1",
    "PX4_GZ_NO_FOLLOW": "1",
    "PX4_GZ_WORLD": "default",
    "PX4_SIM_MODEL": "gz_x500",
    "PX4_UXRCE_DDS_PORT": "8888",
    "ROS_DOMAIN_ID": "42",
}
SMOKE_ENVIRONMENT = {
    "ROS_DOMAIN_ID": "42",
    "RMW_IMPLEMENTATION": "rmw_fastrtps_cpp",
}
COMMON_SERVICE_FIELDS = {"cap_drop", "environment", "image", "init", "platform", "security_opt"}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def verify(config: dict, sitl_dir: Path) -> None:
    require(
        set(config) == {"name", "networks", "services"},
        "Only the two simulation services and their network are allowed.",
    )
    services = config["services"]
    require(set(services) == {"sitl", "smoke"}, "Unexpected Compose services.")
    for name, service in services.items():
        require(service.get("platform") == "linux/amd64", f"{name} must use amd64.")
        require(service.get("cap_drop") == ["ALL"], f"{name} must drop all capabilities.")
        require(service.get("init") is True, f"{name} must use an init process.")
        require(
            service.get("security_opt") == ["no-new-privileges:true"],
            f"{name} must prevent privilege escalation.",
        )

    sitl = services["sitl"]
    require(
        set(sitl) == COMMON_SERVICE_FIELDS | {"command", "entrypoint", "healthcheck", "networks"},
        "Unexpected PX4 service options.",
    )
    require(sitl["image"] == SITL_IMAGE, "PX4 image digest changed.")
    require(
        sitl["entrypoint"] == ["/opt/px4-gazebo/bin/px4"] and sitl["command"] == ["-d"],
        "PX4 must use the packaged binary in daemon mode.",
    )
    require(sitl["environment"] == SITL_ENVIRONMENT, "PX4 simulation settings changed.")
    require(set(sitl["networks"]) == {"simulation"}, "PX4 must use only the simulator network.")

    smoke = services["smoke"]
    require(
        set(smoke) - {"command", "entrypoint"}
        == COMMON_SERVICE_FIELDS | {"build", "depends_on", "network_mode"}
        and smoke.get("command") is None
        and smoke.get("entrypoint") is None,
        "Unexpected ROS smoke service options.",
    )
    require(smoke["image"] == SMOKE_IMAGE, "Unexpected local ROS smoke image name.")
    require(smoke["environment"] == SMOKE_ENVIRONMENT, "ROS smoke settings changed.")
    require(smoke["network_mode"] == "service:sitl", "ROS must share the SITL network namespace.")
    require(
        set(smoke["depends_on"]) == {"sitl"}
        and smoke["depends_on"]["sitl"]["condition"] == "service_healthy",
        "ROS must wait for Gazebo to advertise its clock and model.",
    )
    require(
        smoke["build"] == {"context": str(sitl_dir), "dockerfile": "Dockerfile"},
        "Unexpected ROS build context or build options.",
    )

    networks = config["networks"]
    require(set(networks) == {"simulation"}, "Unexpected runtime networks.")
    network = networks["simulation"]
    require(
        {key: value for key, value in network.items() if key != "ipam"}
        == {
            "name": f"{config['name']}_simulation",
            "driver": "bridge",
            "internal": True,
            "driver_opts": {"com.docker.network.bridge.gateway_mode_ipv4": "isolated"},
        }
        and network.get("ipam", {}) == {},
        "SITL requires a dedicated bridge without a host gateway.",
    )


if __name__ == "__main__":
    try:
        verify(json.load(sys.stdin), Path(sys.argv[1]))
    except (KeyError, TypeError, ValueError) as exc:
        print(f"Invalid SITL Compose configuration: {exc}", file=sys.stderr)
        raise SystemExit(1) from exc
    print("SITL Compose isolation checks passed.")
