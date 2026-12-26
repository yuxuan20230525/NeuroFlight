"""Read finite, advancing ROS telemetry from the isolated SITL run."""

import math
import os
import sys
from time import monotonic

from px4_msgs.msg import SensorCombined, VehicleOdometry
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data


REQUIRED_SAMPLES = 5
TIMEOUT_SECONDS = 60


def main() -> int:
    agent_pid = int(sys.argv[1])
    subscriptions = {
        "/fmu/out/sensor_combined": (
            SensorCombined,
            ("gyro_rad", "accelerometer_m_s2"),
        ),
        "/fmu/out/vehicle_odometry": (VehicleOdometry, ("position", "q")),
    }
    samples = {topic: 0 for topic in subscriptions}
    timestamps = {topic: 0 for topic in subscriptions}

    def subscribe(topic, message_type, fields):
        def receive(message):
            if message.timestamp <= timestamps[topic]:
                return
            if not all(
                math.isfinite(value)
                for field in fields
                for value in getattr(message, field)
            ):
                return
            timestamps[topic] = message.timestamp
            samples[topic] += 1

        node.create_subscription(message_type, topic, receive, qos_profile_sensor_data)

    rclpy.init(args=[])
    node = Node("neuroflight_sitl_smoke")
    try:
        for topic, (message_type, fields) in subscriptions.items():
            subscribe(topic, message_type, fields)

        deadline = monotonic() + TIMEOUT_SECONDS
        while min(samples.values()) < REQUIRED_SAMPLES and monotonic() < deadline:
            try:
                os.kill(agent_pid, 0)
            except ProcessLookupError:
                print("Micro XRCE-DDS Agent exited before telemetry arrived.", file=sys.stderr)
                return 1
            rclpy.spin_once(node, timeout_sec=0.25)

        for topic, count in samples.items():
            print(f"{topic} received {count} finite, advancing samples")
        if min(samples.values()) < REQUIRED_SAMPLES:
            print(f"Telemetry was incomplete after {TIMEOUT_SECONDS}s.", file=sys.stderr)
            return 1
        return 0
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
