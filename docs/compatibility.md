# PX4、Gazebo 与 ROS 2 兼容性

Goal 0 的联调基线为 Ubuntu Noble amd64、PX4 SITL `v1.18.0`、Gazebo Harmonic、ROS 2 Jazzy、DDS v2 与 Micro XRCE-DDS Agent `v2.4.3`。Gazebo 官方将 Jazzy 与 Harmonic 配对。PX4 v1.18 的 DDS 兼容表明确列出 Jazzy 和 Agent `v2.4.3`，适用 PX4 默认 DDS v2 客户端。`px4_msgs v1.18.0` 与同版本 PX4 的消息定义同步。 [Gazebo/ROS 配对](https://gazebosim.org/docs/harmonic/ros_installation/) · [PX4 DDS 兼容表](https://docs.px4.io/v1.18/en/middleware/uxrce_dds#version-selection) · [PX4 消息发布版](https://github.com/PX4/px4_msgs/releases/tag/v1.18.0)

| 组件 | 固定来源 |
|---|---|
| PX4 SITL `v1.18.0` | `935addf1d6bec6e955b155494a52e7eb4b750eb3` |
| `px4_msgs v1.18.0` | `df266a085bee25557883dd387efcaee2d837f39c` |
| Micro XRCE-DDS Agent `v2.4.3` | `73622810d984349b80bbac0ef55fc0b694d62222` |
| PX4/Gazebo amd64 镜像 | `ghcr.io/px4/px4-sitl-gazebo@sha256:4c08a74fc160a861bf41accb56c5cd212cef72109d178cbad63817842ca4c0bf` |
| ROS 2 Jazzy amd64 基础镜像 | `ghcr.io/px4/px4-dev-ros2@sha256:46ec0234692faa31897f799426d075d9a5516f3fc8be60c831d954c017b0c5ac` |

PX4/Gazebo 使用发布版镜像。ROS 镜像以官方 Jazzy 开发镜像为基底构建匹配的消息并运行 Agent，其基底已包含固定的 Agent、Fast DDS `2.14.7` 和 Fast CDR `2.2.8`。Docker Hub 可查到两份固定镜像，未发布与该发布版同名的 Gazebo+ROS 合一镜像。 [PX4 SITL 发布](https://github.com/PX4/PX4-Autopilot/releases/tag/v1.18.0) · [预构建容器](https://docs.px4.io/v1.18/en/simulation/px4_sitl_prebuilt_packages) · [Agent 构建依赖](https://github.com/PX4/PX4-Autopilot/blob/9941e2f769980fe19dbf74791c12e809058baa20/Tools/packaging/containers/ros2-agent.repos)

## 通信边界

- 仿真选择 `gz_x500`、默认世界、无界面模式，使用现成 SITL 二进制。两个服务共享私有网络命名空间，Agent 在回环地址对应的 UDP 8888 上接收。Compose 使用 `internal: true` 和 IPv4 `isolated` 网关模式，零端口发布、零硬件设备映射。
- PX4 内部的 Gazebo 桥接负责仿真交互，ROS 使用 uXRCE-DDS 读取 `/fmu/out/sensor_combined` 和 `/fmu/out/vehicle_odometry`。首轮支持 best-effort、volatile 的订阅。未来若要桥接 Gazebo 原生传感器话题，可单独评估 `ros_gz_bridge`。 [PX4 DDS 话题清单](https://github.com/PX4/PX4-Autopilot/blob/v1.18.0/src/modules/uxrce_dds_client/dds_topics.yaml) · [Docker 隔离网桥](https://docs.docker.com/engine/network/port-publishing/#gateway-modes)

## 现场验证

2026-11-28 核对了上游发布标签、Git 提交和镜像摘要。镜像内实测 `px4-gazebo 1.18.0-noble`、`gz-sim8-cli 8.15.0-1~noble`、`ros-jazzy-ros-base 0.11.0-1noble.20261006.035407`、`ros-jazzy-rclpy 7.1.12-1noble.20260912.162354` 和 `ros-jazzy-rmw-fastrtps-cpp 8.4.4-1noble.20260911.100940`。

| 验证项 | 结果 |
|---|---|
| Compose 渲染与隔离校验 | 通过。使用已核验哈希的 Compose v2.40.3 CLI 渲染配置，再检查镜像摘要、网络、启动入口和服务权限。 |
| PX4、Gazebo 和 ROS 2 实时遥测 | 通过。从两份固定镜像导出根文件系统，在无默认路由的 Linux 用户和网络命名空间中使用 Bubblewrap 启动。匹配的 `px4_msgs` 构建通过，Gazebo 发布默认世界时钟与 x500 传感器话题，XRCE 在回环地址建立会话。项目订阅脚本收到 8 条 `sensor_combined`、5 条 `vehicle_odometry` 消息，所检查字段均为有限值，且时间戳递增。结束后已核对模拟器与 Agent 进程退出。 |
| Docker Engine 上的 Compose 启停 | 待具备 Docker Engine 的独立 runner 复验。本机运行验证覆盖固定镜像中的二进制和完整遥测链路。 |

现有原生 PX4 `v1.17.0-dev` 只用于环境盘点。此次实现前后读到同一 Git 提交，原生 SITL 构建仍位于原工作树。验证采用独立的项目目录与发布版 SITL。
